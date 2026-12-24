from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import Quadruple, TemporalKnowledgeGraph
from . import readers


def load_id_map_from_files(data_path: str, kind: str = "entity") -> dict[int, str]:
    """Load id -> name mapping from standard TKG dictionary files if present."""
    file_candidates = {
        "entity": ["entity2id.txt", "entity2id.dict", "entities.dict", "entity2id"],
        "relation": ["relation2id.txt", "relation2id.dict", "relations.dict", "relation2id"],
    }[kind]

    id2name: dict[int, str] = {}
    for fname in file_candidates:
        path = os.path.join(data_path, fname)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = [line.strip() for line in f if line.strip()]
        if lines and len(lines[0].split()) == 1 and lines[0].isdigit():
            lines = lines[1:]
        for line in lines:
            parts = line.replace("\t", " ").split()
            if len(parts) < 2:
                continue
            first, last = parts[0], parts[-1]
            if first.isdigit():
                idx, name = int(first), " ".join(parts[1:])
            elif last.isdigit():
                idx, name = int(last), " ".join(parts[:-1])
            else:
                continue
            id2name[idx] = name
        if id2name:
            return id2name
    return {}


def build_readable_maps(dataset: Any) -> tuple[dict[int, str], dict[int, str]]:
    """Build robust id -> entity and id -> relation name dictionaries."""
    data_path = getattr(dataset, "data_path", None)
    ent_map: dict[int, str] = {}
    rel_map: dict[int, str] = {}
    if data_path is not None:
        ent_map = load_id_map_from_files(data_path, kind="entity")
        rel_map = load_id_map_from_files(data_path, kind="relation")

    raw_num_rels = int(getattr(dataset, "raw_num_rels", 0) or 0)
    num_rels = int(getattr(dataset, "num_rels", raw_num_rels) or raw_num_rels)
    if raw_num_rels and num_rels > raw_num_rels:
        for r in range(raw_num_rels, num_rels):
            base = r - raw_num_rels
            base_name = rel_map.get(base, f"rel_{base}")
            rel_map.setdefault(r, f"{base_name}^-1")

    return ent_map, rel_map


class TKGDataset(Dataset):
    """Snapshot-based Temporal Knowledge Graph dataset with local and global history windows.

    Supports direct dict-unpacking (`TKGDataset(**dataset_config, mode="train")`), even after
    derived metadata keys (`raw_num_rels`, `num_times`, `time_interval`) have been populated
    into `dataset_config`.
    """

    def __init__(
        self,
        dataset: str = "YAGO",
        mode: str = "train",
        history_len: int = 2,
        dilate_len: int = 1,
        add_inverse: bool = True,
        max_global_len: int = 16,
        data_root: str = "./data",
        **_ignored_metadata: Any,
    ):
        super().__init__()
        if mode not in {"train", "valid", "test"}:
            raise ValueError(f"Unsupported mode: {mode}")
        if max_global_len <= 0:
            raise ValueError("max_global_len must be positive.")

        self.dataset_name = dataset
        self.mode = mode
        self.history_len = int(history_len)
        self.dilate_len = int(dilate_len)
        self.add_inverse = bool(add_inverse)
        self.max_global_len = int(max_global_len)

        self.data_path = os.path.join(data_root, dataset)
        self.num_nodes, self.raw_num_rels, self.num_times = readers.get_total_number(
            self.data_path, "stat.txt"
        )

        preloaded = _ignored_metadata.get("_preloaded_splits")
        if preloaded is not None:
            self.train_quads, self.valid_quads, self.test_quads = preloaded
            if mode == "valid" and not self.valid_quads:
                raise FileNotFoundError(f"Required split file not found: {os.path.join(self.data_path, 'valid.txt')}")
        else:
            self.train_quads = self._load_split("train", required=True)
            self.valid_quads = self._load_split("valid", required=(mode == "valid"))
            self.test_quads = self._load_split("test", required=True)

        # Only the message graph needs topology. Split boundaries count distinct timestamps.
        n_train = len({q.tim for q in self.train_quads})
        n_valid = len({q.tim for q in self.valid_quads})

        if mode == "train":
            joint_quads = self.train_quads
            target_start = 0
            target_count = n_train
            warmup = 1
        elif mode == "valid":
            joint_quads = self.train_quads + self.valid_quads
            target_start = n_train
            target_count = n_valid
            warmup = 0
        else:
            joint_quads = self.train_quads + self.valid_quads + self.test_quads
            target_start = n_train + n_valid
            target_count = len({q.tim for q in self.test_quads})
            warmup = 0

        self.msg_graph = self._make_graph(joint_quads, add_inverse=self.add_inverse)
        self.joint_times = self.msg_graph.snapshot_times
        self.graph = self.msg_graph
        self.num_rels = self.msg_graph.num_rels
        self.target_indices = list(range(target_start + warmup, target_start + target_count))
        self.times = self.target_indices
        self._cached_time_interval: float | None = None

        if len(self.target_indices) == 0:
            raise ValueError(
                f"No usable samples for mode={mode}. "
                f"Check history_len={history_len}, dilate_len={dilate_len}, and split sizes."
            )

    def _index_training_novelty(self) -> None:
        """Opt-in label indexing for the historical P8.1 retrieval audit only."""
        if self.mode != "train":
            raise ValueError("Novelty labels are only defined for the training audit")
        graph = self.msg_graph
        s, r, o, t = graph.quadruples.numpy().T  # sorted chronologically
        keys = (s * self.num_rels + r) * self.num_nodes + o
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        novel = torch.from_numpy(t == t[first[inverse.reshape(-1)]])
        sizes = [snapshot.edge_attr.numel() for snapshot in graph.snapshots]
        # Sort distinct (r, o, snapshot) keys. The preceding distinct key must
        # have the same (r, o) and fall inside the K snapshots strictly before t.
        # Duplicates at t all use the same history and still count as separate rows.
        steps = len(sizes)
        step = np.repeat(np.arange(steps), sizes)
        events, inverse = np.unique((r * self.num_nodes + o) * steps + step, return_inverse=True)
        previous = events[:-1]
        current = events[1:]
        present = np.concatenate(([False], (current // steps == previous // steps)
                                  & (current - previous <= self.max_global_len)))
        # A novel triple cannot be in Same. Range also masks the subject itself.
        eligible = novel & torch.from_numpy((s != o) & present[inverse.reshape(-1)])
        counts = eligible.split(sizes)
        self.range_train_count = sum(int(counts[i].sum()) for i in self.target_indices)
        self.range_train_mean = self.range_train_count / len(self.target_indices)
        for snapshot, labels, mask in zip(graph.snapshots, novel.split(sizes), counts, strict=True):
            snapshot.retrieval_novel = labels
            snapshot.range_eligible = mask
            snapshot.range_train_mean = self.range_train_mean

    def _load_split(self, split: str, required: bool = True) -> list[Quadruple]:
        split_file = os.path.join(self.data_path, f"{split}.txt")
        if not os.path.exists(split_file):
            if required:
                raise FileNotFoundError(f"Required split file not found: {split_file}")
            return []
        data, _ = readers.load_quadruples(self.data_path, f"{split}.txt")
        return [Quadruple(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in data]

    def _make_graph(self, quadruples: list[Quadruple], add_inverse: bool) -> TemporalKnowledgeGraph:
        return TemporalKnowledgeGraph(
            quadruples=quadruples,
            num_nodes=self.num_nodes,
            num_rels=self.raw_num_rels,
            add_inverse=add_inverse,
        )

    def _get_history_indices(self, target_idx: int) -> list[int]:
        return [
            target_idx - k * self.dilate_len
            for k in range(self.history_len, 0, -1)
            if target_idx - k * self.dilate_len >= 0
        ]

    def estimate_time_interval(self) -> float:
        """Estimate canonical snapshot step size as median positive timestamp difference."""
        if self._cached_time_interval is not None:
            return self._cached_time_interval

        positive_diffs = [
            self.joint_times[i] - self.joint_times[i - 1]
            for i in range(1, len(self.joint_times))
            if self.joint_times[i] - self.joint_times[i - 1] > 0
        ]
        if not positive_diffs:
            raise ValueError(
                "Cannot determine time_interval: dataset requires at least two distinct timestamps."
            )

        interval = float(np.median(positive_diffs))
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError(f"Invalid time_interval: {interval}")

        self._cached_time_interval = interval
        return interval

    @property
    def time_interval(self) -> float:
        return self.estimate_time_interval()

    def get_readable_maps(self) -> tuple[dict[int, str], dict[int, str]]:
        return build_readable_maps(self)

    def __len__(self) -> int:
        return len(self.target_indices)

    def __getitem__(self, idx: int):
        target_idx = self.target_indices[idx]

        history_indices = self._get_history_indices(target_idx)
        history = [self.msg_graph.get_snapshot(i) for i in history_indices]

        target = self.msg_graph.get_snapshot(target_idx)
        target_quads = self.msg_graph.get_quadruples_at(target_idx)
        history_times = [self.joint_times[i] for i in history_indices]
        target_time = self.joint_times[target_idx]

        if target_idx <= self.max_global_len:
            global_start = 0
            global_len = target_idx
        else:
            global_start = target_idx - self.max_global_len
            global_len = self.max_global_len

        global_history = self.msg_graph.get_history(
            idx=target_idx,
            history_len=global_len,
            dilate_len=1,
        )
        global_history_times = self.joint_times[global_start:target_idx]

        return (
            history,
            target,
            target_quads,
            None,  # Keep the eight-field layout used by external snapshot diagnostics.
            history_times,
            target_time,
            global_history,
            global_history_times,
        )

    @staticmethod
    def collate_fn(batch):
        return tuple(list(column) for column in zip(*batch, strict=True))

    def get_loader(self, batch_size: int = 1, num_workers: int = 0) -> DataLoader:
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=(self.mode == "train"),
            num_workers=num_workers,
            collate_fn=self.collate_fn,
        )

    @classmethod
    def build_splits_and_update_config(cls, dataset_config: dict) -> tuple["TKGDataset", "TKGDataset | None", "TKGDataset"]:
        """Instantiate train/valid/test splits from `dataset_config` (loading files once) and populate metadata."""
        train_ds = cls(**dataset_config, mode="train")
        shared_splits = (train_ds.train_quads, train_ds.valid_quads, train_ds.test_quads)
        valid_ds = (
            cls(**dataset_config, mode="valid", _preloaded_splits=shared_splits)
            if train_ds.valid_quads
            else None
        )
        test_ds = cls(**dataset_config, mode="test", _preloaded_splits=shared_splits)

        dataset_config["raw_num_rels"] = train_ds.raw_num_rels
        dataset_config["num_times"] = train_ds.num_times
        dataset_config["time_interval"] = train_ds.time_interval
        return train_ds, valid_ds, test_ds

    def stat(self) -> str:
        return self.graph.stat(f"{self.dataset_name}-{self.mode}")

    def __str__(self) -> str:
        return self.stat()

    def __repr__(self) -> str:
        return self.stat()
