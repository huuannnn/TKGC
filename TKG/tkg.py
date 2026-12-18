from itertools import groupby
from typing import List
import os
import torch
from .quadruple import Quadruple

try:
    from torch_geometric.data import Data
except ImportError:
    class Data:
        """Lightweight fallback container when torch_geometric is unavailable."""

        def __init__(self, edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int):
            self.edge_index = edge_index
            self.edge_attr = edge_attr
            self.num_nodes = num_nodes


class ReadableTKG:
    def __init__(self, entity2id_path=None, relation2id_path=None):
        self.entity2id = self.load_vocab(entity2id_path)
        self.relation2id = self.load_vocab(relation2id_path)
        self.id2entity = {v: k for k, v in self.entity2id.items()}
        self.id2relation = {v: k for k, v in self.relation2id.items()}

    @staticmethod
    def load_vocab(path):
        if path is None or not os.path.exists(path):
            return {}
        vocab = {}
        with open(path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                try:
                    vocab[parts[0]] = int(parts[1])
                except ValueError:
                    print(f"[Warning] Skip malformed line {line_idx}: {line.strip()}")
        return vocab

    def add_inverse_relations(self, num_rels: int):
        for rel, idx in list(self.relation2id.items()):
            self.id2relation[idx + num_rels] = f"Inverse_{rel}"

    def quadruple_to_string(self, quadruple):
        if isinstance(quadruple, torch.Tensor):
            quadruple = Quadruple.from_tensor(quadruple)

        src = self.id2entity.get(quadruple.src, str(quadruple.src))
        rel = self.id2relation.get(quadruple.rel, str(quadruple.rel))
        dst = self.id2entity.get(quadruple.dst, str(quadruple.dst))

        return f"({src}) --[{rel}]--> ({dst}) @ t={quadruple.tim}"

    def snapshot_to_string(self, snapshot, max_lines=None):
        lines = [self.quadruple_to_string(row) for row in snapshot]
        if max_lines is not None:
            lines = lines[:max_lines]

        return "\n".join(lines)
      
class TemporalKnowledgeGraph:
    def __init__(self, quadruples: List, num_nodes: int, num_rels: int, add_inverse: bool = True):
        self.num_nodes = num_nodes
        self.raw_num_rels = num_rels
        self.add_inverse = add_inverse
        self.num_rels = num_rels * 2 if add_inverse else num_rels

        if not quadruples:
            self.quadruples = torch.empty((0, 4), dtype=torch.long)
            self.snapshots = []
            self.snapshot_times = []
            return

        if torch.is_tensor(quadruples):
            quads_t = quadruples.to(dtype=torch.long).clone()
        else:
            rows = [
                (int(q.src), int(q.rel), int(q.dst), int(q.tim))
                if hasattr(q, "src")
                else (int(q[0]), int(q[1]), int(q[2]), int(q[3]))
                for q in quadruples
            ]
            quads_t = torch.tensor(rows, dtype=torch.long)

        if add_inverse:
            inv_t = quads_t[:, [2, 1, 0, 3]].clone()
            inv_t[:, 1] += num_rels
            quads_t = torch.cat((quads_t, inv_t), dim=0)

        order = torch.argsort(quads_t[:, 3], stable=True)
        self.quadruples = quads_t[order].contiguous()
        self.snapshots, self.snapshot_times = self.build_snapshots(self.quadruples)

    def build_snapshots(self, quadruples_tensor: torch.Tensor):
        if quadruples_tensor.numel() == 0:
            return [], []

        unique_times, counts = torch.unique_consecutive(
            quadruples_tensor[:, 3], return_counts=True, return_inverse=False
        )
        snapshot_times = unique_times.tolist()
        num_snaps = len(snapshot_times)
        chunks = torch.split(quadruples_tensor, counts.tolist(), dim=0)

        # Build compact O(|E|) binary-search index for strictly causal (< cutoff_snap) relation-range counts
        ro_all = quadruples_tensor[:, 1] * self.num_nodes + quadruples_tensor[:, 2]
        u_ro, ro_inv = torch.unique(ro_all, return_inverse=True)
        n_uro = u_ro.numel()
        snap_ids_per_ev = torch.repeat_interleave(
            torch.arange(num_snaps, dtype=torch.long), counts
        )
        span = num_snaps + 1
        ro_base = torch.arange(n_uro, dtype=torch.long) * span
        ev_combo = torch.sort(ro_inv * span + snap_ids_per_ev).values.contiguous()
        ro_starts = torch.searchsorted(ev_combo, ro_base).contiguous()
        causal_range_index = {
            "u_rel": (u_ro // self.num_nodes).contiguous(),
            "u_dst": (u_ro % self.num_nodes).contiguous(),
            "ro_base": ro_base.contiguous(),
            "ev_combo": ev_combo,
            "ro_starts": ro_starts,
            "span": span,
        }

        snapshots = []
        seen_before = torch.zeros(self.num_nodes, dtype=torch.bool)
        for s_idx, chunk in enumerate(chunks):
            edge_index = torch.stack((chunk[:, 0], chunk[:, 2]), dim=0).contiguous()
            rel = chunk[:, 1].contiguous()
            snap = Data(edge_index=edge_index, edge_attr=rel, num_nodes=self.num_nodes)
            if edge_index.numel() > 0:
                seen_before[edge_index[0]] = True
                seen_before[edge_index[1]] = True
            # Cumulative entity visibility strictly through this snapshot (<= this snapshot's timestamp)
            snap.seen_entities_through = seen_before.clone()
            snap.snapshot_idx = s_idx
            snap.causal_range_index = causal_range_index
            snapshots.append(snap)
        return snapshots, snapshot_times

    def get_quadruples_at(self, idx: int) -> torch.Tensor:
        snapshot = self.snapshots[idx]
        tim = self.snapshot_times[idx]

        src = snapshot.edge_index[0]
        dst = snapshot.edge_index[1]
        rel = snapshot.edge_attr
        tim_col = torch.full_like(src, tim)

        return torch.stack([src, rel, dst, tim_col], dim=1)  # [E, 4]

    @property
    def num_snapshots(self):
        return len(self.snapshots)

    def get_snapshot(self, idx: int):
        return self.snapshots[idx]

    def get_history(self, idx: int, history_len: int, dilate_len: int):
        history_indices = [idx - i * dilate_len for i in range(history_len, 0, -1)]
        return [self.snapshots[i] for i in history_indices]

    def stat(self, name="Graph"):
        num_edges = [snapshot.edge_index.size(1) for snapshot in self.snapshots]
        return (
            f"[{name}] "
            f"Nodes: {self.num_nodes}, "
            f"Relations: {self.num_rels}, "
            f"Snapshots: {self.num_snapshots}, "
            f"Max edges: {max(num_edges)}, "
            f"Min edges: {min(num_edges)}"
        )

    def __str__(self):
        return self.stat()

    def __repr__(self):
        return self.stat()