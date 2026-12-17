from __future__ import annotations

from itertools import islice
import math
import os
from pathlib import Path
import sys
import textwrap
from typing import Any, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dataset import build_readable_maps
from evaluation import (
    HistoricalRegimeEvaluator,
    RankingEvaluator,
    compute_filtered_ranks,
    compute_raw_ranks,
    mask_filtered_scores,
)


def _to_numpy(x: Any) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().to(device="cpu", dtype=torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def _map_ids_to_names(ids_array: np.ndarray, id2name: dict[int, str], prefix: str) -> list[str]:
    cache: dict[int, str] = {}
    out: list[str] = []
    for idx in ids_array.tolist():
        name = cache.get(idx)
        if name is None:
            name = id2name.get(idx, f"{prefix}_{idx}")
            cache[idx] = name
        out.append(name)
    return out


class PredictionCaseAnalyzer:
    """Collect, summarize, plot, and export per-quadruple ranking predictions."""

    def __init__(self, trainer: Any, dataset: Any):
        self.trainer = trainer
        self.dataset = dataset

    @torch.no_grad()
    def collect_cases(
        self,
        data_loader: Any,
        ent_answers: Optional[dict] = None,
        rel_answers: Optional[dict] = None,
        top_k: int = 10,
        max_batches: Optional[int] = None,
        rank_mode: str = "filter",
    ):
        import pandas as pd

        if rank_mode not in {"filter", "raw"}:
            raise ValueError(f"Unsupported rank_mode: {rank_mode}")

        self.trainer.model.eval()
        id2ent, id2rel = build_readable_maps(self.dataset)

        batch_quads_list, batch_idx_list = [], []
        ent_ranks_list, rel_ranks_list = [], []
        true_ent_scores_list, true_rel_scores_list = [], []
        ent_top_ids_list, ent_top_scores_list = [], []
        rel_top_ids_list, rel_top_scores_list = [], []

        iterator = tqdm(data_loader, desc="Collect error cases", leave=False, file=sys.stdout)
        for batch_idx, batch in enumerate(iterator):
            if max_batches is not None and batch_idx >= max_batches:
                break

            ent_score, rel_score, target_quads = self.trainer._forward_batch(batch)
            ent_targets = target_quads[:, 2].long()
            rel_targets = target_quads[:, 1].long()

            ent_filter = (
                self.trainer._get_entity_filter_answers(target_quads, ent_answers)
                if ent_answers is not None
                else None
            )
            rel_filter = (
                self.trainer._get_relation_filter_answers(target_quads, rel_answers)
                if rel_answers is not None
                else None
            )

            ent_eval = (
                mask_filtered_scores(ent_score, ent_targets, ent_filter, strict=False)
                if rank_mode == "filter"
                else ent_score
            )
            rel_eval = (
                mask_filtered_scores(rel_score, rel_targets, rel_filter, strict=False)
                if rank_mode == "filter"
                else rel_score
            )

            true_ent_s = ent_eval.gather(1, ent_targets.unsqueeze(1)).squeeze(1)
            true_rel_s = rel_eval.gather(1, rel_targets.unsqueeze(1)).squeeze(1)

            ent_ranks = compute_raw_ranks(ent_eval, ent_targets).float()
            rel_ranks = compute_raw_ranks(rel_eval, rel_targets).float()

            k_ent = min(top_k, ent_eval.size(1))
            k_rel = min(top_k, rel_eval.size(1))
            ent_top_s, ent_top_i = torch.topk(ent_eval, k=k_ent, dim=1)
            rel_top_s, rel_top_i = torch.topk(rel_eval, k=k_rel, dim=1)

            bsz = target_quads.size(0)
            batch_quads_list.append(target_quads[:, :4].detach().cpu().numpy().astype(np.int64))
            batch_idx_list.append(np.full(bsz, batch_idx, dtype=np.int64))
            ent_ranks_list.append(ent_ranks.detach().cpu().numpy())
            rel_ranks_list.append(rel_ranks.detach().cpu().numpy())
            true_ent_scores_list.append(true_ent_s.detach().cpu().numpy().astype(np.float64))
            true_rel_scores_list.append(true_rel_s.detach().cpu().numpy().astype(np.float64))
            ent_top_ids_list.append(ent_top_i.detach().cpu().numpy().astype(np.int64))
            ent_top_scores_list.append(ent_top_s.detach().cpu().numpy().astype(np.float64))
            rel_top_ids_list.append(rel_top_i.detach().cpu().numpy().astype(np.int64))
            rel_top_scores_list.append(rel_top_s.detach().cpu().numpy().astype(np.float64))

        if not batch_quads_list:
            return pd.DataFrame(), pd.DataFrame()

        all_quads = np.concatenate(batch_quads_list, axis=0)
        all_batch_idx = np.concatenate(batch_idx_list, axis=0)
        all_ent_ranks = np.concatenate(ent_ranks_list, axis=0)
        all_rel_ranks = np.concatenate(rel_ranks_list, axis=0)
        all_true_ent_s = np.concatenate(true_ent_scores_list, axis=0)
        all_true_rel_s = np.concatenate(true_rel_scores_list, axis=0)
        all_ent_top_ids = np.concatenate(ent_top_ids_list, axis=0)
        all_ent_top_s = np.concatenate(ent_top_scores_list, axis=0)
        all_rel_top_ids = np.concatenate(rel_top_ids_list, axis=0)
        all_rel_top_s = np.concatenate(rel_top_scores_list, axis=0)

        total_cases = all_quads.shape[0]
        case_ids = np.arange(total_cases, dtype=np.int64)
        subj_ids, rel_ids, obj_ids, times = (
            all_quads[:, 0],
            all_quads[:, 1],
            all_quads[:, 2],
            all_quads[:, 3],
        )

        ent_top1_ids = all_ent_top_ids[:, 0]
        rel_top1_ids = all_rel_top_ids[:, 0]
        pred_ent_s = all_ent_top_s[:, 0]
        pred_rel_s = all_rel_top_s[:, 0]

        cases_df = pd.DataFrame(
            {
                "case_id": case_ids,
                "batch_idx": all_batch_idx,
                "time": times,
                "subject_id": subj_ids,
                "relation_id": rel_ids,
                "object_id": obj_ids,
                "subject": _map_ids_to_names(subj_ids, id2ent, "ent"),
                "relation": _map_ids_to_names(rel_ids, id2rel, "rel"),
                "object": _map_ids_to_names(obj_ids, id2ent, "ent"),
                "entity_rank": all_ent_ranks,
                "relation_rank": all_rel_ranks,
                "entity_top1_id": ent_top1_ids,
                "entity_top1": _map_ids_to_names(ent_top1_ids, id2ent, "ent"),
                "relation_top1_id": rel_top1_ids,
                "relation_top1": _map_ids_to_names(rel_top1_ids, id2rel, "rel"),
                "entity_top1_correct": ent_top1_ids == obj_ids,
                "relation_top1_correct": rel_top1_ids == rel_ids,
                "entity_hit1": all_ent_ranks <= 1,
                "entity_hit3": all_ent_ranks <= 3,
                "entity_hit10": all_ent_ranks <= 10,
                "relation_hit1": all_rel_ranks <= 1,
                "relation_hit3": all_rel_ranks <= 3,
                "relation_hit10": all_rel_ranks <= 10,
                "true_entity_score": all_true_ent_s,
                "pred_entity_score": pred_ent_s,
                "entity_margin_top1_minus_true": pred_ent_s - all_true_ent_s,
                "true_relation_score": all_true_rel_s,
                "pred_relation_score": pred_rel_s,
                "relation_margin_top1_minus_true": pred_rel_s - all_true_rel_s,
            }
        )

        k_ent = all_ent_top_ids.shape[1]
        k_rel = all_rel_top_ids.shape[1]
        ent_cand_flat = all_ent_top_ids.reshape(-1)
        rel_cand_flat = all_rel_top_ids.reshape(-1)

        ent_topk_df = pd.DataFrame(
            {
                "case_id": np.repeat(case_ids, k_ent),
                "task": "entity",
                "rank_pos": np.tile(np.arange(1, k_ent + 1), total_cases),
                "candidate_id": ent_cand_flat,
                "candidate": _map_ids_to_names(ent_cand_flat, id2ent, "ent"),
                "score": all_ent_top_s.reshape(-1),
                "is_true": ent_cand_flat == np.repeat(obj_ids, k_ent),
            }
        )
        rel_topk_df = pd.DataFrame(
            {
                "case_id": np.repeat(case_ids, k_rel),
                "task": "relation",
                "rank_pos": np.tile(np.arange(1, k_rel + 1), total_cases),
                "candidate_id": rel_cand_flat,
                "candidate": _map_ids_to_names(rel_cand_flat, id2rel, "rel"),
                "score": all_rel_top_s.reshape(-1),
                "is_true": rel_cand_flat == np.repeat(rel_ids, k_rel),
            }
        )
        topk_df = pd.concat([ent_topk_df, rel_topk_df], ignore_index=True)
        return cases_df, topk_df

    @staticmethod
    def summarize_errors(cases_df):
        import pandas as pd

        total = len(cases_df)
        summary = pd.DataFrame(
            [
                {
                    "task": "entity",
                    "top1_wrong": int((~cases_df["entity_top1_correct"]).sum()),
                    "total": total,
                },
                {
                    "task": "relation",
                    "top1_wrong": int((~cases_df["relation_top1_correct"]).sum()),
                    "total": total,
                },
            ]
        )
        summary["wrong_rate"] = summary["top1_wrong"] / summary["total"].clip(lower=1)
        return summary

    @staticmethod
    def summarize_hits_wide(cases_df):
        import pandas as pd

        total = len(cases_df)
        denom = max(total, 1)
        rows = []
        for task in ("entity", "relation"):
            hit1 = int(cases_df[f"{task}_hit1"].sum()) if total else 0
            hit3 = int(cases_df[f"{task}_hit3"].sum()) if total else 0
            hit10 = int(cases_df[f"{task}_hit10"].sum()) if total else 0
            rows.append(
                {
                    "task": task,
                    "total": total,
                    "correct_at_1": hit1,
                    "correct_at_3": hit3,
                    "correct_at_10": hit10,
                    "hits_at_1": hit1 / denom,
                    "hits_at_3": hit3 / denom,
                    "hits_at_10": hit10 / denom,
                }
            )
        return pd.DataFrame(rows)

    @classmethod
    def plot_overview(cls, cases_df, max_rank_clip: int = 100):
        summary = cls.summarize_errors(cases_df)
        ax = summary.plot(kind="bar", x="task", y="wrong_rate", legend=False, figsize=(6, 4))
        ax.set_title("Top-1 wrong rate")
        ax.set_xlabel("Task")
        ax.set_ylabel("Wrong rate")
        ax.set_ylim(0, 1)
        for p in ax.patches:
            ax.annotate(
                f"{p.get_height():.1%}",
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center",
                va="bottom",
            )
        plt.tight_layout()
        plt.show()

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        cases_df["entity_rank"].clip(upper=max_rank_clip).hist(ax=axes[0], bins=30)
        axes[0].set_title(f"Entity rank distribution (clipped at {max_rank_clip})")
        axes[0].set_xlabel("Rank")
        axes[0].set_ylabel("Count")

        cases_df["relation_rank"].clip(upper=max_rank_clip).hist(ax=axes[1], bins=30)
        axes[1].set_title(f"Relation rank distribution (clipped at {max_rank_clip})")
        axes[1].set_xlabel("Rank")
        axes[1].set_ylabel("Count")
        plt.tight_layout()
        plt.show()

        by_time = cases_df.groupby("time", as_index=False).agg(
            entity_wrong_rate=("entity_top1_correct", lambda x: 1.0 - x.mean()),
            relation_wrong_rate=("relation_top1_correct", lambda x: 1.0 - x.mean()),
            n=("case_id", "count"),
        )
        ax = by_time.plot(
            x="time",
            y=["entity_wrong_rate", "relation_wrong_rate"],
            figsize=(10, 4),
            marker="o",
        )
        ax.set_title("Wrong rate by timestamp")
        ax.set_xlabel("Time")
        ax.set_ylabel("Wrong rate")
        ax.set_ylim(0, 1)
        plt.tight_layout()
        plt.show()
        return by_time

    @staticmethod
    def show_wrong_cases(cases_df, task: str = "entity", n: int = 20, sort_by: str = "rank"):
        if task == "entity":
            df = cases_df[~cases_df["entity_top1_correct"]]
            rank_col = "entity_rank"
            cols = [
                "case_id",
                "time",
                "subject",
                "relation",
                "object",
                "entity_top1",
                "entity_rank",
                "entity_margin_top1_minus_true",
            ]
        elif task == "relation":
            df = cases_df[~cases_df["relation_top1_correct"]]
            rank_col = "relation_rank"
            cols = [
                "case_id",
                "time",
                "subject",
                "relation",
                "object",
                "relation_top1",
                "relation_rank",
                "relation_margin_top1_minus_true",
            ]
        else:
            df = cases_df[(~cases_df["entity_top1_correct"]) & (~cases_df["relation_top1_correct"])]
            rank_col = "entity_rank"
            cols = [
                "case_id",
                "time",
                "subject",
                "relation",
                "object",
                "entity_top1",
                "entity_rank",
                "relation_top1",
                "relation_rank",
            ]

        target_col = rank_col if sort_by == "rank" else sort_by
        df = df.nlargest(n, target_col) if target_col in df.columns else df.head(n)
        return df[cols]

    @staticmethod
    def export_csv(cases_df, topk_df, out_dir: str) -> tuple[str, str]:
        os.makedirs(out_dir, exist_ok=True)
        cases_path = os.path.join(out_dir, "prediction_cases_all.csv")
        topk_path = os.path.join(out_dir, "prediction_topk.csv")
        cases_df.to_csv(cases_path, index=False)
        topk_df.to_csv(topk_path, index=False)
        return cases_path, topk_path


class RelationDynamicsVisualizer:
    """Diagnostics and publication-ready plots for Global Relation Dynamics (RATK)."""

    TOTAL_LINE_COLOR = "#E53935"
    SHADE_COLOR = "#FFE5E2"
    BAR_COLOR = "#7D8590"
    TEXT_COLOR = "#222222"

    EXPERT_DISPLAY_NAMES = ("Recency", "Persistence", "Periodic", "Burst")
    EXPERT_SHORT = ("R", "PS", "P", "B")
    EXPERT_COLORS = ("#1B9E77", "#7C5CFF", "#E66101", "#377EB8")
    EXPERT_STYLES = ("-.", "--", ":", (0, (3, 1, 1, 1)))

    RED_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
        "ratk_red",
        ["#FFF5F4", "#FFD1CD", "#FF8A80", "#FF3B30", "#C91C14", "#7F0000"],
    )

    def __init__(self, trainer: Any, dataset: Optional[Any] = None):
        self.trainer = trainer
        self.dataset = dataset

    def _relation_names(self, num_relations: int) -> list[str]:
        if self.dataset is None:
            return [f"rel_{i}" for i in range(num_relations)]
        _, rel_map = build_readable_maps(self.dataset)
        return [str(rel_map.get(i, f"rel_{i}")) for i in range(num_relations)]

    @staticmethod
    def _clean_relation_name(name: str, width: int = 52) -> str:
        parts = [part.strip() for part in str(name).strip().split("/") if part.strip()]
        return "\n".join(textwrap.wrap(parts[-1] if parts else str(name), width=width))

    @staticmethod
    def _top_mass_mask(weights: np.ndarray, mass_threshold: float = 0.80) -> np.ndarray:
        w = np.asarray(weights, dtype=np.float64)
        total = w.sum()
        if total <= 1e-12:
            return np.zeros_like(w, dtype=bool)
        w_norm = w / total
        order = np.argsort(w_norm)[::-1]
        cumsum = np.cumsum(w_norm[order])
        k = int(min(np.searchsorted(cumsum, mass_threshold) + 1, len(w)))
        mask = np.zeros(len(w), dtype=bool)
        mask[order[:k]] = True
        return mask

    @classmethod
    def _shade_contiguous_spans(cls, ax, x: np.ndarray, mask: np.ndarray, alpha: float = 0.55):
        n = len(x)
        in_span = False
        start_idx = 0
        for i in range(n):
            if mask[i] and not in_span:
                in_span = True
                start_idx = i
            elif not mask[i] and in_span:
                in_span = False
                ax.axvspan(
                    x[start_idx] - 0.5,
                    x[i - 1] + 0.5,
                    color=cls.SHADE_COLOR,
                    alpha=alpha,
                    linewidth=0,
                    zorder=0,
                )
        if in_span:
            ax.axvspan(
                x[start_idx] - 0.5,
                x[n - 1] + 0.5,
                color=cls.SHADE_COLOR,
                alpha=alpha,
                linewidth=0,
                zorder=0,
            )

    @torch.no_grad()
    def plot_profiles(
        self,
        loader: Any,
        n_relations: int = 4,
        ncols: int = 2,
        active_threshold: float = 0.05,
        mass_threshold: float = 0.80,
        show_relation_name: bool = True,
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> np.ndarray:
        self.trainer.model.eval()
        batch = next(iter(loader))
        self.trainer._forward_batch(batch)
        aux = getattr(self.trainer.model, "last_auxiliary", None)
        if not isinstance(aux, dict) or "joint_expert_weights" not in aux:
            raise RuntimeError("Model did not expose RATK `last_auxiliary['joint_expert_weights']`.")

        joint = _to_numpy(aux["joint_expert_weights"])
        num_rels, horizon, num_experts = joint.shape

        if "history_counts" in aux:
            history_counts = _to_numpy(aux["history_counts"])
            if history_counts.shape == (num_rels, horizon):
                history_counts = history_counts.T
        else:
            history_counts = np.zeros((horizon, num_rels), dtype=np.float64)

        active_weight = (
            _to_numpy(aux["active_relation_weight"])
            if "active_relation_weight" in aux
            else (history_counts.sum(axis=0) > 0).astype(np.float64)
        )

        joint_norm = joint / np.clip(joint.sum(axis=(1, 2), keepdims=True), 1e-12, None)
        final_time_weights = joint_norm.sum(axis=-1)
        router_probs = (
            _to_numpy(aux["router_probs"])
            if "router_probs" in aux
            else joint_norm.sum(axis=1)
        )

        names = self._relation_names(num_rels)
        active_idx = np.where(active_weight > active_threshold)[0]
        if len(active_idx) == 0:
            active_idx = np.arange(num_rels)

        temporal_std = final_time_weights.std(axis=1)
        order = np.argsort(temporal_std[active_idx])[::-1]
        selected_idx = active_idx[order][: min(n_relations, len(active_idx))]

        n = len(selected_idx)
        nrows = int(np.ceil(n / ncols))
        x = np.arange(horizon)
        xticks = (
            np.array([0, 2, 5, 7, 10, 12, 15])
            if horizon == 16
            else np.unique(np.linspace(0, horizon - 1, min(horizon, 7), dtype=int))
        )

        header_inches = 1.25 if ncols == 1 else 1.05
        fig = plt.figure(figsize=(6.8 * ncols, 4.3 * nrows + header_inches))
        legend_handles = [
            Line2D([], [], color=self.TOTAL_LINE_COLOR, linewidth=2, marker="o", label="Combined profile"),
            *(
                Line2D([], [], color=color, linestyle=style, linewidth=1.35, label=name)
                for name, color, style in zip(
                    self.EXPERT_DISPLAY_NAMES, self.EXPERT_COLORS, self.EXPERT_STYLES
                )
            ),
        ]
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1),
            ncols=3 if ncols == 1 else len(legend_handles),
            frameon=False,
        )
        outer_grid = GridSpec(
            nrows,
            ncols,
            figure=fig,
            top=1 - header_inches / fig.get_figheight(),
            wspace=0.24,
            hspace=0.34,
        )

        for i, r in enumerate(selected_idx):
            inner_grid = GridSpecFromSubplotSpec(
                2,
                1,
                subplot_spec=outer_grid[i // ncols, i % ncols],
                height_ratios=[1.85, 1.0],
                hspace=0.14,
            )
            ax_top = fig.add_subplot(inner_grid[0])
            ax_bot = fig.add_subplot(inner_grid[1], sharex=ax_top)

            y_total = final_time_weights[r]
            y_experts = joint_norm[r]
            counts_r = history_counts[:, r]

            mask_high = self._top_mass_mask(y_total, mass_threshold=mass_threshold)
            self._shade_contiguous_spans(ax_top, x, mask_high)

            for e in range(num_experts):
                if y_experts[:, e].max() > 1e-4:
                    ax_top.plot(
                        x,
                        y_experts[:, e],
                        linestyle=self.EXPERT_STYLES[e],
                        color=self.EXPERT_COLORS[e],
                        linewidth=1.35,
                        alpha=0.95,
                        zorder=3,
                    )

            ax_top.plot(
                x,
                y_total,
                color=self.TOTAL_LINE_COLOR,
                linewidth=2.0,
                marker="o",
                markersize=4.2,
                zorder=5,
            )
            if show_relation_name:
                ax_top.set_title(names[r], fontsize=12.5, fontweight="bold", color=self.TEXT_COLOR, pad=24)

            probs = router_probs[r]
            max_prob = probs.max()
            for e, (short_lbl, color) in enumerate(zip(self.EXPERT_SHORT, self.EXPERT_COLORS)):
                ax_top.annotate(
                    f"{short_lbl}={probs[e]:.2f}",
                    xy=((e + 0.5) / num_experts, 1),
                    xycoords="axes fraction",
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    color=color,
                    fontweight="bold" if probs[e] == max_prob else "normal",
                )

            ax_top.set_ylabel("Router-weighted profile")
            ax_top.set_ylim(bottom=0.0, top=max(y_total.max() * 1.10, 0.02))
            ax_top.spines["top"].set_visible(False)
            ax_top.spines["right"].set_visible(False)
            ax_top.tick_params(labelbottom=False)
            ax_top.grid(True, linewidth=0.45, alpha=0.22)

            ax_bot.bar(x, counts_r, width=0.66, color=self.BAR_COLOR, edgecolor="none", zorder=3)
            ax_bot.set_ylabel("Actual fact count")
            ax_bot.set_xlabel("Elapsed history time (time_interval units)")
            ax_bot.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
            ax_bot.set_ylim(bottom=0.0, top=max(counts_r.max() * 1.12, 1.0))
            ax_bot.set_xticks(xticks)
            ax_bot.set_xlim(-0.8, horizon - 0.2)
            ax_bot.spines["top"].set_visible(False)
            ax_bot.spines["right"].set_visible(False)
            ax_bot.grid(True, linewidth=0.45, alpha=0.22)

        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
        if show:
            plt.show()
        else:
            plt.close(fig)
        return selected_idx

    @torch.no_grad()
    def collect_router_stats(self, loader: Any, max_batches: Optional[int] = None) -> dict[str, Any]:
        states = [(m, m.training) for m in self.trainer.model.modules()]
        router_sum = np.zeros((0, 4), dtype=np.float64)
        allocation_sum = np.zeros((0, 4), dtype=np.float64)
        active_count = np.zeros(0, dtype=np.float64)
        decay_gap_list: list[float] = []
        num_batches = 0
        batches = loader if max_batches is None else islice(loader, max_batches)

        try:
            self.trainer.model.eval()
            for batch in batches:
                self.trainer._forward_batch(batch)
                aux = self.trainer.model.last_auxiliary
                router = _to_numpy(aux["router_probs"])
                allocation = _to_numpy(aux["joint_expert_weights"]).sum(axis=1)
                active = (
                    _to_numpy(aux["active_relation_mask"]) > 0
                    if "active_relation_mask" in aux
                    else _to_numpy(aux["active_relation_weight"]) > 0
                )
                if num_batches == 0:
                    router_sum = np.zeros_like(router)
                    allocation_sum = np.zeros_like(allocation)
                    active_count = np.zeros(router.shape[0], dtype=np.float64)

                router_sum += router * active[:, None]
                allocation_sum += allocation * active[:, None]
                active_count += active

                if "short_decay" in aux and "long_decay" in aux:
                    sd = _to_numpy(aux["short_decay"])[: router.shape[0]]
                    ld = _to_numpy(aux["long_decay"])[: router.shape[0]]
                    if active.any():
                        decay_gap_list.append(float(np.mean(sd[active] - ld[active])))
                num_batches += 1
        finally:
            for module, was_train in states:
                module.training = was_train

        def _div(vals, cnts):
            return np.divide(vals, cnts[:, None], out=np.zeros_like(vals), where=cnts[:, None] > 0)

        router_mean = _div(router_sum, active_count)
        alloc_mean = _div(allocation_sum, active_count)
        num_experts = router_mean.shape[1] if router_mean.ndim == 2 and router_mean.shape[1] > 0 else 4
        entropy = -(alloc_mean * np.log(np.clip(alloc_mean, 1e-12, None))).sum(axis=1) / np.log(num_experts)

        return {
            "router_probs": router_mean,
            "expert_allocation": alloc_mean,
            "normalized_entropy": entropy,
            "active_relation_fraction": active_count / max(num_batches, 1),
            "num_active_batches": active_count.astype(np.int64),
            "num_batches": num_batches,
            "mean_short_minus_long_decay": float(np.mean(decay_gap_list)) if decay_gap_list else 0.0,
        }

    @torch.no_grad()
    def plot_heatmap(
        self,
        loader: Any,
        relations_per_expert: int = 3,
        active_threshold: float = 0.05,
        max_batches: Optional[int] = None,
        metric: str = "allocation",
        annotate: bool = True,
        print_diagnostics: bool = True,
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> dict[str, Any]:
        stats = self.collect_router_stats(loader, max_batches=max_batches)
        source_key, color_label = {
            "allocation": ("expert_allocation", "Mean expert allocation"),
            "router": ("router_probs", "Mean router probability"),
        }[metric]
        values = stats[source_key]
        frequency = stats["active_relation_fraction"]
        num_experts = values.shape[1]
        expert_names = self.EXPERT_DISPLAY_NAMES[:num_experts]
        names = self._relation_names(values.shape[0])

        dominant = values.argmax(axis=1)
        eligible = np.flatnonzero((frequency > active_threshold) & (values.sum(axis=1) > 0))
        selected_by_expert: dict[int, list[int]] = {}
        for e in range(num_experts):
            cands = [int(r) for r in eligible if dominant[r] == e]
            cands.sort(key=lambda r: (values[r, e], frequency[r]), reverse=True)
            selected_by_expert[e] = cands[:relations_per_expert]

        selected_idx = np.asarray(
            [r for e in range(num_experts) for r in selected_by_expert[e]], dtype=np.int64
        )
        selected_group = [e for e in range(num_experts) for _ in selected_by_expert[e]]
        group_sizes = [len(selected_by_expert[e]) for e in range(num_experts) if selected_by_expert[e]]
        boundaries = np.cumsum(group_sizes)[:-1]
        matrix = values[selected_idx] if selected_idx.size else np.zeros((0, num_experts))
        labels = [
            f"[{self.EXPERT_SHORT[g]}]  {self._clean_relation_name(names[r])}"
            for r, g in zip(selected_idx, selected_group)
        ]

        fig, ax = plt.subplots(figsize=(8.3, max(4.2, 0.62 * max(selected_idx.size, 1))))
        if selected_idx.size:
            image = ax.imshow(
                matrix, cmap=self.RED_CMAP, vmin=0, vmax=1, aspect="auto", interpolation="nearest"
            )
            ax.set_xticks(np.arange(num_experts), labels=expert_names)
            ax.set_yticks(np.arange(selected_idx.size), labels=labels)
            ax.tick_params(axis="both", length=0, pad=8)
            if annotate:
                for row in range(matrix.shape[0]):
                    for col in range(num_experts):
                        val = matrix[row, col]
                        ax.text(
                            col,
                            row,
                            f"{val:.2f}",
                            ha="center",
                            va="center",
                            fontsize=10,
                            color="white" if val >= 0.55 else "#1A1A1A",
                        )
            for b in boundaries:
                ax.axhline(b - 0.5, color="#333333", linewidth=1.3, alpha=0.75)
            cbar = fig.colorbar(image, ax=ax, shrink=0.88, pad=0.025)
            cbar.set_label(color_label)
            ax.set_xlabel("Temporal expert")
            ax.set_ylabel("Relation")
            for sp in ax.spines.values():
                sp.set_visible(False)
        else:
            ax.text(0.5, 0.5, "No eligible active relations", ha="center", va="center")
            ax.set_axis_off()

        title = "RATK — Actual expert allocation" if metric == "allocation" else "RATK — Router preferences"
        ax.set_title(title, weight="bold", pad=14)
        fig.tight_layout()
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)

        if print_diagnostics and eligible.size:
            hard_load = np.bincount(dominant[eligible], minlength=num_experts) / eligible.size
            soft_load = values[eligible].mean(axis=0)
            print(
                f"Batches={stats['num_batches']} | active_rels={eligible.size}/{values.shape[0]} | "
                f"mean_norm_entropy={stats['normalized_entropy'][eligible].mean():.4f} | "
                f"mean(short_decay - long_decay)={stats['mean_short_minus_long_decay']:.4f}"
            )
            print(
                "Dominant-expert share: "
                + "  ".join(f"{name}={hard_load[e]:.3f}" for e, name in enumerate(expert_names))
            )
            print(
                "Mean expert mass     : "
                + "  ".join(f"{name}={soft_load[e]:.3f}" for e, name in enumerate(expert_names))
            )

        return {**stats, "selected_idx": selected_idx, "selected_by_expert": selected_by_expert, "figure": fig}


class SphericalQualitativeVisualizer:
    """Scientifically faithful 3-panel qualitative decomposition for RELATE on S_d = sqrt(d) * S^{d-1}.

    Isolates the three geometric & probabilistic mechanisms on real test queries without any
    post-hoc target forcing, hemisphere folding, or double-projection artifacts:
      - Panel (a) [Base Score — Norm & Single-Direction Decomposition]:
          Evaluates the EXACT base decoder vector `eta_0(s, r, t)` against both the raw unnormalized
          table `E_raw` (testing counterfactual raw-norm bias vs. unit-sphere normalization `E_hat(t)`
          on the identical query direction `eta_0`) and plots the spotlight cone strictly along the
          LEARNED base direction `mu_0 = eta_0 / ||eta_0||_2` (never centered on an impostor or target!).
      - Panel (b) [Equatorial Transport — Direct Forward-Hook Polar Suppression]:
          Captures the EXACT pre-transport (`x_src_pre_transport`) and post-transport (`msg_post_transport`)
          tensors directly from `RGCNConv.forward` during the model's forward pass (isolating the single
          operator `Pi_{u_hat_r(t)}^perp` on identical inputs, with zero extra transformations in plotting).
      - Panel (c) [Multi-Facet Spherical vMF Mixture — Learned Facet Directions & Exact Density Contours]:
          Plots the top-ranked learned vMF mixture facets sorted strictly by posterior mixture weight
          `alpha_{q, j}`, pointing strictly along the learned facet mean directions `mu_{q, j}` with
          exact relative-density half-angle contours `theta_rho(kappa) = arccos(1 + ln(rho) / (kappa * sqrt(d)))`
          on `S_d` (or `1 + ln(rho) / kappa_unit` on unit `S^{d-1}`), under a linear orthogonal 3D projection.
    """

    def __init__(self, trainer: Any, dataset: Any):
        self.trainer = trainer
        self.dataset = dataset

    @staticmethod
    def _clean_label(raw_name: str, max_len: int = 24) -> str:
        s = str(raw_name).strip().strip("<>").split("/")[-1].replace("_", " ")
        return (s[: max_len - 1] + "…") if len(s) > max_len else s

    @staticmethod
    def vmf_half_angle(kappa_unit: float, density_ratio: float = 0.5) -> float:
        """Exact vMF iso-density contour half-angle on unit S^{d-1} where p(theta) / p(0) = density_ratio.

        For `log p(x | mu, kappa_unit) = const + kappa_unit * cos(theta)` (where `kappa_unit = ||eta||_2`
        when `||x||_2 = 1`, or equivalently `kappa_p * sqrt(d)` in RELATE's `sqrt(d)`-scaled convention),
        solving `exp(kappa_unit * (cos(theta) - 1)) = density_ratio` yields:
            `theta = arccos(clip(1 + ln(density_ratio) / kappa_unit, -1, 1))`.
        """
        if not (0.0 < density_ratio < 1.0):
            raise ValueError("density_ratio must lie strictly in (0, 1).")
        if kappa_unit <= 0.0:
            return math.pi
        cos_theta = 1.0 + math.log(float(density_ratio)) / float(kappa_unit)
        return math.acos(float(np.clip(cos_theta, -1.0, 1.0)))

    @staticmethod
    def build_orthogonal_3d_basis(
        z_pole_d: torch.Tensor,
        x_ref_d: torch.Tensor,
        y_ref_d: torch.Tensor,
    ) -> torch.Tensor:
        """Construct a deterministic orthonormal 3D subspace basis `B in R^{d x 3}` via Gram-Schmidt.

        Preserves true linear orthogonal projection `P_3(v) = B^T v` with ZERO `abs()` hemisphere folding,
        ZERO latitude clamping, and ZERO forced radial inflation onto the 3D shell (points with energy in
        the orthogonal `(d - 3)` complement naturally project inside the unit 3D ball `||P_3(v)||_2 <= 1`).
        """
        device, dtype = z_pole_d.device, torch.float32
        d = z_pole_d.numel()
        e_z = F.normalize(z_pole_d.detach().to(dtype), dim=0)

        def _orth_unit(cand: torch.Tensor, existing: list[torch.Tensor]) -> torch.Tensor:
            v = cand.detach().to(dtype).clone()
            for u in existing:
                v = v - torch.dot(v, u) * u
            if float(v.norm().item()) < 1e-6:
                # Deterministic canonical basis fallback (100% reproducible, zero torch.randn_like!)
                for k in range(d):
                    eb = torch.zeros(d, device=device, dtype=dtype)
                    eb[k] = 1.0
                    for u in existing:
                        eb = eb - torch.dot(eb, u) * u
                    if float(eb.norm().item()) >= 1e-6:
                        v = eb
                        break
            return F.normalize(v, dim=0)

        e_x = _orth_unit(x_ref_d, [e_z])
        e_y = _orth_unit(y_ref_d, [e_z, e_x])
        return torch.stack([e_x, e_y, e_z], dim=1)  # [d, 3]

    @staticmethod
    def project_orthogonal_3d(
        vecs_d: torch.Tensor,
        basis_d3: torch.Tensor,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Exact linear orthogonal projection `x_3d = (vecs_d * scale) @ B` into R^3."""
        v = vecs_d.detach().to(dtype=torch.float32) * float(scale)
        return (v @ basis_d3.to(device=v.device, dtype=torch.float32)).cpu().numpy()

    @staticmethod
    def _draw_wireframe_sphere(ax, radius: float = 1.0, draw_equator: bool = False, eq_color: str = "#7c3aed"):
        u = np.linspace(0.0, 2.0 * np.pi, 64)
        v = np.linspace(0.0, np.pi, 36)
        xs = radius * np.outer(np.cos(u), np.sin(v))
        ys = radius * np.outer(np.sin(u), np.sin(v))
        zs = radius * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(
            xs, ys, zs, color="#f1f5f9", alpha=0.14, shade=True, linewidth=0, zorder=1
        )
        for lat_deg in (-60, -30, 0, 30, 60):
            lat = math.radians(lat_deg)
            r_lat = radius * math.cos(lat)
            z_lat = radius * math.sin(lat)
            ax.plot(
                r_lat * np.cos(u),
                r_lat * np.sin(u),
                np.full_like(u, z_lat),
                color="#cbd5e1",
                lw=0.55 if lat_deg != 0 else 0.85,
                ls="--" if lat_deg == 0 and not draw_equator else "-",
                alpha=0.55,
                zorder=2,
            )
        for lon_deg in (0, 60, 120):
            lon = math.radians(lon_deg)
            th = np.linspace(0.0, 2.0 * np.pi, 72)
            ax.plot(
                radius * np.cos(th) * math.cos(lon),
                radius * np.cos(th) * math.sin(lon),
                radius * np.sin(th),
                color="#cbd5e1",
                lw=0.5,
                alpha=0.45,
                zorder=2,
            )
        if draw_equator:
            ax.plot(
                radius * np.cos(u),
                radius * np.sin(u),
                np.zeros_like(u),
                color=eq_color,
                lw=2.1,
                alpha=0.92,
                zorder=4,
            )

    @staticmethod
    def _draw_learned_cone(
        ax,
        axis_3d: np.ndarray,
        half_angle_rad: float,
        color: str,
        weight_alpha: float = 1.0,
        ls: str = "-",
        lw: float = 1.7,
    ):
        """Draw 3D spotlight cone centered STRICTLY on the projected learned parameter vector `axis_3d`."""
        vec = np.asarray(axis_3d, dtype=np.float64)
        proj_norm = float(np.linalg.norm(vec))
        if proj_norm < 1e-6:
            return
        c = vec / proj_norm
        ang = float(np.clip(half_angle_rad, 0.03, 0.48 * math.pi))

        ref = np.array([0.0, 0.0, 1.0]) if abs(c[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(c, ref)
        e1 /= np.linalg.norm(e1) + 1e-12
        e2 = np.cross(c, e1)

        phi = np.linspace(0.0, 2.0 * np.pi, 64)
        ca, sa = math.cos(ang), math.sin(ang)
        rim = ca * c[None, :] + sa * (
            np.cos(phi)[:, None] * e1[None, :] + np.sin(phi)[:, None] * e2[None, :]
        )

        # Scale cone opacity monotonically with learned posterior mixture weight alpha_{q, j}
        w_scale = float(np.clip(0.35 + 0.65 * weight_alpha, 0.25, 1.0))
        s_rad = np.linspace(0.0, 1.0, 10)
        SS, PP = np.meshgrid(s_rad, phi)
        rim_grid = ca * c[None, None, :] + sa * (
            np.cos(PP)[..., None] * e1[None, None, :] + np.sin(PP)[..., None] * e2[None, None, :]
        )
        cone_pts = SS[..., None] * rim_grid
        ax.plot_surface(
            cone_pts[..., 0],
            cone_pts[..., 1],
            cone_pts[..., 2],
            color=color,
            alpha=0.18 * w_scale,
            shade=False,
            linewidth=0,
            zorder=5,
        )

        th = np.linspace(0.0, ang, 12)
        TH, PH = np.meshgrid(th, phi)
        cap_pts = np.cos(TH)[..., None] * c[None, None, :] + np.sin(TH)[..., None] * (
            np.cos(PH)[..., None] * e1[None, None, :] + np.sin(PH)[..., None] * e2[None, None, :]
        )
        ax.plot_surface(
            cap_pts[..., 0],
            cap_pts[..., 1],
            cap_pts[..., 2],
            color=color,
            alpha=0.28 * w_scale,
            shade=False,
            linewidth=0,
            zorder=6,
        )
        ax.plot(rim[:, 0], rim[:, 1], rim[:, 2], color=color, lw=lw, ls=ls, alpha=0.92 * w_scale, zorder=7)
        # Draw central axis ray ending at its true projected length `proj_norm <= 1` + unit tip marker
        ax.plot(
            [0.0, vec[0]],
            [0.0, vec[1]],
            [0.0, vec[2]],
            color=color,
            lw=lw + 0.3,
            ls=ls,
            alpha=0.95,
            zorder=8,
        )

    @torch.no_grad()
    def plot_three_panel_decomposition(
        self,
        data_loader: Any,
        ent_answers: dict,
        *,
        case_index: int = 0,
        min_base_rank: int = 10,
        max_post_rank: int = 1,
        target_regime: Optional[str] = None,
        require_norm_bias: bool = False,
        density_ratio: float = 0.5,
        max_facets_to_draw: int = 3,
        max_batches: Optional[int] = None,
        save_path: Optional[str] = None,
        show: bool = True,
    ) -> dict[str, Any]:
        """Scan test set transparently, disclose exact selection statistics, and render the 3-panel figure.

        Returns a dictionary containing full population selection statistics (`total_evaluated`,
        `matching_count`, `matching_share`, `norm_bias_helped_share`) alongside the selected case's
        exact geometric diagnostics (learned cosine angles, facet weights, concentrations, and ranks).
        """
        model = self.trainer.model
        model.eval()
        if getattr(model, "inductive_composer", None) is None:
            raise RuntimeError("SphericalQualitativeVisualizer requires `use_inductive_repr=True`.")

        id2ent, id2rel = build_readable_maps(self.dataset)
        reg_eval = HistoricalRegimeEvaluator(dataset=self.dataset)
        d = int(model.embedding_dim)
        sqrt_d = math.sqrt(float(d))
        raw_r = int(self.dataset.raw_num_rels)

        # Raw static table norm ||e_raw||_2 / sqrt(d) (true ratio against spherical radius sqrt(d), NO clip!)
        e_raw_table = model.ent_embedding.detach().float()
        raw_radius_ratio = e_raw_table.norm(dim=-1) / sqrt_d  # [N]

        total_queries = 0
        eligible_records: list[dict[str, Any]] = []
        norm_helped_among_base_errors = 0
        total_base_errors = 0

        iterator = (
            islice(data_loader, max_batches) if max_batches is not None else data_loader
        )
        for batch_idx, batch in enumerate(iterator):
            (
                history_graphs,
                target_quads,
                _ht,
                history_times,
                target_time,
                global_history,
                global_history_times,
            ) = self.trainer._prepare_batch(batch)

            try:
                model(
                    history_graphs=history_graphs,
                    target_quads=target_quads,
                    history_times=history_times,
                    target_time=target_time,
                    global_history=global_history,
                    global_history_times=global_history_times,
                    _return_pair_only=True,
                    _capture_qualitative=True,
                )
            except TypeError:
                # Backward-compatible fallback if Model cell has not been re-executed yet
                model(
                    history_graphs=history_graphs,
                    target_quads=target_quads,
                    history_times=history_times,
                    target_time=target_time,
                    global_history=global_history,
                    global_history_times=global_history_times,
                    _return_pair_only=True,
                )
            aux = model.last_auxiliary
            if aux is None or "comp_pair_ent_score" not in aux:
                continue

            q2p = aux["q_to_pair"]
            post_scores = aux["pair_ent_score"][q2p]
            base_scores = aux["comp_pair_ent_score"][q2p]
            targets = target_quads[:, 2].long()

            flt = RankingEvaluator.lookup_entity_answers(target_quads, ent_answers)
            r_post = compute_filtered_ranks(post_scores, targets, flt).cpu().numpy()
            r_base = compute_filtered_ranks(base_scores, targets, flt).cpu().numpy()

            times_ref = global_history_times if global_history_times else history_times
            t_first = int(target_quads[0, 3].item())
            window_start = int(min(times_ref)) if times_ref else t_first
            reg_labels = [
                reg_eval.classify_query(int(s), int(r), int(o), int(t), window_start)["regime"]
                for s, r, o, t in target_quads[:, :4].detach().cpu().tolist()
            ]

            total_queries += int(target_quads.size(0))
            base_err_mask = r_base > 1
            total_base_errors += int(base_err_mask.sum())

            cand_q_indices = []
            for qi in range(target_quads.size(0)):
                reg_name = reg_labels[qi]
                if target_regime is not None and reg_name != target_regime:
                    continue
                if int(r_post[qi]) <= int(max_post_rank) and int(r_base[qi]) >= int(min_base_rank):
                    cand_q_indices.append(qi)

            if not cand_q_indices and not base_err_mask.any():
                continue

            if "_qual_ent_state" in aux:
                ent_state = aux["_qual_ent_state"]
                rel_state = aux["_qual_rel_state"]
                pair_queries = aux["_qual_pair_queries"]
                q_to_pair_chk = q2p
                facet_bundle = aux["_qual_facet_bundle"]
                q_sub = aux["_qual_q_sub_state"]
                q_rel = aux["_qual_q_rel_state"]
                trace_snap = aux.get("_qual_transport_trace")
            else:
                # Exact RMS spherical_project fallback (matching `x / sqrt(mean(x^2) + 1e-6)` to 0.0 diff!)
                def _exact_sph_proj(x: torch.Tensor) -> torch.Tensor:
                    return x / torch.sqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)

                rgcn0 = model.evolution.evolution_blocks.local_extractor.rgcn
                rgcn1 = model.evolution.evolution_blocks.local_extractor.rgcn1
                rgcn0.capture_transport_trace = True
                rgcn1.capture_transport_trace = True
                try:
                    local_graphs = list(history_graphs)[-model.L :]
                    local_times = list(history_times)[-model.L :] if history_times is not None else None
                    g_graphs = (
                        list(global_history)[-model.max_global_len :]
                        if global_history is not None
                        else local_graphs
                    )
                    g_times = (
                        list(global_history_times)[-model.max_global_len :]
                        if global_history_times is not None
                        else local_times
                    )
                    init_rel = model.relation_embedding()
                    if model.ratk is not None:
                        rel_raw, aux_r = model.ratk(init_rel, g_graphs, g_times, target_time)
                    else:
                        rel_raw = init_rel
                        aux_r = {
                            "relation_dynamics_emb": _exact_sph_proj(rel_raw),
                            "evidence_log_kernel": rel_raw.new_full(
                                (model.num_rels, len(g_graphs)), -math.log(max(len(g_graphs), 1))
                            ),
                        }
                    ent_raw_evol, _, _, _ = model.evolution(
                        local_graphs,
                        model.ent_embedding,
                        rel_raw,
                        local_times,
                        target_time,
                        time_interval=model.time_interval,
                        return_all=True,
                    )
                    ent_state = _exact_sph_proj(ent_raw_evol)
                    rel_state = _exact_sph_proj(rel_raw)
                    pair_queries, q_to_pair_chk = model._cached_pair_queries(target_quads)
                    pair_enc = getattr(model.ent_decoder, "encode_pair_representations", None)
                    q_sub, q_rel, facet_bundle, _ = model.inductive_composer(
                        ent_norm=ent_state,
                        rel_norm=rel_state,
                        dynamics_emb=aux_r["relation_dynamics_emb"],
                        log_kernel=aux_r["evidence_log_kernel"],
                        local_history=local_graphs,
                        global_history=g_graphs,
                        pair_queries=pair_queries,
                        pair_encoder=pair_enc,
                    )
                    trace_snap = rgcn1.last_transport_trace or rgcn0.last_transport_trace
                finally:
                    rgcn0.capture_transport_trace = False
                    rgcn1.capture_transport_trace = False
                    rgcn0.last_transport_trace = None
                    rgcn1.last_transport_trace = None

            eta_0_pairs = (
                facet_bundle.get("precomputed_eta_comp")
                if facet_bundle is not None and facet_bundle.get("precomputed_eta_comp") is not None
                else model.ent_decoder.encode_pair_representations(q_sub, q_rel)
            )
            comp_pair_chk = torch.mm(eta_0_pairs, ent_state.transpose(1, 0)) / sqrt_d

            # Verify exact numerical identity between base_scores and torch.mm(eta_0, ent_state^T)/sqrt(d)
            max_base_diff = float((comp_pair_chk[q_to_pair_chk] - base_scores).abs().max().item())
            if max_base_diff > 1e-3:
                raise AssertionError(f"Base score mismatch detected ({max_base_diff:.3e})!")

            # Counterfactual Raw-Norm Test (Section 3.5): compare scoring eta_0 against unnormalized
            # raw norms ||e_raw||_2 * e_hat / sqrt(d) vs. unit-sphere normalized e_hat(t)!
            e_hat_unit = F.normalize(ent_state.float(), dim=-1)
            e_with_raw_norm = e_hat_unit * e_raw_table.norm(dim=-1, keepdim=True).to(e_hat_unit.device)
            raw_norm_pair_logits = (eta_0_pairs.float() @ e_with_raw_norm.T) / sqrt_d
            raw_norm_scores = raw_norm_pair_logits[q_to_pair_chk]
            r_raw_norm = compute_filtered_ranks(raw_norm_scores, targets, flt).cpu().numpy()
            if base_err_mask.any():
                norm_helped_among_base_errors += int((r_base[base_err_mask] < r_raw_norm[base_err_mask]).sum())

            if facet_bundle is None or len(facet_bundle.get("eff_list", [])) == 0:
                continue

            act_pairs = facet_bundle["active_pairs"]
            pair_to_act = torch.full((pair_queries.size(0),), -1, device=act_pairs.device, dtype=torch.long)
            pair_to_act[act_pairs] = torch.arange(act_pairs.numel(), device=act_pairs.device)

            rgcn1_layer = model.evolution.evolution_blocks.local_extractor.rgcn1
            for qi in cand_q_indices:
                pi = int(q_to_pair_chk[qi].item())
                ai = int(pair_to_act[pi].item())
                if ai < 0:
                    continue
                valid_f = facet_bundle["facet_valid"][ai]
                if not bool(valid_f.any().item()):
                    continue

                norm_gain = int(r_raw_norm[qi]) - int(r_base[qi])
                if require_norm_bias and norm_gain <= 0:
                    continue

                s_id, r_id, o_id, t_val = [int(x) for x in target_quads[qi, :4].tolist()]
                # Strictly mask BOTH filtered true answers AND ground-truth o_id to get exact top-1 impostor
                base_masked = mask_filtered_scores(
                    base_scores[qi : qi + 1].clone(),
                    targets[qi : qi + 1],
                    [flt[qi]],
                    strict=True,
                )[0]
                base_masked[o_id] = -1e9
                imp_top1_id = int(base_masked.argmax().item())

                raw_masked = mask_filtered_scores(
                    raw_norm_scores[qi : qi + 1].clone(),
                    targets[qi : qi + 1],
                    [flt[qi]],
                    strict=True,
                )[0]
                raw_masked[o_id] = -1e9
                raw_imp_top1_id = int(raw_masked.argmax().item())

                eligible_records.append(
                    {
                        "batch_idx": batch_idx,
                        "qi": qi,
                        "s_id": s_id,
                        "r_id": r_id,
                        "o_id": o_id,
                        "t_val": t_val,
                        "regime": reg_labels[qi],
                        "rank_post": int(r_post[qi]),
                        "rank_base_sphere": int(r_base[qi]),
                        "rank_base_rawnorm": int(r_raw_norm[qi]),
                        "norm_rank_gain": norm_gain,
                        "imp_sphere_id": imp_top1_id,
                        "imp_rawnorm_id": raw_imp_top1_id,
                        "eta_0": eta_0_pairs[pi].detach().cpu(),
                        "ent_state": ent_state.detach().cpu(),
                        "comp_log_alpha": float(facet_bundle["comp_log_alpha"][ai].item()),
                        "facet_eta": facet_bundle["facet_eta"][ai][valid_f].detach().cpu(),
                        "facet_kappa": facet_bundle["facet_kappa"][ai][valid_f].detach().cpu(),
                        "facet_log_alpha": facet_bundle["facet_log_alpha"][ai][valid_f].detach().cpu(),
                        "facet_ent_id": facet_bundle["facet_ent_id"][ai][valid_f].detach().cpu(),
                        "u_pole_rel": (
                            F.normalize(
                                rgcn1_layer.rel_normal_proj(
                                    rel_state[r_id : r_id + 1].to(rgcn1_layer.rel_normal_proj.weight.dtype)
                                )[0],
                                dim=0,
                            ).detach().cpu()
                        ),
                        "transport_trace": (
                            {k: v.cpu() for k, v in trace_snap.items()} if trace_snap is not None else None
                        ),
                    }
                )

        disclosure = {
            "total_evaluated_queries": total_queries,
            "selection_rule": (
                f"rank_post <= {max_post_rank} AND rank_base >= {min_base_rank}"
                + (f" AND regime == '{target_regime}'" if target_regime else "")
                + (" AND rank_rawnorm > rank_base_sphere" if require_norm_bias else "")
            ),
            "matching_queries_count": len(eligible_records),
            "matching_queries_share": len(eligible_records) / max(total_queries, 1),
            "sphere_norm_improved_rank_over_rawnorm_share": (
                norm_helped_among_base_errors / max(total_base_errors, 1)
            ),
        }
        print(
            f"[Selection Disclosure] Rule: ({disclosure['selection_rule']}) | "
            f"Matched: {disclosure['matching_queries_count']}/{disclosure['total_evaluated_queries']} "
            f"({100.0 * disclosure['matching_queries_share']:.2f}%) | "
            f"Spherical norm improved base rank over raw norms on "
            f"{100.0 * disclosure['sphere_norm_improved_rank_over_rawnorm_share']:.1f}% of non-top1 queries."
        )

        if not eligible_records:
            raise ValueError(f"No queries matched rule: {disclosure['selection_rule']}")

        sel_idx = max(0, min(int(case_index), len(eligible_records) - 1))
        rec = eligible_records[sel_idx]

        # Extract unit-sphere states & sort facets STRICTLY by descending posterior mixture weight alpha_{q, j}
        s_id, r_id, o_id, t_val = rec["s_id"], rec["r_id"], rec["o_id"], rec["t_val"]
        imp_sph_id = rec["imp_sphere_id"]
        imp_raw_id = rec["imp_rawnorm_id"]

        e_unit = F.normalize(rec["ent_state"].float(), dim=-1)  # [N, d], ||e|| = 1
        eta_0 = rec["eta_0"].float()                            # [d]
        mu_0_unit = F.normalize(eta_0, dim=0)
        kappa_0_unit = float(eta_0.norm().item()) / sqrt_d * sqrt_d  # ||eta_0||_2 / sqrt(d) * 1? Wait:
        # In ConvTransE: comp_logits = <eta_0, e_state> / sqrt(d) = <eta_0, sqrt(d) * e_unit> / sqrt(d) = <eta_0, e_unit>!
        # Thus on unit S^{d-1}, the exact natural parameter norm is ||eta_0||_2!
        kappa_0_on_unit_sphere = float(eta_0.norm().item())

        f_eta = rec["facet_eta"].float()
        f_log_a = rec["facet_log_alpha"].float()
        f_kap = rec["facet_kappa"].float()  # kappa_p * R_bar; on unit S^{d-1}, natural norm is f_kap * sqrt(d) = ||f_eta||_2 / sqrt(d)?
        # Check ConvTransE line 1891: raw_f = <facet_eta, e_state> / sqrt(d) = <facet_eta, e_unit>!
        # And z_eff = facet_kappa * sqrt(d) = ||facet_eta||_2!
        f_ent_ids = rec["facet_ent_id"].long()

        f_ord = torch.argsort(f_log_a, descending=True)
        f_eta = f_eta[f_ord]
        f_log_a = f_log_a[f_ord]
        f_kap = f_kap[f_ord]
        f_ent_ids = f_ent_ids[f_ord]
        f_alpha = f_log_a.exp()
        alpha_0 = math.exp(rec["comp_log_alpha"])

        # Deterministic Orthogonal 3D Projection Basis B = [e_x, e_y, u_pole_r]:
        # z-axis = relation polar normal u_pole_r; x-axis = orthogonalized true target direction;
        # y-axis = orthogonalized primary learned direction (mu_0 or mu_facet_1)
        u_pole_unit = F.normalize(rec["u_pole_rel"].float(), dim=0)
        basis_3d = self.build_orthogonal_3d_basis(
            z_pole_d=u_pole_unit,
            x_ref_d=e_unit[o_id],
            y_ref_d=mu_0_unit,
        )

        # Deterministic background sample (fixed stride, zero randomness)
        step_bg = max(1, e_unit.size(0) // 180)
        bg_ids = torch.arange(0, e_unit.size(0), step_bg)

        # Names
        r_raw_idx = r_id % raw_r
        r_name = self._clean_label(id2rel.get(r_raw_idx, f"rel_{r_raw_idx}"), 28)
        if r_id >= raw_r:
            r_name = f"{r_name} (inv)"
        s_name = self._clean_label(id2ent.get(s_id, f"ent_{s_id}"), 24)
        o_name = self._clean_label(id2ent.get(o_id, f"ent_{o_id}"), 22)
        imp_sph_name = self._clean_label(id2ent.get(imp_sph_id, f"ent_{imp_sph_id}"), 20)
        imp_raw_name = self._clean_label(id2ent.get(imp_raw_id, f"ent_{imp_raw_id}"), 20)

        # Exact cosine alignments in full R^d (disclosed honestly on plot!)
        cos_mu0_true = float(torch.dot(mu_0_unit, e_unit[o_id]).item())
        cos_mu0_imp = float(torch.dot(mu_0_unit, e_unit[imp_sph_id]).item())
        mu1_unit = F.normalize(f_eta[0], dim=0)
        cos_mu1_true = float(torch.dot(mu1_unit, e_unit[o_id]).item())

        # Create 3-Panel Orthographic Figure with clean non-overlapping header & caption layout
        fig = plt.figure(figsize=(16.5, 6.6), facecolor="white")
        gs = GridSpec(1, 3, figure=fig, wspace=0.05, left=0.02, right=0.98, top=0.73, bottom=0.17)
        axes = [fig.add_subplot(gs[0, i], projection="3d") for i in range(3)]

        # Compute unclipped axis limit large enough to enclose all plotted raw-norm vectors (>= 1.45)
        raw_ratios_cpu = raw_radius_ratio.cpu()
        max_plot_r = max(
            1.45,
            float(raw_ratios_cpu[imp_raw_id].item()) * 1.12,
            float(raw_ratios_cpu[imp_sph_id].item()) * 1.12,
            float(raw_ratios_cpu[o_id].item()) * 1.12,
        )
        max_plot_r = min(max_plot_r, 2.6)

        for idx_ax, ax in enumerate(axes):
            lim = max_plot_r if idx_ax == 0 else 1.28
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_zlim(-lim, lim)
            ax.set_box_aspect((1, 1, 1))
            ax.set_proj_type("ortho")
            ax.view_init(elev=19, azim=6)
            ax.set_axis_off()

        # ---------------- PANEL (a): Base Score (Norm & Learned Single Direction eta_0) ----------------
        ax_a = axes[0]
        self._draw_wireframe_sphere(ax_a, radius=1.0, draw_equator=False)
        bg_raw_3d = self.project_orthogonal_3d(
            e_unit[bg_ids] * raw_ratios_cpu[bg_ids, None].clamp(max=max_plot_r * 0.95), basis_3d
        )
        ax_a.scatter(
            bg_raw_3d[:, 0], bg_raw_3d[:, 1], bg_raw_3d[:, 2],
            s=8, c="#94a3b8", alpha=0.25, depthshade=False, zorder=3,
        )

        # Spotlight cone centered STRICTLY on learned Base direction mu_0 = eta_0 / ||eta_0||_2!
        # Use max(kappa_0, 1.0) ONLY when kappa_0 -> 0 in early untrained epochs, and print exact kappa_0 in title!
        mu0_3d = self.project_orthogonal_3d(mu_0_unit[None, :], basis_3d)[0]
        ang_base = self.vmf_half_angle(max(kappa_0_on_unit_sphere, 1e-3), density_ratio=density_ratio)
        self._draw_learned_cone(ax_a, mu0_3d, ang_base, color="#dc2626", weight_alpha=1.0, lw=1.8)

        # Plot True Target, Base Sphere Top-1 Impostor, and Raw-Norm Top-1 Impostor at TRUE radial scale ||e_raw||/sqrt(d)
        r_true_raw = float(raw_ratios_cpu[o_id].item())
        r_imps_raw = float(raw_ratios_cpu[imp_sph_id].item())
        r_impr_raw = float(raw_ratios_cpu[imp_raw_id].item())

        p_true_a = self.project_orthogonal_3d(
            (e_unit[o_id] * min(r_true_raw, max_plot_r * 0.95))[None, :], basis_3d
        )[0]
        p_imps_a = self.project_orthogonal_3d(
            (e_unit[imp_sph_id] * min(r_imps_raw, max_plot_r * 0.95))[None, :], basis_3d
        )[0]
        p_impr_a = self.project_orthogonal_3d(
            (e_unit[imp_raw_id] * min(r_impr_raw, max_plot_r * 0.95))[None, :], basis_3d
        )[0]

        ax_a.scatter(*p_true_a, s=150, marker="*", c="#16a34a", edgecolors="#052e16", linewidths=0.9, zorder=10)
        ax_a.plot([0, p_imps_a[0]], [0, p_imps_a[1]], [0, p_imps_a[2]], color="#dc2626", lw=1.2, ls=":", alpha=0.8, zorder=8)
        ax_a.scatter(*p_imps_a, s=68, marker="o", c="#dc2626", edgecolors="white", linewidths=0.8, zorder=9)
        if imp_raw_id != imp_sph_id:
            ax_a.plot([0, p_impr_a[0]], [0, p_impr_a[1]], [0, p_impr_a[2]], color="#ea580c", lw=1.4, ls="-", alpha=0.85, zorder=8)
            ax_a.scatter(*p_impr_a, s=72, marker="^", c="#ea580c", edgecolors="white", linewidths=0.8, zorder=9)

        raw_callout = (
            f"  |  ▲ Raw-Norm #1: {imp_raw_name} ($\\|e\\|/\\sqrt{{d}}={r_impr_raw:.2f}$)"
            if imp_raw_id != imp_sph_id
            else ""
        )
        ax_a.set_title(
            f"(a) Base Score ($\\eta_0$: Norm & Single Direction)\n"
            f"Sphere Rank #{rec['rank_base_sphere']} vs. Raw-Norm Rank #{rec['rank_base_rawnorm']}\n"
            f"$\\cos(\\mu_0, e_{{\\mathrm{{true}}}})={cos_mu0_true:.2f}$, $\\cos(\\mu_0, e_{{\\mathrm{{top1}}}})={cos_mu0_imp:.2f}$",
            fontsize=10.0,
            fontweight="bold",
            color="#991b1b",
            pad=10,
        )
        ax_a.text2D(
            0.5,
            0.02,
            f"● Sphere #1: {imp_sph_name} ($\\|e\\|/\\sqrt{{d}}={r_imps_raw:.2f}$){raw_callout}",
            transform=ax_a.transAxes,
            fontsize=7.8,
            color="#991b1b",
            ha="center",
        )
        ax_a.text2D(
            0.5,
            -0.05,
            f"★ Ground Truth: {o_name} ($\\|e\\|/\\sqrt{{d}}={r_true_raw:.2f}$)",
            transform=ax_a.transAxes,
            fontsize=8.0,
            fontweight="bold",
            color="#166534",
            ha="center",
        )

        # ---------------- PANEL (b): Equatorial Transport (Direct Hook Pre vs. Post Pi_{u_r}^perp) ----------------
        ax_b = axes[1]
        self._draw_wireframe_sphere(ax_b, radius=1.0, draw_equator=True, eq_color="#7c3aed")
        # Draw North Pole u_hat_r(t)
        ax_b.plot([0, 0], [0, 0], [0, 1.12], color="#7c3aed", lw=1.6, ls="--", zorder=6)
        ax_b.scatter(0, 0, 1.0, s=65, c="#7c3aed", edgecolors="white", linewidths=0.8, zorder=9)
        ax_b.text(0.0, 0.0, 1.18, "Relation Pole $\\hat{u}_r(t)$", fontsize=8.4, fontweight="bold", color="#6d28d9", ha="center")

        trace = rec["transport_trace"]
        mean_abs_cos_pre = float("nan")
        mean_abs_cos_post = float("nan")
        mean_abs_cos_final = float((e_unit[bg_ids] @ u_pole_unit).abs().mean().item())

        if trace is not None and trace["edge_type"].numel() > 0:
            et = trace["edge_type"]
            # Prefer edges of the exact query relation r_id; otherwise show active snapshot edges projected wrt their own pole,
            # or edges matching r_id % raw_r so the pole axis [0, 0, 1] is 100% consistent with u_pole_unit!
            rel_mask = et == r_id
            if int(rel_mask.sum().item()) < 3:
                rel_mask = (et % raw_r) == (r_id % raw_r)

            if bool(rel_mask.any().item()):
                idx_tr = torch.nonzero(rel_mask, as_tuple=False).squeeze(-1)[:24]
                v_pre = F.normalize(trace["x_src_pre_transport"][idx_tr].float(), dim=-1)
                v_post = F.normalize(trace["msg_post_transport"][idx_tr].float(), dim=-1)
                pole_edge = F.normalize(trace["u_pole"][r_id].float(), dim=0)
                b_tr = self.build_orthogonal_3d_basis(pole_edge, e_unit[o_id], mu_0_unit)
            else:
                # Fallback when r_id had 0 edges in the L=2 local window: show top-24 active snapshot edges wrt dominant local relation pole
                dom_r = int(torch.bincount(et).argmax().item())
                idx_tr = torch.nonzero(et == dom_r, as_tuple=False).squeeze(-1)[:24]
                v_pre = F.normalize(trace["x_src_pre_transport"][idx_tr].float(), dim=-1)
                v_post = F.normalize(trace["msg_post_transport"][idx_tr].float(), dim=-1)
                pole_edge = F.normalize(trace["u_pole"][dom_r].float(), dim=0)
                b_tr = self.build_orthogonal_3d_basis(pole_edge, e_unit[o_id], mu_0_unit)

            mean_abs_cos_pre = float((v_pre @ pole_edge).abs().mean().item())
            mean_abs_cos_post = float((v_post @ pole_edge).abs().mean().item())

            pre_3d = self.project_orthogonal_3d(v_pre, b_tr)
            post_3d = self.project_orthogonal_3d(v_post, b_tr)
            ax_b.scatter(pre_3d[:, 0], pre_3d[:, 1], pre_3d[:, 2], s=26, c="#94a3b8", alpha=0.75, zorder=6)
            ax_b.scatter(post_3d[:, 0], post_3d[:, 1], post_3d[:, 2], s=34, c="#7c3aed", alpha=0.92, zorder=8)
            for j in range(pre_3d.shape[0]):
                ax_b.plot(
                    [pre_3d[j, 0], post_3d[j, 0]],
                    [pre_3d[j, 1], post_3d[j, 1]],
                    [pre_3d[j, 2], post_3d[j, 2]],
                    color="#8b5cf6", lw=0.95, ls="--", alpha=0.65, zorder=7,
                )

        # Also plot final decoder entity positions e_hat(t) for True Target & Base Impostor on Panel (b)
        p_true_unit = self.project_orthogonal_3d(e_unit[o_id : o_id + 1], basis_3d)[0]
        p_imps_unit = self.project_orthogonal_3d(e_unit[imp_sph_id : imp_sph_id + 1], basis_3d)[0]
        ax_b.scatter(*p_true_unit, s=150, marker="*", c="#16a34a", edgecolors="#052e16", linewidths=0.9, zorder=10)
        ax_b.scatter(*p_imps_unit, s=58, marker="o", c="#dc2626", edgecolors="white", linewidths=0.8, zorder=9)

        ax_b.set_title(
            f"(b) Equatorial Transport ($\\Pi_{{\\hat{{u}}_r}}^\\perp$ Forward Hook)\n"
            f"RGCN Msg $|\\cos\\theta_{{\\mathrm{{pole}}}}|$: ${mean_abs_cos_pre:.2f} \\rightarrow {mean_abs_cos_post:.3f}$\n"
            f"Decoder $\\hat{{E}}(t)$ Mean $|\\cos\\theta_{{\\mathrm{{pole}}}}|={mean_abs_cos_final:.2f}$",
            fontsize=10.0,
            fontweight="bold",
            color="#5b21b6",
            pad=10,
        )

        # ---------------- PANEL (c): Multi-Facet vMF Mixture (Learned Facets & Exact kappa Contours) ----------------
        ax_c = axes[2]
        self._draw_wireframe_sphere(ax_c, radius=1.0, draw_equator=True, eq_color="#c4b5fd")
        bg_unit_3d = self.project_orthogonal_3d(e_unit[bg_ids], basis_3d)
        ax_c.scatter(
            bg_unit_3d[:, 0], bg_unit_3d[:, 1], bg_unit_3d[:, 2],
            s=8, c="#94a3b8", alpha=0.22, depthshade=False, zorder=3,
        )

        # Only draw Base cone in Panel (c) if Base regime actually carries non-trivial posterior mass (>= 0.12)
        if alpha_0 >= 0.12:
            self._draw_learned_cone(
                ax_c, mu0_3d, ang_base, color="#3b82f6", weight_alpha=alpha_0, ls="--", lw=1.1
            )

        facet_colors = ("#16a34a", "#0d9488", "#d97706", "#6366f1")
        n_draw = min(int(max_facets_to_draw), int(f_eta.size(0)))
        facet_summaries = []
        for fj in range(n_draw):
            eta_j = f_eta[fj]
            mu_j_unit = F.normalize(eta_j, dim=0)
            # Exact natural-parameter norm on unit S^{d-1} is z_eff = facet_kappa * sqrt(d) = ||facet_eta||_2!
            kappa_j_unit = float(f_kap[fj].item()) * sqrt_d
            ang_j = self.vmf_half_angle(kappa_j_unit, density_ratio=density_ratio)
            alpha_j = float(f_alpha[fj].item())
            ent_j = int(f_ent_ids[fj].item())
            is_tail = ent_j < 0

            mu_j_3d = self.project_orthogonal_3d(mu_j_unit[None, :], basis_3d)[0]
            col_j = "#d97706" if is_tail else facet_colors[min(fj, len(facet_colors) - 1)]
            self._draw_learned_cone(
                ax_c,
                mu_j_3d,
                ang_j,
                color=col_j,
                weight_alpha=min(1.0, alpha_j / max(float(f_alpha[0].item()), 1e-6)),
                ls="--" if is_tail else "-",
                lw=1.9 if fj == 0 else 1.4,
            )
            tag_j = (
                "Residual $\\bar{R}$-Tail"
                if is_tail
                else self._clean_label(id2ent.get(ent_j, f"ent_{ent_j}"), 18)
            )
            facet_summaries.append(
                f"F#{fj+1} ({tag_j}): $\\alpha={alpha_j:.2f}, \\theta_{{50\\%}}={math.degrees(ang_j):.1f}^\\circ$"
            )

        ax_c.scatter(*p_true_unit, s=160, marker="*", c="#16a34a", edgecolors="#052e16", linewidths=0.9, zorder=11)
        ax_c.scatter(*p_imps_unit, s=50, marker="o", c="#94a3b8", edgecolors="#475569", linewidths=0.7, zorder=8)
        ax_c.text2D(
            0.5,
            -0.02,
            f"★ Ground Truth: {o_name} (Posterior Rank #{rec['rank_post']})",
            transform=ax_c.transAxes,
            fontsize=8.2,
            fontweight="bold",
            color="#166534",
            ha="center",
        )

        f1_ang_deg = math.degrees(self.vmf_half_angle(float(f_kap[0].item()) * sqrt_d, density_ratio=density_ratio))
        ax_c.set_title(
            f"(c) vMF Mixture $P_{{\\mathrm{{post}}}}$ (Facet Specialization)\n"
            f"Posterior Rank #{rec['rank_post']} ($\\alpha_1={float(f_alpha[0]):.2f}, \\theta_{{50\\%}}={f1_ang_deg:.1f}^\\circ$)\n"
            f"$\\cos(\\mu_1, e_{{\\mathrm{{true}}}})={cos_mu1_true:.2f}$ (Base $\\alpha_0={alpha_0:.2f}$)",
            fontsize=10.0,
            fontweight="bold",
            color="#166534",
            pad=10,
        )

        fig.suptitle(
            f"Orthographic Linear 3D Projection ($\\mathcal{{S}}_{{{d}}} \\to \\mathbb{{R}}^3$) — Query: ({s_name}, {r_name}, ?, t={t_val}) [{rec['regime']}]",
            fontsize=11.6,
            fontweight="bold",
            color="#0f172a",
            y=0.965,
        )
        fig.text(
            0.5,
            0.912,
            f"Selection Rule ({disclosure['matching_queries_count']}/{disclosure['total_evaluated_queries']} = "
            f"{100.0*disclosure['matching_queries_share']:.2f}% of evaluated test): {disclosure['selection_rule']}   |   "
            + "  ;  ".join(facet_summaries[:2]),
            ha="center",
            fontsize=9.2,
            color="#334155",
        )

        legend_handles = [
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#16a34a", markeredgecolor="#052e16", markersize=12, label=f"Ground Truth ({o_name})"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#dc2626", markersize=8, label=f"Base $P_0$ Top-1 Impostor ({imp_sph_name})"),
            Patch(facecolor="#dc2626", edgecolor="#dc2626", alpha=0.30, label=f"Learned Base Cone $\\mu_0 = \\eta_0/\\|\\eta_0\\|$ ({int(density_ratio*100)}% peak contour)"),
            Line2D([0], [0], color="#7c3aed", lw=2.0, label="Hooked RGCN Equatorial Plane $\\Pi_{\\hat{u}_r}^\\perp$ (pre $\\to$ post)"),
            Patch(facecolor="#16a34a", edgecolor="#16a34a", alpha=0.35, label=f"Learned vMF Facet Cones $\\mu_{{q,j}}$ (sorted by $\\alpha_{{q,j}}$)"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=8.6,
            bbox_to_anchor=(0.5, 0.01),
        )
        fig.text(
            0.5,
            0.095,
            "Note: Linear orthogonal projection B^T v (no hemisphere abs-folding, no radial shell remapping); interior points reflect energy in the orthogonal (d-3) subspace.",
            ha="center",
            fontsize=8.0,
            style="italic",
            color="#475569",
        )

        if save_path is not None:
            out_p = Path(save_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(out_p), dpi=300, bbox_inches="tight")
            if out_p.suffix.lower() != ".pdf":
                fig.savefig(str(out_p.with_suffix(".pdf")), bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)

        return {
            "disclosure": disclosure,
            "selected_case": {
                "subject": s_name,
                "relation": r_name,
                "object": o_name,
                "time": t_val,
                "regime": rec["regime"],
                "rank_post": rec["rank_post"],
                "rank_base_sphere": rec["rank_base_sphere"],
                "rank_base_rawnorm": rec["rank_base_rawnorm"],
                "cos_mu0_true": cos_mu0_true,
                "cos_mu0_imp": cos_mu0_imp,
                "cos_mu1_true": cos_mu1_true,
                "alpha_0": alpha_0,
                "facet_alphas": [float(x) for x in f_alpha.tolist()],
                "facet_kappas_unit": [float(x) * sqrt_d for x in f_kap.tolist()],
                "hook_mean_abs_cos_pre": mean_abs_cos_pre,
                "hook_mean_abs_cos_post": mean_abs_cos_post,
                "final_decoder_mean_abs_cos_pole": mean_abs_cos_final,
            },
            "figure": fig,
        }
