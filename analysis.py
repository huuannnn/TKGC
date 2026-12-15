from __future__ import annotations

from itertools import islice
import os
from pathlib import Path
import sys
import textwrap
from typing import Any, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch
from tqdm import tqdm

from dataset import build_readable_maps
from evaluation import compute_raw_ranks, mask_filtered_scores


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
