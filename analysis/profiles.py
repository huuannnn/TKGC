"""Per-query ranking diagnostics and temporal relation profiles for RELATE."""
from __future__ import annotations

from itertools import islice
import math
import os
from pathlib import Path
import sys
from typing import Any, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from datasets.dataset import build_readable_maps
from training.evaluation import (
    RankingEvaluator,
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

        id2ent, id2rel = build_readable_maps(self.dataset)
        batches, indices = [], []
        results = {}
        modes = [(m, m.training) for m in self.trainer.model.modules()]
        try:
            self.trainer.model.eval()
            iterator = data_loader if max_batches is None else islice(data_loader, max_batches)
            for idx, batch in enumerate(tqdm(iterator, desc="Collect error cases", leave=False, file=sys.stdout)):
                ent, rel, quads = self.trainer._forward_batch(batch)
                batches.append(quads[:, :4].cpu().numpy())
                indices.append(np.full(len(quads), idx, dtype=np.int64))
                tasks = {"entity": (ent, 2, ent_answers, RankingEvaluator.lookup_entity_answers)}
                if rel is not None:
                    tasks["relation"] = (rel, 1, rel_answers, RankingEvaluator.lookup_relation_answers)
                if results and results.keys() != tasks.keys():
                    raise ValueError("Prediction tasks changed between batches")
                for task, (scores, col, answers, lookup) in tasks.items():
                    targets = quads[:, col].long()
                    if rank_mode == "filter" and answers is not None:
                        scores = mask_filtered_scores(scores, targets, lookup(quads, answers), strict=False)
                    ranks = compute_raw_ranks(scores, targets)
                    true_scores = scores.gather(1, targets[:, None]).squeeze(1)
                    values, ids = scores.topk(min(top_k, scores.size(1)), dim=1)
                    results.setdefault(task, []).append((
                        ranks.cpu().numpy(), _to_numpy(true_scores), ids.cpu().numpy(), _to_numpy(values)
                    ))
        finally:
            for module, training in modes:
                module.training = training
        if not batches:
            return pd.DataFrame(), pd.DataFrame()

        subj, rel_ids, obj, times = np.concatenate(batches).T
        case_ids = np.arange(len(subj))
        cases = dict(case_id=case_ids, batch_idx=np.concatenate(indices), time=times,
                     subject_id=subj, relation_id=rel_ids, object_id=obj,
                     subject=_map_ids_to_names(subj, id2ent, "ent"),
                     relation=_map_ids_to_names(rel_ids, id2rel, "rel"),
                     object=_map_ids_to_names(obj, id2ent, "ent"))
        top = []
        for task, rows in results.items():
            ranks, true_scores, ids, scores = (np.concatenate(col) for col in zip(*rows))
            targets, names, prefix = (obj, id2ent, "ent") if task == "entity" else (rel_ids, id2rel, "rel")
            cases[f"{task}_rank"] = ranks
            cases[f"{task}_top1_id"] = ids[:, 0]
            cases[f"{task}_top1"] = _map_ids_to_names(ids[:, 0], names, prefix)
            cases[f"{task}_top1_correct"] = ids[:, 0] == targets
            for k in (1, 3, 10):
                cases[f"{task}_hit{k}"] = ranks <= k
            cases[f"true_{task}_score"] = true_scores
            cases[f"pred_{task}_score"] = scores[:, 0]
            cases[f"{task}_margin_top1_minus_true"] = scores[:, 0] - true_scores
            k = ids.shape[1]
            top.append(pd.DataFrame(dict(
                case_id=np.repeat(case_ids, k), task=task,
                rank_pos=np.tile(np.arange(1, k + 1), len(subj)),
                candidate_id=ids.ravel(), candidate=_map_ids_to_names(ids.ravel(), names, prefix),
                score=scores.ravel(), is_true=ids.ravel() == np.repeat(targets, k),
            )))
        return pd.DataFrame(cases), pd.concat(top, ignore_index=True)

    @staticmethod
    def summarize_errors(cases_df):
        import pandas as pd

        rows = []
        for task in ("entity", "relation"):
            if f"{task}_top1_correct" in cases_df:
                wrong = ~cases_df[f"{task}_top1_correct"]
                rows.append(dict(task=task, top1_wrong=int(wrong.sum()), total=len(wrong),
                                 wrong_rate=wrong.mean()))
        return pd.DataFrame(rows)

    @staticmethod
    def summarize_hits_wide(cases_df):
        import pandas as pd

        total = len(cases_df)
        denom = max(total, 1)
        rows = []
        for task in ("entity", "relation"):
            if f"{task}_hit1" not in cases_df:
                continue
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
    def plot_overview(cls, cases_df):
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

        tasks = summary["task"].tolist()
        _, axes = plt.subplots(1, len(tasks), figsize=(6 * len(tasks), 4), squeeze=False)
        rates = {}
        for task, ax in zip(tasks, axes[0]):
            cases_df[f"{task}_rank"].hist(ax=ax, bins=30)
            ax.set_title(f"{task.title()} rank distribution")
            ax.set_xlabel("Rank")
            ax.set_ylabel("Count")
            rates[f"{task}_wrong_rate"] = (f"{task}_top1_correct", lambda x: 1.0 - x.mean())
        plt.tight_layout()
        plt.show()

        by_time = cases_df.groupby("time", as_index=False).agg(**rates, n=("case_id", "count"))
        ax = by_time.plot(
            x="time",
            y=list(rates),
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
        if task != "entity" and "relation_rank" not in cases_df:
            raise ValueError("Relation predictions are unavailable for this run")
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
    """Native displacement magnitudes and lag weights on active forward relation-windows."""

    def __init__(self, trainer, dataset=None):
        self.trainer = trainer
        self.dataset = dataset

    @torch.no_grad()
    def collect_dynamics(self, loader, max_batches=None):
        from training.evaluation import SnapshotCoverage
        model = self.trainer.model
        if model.ratk is None or not model.use_dynamic_rel_state:
            raise ValueError("Enable dynamic relation states for displacement diagnostics")
        coverage = SnapshotCoverage(loader.dataset, "test")
        modes = [(m, m.training) for m in model.modules()]
        components = model.ratk.COMPONENTS
        n = model.raw_num_rels
        norm_sum = np.zeros((n, len(components)))
        count = np.zeros(n, dtype=int)
        mass, seen = {}, {}
        queries = batches = 0
        try:
            model.eval()
            for batch in islice(loader, max_batches):
                coverage.check(self.trainer, batch)
                hg, q, _, ht, t, gh, gt = self.trainer._prepare_batch(batch)
                if not len(q):
                    continue
                _, _, _, aux = model.encode_history(hg, ht, t, gh, gt)
                active = aux["active_relation_mask"].cpu().numpy()
                parts = aux["component_displacements"][:n]
                torch.testing.assert_close(parts.sum(1), aux["relation_delta"][:n])
                norms = _to_numpy(parts.double().norm(dim=-1))
                kernel = _to_numpy(aux["evidence_log_kernel"][:n].exp())
                if not np.isfinite(norms).all() or not np.isfinite(kernel).all():
                    raise FloatingPointError("Invalid RATK trace")
                norm_sum = norm_sum + norms * active[:, None]
                count = count + active
                for lag, weights in zip(_to_numpy(aux["kernel_delta"]), kernel.T, strict=True):
                    mass[lag] = mass.get(lag, np.zeros(n)) + weights * active
                    seen[lag] = seen.get(lag, np.zeros(n, dtype=int)) + active
                queries = queries + len(q)
                batches = batches + 1
        finally:
            for m, mode in modes:
                m.training = mode
        report = coverage.report(queries, batches)
        report["full"] = report["full"] and max_batches is None
        label = "Full Test Split" if report["full"] else "Partial Test Evaluation"
        print(f"{label} | expected/seen/evaluated/skipped | "
              f"queries {report['expected']}/{report['seen']}/{queries}/{report['skipped']} | "
              f"batches {report['batches_expected']}/{report['batches_seen']}/{batches}/{report['batches_skipped']}")
        lags = sorted(mass)
        profile = np.full((n, len(lags)), np.nan)
        for j, lag in enumerate(lags):
            profile[:, j] = mass[lag] / np.where(seen[lag] > 0, seen[lag], np.nan)
        means = norm_sum / np.where(count > 0, count, np.nan)[:, None]
        return dict(coverage=report, label=label, active_windows=count, mean_norm=means,
                    components=components, lags=lags, profile=profile, lag_counts=seen)

    @staticmethod
    def _finish(fig, save_path, dpi, show):
        if save_path:
            path = Path(save_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
        if show:
            plt.show()
        else:
            plt.close(fig)

    def plot_profiles(self, loader, n_relations=4, ncols=2, max_batches=None, theme="light",
                      dpi=240, save_path=None, show=True, *, selection="id", relation_ids=None):
        stats = self.collect_dynamics(loader, max_batches)
        if selection != "id":
            raise ValueError("Select by relation ID, or pass relation_ids explicitly")
        available = np.flatnonzero(stats["active_windows"])
        ids = available[:n_relations] if relation_ids is None else np.asarray(relation_ids, dtype=int)
        if not len(ids):
            print("No active relation-windows")
            return ids
        if not np.isin(ids, available).all():
            raise ValueError("Selected relation has no active windows")
        dark = theme == "dark"
        with plt.style.context("dark_background" if dark else "default"):
            fig, axes = plt.subplots(math.ceil(len(ids)/ncols), ncols, squeeze=False,
                                     figsize=(4*ncols, 2.35*math.ceil(len(ids)/ncols)+.8), layout="constrained")
            for ax, rid in zip(axes.flat, ids):
                ax.plot(stats["lags"], stats["profile"][rid], marker="o", markersize=3,
                        color="white" if dark else "black")
                ax.set_title(f"Relation {rid}   ·   {stats['active_windows'][rid]} active windows", fontsize=10)
                ax.set(xlabel="Lag in time intervals", ylabel="Mean weight")
                ax.set_ylim(bottom=0)
                ax.grid(axis="y", alpha=.22)
            for ax in list(axes.flat)[len(ids):]:
                ax.axis("off")
            fig.suptitle(f"Lag kernel   /   {stats['label']}\n{len(ids)} of {len(available)} active relations"
                         + (" by ascending ID" if relation_ids is None else " by explicit ID"))
            self._finish(fig, save_path, dpi, show)
        return ids

    def plot_heatmap(self, loader, max_batches=None, metric="l1", theme="light",
                     dpi=240, save_path=None, show=True):
        """L1 shares of mean active-window norms. Zero-total rows have no defined shares."""
        if metric not in ("l1", "displacement"):
            raise ValueError("Expected l1 or displacement")
        stats = self.collect_dynamics(loader, max_batches)
        eligible = np.flatnonzero(stats["active_windows"])
        ids = eligible[:16]
        if not len(ids):
            print("No active relation-windows")
            return dict(stats, selected_idx=ids, figure=None)
        values = stats["mean_norm"][ids]
        normalized = metric == "l1"
        if normalized:
            total = values.sum(axis=1, keepdims=True)
            values = values / np.where(total > 0, total, np.nan)
        title = "L1 shares of mean tangent displacement norms" if normalized else "Mean tangent displacement norm"
        with plt.style.context("dark_background" if theme == "dark" else "default"):
            fig, ax = plt.subplots(figsize=(8, 2.1 + .43*len(ids)), layout="constrained")
            img = ax.imshow(values, cmap="Reds" if normalized else "YlGnBu", aspect="auto", vmin=0,
                            vmax=1 if normalized else None, interpolation="nearest")
            ax.set_xticks(range(len(stats["components"])), stats["components"])
            ax.set_yticks(range(len(ids)), [f"r {r}  (n={stats['active_windows'][r]})" for r in ids])
            ax.set_xticks(np.arange(.5, values.shape[1]-1), minor=True)
            ax.set_yticks(np.arange(.5, len(ids)-1), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.2)
            ax.tick_params(which="both", length=0, pad=7)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for (i, j), value in np.ndenumerate(values):
                if not np.isfinite(value):
                    ax.text(j, i, "N/A", ha="center", va="center")
                    continue
                label = f"{value:.3g}"
                if normalized:
                    label = "<0.1%" if 0 < value < .001 else f"{value:.1%}"
                rgb = np.array(img.cmap(img.norm(value))[:3])
                lum = np.dot(np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4),
                             [.2126, .7152, .0722])
                ax.text(j, i, label, ha="center", va="center",
                        color="white" if lum < .179 else "#101827")
            ax.set_title(f"{title}   /   {stats['label']}\n"
                         f"{len(ids)} of {len(eligible)} active relations by ascending ID   ·   n = active windows",
                         fontsize=11, pad=13)
            bar = fig.colorbar(img, ax=ax, shrink=.88)
            if normalized:
                bar.ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
            self._finish(fig, save_path, dpi, show)
        return dict(stats, selected_idx=ids, figure=fig, heatmap_values=values, metric=metric)
