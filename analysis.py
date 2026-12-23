from __future__ import annotations

from itertools import islice
import contextlib
import math
import os
from pathlib import Path
import sys
from typing import Any, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Patch, Wedge
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dataset import build_readable_maps
from losses import TrueAnswerMasker
from evaluation import (
    HistoricalRegimeEvaluator,
    RankingEvaluator,
    compute_filtered_ranks,
    compute_raw_ranks,
    mask_filtered_scores,
    with_rows,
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
        from evaluation import SnapshotCoverage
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


# =============================================================================
# CORPUS-LEVEL SPHERICAL MECHANISM DIAGNOSTICS & PUBLICATION VISUALIZATION
# =============================================================================

def safe_concat_float(arrays: list[np.ndarray]) -> np.ndarray:
    """Safely concatenate 1D numpy arrays without raising ValueError on empty lists."""
    non_empty = [np.asarray(a, dtype=np.float64).reshape(-1) for a in arrays if np.asarray(a).size > 0]
    if not non_empty:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(non_empty, axis=0)


def safe_concat_int(arrays: list[np.ndarray]) -> np.ndarray:
    """Safely concatenate 1D integer numpy arrays without raising ValueError on empty lists."""
    non_empty = [np.asarray(a, dtype=np.int64).reshape(-1) for a in arrays if np.asarray(a).size > 0]
    if not non_empty:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(non_empty, axis=0)


def safe_quantile_summary(arr: np.ndarray) -> dict[str, float]:
    """Compute finite median, IQR (Q25, Q75), and mean; return NaN explicitly when empty."""
    clean = arr[np.isfinite(arr)] if arr.size > 0 else np.empty(0, dtype=np.float64)
    if clean.size == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "iqr": float("nan"),
        }
    q25, med, q75 = np.percentile(clean, [25.0, 50.0, 75.0])
    return {
        "count": int(clean.size),
        "mean": float(np.mean(clean)),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def compute_vmf_half_peak_angle_deg(kappa_unit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact vMF half-peak contour angle theta_50% on unit S^{d-1} where p(theta)/p(0) = 0.5.

    Under unit-vector density p(x | mu, kappa_unit) propto exp(kappa_unit * <mu_unit, x_unit>),
        p(theta) / p(0) = exp(kappa_unit * (cos(theta) - 1)) = 0.5
        <=> cos(theta_50%) = 1 - ln(2) / kappa_unit.
    Exists on S^{d-1} iff kappa_unit >= ln(2) / 2 (~0.3466); undefined entries are NaN (zero clipping).
    """
    kap = np.asarray(kappa_unit, dtype=np.float64)
    ln2 = math.log(2.0)
    exists = np.isfinite(kap) & (kap >= 0.5 * ln2)
    cos_th = np.clip(1.0 - ln2 / np.where(exists, kap, np.nan), -1.0, 1.0)
    return np.asarray(np.degrees(np.arccos(cos_th))), exists


def compute_filtered_score_margins(
    scores: torch.Tensor,
    targets: torch.Tensor,
    filter_answers: Optional[list[set[int]]],
    strict: bool = True,
) -> torch.Tensor:
    """Compute exact filtered score margin M(q) = s(q, o*) - max_{o^- in N_q} s(q, o^-)."""
    if scores.size(0) == 0:
        return scores.new_empty(0, dtype=torch.float32)
    f_scores = mask_filtered_scores(scores.float(), targets, filter_answers, strict=strict)
    true_s = f_scores.gather(1, targets.unsqueeze(1)).squeeze(1)
    neg_scores = f_scores.scatter(1, targets.unsqueeze(1), float("-inf"))
    hardest_neg_s = neg_scores.max(dim=1).values
    has_neg = torch.isfinite(hardest_neg_s)
    return torch.where(has_neg, true_s - hardest_neg_s, torch.full_like(true_s, float("nan")))


def verify_temporal_causality(
    history_graphs: list,
    global_history: Optional[list],
    history_times: Optional[list],
    global_history_times: Optional[list],
    target_time: Any,
    facet_bundle: Optional[dict[str, Any]],
) -> dict[str, bool]:
    """Audit strict forecasting causality on a prepared batch."""
    t_val = int(target_time.item()) if torch.is_tensor(target_time) else int(target_time)
    loc_ts = [int(t.item()) if torch.is_tensor(t) else int(t) for t in (history_times or [])]
    glb_ts = [int(t.item()) if torch.is_tensor(t) else int(t) for t in (global_history_times or [])]

    pair_level_only = True
    if facet_bundle is not None and "active_pairs" in facet_bundle and "precomputed_eta_comp" in facet_bundle:
        eta_c = facet_bundle["precomputed_eta_comp"]
        act_p = facet_bundle["active_pairs"]
        if eta_c is not None and act_p.numel() > 0:
            pair_level_only = bool(int(act_p.max().item()) < int(eta_c.size(0)))

    return {
        "local_history_strictly_before_target": all(t < t_val for t in loc_ts),
        "global_history_strictly_before_target": all(t < t_val for t in glb_ts),
        "local_len_matches_graphs": len(loc_ts) == len(history_graphs),
        "global_len_matches_graphs": (global_history is None) or (len(glb_ts) == len(global_history)),
        "facet_bundle_indexed_by_pair_only": pair_level_only,
    }


def prepare_posterior_component_terms(
    base_pair_scores: torch.Tensor,
    e_hat_candidates: torch.Tensor,
    facet_bundle: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Prepare per-component discrete categorical log-posterior parameters matching `ConvTransE.forward_facets`."""
    device = base_pair_scores.device
    d = e_hat_candidates.size(-1)
    inv_sqrt_d = 1.0 / math.sqrt(float(d))

    if facet_bundle is None or len(facet_bundle.get("eff_list", [])) == 0:
        return {"has_active": False, "active_pairs": torch.empty(0, device=device, dtype=torch.long)}

    act_pairs = facet_bundle["active_pairs"]
    if act_pairs.numel() == 0:
        return {"has_active": False, "active_pairs": act_pairs}

    comp_log_alpha = facet_bundle["comp_log_alpha"].float()
    facet_eta = facet_bundle["facet_eta"].float()
    facet_log_alpha = facet_bundle["facet_log_alpha"].float()
    facet_valid = facet_bundle["facet_valid"].bool()
    facet_kappa_2d = facet_bundle.get("facet_kappa")
    if facet_kappa_2d is None:
        facet_kappa_2d = facet_bundle["pair_kappa"][:, None].expand_as(facet_log_alpha)
    facet_kappa_2d = facet_kappa_2d.float()

    native_log_z = facet_bundle.get("log_z_facet")
    if native_log_z is not None:
        log_z_facet = native_log_z.float()
    else:
        n_act, b_max, dim_d = facet_eta.shape
        raw_all = torch.mm(facet_eta.reshape(-1, dim_d), e_hat_candidates.float().T).view(
            n_act, b_max, -1
        ) * inv_sqrt_d
        log_z_facet = torch.logsumexp(raw_all, dim=-1)

    return {
        "has_active": True,
        "active_pairs": act_pairs,
        "comp_log_alpha": comp_log_alpha,
        "facet_eta": facet_eta,
        "facet_log_alpha": facet_log_alpha,
        "facet_valid": facet_valid,
        "facet_kappa_2d": facet_kappa_2d,
        "log_z_facet": log_z_facet,
        "log_p_comp": F.log_softmax(base_pair_scores.float(), dim=-1),
    }


def choose_clear_corner(
    x_norm_curves: list[np.ndarray],
    y_norm_curves: list[np.ndarray],
    candidates: tuple[str, ...] = ("lower right", "upper left", "upper right", "lower left"),
) -> str:
    """Select the legend/annotation corner in normalized [0, 1]^2 axes coordinates with maximum clearance from plotted curves."""
    boxes = {
        "lower right": (0.42, 0.98, 0.02, 0.44),
        "upper left": (0.02, 0.58, 0.56, 0.98),
        "upper right": (0.42, 0.98, 0.56, 0.98),
        "lower left": (0.02, 0.58, 0.02, 0.44),
    }
    xs_all = [np.asarray(x, dtype=np.float64).reshape(-1) for x in x_norm_curves if np.asarray(x).size > 0]
    ys_all = [np.asarray(y, dtype=np.float64).reshape(-1) for y in y_norm_curves if np.asarray(y).size > 0]
    if not xs_all or not ys_all:
        return candidates[0]
    pts_x = np.concatenate(xs_all)
    pts_y = np.concatenate(ys_all)
    valid = np.isfinite(pts_x) & np.isfinite(pts_y)
    if not np.any(valid):
        return candidates[0]
    pts_x, pts_y = pts_x[valid], pts_y[valid]

    best_loc = candidates[0]
    best_score = (-1e9, -1e9)
    for loc in candidates:
        x0, x1, y0, y1 = boxes[loc]
        dx = np.maximum(np.maximum(x0 - pts_x, 0.0), pts_x - x1)
        dy = np.maximum(np.maximum(y0 - pts_y, 0.0), pts_y - y1)
        dist = np.hypot(dx, dy)
        inside_frac = float(np.mean((dx == 0.0) & (dy == 0.0)))
        min_dist = float(np.min(dist))
        mean_dist = float(np.mean(np.minimum(dist, 0.35)))
        # Maximize (-inside_frac, min_dist + 0.5 * mean_dist)
        score = (-inside_frac, min_dist + 0.5 * mean_dist)
        if score > best_score:
            best_score = score
            best_loc = loc
    return best_loc


@contextlib.contextmanager
def scienceplots_style_context(theme: str = "light", use_tex: bool = False):
    """Activate `SciencePlots` ('science' + 'no-latex' by default) with STIX academic serif typography.

    Uses the installed `scienceplots` package directly when present; if `scienceplots` is not yet
    installed in the current environment, applies the exact equivalent `SciencePlots` rcParams
    (4-sided 0.6pt spines, inward major/minor ticks, Type-42 vector fonts, STIX serif/math) so
    rendering is deterministic and crash-free across local and remote GPU environments.
    """
    has_sp = False
    try:
        import scienceplots  # noqa: F401
        has_sp = "science" in plt.style.available
    except ImportError:
        has_sp = False

    is_dark = theme == "dark"
    fg = "#E6EDF3" if is_dark else "#111111"
    bg = "#0E1117" if is_dark else "#FFFFFF"
    panel_bg = "#141923" if is_dark else "#FFFFFF"
    spine_col = "#8B949E" if is_dark else "#111111"

    rc_overrides = {
        "figure.facecolor": bg,
        "axes.facecolor": panel_bg,
        "savefig.facecolor": bg,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "figure.dpi": 180,
        "font.family": "serif",
        "font.serif": [
            "STIX Two Text",
            "Times New Roman",
            "Times",
            "STIXGeneral",
            "CMU Serif",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "text.usetex": bool(use_tex),
        "text.color": fg,
        "axes.labelcolor": fg,
        "axes.edgecolor": spine_col,
        "axes.linewidth": 0.6,
        "axes.labelsize": 7.8,
        "axes.titlesize": 8.1,
        "xtick.color": fg,
        "ytick.color": fg,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "lines.linewidth": 1.1,
        "legend.frameon": False,
        "legend.fontsize": 6.3,
        "legend.handlelength": 1.45,
        "legend.handletextpad": 0.4,
        "legend.labelspacing": 0.22,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }

    if has_sp:
        styles = ["science"] if use_tex else ["science", "no-latex"]
        with plt.style.context(styles), mpl.rc_context(rc_overrides):
            yield True
    else:
        with mpl.rc_context(rc_overrides):
            yield False


@torch.no_grad()
def plot_spherical_mechanism_diagnostics(
    trainer: Any,
    dataset: Any,
    data_loader: Any,
    ent_answers: dict,
    *,
    theme: str = "light",
    layout: str = "polar",
    include_schematic: bool = False,
    figsize: Optional[tuple[float, float]] = None,
    use_tex: bool = False,
    suptitle: Optional[str] = None,
    rgcn_layers: str = "rgcn1",
    norm_eps: float = 1e-6,
    orthogonality_tol: float = 1e-4,
    posterior_recon_tol: float = 1e-3,
    max_batches: Optional[int] = None,
    dpi: int = 600,
    save_path: Optional[str] = "spherical_mechanism_diagnostics.png",
    export_svg: bool = False,
    diagnostics_npz_path: Optional[str] = None,
    show: bool = True,
) -> dict[str, Any]:
    """
    Camera-ready `SciencePlots` empirical diagnostics figure for RELATE's Analysis section.

    Default (`layout="polar"`, `include_schematic=False`, 1x3 circular empirical plots):
      - `(a)` Polar Angle-Norm Distribution (`0°-180°`): Empirical `(angle to base mu_0, ||e||/med)`
        for ground-truth targets vs. raw-norm Top-1 impostors relative to the normalized sphere `R = 1`.
      - `(b)` Polar Equatorial Latitude Rose (`-90°..+90°`): Equal-area empirical rose (`r = sqrt(p)`)
        of captured `RGCNConv` message latitudes before vs. after equatorial projection `Pi_{u_r}^perp`.
      - `(c)` Polar Target Alignment Rose (`0°-180°`): Equal-area empirical rose (`r = sqrt(p)`) of
        paired geodesic angles to ground truth `o*` on `facet_active` queries (`Base mu_0`, `Top-alpha`, `Oracle`).

    Pass `layout="cartesian"` for CDF/density axes. `layout="sphere"` shows paired
    hemisphere maps from native traces only. The maps preserve each pole cosine
    and tangent reference cosine, not distances between d-dimensional points.
    Query poles use ground truth only after inference. Coordinates are available
    in report["sphere_maps"] and can be redrawn without a second forward pass.
    """
    if theme not in {"light", "dark"}:
        raise ValueError(f"Unsupported theme={theme!r}; expected 'light' or 'dark'.")
    if layout not in {"polar", "cartesian", "sphere"}:
        raise ValueError(f"Unsupported layout={layout!r}")
    maps = layout == "sphere"
    if maps:
        from spherical_figure import (
            entry_radii, facet_coordinates, paired_coordinates, plot_spherical_maps, transport_coordinates,
        )
        if include_schematic:
            raise ValueError("The sphere layout only supports empirical observations.")
        message_coords = []
        transport_coords, transport_errors, near_flags = [], [], []
        query_coords = []
        query_ids = []
    if rgcn_layers not in {"rgcn1", "all"}:
        raise ValueError(f"Unsupported rgcn_layers={rgcn_layers!r}; expected 'rgcn1' or 'all'.")

    model = trainer.model
    if getattr(model, "inductive_composer", None) is None:
        raise RuntimeError(
            "plot_spherical_mechanism_diagnostics requires `model.inductive_composer` "
            "(use_inductive_repr=True) so spherical base and vMF posterior scores are distinct."
        )

    was_training = bool(model.training)
    local_ext = model.evolution.evolution_blocks.local_extractor
    rgcn_modules: list[tuple[str, torch.nn.Module]] = [("rgcn1", local_ext.rgcn1)]
    if rgcn_layers == "all" and hasattr(local_ext, "rgcn"):
        rgcn_modules = [("rgcn", local_ext.rgcn), ("rgcn1", local_ext.rgcn1)]
    # The model toggles both layers during qualitative inference.
    previous_trace = [
        (m, m.capture_transport_trace, m.last_transport_trace)
        for m in (local_ext.rgcn1, getattr(local_ext, "rgcn", None))
        if hasattr(m, "capture_transport_trace") and hasattr(m, "last_transport_trace")
    ]

    reg_eval = HistoricalRegimeEvaluator(dataset=dataset)
    d = int(model.embedding_dim)
    sqrt_d = math.sqrt(float(d))
    inv_sqrt_d = 1.0 / sqrt_d
    num_entities = int(model.num_nodes)

    expected_batches: Optional[int] = None
    try:
        expected_batches = len(data_loader)
    except TypeError:
        expected_batches = None

    expected_queries: Optional[int] = None
    if hasattr(dataset, "target_indices") and hasattr(dataset, "msg_graph"):
        try:
            expected_queries = int(
                sum(len(dataset.msg_graph.get_quadruples_at(idx)) for idx in dataset.target_indices)
            )
        except Exception:
            expected_queries = None

    raw_ent_norms = model.ent_embedding.detach().float().norm(dim=-1)
    if not torch.isfinite(raw_ent_norms).all():
        raise FloatingPointError("Non-finite values detected in `model.ent_embedding`.")
    proj_clamp_eps = 1e-12
    raw_ent_mean_sq = model.ent_embedding.detach().double().square().mean(dim=-1)
    num_degenerate_raw_entities = int((raw_ent_mean_sq < proj_clamp_eps).sum().item())
    raw_rel_mean_sq = model.relation_embedding().detach().double().square().mean(dim=-1)
    num_degenerate_raw_relations = int((raw_rel_mean_sq < proj_clamp_eps).sum().item())
    median_ent_norm = float(raw_ent_norms.median().clamp_min(norm_eps).item())
    raw_radius_ratio_sd = (raw_ent_norms / sqrt_d).detach()
    norm_ratio_median_cpu = (raw_ent_norms / median_ent_norm).cpu().numpy()
    norm_ratio_sd_cpu = raw_radius_ratio_sd.cpu().numpy()

    supports_native_trace = all(hasattr(mod, "capture_transport_trace") for _, mod in rgcn_modules)
    transport_capture_mode = "native_rgcn_trace" if supports_native_trace else "unavailable"

    total_msg_instances = 0
    valid_msg_instances = 0
    zero_norm_msg_excluded = 0
    zero_pole_msg_excluded = 0
    sum_abs_cos_pre = 0.0
    sum_abs_cos_post = 0.0
    max_abs_cos_pre = 0.0
    max_abs_cos_post = 0.0
    sum_lat_pre_deg = 0.0
    sum_lat_post_deg = 0.0
    sum_sq_lat_pre_deg = 0.0
    sum_sq_lat_post_deg = 0.0
    max_abs_lat_pre_deg = 0.0
    max_abs_lat_post_deg = 0.0
    within_tol_post_count = 0
    max_pole_norm_sd_err = 0.0
    pt_valid_msg_instances = 0
    pt_near_antipodal_instances = 0
    pt_within_tol_dst_count = 0
    max_pt_dst_abs_cos = 0.0
    max_pt_non_antipodal_dst_abs_cos = 0.0
    max_pt_near_antipodal_dst_abs_cos = 0.0
    max_pt_isometry_rel_err = 0.0
    num_degenerate_pole_instances = 0

    abs_cos_pre_samples: list[np.ndarray] = []
    abs_cos_post_samples: list[np.ndarray] = []
    # Full mathematical support [-90.0, 90.0] deg for equatorial latitude = arcsin(z) (zero clipping!)
    lat_hist_bins = np.linspace(-90.0, 90.0, 37)  # 5-deg bins for crisp polar rose & density plots
    hist_lat_pre_counts = np.zeros(len(lat_hist_bins) - 1, dtype=np.int64)
    hist_lat_post_counts = np.zeros(len(lat_hist_bins) - 1, dtype=np.int64)

    def _make_rgcn_post_hook(_layer_name: str):
        def _post_hook(mod, _inp, _out):
            nonlocal total_msg_instances, valid_msg_instances, zero_norm_msg_excluded, zero_pole_msg_excluded
            nonlocal sum_abs_cos_pre, sum_abs_cos_post, max_abs_cos_pre, max_abs_cos_post
            nonlocal sum_lat_pre_deg, sum_lat_post_deg, sum_sq_lat_pre_deg, sum_sq_lat_post_deg
            nonlocal max_abs_lat_pre_deg, max_abs_lat_post_deg, within_tol_post_count, max_pole_norm_sd_err
            nonlocal pt_valid_msg_instances, pt_near_antipodal_instances, pt_within_tol_dst_count
            nonlocal max_pt_dst_abs_cos, max_pt_non_antipodal_dst_abs_cos, max_pt_near_antipodal_dst_abs_cos
            nonlocal max_pt_isometry_rel_err, num_degenerate_pole_instances
            nonlocal hist_lat_pre_counts, hist_lat_post_counts

            tr = getattr(mod, "last_transport_trace", None)
            if tr is None:
                if maps:
                    raise RuntimeError(f"Missing native transport trace for {_layer_name}")
                return
            et = tr["edge_type"]
            if et.numel() == 0:
                return

            x_pre = tr["x_src_pre_transport"].detach().float()
            m_post = tr["msg_post_transport"].detach().float()
            u_pole = tr["u_pole"].detach().float()
            poles_e = u_pole[et]
            if maps:
                message_coords.append(paired_coordinates(poles_e, tr["x_dst"], x_pre, m_post, norm_eps))
                coords, errors, flags = transport_coordinates(tr, norm_eps)
                transport_coords.append(coords)
                transport_errors.append(errors)
                near_flags.append(flags)

            pole_sd_err = float((u_pole.norm(dim=-1) / sqrt_d - 1.0).abs().max().item())
            max_pole_norm_sd_err = max(max_pole_norm_sd_err, pole_sd_err)
            num_degenerate_pole_instances = num_degenerate_pole_instances + int(((u_pole.norm(dim=-1) / sqrt_d - 1.0).abs() > 1e-4).sum().item())

            total_msg_instances = total_msg_instances + int(et.numel())
            norm_pre = x_pre.norm(dim=-1)
            norm_post = m_post.norm(dim=-1)
            norm_pole = poles_e.norm(dim=-1)

            valid_pole = norm_pole > norm_eps
            valid_msg = (norm_pre > norm_eps) & (norm_post > norm_eps)
            valid_all = valid_pole & valid_msg

            zero_pole_msg_excluded = zero_pole_msg_excluded + int((~valid_pole).sum().item())
            zero_norm_msg_excluded = zero_norm_msg_excluded + int((valid_pole & (~valid_msg)).sum().item())
            if not bool(valid_all.any().item()):
                return

            xp = x_pre[valid_all]
            mp = m_post[valid_all]
            up = poles_e[valid_all]
            z_pre = ((xp * up).sum(dim=-1) / (norm_pre[valid_all] * norm_pole[valid_all])).clamp(-1.0, 1.0)
            z_post = ((mp * up).sum(dim=-1) / (norm_post[valid_all] * norm_pole[valid_all])).clamp(-1.0, 1.0)

            lat_pre = torch.rad2deg(torch.asin(z_pre)).cpu().numpy().astype(np.float64)
            lat_post = torch.rad2deg(torch.asin(z_post)).cpu().numpy().astype(np.float64)
            az_pre = z_pre.abs().cpu().numpy().astype(np.float64)
            az_post = z_post.abs().cpu().numpy().astype(np.float64)

            n_v = int(az_pre.size)
            valid_msg_instances = valid_msg_instances + n_v
            sum_abs_cos_pre = sum_abs_cos_pre + float(np.sum(az_pre))
            sum_abs_cos_post = sum_abs_cos_post + float(np.sum(az_post))
            max_abs_cos_pre = max(max_abs_cos_pre, float(np.max(az_pre)))
            max_abs_cos_post = max(max_abs_cos_post, float(np.max(az_post)))

            sum_lat_pre_deg = sum_lat_pre_deg + float(np.sum(lat_pre))
            sum_lat_post_deg = sum_lat_post_deg + float(np.sum(lat_post))
            sum_sq_lat_pre_deg = sum_sq_lat_pre_deg + float(np.sum(lat_pre * lat_pre))
            sum_sq_lat_post_deg = sum_sq_lat_post_deg + float(np.sum(lat_post * lat_post))
            max_abs_lat_pre_deg = max(max_abs_lat_pre_deg, float(np.max(np.abs(lat_pre))))
            max_abs_lat_post_deg = max(max_abs_lat_post_deg, float(np.max(np.abs(lat_post))))
            within_tol_post_count = within_tol_post_count + int(np.sum(az_post <= orthogonality_tol))

            c_pre, _ = np.histogram(lat_pre, bins=lat_hist_bins)
            c_post, _ = np.histogram(lat_post, bins=lat_hist_bins)
            hist_lat_pre_counts = hist_lat_pre_counts + c_pre
            hist_lat_post_counts = hist_lat_post_counts + c_post

            if "msg_parallel_transported" in tr and "x_dst" in tr:
                m_pt = tr["msg_parallel_transported"].detach().float()[valid_all]
                x_d = tr["x_dst"].detach().float()[valid_all]
                near_anti_all = (
                    tr["pt_near_antipodal"].detach().bool()[valid_all]
                    if "pt_near_antipodal" in tr
                    else ((float(d) + (up * x_d).sum(dim=-1)) <= (float(d) * torch.finfo(up.dtype).eps))
                )
                norm_pt = m_pt.norm(dim=-1)
                norm_xd = x_d.norm(dim=-1)
                norm_eq = norm_post[valid_all]
                valid_pt = (norm_pt > norm_eps) & (norm_xd > norm_eps)
                if bool(valid_pt.any().item()):
                    cos_dst = (
                        (m_pt[valid_pt] * x_d[valid_pt]).sum(dim=-1)
                        / (norm_pt[valid_pt] * norm_xd[valid_pt])
                    ).abs()
                    near_anti_v = near_anti_all[valid_pt]
                    iso_err = ((norm_pt[valid_pt] - norm_eq[valid_pt]).abs() / norm_eq[valid_pt])
                    pt_valid_msg_instances = pt_valid_msg_instances + int(valid_pt.sum().item())
                    pt_near_antipodal_instances = pt_near_antipodal_instances + int(near_anti_v.sum().item())
                    pt_within_tol_dst_count = pt_within_tol_dst_count + int((cos_dst <= orthogonality_tol).sum().item())
                    max_pt_dst_abs_cos = max(max_pt_dst_abs_cos, float(cos_dst.max().item()))
                    if bool((~near_anti_v).any().item()):
                        max_pt_non_antipodal_dst_abs_cos = max(
                            max_pt_non_antipodal_dst_abs_cos, float(cos_dst[~near_anti_v].max().item())
                        )
                    if bool(near_anti_v.any().item()):
                        max_pt_near_antipodal_dst_abs_cos = max(
                            max_pt_near_antipodal_dst_abs_cos, float(cos_dst[near_anti_v].max().item())
                        )
                    max_pt_isometry_rel_err = max(max_pt_isometry_rel_err, float(iso_err.max().item()))

            if n_v > 0:
                abs_cos_pre_samples.append(az_pre)
                abs_cos_post_samples.append(az_post)

        return _post_hook

    num_seen_batches = 0
    num_processed_batches = 0
    num_skipped_batches = 0
    num_seen_queries = 0
    num_evaluated_queries = 0
    num_skipped_queries = 0

    ranks_raw_reweighted_list: list[np.ndarray] = []
    ranks_sphere_base_list: list[np.ndarray] = []
    ranks_vmf_post_list: list[np.ndarray] = []
    margins_base_list: list[np.ndarray] = []
    margins_post_list: list[np.ndarray] = []

    target_norm_med_all_list: list[np.ndarray] = []
    impostor_norm_med_all_list: list[np.ndarray] = []
    target_norm_sd_all_list: list[np.ndarray] = []
    impostor_norm_sd_all_list: list[np.ndarray] = []
    ang_base_all_list: list[np.ndarray] = []
    ang_impostor_all_list: list[np.ndarray] = []
    half_peak_base_all_list: list[np.ndarray] = []
    base_beta_all_list: list[np.ndarray] = []
    beta_q_all_list: list[np.ndarray] = []
    tilted_tv_emp_list: list[np.ndarray] = []
    tilted_tv_bound_list: list[np.ndarray] = []
    pre_tilt_eps_list: list[np.ndarray] = []

    target_norm_med_dist_list: list[np.ndarray] = []
    impostor_norm_med_dist_list: list[np.ndarray] = []
    ang_target_dist_list: list[np.ndarray] = []
    ang_impostor_dist_list: list[np.ndarray] = []
    reversal_verified_dist_list: list[np.ndarray] = []

    has_valid_facet_all_list: list[np.ndarray] = []
    gt_in_facet_pool_all_list: list[np.ndarray] = []
    ang_nearest_facet_active_list: list[np.ndarray] = []
    ang_top_prior_facet_active_list: list[np.ndarray] = []
    ang_top_post_facet_active_list: list[np.ndarray] = []
    half_peak_nearest_active_list: list[np.ndarray] = []

    prior_facet_mass_all_list: list[np.ndarray] = []
    vmf_resp_all_list: list[np.ndarray] = []
    tier_weights_all_list: list[np.ndarray] = []
    prior_tier_weights_all_list: list[np.ndarray] = []
    regimes_all_list: list[str] = []

    top_facet_rbar_samples: list[np.ndarray] = []
    tail_facet_rbar_samples: list[np.ndarray] = []
    tail_facet_r_kappa_samples: list[np.ndarray] = []
    tail_facet_kappa_bar_samples: list[np.ndarray] = []
    tail_facet_offset_sd_samples: list[np.ndarray] = []
    top_facet_kap_unit_samples: list[np.ndarray] = []
    tail_facet_kap_unit_samples: list[np.ndarray] = []
    total_top_facets_seen = 0
    total_tail_facets_seen = 0
    total_residual_tail_pairs_seen = 0
    max_tail_shrinkage_identity_err = 0.0

    stage_cross_tail_list: list[np.ndarray] = []
    stage_peer_anc_tail_list: list[np.ndarray] = []
    stage_peer_sub_tail_list: list[np.ndarray] = []
    stage_peer_q_tail_list: list[np.ndarray] = []
    stage_role_q_tail_list: list[np.ndarray] = []
    stage_final_q_tail_list: list[np.ndarray] = []

    max_posterior_recon_err = 0.0
    max_candidate_norm_sd_err = 0.0
    causality_violations = 0

    hooks = []
    model.eval()
    try:
        if maps:
            radii = entry_radii(model)
        if supports_native_trace:
            for lname, mod in rgcn_modules:
                mod.capture_transport_trace = True
                hooks.append(mod.register_forward_hook(_make_rgcn_post_hook(lname)))

        raw_iter = islice(data_loader, max_batches) if max_batches is not None else data_loader
        iterator = tqdm(raw_iter, desc="Spherical mechanism diagnostics", leave=False, file=sys.stdout)
        for batch in iterator:
            num_seen_batches = num_seen_batches + 1
            (
                history_graphs,
                target_quads,
                _,
                history_times,
                target_time,
                global_history,
                global_history_times,
            ) = trainer._prepare_batch(batch)

            bsz_q = int(target_quads.size(0))
            num_seen_queries = num_seen_queries + bsz_q
            if bsz_q == 0:
                num_skipped_batches = num_skipped_batches + 1
                continue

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
            aux = model.last_auxiliary
            if aux is None or "pair_ent_score" not in aux:
                raise RuntimeError(
                    f"Batch {num_seen_batches - 1}: Missing `pair_ent_score` in `model.last_auxiliary`."
                )

            post_pair = aux["pair_ent_score"]
            q2p = aux["q_to_pair"]
            bundle = aux.get("_qual_facet_bundle")
            ent_state = aux.get("_qual_ent_state")
            q_sub_state = aux.get("_qual_q_sub_state")
            q_rel_state = aux.get("_qual_q_rel_state")

            if ent_state is None or q_sub_state is None or q_rel_state is None:
                raise RuntimeError(
                    "Model forward with `_capture_qualitative=True` did not populate `_qual_ent_state`, "
                    "`_qual_q_sub_state`, or `_qual_q_rel_state`."
                )

            if maps and ("comp_pair_ent_score" not in aux or bundle is None
                         or bundle.get("precomputed_eta_comp") is None):
                raise RuntimeError("Sphere maps require native base scores and base directions.")
            # Never fallback posterior score as base score
            if "comp_pair_ent_score" in aux:
                base_pair = aux["comp_pair_ent_score"]
            elif bundle is None or len(bundle.get("eff_list", [])) == 0:
                eta_tmp = (
                    bundle.get("precomputed_eta_comp")
                    if bundle is not None and bundle.get("precomputed_eta_comp") is not None
                    else model.ent_decoder.encode_pair_representations(q_sub_state, q_rel_state)
                )
                base_pair = torch.mm(eta_tmp, ent_state.transpose(1, 0)) * inv_sqrt_d
            else:
                raise RuntimeError(
                    f"Batch {num_seen_batches - 1}: Active facets exist, but `comp_pair_ent_score` is missing. "
                    "Refusing to fallback posterior score into base score."
                )

            num_pairs = int(q_sub_state.size(0))
            if base_pair.shape != (num_pairs, num_entities) or post_pair.shape != (num_pairs, num_entities):
                raise RuntimeError(
                    f"Pair score shape mismatch: base={tuple(base_pair.shape)}, "
                    f"post={tuple(post_pair.shape)}, expected={(num_pairs, num_entities)}."
                )
            if q2p.numel() != bsz_q or int(q2p.max().item()) >= num_pairs or int(q2p.min().item()) < 0:
                raise RuntimeError("Invalid `q_to_pair` mapping from target_quads to unique (s, r) pairs.")

            causality = verify_temporal_causality(
                history_graphs, global_history, history_times, global_history_times, target_time, bundle
            )
            if not all(causality.values()):
                causality_violations = causality_violations + 1
                if maps:
                    raise RuntimeError(f"Invalid history or facet indexing in batch {num_seen_batches}")

            cand_sd_err = float((ent_state.detach().float().norm(dim=-1) / sqrt_d - 1.0).abs().max().item())
            max_candidate_norm_sd_err = max(max_candidate_norm_sd_err, cand_sd_err)

            num_processed_batches = num_processed_batches + 1
            num_evaluated_queries = num_evaluated_queries + bsz_q

            targets = target_quads[:, 2].long()
            flt = RankingEvaluator.lookup_entity_answers(target_quads, ent_answers)

            post_s = post_pair[q2p].float()
            base_s = base_pair[q2p].float()
            raw_reweighted_s = base_s * raw_radius_ratio_sd[None, :].to(base_s.dtype)

            if not (torch.isfinite(post_s).all() and torch.isfinite(base_s).all() and torch.isfinite(raw_reweighted_s).all()):
                raise FloatingPointError(f"Non-finite entity scores encountered in batch {num_seen_batches - 1}.")

            r_post = compute_filtered_ranks(post_s, targets, flt).cpu().numpy().astype(np.float64)
            r_base = compute_filtered_ranks(base_s, targets, flt).cpu().numpy().astype(np.float64)
            r_rawn = compute_filtered_ranks(raw_reweighted_s, targets, flt).cpu().numpy().astype(np.float64)

            ranks_vmf_post_list.append(r_post)
            ranks_sphere_base_list.append(r_base)
            ranks_raw_reweighted_list.append(r_rawn)

            margins_base_list.append(compute_filtered_score_margins(base_s, targets, flt).cpu().numpy().astype(np.float64))
            margins_post_list.append(compute_filtered_score_margins(post_s, targets, flt).cpu().numpy().astype(np.float64))

            t_ref = global_history_times if global_history_times else history_times
            w_start = int(min(t_ref)) if t_ref else int(target_quads[0, 3].item())
            for s_i, r_i, o_i, t_i in target_quads[:, :4].detach().cpu().tolist():
                regimes_all_list.append(
                    reg_eval.classify_query(int(s_i), int(r_i), int(o_i), int(t_i), w_start)["regime"]
                )

            eta_0_pairs = (
                bundle.get("precomputed_eta_comp")
                if bundle is not None and bundle.get("precomputed_eta_comp") is not None
                else model.ent_decoder.encode_pair_representations(q_sub_state, q_rel_state)
            ).detach().float()
            eta_tilt_pairs = (
                bundle.get("precomputed_eta_tilt").detach().float()
                if bundle is not None and bundle.get("precomputed_eta_tilt") is not None
                else eta_0_pairs * torch.rsqrt(1.0 + eta_0_pairs.square().sum(dim=-1, keepdim=True))
            )

            e_unit = F.normalize(ent_state.detach().float(), dim=-1)
            eta_0_q = eta_0_pairs[q2p]
            eta_0_norm = eta_0_q.norm(dim=-1)
            beta_0_q = eta_0_norm.cpu().numpy().astype(np.float64)
            base_beta_all_list.append(beta_0_q)
            beta_tilt_q = eta_tilt_pairs[q2p].norm(dim=-1).cpu().numpy().astype(np.float64)
            beta_q_all_list.append(beta_tilt_q)
            hw_base_deg, _ = compute_vmf_half_peak_angle_deg(beta_0_q)
            half_peak_base_all_list.append(hw_base_deg)

            # Empirical verification of post-tilt TV bound on B_{r^*} using the exact forward tilting parameter `eta_tilt_pairs`:
            #   ||P_{q, r^*} - P_tilde_{q, r^*}||_TV <= (eps_tilde_{r^*} * exp(2 * beta_tilt(q))) / ((1 - eps_tilde_{r^*}) + eps_tilde_{r^*} * exp(2 * beta_tilt(q)))
            ind_comp = getattr(model, "inductive_composer", None)
            if ind_comp is not None and "evidence_log_kernel" in aux:
                g_snaps = (
                    list(global_history)[-ind_comp.max_history_len :]
                    if global_history is not None
                    else list(history_graphs)[-model.L :]
                )
                ev_log_k = aux["evidence_log_kernel"]
                if len(g_snaps) > 0 and ev_log_k.size(1) > 0:
                    w_topo_tv = ind_comp.graph_index.get_window(
                        g_snaps,
                        num_entities,
                        int(model.num_rels),
                        int(ev_log_k.size(1)),
                        int(ind_comp.max_history_len),
                        ent_state.device,
                        ent_state.dtype,
                        kernel=ev_log_k.detach().exp().to(ent_state.dtype),
                        mass_eps=ind_comp.kernel_mass_eps,
                        max_basis_per_rel=ind_comp.max_basis_per_rel,
                        use_role=ind_comp.use_role_prototype,
                        use_basis=(ind_comp.use_peer_prototype and ind_comp.use_memory_facets),
                        use_local=(
                            ind_comp.use_context_prototype
                            or ind_comp.use_peer_prototype
                            or ind_comp.use_memory_facets
                        ),
                    )
                    r_topo_tv = w_topo_tv.get("role_topo") if w_topo_tv is not None else None
                    if r_topo_tv is not None and int(r_topo_tv["n_u"]) > 0:
                        pair_q_tv = aux.get("_qual_pair_queries")
                        if pair_q_tv is not None and pair_q_tv.size(0) == eta_0_pairs.size(0):
                            avail_r_tv = r_topo_tv["avail_rel_mask"]
                            pair_rels_tv = pair_q_tv[:, 1]
                            act_pr_tv = avail_r_tv[pair_rels_tv]
                            if bool(act_pr_tv.any().item()):
                                n_u_tv = int(r_topo_tv["n_u"])
                                u_rel_tv = r_topo_tv["u_rel"]
                                u_dst_tv = r_topo_tv["u_dst"]
                                rd_mass_tv = r_topo_tv["rd_mass"].double()
                                rel_tot_tv = r_topo_tv["rel_total_mass"].double()
                                p_full_u = rd_mass_tv / rel_tot_tv[u_rel_tv].clamp_min(1e-30)
                                keep_u_mask = torch.zeros(n_u_tv, device=ent_state.device, dtype=torch.bool)
                                keep_u_mask = keep_u_mask.index_fill(0, r_topo_tv["top_idx"], True)

                                act_p_ids = torch.nonzero(act_pr_tv, as_tuple=False).squeeze(-1)
                                ent_f64 = ent_state.detach().double()
                                eta_p_f64 = eta_tilt_pairs.double()
                                beta_p_f64 = eta_p_f64.norm(dim=-1)
                                tv_indices, tv_rows = [], []

                                for pid_t in act_p_ids.tolist():
                                    rid_t = int(pair_rels_tv[pid_t].item())
                                    m_ru = u_rel_tv == rid_t
                                    if not bool(m_ru.any().item()):
                                        continue
                                    pf_r = p_full_u[m_ru]
                                    kp_r = keep_u_mask[m_ru]
                                    dst_r_u = u_dst_tv[m_ru]
                                    kept_mass_r = float(pf_r[kp_r].sum().item())
                                    eps_r = max(0.0, min(1.0 - kept_mass_r, 1.0))

                                    dots_r = (ent_f64[dst_r_u] @ eta_p_f64[pid_t]) * inv_sqrt_d
                                    m_shift = dots_r.max()
                                    w_tilt = (dots_r - m_shift).exp()
                                    unnorm_full = pf_r * w_tilt
                                    z_full_r = float(unnorm_full.sum().item())
                                    z_keep_r = float(unnorm_full[kp_r].sum().item())
                                    # Exact algebraic identity for conditional truncation + exponential tilting:
                                    #   ||P_{q,r} - P_tilde_{q,r}||_TV = 1 - (Z_keep / Z_full) = Z_tail / Z_full
                                    tv_actual = (
                                        max(0.0, min(1.0 - (z_keep_r / z_full_r), 1.0))
                                        if z_full_r > 0.0
                                        else 0.0
                                    )
                                    beta_val = float(beta_p_f64[pid_t].item())
                                    if eps_r <= 0.0:
                                        tv_ub = 0.0
                                    elif 2.0 * beta_val > 80.0:
                                        tv_ub = 1.0
                                    else:
                                        e2b = math.exp(2.0 * beta_val)
                                        tv_ub = (eps_r * e2b) / ((1.0 - eps_r) + eps_r * e2b)
                                    tv_indices.append(pid_t)
                                    tv_rows.append((tv_actual, tv_ub, eps_r))

                                tv_table = ent_f64.new_full((pair_q_tv.size(0), 3), float("nan")).index_copy(
                                    0, act_p_ids.new_tensor(tv_indices), ent_f64.new_tensor(tv_rows).reshape(-1, 3)
                                )
                                q_tv_emp, q_tv_bnd, q_eps_pre = tv_table[q2p].cpu().numpy().T
                                fin_tv = np.isfinite(q_tv_emp) & np.isfinite(q_tv_bnd)
                                if np.any(fin_tv):
                                    tilted_tv_emp_list.append(q_tv_emp[fin_tv])
                                    tilted_tv_bound_list.append(q_tv_bnd[fin_tv])
                                    pre_tilt_eps_list.append(q_eps_pre[fin_tv])

            valid_eta0 = eta_0_norm > norm_eps
            valid_entity = ent_state.detach().float().norm(dim=-1) > norm_eps
            mu_0_unit = F.normalize(eta_0_q, dim=-1)

            rn_neg = mask_filtered_scores(raw_reweighted_s, targets, flt, strict=True)
            rn_neg = rn_neg.scatter(1, targets.unsqueeze(1), float("-inf"))
            imp_ids = rn_neg.argmax(dim=-1)

            tgt_cpu = targets.cpu().numpy()
            imp_cpu = imp_ids.cpu().numpy()
            tgt_u = e_unit[targets]
            imp_u = e_unit[imp_ids]

            cos_tgt = (mu_0_unit * tgt_u).sum(dim=-1).clamp(-1.0, 1.0)
            cos_imp = (mu_0_unit * imp_u).sum(dim=-1).clamp(-1.0, 1.0)
            ang_tgt_deg = torch.rad2deg(torch.acos(cos_tgt)).cpu().numpy().astype(np.float64)
            ang_imp_deg = torch.rad2deg(torch.acos(cos_imp)).cpu().numpy().astype(np.float64)
            ang_tgt_deg = np.where((valid_eta0 & valid_entity[targets]).cpu().numpy(), ang_tgt_deg, np.nan)
            ang_imp_deg = np.where((valid_eta0 & valid_entity[imp_ids]).cpu().numpy(), ang_imp_deg, np.nan)

            t_nr_med = norm_ratio_median_cpu[tgt_cpu]
            i_nr_med = norm_ratio_median_cpu[imp_cpu]

            target_norm_med_all_list.append(t_nr_med)
            impostor_norm_med_all_list.append(i_nr_med)
            target_norm_sd_all_list.append(norm_ratio_sd_cpu[tgt_cpu])
            impostor_norm_sd_all_list.append(norm_ratio_sd_cpu[imp_cpu])
            ang_base_all_list.append(ang_tgt_deg)
            ang_impostor_all_list.append(ang_imp_deg)

            distorted_mask = r_rawn > r_base
            if np.any(distorted_mask):
                target_norm_med_dist_list.append(t_nr_med[distorted_mask])
                impostor_norm_med_dist_list.append(i_nr_med[distorted_mask])
                ang_target_dist_list.append(ang_tgt_deg[distorted_mask])
                ang_impostor_dist_list.append(ang_imp_deg[distorted_mask])

                raw_true_s = raw_reweighted_s.gather(1, targets.unsqueeze(1)).squeeze(1).cpu().numpy()
                raw_imp_s = raw_reweighted_s.gather(1, imp_ids.unsqueeze(1)).squeeze(1).cpu().numpy()
                sph_true_s = base_s.gather(1, targets.unsqueeze(1)).squeeze(1).cpu().numpy()
                sph_imp_s = base_s.gather(1, imp_ids.unsqueeze(1)).squeeze(1).cpu().numpy()
                rev_ok = (raw_imp_s[distorted_mask] >= raw_true_s[distorted_mask]) & (
                    sph_true_s[distorted_mask] > sph_imp_s[distorted_mask]
                )
                reversal_verified_dist_list.append(rev_ok.astype(np.float64))

            if maps:
                # Keep query order, including inactive and degenerate rows.
                batch_coords = np.full((bsz_q, 3, 3), np.nan)
                query_ids.append(target_quads[:, :4].detach().cpu().numpy())
            has_valid_q = np.zeros(bsz_q, dtype=bool)
            gt_in_pool_q = np.zeros(bsz_q, dtype=bool)
            prior_f_mass_q = np.zeros(bsz_q, dtype=np.float64)
            vmf_resp_q = np.zeros(bsz_q, dtype=np.float64)
            tier_w_q = np.tile(np.eye(1, 5), (bsz_q, 1))
            prior_tier_w_q = tier_w_q

            if bundle is not None and "facet_dir" in bundle and "facet_ent_id" in bundle and "facet_valid" in bundle:
                f_val_b = bundle["facet_valid"].bool()
                if bool(f_val_b.any().item()):
                    f_eids_b = bundle["facet_ent_id"]
                    rbar_b = (bundle["facet_dir"].detach().float().norm(dim=-1) * inv_sqrt_d)
                    kap_u_b = (bundle["facet_kappa"].detach().float() * sqrt_d)
                    top_m = f_val_b & (f_eids_b >= 0)
                    tail_m = f_val_b & (f_eids_b < 0)
                    n_top_b = int(top_m.sum().item())
                    n_tail_b = int(tail_m.sum().item())
                    total_top_facets_seen = total_top_facets_seen + n_top_b
                    total_tail_facets_seen = total_tail_facets_seen + n_tail_b
                    if n_top_b > 0:
                        rb_t = rbar_b[top_m].cpu().numpy().astype(np.float64)
                        ku_t = kap_u_b[top_m].cpu().numpy().astype(np.float64)
                        top_facet_rbar_samples.append(rb_t)
                        top_facet_kap_unit_samples.append(ku_t)
                    if n_tail_b > 0:
                        rb_tl = rbar_b[tail_m].cpu().numpy().astype(np.float64)
                        ku_tl = kap_u_b[tail_m].cpu().numpy().astype(np.float64)
                        tail_facet_rbar_samples.append(rb_tl)
                        tail_facet_kap_unit_samples.append(ku_tl)
                    if (
                        n_tail_b > 0
                        and "tail_has_residual" in bundle
                        and "tail_kappa_bar" in bundle
                        and "tail_r_kappa" in bundle
                        and "tail_evidence_offset_over_sqrt_d" in bundle
                    ):
                        res_m = bundle["tail_has_residual"].bool()
                        if bool(res_m.any().item()):
                            kb_v = bundle["tail_kappa_bar"][res_m].detach().double()
                            rk_v = bundle["tail_r_kappa"][res_m].detach().double()
                            off_v = bundle["tail_evidence_offset_over_sqrt_d"][res_m].detach().double()
                            total_residual_tail_pairs_seen = total_residual_tail_pairs_seen + int(kb_v.numel())
                            # Verify ||eta_bar_tail - eta_0(q)||_2 / sqrt(d) == kappa_bar_tail * R_{kappa, tail}
                            id_err = float((off_v - kb_v * rk_v).abs().max().item())
                            max_tail_shrinkage_identity_err = max(max_tail_shrinkage_identity_err, id_err)
                            tail_facet_kappa_bar_samples.append(kb_v.cpu().numpy().astype(np.float64))
                            tail_facet_r_kappa_samples.append(rk_v.cpu().numpy().astype(np.float64))
                            tail_facet_offset_sd_samples.append(off_v.cpu().numpy().astype(np.float64))

            if "cross_trunc_tail_mass" in aux:
                stage_cross_tail_list.append(aux["cross_trunc_tail_mass"].detach().double().cpu().numpy())
                stage_peer_anc_tail_list.append(aux["peer_anchor_trunc_tail_mass"].detach().double().cpu().numpy())
                stage_peer_sub_tail_list.append(aux["peer_subject_trunc_tail_mass"].detach().double().cpu().numpy())
                stage_peer_q_tail_list.append(aux["peer_query_trunc_tail_mass"].detach().double().cpu().numpy())
                stage_role_q_tail_list.append(aux["role_query_trunc_tail_mass"].detach().double().cpu().numpy())
            if bundle is not None and "trunc_tail_mass" in bundle and len(bundle.get("eff_list", [])) > 0:
                stage_final_q_tail_list.append(bundle["trunc_tail_mass"].detach().double().cpu().numpy())

            comp_info = prepare_posterior_component_terms(
                base_pair_scores=base_pair,
                e_hat_candidates=ent_state.detach().float(),
                facet_bundle=bundle,
            )

            if comp_info["has_active"]:
                act_p = comp_info["active_pairs"]
                p_to_act = torch.full((num_pairs,), -1, device=act_p.device, dtype=torch.long)
                p_to_act = p_to_act.index_copy(0, act_p, torch.arange(act_p.numel(), device=act_p.device))

                q_act = p_to_act[q2p]
                in_act = q_act >= 0
                if bool(in_act.any().item()):
                    iq = torch.nonzero(in_act, as_tuple=False).squeeze(-1)
                    ai = q_act[iq]

                    f_valid_sub = comp_info["facet_valid"][ai]
                    f_norm_sub = comp_info["facet_eta"][ai].norm(dim=-1)
                    valid_dir_sub = f_valid_sub & (f_norm_sub > norm_eps)
                    has_any_valid = valid_dir_sub.any(dim=-1)
                    if bool(has_any_valid.any().item()):
                        iq_v = iq[has_any_valid]
                        ai_v = ai[has_any_valid]
                        iq_v_np = iq_v.cpu().numpy()
                        has_valid_q = np.isin(np.arange(bsz_q), iq_v_np)

                        f_eta = comp_info["facet_eta"][ai_v]
                        f_val = comp_info["facet_valid"][ai_v]
                        vdir_f = valid_dir_sub[has_any_valid]
                        f_loga = comp_info["facet_log_alpha"][ai_v]
                        f_kap2d = comp_info["facet_kappa_2d"][ai_v]
                        log_zf = comp_info["log_z_facet"][ai_v]
                        c_loga = comp_info["comp_log_alpha"][ai_v]

                        if bundle is not None and "tier_weights" in bundle:
                            tw_v = bundle["tier_weights"][ai_v].detach().float().cpu().numpy().astype(np.float64)
                            tier_w_q = with_rows(tier_w_q, iq_v_np, tw_v)
                        if bundle is not None and "prior_tier_weights" in bundle:
                            ptw_v = bundle["prior_tier_weights"][ai_v].detach().float().cpu().numpy().astype(np.float64)
                            prior_tier_w_q = with_rows(prior_tier_w_q, iq_v_np, ptw_v)

                        if bundle is not None and "facet_ent_id" in bundle:
                            f_eids = bundle["facet_ent_id"][ai_v]
                            gt_hit = ((f_eids == targets[iq_v].unsqueeze(1)) & f_val).any(dim=-1)
                            gt_in_pool_q = with_rows(gt_in_pool_q, iq_v_np, gt_hit.cpu().numpy())

                        alpha_0 = c_loga.exp().clamp(0.0, 1.0)
                        prior_f_mass_q = with_rows(prior_f_mass_q, iq_v_np, (1.0 - alpha_0).cpu().numpy().astype(np.float64))

                        tgt_v = targets[iq_v]
                        tgt_ehat = ent_state.detach().float()[tgt_v]
                        log_base_c = comp_info["log_p_comp"][q2p[iq_v], tgt_v] + c_loga
                        raw_f_tgt = torch.einsum("mbd,md->mb", f_eta, tgt_ehat) * inv_sqrt_d
                        log_facets_c = ((raw_f_tgt - log_zf) + f_loga).masked_fill(~f_val, float("-inf"))
                        log_facets_sum = torch.logsumexp(log_facets_c, dim=1)
                        log_tot_recon = torch.logaddexp(log_base_c, log_facets_sum)

                        actual_post_tgt = post_s[iq_v, tgt_v]
                        recon_err = float((log_tot_recon - actual_post_tgt).abs().max().item())
                        max_posterior_recon_err = max(max_posterior_recon_err, recon_err)

                        resp_vmf = torch.exp(log_facets_sum - log_tot_recon).clamp(0.0, 1.0)
                        vmf_resp_q = with_rows(vmf_resp_q, iq_v_np, resp_vmf.cpu().numpy().astype(np.float64))

                        f_mu = F.normalize(f_eta, dim=-1)
                        cos_f_all = torch.einsum("mbd,md->mb", f_mu, tgt_u[iq_v]).clamp(-1.0, 1.0)
                        ar_d = torch.arange(iq_v.numel(), device=f_eta.device)
                        kap_unit_f = f_kap2d * sqrt_d

                        j_oracle = cos_f_all.masked_fill(~vdir_f, -2.0).argmax(dim=1)
                        ang_oracle = torch.rad2deg(torch.acos(cos_f_all[ar_d, j_oracle])).cpu().numpy().astype(np.float64)
                        hw_oracle, _ = compute_vmf_half_peak_angle_deg(
                            kap_unit_f[ar_d, j_oracle].cpu().numpy().astype(np.float64)
                        )

                        j_prior = f_loga.masked_fill(~vdir_f, float("-inf")).argmax(dim=1)
                        ang_prior = torch.rad2deg(torch.acos(cos_f_all[ar_d, j_prior])).cpu().numpy().astype(np.float64)

                        j_post = log_facets_c.masked_fill(~vdir_f, float("-inf")).argmax(dim=1)
                        ang_post = torch.rad2deg(torch.acos(cos_f_all[ar_d, j_post])).cpu().numpy().astype(np.float64)

                        invalid_target = ~valid_entity[tgt_v].cpu().numpy()
                        ang_oracle, ang_prior, ang_post = (
                            np.where(invalid_target, np.nan, angles) for angles in (ang_oracle, ang_prior, ang_post)
                        )
                        if maps:
                            active_coords = facet_coordinates(
                                tgt_ehat, q_sub_state[q2p[iq_v]], eta_0_q[iq_v],
                                f_eta, f_loga, f_val, norm_eps,
                            )
                            batch_coords = with_rows(batch_coords, iq_v_np, active_coords)
                        ang_nearest_facet_active_list.append(ang_oracle)
                        ang_top_prior_facet_active_list.append(ang_prior)
                        ang_top_post_facet_active_list.append(ang_post)
                        half_peak_nearest_active_list.append(hw_oracle)

            if maps:
                query_coords.append(batch_coords)
            has_valid_facet_all_list.append(has_valid_q.astype(np.int64))
            gt_in_facet_pool_all_list.append(gt_in_pool_q.astype(np.int64))
            prior_facet_mass_all_list.append(prior_f_mass_q)
            vmf_resp_all_list.append(vmf_resp_q)
            tier_weights_all_list.append(tier_w_q)
            prior_tier_weights_all_list.append(prior_tier_w_q)
    finally:
        for h in hooks:
            h.remove()
        for mod, capture, trace in previous_trace:
            mod.capture_transport_trace = capture
            mod.last_transport_trace = trace
        model.train(was_training)

    if num_evaluated_queries == 0:
        raise ValueError("No queries were evaluated from `data_loader`.")

    r_rawn = safe_concat_float(ranks_raw_reweighted_list)
    r_base = safe_concat_float(ranks_sphere_base_list)
    r_post = safe_concat_float(ranks_vmf_post_list)
    margins_base = safe_concat_float(margins_base_list)
    margins_post = safe_concat_float(margins_post_list)

    tgt_nr_med_all = safe_concat_float(target_norm_med_all_list)
    imp_nr_med_all = safe_concat_float(impostor_norm_med_all_list)
    tgt_nr_sd_all = safe_concat_float(target_norm_sd_all_list)
    imp_nr_sd_all = safe_concat_float(impostor_norm_sd_all_list)
    ang_base_all = safe_concat_float(ang_base_all_list)
    ang_imp_all = safe_concat_float(ang_impostor_all_list)
    hw_base_all = safe_concat_float(half_peak_base_all_list)

    tgt_nr_med_dist = safe_concat_float(target_norm_med_dist_list)
    imp_nr_med_dist = safe_concat_float(impostor_norm_med_dist_list)
    ang_tgt_dist = safe_concat_float(ang_target_dist_list)
    ang_imp_dist = safe_concat_float(ang_impostor_dist_list)
    rev_dist = safe_concat_float(reversal_verified_dist_list)

    has_facet_mask = safe_concat_int(has_valid_facet_all_list).astype(bool)
    gt_in_pool_mask = safe_concat_int(gt_in_facet_pool_all_list).astype(bool)
    ang_nearest_active = safe_concat_float(ang_nearest_facet_active_list)
    ang_top_prior_active = safe_concat_float(ang_top_prior_facet_active_list)
    ang_top_post_active = safe_concat_float(ang_top_post_facet_active_list)
    hw_nearest_active = safe_concat_float(half_peak_nearest_active_list)

    prior_facet_mass_all = safe_concat_float(prior_facet_mass_all_list)
    vmf_resp_all = safe_concat_float(vmf_resp_all_list)
    tier_weights_all = (
        np.concatenate(tier_weights_all_list, axis=0)
        if tier_weights_all_list
        else np.zeros((0, 5), dtype=np.float64)
    )
    prior_tier_weights_all = (
        np.concatenate(prior_tier_weights_all_list, axis=0)
        if prior_tier_weights_all_list
        else np.zeros((0, 5), dtype=np.float64)
    )
    top_rbar_arr = safe_concat_float(top_facet_rbar_samples)
    tail_rbar_arr = safe_concat_float(tail_facet_rbar_samples)
    tail_r_kappa_arr = safe_concat_float(tail_facet_r_kappa_samples)
    tail_kappa_bar_arr = safe_concat_float(tail_facet_kappa_bar_samples)
    tail_offset_sd_arr = safe_concat_float(tail_facet_offset_sd_samples)
    top_kap_u_arr = safe_concat_float(top_facet_kap_unit_samples)
    tail_kap_u_arr = safe_concat_float(tail_facet_kap_unit_samples)
    base_beta_all = safe_concat_float(base_beta_all_list)
    beta_q_all = safe_concat_float(beta_q_all_list)
    tilted_tv_emp_arr = safe_concat_float(tilted_tv_emp_list)
    tilted_tv_bound_arr = safe_concat_float(tilted_tv_bound_list)
    pre_tilt_eps_arr = safe_concat_float(pre_tilt_eps_list)
    if tilted_tv_emp_arr.size > 0 and tilted_tv_emp_arr.size == tilted_tv_bound_arr.size:
        tilted_tv_excess = tilted_tv_emp_arr - tilted_tv_bound_arr
        tilted_tv_bound_verified = bool(np.all(tilted_tv_excess <= 1e-9))
        tilted_tv_slack_arr = tilted_tv_bound_arr - tilted_tv_emp_arr
    else:
        tilted_tv_bound_verified = True
        tilted_tv_slack_arr = np.empty(0, dtype=np.float64)
    regimes_arr = np.asarray(regimes_all_list)

    is_partial = (max_batches is not None) or (
        expected_batches is not None and num_processed_batches < expected_batches
    )
    if expected_queries is not None and expected_queries > 0:
        eval_coverage = float(num_evaluated_queries) / float(expected_queries)
    elif expected_batches is not None and expected_batches > 0:
        eval_coverage = float(num_processed_batches) / float(expected_batches)
    else:
        eval_coverage = 1.0 if not is_partial else float("nan")

    full_test_verified = (
        not is_partial and getattr(dataset, "mode", None) == "test"
        and expected_batches == num_seen_batches == num_processed_batches
        and expected_queries == num_seen_queries == num_evaluated_queries
        and num_skipped_queries == num_skipped_batches == causality_violations == 0
    )

    mrr_raw_reweighted = float(np.mean(1.0 / r_rawn))
    mrr_sphere_base = float(np.mean(1.0 / r_base))
    mrr_vmf_post = float(np.mean(1.0 / r_post))

    hits1_raw_reweighted = float(np.mean(r_rawn <= 1.0))
    hits1_sphere_base = float(np.mean(r_base <= 1.0))
    hits1_vmf_post = float(np.mean(r_post <= 1.0))

    hits10_raw_reweighted = float(np.mean(r_rawn <= 10.0))
    hits10_sphere_base = float(np.mean(r_base <= 10.0))
    hits10_vmf_post = float(np.mean(r_post <= 10.0))

    num_norm_distorted = int(np.sum(r_rawn > r_base))
    norm_distorted_ratio = float(num_norm_distorted) / float(num_evaluated_queries)
    num_norm_helped_vs_hurt = {
        "sphere_improved_over_raw_reweighted": int(np.sum(r_base < r_rawn)),
        "sphere_tied_with_raw_reweighted": int(np.sum(r_base == r_rawn)),
        "sphere_worse_than_raw_reweighted": int(np.sum(r_base > r_rawn)),
    }

    norm_summary_all = {
        "target_norm_over_median": safe_quantile_summary(tgt_nr_med_all),
        "impostor_norm_over_median": safe_quantile_summary(imp_nr_med_all),
        "target_norm_over_sqrt_d": safe_quantile_summary(tgt_nr_sd_all),
        "impostor_norm_over_sqrt_d": safe_quantile_summary(imp_nr_sd_all),
        "target_angle_to_base_deg": safe_quantile_summary(ang_base_all),
        "impostor_angle_to_base_deg": safe_quantile_summary(ang_imp_all),
    }
    norm_summary_distorted = {
        "target_norm_over_median": safe_quantile_summary(tgt_nr_med_dist),
        "impostor_norm_over_median": safe_quantile_summary(imp_nr_med_dist),
        "target_angle_to_base_deg": safe_quantile_summary(ang_tgt_dist),
        "impostor_angle_to_base_deg": safe_quantile_summary(ang_imp_dist),
        "verified_score_reversal_share": float(np.mean(rev_dist)) if rev_dist.size > 0 else float("nan"),
    }

    if valid_msg_instances > 0:
        rms_lat_pre_deg = math.sqrt(sum_sq_lat_pre_deg / valid_msg_instances)
        rms_lat_post_deg = math.sqrt(sum_sq_lat_post_deg / valid_msg_instances)
        mean_lat_pre_deg = sum_lat_pre_deg / valid_msg_instances
        mean_lat_post_deg = sum_lat_post_deg / valid_msg_instances
        std_lat_pre_deg = math.sqrt(max(sum_sq_lat_pre_deg / valid_msg_instances - mean_lat_pre_deg ** 2, 0.0))
        std_lat_post_deg = math.sqrt(max(sum_sq_lat_post_deg / valid_msg_instances - mean_lat_post_deg ** 2, 0.0))
        mean_abs_cos_pre = sum_abs_cos_pre / valid_msg_instances
        mean_abs_cos_post = sum_abs_cos_post / valid_msg_instances
        pct_within_tol_post = 100.0 * float(within_tol_post_count) / float(valid_msg_instances)
        med_abs_cos_pre = float(np.median(safe_concat_float(abs_cos_pre_samples))) if abs_cos_pre_samples else float("nan")
        med_abs_cos_post = float(np.median(safe_concat_float(abs_cos_post_samples))) if abs_cos_post_samples else float("nan")
    else:
        rms_lat_pre_deg = rms_lat_post_deg = float("nan")
        std_lat_pre_deg = std_lat_post_deg = float("nan")
        mean_abs_cos_pre = mean_abs_cos_post = float("nan")
        med_abs_cos_pre = med_abs_cos_post = float("nan")
        pct_within_tol_post = float("nan")

    num_facet_active = int(np.sum(has_facet_mask))
    num_facet_inactive = int(num_evaluated_queries - num_facet_active)
    facet_coverage = float(num_facet_active) / float(num_evaluated_queries)

    ang_base_active = ang_base_all[has_facet_mask]
    if ang_base_active.size != ang_nearest_active.size:
        raise RuntimeError(
            f"Paired active population size mismatch: base={ang_base_active.size} vs. facet={ang_nearest_active.size}"
        )

    gt_in_pool_active = gt_in_pool_mask[has_facet_mask]
    ang_nearest_non_copy_active = (
        ang_nearest_active[~gt_in_pool_active] if np.any(~gt_in_pool_active) else np.empty(0, dtype=np.float64)
    )
    ang_base_non_copy_active = (
        ang_base_active[~gt_in_pool_active] if np.any(~gt_in_pool_active) else np.empty(0, dtype=np.float64)
    )

    posterior_verified = bool(max_posterior_recon_err <= posterior_recon_tol)
    mean_prior_facet_mass_active = float(np.mean(prior_facet_mass_all[has_facet_mask])) if num_facet_active > 0 else float("nan")
    mean_prior_facet_mass_all = float(np.mean(prior_facet_mass_all))
    mean_vmf_resp_active = float(np.mean(vmf_resp_all[has_facet_mask])) if num_facet_active > 0 else float("nan")
    mean_vmf_resp_all = float(np.mean(vmf_resp_all))

    base_correct = r_base <= 1.0
    post_correct = r_post <= 1.0
    num_rescued = int(np.sum((~base_correct) & post_correct))
    num_preserved = int(np.sum(base_correct & post_correct))
    num_degraded = int(np.sum(base_correct & (~post_correct)))
    num_unresolved = int(np.sum((~base_correct) & (~post_correct)))
    num_base_wrong = int(np.sum(~base_correct))
    posterior_rescue_rate = float(num_rescued) / float(num_base_wrong) if num_base_wrong > 0 else float("nan")

    regime_order = ("repeat_in_window", "repeat_out_window", "cross_relation", "new_tail", "unseen_pair")
    regime_statistics: dict[str, dict[str, Any]] = {}
    present_regime_mrr_base: list[float] = []
    present_regime_mrr_post: list[float] = []

    idx_active_lookup = np.where(has_facet_mask, np.cumsum(has_facet_mask, dtype=np.int64) - 1, -1)

    all_angles = np.stack([ang_base_active, ang_nearest_active, ang_top_prior_active], axis=1)
    for reg in regime_order:
        m_reg = regimes_arr == reg
        n_reg = int(np.sum(m_reg))
        if n_reg == 0:
            regime_statistics[reg] = {"count": 0, "share": 0.0, "available": False}
            continue

        rb_r = r_base[m_reg]
        rp_r = r_post[m_reg]
        rr_r = r_rawn[m_reg]
        mrr_b_r = float(np.mean(1.0 / rb_r))
        mrr_p_r = float(np.mean(1.0 / rp_r))
        se_mrr_p_r = float(np.std(1.0 / rp_r, ddof=1) / math.sqrt(n_reg)) if n_reg > 1 else float("nan")

        present_regime_mrr_base.append(mrr_b_r)
        present_regime_mrr_post.append(mrr_p_r)

        act_in_reg = m_reg & has_facet_mask
        n_act_reg = int(np.sum(act_in_reg))
        act_local_ids = idx_active_lookup[act_in_reg]

        paired = all_angles[act_local_ids]
        paired = paired[np.isfinite(paired).all(axis=1)]
        med_base_act_reg, med_near_act_reg, med_prior_act_reg = (
            np.median(paired, axis=0) if len(paired) else np.full(3, np.nan)
        )

        regime_statistics[reg] = {
            "count": n_reg,
            "share": float(n_reg) / float(num_evaluated_queries),
            "available": True,
            "small_sample_warning": bool(n_reg < 50),
            "mrr_raw_reweighted": float(np.mean(1.0 / rr_r)),
            "mrr_sphere_base": mrr_b_r,
            "mrr_vmf_post": mrr_p_r,
            "mrr_vmf_post_se": se_mrr_p_r,
            "mrr_gain_post_minus_base": mrr_p_r - mrr_b_r,
            "hits1_sphere_base": float(np.mean(rb_r <= 1.0)),
            "hits1_vmf_post": float(np.mean(rp_r <= 1.0)),
            "candidate_recall_in_facets": float(np.mean(gt_in_pool_mask[m_reg])),
            "facet_coverage": float(n_act_reg) / float(n_reg),
            "mean_vmf_responsibility_all": float(np.mean(vmf_resp_all[m_reg])),
            "mean_vmf_responsibility_active": float(np.mean(vmf_resp_all[act_in_reg])) if n_act_reg > 0 else float("nan"),
            "mean_tier_weights": [float(x) for x in np.mean(tier_weights_all[m_reg], axis=0).tolist()],
            "mean_prior_tier_weights": [float(x) for x in np.mean(prior_tier_weights_all[m_reg], axis=0).tolist()],
            "median_rank_improvement_base_minus_post": float(np.median(rb_r - rp_r)),
            "paired_median_base_angle_active_deg": med_base_act_reg,
            "paired_median_nearest_facet_angle_active_deg": med_near_act_reg,
            "paired_median_top_prior_facet_angle_active_deg": med_prior_act_reg,
        }

    macro_mrr_base = float(np.mean(present_regime_mrr_base)) if present_regime_mrr_base else float("nan")
    macro_mrr_post = float(np.mean(present_regime_mrr_post)) if present_regime_mrr_post else float("nan")

    sphere_maps = None
    if maps:
        if not supports_native_trace:
            raise RuntimeError("Native RGCN traces required for sphere maps.")
        triplets = np.concatenate(query_coords)
        sphere_maps = dict(
            radii=radii, messages=np.concatenate(message_coords) if message_coords else np.empty((0, 2, 3)),
            transport=np.concatenate(transport_coords) if transport_coords else np.empty((0, 2, 3)),
            norm_error=safe_concat_float(transport_errors),
            near_antipodal=safe_concat_int(near_flags).astype(bool),
            total_messages=total_msg_instances, queries=triplets[:, :2], oracle=triplets[:, 2],
            facet_hit=gt_in_pool_mask,
            quadruples=np.concatenate(query_ids), regimes=regimes_arr, full_test=full_test_verified,
        )
    if diagnostics_npz_path is not None:
        npz_p = Path(diagnostics_npz_path)
        npz_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(npz_p),
            **{f"sphere_{k}": v for k, v in (sphere_maps or {}).items()},
            ranks_raw_reweighted=r_rawn,
            ranks_sphere_base=r_base,
            ranks_vmf_post=r_post,
            margins_base=margins_base,
            margins_post=margins_post,
            ang_base_all_deg=ang_base_all,
            has_valid_facet=has_facet_mask,
            gt_in_facet_pool=gt_in_pool_mask,
            ang_nearest_facet_active_deg=ang_nearest_active,
            ang_top_prior_facet_active_deg=ang_top_prior_active,
            prior_facet_mass_all=prior_facet_mass_all,
            vmf_responsibility_all=vmf_resp_all,
            regimes=regimes_arr,
        )

    # =========================================================================
    # PUBLICATION-GRADE `SCIENCEPLOTS` 2x3 RENDERING (ICML / NEURIPS / TPAMI)
    # =========================================================================
    is_dark = theme == "dark"
    # Muted, colorblind-safe SciencePlots + Paul Tol academic palette
    pal = {
        "fig_bg": "#0E1117" if is_dark else "#FFFFFF",
        "panel_bg": "#141923" if is_dark else "#FFFFFF",
        "fg": "#E6EDF3" if is_dark else "#111111",
        "muted": "#9CA3AF" if is_dark else "#555555",
        "subtle": "#6E7681" if is_dark else "#8C959F",
        "hairline": "#30363D" if is_dark else "#D0D7DE",
        "blue": "#4DA3FF" if is_dark else "#0C5DA5",      # SciencePlots primary navy/blue
        "green": "#2ECC71" if is_dark else "#008B45",     # SciencePlots forest emerald
        "red": "#F06548" if is_dark else "#C0392B",       # Academic vermilion/crimson
        "purple": "#B388FF" if is_dark else "#6A3D9A",    # Equatorial violet
        "teal": "#38BDF8" if is_dark else "#009E73",      # Paul Tol bluish-green
        "star_fill": "#F59E0B" if is_dark else "#E69F00", # Okabe-Ito gold
        "star_edge": "#0E1117" if is_dark else "#1F2937",
        "query": "#D0D7DE" if is_dark else "#222222",
    }

    # Strict paired finite active population for Panel (c)/(f) angular comparisons
    paired_act_valid = (
        np.isfinite(ang_base_active)
        & np.isfinite(ang_top_prior_active)
        & np.isfinite(ang_nearest_active)
    )
    ang_base_paired = ang_base_active[paired_act_valid]
    ang_prior_paired = ang_top_prior_active[paired_act_valid]
    ang_oracle_paired = ang_nearest_active[paired_act_valid]

    med_base_act = float(np.median(ang_base_paired)) if ang_base_paired.size > 0 else float("nan")
    med_prior_act = float(np.median(ang_prior_paired)) if ang_prior_paired.size > 0 else float("nan")
    med_near_act = float(np.median(ang_oracle_paired)) if ang_oracle_paired.size > 0 else float("nan")

    def _fmt_num(val: float, fmt: str = ".3f", suffix: str = "") -> str:
        return (format(val, fmt) + suffix) if math.isfinite(val) else "N/A"

    if figsize is not None:
        eff_figsize = figsize
    elif include_schematic:
        eff_figsize = (7.5, 4.35) if layout == "polar" else (7.4, 3.85)
    elif layout == "polar":
        eff_figsize = (7.5, 2.38)
    else:
        eff_figsize = (7.4, 2.28)

    with scienceplots_style_context(theme=theme, use_tex=use_tex) as sp_native:
        if maps:
            fig = plot_spherical_maps(sphere_maps, theme=theme, figsize=figsize, title=suptitle)
        else:
            fig = plt.figure(figsize=eff_figsize, facecolor=pal["fig_bg"])
        if include_schematic:
            top_edge = 0.90 if suptitle else 0.94
            bot_edge = 0.22 if layout == "polar" else 0.14
            h_space = 0.30 if layout == "polar" else 0.24
            gs = GridSpec(
                2,
                3,
                figure=fig,
                height_ratios=[0.78, 1.0],
                hspace=h_space,
                wspace=0.24,
                left=0.062,
                right=0.988,
                top=top_edge,
                bottom=bot_edge,
            )
            emp_row = 1
            lbl_emp = (r"\mathbf{(d)}", r"\mathbf{(e)}", r"\mathbf{(f)}")
        elif layout == "polar":
            top_edge = 0.86 if suptitle else 0.92
            gs = GridSpec(
                1,
                3,
                figure=fig,
                wspace=0.22,
                left=0.03,
                right=0.97,
                top=top_edge,
                bottom=0.20,
            )
            emp_row = 0
            lbl_emp = (r"\mathbf{(a)}", r"\mathbf{(b)}", r"\mathbf{(c)}")
        elif not maps:
            top_edge = 0.86 if suptitle else 0.91
            gs = GridSpec(
                1,
                3,
                figure=fig,
                wspace=0.25,
                left=0.065,
                right=0.988,
                top=top_edge,
                bottom=0.19,
            )
            emp_row = 0
            lbl_emp = (r"\mathbf{(a)}", r"\mathbf{(b)}", r"\mathbf{(c)}")

        if include_schematic:
            # -----------------------------------------------------------------
            # OPTIONAL ROW 1: CLEAN 2D SCHEMATICS `(a)`, `(b)`, `(c)`
            # -----------------------------------------------------------------
            def _create_schematic_ax(col: int, label_tex: str):
                ax = fig.add_subplot(gs[0, col])
                ax.set_facecolor(pal["fig_bg"])
                ax.set_xlim(-2.45, 2.45)
                ax.set_ylim(-0.92, 1.24)
                ax.set_aspect("equal")
                ax.set_axis_off()
                ax.set_title(label_tex, loc="left", fontsize=8.3, color=pal["fg"], pad=3.5)
                ax.set_title("[Schematic]", loc="right", fontsize=6.1, style="italic", color=pal["muted"], pad=3.5)
                return ax

            cx_l, cx_r, R = -1.32, 1.32, 0.78
            cy = -0.02

            ax_a = _create_schematic_ax(0, r"$\mathbf{(a)}$ Spherical normalization")
            for cx, sub_hdr in ((cx_l, "Raw"), (cx_r, r"Spherical ($\mathcal{S}_d$)")):
                ax_a.text(cx, cy + 1.04, sub_hdr, ha="center", va="bottom", fontsize=7.2, color=pal["fg"])
                ax_a.add_patch(Circle((cx, cy), R, fill=False, ls=(0, (3.5, 2.5)), lw=0.7, edgecolor=pal["subtle"], zorder=2))
                ax_a.plot([cx - 1.05 * R, cx + 1.08 * R], [cy, cy], color=pal["hairline"], lw=0.7, zorder=1)
                ax_a.add_patch(
                    FancyArrowPatch((cx, cy), (cx + 1.16 * R, cy), arrowstyle="-|>", mutation_scale=6.2, color=pal["query"], lw=0.9, zorder=4)
                )
                ax_a.scatter([cx], [cy], s=8, c=pal["query"], zorder=6)
            ax_a.text(cx_r + 1.18 * R, cy, r"$\eta_q$", fontsize=7.0, color=pal["query"], ha="left", va="center")

            th_t_s, th_i_s = math.radians(22.0), math.radians(52.0)
            norm_t_s, norm_i_s = 0.90, 1.44
            r_t_s, r_i_s = norm_t_s * R, norm_i_s * R
            xt_l, yt_l = cx_l + r_t_s * math.cos(th_t_s), cy + r_t_s * math.sin(th_t_s)
            xi_l, yi_l = cx_l + r_i_s * math.cos(th_i_s), cy + r_i_s * math.sin(th_i_s)
            bar_yi, bar_yt = cy - 0.24, cy - 0.42

            ax_a.plot([xi_l, xi_l], [yi_l, cy], color=pal["red"], lw=0.7, ls=(0, (2.5, 2.0)), alpha=0.85, zorder=5)
            ax_a.plot([xt_l, xt_l], [yt_l, cy], color=pal["green"], lw=0.7, ls=(0, (2.5, 2.0)), alpha=0.85, zorder=5)
            ax_a.plot([cx_l, xi_l], [bar_yi, bar_yi], color=pal["red"], lw=2.6, solid_capstyle="butt", zorder=6)
            ax_a.plot([cx_l, xt_l], [bar_yt, bar_yt], color=pal["green"], lw=2.6, solid_capstyle="butt", zorder=6)
            ax_a.add_patch(FancyArrowPatch((cx_l, cy), (xi_l, yi_l), arrowstyle="-|>", mutation_scale=7.2,
                                           shrinkA=0, shrinkB=3.6, color=pal["red"], lw=1.3, zorder=7))
            ax_a.add_patch(FancyArrowPatch((cx_l, cy), (xt_l, yt_l), arrowstyle="-|>", mutation_scale=7.2,
                                           shrinkA=0, shrinkB=4.5, color=pal["green"], lw=1.3, zorder=8))
            ax_a.scatter([xi_l], [yi_l], s=26, marker="o", c=pal["red"], edgecolors=pal["fig_bg"], linewidths=0.55, zorder=9)
            ax_a.scatter([xt_l], [yt_l], s=64, marker="*", c=pal["star_fill"], edgecolors=pal["star_edge"], linewidths=0.55, zorder=10)

            xt_r, yt_r = cx_r + R * math.cos(th_t_s), cy + R * math.sin(th_t_s)
            xi_r, yi_r = cx_r + R * math.cos(th_i_s), cy + R * math.sin(th_i_s)
            xi_g, yi_g = cx_r + r_i_s * math.cos(th_i_s), cy + r_i_s * math.sin(th_i_s)
            ax_a.plot([xi_r, xi_r], [yi_r, cy], color=pal["red"], lw=0.7, ls=(0, (2.5, 2.0)), alpha=0.85, zorder=5)
            ax_a.plot([xt_r, xt_r], [yt_r, cy], color=pal["green"], lw=0.7, ls=(0, (2.5, 2.0)), alpha=0.85, zorder=5)
            ax_a.plot([cx_r, xi_r], [bar_yi, bar_yi], color=pal["red"], lw=2.6, solid_capstyle="butt", zorder=6)
            ax_a.plot([cx_r, xt_r], [bar_yt, bar_yt], color=pal["green"], lw=2.6, solid_capstyle="butt", zorder=6)
            ax_a.add_patch(FancyArrowPatch((xi_g, yi_g), (xi_r, yi_r), arrowstyle="-|>", mutation_scale=6.2,
                                           shrinkA=0.5, shrinkB=3.6, color=pal["red"], lw=0.85, ls=(0, (2.5, 2.0)), zorder=6))
            ax_a.add_patch(FancyArrowPatch((cx_r, cy), (xi_r, yi_r), arrowstyle="-|>", mutation_scale=7.2,
                                           shrinkA=0, shrinkB=3.6, color=pal["red"], lw=1.3, zorder=7))
            ax_a.add_patch(FancyArrowPatch((cx_r, cy), (xt_r, yt_r), arrowstyle="-|>", mutation_scale=7.2,
                                           shrinkA=0, shrinkB=4.5, color=pal["green"], lw=1.3, zorder=8))
            ax_a.scatter([xi_r], [yi_r], s=26, marker="o", c=pal["red"], edgecolors=pal["fig_bg"], linewidths=0.55, zorder=9)
            ax_a.scatter([xt_r], [yt_r], s=64, marker="*", c=pal["star_fill"], edgecolors=pal["star_edge"], linewidths=0.55, zorder=10)
            ax_a.add_patch(FancyArrowPatch((-0.26, cy), (0.26, cy), arrowstyle="-|>", mutation_scale=6.6, color=pal["muted"], lw=0.95))
            ax_a.text(0.0, cy + 0.11, r"$\mathrm{Proj}_{\mathcal{S}_d}$", ha="center", va="bottom", fontsize=7.0, color=pal["fg"])

            ax_b = _create_schematic_ax(1, r"$\mathbf{(b)}$ Equatorial transport")
            for cx, sub_hdr in ((cx_l, "Before"), (cx_r, "After")):
                ax_b.text(cx, cy + 1.04, sub_hdr, ha="center", va="bottom", fontsize=7.2, color=pal["fg"])
                ax_b.add_patch(Circle((cx, cy), R, fill=False, ls=(0, (3.5, 2.5)), lw=0.7, edgecolor=pal["subtle"], zorder=2))
                ax_b.plot([cx, cx], [cy - R, cy + R], color=pal["subtle"], lw=0.65, ls=(0, (2.5, 2.5)), zorder=1)
                ax_b.plot([cx - R, cx + R], [cy, cy], color=pal["purple"], lw=1.45, zorder=4)
            ax_b.text(cx_l + 0.08, cy + R + 0.04, r"$\hat{u}_r$", ha="left", va="bottom", fontsize=6.9, color=pal["muted"])
            for dx_s, dy_s in ((-0.54, 0.42), (-0.33, -0.49), (-0.11, 0.56), (0.11, -0.53), (0.33, 0.45), (0.54, -0.37)):
                ax_b.add_patch(
                    FancyArrowPatch(
                        (cx_l + dx_s, cy + dy_s), (cx_l + dx_s, cy),
                        arrowstyle="-|>", mutation_scale=5.6, shrinkA=2.2, shrinkB=1.8,
                        color=pal["purple"], lw=0.75, ls=(0, (2.0, 1.8)), alpha=0.82, zorder=3,
                    )
                )
                ax_b.scatter([cx_l + dx_s], [cy + dy_s], s=22, c=pal["subtle"], edgecolors=pal["fig_bg"], linewidths=0.5, zorder=6)
                ax_b.scatter([cx_r + dx_s], [cy], s=24, c=pal["purple"], edgecolors=pal["fig_bg"], linewidths=0.5, zorder=7)
            ax_b.add_patch(FancyArrowPatch((-0.28, cy), (0.28, cy), arrowstyle="-|>", mutation_scale=6.6, color=pal["purple"], lw=0.95))
            ax_b.text(0.0, cy + 0.11, r"$\Pi_{\hat{u}_r}^\perp$", ha="center", va="bottom", fontsize=7.5, color=pal["purple"])

            ax_c = _create_schematic_ax(2, r"$\mathbf{(c)}$ Multi-facet vMF mixture")
            for cx, sub_hdr in ((cx_l, r"Base $\hat{\mu}_0$"), (cx_r, "Mixture")):
                ax_c.text(cx, cy + 1.04, sub_hdr, ha="center", va="bottom", fontsize=7.2, color=pal["fg"])
                ax_c.add_patch(Circle((cx, cy), R, fill=False, ls=(0, (3.5, 2.5)), lw=0.7, edgecolor=pal["subtle"], zorder=2))
                ax_c.scatter([cx], [cy], s=8, c=pal["query"], zorder=5)
            sch_base_deg = 36.0
            ax_c.add_patch(Wedge((cx_l, cy), R, sch_base_deg - 15.0, sch_base_deg + 15.0,
                                 facecolor=pal["red"], edgecolor=pal["red"], alpha=0.18, lw=0.65, zorder=2))
            ax_c.plot([cx_l, cx_l + R * math.cos(math.radians(sch_base_deg))],
                      [cy, cy + R * math.sin(math.radians(sch_base_deg))], color=pal["red"], lw=1.3, zorder=6)
            ax_c.plot([cx_l, cx_l + R], [cy, cy], color=pal["subtle"], lw=0.65, ls=":", zorder=3)
            ax_c.add_patch(Arc((cx_l, cy), 0.66 * R, 0.66 * R, angle=0, theta1=0, theta2=sch_base_deg,
                               color=pal["red"], lw=0.85, zorder=6))
            ax_c.text(cx_l + 0.45 * R, cy + 0.11 * R, r"$\theta_0$", fontsize=6.8, color=pal["red"])
            ax_c.scatter([cx_l + R], [cy], s=64, marker="*", c=pal["star_fill"], edgecolors=pal["star_edge"], linewidths=0.55, zorder=10)
            ax_c.add_patch(Wedge((cx_r, cy), R, sch_base_deg - 13.0, sch_base_deg + 13.0,
                                 facecolor="none", edgecolor=pal["red"], alpha=0.45, lw=0.6, ls=(0, (2.5, 2.0)), zorder=2))
            for aux_ang, aux_c in ((132.0, pal["teal"]), (-118.0, pal["blue"])):
                ax_c.add_patch(Wedge((cx_r, cy), R, aux_ang - 13.0, aux_ang + 13.0,
                                     facecolor=aux_c, edgecolor="none", alpha=0.20, zorder=2))
            ax_c.add_patch(Wedge((cx_r, cy), R, -4.0, 20.0,
                                 facecolor=pal["green"], edgecolor=pal["green"], alpha=0.24, lw=0.7, zorder=4))
            ax_c.plot([cx_r, cx_r + R * math.cos(math.radians(8.0))],
                      [cy, cy + R * math.sin(math.radians(8.0))], color=pal["green"], lw=1.35, zorder=7)
            ax_c.scatter([cx_r + R], [cy], s=64, marker="*", c=pal["star_fill"], edgecolors=pal["star_edge"], linewidths=0.55, zorder=10)
            ax_c.add_patch(FancyArrowPatch((-0.28, cy), (0.28, cy), arrowstyle="-|>", mutation_scale=6.6, color=pal["green"], lw=0.95))
            ax_c.text(0.0, cy + 0.11, "+ vMF", ha="center", va="bottom", fontsize=6.9, color=pal["green"])

        # ---------------------------------------------------------------------
        # EMPIRICAL ANALYSIS PLOTS (`SciencePlots`, 0% Clipping)
        # ---------------------------------------------------------------------
        scope_right = (
            "Full Test"
            if full_test_verified
            else (f"Partial ({100*eval_coverage:.0f}%)" if math.isfinite(eval_coverage) else "Partial")
        )

        if layout == "polar":
            # =================================================================
            # CIRCULAR / POLAR EMPIRICAL LAYOUT (3 Aligned 180° Semicircles, 0% Clipping)
            # =================================================================
            def _style_polar(ax_p):
                ax_p.set_facecolor(pal["panel_bg"])
                ax_p.spines["polar"].set_linewidth(0.65)
                ax_p.spines["polar"].set_color(pal["fg"] if not is_dark else pal["subtle"])
                ax_p.grid(True, lw=0.45, ls=":", color=pal["hairline"], alpha=0.9)
                ax_p.tick_params(axis="x", labelsize=6.5, pad=4.0)
                ax_p.tick_params(axis="y", labelsize=5.8, pad=1.5)

            # ---- (a) Polar Angle-Norm Distribution (Real Queries on 0°-180° Semicircle) ----
            ax_d = fig.add_subplot(gs[emp_row, 0], projection="polar")
            _style_polar(ax_d)
            ax_d.set_thetamin(0)
            ax_d.set_thetamax(180)
            ax_d.set_theta_zero_location("E")
            ax_d.set_theta_direction(1)

            fin_a = np.isfinite(ang_base_all) & np.isfinite(tgt_nr_med_all) & np.isfinite(ang_imp_all) & np.isfinite(imp_nr_med_all)
            ang_t_rad = np.radians(ang_base_all[fin_a])
            r_t_emp = tgt_nr_med_all[fin_a]
            ang_i_rad = np.radians(ang_imp_all[fin_a])
            r_i_emp = imp_nr_med_all[fin_a]

            n_fin_a = int(r_t_emp.size)
            if n_fin_a > 0:
                max_pts = 1800
                idx_s = np.random.default_rng(2026).choice(n_fin_a, size=max_pts, replace=False) if n_fin_a > max_pts else np.arange(n_fin_a)
                rmax_a = max(3.0, float(math.ceil(max(float(np.max(r_t_emp)), float(np.max(r_i_emp))) * 1.05)))
                th_ring = np.linspace(0.0, np.pi, 180)

                ax_d.set_rscale("symlog", linthresh=1.0)
                ax_d.scatter(
                    ang_i_rad[idx_s], r_i_emp[idx_s],
                    s=6.0, c=pal["red"], alpha=0.28, edgecolors="none", rasterized=True, zorder=3,
                    label=f"Raw imp. (MRR {mrr_raw_reweighted:.3f})",
                )
                ax_d.scatter(
                    ang_t_rad[idx_s], r_t_emp[idx_s],
                    s=6.0, c=pal["green"], alpha=0.36, edgecolors="none", rasterized=True, zorder=4,
                    label=f"Target (Sphere {mrr_sphere_base:.3f})",
                )
                ax_d.plot(
                    th_ring, np.ones_like(th_ring),
                    color=pal["fg"], lw=1.0, ls="--", zorder=5,
                    label=r"Sphere ($r = 1$)",
                )
                ax_d.set_ylim(0.0, rmax_a)
                cand_rticks = [t for t in (1.0, 2.0, 4.0, 8.0, 16.0) if t < rmax_a * 0.72]
                if not cand_rticks:
                    cand_rticks = [1.0]
                rticks_a = sorted(set(cand_rticks + [rmax_a]))
                ax_d.set_yticks(rticks_a)
                ax_d.set_yticklabels([f"{rv:g}x" for rv in rticks_a], fontsize=5.7, color=pal["muted"])
                ax_d.set_rlabel_position(162)
            ax_d.set_xticks(np.radians([0, 45, 90, 135, 180]))
            ax_d.set_xticklabels([r"$0^\circ$", r"$45^\circ$", r"$90^\circ$", r"$135^\circ$", r"$180^\circ$"])
            ax_d.set_title(rf"${lbl_emp[0]}$ Norm & angle ({scope_right})", fontsize=8.0, pad=6.0)
            ax_d.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=1, markerscale=1.5, fontsize=5.8)

            # ---- (b) Equal-Area Polar Latitude Rose (-90°..+90° Upper Semicircle, 0° North = Equator) ----
            ax_e = fig.add_subplot(gs[emp_row, 1], projection="polar")
            _style_polar(ax_e)
            ax_e.set_thetamin(-90)
            ax_e.set_thetamax(90)
            ax_e.set_theta_zero_location("N")
            ax_e.set_theta_direction(-1)  # -90° on left (-u_r), 0° at top (Equator), +90° on right (+u_r)

            if valid_msg_instances > 0:
                # Merge 5-deg histogram bins in pairs into 10-deg equal-area wedges for crisp visual fullness
                c_pre_10 = hist_lat_pre_counts.reshape(-1, 2).sum(axis=1)
                c_post_10 = hist_lat_post_counts.reshape(-1, 2).sum(axis=1)
                edges_10 = lat_hist_bins[::2]
                bw_10 = float(edges_10[1] - edges_10[0])
                centers_rad = np.radians(0.5 * (edges_10[:-1] + edges_10[1:]))
                p_pre = c_pre_10.astype(np.float64) / float(valid_msg_instances)
                p_post = c_post_10.astype(np.float64) / float(valid_msg_instances)

                ax_e.bar(
                    centers_rad, np.sqrt(p_pre), width=np.radians(bw_10),
                    color=pal["subtle"], alpha=0.45, edgecolor=pal["muted"], lw=0.6, zorder=3,
                    label=rf"Pre (RMS {rms_lat_pre_deg:.1f}$^\circ$)",
                )
                if rms_lat_post_deg < 0.5:
                    ax_e.plot(
                        [0.0, 0.0], [0.0, 0.96], color=pal["purple"], lw=1.9, zorder=6,
                        label=rf"Post (RMS {rms_lat_post_deg:.1e}$^\circ$)",
                    )
                    ax_e.scatter([0.0], [0.98], s=26, marker="^", color=pal["purple"], zorder=7)
                else:
                    ax_e.bar(
                        centers_rad, np.sqrt(p_post), width=np.radians(bw_10),
                        color=pal["purple"], alpha=0.45, edgecolor=pal["purple"], lw=0.65, zorder=5,
                        label=rf"Post (RMS {rms_lat_post_deg:.2f}$^\circ$)",
                    )
                ax_e.set_ylim(0.0, 1.05)
                ax_e.set_yticks([math.sqrt(0.10), math.sqrt(0.50), 1.0])
                ax_e.set_yticklabels(["10%", "50%", "100%"], fontsize=5.7, color=pal["muted"])
                ax_e.set_rlabel_position(72)
            else:
                ax_e.text(0.5, 0.5, "No valid RGCN msgs", transform=ax_e.transAxes, ha="center", va="center", fontsize=7.0)

            ax_e.set_xticks(np.radians([-90, -45, 0, 45, 90]))
            ax_e.set_xticklabels([r"$-\hat{u}_r$", r"$-45^\circ$", r"Eq. $0^\circ$", r"$+45^\circ$", r"$+\hat{u}_r$"])
            ax_e.set_title(rf"${lbl_emp[1]}$ Equatorial latitude ($n=$ {valid_msg_instances:,})", fontsize=8.0, pad=6.0)
            ax_e.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=1, fontsize=5.8)

            # ---- (c) Equal-Area Polar Target Alignment Rose (0°-180° Upper Semicircle, 0° = Target ★) ----
            ax_f = fig.add_subplot(gs[emp_row, 2], projection="polar")
            _style_polar(ax_f)
            ax_f.set_thetamin(0)
            ax_f.set_thetamax(180)
            ax_f.set_theta_zero_location("E")
            ax_f.set_theta_direction(1)

            if ang_base_paired.size > 0:
                ang_bins = np.linspace(0.0, 180.0, 19)  # 10-deg bins across exact [0, 180] domain
                bw_c = float(ang_bins[1] - ang_bins[0])
                c_ang_rad = np.radians(0.5 * (ang_bins[:-1] + ang_bins[1:]))

                pb = np.histogram(ang_base_paired, bins=ang_bins)[0].astype(np.float64) / float(ang_base_paired.size)
                pp = np.histogram(ang_prior_paired, bins=ang_bins)[0].astype(np.float64) / float(ang_prior_paired.size)
                po = np.histogram(ang_oracle_paired, bins=ang_bins)[0].astype(np.float64) / float(ang_oracle_paired.size)

                ax_f.bar(
                    c_ang_rad, np.sqrt(pb), width=np.radians(bw_c),
                    color=pal["red"], alpha=0.28, edgecolor=pal["red"], lw=0.65, ls="--", zorder=3,
                    label=rf"Base $\hat{{\mu}}_0$ ({med_base_act:.1f}$^\circ$)",
                )
                ax_f.bar(
                    c_ang_rad, np.sqrt(pp), width=np.radians(bw_c),
                    color=pal["blue"], alpha=0.30, edgecolor=pal["blue"], lw=0.7, zorder=4,
                    label=rf"Top-$\alpha$ ({med_prior_act:.1f}$^\circ$)",
                )
                ax_f.bar(
                    c_ang_rad, np.sqrt(po), width=np.radians(bw_c),
                    color=pal["green"], alpha=0.38, edgecolor=pal["green"], lw=0.75, zorder=5,
                    label=rf"Oracle ({med_near_act:.1f}$^\circ$, MRR {mrr_vmf_post:.3f})",
                )
                ax_f.scatter([0.0], [1.0], s=58, marker="*", c=pal["star_fill"], edgecolors=pal["star_edge"], linewidths=0.55, zorder=9, clip_on=False)
                ax_f.set_ylim(0.0, 1.05)
                ax_f.set_yticks([math.sqrt(0.10), math.sqrt(0.50), 1.0])
                ax_f.set_yticklabels(["10%", "50%", "100%"], fontsize=5.7, color=pal["muted"])
                ax_f.set_rlabel_position(162)
            else:
                ax_f.text(0.5, 0.5, "No active valid facets", transform=ax_f.transAxes, ha="center", va="center", fontsize=7.0)

            ax_f.set_xticks(np.radians([0, 45, 90, 135, 180]))
            ax_f.set_xticklabels([r"  $o^*$", r"$45^\circ$", r"$90^\circ$", r"$135^\circ$", r"$180^\circ$"])
            ax_f.set_title(rf"${lbl_emp[2]}$ Target alignment (cov. {100*facet_coverage:.0f}%)", fontsize=8.0, pad=6.0)
            ax_f.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=1, fontsize=5.8)
        elif not maps:
            # =================================================================
            # CARTESIAN EMPIRICAL LAYOUT (100% Real Data, Zero Clipping)
            # =================================================================
            # ---- Panel 1: Filtered Rank Cumulative Recall Curve (100% Unclipped on [1, |V|]) ----
            ax_d = fig.add_subplot(gs[emp_row, 0])
            max_k = max(num_entities, 2)
            ks = np.unique(np.geomspace(1.0, float(max_k), 256).round().astype(np.int64))
            cdf_raw = np.searchsorted(np.sort(r_rawn), ks, side="right") / float(r_rawn.size)
            cdf_base = np.searchsorted(np.sort(r_base), ks, side="right") / float(r_base.size)
            cdf_post = np.searchsorted(np.sort(r_post), ks, side="right") / float(r_post.size)

            ax_d.fill_between(ks, cdf_raw, cdf_base, color=pal["blue"], alpha=0.09, linewidth=0)
            ax_d.plot(ks, cdf_raw, ls="--", lw=1.05, color=pal["red"], label=f"Raw-norm ({mrr_raw_reweighted:.3f})")
            ax_d.plot(ks, cdf_base, ls="-.", lw=1.15, color=pal["blue"], label=rf"Base $P_0$ ({mrr_sphere_base:.3f})")
            ax_d.plot(ks, cdf_post, ls="-", lw=1.25, color=pal["green"], label=rf"vMF $P_{{\mathrm{{post}}}}$ ({mrr_vmf_post:.3f})")

            ax_d.set_xscale("log")
            ax_d.set_xlim(1.0, float(max_k))
            ax_d.set_ylim(0.0, 1.05)
            ax_d.set_xlabel(r"Filtered rank $k$")
            ax_d.set_ylabel(r"Recall (Hits@$k$)")
            ax_d.set_title(rf"${lbl_emp[0]}$ Ranking recall", loc="left", fontsize=8.1, pad=4.0)
            ax_d.set_title(scope_right, loc="right", fontsize=6.3, style="italic", color=pal["muted"], pad=4.0)

            x_log_norm = np.log(ks.astype(np.float64)) / max(math.log(float(max_k)), 1e-9)
            loc_d = choose_clear_corner(
                [x_log_norm, x_log_norm, x_log_norm],
                [cdf_raw / 1.05, cdf_base / 1.05, cdf_post / 1.05],
                candidates=("lower right", "upper left"),
            )
            ax_d.legend(loc=loc_d)

            # ---- Panel 2: Captured RGCN Equatorial Latitude Density (100% Unclipped on [-90°, 90°]) ----
            ax_e = fig.add_subplot(gs[emp_row, 1])
            if valid_msg_instances > 0:
                bin_w = float(lat_hist_bins[1] - lat_hist_bins[0])
                centers_e = 0.5 * (lat_hist_bins[:-1] + lat_hist_bins[1:])
                dens_pre = hist_lat_pre_counts.astype(np.float64) / (float(valid_msg_instances) * bin_w)
                dens_post = hist_lat_post_counts.astype(np.float64) / (float(valid_msg_instances) * bin_w)

                ax_e.fill_between(centers_e, 0.0, dens_pre, step="mid", color=pal["subtle"], alpha=0.24, linewidth=0)
                ax_e.step(
                    centers_e,
                    dens_pre,
                    where="mid",
                    color=pal["muted"],
                    lw=0.95,
                    label=rf"Pre ({rms_lat_pre_deg:.1f}$^\circ$)",
                )

                x_lim_e = max(45.0, min(90.0, math.ceil(max(max_abs_lat_pre_deg, max_abs_lat_post_deg, 1.0) / 15.0) * 15.0))
                if rms_lat_post_deg < 0.5:
                    y_top_e = max(float(np.max(dens_pre)) * 1.48, 0.02)
                    imp_h = 0.72 * y_top_e
                    ax_e.plot(
                        [0.0, 0.0],
                        [0.0, imp_h],
                        color=pal["purple"],
                        lw=1.4,
                        label=rf"Post ({rms_lat_post_deg:.1e}$^\circ$)",
                        zorder=5,
                    )
                    ax_e.add_patch(
                        FancyArrowPatch(
                            (0.0, 0.60 * y_top_e),
                            (0.0, imp_h + 0.03 * y_top_e),
                            arrowstyle="-|>",
                            mutation_scale=6.8,
                            color=pal["purple"],
                            lw=1.25,
                            zorder=6,
                        )
                    )
                else:
                    y_top_e = max(float(max(np.max(dens_pre), np.max(dens_post))) * 1.45, 0.02)
                    ax_e.step(
                        centers_e,
                        dens_post,
                        where="mid",
                        color=pal["purple"],
                        lw=1.25,
                        label=rf"Post ({rms_lat_post_deg:.2f}$^\circ$)",
                    )

                ax_e.set_xlim(-x_lim_e, x_lim_e)
                ax_e.set_ylim(0.0, y_top_e)
                ax_e.legend(loc="upper right")
            else:
                ax_e.text(0.5, 0.5, "No valid RGCN messages", transform=ax_e.transAxes, ha="center", va="center", fontsize=7.0)

            ax_e.set_xlabel(r"Latitude $\lambda$ (deg)")
            ax_e.set_ylabel("Density")
            ax_e.set_title(rf"${lbl_emp[1]}$ Equatorial latitude", loc="left", fontsize=8.1, pad=4.0)
            ax_e.set_title(f"$n=$ {valid_msg_instances:,}", loc="right", fontsize=6.3, style="italic", color=pal["muted"], pad=4.0)

            # ---- Panel 3: Same-Population Paired Geodesic Target-Angle ECDF on [0°, 180°] ----
            ax_f = fig.add_subplot(gs[emp_row, 2])
            thetas_grid = np.linspace(0.0, 180.0, 361)
            if ang_base_paired.size > 0:
                ecdf_b = np.searchsorted(np.sort(ang_base_paired), thetas_grid, side="right") / float(ang_base_paired.size)
                ecdf_p = np.searchsorted(np.sort(ang_prior_paired), thetas_grid, side="right") / float(ang_prior_paired.size)
                ecdf_o = np.searchsorted(np.sort(ang_oracle_paired), thetas_grid, side="right") / float(ang_oracle_paired.size)

                ax_f.axhline(0.5, color=pal["hairline"], lw=0.55, ls=":", zorder=1)
                ax_f.plot(thetas_grid, ecdf_b, ls="--", lw=1.05, color=pal["red"], label=rf"Base $\hat{{\mu}}_0$ ({med_base_act:.1f}$^\circ$)")
                ax_f.plot(thetas_grid, ecdf_p, ls="-.", lw=1.15, color=pal["blue"], label=rf"Top-$\alpha$ ({med_prior_act:.1f}$^\circ$)")
                ax_f.plot(thetas_grid, ecdf_o, ls="-", lw=1.25, color=pal["green"], label=rf"Oracle ({med_near_act:.1f}$^\circ$)")

                ax_f.set_xlim(0.0, 180.0)
                ax_f.set_xticks([0, 45, 90, 135, 180])
                ax_f.set_ylim(0.0, 1.05)

                th_norm = thetas_grid / 180.0
                loc_f = choose_clear_corner(
                    [th_norm, th_norm, th_norm],
                    [ecdf_b / 1.05, ecdf_p / 1.05, ecdf_o / 1.05],
                    candidates=("lower right", "upper left"),
                )
                ax_f.legend(loc=loc_f)
            else:
                ax_f.set_xlim(0.0, 180.0)
                ax_f.set_ylim(0.0, 1.05)
                ax_f.text(0.5, 0.5, "No active valid facets", transform=ax_f.transAxes, ha="center", va="center", fontsize=7.0)

            ax_f.set_xlabel(r"Angle to target $\theta$ (deg)")
            ax_f.set_ylabel("Empirical CDF")
            ax_f.set_title(rf"${lbl_emp[2]}$ Target alignment", loc="left", fontsize=8.1, pad=4.0)
            ax_f.set_title(f"cov. {100*facet_coverage:.0f}%", loc="right", fontsize=6.3, style="italic", color=pal["muted"], pad=4.0)

        if suptitle and not maps:
            fig.suptitle(suptitle, fontsize=9.4, fontweight="bold", color=pal["fg"], y=0.975)

        if include_schematic:
            legend_handles = [
                Line2D([0], [0], marker="*", linestyle="None", markerfacecolor=pal["star_fill"],
                       markeredgecolor=pal["star_edge"], markeredgewidth=0.5, markersize=7.5, label=r"Target ($o^*$)"),
                Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=pal["red"],
                       markeredgecolor="none", markersize=5.0, label=r"Impostor / Base ($\hat{\mu}_0$)"),
                Line2D([0], [0], color=pal["purple"], lw=1.4, label=r"Equator ($\mathcal{T}_{\hat{u}_r}\mathcal{S}_d$)"),
                Patch(facecolor=pal["green"], edgecolor=pal["green"], alpha=0.35, lw=0.6, label="vMF facets"),
            ]
            fig.legend(
                handles=legend_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.008),
                ncol=4,
                frameon=False,
                fontsize=6.7,
                labelcolor=pal["fg"],
                handletextpad=0.4,
                columnspacing=1.5,
            )

        if save_path is not None:
            out_p = Path(save_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(out_p), dpi=int(dpi), bbox_inches="tight", facecolor=pal["fig_bg"])
            if out_p.suffix.lower() != ".pdf":
                fig.savefig(str(out_p.with_suffix(".pdf")), bbox_inches="tight", facecolor=pal["fig_bg"])
            if export_svg and out_p.suffix.lower() != ".svg":
                fig.savefig(str(out_p.with_suffix(".svg")), bbox_inches="tight", facecolor=pal["fig_bg"])

        if show:
            plt.show()
        else:
            plt.close(fig)

    fin_base_all = ang_base_all[np.isfinite(ang_base_all)]
    return {
        "sphere_maps": sphere_maps,
        "num_expected_batches": expected_batches,
        "num_expected_queries": expected_queries,
        "num_seen_queries": num_seen_queries,
        "num_evaluated_queries": num_evaluated_queries,
        "num_skipped_queries": num_skipped_queries,
        "num_seen_batches": num_seen_batches,
        "num_processed_batches": num_processed_batches,
        "num_skipped_batches": num_skipped_batches,
        "evaluation_coverage": eval_coverage,
        "full_test_split_verified": full_test_verified,
        "temporal_causality_violations": causality_violations,
        "mrr_raw_reweighted": mrr_raw_reweighted,
        "mrr_sphere_base": mrr_sphere_base,
        "mrr_vmf_post": mrr_vmf_post,
        "macro_mrr_sphere_base": macro_mrr_base,
        "macro_mrr_vmf_post": macro_mrr_post,
        "hits1_raw_reweighted": hits1_raw_reweighted,
        "hits1_sphere_base": hits1_sphere_base,
        "hits1_vmf_post": hits1_vmf_post,
        "hits10_raw_reweighted": hits10_raw_reweighted,
        "hits10_sphere_base": hits10_sphere_base,
        "hits10_vmf_post": hits10_vmf_post,
        "num_norm_distorted_queries": num_norm_distorted,
        "norm_distorted_query_ratio": norm_distorted_ratio,
        "norm_rank_comparison_counts": num_norm_helped_vs_hurt,
        "median_target_norm_ratio": norm_summary_all["target_norm_over_median"]["median"],
        "median_impostor_norm_ratio": norm_summary_all["impostor_norm_over_median"]["median"],
        "median_target_norm_ratio_distorted": norm_summary_distorted["target_norm_over_median"]["median"],
        "median_impostor_norm_ratio_distorted": norm_summary_distorted["impostor_norm_over_median"]["median"],
        "norm_diagnostics_all_queries": norm_summary_all,
        "norm_diagnostics_distorted_queries": norm_summary_distorted,
        "max_candidate_norm_sd_err": max_candidate_norm_sd_err,
        "num_degenerate_raw_entities": num_degenerate_raw_entities,
        "num_degenerate_raw_relations": num_degenerate_raw_relations,
        "num_degenerate_pole_instances": num_degenerate_pole_instances,
        "transport_capture_mode": transport_capture_mode,
        "captured_rgcn_layers": [name for name, _ in rgcn_modules],
        "num_rgcn_message_instances": total_msg_instances,
        "num_valid_rgcn_message_instances": valid_msg_instances,
        "num_zero_norm_messages_excluded": zero_norm_msg_excluded,
        "num_zero_pole_messages_excluded": zero_pole_msg_excluded,
        "rms_lat_pre_deg": rms_lat_pre_deg,
        "rms_lat_post_deg": rms_lat_post_deg,
        "std_lat_pre_deg": std_lat_pre_deg,
        "std_lat_post_deg": std_lat_post_deg,
        "mean_abs_polar_cos_pre": mean_abs_cos_pre,
        "mean_abs_polar_cos_post": mean_abs_cos_post,
        "median_abs_polar_cos_pre": med_abs_cos_pre,
        "median_abs_polar_cos_post": med_abs_cos_post,
        "max_abs_polar_cos_pre": max_abs_cos_pre,
        "max_abs_polar_cos_post": max_abs_cos_post,
        "max_abs_lat_pre_deg": max_abs_lat_pre_deg,
        "max_abs_lat_post_deg": max_abs_lat_post_deg,
        "pct_post_within_orthogonality_tol": pct_within_tol_post,
        "max_pole_norm_sd_err": max_pole_norm_sd_err,
        "num_parallel_transport_verified_instances": pt_valid_msg_instances,
        "num_parallel_transport_near_antipodal_fallback_instances": pt_near_antipodal_instances,
        "max_parallel_transport_dst_abs_cos": max_pt_dst_abs_cos,
        "max_parallel_transport_non_antipodal_dst_abs_cos": max_pt_non_antipodal_dst_abs_cos,
        "max_parallel_transport_near_antipodal_dst_abs_cos": max_pt_near_antipodal_dst_abs_cos,
        "max_parallel_transport_isometry_rel_err": max_pt_isometry_rel_err,
        "pct_parallel_transport_dst_within_orthogonality_tol": (
            100.0 * float(pt_within_tol_dst_count) / float(pt_valid_msg_instances)
            if pt_valid_msg_instances > 0
            else float("nan")
        ),
        "num_facet_active_queries": num_facet_active,
        "num_facet_inactive_queries": num_facet_inactive,
        "facet_coverage": facet_coverage,
        "ground_truth_in_facet_pool_rate_all": float(np.mean(gt_in_pool_mask)),
        "ground_truth_in_facet_pool_rate_active": float(np.mean(gt_in_pool_active)) if num_facet_active > 0 else float("nan"),
        "median_base_angle_all_deg": float(np.median(fin_base_all)) if fin_base_all.size > 0 else float("nan"),
        "median_base_angle_active_deg": med_base_act,
        "median_nearest_facet_angle_active_deg": med_near_act,
        "median_top_prior_facet_angle_active_deg": med_prior_act,
        "median_top_posterior_facet_angle_active_deg": float(np.median(ang_top_post_active)) if ang_top_post_active.size > 0 else float("nan"),
        "median_base_angle_non_copy_active_deg": float(np.median(ang_base_non_copy_active)) if ang_base_non_copy_active.size > 0 else float("nan"),
        "median_nearest_facet_angle_non_copy_active_deg": float(np.median(ang_nearest_non_copy_active)) if ang_nearest_non_copy_active.size > 0 else float("nan"),
        "base_half_peak_angle_summary_deg": safe_quantile_summary(hw_base_all),
        "base_natural_beta_summary": safe_quantile_summary(base_beta_all),
        "beta_q_summary": safe_quantile_summary(beta_q_all),
        "tilted_basis_tv_verification": {
            "num_active_avail_rel_queries": int(tilted_tv_emp_arr.size),
            "bound_satisfied_all": tilted_tv_bound_verified,
            "pre_tilt_tail_mass_summary": safe_quantile_summary(pre_tilt_eps_arr),
            "empirical_tilted_tv_summary": safe_quantile_summary(tilted_tv_emp_arr),
            "theoretical_tilted_tv_bound_summary": safe_quantile_summary(tilted_tv_bound_arr),
            "bound_minus_empirical_slack_summary": safe_quantile_summary(tilted_tv_slack_arr),
        },
        "nearest_facet_half_peak_angle_summary_deg": safe_quantile_summary(hw_nearest_active),
        "mean_prior_facet_weight_active": mean_prior_facet_mass_active,
        "mean_prior_facet_weight_all": mean_prior_facet_mass_all,
        "mean_vmf_responsibility_active": mean_vmf_resp_active,
        "mean_vmf_responsibility_all": mean_vmf_resp_all,
        "posterior_component_recon_max_err": max_posterior_recon_err,
        "posterior_responsibility_exact_verified": posterior_verified,
        "score_margin_base_summary": safe_quantile_summary(margins_base),
        "score_margin_post_summary": safe_quantile_summary(margins_post),
        "num_rescued_queries": num_rescued,
        "num_degraded_queries": num_degraded,
        "num_preserved_queries": num_preserved,
        "num_unresolved_queries": num_unresolved,
        "posterior_rescue_rate": posterior_rescue_rate,
        "regime_statistics": regime_statistics,
        "rbar_calibration": {
            "total_top_facets_seen": total_top_facets_seen,
            "total_tail_facets_seen": total_tail_facets_seen,
            "total_residual_tail_pairs_seen": total_residual_tail_pairs_seen,
            "top_facet_rbar_summary": safe_quantile_summary(top_rbar_arr),
            "tail_facet_rbar_summary": safe_quantile_summary(tail_rbar_arr),
            "tail_facet_r_kappa_summary": safe_quantile_summary(tail_r_kappa_arr),
            "tail_facet_kappa_bar_summary": safe_quantile_summary(tail_kappa_bar_arr),
            "tail_evidence_offset_over_sqrt_d_summary": safe_quantile_summary(tail_offset_sd_arr),
            "max_tail_shrinkage_identity_err": max_tail_shrinkage_identity_err,
            "top_facet_kappa_unit_summary": safe_quantile_summary(top_kap_u_arr),
            "tail_facet_kappa_unit_summary": safe_quantile_summary(tail_kap_u_arr),
            "sampled_top_rbar": top_rbar_arr,
            "sampled_tail_rbar": tail_rbar_arr,
            "sampled_tail_r_kappa": tail_r_kappa_arr,
            "sampled_tail_kappa_bar": tail_kappa_bar_arr,
            "sampled_tail_offset_over_sqrt_d": tail_offset_sd_arr,
            "sampled_top_kappa_unit": top_kap_u_arr,
            "sampled_tail_kappa_unit": tail_kap_u_arr,
        },
        "multistage_truncation_discarded_mass": {
            "relation_basis_pre_tilt_summary": safe_quantile_summary(pre_tilt_eps_arr),
            "cross_channel_query_summary": safe_quantile_summary(safe_concat_float(stage_cross_tail_list)),
            "peer_hop1_anchor_summary": safe_quantile_summary(safe_concat_float(stage_peer_anc_tail_list)),
            "peer_hop2_subject_summary": safe_quantile_summary(safe_concat_float(stage_peer_sub_tail_list)),
            "peer_channel_query_summary": safe_quantile_summary(safe_concat_float(stage_peer_q_tail_list)),
            "range_channel_query_summary": safe_quantile_summary(safe_concat_float(stage_role_q_tail_list)),
            "final_neural_mixture_query_summary": safe_quantile_summary(safe_concat_float(stage_final_q_tail_list)),
        },
        "_arrays": {
            "ranks_raw_reweighted": r_rawn,
            "ranks_sphere_base": r_base,
            "ranks_vmf_post": r_post,
            "margins_base": margins_base,
            "margins_post": margins_post,
            "tier_weights_all": tier_weights_all,
            "prior_tier_weights_all": prior_tier_weights_all,
            "vmf_responsibility_all": vmf_resp_all,
            "has_valid_facet": has_facet_mask,
            "gt_in_facet_pool": gt_in_pool_mask,
            "regimes": regimes_arr,
        },
        "figure": fig,
        "scienceplots_native_active": sp_native,
    }


def format_spherical_diagnostics_table(report: dict[str, Any]) -> str:
    """Format historical regime diagnostics from `plot_spherical_mechanism_diagnostics` as a readable table."""
    tv_info = report.get("tilted_basis_tv_verification", {})
    tv_emp_med = tv_info.get("empirical_tilted_tv_summary", {}).get("median", float("nan"))
    tv_bnd_med = tv_info.get("theoretical_tilted_tv_bound_summary", {}).get("median", float("nan"))
    tv_line = (
        f" | Markov basis reference TV (med emp={tv_emp_med:.4f}, bound={tv_bnd_med:.4f}, "
        f"verified={tv_info.get('bound_satisfied_all', True)})"
        if math.isfinite(tv_emp_med) and math.isfinite(tv_bnd_med)
        else ""
    )
    lines = [
        "Expected / seen / evaluated / skipped | "
        f"queries {report['num_expected_queries']}/{report['num_seen_queries']}/"
        f"{report['num_evaluated_queries']}/{report['num_skipped_queries']} | "
        f"batches {report['num_expected_batches']}/{report['num_seen_batches']}/"
        f"{report['num_processed_batches']}/{report['num_skipped_batches']}",
        f"Coverage: {report['num_evaluated_queries']:,} queries "
        f"({100.0 * report['evaluation_coverage']:.1f}% of expected, full_split={report['full_test_split_verified']}) | "
        f"Temporal causality violations: {report['temporal_causality_violations']}",
        f"Posterior component log-score max recon error: {report['posterior_component_recon_max_err']:.2e} "
        f"(verified={report['posterior_responsibility_exact_verified']}){tv_line}",
        "-" * 116,
        f"{'Regime':<20} | {'Count':>7} | {'Base MRR':>8} | {'Post MRR (±SE)':>16} | "
        f"{'CandRec':>7} | {'Cov':>6} | {'Resp(act)':>9} | {'Base° -> Top-α° / Oracle°':>25}",
        "-" * 116,
    ]
    for reg, st in report["regime_statistics"].items():
        if not st.get("available", False):
            lines.append(f"{reg:<20} | {0:>7d} | {'N/A':>8} | {'N/A':>16} | {'N/A':>7} | {'N/A':>6} | {'N/A':>9} | {'N/A':>25}")
            continue
        se_s = f"±{st['mrr_vmf_post_se']:.3f}" if math.isfinite(st["mrr_vmf_post_se"]) else "  N/A "
        flag = "*" if st.get("small_sample_warning") else " "
        b_ang = f"{st['paired_median_base_angle_active_deg']:.1f}°" if math.isfinite(st["paired_median_base_angle_active_deg"]) else "N/A"
        p_ang = f"{st['paired_median_top_prior_facet_angle_active_deg']:.1f}°" if math.isfinite(st["paired_median_top_prior_facet_angle_active_deg"]) else "N/A"
        o_ang = f"{st['paired_median_nearest_facet_angle_active_deg']:.1f}°" if math.isfinite(st["paired_median_nearest_facet_angle_active_deg"]) else "N/A"
        r_act = f"{100*st['mean_vmf_responsibility_active']:.1f}%" if math.isfinite(st["mean_vmf_responsibility_active"]) else "N/A"
        lines.append(
            f"{reg + flag:<20} | {st['count']:>7,d} | {st['mrr_sphere_base']:>8.4f} | "
            f"{st['mrr_vmf_post']:>8.4f} {se_s:>7} | {100*st['candidate_recall_in_facets']:>6.1f}% | "
            f"{100*st['facet_coverage']:>5.1f}% | {r_act:>9} | {f'{b_ang} -> {p_ang} / {o_ang}':>25}"
        )
    lines.append("-" * 116)
    lines.append("* denotes small sample size (n < 50); interpret regime-specific metrics with standard error.")
    return "\n".join(lines)


def plot_regime_and_gate_diagnostics(
    report: dict[str, Any],
    *,
    theme: str = "light",
    use_tex: bool = False,
    figsize: tuple[float, float] = (7.5, 2.48),
    dpi: int = 600,
    save_path: Optional[str] = "regime_and_gate_diagnostics.png",
    export_svg: bool = False,
    show: bool = True,
) -> mpl.figure.Figure:
    """Render Figure B: Corpus-level regime gains, Empirical Bayes gate routing, and R_bar tail calibration.

    Consumes the `report` dictionary returned by `plot_spherical_mechanism_diagnostics` (zero extra forward passes!):
      - `(a)` Stratified MRR across Causal Regimes (`Raw-norm counterfactual` vs. `Spherical Base P_0` vs.
              `RELATE vMF P_post` with ±1 SE error bars, sample shares, and Macro-MRR).
      - `(b)` Empirical Bayes Gate Routing (`alpha(z | q)`) vs. Target Posterior Responsibility (`gamma_vMF(o*)`)
              across historical regimes (`Base P_0`, `Same-Rel`, `Cross-Rel`, `Peer Bridge`, `Range Prior`).
      - `(c)` Concentration-Weighted Spherical Resultant Tail Shrinkage (`R_{kappa, tail}`): exact unit-sphere top facets
              (`R = 1`) vs. `(<= epsilon)`-mass residual tail facets (`R_{kappa, tail} in [0, 1]`), satisfying the exact
              algebraic identity `||eta_bar_{q,tail} - eta_0(q)||_2 = sqrt(d) * kappa_bar_{q,tail} * R_{kappa,tail}(q)`
              (shrinking toward `eta_0(q)` as `kappa_bar_{q,tail} * R_{kappa,tail}(q) -> 0`).
    """
    if theme not in {"light", "dark"}:
        raise ValueError(f"Unsupported theme={theme!r}; expected 'light' or 'dark'.")

    is_dark = theme == "dark"
    pal = {
        "fig_bg": "#0E1117" if is_dark else "#FFFFFF",
        "panel_bg": "#141923" if is_dark else "#FFFFFF",
        "fg": "#E6EDF3" if is_dark else "#111111",
        "muted": "#9CA3AF" if is_dark else "#555555",
        "subtle": "#6E7681" if is_dark else "#8C959F",
        "hairline": "#30363D" if is_dark else "#D0D7DE",
        "blue": "#4DA3FF" if is_dark else "#0C5DA5",
        "green": "#2ECC71" if is_dark else "#008B45",
        "red": "#F06548" if is_dark else "#C0392B",
        "purple": "#B388FF" if is_dark else "#6A3D9A",
        "teal": "#38BDF8" if is_dark else "#009E73",
        "amber": "#F59E0B" if is_dark else "#D97706",
    }

    reg_stats = report["regime_statistics"]
    regime_keys = ("repeat_in_window", "repeat_out_window", "cross_relation", "new_tail", "unseen_pair")
    short_labels = {
        "repeat_in_window": "Rep-In",
        "repeat_out_window": "Rep-Out",
        "cross_relation": "Cross-Rel",
        "new_tail": "New-Tail",
        "unseen_pair": "Unseen",
    }
    present_regs = [rk for rk in regime_keys if reg_stats.get(rk, {}).get("available", False)]

    scope_tag = (
        "Full Test Split"
        if report.get("full_test_split_verified", False)
        else (
            f"Partial ({100.0 * report['evaluation_coverage']:.0f}%)"
            if math.isfinite(report.get("evaluation_coverage", float("nan")))
            else "Partial"
        )
    )

    with scienceplots_style_context(theme=theme, use_tex=use_tex):
        fig = plt.figure(figsize=figsize, facecolor=pal["fig_bg"])
        gs = GridSpec(
            1,
            3,
            figure=fig,
            width_ratios=[1.18, 1.15, 0.95],
            wspace=0.28,
            left=0.062,
            right=0.988,
            top=0.88,
            bottom=0.23,
        )

        # ---- Panel (a): Stratified MRR Decomposition across Causal Regimes ----
        ax_a = fig.add_subplot(gs[0, 0])
        if present_regs:
            x = np.arange(len(present_regs), dtype=np.float64)
            bw = 0.25
            m_raw = np.array([reg_stats[rk]["mrr_raw_reweighted"] for rk in present_regs], dtype=np.float64)
            m_bas = np.array([reg_stats[rk]["mrr_sphere_base"] for rk in present_regs], dtype=np.float64)
            m_pst = np.array([reg_stats[rk]["mrr_vmf_post"] for rk in present_regs], dtype=np.float64)
            se_pst = np.array(
                [
                    reg_stats[rk]["mrr_vmf_post_se"]
                    if math.isfinite(reg_stats[rk]["mrr_vmf_post_se"])
                    else 0.0
                    for rk in present_regs
                ],
                dtype=np.float64,
            )

            ax_a.bar(
                x - bw,
                m_raw,
                width=bw,
                color=pal["red"],
                alpha=0.72,
                edgecolor=pal["red"],
                lw=0.5,
                label="Raw-norm reweighted",
            )
            ax_a.bar(
                x,
                m_bas,
                width=bw,
                color=pal["blue"],
                alpha=0.78,
                edgecolor=pal["blue"],
                lw=0.5,
                label=r"Spherical Base $P_0$",
            )
            ax_a.bar(
                x + bw,
                m_pst,
                width=bw,
                yerr=se_pst,
                capsize=1.8,
                error_kw={"lw": 0.65, "ecolor": pal["fg"], "capthick": 0.65},
                color=pal["green"],
                alpha=0.86,
                edgecolor=pal["green"],
                lw=0.5,
                label=r"RELATE vMF $P_{\mathrm{post}}$",
            )

            xtick_lbls = []
            for rk in present_regs:
                st = reg_stats[rk]
                star = "*" if st.get("small_sample_warning", False) else ""
                xtick_lbls.append(f"{short_labels[rk]}{star}\n({100.0 * st['share']:.1f}%)")

            y_max_a = min(1.12, max(float(np.max(np.maximum.reduce([m_raw, m_bas, m_pst + se_pst]))) * 1.28, 0.25))
            ax_a.set_xticks(x)
            ax_a.set_xticklabels(xtick_lbls, fontsize=6.0)
            ax_a.tick_params(axis="x", which="minor", bottom=False, top=False)
            ax_a.set_ylim(0.0, y_max_a)
            ax_a.set_ylabel("Filtered MRR")
            ax_a.legend(loc="upper right", fontsize=5.8)

            macro_b = report.get("macro_mrr_sphere_base", float("nan"))
            macro_p = report.get("macro_mrr_vmf_post", float("nan"))
            macro_txt = (
                f"Macro: {macro_b:.3f}" + r"$\rightarrow$" + f"{macro_p:.3f}"
                if (math.isfinite(macro_b) and math.isfinite(macro_p))
                else scope_tag
            )
            ax_a.set_title(r"$\mathbf{(a)}$ Stratified regime MRR", loc="left", fontsize=8.0, pad=4.0)
            ax_a.set_title(macro_txt, loc="right", fontsize=6.1, style="italic", color=pal["muted"], pad=4.0)
        else:
            ax_a.text(0.5, 0.5, "No regime statistics", transform=ax_a.transAxes, ha="center", va="center")

        # ---- Panel (b): Empirical Bayes Gate Allocation alpha(z|q) vs. Posterior Responsibility gamma(o*) ----
        ax_b = fig.add_subplot(gs[0, 1])
        if present_regs and all("mean_tier_weights" in reg_stats[rk] for rk in present_regs):
            xb = np.arange(len(present_regs), dtype=np.float64)
            tw_mat = np.array([reg_stats[rk]["mean_tier_weights"] for rk in present_regs], dtype=np.float64)
            # Channels: 0=Base P_0, 1=Same-Rel, 2=Cross-Rel, 3=Peer Co-Transition Bridge, 4=Range Prior
            ch_names = (
                r"Base $P_0$",
                "Same-Rel",
                "Cross-Rel",
                "Peer Bridge",
                "Range Prior",
            )
            ch_cols = (pal["subtle"], pal["green"], pal["teal"], pal["blue"], pal["amber"])
            bottom = np.zeros(len(present_regs), dtype=np.float64)
            for ci in range(5):
                vals = tw_mat[:, ci]
                ax_b.bar(
                    xb,
                    vals,
                    width=0.56,
                    bottom=bottom,
                    color=ch_cols[ci],
                    alpha=0.82 if ci > 0 else 0.40,
                    edgecolor=pal["fig_bg"],
                    lw=0.45,
                    label=ch_names[ci],
                )
                bottom = bottom + vals

            # Overlay actual posterior responsibility gamma_vMF(o* | q) at ground truth!
            resp_y = np.array([reg_stats[rk]["mean_vmf_responsibility_all"] for rk in present_regs], dtype=np.float64)
            ax_b.plot(
                xb,
                resp_y,
                color=pal["purple"],
                marker="D",
                markersize=3.6,
                lw=1.15,
                ls="-",
                zorder=7,
                label=r"Post. $\gamma_{\mathrm{vMF}}(o^*)$",
            )
            ax_b.set_xticks(xb)
            ax_b.set_xticklabels([short_labels[rk] for rk in present_regs], fontsize=6.0)
            ax_b.tick_params(axis="x", which="minor", bottom=False, top=False)
            ax_b.set_ylim(0.0, 1.06)
            ax_b.set_ylabel("Probability mass")
            ax_b.set_title(r"$\mathbf{(b)}$ Bayes gate $\alpha_z$ & $\gamma_{\mathrm{vMF}}(o^*)$", loc="left", fontsize=8.0, pad=4.0)
            ax_b.set_title(scope_tag, loc="right", fontsize=6.1, style="italic", color=pal["muted"], pad=4.0)
            ax_b.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.20),
                ncol=3,
                fontsize=5.6,
                columnspacing=0.8,
                handlelength=1.1,
            )
        else:
            ax_b.text(0.5, 0.5, "Gate weights unavailable", transform=ax_b.transAxes, ha="center", va="center")

        # ---- Panel (c): Residual Tail Facet Resultant Shrinkage (Exact Same-Population Facet-Level Distribution) ----
        ax_c = fig.add_subplot(gs[0, 2])
        rbar_info = report.get("rbar_calibration", {})
        tail_rbar_raw = rbar_info.get("sampled_tail_rbar")
        tail_rk_raw = rbar_info.get("sampled_tail_r_kappa")
        top_rb = np.asarray(rbar_info.get("sampled_top_rbar", np.empty(0)), dtype=np.float64)
        n_tail_tot = int(rbar_info.get("total_tail_facets_seen", 0))
        n_top_tot = int(rbar_info.get("total_top_facets_seen", 0))
        n_tail_pairs = int(rbar_info.get("total_residual_tail_pairs_seen", 0))

        # Strictly align plotted array with its exact population count:
        #   - Prefer `sampled_tail_rbar` (`\bar{R}_{tail}^{(c)}` of every decoded tail facet `facet_ent_id < 0`,
        #     matching `total_tail_facets_seen` 1-to-1).
        #   - Fall back to pair-level `sampled_tail_r_kappa` only if `sampled_tail_rbar` is empty, using its own pair count.
        if tail_rbar_raw is not None and len(tail_rbar_raw) > 0:
            tail_rb = np.asarray(tail_rbar_raw, dtype=np.float64)
            tail_count_label = f"ch-tails={tail_rb.size:,}"
            x_label_c = r"Tail resultant $\bar{R}_{\mathrm{tail}}^{(c)}$"
            title_c = r"$\mathbf{(c)}$ $\bar{R}_{\mathrm{tail}}^{(c)}$ shrinkage"
            sym_c = r"\bar{R}"
        else:
            tail_rb = np.asarray(tail_rk_raw if tail_rk_raw is not None else np.empty(0), dtype=np.float64)
            cnt_disp = tail_rb.size if tail_rb.size > 0 else (n_tail_pairs if n_tail_pairs > 0 else n_tail_tot)
            tail_count_label = f"tail-pairs={cnt_disp:,}"
            x_label_c = r"Weighted resultant $R_{\kappa,\mathrm{tail}}$"
            title_c = r"$\mathbf{(c)}$ $R_{\kappa,\mathrm{tail}}$ shrinkage"
            sym_c = r"R_\kappa"

        rb_grid = np.linspace(0.0, 1.02, 256)
        has_any_rb = False
        if top_rb.size > 0:
            ecdf_top = np.searchsorted(np.sort(top_rb), rb_grid, side="right") / float(top_rb.size)
            med_top = float(np.median(top_rb))
            ax_c.plot(
                rb_grid,
                ecdf_top,
                color=pal["green"],
                lw=1.2,
                ls="-",
                label=rf"Top facets (${sym_c}={med_top:.2f}$)",
            )
            has_any_rb = True
        if tail_rb.size > 0:
            ecdf_tail = np.searchsorted(np.sort(tail_rb), rb_grid, side="right") / float(tail_rb.size)
            med_tail = float(np.median(tail_rb))
            ax_c.fill_between(rb_grid, 0.0, ecdf_tail, color=pal["amber"], alpha=0.14, linewidth=0)
            ax_c.plot(
                rb_grid,
                ecdf_tail,
                color=pal["amber"],
                lw=1.2,
                ls="--",
                label=rf"$\epsilon$-Tail ($\mathrm{{med}}\,{sym_c}={med_tail:.2f}$)",
            )
            has_any_rb = True

        ax_c.set_xlim(0.0, 1.05)
        ax_c.set_ylim(0.0, 1.05)
        ax_c.set_xlabel(x_label_c)
        ax_c.set_ylabel("Empirical CDF")
        ax_c.set_title(title_c, loc="left", fontsize=8.0, pad=4.0)
        ax_c.set_title(tail_count_label, loc="right", fontsize=6.1, style="italic", color=pal["muted"], pad=4.0)
        if has_any_rb:
            ax_c.legend(loc="upper left", fontsize=5.8)
        else:
            ax_c.text(
                0.5,
                0.5,
                f"Top={n_top_tot:,}, Tail={n_tail_tot:,}",
                transform=ax_c.transAxes,
                ha="center",
                va="center",
                fontsize=6.8,
            )

        if save_path is not None:
            out_p = Path(save_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(out_p), dpi=int(dpi), bbox_inches="tight", facecolor=pal["fig_bg"])
            if out_p.suffix.lower() != ".pdf":
                fig.savefig(str(out_p.with_suffix(".pdf")), bbox_inches="tight", facecolor=pal["fig_bg"])
            if export_svg and out_p.suffix.lower() != ".svg":
                fig.savefig(str(out_p.with_suffix(".svg")), bbox_inches="tight", facecolor=pal["fig_bg"])

        if show:
            plt.show()
        else:
            plt.close(fig)

    return fig


class CorpusContributionAnalyzer:
    """High-level corpus empirical analyzer for RELATE's methodological contributions (zero single-query cherry-picking).

    Runs a single verified evaluation pass over `data_loader` (`100%` test coverage when `max_batches=None`)
    and produces publication-ready multi-panel figures + regime-stratified tables proving:
      1. Spherical Manifold Normalization, Equatorial Projection & Isometric Parallel RGCN Transport (`plot_spherical_mechanism_diagnostics`);
      2. Causal Regime Gains, Empirical Bayes Gate Routing & `R_bar` Tail Calibration (`plot_regime_and_gate_diagnostics`);
      3. End-to-End Multi-Process Bayesian Relation Dynamics (`RelationDynamicsVisualizer`).
    """

    def __init__(self, trainer: Any, dataset: Any):
        self.trainer = trainer
        self.dataset = dataset

    @torch.no_grad()
    def run_all(
        self,
        data_loader: Any,
        ent_answers: dict,
        *,
        out_dir: str = "figures/corpus_analysis",
        layout: str = "cartesian",
        include_schematic: bool = False,
        theme: str = "light",
        max_batches: Optional[int] = None,
        dpi: int = 600,
        show: bool = True,
    ) -> dict[str, Any]:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        mech_report = plot_spherical_mechanism_diagnostics(
            trainer=self.trainer,
            dataset=self.dataset,
            data_loader=data_loader,
            ent_answers=ent_answers,
            theme=theme,
            layout=layout,
            include_schematic=include_schematic,
            max_batches=max_batches,
            dpi=dpi,
            save_path=str(out_root / "fig1_spherical_mechanism_corpus.png"),
            export_svg=layout == "sphere",
            diagnostics_npz_path=str(out_root / "sphere.npz") if layout == "sphere" else None,
            show=show,
        )
        print(format_spherical_diagnostics_table(mech_report))
        sphere_figures = {}
        if layout == "sphere":
            from spherical_figure import save_spherical_figures
            sphere_figures = save_spherical_figures(
                mech_report["sphere_maps"], out_root, theme=theme, dpi=dpi, show=show,
            )

        fig_regime = plot_regime_and_gate_diagnostics(
            mech_report,
            theme=theme,
            dpi=dpi,
            save_path=str(out_root / "fig2_regime_gate_rbar_corpus.png"),
            show=show,
        )

        ratk_stats = None
        ratk_selected_rels = None
        if getattr(self.trainer.model, "ratk", None) is not None and self.trainer.model.use_dynamic_rel_state:
            dyn_viz = RelationDynamicsVisualizer(trainer=self.trainer, dataset=self.dataset)
            ratk_stats = dyn_viz.plot_heatmap(
                loader=data_loader,
                metric="l1",
                theme=theme,
                dpi=dpi,
                max_batches=max_batches,
                save_path=str(out_root / "fig3_ratk_component_l1.png"),
                show=show,
            )
            ratk_selected_rels = dyn_viz.plot_profiles(
                loader=data_loader,
                n_relations=4,
                ncols=2,
                selection="id",
                theme=theme,
                dpi=dpi,
                max_batches=max_batches,
                save_path=str(out_root / "fig4_ratk_lag_profiles.png"),
                show=show,
            )

        return {
            "mechanism_report": mech_report,
            "sphere_figures": sphere_figures,
            "regime_gate_figure": fig_regime,
            "ratk_stats": ratk_stats,
            "ratk_selected_relations": ratk_selected_rels,
        }


