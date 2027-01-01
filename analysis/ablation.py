"""Ceteris paribus ablation runner and mechanistic evaluator for RELATE (single-decoder PredictionNLL)."""
from __future__ import annotations

import copy
import csv
from dataclasses import asdict, dataclass, field
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from training.evaluation import (
    HistoricalRegimeEvaluator,
    RankingEvaluator,
    as_quad_tuples,
    build_filter_answers_from_quads,
    compute_filtered_ranks,
    compute_raw_ranks,
)
from training.logger import Logger
from training.losses import TrueAnswerMasker
from training.trainer import Trainer

# 5 diverse, widely separated seeds across [10^1, 10^6)
DEFAULT_ABLATION_SEEDS: tuple[int, ...] = (17, 1337, 2029, 86753, 999983)


def _deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_deterministic_seed(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def copy_shared_parameters(source_model: torch.nn.Module, target_model: torch.nn.Module) -> dict[str, int]:
    """Copy exact initial parameter tensors for all matching `(name, shape)` parameters."""
    src_state = source_model.state_dict()
    tgt_state = target_model.state_dict()
    shared = {
        name: src_state[name] for name, tgt in tgt_state.items()
        if name in src_state and src_state[name].shape == tgt.shape
    }
    target_model.load_state_dict(shared, strict=False)
    return {"copied_tensors": len(shared), "copied_numel": sum(t.numel() for t in shared.values())}


def measure_active_trainable_parameters(trainer: Trainer, sample_batch: Any) -> dict[str, int]:
    """Count total `requires_grad` parameters vs. parameters receiving gradients in a single forward+backward probe."""
    model = trainer.model
    was_training = bool(model.training)
    total_trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    active_trainable = 0
    try:
        model.train()
        trainer.optimizer.zero_grad(set_to_none=True)
        ent_score, rel_score, target_quads = trainer._forward_batch(
            sample_batch, return_pair_only=True
        )
        loss, _ = trainer.loss_composer(
            ent_score=ent_score,
            rel_score=rel_score,
            target_quads=target_quads,
            auxiliary=trainer._last_auxiliary,
        )
        loss.backward()
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                active_trainable = active_trainable + int(p.numel())
    finally:
        trainer.optimizer.zero_grad(set_to_none=True)
        model.train(was_training)
    return {
        "total_trainable_params": total_trainable,
        "active_trainable_params": active_trainable,
        "inactive_trainable_params": total_trainable - active_trainable,
    }


@dataclass(frozen=True)
class AblationSpec:
    """Formal specification of a ceteris paribus ablation variant, its research hypothesis & evidence."""

    variant_id: str
    display_name: str
    contribution_group: str
    research_hypothesis: str
    target_regimes: tuple[str, ...]
    manipulation_check_metric: str
    primary_evidence_metric: str
    expected_mechanistic_signature: str
    model_overrides: dict[str, Any] = field(default_factory=dict)
    train_overrides: dict[str, Any] = field(default_factory=dict)
    dataset_overrides: dict[str, Any] = field(default_factory=dict)
    is_reference: bool = False


def build_ablation_suite(preset: str = "full") -> list[AblationSpec]:
    """Construct the ablation matrix aligned with RELATE's current single-decoder architecture.

    Presets:
      - `"full"`     : All 16 variants (`Reference` + Groups `A`, `B`, `C`, `D`, `E`)
      - `"core"`     : 13 fixed-window `(L=2, K=16)` architectural & supervision variants (`A..D`)
      - `"geometry"` : `Reference` + 4-step Riemannian ladder (`A1`, `A4`, `A2`, `A3`)
      - `"dynamics"` : `Reference` + `2x2` RATK relation-state/kernel factorial (`B1`, `B1a`, `B1b`)
      - `"channels"` : `Reference` + historical channels (`C1_without_same`, `C2_without_cross`, `C3_without_peer`, `C4_no_inductive_composer`)
      - `"decoder"`  : `Reference` + multi-pole vMF decoder ablations (`D1_single_centroid_decoder`, `D2_wo_survival_and_antirepeat`)
      - `"horizons"` : `Reference` + temporal horizon sensitivity (`E1..E3`)
      - `"paper"`    : `Reference` + 13 canonical 4-group paper ablations (`A: Geometry`, `B: RATK & Object Memory`, `C: Dual-Sphere & Causal Channels`, `D: Unblurred Multi-Pole vMF`)
    """
    ref = AblationSpec(
        variant_id="00_full_relate",
        display_name="RELATE (Full)",
        contribution_group="Reference",
        research_hypothesis=(
            "Spherical Riemannian evolution, RATK relation dynamics and mass-normalized object memory, "
            "Same/Cross/Peer historical encoding, and coordinate-preserving SphericalQueryDecoder with filtered PredictionNLL "
            "jointly improve repeat and non-repeat entity prediction."
        ),
        target_regimes=("all", "repeat_in_window", "cross_relation", "new_tail", "unseen_pair"),
        manipulation_check_metric="max_candidate_norm_sd_err",
        primary_evidence_metric="mrr",
        expected_mechanistic_signature="Candidate radius on S_d (~1e-7 err), zero polar message latitude, rho_transport = 1.0.",
        is_reference=True,
    )

    group_a = [
        AblationSpec(
            variant_id="A1_euclidean_ambient",
            display_name="w/o Spherical Manifold (Unconstrained Ambient R^d)",
            contribution_group="C1: Spherical Geometry",
            research_hypothesis="Unconstrained Euclidean states allow entity norm drift, confounding dot-product scoring.",
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="max_candidate_norm_sd_err",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="max_candidate_norm_sd_err > 0.",
            model_overrides={"spherical_manifold": False, "euclidean_l2_norm": False},
        ),
        AblationSpec(
            variant_id="A4_euclidean_l2_norm",
            display_name="Euclidean Evolution + Stepwise L2 Norm",
            contribution_group="C1: Spherical Geometry",
            research_hypothesis="Riemannian tangent gating, equatorial projection, and parallel transport add value beyond L2 normalization.",
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="max_candidate_norm_sd_err",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="Candidate norms stay on S_d while equatorial projection and parallel transport are disabled.",
            model_overrides={"spherical_manifold": False, "euclidean_l2_norm": True},
        ),
        AblationSpec(
            variant_id="A2_no_equatorial_proj",
            display_name="Spherical Retraction Only (w/o Equatorial Proj. & PT)",
            contribution_group="C1: Spherical Geometry",
            research_hypothesis="Isolates relation-conditioned equatorial projection Pi_{u_r} against direct destination tangent projection.",
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="eq_rms_lat_post_deg",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="eq_rms_lat_post_deg > 0 deg.",
            model_overrides={"use_equatorial_projection": False},
        ),
        AblationSpec(
            variant_id="A3_double_proj_no_pt",
            display_name="w/o Levi-Civita Parallel Transport (Double Projection)",
            contribution_group="C1: Spherical Geometry",
            research_hypothesis="Isolates isometric Levi-Civita parallel transport vs. norm-attenuating double projection.",
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="pt_rho_transport_mean",
            primary_evidence_metric="pt_rho_transport_mean",
            expected_mechanistic_signature="pt_rho_transport_mean < 1.0 under double projection vs. 1.0 under parallel transport.",
            model_overrides={"use_parallel_transport": False},
        ),
    ]

    group_b = [
        AblationSpec(
            variant_id="B1_no_global_dynamics",
            display_name="Static Relation R^0 + Uniform Lag Kernel 1/H",
            contribution_group="C2: Relation Dynamics",
            research_hypothesis="Jointly disabling RATK relation evolution, fusion, object memory, and adaptive lag kernels degrades temporal modeling.",
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="kernel_uniform_tv_mean",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="kernel_uniform_tv_mean = 0 and rel_state_drift_deg_mean = 0.",
            model_overrides={"use_ratk": False},
        ),
        AblationSpec(
            variant_id="B1a_static_rel_adaptive_kernel",
            display_name="Static Relation R^0 + Adaptive Lag Kernel K_r(tau|t)",
            contribution_group="C2: Relation Dynamics",
            research_hypothesis="Freezes downstream relation states at R^0 while keeping adaptive lag weights K_r(tau|t).",
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="rel_state_drift_deg_mean",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="rel_state_drift_deg_mean = 0 deg while kernel_uniform_tv_mean > 0.",
            model_overrides={"use_ratk": True, "use_dynamic_rel_state": False, "use_adaptive_lag_kernel": True},
        ),
        AblationSpec(
            variant_id="B1b_dynamic_rel_uniform_kernel",
            display_name="Dynamic Relation R(t) + Uniform Lag Kernel 1/H",
            contribution_group="C2: Relation Dynamics",
            research_hypothesis="Preserves dynamic relation evolution R(t) while replacing K_r(tau|t) with uniform 1/H.",
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="kernel_uniform_tv_mean",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="rel_state_drift_deg_mean > 0 deg while lag kernel is uniform 1/H.",
            model_overrides={"use_ratk": True, "use_dynamic_rel_state": True, "use_adaptive_lag_kernel": False},
        ),
    ]

    group_c = [
        AblationSpec(
            variant_id="C1_without_same",
            display_name="w/o Same History Channel",
            contribution_group="C3: Historical Context",
            research_hypothesis="Removing Same tests target-bound repeat history while retaining query-level pair activity T_q.",
            target_regimes=("repeat_in_window", "all"),
            manipulation_check_metric="history_norm_mean",
            primary_evidence_metric="repeat_in_window_mrr",
            expected_mechanistic_signature="Tests repeat_in_window sensitivity to Same embeddings.",
            model_overrides={"inductive_kwargs": {"use_same_channel": False}},
        ),
        AblationSpec(
            variant_id="C2_without_cross",
            display_name="w/o Cross-Relation Channel",
            contribution_group="C3: Historical Context",
            research_hypothesis="Removing Cross tests transfer from other directed relations of the same subject.",
            target_regimes=("cross_relation", "all"),
            manipulation_check_metric="history_norm_mean",
            primary_evidence_metric="cross_relation_mrr",
            expected_mechanistic_signature="Tests cross_relation sensitivity to Cross embeddings.",
            model_overrides={"inductive_kwargs": {"use_cross_channel": False}},
        ),
        AblationSpec(
            variant_id="C3_without_peer",
            display_name="w/o Peer Bridge Channel",
            contribution_group="C3: Historical Context",
            research_hypothesis="Removing Peer tests 3-hop collaborative paths through shared historical objects.",
            target_regimes=("new_tail", "unseen_pair (seen_subject)"),
            manipulation_check_metric="history_norm_mean",
            primary_evidence_metric="new_tail_mrr",
            expected_mechanistic_signature="Tests new_tail sensitivity to Peer embeddings.",
            model_overrides={"inductive_kwargs": {"use_peer_bridge": False}},
        ),
        AblationSpec(
            variant_id="C4_no_inductive_composer",
            display_name="w/o Inductive Composer (No History, Timing, or Object Memory)",
            contribution_group="C3: Historical Context",
            research_hypothesis="Disables Same/Cross/Peer, temporal channel T_q, and leave-subject-out object memory conditioning.",
            target_regimes=("all", "repeat_in_window", "new_tail", "unseen_pair"),
            manipulation_check_metric="history_norm_mean",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="history_norm_mean = 0 and temporal_norm_mean = 0.",
            model_overrides={"use_inductive_repr": False},
        ),
    ]

    group_d = [
        AblationSpec(
            variant_id="D1_single_centroid_decoder",
            display_name="Single-Centroid Decoder (w/o Unblurred Multi-Pole vMF)",
            contribution_group="D: Multi-Pole vMF Decoder",
            research_hypothesis="Exact unblurred multi-evidence vMF mixtures eliminate centroid blurring.",
            target_regimes=("repeat_in_window", "cross_relation", "all"),
            manipulation_check_metric="mrr",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="Collapses multi-target unified poles into a single pooled centroid.",
            model_overrides={"use_multi_pole_vmf": False},
        ),
        AblationSpec(
            variant_id="D2_wo_survival_and_antirepeat",
            display_name="w/o Survival Prior alpha^(0) & Persistence Anti-Repeat",
            contribution_group="D: Multi-Pole vMF Decoder",
            research_hypothesis="Competitive survival priors and turnover-driven anti-repeat repulsion sharpen target transitions.",
            target_regimes=("repeat_in_window", "new_tail", "all"),
            manipulation_check_metric="mrr",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="Removes unified pole survival log-priors and continuous base anti-repeat repulsion.",
            model_overrides={"use_survival_and_anti_repeat": False},
        ),
    ]

    group_e = [
        AblationSpec(
            variant_id="E1_local_horizon_L1",
            display_name="Local Entity Evolution Horizon L = 1 (vs. L = 2)",
            contribution_group="E: Horizon Sensitivity",
            research_hypothesis="Multi-step local spherical RGCN evolution (L = 2) captures discontinuous subject transitions beyond L = 1.",
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="mrr",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="Shallower local structural integration prior to RATK and history encoding.",
            dataset_overrides={"history_len": 1},
        ),
        AblationSpec(
            variant_id="E2_global_horizon_K4",
            display_name="Global Dynamics & History Horizon K = 4 (vs. K = 16)",
            contribution_group="E: Horizon Sensitivity",
            research_hypothesis="Shorter global window K = 4 restricts Fourier periods and historical context coverage.",
            target_regimes=("repeat_in_window", "new_tail", "all"),
            manipulation_check_metric="mrr",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="Evaluated on canonical K_ref = 16 regime splits.",
            dataset_overrides={"max_global_len": 4},
        ),
        AblationSpec(
            variant_id="E3_global_horizon_K8",
            display_name="Global Dynamics & History Horizon K = 8 (vs. K = 16)",
            contribution_group="E: Horizon Sensitivity",
            research_hypothesis="Extending global window from K = 8 to K = 16 captures medium-lag dynamics and bridges.",
            target_regimes=("repeat_in_window", "new_tail", "all"),
            manipulation_check_metric="mrr",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="Intermediate context horizon between K = 4 and K = 16.",
            dataset_overrides={"max_global_len": 8},
        ),
    ]

    paper_4group = [
        ref,
        # Group A — Spherical Manifold Geometry (C1a)
        AblationSpec(
            variant_id="A1_wo_spherical_manifold",
            display_name="w/o Spherical Manifold (Ambient R^d)",
            contribution_group="A: Spherical Geometry",
            research_hypothesis="Unconstrained ambient R^d allows entity norm drift that confounds spherical scoring.",
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="max_candidate_norm_sd_err",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="max_candidate_norm_sd_err > 0.",
            model_overrides={"spherical_manifold": False, "euclidean_l2_norm": False},
        ),
        AblationSpec(
            variant_id="A2_euclidean_l2_norm",
            display_name="Euclidean + Stepwise L2 Norm (w/o Tangent & Eq. Proj.)",
            contribution_group="A: Spherical Geometry",
            research_hypothesis="Riemannian tangent projection and relation equatorial framing outperform raw L2 normalization.",
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="max_candidate_norm_sd_err",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="States remain on S_d without equatorial framing or parallel transport.",
            model_overrides={"spherical_manifold": False, "euclidean_l2_norm": True},
        ),
        AblationSpec(
            variant_id="A3_wo_parallel_transport",
            display_name="w/o Levi-Civita Parallel Transport (Double Projection)",
            contribution_group="A: Spherical Geometry",
            research_hypothesis="Isometric parallel transport prevents norm attenuation across curved geodesic steps.",
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="pt_rho_transport_mean",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="pt_rho_transport_mean < 1.0 under double projection.",
            model_overrides={"use_parallel_transport": False},
        ),
        AblationSpec(
            variant_id="A4_wo_identity_anchor",
            display_name="w/o Spherical Identity Anchor Gate E^0",
            contribution_group="A: Spherical Geometry",
            research_hypothesis="Anchoring evolved states back to E^0 prevents high-degree entities from collapsing together.",
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="mrr",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="Unanchored local + RATK drift blurs point identity on S_d.",
            model_overrides={"use_identity_anchor": False},
        ),
        # Group B — RATK Relation Dynamics & Leave-Subject-Out Object Memory (C1b)
        AblationSpec(
            variant_id="B1_wo_dynamic_rel_state",
            display_name="w/o Dynamic Relation State R(t) (Static R^0)",
            contribution_group="B: RATK & Object Memory",
            research_hypothesis="Evolving relation states R_r(t) capture temporal relational shifts beyond static R^0.",
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="rel_state_drift_deg_mean",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="rel_state_drift_deg_mean = 0 deg.",
            model_overrides={"use_ratk": True, "use_dynamic_rel_state": False, "use_adaptive_lag_kernel": True},
        ),
        AblationSpec(
            variant_id="B2_wo_adaptive_lag_kernel",
            display_name="w/o Adaptive Lag Kernel K_r(tau|t) (Uniform 1/H)",
            contribution_group="B: RATK & Object Memory",
            research_hypothesis="Relation-specific adaptive lag kernels outperform uniform window weighting.",
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="kernel_uniform_tv_mean",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="kernel_uniform_tv_mean = 0.",
            model_overrides={"use_ratk": True, "use_dynamic_rel_state": True, "use_adaptive_lag_kernel": False},
        ),
        AblationSpec(
            variant_id="B3_wo_burst_periodic_ops",
            display_name="w/o Burst & Periodic RATK Operators (Short+Long Only)",
            contribution_group="B: RATK & Object Memory",
            research_hypothesis="Burst innovation and Fourier periodic operators capture non-monotonic relational rhythms.",
            target_regimes=("all", "repeat_in_window", "unseen_pair"),
            manipulation_check_metric="rel_state_drift_deg_mean",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="Disables Burst and Periodic tangent displacements in RATK.",
            model_overrides={"ratk_components": ("Short", "Long")},
        ),
        AblationSpec(
            variant_id="B4_wo_object_memory",
            display_name="w/o Leave-Subject-Out Object Memory B_{-s,r}",
            contribution_group="B: RATK & Object Memory",
            research_hypothesis="Mass-normalized leave-subject-out object memory guides discontinuous and cold subjects.",
            target_regimes=("unseen_pair", "new_tail", "all"),
            manipulation_check_metric="mrr",
            primary_evidence_metric="unseen_pair_mrr",
            expected_mechanistic_signature="Query relation R_q^obj equals unconditioned R_r(t).",
            model_overrides={"use_object_memory": False},
        ),
        # Group C — Dual-Sphere (E*, Phi) & Causal Historical Channels (C2)
        AblationSpec(
            variant_id="C1_wo_role_spectrum_phi",
            display_name="w/o Orthogonal Role-Spectrum Sphere Phi (Single-Sphere)",
            contribution_group="C: Dual-Sphere & Channels",
            research_hypothesis="Decoupling role spectrum Phi from point identity E* prevents role-clustering interference.",
            target_regimes=("new_tail", "unseen_pair", "all"),
            manipulation_check_metric="inductive_mrr",
            primary_evidence_metric="inductive_mrr",
            expected_mechanistic_signature="Collapses dual-sphere scoring onto single point manifold E*.",
            model_overrides={"inductive_kwargs": {"use_role_spectrum": False}},
        ),
        AblationSpec(
            variant_id="C2_wo_cross_and_peer_inductive",
            display_name="w/o Cross & Peer/2-Hop Inductive Channels (Same Only)",
            contribution_group="C: Dual-Sphere & Channels",
            research_hypothesis="Cross-relation transfer and collaborative peer/2-hop bridges drive non-repeat reasoning.",
            target_regimes=("cross_relation", "new_tail", "unseen_pair"),
            manipulation_check_metric="history_norm_mean",
            primary_evidence_metric="inductive_mrr",
            expected_mechanistic_signature="Disables Cross and Peer/2-hop inductive context channels.",
            model_overrides={"inductive_kwargs": {"use_cross_channel": False, "use_peer_bridge": False}},
        ),
        AblationSpec(
            variant_id="C3_wo_causal_prefix_stream",
            display_name="w/o Causal Prefix Stream (< t - K Out-of-Window Memory)",
            contribution_group="C: Dual-Sphere & Channels",
            research_hypothesis="Strictly causal prefix retrieval recovers long-range repeats and cross partners beyond K=16.",
            target_regimes=("repeat_out_window", "cross_relation", "all"),
            manipulation_check_metric="mrr",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="Restricts Same, Cross, and Role-Spectrum strictly to the K=16 window.",
            model_overrides={"inductive_kwargs": {"use_causal_prefix": False}},
        ),
        # Group D — Unblurred Multi-Pole vMF Mixture Decoder (C3)
        AblationSpec(
            variant_id="D1_single_centroid_decoder",
            display_name="Single-Centroid Decoder (w/o Unblurred Multi-Pole vMF)",
            contribution_group="D: Multi-Pole vMF Decoder",
            research_hypothesis="Exact unblurred M-pole Same, M_c-pole Cross, and M_p-sector Peer vMF mixtures eliminate centroid blurring.",
            target_regimes=("repeat_in_window", "cross_relation", "all"),
            manipulation_check_metric="mrr",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="Collapses multi-target Same/Cross/Peer poles into single pooled centroids.",
            model_overrides={"use_multi_pole_vmf": False},
        ),
        AblationSpec(
            variant_id="D2_wo_survival_and_antirepeat",
            display_name="w/o Survival Prior alpha^(0) & Persistence Anti-Repeat",
            contribution_group="D: Multi-Pole vMF Decoder",
            research_hypothesis="Competitive survival priors and turnover-driven anti-repeat repulsion sharpen target transitions.",
            target_regimes=("repeat_in_window", "new_tail", "all"),
            manipulation_check_metric="mrr",
            primary_evidence_metric="mrr",
            expected_mechanistic_signature="Removes within-Same survival log-priors and inductive anti-repeat repulsion.",
            model_overrides={"use_survival_and_anti_repeat": False},
        ),
    ]

    key = preset.strip().lower()
    presets = {
        "full": [ref, *group_a, *group_b, *group_c, *group_d, *group_e],
        "core": [ref, *group_a, *group_b, *group_c, *group_d],
        "paper": paper_4group,
        "geometry": [ref, *group_a],
        "dynamics": [ref, *group_b],
        "channels": [ref, *group_c],
        "decoder": [ref, *group_d],
        "horizons": [ref, *group_e],
    }
    if key not in presets:
        raise ValueError(f"Unknown ablation preset '{preset}'. Available: {sorted(presets.keys())}.")
    return presets[key]


def holm_bonferroni_correction(p_values: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni FWER adjustment across tested hypotheses, preserving NaNs."""
    valid = [(k, float(p)) for k, p in p_values.items() if p is not None and math.isfinite(float(p))]
    adjusted: dict[str, float] = {k: float("nan") for k in p_values}
    m = len(valid)
    if m == 0:
        return adjusted
    valid_sorted = sorted(valid, key=lambda item: item[1])
    running_max = 0.0
    for rank_idx, (k, p_raw) in enumerate(valid_sorted):
        mult = float(m - rank_idx)
        p_adj = min(1.0, p_raw * mult)
        running_max = max(running_max, p_adj)
        adjusted[k] = running_max
    return adjusted


def paired_bootstrap_test(
    rr_variant: np.ndarray,
    rr_reference: np.ndarray,
    *,
    cluster_ids: Optional[np.ndarray] = None,
    num_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Exact same-population paired comparison supporting query-level and timestamp block-clustered bootstrap."""
    v = np.asarray(rr_variant, dtype=np.float64).reshape(-1)
    r = np.asarray(rr_reference, dtype=np.float64).reshape(-1)
    if v.shape != r.shape:
        raise ValueError(f"Paired population size mismatch: variant={v.shape} vs reference={r.shape}.")
    n = int(v.size)
    if n == 0:
        return {
            "count": 0,
            "num_clusters": 0,
            "mean_variant": float("nan"),
            "mean_reference": float("nan"),
            "delta": float("nan"),
            "se_query": float("nan"),
            "se_cluster": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "p_value_query": float("nan"),
            "p_value_cluster": float("nan"),
            "p_value": float("nan"),
            "improved_share": float("nan"),
            "degraded_share": float("nan"),
        }

    diff = v - r
    delta = float(np.mean(diff))
    mean_v = float(np.mean(v))
    mean_r = float(np.mean(r))
    improved = float(np.mean(diff > 1e-12))
    degraded = float(np.mean(diff < -1e-12))

    cluster_sums: Optional[np.ndarray] = None
    cluster_counts: Optional[np.ndarray] = None
    g_clusters = n
    if cluster_ids is not None:
        c_arr = np.asarray(cluster_ids).reshape(-1)
        if c_arr.shape != v.shape:
            raise ValueError("cluster_ids must have the same shape as rr_variant.")
        uniq_clusters, inv = np.unique(c_arr, return_inverse=True)
        g_clusters = int(uniq_clusters.size)
        cluster_sums = np.bincount(inv, weights=diff, minlength=g_clusters).astype(np.float64)
        cluster_counts = np.bincount(inv, minlength=g_clusters).astype(np.float64)

    if n == 1 or float(np.max(np.abs(diff))) <= 1e-15:
        p_triv = 1.0 if abs(delta) <= 1e-15 else float("nan")
        return {
            "count": n,
            "num_clusters": g_clusters,
            "mean_variant": mean_v,
            "mean_reference": mean_r,
            "delta": delta,
            "se_query": 0.0 if n > 1 else float("nan"),
            "se_cluster": 0.0 if g_clusters > 1 else float("nan"),
            "ci95_low": delta,
            "ci95_high": delta,
            "p_value_query": p_triv,
            "p_value_cluster": p_triv,
            "p_value": p_triv,
            "improved_share": improved,
            "degraded_share": degraded,
        }

    se_query = float(np.std(diff, ddof=1) / math.sqrt(float(n)))
    rng = np.random.default_rng(int(seed))
    n_boot = max(200, int(num_bootstrap))

    boot_q_parts = []
    chunk_q = max(1, min(256, int(2_000_000 // max(n, 1))))
    pos = 0
    while pos < n_boot:
        ed = min(n_boot, pos + chunk_q)
        idx = rng.integers(0, n, size=(ed - pos, n))
        boot_q_parts.append(np.mean(diff[idx], axis=1))
        pos = ed
    boot_q = np.concatenate(boot_q_parts)
    p_query = float((1 + np.sum(np.abs(boot_q - delta) >= abs(delta))) / float(n_boot + 1))

    if cluster_sums is not None and cluster_counts is not None and g_clusters >= 4:
        resid_c = cluster_sums - cluster_counts * delta
        se_cluster = float(
            math.sqrt((g_clusters / max(g_clusters - 1.0, 1.0)) * float(np.sum(resid_c ** 2))) / float(n)
        )
        boot_c_parts = []
        chunk_c = max(1, min(512, int(2_000_000 // max(g_clusters, 1))))
        pos = 0
        while pos < n_boot:
            ed = min(n_boot, pos + chunk_c)
            c_idx = rng.integers(0, g_clusters, size=(ed - pos, g_clusters))
            num_star = np.sum(cluster_sums[c_idx], axis=1)
            den_star = np.maximum(np.sum(cluster_counts[c_idx], axis=1), 1.0)
            boot_c_parts.append(num_star / den_star)
            pos = ed
        boot_c = np.concatenate(boot_c_parts)
        ci_low, ci_high = np.quantile(boot_c, [0.025, 0.975]).tolist()
        p_cluster = float((1 + np.sum(np.abs(boot_c - delta) >= abs(delta))) / float(n_boot + 1))
        p_primary = p_cluster
    else:
        se_cluster = float("nan")
        ci_low, ci_high = np.quantile(boot_q, [0.025, 0.975]).tolist()
        p_cluster = float("nan")
        p_primary = p_query

    return {
        "count": n,
        "num_clusters": g_clusters,
        "mean_variant": mean_v,
        "mean_reference": mean_r,
        "delta": delta,
        "se_query": se_query,
        "se_cluster": se_cluster,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value_query": p_query,
        "p_value_cluster": p_cluster,
        "p_value": p_primary,
        "improved_share": improved,
        "degraded_share": degraded,
    }


class AblationMechanismCollector:
    """Native forward-trace evaluator collecting per-query ranks, cold/untrained tags, and geometry/dynamics metrics."""

    REGIME_ORDER = HistoricalRegimeEvaluator.REGIME_ORDER

    def __init__(
        self,
        dataset: Any,
        reference_regime_evaluator: Optional[HistoricalRegimeEvaluator] = None,
        reference_window_len: Optional[int] = None,
    ):
        self.dataset = dataset
        self.regime_evaluator = (
            reference_regime_evaluator
            if reference_regime_evaluator is not None
            else HistoricalRegimeEvaluator(dataset)
        )
        self.reference_window_len = reference_window_len
        trained_ents: set[int] = set()
        for s, _r, o, _t in as_quad_tuples(getattr(dataset, "train_quads", [])):
            trained_ents.add(int(s))
            trained_ents.add(int(o))
        self.trained_entities = trained_ents

    @torch.no_grad()
    def evaluate_variant(
        self,
        trainer: Trainer,
        data_loader: Any,
        ent_answers: dict,
        rel_answers: Optional[dict] = None,
        *,
        max_batches: Optional[int] = None,
        zero_norm_eps: float = 1e-12,
        show_progress: bool = False,
    ) -> dict[str, Any]:
        model = trainer.model
        was_training = bool(model.training)

        rgcn_modules: list[tuple[str, Any]] = []
        evo = getattr(model, "evolution", None)
        blocks = getattr(evo, "evolution_blocks", None) if evo is not None else None
        local_ext = getattr(blocks, "local_extractor", None) if blocks is not None else None
        for lname in ("rgcn", "rgcn1"):
            mod = getattr(local_ext, lname, None) if local_ext is not None else None
            if mod is not None and hasattr(mod, "capture_transport_trace"):
                rgcn_modules.append((lname, mod))
        prev_trace_flags = {id(m): bool(m.capture_transport_trace) for _, m in rgcn_modules}

        total_msg_instances = 0
        valid_eq_instances = 0
        excluded_zero_msg = 0
        sum_sq_lat_pre = 0.0
        sum_sq_lat_post = 0.0
        max_eq_abs_cos_post = 0.0
        pt_valid_instances = 0
        pt_near_antipodal_instances = 0
        max_pt_dst_abs_cos = 0.0
        max_pt_isometry_rel_err = 0.0
        sum_rho_transport = 0.0
        min_rho_transport = 1.0

        def _make_rgcn_hook():
            def _hook(module: Any, _inputs: Any, _output: Any) -> None:
                nonlocal total_msg_instances, valid_eq_instances, excluded_zero_msg
                nonlocal sum_sq_lat_pre, sum_sq_lat_post, max_eq_abs_cos_post
                nonlocal pt_valid_instances, pt_near_antipodal_instances
                nonlocal max_pt_dst_abs_cos, max_pt_isometry_rel_err
                nonlocal sum_rho_transport, min_rho_transport

                tr = getattr(module, "last_transport_trace", None)
                if tr is None:
                    return
                z_pre = tr["x_src_pre_transport"].to(torch.float64)
                m_eq = tr["msg_post_transport"].to(torch.float64)
                u_pole = tr["u_pole"].to(torch.float64)
                etype = tr["edge_type"]
                n_e = int(z_pre.size(0))
                total_msg_instances = total_msg_instances + n_e
                if n_e == 0:
                    return

                u_e = u_pole[etype]
                u_norm = u_e.norm(dim=-1)
                z_norm = z_pre.norm(dim=-1)
                m_norm = m_eq.norm(dim=-1)
                valid = (u_norm > zero_norm_eps) & (z_norm > zero_norm_eps) & (m_norm > zero_norm_eps)
                n_v = int(valid.sum().item())
                excluded_zero_msg = excluded_zero_msg + int(n_e - n_v)
                if n_v > 0:
                    cos_pre = ((z_pre[valid] * u_e[valid]).sum(dim=-1) / (z_norm[valid] * u_norm[valid])).clamp(-1.0, 1.0)
                    cos_post = ((m_eq[valid] * u_e[valid]).sum(dim=-1) / (m_norm[valid] * u_norm[valid])).clamp(-1.0, 1.0)
                    lat_pre = torch.rad2deg(torch.asin(cos_pre))
                    lat_post = torch.rad2deg(torch.asin(cos_post))
                    valid_eq_instances = valid_eq_instances + n_v
                    sum_sq_lat_pre = sum_sq_lat_pre + float(lat_pre.square().sum().item())
                    sum_sq_lat_post = sum_sq_lat_post + float(lat_post.square().sum().item())
                    max_eq_abs_cos_post = max(max_eq_abs_cos_post, float(cos_post.abs().max().item()))

                if "msg_parallel_transported" in tr and "x_dst" in tr:
                    m_pt = tr["msg_parallel_transported"].to(torch.float64)
                    x_dst = tr["x_dst"].to(torch.float64)
                    pt_norm = m_pt.norm(dim=-1)
                    xd_norm = x_dst.norm(dim=-1)
                    v_pt = (m_norm > zero_norm_eps) & (pt_norm > zero_norm_eps) & (xd_norm > zero_norm_eps)
                    pt_idx = torch.where(v_pt)[0]
                    if pt_idx.numel():
                        m_pt_v = m_pt[pt_idx]
                        xd_v = x_dst[pt_idx]
                        mn_v = m_norm[pt_idx]
                        ptn_v = pt_norm[pt_idx]
                        xdn_v = xd_norm[pt_idx]
                        cos_dst = ((m_pt_v * xd_v).sum(dim=-1).abs() / (ptn_v * xdn_v)).clamp(0.0, 1.0)
                        iso_err = (ptn_v - mn_v).abs() / mn_v

                        use_pt_mod = (
                            bool(getattr(module, "spherical_manifold", True))
                            and bool(getattr(module, "use_equatorial_projection", True))
                            and bool(getattr(module, "use_parallel_transport", True))
                        )
                        if use_pt_mod:
                            m_eff_tan = m_pt_v
                        else:
                            xd_unit = xd_v / xdn_v.unsqueeze(-1)
                            m_eff_tan = m_pt_v - (m_pt_v * xd_unit).sum(dim=-1, keepdim=True) * xd_unit
                        rho_vec = m_eff_tan.norm(dim=-1) / mn_v
                        sum_rho_transport = sum_rho_transport + float(rho_vec.sum().item())
                        min_rho_transport = min(min_rho_transport, float(rho_vec.min().item()))

                        near_anti = tr.get("pt_near_antipodal")
                        if near_anti is not None:
                            pt_near_antipodal_instances = pt_near_antipodal_instances + int(near_anti[pt_idx].sum().item())
                        pt_valid_instances = pt_valid_instances + pt_idx.numel()
                        max_pt_dst_abs_cos = max(max_pt_dst_abs_cos, float(cos_dst.max().item()))
                        max_pt_isometry_rel_err = max(max_pt_isometry_rel_err, float(iso_err.max().item()))

            return _hook

        expected_batches = len(data_loader) if hasattr(data_loader, "__len__") else None
        raw_expected_q = getattr(self.dataset, "test_quads", None)
        add_inv = bool(trainer.dataset_config.get("add_inverse", True))
        expected_queries = (
            int(len(raw_expected_q) * (2 if add_inv else 1))
            if raw_expected_q is not None and max_batches is None
            else None
        )

        num_seen_batches = 0
        num_processed_batches = 0
        num_skipped_batches = 0
        num_seen_queries = 0
        num_evaluated_queries = 0
        num_skipped_queries = 0
        causality_violations = 0
        max_candidate_norm_sd_err = 0.0
        total_forward_sec = 0.0

        ranks_list: list[np.ndarray] = []
        rel_ranks_list: list[np.ndarray] = []
        query_keys_list: list[np.ndarray] = []
        regimes_ref_list: list[str] = []
        regimes_own_list: list[str] = []
        subj_seen_list: list[bool] = []
        subj_trained_list: list[bool] = []
        nll_sum = 0.0

        kernel_tv_list: list[float] = []
        rel_drift_deg_list: list[float] = []
        history_norm_list: list[np.ndarray] = []
        temporal_norm_list: list[np.ndarray] = []

        hooks = []
        try:
            model.eval()
            for _lname, mod in rgcn_modules:
                mod.capture_transport_trace = True
                hooks.append(mod.register_forward_hook(_make_rgcn_hook()))

            raw_iter = islice(data_loader, max_batches) if max_batches is not None else data_loader
            iterator = (
                tqdm(raw_iter, desc="Ablation Eval", leave=False, file=sys.stdout)
                if show_progress
                else raw_iter
            )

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

                t_val = int(target_quads[0, 3].item())
                for h_times in (history_times, global_history_times):
                    if h_times:
                        for ht in h_times:
                            if float(ht) >= float(t_val):
                                causality_violations = causality_violations + 1

                t0 = time.perf_counter()
                _, rel_score = model(
                    history_graphs=history_graphs,
                    target_quads=target_quads,
                    history_times=history_times,
                    target_time=target_time,
                    global_history=global_history,
                    global_history_times=global_history_times,
                    _return_pair_only=True,
                    _capture_qualitative=True,
                )
                total_forward_sec = total_forward_sec + (time.perf_counter() - t0)
                aux = model.last_auxiliary
                if aux is None or "pair_ent_score" not in aux or "q_to_pair" not in aux:
                    raise RuntimeError("Missing required native pair_ent_score / q_to_pair in auxiliary.")

                num_processed_batches = num_processed_batches + 1
                num_evaluated_queries = num_evaluated_queries + bsz_q

                pair_scores = aux["pair_ent_score"]
                q_to_pair = aux["q_to_pair"]
                ent_scores = pair_scores[q_to_pair]

                targets = target_quads[:, 2].long()
                ent_filter = RankingEvaluator.lookup_entity_answers(target_quads, ent_answers)
                rk = compute_filtered_ranks(ent_scores, targets, ent_filter).detach().cpu().numpy()
                ranks_list.append(rk)

                if rel_score is not None:
                    if rel_answers is not None:
                        rel_targets = target_quads[:, 1].long()
                        rel_filter = RankingEvaluator.lookup_relation_answers(target_quads, rel_answers)
                        rel_rk = compute_filtered_ranks(rel_score, rel_targets, rel_filter).detach().cpu().numpy()
                    else:
                        rel_rk = compute_raw_ranks(rel_score, target_quads[:, 1].long()).detach().cpu().numpy()
                    rel_ranks_list.append(rel_rk)

                ent_rows, ent_cols, _, _ = TrueAnswerMasker.cached_snapshot_masks(target_quads, include_relations=False)
                masked = TrueAnswerMasker.exclude(ent_scores.double(), ent_rows, ent_cols)
                q_idx = torch.arange(bsz_q, device=targets.device)
                nll_q = -(masked[q_idx, targets] - torch.logsumexp(masked, dim=-1))
                nll_sum = nll_sum + float(nll_q.sum().item())

                ent_state = aux.get("_qual_ent_state")
                rel_state_q = aux.get("_qual_rel_state")
                if ent_state is not None:
                    d_f = float(ent_state.size(-1))
                    norm_sd = ent_state.to(torch.float64).norm(dim=-1) / math.sqrt(d_f)
                    max_candidate_norm_sd_err = max(
                        max_candidate_norm_sd_err, float((norm_sd - 1.0).abs().max().item())
                    )

                if rel_state_q is not None and "base_rel_state" in aux:
                    raw_r_base = aux["base_rel_state"].detach().to(torch.float64)
                    r_cur = rel_state_q.to(torch.float64)
                    n_b0 = raw_r_base.norm(dim=-1).clamp_min(1e-12)
                    n_rc = r_cur.norm(dim=-1).clamp_min(1e-12)
                    cos_r = ((raw_r_base * r_cur).sum(dim=-1) / (n_b0 * n_rc)).clamp(-1.0, 1.0)
                    rel_drift_deg_list.append(float(torch.rad2deg(torch.acos(cos_r)).mean().item()))

                log_k = aux["evidence_log_kernel"]
                if log_k.size(1):
                    valid = torch.isfinite(log_k)
                    counts = valid.sum(1, keepdim=True)
                    reference = valid.to(log_k.dtype) / counts.clamp_min(1)
                    tv = (log_k.exp() - reference).abs().sum(1).mean() / 2
                    value = tv.masked_fill((counts == 0).any(), float("nan")).item()
                    if not math.isfinite(value):
                        raise ValueError("Invalid RATK lag distribution")
                    kernel_tv_list.append(value)

                q2p_cpu = q_to_pair.detach().cpu().numpy()
                if "_qual_history" in aux:
                    history_norm_list.append(aux["_qual_history"].to(torch.float64).norm(dim=-1).cpu().numpy()[q2p_cpu])
                if "_qual_temporal" in aux:
                    temporal_norm_list.append(aux["_qual_temporal"].to(torch.float64).norm(dim=-1).cpu().numpy()[q2p_cpu])

                q_cpu = target_quads[:, :4].detach().cpu().numpy().astype(np.int64)
                query_keys_list.append(q_cpu)

                times_own = global_history_times if global_history_times else history_times
                win_start_own = int(min(times_own)) if times_own else t_val
                if self.reference_window_len is not None:
                    dt_int = int(round(float(trainer.dataset_config.get("time_interval", 1.0))))
                    win_start_ref = t_val - int(self.reference_window_len) * max(dt_int, 1)
                else:
                    win_start_ref = win_start_own

                trained_set = self.trained_entities
                for s_i, r_i, o_i, t_i in q_cpu.tolist():
                    s_int = int(s_i)
                    info_own = self.regime_evaluator.classify_query(s_int, int(r_i), int(o_i), int(t_i), win_start_own)
                    info_ref = self.regime_evaluator.classify_query(s_int, int(r_i), int(o_i), int(t_i), win_start_ref)
                    regimes_own_list.append(info_own["regime"])
                    regimes_ref_list.append(info_ref["regime"])
                    subj_seen_list.append(bool(info_ref["subject_seen"]))
                    subj_trained_list.append(s_int in trained_set)
        finally:
            for h in hooks:
                h.remove()
            for _lname, mod in rgcn_modules:
                mod.capture_transport_trace = prev_trace_flags[id(mod)]
                mod.last_transport_trace = None
            model.train(was_training)

        ranks = np.concatenate(ranks_list) if ranks_list else np.empty(0, dtype=np.float64)
        rel_ranks = np.concatenate(rel_ranks_list) if rel_ranks_list else np.empty(0, dtype=np.float64)
        query_keys = np.concatenate(query_keys_list, axis=0) if query_keys_list else np.empty((0, 4), dtype=np.int64)
        regimes_ref = np.asarray(regimes_ref_list, dtype=object)
        regimes_own = np.asarray(regimes_own_list, dtype=object)
        subj_seen = np.asarray(subj_seen_list, dtype=bool)
        subj_trained = np.asarray(subj_trained_list, dtype=bool)

        is_partial = (max_batches is not None) or (
            expected_batches is not None and num_processed_batches < expected_batches
        )
        if expected_queries is not None and expected_queries > 0:
            coverage = float(num_evaluated_queries) / float(expected_queries)
        elif expected_batches is not None and expected_batches > 0:
            coverage = float(num_processed_batches) / float(expected_batches)
        else:
            coverage = 1.0 if not is_partial else float("nan")

        full_split_verified = (
            (not is_partial)
            and (num_skipped_queries == 0)
            and (expected_queries is None or num_evaluated_queries == expected_queries)
        )

        rr = 1.0 / ranks if ranks.size > 0 else np.empty(0, dtype=np.float64)
        rr_rel = 1.0 / rel_ranks if rel_ranks.size > 0 else np.empty(0, dtype=np.float64)

        def _subset_summary(mask: np.ndarray) -> dict[str, float]:
            cnt = int(np.sum(mask))
            if cnt == 0:
                return {
                    "count": 0,
                    "share": 0.0,
                    "mrr": float("nan"),
                    "mrr_se": float("nan"),
                    "hits@1": float("nan"),
                    "hits@3": float("nan"),
                    "hits@10": float("nan"),
                }
            rk_sub = ranks[mask]
            rr_sub = rr[mask]
            se = float(np.std(rr_sub, ddof=1) / math.sqrt(float(cnt))) if cnt > 1 else 0.0
            return {
                "count": cnt,
                "share": float(cnt) / float(max(num_evaluated_queries, 1)),
                "mrr": float(np.mean(rr_sub)),
                "mrr_se": se,
                "hits@1": float(np.mean(rk_sub <= 1.0)),
                "hits@3": float(np.mean(rk_sub <= 3.0)),
                "hits@10": float(np.mean(rk_sub <= 10.0)),
            }

        by_regime_ref: dict[str, dict[str, float]] = {}
        by_regime_own: dict[str, dict[str, float]] = {}
        active_mrrs: list[float] = []
        for reg in self.REGIME_ORDER:
            s_ref = _subset_summary(regimes_ref == reg)
            by_regime_ref[reg] = s_ref
            by_regime_own[reg] = _subset_summary(regimes_own == reg)
            if s_ref["count"] > 0:
                active_mrrs.append(s_ref["mrr"])

        is_repeat_ref = np.isin(regimes_ref, ["repeat_in_window", "repeat_out_window"])
        unseen_mask = regimes_ref == "unseen_pair"
        groups_ref = {
            "all": _subset_summary(np.ones(num_evaluated_queries, dtype=bool)),
            "repeat_all": _subset_summary(is_repeat_ref),
            "inductive_all (non-repeat)": _subset_summary(~is_repeat_ref),
            "unseen_pair (seen_subject)": _subset_summary(unseen_mask & subj_seen),
            "unseen_pair (cold_subject)": _subset_summary(unseen_mask & (~subj_seen)),
            "unseen_pair (trained_subject)": _subset_summary(unseen_mask & subj_trained),
            "unseen_pair (untrained_subject)": _subset_summary(unseen_mask & (~subj_trained)),
            "all_untrained_subject": _subset_summary(~subj_trained),
        }

        eq_rms_pre = math.sqrt(sum_sq_lat_pre / valid_eq_instances) if valid_eq_instances > 0 else float("nan")
        eq_rms_post = math.sqrt(sum_sq_lat_post / valid_eq_instances) if valid_eq_instances > 0 else float("nan")
        rho_mean = (sum_rho_transport / float(pt_valid_instances)) if pt_valid_instances > 0 else float("nan")
        rho_min = min_rho_transport if pt_valid_instances > 0 else float("nan")
        hist_arr = np.concatenate(history_norm_list) if history_norm_list else np.empty(0, dtype=np.float64)
        temp_arr = np.concatenate(temporal_norm_list) if temporal_norm_list else np.empty(0, dtype=np.float64)

        mechanistic_evidence = {
            "mrr": groups_ref["all"]["mrr"],
            "hits@1": groups_ref["all"]["hits@1"],
            "hits@3": groups_ref["all"]["hits@3"],
            "hits@10": groups_ref["all"]["hits@10"],
            "repeat_in_window_mrr": by_regime_ref["repeat_in_window"]["mrr"],
            "inductive_mrr": groups_ref["inductive_all (non-repeat)"]["mrr"],
            "cross_relation_mrr": by_regime_ref["cross_relation"]["mrr"],
            "new_tail_mrr": by_regime_ref["new_tail"]["mrr"],
            "unseen_pair_mrr": by_regime_ref["unseen_pair"]["mrr"],
            "cold_subject_mrr": groups_ref["unseen_pair (cold_subject)"]["mrr"],
            "untrained_subject_mrr": groups_ref["unseen_pair (untrained_subject)"]["mrr"],
            "macro_mrr": float(np.mean(active_mrrs)) if active_mrrs else float("nan"),
            "active_regimes_count": len(active_mrrs),
            "rel_filter_mrr": float(np.mean(rr_rel)) if rr_rel.size > 0 else float("nan"),
            "entity_nll": nll_sum / float(max(num_evaluated_queries, 1)),
            "max_candidate_norm_sd_err": max_candidate_norm_sd_err,
            "eq_rms_lat_pre_deg": eq_rms_pre,
            "eq_rms_lat_post_deg": eq_rms_post,
            "eq_max_abs_cos_post": max_eq_abs_cos_post if valid_eq_instances > 0 else float("nan"),
            "eq_valid_msg_instances": valid_eq_instances,
            "eq_excluded_zero_msg_instances": excluded_zero_msg,
            "pt_rho_transport_mean": rho_mean,
            "pt_rho_transport_min": rho_min,
            "pt_max_dst_abs_cos": max_pt_dst_abs_cos if pt_valid_instances > 0 else float("nan"),
            "pt_max_isometry_rel_err": max_pt_isometry_rel_err if pt_valid_instances > 0 else float("nan"),
            "pt_near_antipodal_instances": pt_near_antipodal_instances,
            "pt_valid_msg_instances": pt_valid_instances,
            "rel_state_drift_deg_mean": float(np.mean(rel_drift_deg_list)) if rel_drift_deg_list else 0.0,
            "kernel_uniform_tv_mean": float(np.mean(kernel_tv_list)) if kernel_tv_list else float("nan"),
            "history_norm_mean": float(np.mean(hist_arr)) if hist_arr.size > 0 else float("nan"),
            "temporal_norm_mean": float(np.mean(temp_arr)) if temp_arr.size > 0 else float("nan"),
            "eval_decode_ms_per_batch": (1000.0 * total_forward_sec / float(max(num_processed_batches, 1))),
        }

        return {
            "coverage": {
                "expected_batches": expected_batches,
                "seen_batches": num_seen_batches,
                "processed_batches": num_processed_batches,
                "skipped_batches": num_skipped_batches,
                "expected_queries": expected_queries,
                "seen_queries": num_seen_queries,
                "evaluated_queries": num_evaluated_queries,
                "skipped_queries": num_skipped_queries,
                "eval_coverage": coverage,
                "full_test_verified": full_split_verified,
                "temporal_causality_violations": causality_violations,
            },
            "by_regime_reference_window": by_regime_ref,
            "by_regime_own_window": by_regime_own,
            "groups": groups_ref,
            "mechanistic_evidence": mechanistic_evidence,
            "_per_query": {
                "query_keys": query_keys,
                "timestamps": query_keys[:, 3] if query_keys.size > 0 else np.empty(0, dtype=np.int64),
                "rr": rr,
                "rr_rel": rr_rel,
                "regimes_ref": regimes_ref,
                "subj_seen": subj_seen,
                "subj_trained": subj_trained,
            },
        }


class AblationStudyRunner:
    """Multi-seed ceteris paribus ablation runner with shared parameter init & block-clustered bootstrap."""

    def __init__(
        self,
        model_cls: Any,
        dataset_cls: Any,
        base_model_config: dict[str, Any],
        base_train_config: dict[str, Any],
        base_dataset_config: dict[str, Any],
        *,
        save_root: str = "SAVE/ablations",
        seeds: Optional[Sequence[int]] = None,
        seed: Optional[int] = None,
        shared_common_init: bool = True,
    ):
        self.model_cls = model_cls
        self.dataset_cls = dataset_cls
        self.base_model_config = copy.deepcopy(base_model_config)
        self.base_train_config = copy.deepcopy(base_train_config)
        self.base_dataset_config = copy.deepcopy(base_dataset_config)
        self.save_root = str(save_root)
        if seeds is not None:
            self.seeds = tuple(int(s) for s in seeds)
        elif seed is not None:
            self.seeds = (int(seed),)
        else:
            self.seeds = DEFAULT_ABLATION_SEEDS
        if not self.seeds:
            raise ValueError("At least one seed must be provided.")
        self.shared_common_init = bool(shared_common_init)
        self._split_cache: dict[tuple[Any, ...], tuple[Any, Any, Any, dict[str, Any], dict, dict]] = {}

    def _get_splits_and_filters(self, ds_cfg: dict[str, Any]):
        key = (
            ds_cfg.get("dataset"),
            int(ds_cfg.get("history_len", 2)),
            int(ds_cfg.get("max_global_len", 16)),
            int(ds_cfg.get("dilate_len", 1)),
            bool(ds_cfg.get("add_inverse", True)),
        )
        hit = self._split_cache.get(key)
        if hit is not None:
            return hit
        cfg_copy = copy.deepcopy(ds_cfg)
        train_ds, val_ds, test_ds = self.dataset_cls.build_splits_and_update_config(cfg_copy)
        ent_ans, rel_ans = build_filter_answers_from_quads(
            test_ds.train_quads,
            test_ds.valid_quads,
            test_ds.test_quads,
            raw_num_rels=test_ds.raw_num_rels,
            add_inverse=bool(cfg_copy.get("add_inverse", True)),
        )
        bundle = (train_ds, val_ds, test_ds, cfg_copy, ent_ans, rel_ans)
        self._split_cache[key] = bundle
        return bundle

    def run_suite(
        self,
        specs: Optional[Sequence[AblationSpec]] = None,
        *,
        preset: str = "core",
        study_name: Optional[str] = None,
        train_variants: bool = True,
        resume: bool = True,
        max_eval_batches: Optional[int] = None,
        num_bootstrap: int = 2000,
        cons_log: bool = False,
        show_progress: bool = False,
    ) -> dict[str, Any]:
        suite = list(specs) if specs is not None else build_ablation_suite(preset)
        if not suite:
            raise ValueError("Ablation suite must contain at least one AblationSpec.")
        ref_specs = [s for s in suite if s.is_reference]
        if len(ref_specs) != 1:
            raise ValueError("Ablation suite must contain exactly one reference AblationSpec.")
        ref_spec = ref_specs[0]

        ds_name = str(self.base_dataset_config.get("dataset", "dataset"))
        exp_name = study_name or f"{ds_name}_{preset}"
        exp_dir = Path(self.save_root) / exp_name
        exp_dir.mkdir(parents=True, exist_ok=True)

        ref_train_ds, _, ref_test_ds, ref_d_cfg, _, _ = self._get_splits_and_filters(self.base_dataset_config)
        ref_regime_eval = HistoricalRegimeEvaluator(ref_test_ds)
        ref_window_len = int(ref_d_cfg.get("max_global_len", 16))

        active_seeds = list(self.seeds)
        per_seed_runs: dict[str, list[dict[str, Any]]] = {s.variant_id: [] for s in suite}
        per_seed_rr: dict[str, list[np.ndarray]] = {s.variant_id: [] for s in suite}
        param_audit_by_vid: dict[str, dict[str, int]] = {}
        canonical_pq_meta: Optional[dict[str, Any]] = None

        for seed_idx, cur_seed in enumerate(active_seeds):
            set_deterministic_seed(cur_seed)
            ref_init_model = self.model_cls.from_config(
                model_config=copy.deepcopy(self.base_model_config),
                dataset_config=ref_d_cfg,
                num_nodes=ref_train_ds.num_nodes,
                num_rels=ref_train_ds.num_rels,
            )

            for spec in suite:
                m_cfg = _deep_update(self.base_model_config, spec.model_overrides)
                t_cfg = _deep_update(self.base_train_config, spec.train_overrides)
                d_cfg = _deep_update(self.base_dataset_config, spec.dataset_overrides)

                variant_dir = exp_dir / f"seed_{cur_seed}" / spec.variant_id
                t_cfg["save_dir"] = str(variant_dir)

                train_ds, val_ds, test_ds, d_cfg_resolved, ent_ans, rel_ans = self._get_splits_and_filters(d_cfg)
                bs = int(t_cfg.get("batch_size", 1))
                train_loader = train_ds.get_loader(batch_size=bs)
                val_loader = val_ds.get_loader(batch_size=bs) if val_ds is not None else None
                test_loader = test_ds.get_loader(batch_size=bs)

                set_deterministic_seed(cur_seed)
                model = self.model_cls.from_config(
                    model_config=m_cfg,
                    dataset_config=d_cfg_resolved,
                    num_nodes=train_ds.num_nodes,
                    num_rels=train_ds.num_rels,
                )
                shared_copy_stats = (
                    copy_shared_parameters(ref_init_model, model)
                    if self.shared_common_init
                    else {"copied_tensors": 0, "copied_numel": 0}
                )

                logger = Logger(save_dir=str(variant_dir), version="run", cons_log=cons_log)
                try:
                    trainer = Trainer(model, logger, m_cfg, t_cfg, d_cfg_resolved)
                    trainer.save_configs()

                    if seed_idx == 0:
                        sample_train_batch = next(iter(train_loader))
                        p_audit = measure_active_trainable_parameters(trainer, sample_train_batch)
                        p_audit.update(shared_copy_stats)
                        param_audit_by_vid[spec.variant_id] = p_audit

                    best_ckpt = os.path.join(trainer.chkpt_dir, "best.pt")
                    final_ckpt = os.path.join(trainer.chkpt_dir, "final.pt")

                    loaded_existing = False
                    if resume and os.path.exists(best_ckpt):
                        trainer.load_checkpoint(best_ckpt)
                        loaded_existing = True
                    elif resume and os.path.exists(final_ckpt):
                        trainer.load_checkpoint(final_ckpt)
                        loaded_existing = True

                    train_history = {"train": [], "val": []}
                    if train_variants and (not loaded_existing) and int(t_cfg.get("max_epochs", 0)) > 0:
                        set_deterministic_seed(cur_seed)
                        train_history = trainer.fit(train_loader, val_loader)
                        if os.path.exists(best_ckpt):
                            trainer.load_checkpoint(best_ckpt)

                    collector = AblationMechanismCollector(
                        dataset=test_ds,
                        reference_regime_evaluator=ref_regime_eval,
                        reference_window_len=ref_window_len,
                    )
                    eval_out = collector.evaluate_variant(
                        trainer=trainer,
                        data_loader=test_loader,
                        ent_answers=ent_ans,
                        rel_answers=rel_ans,
                        max_batches=max_eval_batches,
                        show_progress=show_progress,
                    )
                finally:
                    logger.close()

                pq = eval_out.pop("_per_query")
                if canonical_pq_meta is None:
                    canonical_pq_meta = {
                        "query_keys": pq["query_keys"],
                        "timestamps": pq["timestamps"],
                        "regimes_ref": pq["regimes_ref"],
                        "subj_seen": pq["subj_seen"],
                        "subj_trained": pq["subj_trained"],
                    }
                elif not np.array_equal(pq["query_keys"], canonical_pq_meta["query_keys"]):
                    raise RuntimeError(
                        f"Same-population query alignment violation at seed={cur_seed}, variant='{spec.variant_id}'!"
                    )

                p_info = param_audit_by_vid[spec.variant_id]
                eval_out["mechanistic_evidence"]["active_trainable_params"] = p_info["active_trainable_params"]
                eval_out["mechanistic_evidence"]["total_trainable_params"] = p_info["total_trainable_params"]

                run_record = {
                    "seed": cur_seed,
                    "variant_id": spec.variant_id,
                    "display_name": spec.display_name,
                    "loaded_existing_checkpoint": loaded_existing,
                    "epochs_ran": len(train_history.get("train", [])),
                    "best_val_loss": float(min(train_history["val"])) if train_history.get("val") else float("nan"),
                    "parameter_audit": p_info,
                    **eval_out,
                }
                try:
                    with open(variant_dir / "eval_metrics.json", "w", encoding="utf-8") as f_ev:
                        json.dump(run_record, f_ev, indent=2)
                except OSError:
                    pass

                per_seed_rr[spec.variant_id].append(pq["rr"])
                per_seed_runs[spec.variant_id].append(run_record)

        assert canonical_pq_meta is not None
        timestamps = canonical_pq_meta["timestamps"]
        ref_regimes = canonical_pq_meta["regimes_ref"]
        ref_subj_seen = canonical_pq_meta["subj_seen"]
        ref_subj_trained = canonical_pq_meta["subj_trained"]
        is_rep = np.isin(ref_regimes, ["repeat_in_window", "repeat_out_window"])
        unseen_m = ref_regimes == "unseen_pair"

        paired_masks: dict[str, np.ndarray] = {
            "all": np.ones(timestamps.size, dtype=bool),
            "repeat_in_window": ref_regimes == "repeat_in_window",
            "repeat_out_window": ref_regimes == "repeat_out_window",
            "cross_relation": ref_regimes == "cross_relation",
            "new_tail": ref_regimes == "new_tail",
            "unseen_pair": unseen_m,
            "inductive_all (non-repeat)": ~is_rep,
            "unseen_pair (seen_subject)": unseen_m & ref_subj_seen,
            "unseen_pair (cold_subject)": unseen_m & (~ref_subj_seen),
            "unseen_pair (trained_subject)": unseen_m & ref_subj_trained,
            "unseen_pair (untrained_subject)": unseen_m & (~ref_subj_trained),
        }

        ref_rr_mean = np.mean(np.stack(per_seed_rr[ref_spec.variant_id], axis=0), axis=0)
        ref_seed_mrrs = np.asarray(
            [float(np.mean(rr)) if rr.size > 0 else float("nan") for rr in per_seed_rr[ref_spec.variant_id]],
            dtype=np.float64,
        )

        variant_results: dict[str, dict[str, Any]] = {}
        raw_p_micro: dict[str, float] = {}
        raw_p_inductive: dict[str, float] = {}

        def _agg_nested_dicts(dicts: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
            mean_d: dict[str, Any] = {}
            sd_d: dict[str, Any] = {}
            for k, v0 in dicts[0].items():
                if isinstance(v0, dict):
                    m_sub, s_sub = _agg_nested_dicts([d[k] for d in dicts])
                    mean_d[k] = m_sub
                    sd_d[k] = s_sub
                elif isinstance(v0, bool):
                    mean_d[k] = bool(all(bool(d[k]) for d in dicts))
                    sd_d[k] = 0.0
                elif isinstance(v0, int) and k in {
                    "count",
                    "active_regimes_count",
                    "eq_valid_msg_instances",
                    "eq_excluded_zero_msg_instances",
                    "pt_valid_msg_instances",
                    "pt_near_antipodal_instances",
                    "active_trainable_params",
                    "total_trainable_params",
                }:
                    mean_d[k] = int(v0)
                    sd_d[k] = 0.0
                elif isinstance(v0, (int, float)):
                    arr = np.asarray([float(d[k]) for d in dicts], dtype=np.float64)
                    if np.all(np.isnan(arr)):
                        mean_d[k] = float("nan")
                        sd_d[k] = float("nan")
                    else:
                        mean_d[k] = float(np.nanmean(arr))
                        sd_d[k] = float(np.nanstd(arr, ddof=1)) if np.sum(~np.isnan(arr)) > 1 else 0.0
                else:
                    mean_d[k] = v0
                    sd_d[k] = None
            return mean_d, sd_d

        for spec in suite:
            vid = spec.variant_id
            runs = per_seed_runs[vid]
            p_info = param_audit_by_vid[vid]

            me_mean, me_sd = _agg_nested_dicts([r["mechanistic_evidence"] for r in runs])
            reg_ref_mean, reg_ref_sd = _agg_nested_dicts([r["by_regime_reference_window"] for r in runs])
            reg_own_mean, _ = _agg_nested_dicts([r["by_regime_own_window"] for r in runs])
            grp_mean, grp_sd = _agg_nested_dicts([r["groups"] for r in runs])

            var_rr_mean = np.mean(np.stack(per_seed_rr[vid], axis=0), axis=0)
            var_seed_mrrs = np.asarray(
                [float(np.mean(rr)) if rr.size > 0 else float("nan") for rr in per_seed_rr[vid]],
                dtype=np.float64,
            )
            seed_paired_deltas = var_seed_mrrs - ref_seed_mrrs
            n_s = int(len(active_seeds))

            paired_stats: dict[str, Any] = {}
            for pop_name, mask in paired_masks.items():
                c_ids = timestamps[mask] if np.any(mask) else None
                paired_stats[pop_name] = paired_bootstrap_test(
                    var_rr_mean[mask],
                    ref_rr_mean[mask],
                    cluster_ids=c_ids,
                    num_bootstrap=num_bootstrap,
                    seed=active_seeds[0],
                )
            paired_stats["across_seeds"] = {
                "num_seeds": n_s,
                "seeds": list(active_seeds),
                "per_seed_mrr": var_seed_mrrs.tolist(),
                "per_seed_paired_delta_micro": seed_paired_deltas.tolist(),
                "mrr_seed_sd": float(np.std(var_seed_mrrs, ddof=1)) if n_s > 1 else 0.0,
                "delta_micro_seed_sd": float(np.std(seed_paired_deltas, ddof=1)) if n_s > 1 else 0.0,
                "delta_micro_seed_se": (
                    float(np.std(seed_paired_deltas, ddof=1) / math.sqrt(float(n_s))) if n_s > 1 else float("nan")
                ),
            }

            if not spec.is_reference:
                raw_p_micro[vid] = paired_stats["all"]["p_value"]
                raw_p_inductive[vid] = paired_stats["inductive_all (non-repeat)"]["p_value"]

            variant_results[vid] = {
                "spec": asdict(spec),
                "num_params": p_info["total_trainable_params"],
                "active_num_params": p_info["active_trainable_params"],
                "inactive_num_params": p_info["inactive_trainable_params"],
                "shared_init_copied_tensors": p_info["copied_tensors"],
                "shared_init_copied_numel": p_info["copied_numel"],
                "num_seeds": n_s,
                "coverage": runs[0]["coverage"],
                "by_regime_reference_window": reg_ref_mean,
                "by_regime_reference_window_seed_sd": reg_ref_sd,
                "by_regime_own_window": reg_own_mean,
                "groups": grp_mean,
                "groups_seed_sd": grp_sd,
                "mechanistic_evidence": me_mean,
                "mechanistic_evidence_seed_sd": me_sd,
                "paired_vs_reference": paired_stats,
                "per_seed_runs": runs,
            }

        adj_p_micro = holm_bonferroni_correction(raw_p_micro)
        adj_p_ind = holm_bonferroni_correction(raw_p_inductive)
        for spec in suite:
            vid = spec.variant_id
            p_vr = variant_results[vid]["paired_vs_reference"]
            p_vr["all"]["p_value_holm"] = 1.0 if spec.is_reference else adj_p_micro.get(vid, float("nan"))
            p_vr["inductive_all (non-repeat)"]["p_value_holm"] = (
                1.0 if spec.is_reference else adj_p_ind.get(vid, float("nan"))
            )

        suite_report = {
            "dataset": ds_name,
            "seeds": list(active_seeds),
            "seed": int(active_seeds[0]),
            "shared_common_init": self.shared_common_init,
            "reference_variant_id": ref_spec.variant_id,
            "variant_order": [s.variant_id for s in suite],
            "variants": variant_results,
        }

        json_path = exp_dir / "ablation_report.json"
        md_path = exp_dir / "ablation_summary.md"
        tex_path = exp_dir / "ablation_table.tex"
        csv_path = exp_dir / "ablation_summary.csv"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(suite_report, f, indent=2)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(format_ablation_markdown(suite_report))
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(format_ablation_latex(suite_report))
        export_ablation_csv(suite_report, str(csv_path))

        suite_report["artifacts"] = {
            "json": str(json_path),
            "markdown": str(md_path),
            "latex": str(tex_path),
            "csv": str(csv_path),
        }
        return suite_report


def _fmt_num(val: float, fmt: str = ".4f", na: str = "N/A") -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return na
    return format(float(val), fmt)


def _sig_marker(p_val: float, is_ref: bool) -> str:
    if is_ref or p_val is None or math.isnan(p_val):
        return ""
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return ""


def format_ablation_markdown(suite_report: dict[str, Any]) -> str:
    """Format multi-seed regime-stratified & mechanistic evidence Markdown report."""
    ref_id = suite_report["reference_variant_id"]
    ref_res = suite_report["variants"][ref_id]
    cov = ref_res["coverage"]
    seeds = suite_report.get("seeds", [suite_report.get("seed", 42)])
    split_tag = (
        f"Full Test Split ({cov['evaluated_queries']:,} queries, 100.0% coverage, 0 causality violations)"
        if cov["full_test_verified"] and cov["temporal_causality_violations"] == 0
        else (
            f"Partial Test Evaluation ({cov['evaluated_queries']:,} queries, "
            f"cov={_fmt_num(cov['eval_coverage'] * 100.0, '.1f')}%, "
            f"causality_violations={cov['temporal_causality_violations']})"
        )
    )

    reg_counts = {
        r: int(ref_res["by_regime_reference_window"][r]["count"])
        for r in HistoricalRegimeEvaluator.REGIME_ORDER
    }
    small_n_notes = [f"`{r}` (n={c})" for r, c in reg_counts.items() if 0 < c < 50]

    lines = [
        f"# RELATE Ceteris Paribus Ablation & Mechanistic Evidence Report — `{suite_report['dataset']}`",
        (
            f"- **Evaluation Scope**: {split_tag} | Seeds (`S={len(seeds)}`): `{seeds}` | "
            f"Shared Common Init: `{suite_report.get('shared_common_init', True)}`"
        ),
        (
            f"- **Canonical Regime Counts**: "
            f"`repeat_in_window`={reg_counts['repeat_in_window']:,}, "
            f"`repeat_out_window`={reg_counts['repeat_out_window']:,}, "
            f"`cross_relation`={reg_counts['cross_relation']:,}, "
            f"`new_tail`={reg_counts['new_tail']:,}, "
            f"`unseen_pair`={reg_counts['unseen_pair']:,}"
        ),
        "",
        "## 1. Multi-Seed & Timestamp Block-Clustered Paired Ranking Comparison",
        (
            "| Variant | Active / Total Params | Micro MRR (±Seed SD) | Block Paired Delta (p_Holm) | "
            "Macro MRR | H@1 | H@10 | Rep-In | Cross-Rel | New-Tail | Unseen |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for vid in suite_report["variant_order"]:
        res = suite_report["variants"][vid]
        sp = res["spec"]
        me = res["mechanistic_evidence"]
        by_r = res["by_regime_reference_window"]
        p_all = res["paired_vs_reference"]["all"]
        seed_info = res["paired_vs_reference"]["across_seeds"]
        is_ref = bool(sp["is_reference"])

        mrr_str = (
            f"{_fmt_num(me['mrr'])} (±{_fmt_num(seed_info['mrr_seed_sd'], '.4f')})"
            if len(seeds) > 1
            else _fmt_num(me["mrr"])
        )
        p_holm = p_all.get("p_value_holm", p_all["p_value"])
        delta_str = (
            "Ref."
            if is_ref
            else f"{_fmt_num(p_all['delta'], '+.4f')}{_sig_marker(p_holm, False)} (p_H={_fmt_num(p_holm, '.3f')})"
        )
        p_cnt_str = f"{res['active_num_params']:,} / {res['num_params']:,}"
        lines.append(
            f"| `{vid}` {sp['display_name']} | {p_cnt_str} | {mrr_str} | {delta_str} | "
            f"{_fmt_num(me['macro_mrr'])} | {_fmt_num(me['hits@1'])} | {_fmt_num(me['hits@10'])} | "
            f"{_fmt_num(by_r['repeat_in_window']['mrr'])} | {_fmt_num(by_r['cross_relation']['mrr'])} | "
            f"{_fmt_num(by_r['new_tail']['mrr'])} | {_fmt_num(by_r['unseen_pair']['mrr'])} |"
        )

    if small_n_notes:
        lines.append("")
        lines.append(
            f"*Note: Small-sample regimes (n < 50): {', '.join(small_n_notes)}; "
            "block-clustered 95% paired bootstrap CIs are reported explicitly.*"
        )

    lines.extend(
        [
            "",
            "## 2. Manipulation Checks & Mechanistic Evidence Ledger",
            "| Variant | Check Metric (Val) | Norm Err | Eq Lat° | rho_trans | Drift° | TV vs uniform | Hist Norm | Temp Norm | ms/b |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for vid in suite_report["variant_order"]:
        res = suite_report["variants"][vid]
        sp = res["spec"]
        me = res["mechanistic_evidence"]
        m_chk = sp["manipulation_check_metric"]
        chk_str = f"`{m_chk}`={_fmt_num(me.get(m_chk, float('nan')), '.3g')}"
        lines.append(
            f"| `{vid}` | {chk_str} | "
            f"{_fmt_num(me['max_candidate_norm_sd_err'], '.2e')} | "
            f"{_fmt_num(me['eq_rms_lat_post_deg'], '.2e')} | "
            f"{_fmt_num(me['pt_rho_transport_mean'], '.4f')} | "
            f"{_fmt_num(me['rel_state_drift_deg_mean'], '.2f')} | "
            f"{_fmt_num(me['kernel_uniform_tv_mean'], '.3f')} | "
            f"{_fmt_num(me['history_norm_mean'], '.3f')} | "
            f"{_fmt_num(me['temporal_norm_mean'], '.3f')} | "
            f"{_fmt_num(me['eval_decode_ms_per_batch'], '.1f')} |"
        )

    return "\n".join(lines) + "\n"


def format_ablation_latex(suite_report: dict[str, Any]) -> str:
    """Export publication-grade LaTeX booktabs table with Holm-Bonferroni cluster-bootstrap significance."""
    ref_id = suite_report["reference_variant_id"]
    ref_res = suite_report["variants"][ref_id]
    cov = ref_res["coverage"]
    seeds = suite_report.get("seeds", [suite_report.get("seed", 42)])
    scope_caption = (
        f"Full Test Split ($N = {cov['evaluated_queries']:,}$, 100\\% coverage, $S = {len(seeds)}$ seeds)"
        if cov["full_test_verified"]
        else f"Partial Test Evaluation ($N = {cov['evaluated_queries']:,}$, $S = {len(seeds)}$ seeds)"
    )

    def _tex_escape(s: str) -> str:
        return s.replace("\\", "\\textbackslash{}").replace("%", "\\%").replace("&", "\\&").replace("_", "\\_")

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Ceteris paribus ablation study on \\texttt{{{suite_report['dataset']}}} ({scope_caption}). "
        "$\\Delta$\\,MRR reports exact same-population differences vs.\\ Full RELATE with Holm--Bonferroni "
        "adjusted timestamp block-clustered bootstrap significance ($^*p_{\\mathrm{Holm}}<0.05$, "
        "$^{**}p_{\\mathrm{Holm}}<0.01$, $^{***}p_{\\mathrm{Holm}}<0.001$).}",
        "\\label{tab:relate_ablation}",
        "\\scriptsize",
        "\\begin{tabular}{llcccccccc}",
        "\\toprule",
        "Group & Variant & Act.\\ Params & Micro MRR & $\\Delta$\\,MRR & Macro & H@1 & Rep-In & New-Tail & Unseen \\\\",
        "\\midrule",
    ]

    last_grp = None
    for vid in suite_report["variant_order"]:
        res = suite_report["variants"][vid]
        sp = res["spec"]
        me = res["mechanistic_evidence"]
        by_r = res["by_regime_reference_window"]
        p_all = res["paired_vs_reference"]["all"]
        grp = sp["contribution_group"]
        if last_grp is not None and grp != last_grp:
            lines.append("\\midrule")
        last_grp = grp

        is_ref = bool(sp["is_reference"])
        p_h = p_all.get("p_value_holm", p_all["p_value"])
        stars = _sig_marker(p_h, is_ref)
        star_tex = f"$^{{{stars}}}$" if stars else ""
        delta_tex = "---" if is_ref else f"{_fmt_num(p_all['delta'], '+.4f')}{star_tex}"

        lines.append(
            f"{_tex_escape(grp)} & {_tex_escape(sp['display_name'])} & "
            f"{res['active_num_params']:,} & "
            f"{_fmt_num(me['mrr'], '.4f', '--')} & {delta_tex} & "
            f"{_fmt_num(me['macro_mrr'], '.4f', '--')} & "
            f"{_fmt_num(me['hits@1'], '.4f', '--')} & "
            f"{_fmt_num(by_r['repeat_in_window']['mrr'], '.4f', '--')} & "
            f"{_fmt_num(by_r['new_tail']['mrr'], '.4f', '--')} & "
            f"{_fmt_num(by_r['unseen_pair']['mrr'], '.4f', '--')} \\\\"
        )

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    return "\n".join(lines) + "\n"


def export_ablation_csv(suite_report: dict[str, Any], csv_path: str) -> None:
    fieldnames = [
        "variant_id",
        "display_name",
        "contribution_group",
        "num_seeds",
        "total_num_params",
        "active_num_params",
        "inactive_num_params",
        "full_test_verified",
        "evaluated_queries",
        "mrr",
        "mrr_seed_sd",
        "delta_mrr",
        "delta_se_cluster",
        "p_value_cluster",
        "p_value_holm",
        "macro_mrr",
        "hits@1",
        "hits@3",
        "hits@10",
        "entity_nll",
        "rel_filter_mrr",
        "repeat_in_window_mrr",
        "repeat_out_window_mrr",
        "cross_relation_mrr",
        "new_tail_mrr",
        "unseen_pair_mrr",
        "unseen_seen_subject_mrr",
        "unseen_cold_subject_mrr",
        "unseen_untrained_subject_mrr",
        "max_candidate_norm_sd_err",
        "eq_rms_lat_post_deg",
        "pt_rho_transport_mean",
        "pt_max_dst_abs_cos",
        "rel_state_drift_deg_mean",
        "kernel_uniform_tv_mean",
        "history_norm_mean",
        "temporal_norm_mean",
        "eval_decode_ms_per_batch",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for vid in suite_report["variant_order"]:
            res = suite_report["variants"][vid]
            sp = res["spec"]
            me = res["mechanistic_evidence"]
            by_r = res["by_regime_reference_window"]
            grps = res["groups"]
            p_all = res["paired_vs_reference"]["all"]
            seed_info = res["paired_vs_reference"]["across_seeds"]
            writer.writerow(
                {
                    "variant_id": vid,
                    "display_name": sp["display_name"],
                    "contribution_group": sp["contribution_group"],
                    "num_seeds": res["num_seeds"],
                    "total_num_params": res["num_params"],
                    "active_num_params": res["active_num_params"],
                    "inactive_num_params": res["inactive_num_params"],
                    "full_test_verified": res["coverage"]["full_test_verified"],
                    "evaluated_queries": res["coverage"]["evaluated_queries"],
                    "mrr": me["mrr"],
                    "mrr_seed_sd": seed_info["mrr_seed_sd"],
                    "delta_mrr": p_all["delta"],
                    "delta_se_cluster": p_all["se_cluster"],
                    "p_value_cluster": p_all["p_value"],
                    "p_value_holm": p_all.get("p_value_holm", float("nan")),
                    "macro_mrr": me["macro_mrr"],
                    "hits@1": me["hits@1"],
                    "hits@3": me["hits@3"],
                    "hits@10": me["hits@10"],
                    "entity_nll": me["entity_nll"],
                    "rel_filter_mrr": me["rel_filter_mrr"],
                    "repeat_in_window_mrr": by_r["repeat_in_window"]["mrr"],
                    "repeat_out_window_mrr": by_r["repeat_out_window"]["mrr"],
                    "cross_relation_mrr": by_r["cross_relation"]["mrr"],
                    "new_tail_mrr": by_r["new_tail"]["mrr"],
                    "unseen_pair_mrr": by_r["unseen_pair"]["mrr"],
                    "unseen_seen_subject_mrr": grps["unseen_pair (seen_subject)"]["mrr"],
                    "unseen_cold_subject_mrr": grps["unseen_pair (cold_subject)"]["mrr"],
                    "unseen_untrained_subject_mrr": grps["unseen_pair (untrained_subject)"]["mrr"],
                    "max_candidate_norm_sd_err": me["max_candidate_norm_sd_err"],
                    "eq_rms_lat_post_deg": me["eq_rms_lat_post_deg"],
                    "pt_rho_transport_mean": me["pt_rho_transport_mean"],
                    "pt_max_dst_abs_cos": me["pt_max_dst_abs_cos"],
                    "rel_state_drift_deg_mean": me["rel_state_drift_deg_mean"],
                    "kernel_uniform_tv_mean": me["kernel_uniform_tv_mean"],
                    "history_norm_mean": me["history_norm_mean"],
                    "temporal_norm_mean": me["temporal_norm_mean"],
                    "eval_decode_ms_per_batch": me["eval_decode_ms_per_batch"],
                }
            )


def plot_ablation_summary(
    suite_report: dict[str, Any],
    *,
    save_path: Optional[str] = None,
    theme: str = "light",
    dpi: int = 300,
) -> plt.Figure:
    """Render 2D publication-grade paired ablation figure (`light` & `dark` themes)."""
    is_dark = theme.strip().lower() == "dark"
    bg = "#121418" if is_dark else "#FFFFFF"
    fg = "#EAECEF" if is_dark else "#1A1D21"
    muted = "#9AA4B2" if is_dark else "#5C6672"
    grid_c = "#2A303C" if is_dark else "#E5E8EC"

    group_colors = {
        "Reference": "#2E7D32" if not is_dark else "#66BB6A",
        "C1: Spherical Geometry": "#1565C0" if not is_dark else "#64B5F6",
        "A: Spherical Geometry": "#1565C0" if not is_dark else "#64B5F6",
        "C2: Relation Dynamics": "#6A1B9A" if not is_dark else "#BA68C8",
        "B: RATK & Object Memory": "#6A1B9A" if not is_dark else "#BA68C8",
        "C3: Historical Context": "#D84315" if not is_dark else "#FF8A65",
        "C: Dual-Sphere & Channels": "#D84315" if not is_dark else "#FF8A65",
        "C4: Auxiliary Supervision": "#00838F" if not is_dark else "#4DD0E1",
        "D: Multi-Pole vMF Decoder": "#00838F" if not is_dark else "#4DD0E1",
        "E: Horizon Sensitivity": "#546E7A" if not is_dark else "#B0BEC5",
    }

    ref_id = suite_report["reference_variant_id"]
    non_ref_ids = [v for v in suite_report["variant_order"] if v != ref_id]
    all_ids = [ref_id, *non_ref_ids]
    n_rows = len(all_ids)

    cov = suite_report["variants"][ref_id]["coverage"]
    seeds = suite_report.get("seeds", [suite_report.get("seed", 42)])
    scope_tag = (
        f"Full Test Split (N={cov['evaluated_queries']:,}, S={len(seeds)})"
        if cov["full_test_verified"]
        else f"Partial Test Eval (N={cov['evaluated_queries']:,}, cov={_fmt_num(cov['eval_coverage'] * 100, '.1f')}%, S={len(seeds)})"
    )

    rc_overrides = {
        "figure.facecolor": bg,
        "axes.facecolor": bg,
        "axes.edgecolor": fg,
        "axes.labelcolor": fg,
        "xtick.color": fg,
        "ytick.color": fg,
        "text.color": fg,
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
    }

    fig_h = max(4.6, 0.34 * n_rows + 1.4)
    with mpl.rc_context(rc_overrides):
        fig, (ax_delta, ax_abs) = plt.subplots(
            1,
            2,
            figsize=(12.0, fig_h),
            sharey=True,
            constrained_layout=True,
            gridspec_kw={"width_ratios": [1.20, 1.0]},
        )

        y_pos = np.arange(n_rows, dtype=np.float64)
        short_labels: list[str] = []
        bar_colors: list[str] = []
        plot_rows = []
        for vid in all_ids:
            res = suite_report["variants"][vid]
            sp = res["spec"]
            me = res["mechanistic_evidence"]
            grp = sp["contribution_group"]
            bar_colors.append(group_colors.get(grp, muted))

            lbl = sp["display_name"]
            if len(lbl) > 60:
                lbl = lbl[:57] + "..."
            short_labels.append(f"[{vid.split('_')[0]}] {lbl}")

            p_micro = res["paired_vs_reference"]["all"]
            p_ind = res["paired_vs_reference"]["inductive_all (non-repeat)"]
            d_m = 0.0 if sp["is_reference"] else float(p_micro["delta"])
            ci_l = d_m if sp["is_reference"] else float(p_micro["ci95_low"])
            ci_h = d_m if sp["is_reference"] else float(p_micro["ci95_high"])
            delta = d_m if np.isfinite(d_m) else 0.0
            d_i = 0.0 if sp["is_reference"] else float(p_ind["delta"])
            plot_rows.append((
                delta,
                max(0.0, delta - ci_l) if np.isfinite(ci_l) else 0.0,
                max(0.0, ci_h - delta) if np.isfinite(ci_h) else 0.0,
                d_i if np.isfinite(d_i) else np.nan,
                float(me["mrr"]) if np.isfinite(me["mrr"]) else 0.0,
                float(me["macro_mrr"]) if np.isfinite(me["macro_mrr"]) else 0.0,
            ))

        delta_all, err_low_all, err_high_all, delta_ind, micro_mrrs, macro_mrrs = np.asarray(plot_rows).reshape(-1, 6).T
        ax_delta.axvline(0.0, color=fg, linewidth=0.9, linestyle="--", alpha=0.75, zorder=2)
        ax_delta.barh(
            y_pos - 0.14,
            delta_all,
            height=0.28,
            color=bar_colors,
            alpha=0.88,
            edgecolor="none",
            label=r"Block-paired $\Delta$ Micro-MRR (95% CI)",
            zorder=3,
        )
        ax_delta.errorbar(
            delta_all[1:],
            y_pos[1:] - 0.14,
            xerr=np.vstack((err_low_all[1:], err_high_all[1:])),
            fmt="none",
            ecolor=fg,
            elinewidth=0.8,
            capsize=2.0,
            zorder=4,
        )
        valid_ind = np.isfinite(delta_ind)
        if np.any(valid_ind):
            ax_delta.scatter(
                delta_ind[valid_ind],
                y_pos[valid_ind] + 0.16,
                marker="D",
                s=20,
                color="#FFB300" if is_dark else "#E65100",
                edgecolor=fg,
                linewidth=0.5,
                label=r"Block-paired $\Delta$ Inductive MRR",
                zorder=5,
            )

        ax_delta.set_yticks(y_pos)
        ax_delta.set_yticklabels(short_labels)
        ax_delta.invert_yaxis()
        ax_delta.grid(axis="x", color=grid_c, linewidth=0.6, zorder=1)
        ax_delta.set_xlabel(r"Same-population block-paired $\Delta\,\mathrm{MRR}$ vs. Full RELATE")
        ax_delta.set_title("(a) Paired ablation effect", loc="left", fontweight="bold", pad=12)
        ax_delta.text(1.0, 1.005, scope_tag, transform=ax_delta.transAxes, ha="right", va="bottom",
                      fontsize=7.4, color=muted, style="italic")
        ax_delta.legend(loc="lower left", frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=7.4)

        ax_abs.axvline(micro_mrrs[0], color=group_colors["Reference"], linewidth=0.9, linestyle=":", alpha=0.85, zorder=2)
        ax_abs.barh(y_pos - 0.15, macro_mrrs, height=0.28, color="#90A4AE" if not is_dark else "#546E7A",
                    alpha=0.85, label="Macro MRR", zorder=3)
        ax_abs.barh(y_pos + 0.15, micro_mrrs, height=0.28, color=bar_colors, alpha=0.90,
                    label="Micro MRR", zorder=3)
        ax_abs.grid(axis="x", color=grid_c, linewidth=0.6, zorder=1)
        ax_abs.set_xlim(0.0, min(1.05, max(float(np.max(micro_mrrs)) * 1.12, 0.2)))
        ax_abs.set_xlabel("Filtered Entity MRR")
        ax_abs.set_title("(b) Micro vs. Macro Filtered MRR", loc="left", fontweight="bold", pad=12)
        ax_abs.text(1.0, 1.005, suite_report["dataset"], transform=ax_abs.transAxes, ha="right", va="bottom",
                    fontsize=7.4, color=muted, style="italic")
        ax_abs.legend(loc="lower right", frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=7.4)

        for ax in (ax_delta, ax_abs):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor=bg)
    return fig
