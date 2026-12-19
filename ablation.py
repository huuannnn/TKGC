from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Callable, Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from evaluation import (
    HistoricalRegimeEvaluator,
    RankingEvaluator,
    build_filter_answers_from_quads,
    compute_filtered_ranks,
    compute_raw_ranks,
)
from logger import Logger
from losses import TrueAnswerMasker
from trainer import Trainer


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


@dataclass(frozen=True)
class AblationSpec:
    """Formal specification of a ceteris paribus ablation variant and its provable mechanism."""

    variant_id: str
    display_name: str
    contribution_group: str
    hypothesis_proved: str
    target_regimes: tuple[str, ...]
    primary_proof_metric: str
    expected_signature: str
    model_overrides: dict[str, Any] = field(default_factory=dict)
    train_overrides: dict[str, Any] = field(default_factory=dict)
    dataset_overrides: dict[str, Any] = field(default_factory=dict)
    is_reference: bool = False


def build_ablation_suite(preset: str = "full") -> list[AblationSpec]:
    """Construct the systematic, non-overlapping ablation matrix covering all RELATE mechanisms.

    Presets:
      - `"full"`     : Reference + Groups A (Manifold), B (Dynamics), C (Retrieval/Tilting), D (Facets/Loss), E (Horizons)
      - `"core"`     : Reference + Groups A, B, C, D (all fixed-dataset `(L=2, K=16)` architectural & objective ablations)
      - `"channels"` : Reference + per-channel retrieval & tilting ablations (`C1..C8`)
      - `"horizons"` : Reference + temporal horizon sensitivity (`E1..E3`)
    """
    ref = AblationSpec(
        variant_id="00_full_relate",
        display_name="RELATE (Full V8)",
        contribution_group="Reference",
        hypothesis_proved="Complete unified spherical Riemannian, Dirichlet soft-count & conjugate vMF architecture.",
        target_regimes=("all", "repeat_in_window", "cross_relation", "new_tail", "unseen_pair"),
        primary_proof_metric="post_mrr",
        expected_signature="Reference optimum across Micro-MRR, active-regime Macro-MRR, and geometric invariants.",
        is_reference=True,
    )

    group_a = [
        AblationSpec(
            variant_id="A1_euclidean_ambient",
            display_name="w/o Spherical Manifold (Euclidean R^d)",
            contribution_group="C1: Spherical Geometry",
            hypothesis_proved=(
                "Closing representations on S_d = sqrt(d)*S^{d-1} eliminates entity norm-multiplication bias "
                "(||e_o||_2 inflation) and stabilizes directional vMF scoring."
            ),
            target_regimes=("all", "new_tail", "unseen_pair"),
            primary_proof_metric="max_candidate_norm_sd_err",
            expected_signature="max_candidate_norm_sd_err >> 0 (vs ~1e-7 on S_d) and drop in Base/Post MRR.",
            model_overrides={"spherical_manifold": False},
        ),
        AblationSpec(
            variant_id="A2_no_equatorial_proj",
            display_name="w/o Relation Equatorial Projection",
            contribution_group="C1: Spherical Geometry",
            hypothesis_proved=(
                "Orthogonal projection Pi_{u_hat_r(t)}^perp eliminates polar message accumulation along the "
                "relation axis u_hat_r(t) before tangent aggregation."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            primary_proof_metric="eq_rms_lat_post_deg",
            expected_signature="eq_rms_lat_post_deg >> 0 deg (matching pre-projection latitude vs ~0 deg in Full).",
            model_overrides={"use_equatorial_projection": False},
        ),
        AblationSpec(
            variant_id="A3_double_proj_no_pt",
            display_name="w/o Levi-Civita Parallel Transport (Double Proj.)",
            contribution_group="C1: Spherical Geometry",
            hypothesis_proved=(
                "Isometric Levi-Civita parallel transport Gamma_{u_hat_r -> x_hat_i} preserves equatorial message "
                "norm ||m||_2 and tangent orthogonality <Gamma(m), x_hat_i> = 0 without cos(theta) attenuation."
            ),
            target_regimes=("all", "new_tail", "unseen_pair"),
            primary_proof_metric="pt_max_dst_abs_cos",
            expected_signature="pt_max_dst_abs_cos >> 0 prior to outer tangent clamping (vs <= 1e-6 with PT).",
            model_overrides={"use_parallel_transport": False},
        ),
    ]

    group_b = [
        AblationSpec(
            variant_id="B1_no_global_dynamics",
            display_name="w/o GlobalRelationDynamics (Uniform Lag Kernel)",
            contribution_group="C2: Relation Dynamics",
            hypothesis_proved=(
                "Relation-specific multi-process temporal lag kernels K_r(tau | t) and dynamic relation states R_hat(t) "
                "outperform static relation states and uniform window weighting 1/K."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            primary_proof_metric="kernel_pairwise_tv_mean",
            expected_signature="kernel_pairwise_tv_mean = 0 (uniform lag kernel) and degraded temporal recency ranking.",
            model_overrides={"use_ratk": False},
        ),
        AblationSpec(
            variant_id="B2_prior_only_no_dirichlet",
            display_name="w/o Dirichlet Soft-Count Posterior (Prior pi_0 Only)",
            contribution_group="C2: Relation Dynamics",
            hypothesis_proved=(
                "Online causal Negative-Binomial soft-count posterior update Dirichlet(alpha_r + n_hat_r(t)) "
                "adapts process allocation pi_r(t) beyond static relation priors pi_{r,0}."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            primary_proof_metric="pi_prior_post_l1_mean",
            expected_signature="pi_prior_post_l1_mean = 0.0 (zero online posterior adaptation to active count regimes).",
            model_overrides={"use_dirichlet_posterior": False},
        ),
    ]

    group_c = [
        AblationSpec(
            variant_id="C1_base_only_no_facets",
            display_name="w/o Historical/Inductive Facets (Base P_0 Only)",
            contribution_group="C3: Retrieval & Tilting",
            hypothesis_proved=(
                "Multi-modal discrete vMF mixture over retrieved entity facets overcomes the unimodal cap bottleneck "
                "of a single compositional vector eta_0(q)."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            primary_proof_metric="facet_active_coverage",
            expected_signature="facet_active_coverage = 0%, Post MRR collapses identically to Base P_0 MRR.",
            model_overrides={"inductive_kwargs": {"use_memory_facets": False}},
        ),
        AblationSpec(
            variant_id="C2_local_1hop_only",
            display_name="w/o Inductive Channels (1-Hop Copy Only)",
            contribution_group="C3: Retrieval & Tilting",
            hypothesis_proved=(
                "Bipartite Peer Co-Transition Bridge (Ch.2), Tilted Range Basis (Ch.3), and Markov Role Prototypes "
                "enable non-repeat generalization when o* never interacted with s."
            ),
            target_regimes=("new_tail", "unseen_pair", "unseen_pair (cold_subject)"),
            primary_proof_metric="non_copy_inductive_cand_recall",
            expected_signature="non_copy_inductive_cand_recall drops strictly to 0% on new_tail and unseen_pair.",
            model_overrides={
                "inductive_kwargs": {
                    "use_peer_prototype": False,
                    "use_role_prototype": False,
                    "use_peer_bridge": False,
                    "use_range_basis": False,
                }
            },
        ),
        AblationSpec(
            variant_id="C3_no_cross_channel",
            display_name="w/o Cross-Relation Channel (Ch.1)",
            contribution_group="C3: Retrieval & Tilting",
            hypothesis_proved=(
                "1-hop cross-relation historical neighbors (s, r', o, tau) weighted by Markov transition T(r, r') "
                "provide direct entity transfer for multi-relational pairs."
            ),
            target_regimes=("cross_relation", "all"),
            primary_proof_metric="cross_channel_prior_mass",
            expected_signature="cross_channel_prior_mass = 0 and recall/MRR drop on cross_relation queries.",
            model_overrides={"inductive_kwargs": {"use_cross_channel": False}},
        ),
        AblationSpec(
            variant_id="C4_no_peer_bridge",
            display_name="w/o Bipartite Peer Bridge (Ch.2)",
            contribution_group="C3: Retrieval & Tilting",
            hypothesis_proved=(
                "3-hop causal bipartite peer co-transition (s, r') -> x <- (s', r') => (s', r) -> o "
                "retrieves collaborative novel targets beyond marginal relation popularity."
            ),
            target_regimes=("new_tail", "unseen_pair (seen_subject)"),
            primary_proof_metric="peer_channel_prior_mass",
            expected_signature="peer_channel_prior_mass = 0 and CandRec/MRR drop on new_tail & seen-subject unseen_pair.",
            model_overrides={"inductive_kwargs": {"use_peer_bridge": False}},
        ),
        AblationSpec(
            variant_id="C5_no_range_basis",
            display_name="w/o Tilted Relation Range Basis (Ch.3)",
            contribution_group="C3: Retrieval & Tilting",
            hypothesis_proved=(
                "Available-support relation target basis B_r provides fallback domain candidates when neither "
                "1-hop history nor peer co-transitions reach o*."
            ),
            target_regimes=("unseen_pair", "new_tail"),
            primary_proof_metric="range_channel_prior_mass",
            expected_signature="range_channel_prior_mass = 0 and CandRec drop on cold/sparse unseen_pair queries.",
            model_overrides={"inductive_kwargs": {"use_range_basis": False}},
        ),
        AblationSpec(
            variant_id="C6_no_cold_anchoring",
            display_name="w/o Causal Cold-Subject Spherical Anchoring",
            contribution_group="C3: Retrieval & Tilting",
            hypothesis_proved=(
                "Anchoring strictly unseen subjects (< t) onto proj_{S_d}(mu_sub(r)) replaces unlearned random "
                "initialization noise at manifold entry."
            ),
            target_regimes=("unseen_pair (cold_subject)", "unseen_pair"),
            primary_proof_metric="cold_subject_mrr",
            expected_signature="Selective MRR degradation concentrated on unseen_pair (cold_subject).",
            model_overrides={"inductive_kwargs": {"use_cold_subject_anchoring": False}},
        ),
        AblationSpec(
            variant_id="C7_no_repeat_ortho_tilt",
            display_name="w/o Repeat-Pole Orthogonal Deflation in Tilting",
            contribution_group="C3: Retrieval & Tilting",
            hypothesis_proved=(
                "Projecting eta_0(q) orthogonal to the in-window repeat resultant pole mu_hat_same(q) prevents "
                "known repeat directions from biasing novel-target basis selection and gate routing."
            ),
            target_regimes=("new_tail", "repeat_in_window"),
            primary_proof_metric="new_tail_cand_recall",
            expected_signature="eta_perp == eta_0 everywhere; reduced novel candidate recall and MRR on new_tail.",
            model_overrides={"inductive_kwargs": {"use_repeat_orthogonal_tilting": False}},
        ),
        AblationSpec(
            variant_id="C8_unbounded_raw_tilt",
            display_name="w/o Unit-Ball Tilting Contraction (Unbounded eta_perp)",
            contribution_group="C3: Retrieval & Tilting",
            hypothesis_proved=(
                "Smooth contraction onto the open unit ball beta_tilt(q) < 1 guarantees a non-vacuous post-tilt "
                "TV bound (< 0.28) and prevents large ||eta_perp||_2 from erasing historical frequency priors."
            ),
            target_regimes=("new_tail", "unseen_pair"),
            primary_proof_metric="tilted_tv_bound_median",
            expected_signature="query_tilting_beta_mean >> 1, tilted_tv_bound_median saturates toward 1.0000.",
            model_overrides={"inductive_kwargs": {"use_unit_ball_tilting": False}},
        ),
    ]

    group_d = [
        AblationSpec(
            variant_id="D1_shared_concentration",
            display_name="w/o Channel-Decoupled Concentration (Shared kappa_q)",
            contribution_group="C4: Conjugate vMF & Loss",
            hypothesis_proved=(
                "Decoupling facet sharpness kappa_q(u) = sum_c P(c | q, u) kappa_{q,c} resolves the conflict "
                "between sharp Same-Rel extraction and broad Peer/Range induction."
            ),
            target_regimes=("repeat_in_window", "new_tail", "unseen_pair"),
            primary_proof_metric="channel_kappa_spread",
            expected_signature="Zero per-candidate concentration differentiation across channels; repeat vs inductive trade-off.",
            model_overrides={"inductive_kwargs": {"decouple_channel_concentration": False}},
        ),
        AblationSpec(
            variant_id="D2_drop_residual_tail",
            display_name="w/o Conjugate Residual Tail Facet (Drop F_tail)",
            contribution_group="C4: Conjugate vMF & Loss",
            hypothesis_proved=(
                "Pooling truncated (1 - eps) tail candidates into a conjugate natural-parameter residual facet "
                "eta_bar_{q,tail} preserves full probability mass and resultant-length shrinkage toward eta_0(q)."
            ),
            target_regimes=("all", "new_tail"),
            primary_proof_metric="tail_residual_query_share",
            expected_signature="tail_residual_query_share = 0% (discarded tail mass renormalized away).",
            model_overrides={"inductive_kwargs": {"use_residual_tail_facet": False}},
        ),
        AblationSpec(
            variant_id="D3_no_anti_starvation_base_loss",
            display_name="w/o Anti-Starvation Base NLL (gamma = 0)",
            contribution_group="C4: Conjugate vMF & Loss",
            hypothesis_proved=(
                "Full-population auxiliary base supervision gamma * L_base prevents gradient starvation of ConvTransE "
                "P_0 when historical copy facets dominate posterior responsibility (1 - U_0 >> 0.9)."
            ),
            target_regimes=("new_tail", "unseen_pair", "all"),
            primary_proof_metric="base_mrr",
            expected_signature="Severe collapse in standalone Base P_0 MRR and inductive new_tail/unseen_pair MRR.",
            train_overrides={"base_weight": 0.0},
        ),
        AblationSpec(
            variant_id="D4_no_rel_aux_loss",
            display_name="w/o Multi-Task Relation NLL (lambda_r = 0)",
            contribution_group="C4: Conjugate vMF & Loss",
            hypothesis_proved=(
                "Joint relation prediction via ConvTransR regularizes entity-relation spherical alignment and "
                "Markov relation transition geometry T_avail(r, r' | t)."
            ),
            target_regimes=("all", "unseen_pair", "cross_relation"),
            primary_proof_metric="rel_filter_mrr",
            expected_signature="Collapse in Relation Filter MRR and weaker inductive entity transfer.",
            train_overrides={"rel_weight": 0.0},
        ),
    ]

    group_e = [
        AblationSpec(
            variant_id="E1_local_horizon_L1",
            display_name="Local Entity Horizon L = 1 (vs L = 2)",
            contribution_group="E: Horizon Sensitivity",
            hypothesis_proved="Multi-step local spherical RGCN evolution (L = 2) captures short-term state transitions beyond L = 1.",
            target_regimes=("all", "new_tail", "unseen_pair"),
            primary_proof_metric="base_mrr",
            expected_signature="Reduced standalone Base P_0 MRR from shallower local entity state evolution.",
            dataset_overrides={"history_len": 1},
        ),
        AblationSpec(
            variant_id="E2_global_horizon_K4",
            display_name="Global Dynamics & Retrieval Horizon K = 4 (vs K = 16)",
            contribution_group="E: Horizon Sensitivity",
            hypothesis_proved="Medium-range window K = 16 is required for identifiable periodic cycles and historical recall.",
            target_regimes=("repeat_in_window", "new_tail", "all"),
            primary_proof_metric="all_cand_recall",
            expected_signature="Substantial drop in historical candidate recall and shift of repeats to repeat_out_window.",
            dataset_overrides={"max_global_len": 4},
        ),
        AblationSpec(
            variant_id="E3_global_horizon_K8",
            display_name="Global Dynamics & Retrieval Horizon K = 8 (vs K = 16)",
            contribution_group="E: Horizon Sensitivity",
            hypothesis_proved="Extending global window from K = 8 to K = 16 captures longer-lag repeats and peer bridges.",
            target_regimes=("repeat_in_window", "new_tail", "all"),
            primary_proof_metric="all_cand_recall",
            expected_signature="Lower candidate recall and longer-period truncation relative to K = 16.",
            dataset_overrides={"max_global_len": 8},
        ),
    ]

    preset_key = preset.strip().lower()
    if preset_key == "full":
        return [ref, *group_a, *group_b, *group_c, *group_d, *group_e]
    if preset_key == "core":
        return [ref, *group_a, *group_b, *group_c, *group_d]
    if preset_key == "channels":
        return [ref, *group_c]
    if preset_key == "horizons":
        return [ref, *group_e]
    raise ValueError(f"Unknown ablation preset '{preset}'. Expected one of: 'full', 'core', 'channels', 'horizons'.")


def paired_bootstrap_test(
    rr_variant: np.ndarray,
    rr_reference: np.ndarray,
    *,
    num_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Exact same-population paired comparison `Delta = mean(rr_variant - rr_reference)`.

    Strictly adheres to AGENTS.md Rule 2:
      - Requires identical query population length (`rr_variant.shape == rr_reference.shape`).
      - Returns explicit `NaN` (never `0.0`) when population is empty (`n == 0`).
    """
    v = np.asarray(rr_variant, dtype=np.float64).reshape(-1)
    r = np.asarray(rr_reference, dtype=np.float64).reshape(-1)
    if v.shape != r.shape:
        raise ValueError(f"Paired population size mismatch: variant={v.shape} vs reference={r.shape}.")
    n = int(v.size)
    if n == 0:
        return {
            "count": 0,
            "mean_variant": float("nan"),
            "mean_reference": float("nan"),
            "delta": float("nan"),
            "se_delta": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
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

    if n == 1 or float(np.max(np.abs(diff))) <= 1e-15:
        p_val = 1.0 if abs(delta) <= 1e-15 else float("nan")
        return {
            "count": n,
            "mean_variant": mean_v,
            "mean_reference": mean_r,
            "delta": delta,
            "se_delta": 0.0 if n > 1 else float("nan"),
            "ci95_low": delta,
            "ci95_high": delta,
            "p_value": p_val,
            "improved_share": improved,
            "degraded_share": degraded,
        }

    se_analytic = float(np.std(diff, ddof=1) / math.sqrt(float(n)))
    rng = np.random.default_rng(int(seed))
    n_boot = max(200, int(num_bootstrap))
    # Memory-bounded chunked paired bootstrap
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = max(1, min(256, int(2_000_000 // max(n, 1))))
    pos = 0
    while pos < n_boot:
        ed = min(n_boot, pos + chunk)
        idx = rng.integers(0, n, size=(ed - pos, n))
        boot_means[pos:ed] = np.mean(diff[idx], axis=1)
        pos = ed

    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975]).tolist()
    # Studentized / centered two-sided bootstrap p-value under H_0: E[diff] = 0
    centered = boot_means - delta
    p_boot = float((1 + np.sum(np.abs(centered) >= abs(delta))) / float(n_boot + 1))
    return {
        "count": n,
        "mean_variant": mean_v,
        "mean_reference": mean_r,
        "delta": delta,
        "se_delta": se_analytic,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value": p_boot,
        "improved_share": improved,
        "degraded_share": degraded,
    }


class AblationMechanismCollector:
    """Native forward-trace evaluator collecting per-query ranks, regime tags, and mechanistic proofs.

    Works uniformly across ALL ablation variants (including `spherical_manifold=False`,
    `use_ratk=False`, and `use_inductive_repr=False` / `use_memory_facets=False`), while
    preserving `model.training` and `capture_transport_trace` flags in `finally:` blocks.
    """

    REGIME_ORDER = HistoricalRegimeEvaluator.REGIME_ORDER
    SUBGROUP_ORDER = (
        "all",
        "repeat_all",
        "inductive_all (non-repeat)",
        "unseen_pair (seen_subject)",
        "unseen_pair (cold_subject)",
    )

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

    @torch.no_grad()
    def evaluate_variant(
        self,
        trainer: Trainer,
        data_loader: Any,
        ent_answers: dict,
        rel_answers: Optional[dict] = None,
        *,
        max_batches: Optional[int] = None,
        orthogonality_tol: float = 1e-4,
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

        # Streaming RGCN geometric accumulators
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

        def _make_rgcn_hook():
            def _hook(module: Any, _inputs: Any, _output: Any) -> None:
                nonlocal total_msg_instances, valid_eq_instances, excluded_zero_msg
                nonlocal sum_sq_lat_pre, sum_sq_lat_post, max_eq_abs_cos_post
                nonlocal pt_valid_instances, pt_near_antipodal_instances
                nonlocal max_pt_dst_abs_cos, max_pt_isometry_rel_err

                tr = getattr(module, "last_transport_trace", None)
                if tr is None:
                    return
                z_pre = tr["x_src_pre_transport"].to(torch.float64)
                m_eq = tr["msg_post_transport"].to(torch.float64)
                u_pole = tr["u_pole"].to(torch.float64)
                etype = tr["edge_type"]
                n_e = int(z_pre.size(0))
                total_msg_instances += n_e
                if n_e == 0:
                    return

                u_e = u_pole[etype]
                u_norm = u_e.norm(dim=-1)
                z_norm = z_pre.norm(dim=-1)
                m_norm = m_eq.norm(dim=-1)
                valid = (u_norm > zero_norm_eps) & (z_norm > zero_norm_eps) & (m_norm > zero_norm_eps)
                n_v = int(valid.sum().item())
                excluded_zero_msg += int(n_e - n_v)
                if n_v > 0:
                    cos_pre = ((z_pre[valid] * u_e[valid]).sum(dim=-1) / (z_norm[valid] * u_norm[valid])).clamp(
                        -1.0, 1.0
                    )
                    cos_post = ((m_eq[valid] * u_e[valid]).sum(dim=-1) / (m_norm[valid] * u_norm[valid])).clamp(
                        -1.0, 1.0
                    )
                    lat_pre = torch.rad2deg(torch.asin(cos_pre))
                    lat_post = torch.rad2deg(torch.asin(cos_post))
                    valid_eq_instances += n_v
                    sum_sq_lat_pre += float(lat_pre.square().sum().item())
                    sum_sq_lat_post += float(lat_post.square().sum().item())
                    max_eq_abs_cos_post = max(max_eq_abs_cos_post, float(cos_post.abs().max().item()))

                if "msg_parallel_transported" in tr and "x_dst" in tr:
                    m_pt = tr["msg_parallel_transported"].to(torch.float64)
                    x_dst = tr["x_dst"].to(torch.float64)
                    pt_norm = m_pt.norm(dim=-1)
                    xd_norm = x_dst.norm(dim=-1)
                    v_pt = (m_norm > zero_norm_eps) & (pt_norm > zero_norm_eps) & (xd_norm > zero_norm_eps)
                    if bool(v_pt.any().item()):
                        cos_dst = ((m_pt[v_pt] * x_dst[v_pt]).sum(dim=-1).abs() / (pt_norm[v_pt] * xd_norm[v_pt])).clamp(
                            0.0, 1.0
                        )
                        iso_err = (pt_norm[v_pt] - m_norm[v_pt]).abs() / m_norm[v_pt]
                        near_anti = tr.get("pt_near_antipodal")
                        if near_anti is not None:
                            pt_near_antipodal_instances += int(near_anti[v_pt].sum().item())
                        pt_valid_instances += int(v_pt.sum().item())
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
        max_tail_identity_err = 0.0

        post_ranks_list: list[np.ndarray] = []
        base_ranks_list: list[np.ndarray] = []
        rel_ranks_list: list[np.ndarray] = []
        query_keys_list: list[np.ndarray] = []
        regimes_ref_list: list[str] = []
        regimes_own_list: list[str] = []
        subj_seen_list: list[bool] = []

        has_facet_list: list[np.ndarray] = []
        cand_hit_list: list[np.ndarray] = []
        base_util_list: list[np.ndarray] = []
        tier_weights_list: list[np.ndarray] = []
        base_nll_sum = 0.0
        post_nll_sum = 0.0

        kernel_tv_list: list[float] = []
        pi_prior_post_l1_list: list[float] = []
        tilted_beta_list: list[np.ndarray] = []
        tilted_tv_emp_list: list[np.ndarray] = []
        tilted_tv_bound_list: list[np.ndarray] = []
        eta_perp_diff_list: list[np.ndarray] = []
        channel_kappa_spread_list: list[np.ndarray] = []
        tail_has_res_list: list[np.ndarray] = []

        hooks = []
        try:
            model.eval()
            for _lname, mod in rgcn_modules:
                mod.capture_transport_trace = True
                hooks.append(mod.register_forward_hook(_make_rgcn_hook()))

            raw_iter = islice(data_loader, max_batches) if max_batches is not None else data_loader
            iterator = (
                tqdm(raw_iter, desc="Ablation Proof Eval", leave=False, file=sys.stdout)
                if show_progress
                else raw_iter
            )

            for batch in iterator:
                num_seen_batches += 1
                (
                    history_graphs,
                    target_quads,
                    _history_triples,
                    history_times,
                    target_time,
                    global_history,
                    global_history_times,
                ) = trainer._prepare_batch(batch)

                bsz_q = int(target_quads.size(0))
                num_seen_queries += bsz_q
                if bsz_q == 0:
                    num_skipped_batches += 1
                    continue

                # Strict temporal causality audit (< target_time)
                t_val = int(target_quads[0, 3].item())
                for h_times in (history_times, global_history_times):
                    if h_times:
                        for ht in h_times:
                            if float(ht) >= float(t_val):
                                causality_violations += 1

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
                aux = model.last_auxiliary
                if aux is None or "pair_ent_score" not in aux or "comp_pair_ent_score" not in aux:
                    raise RuntimeError("Missing required native pair_ent_score / comp_pair_ent_score in auxiliary.")

                num_processed_batches += 1
                num_evaluated_queries += bsz_q

                pair_post = aux["pair_ent_score"]
                pair_base_logits = aux["comp_pair_ent_score"]
                q_to_pair = aux["q_to_pair"]
                ent_post = pair_post[q_to_pair]
                ent_base_logp = F.log_softmax(pair_base_logits, dim=-1)[q_to_pair]

                targets = target_quads[:, 2].long()
                ent_filter = RankingEvaluator.lookup_entity_answers(target_quads, ent_answers)
                post_rk = compute_filtered_ranks(ent_post, targets, ent_filter).detach().cpu().numpy()
                base_rk = compute_filtered_ranks(ent_base_logp, targets, ent_filter).detach().cpu().numpy()
                post_ranks_list.append(post_rk)
                base_ranks_list.append(base_rk)

                if rel_answers is not None:
                    rel_targets = target_quads[:, 1].long()
                    rel_filter = RankingEvaluator.lookup_relation_answers(target_quads, rel_answers)
                    rel_rk = compute_filtered_ranks(rel_score, rel_targets, rel_filter).detach().cpu().numpy()
                else:
                    rel_rk = compute_raw_ranks(rel_score, target_quads[:, 1].long()).detach().cpu().numpy()
                rel_ranks_list.append(rel_rk)

                # Same-snapshot filtered NLLs for base & posterior experts
                ent_rows, ent_cols, _, _ = TrueAnswerMasker.cached_snapshot_masks(target_quads)
                post_m = ent_post.to(torch.float64).clone()
                base_m = ent_base_logp.to(torch.float64).clone()
                if ent_rows.numel() > 0:
                    post_m[ent_rows, ent_cols] = -torch.inf
                    base_m[ent_rows, ent_cols] = -torch.inf
                q_idx = torch.arange(bsz_q, device=targets.device)
                post_nll_q = -(post_m[q_idx, targets] - torch.logsumexp(post_m, dim=-1))
                base_nll_q = -(base_m[q_idx, targets] - torch.logsumexp(base_m, dim=-1))
                post_nll_sum += float(post_nll_q.sum().item())
                base_nll_sum += float(base_nll_q.sum().item())

                # Posterior base utilization U_0 = E[alpha_0 * P_0(o*) / P_post(o*)]
                comp_la = aux["comp_log_alpha"].to(torch.float64)
                log_r0 = (comp_la + ent_base_logp.to(torch.float64)[q_idx, targets] - ent_post.to(torch.float64)[q_idx, targets]).clamp(
                    max=0.0
                )
                base_util_list.append(log_r0.exp().detach().cpu().numpy())

                # Candidate norm invariance check on S_d: max | ||e_o||_2 / sqrt(d) - 1 |
                ent_state = aux.get("_qual_ent_state")
                if ent_state is not None:
                    d_f = float(ent_state.size(-1))
                    norm_sd = ent_state.to(torch.float64).norm(dim=-1) / math.sqrt(d_f)
                    max_candidate_norm_sd_err = max(
                        max_candidate_norm_sd_err, float((norm_sd - 1.0).abs().max().item())
                    )

                # Relation dynamics proof metrics
                if "kernel_pairwise_tv_mean" in aux:
                    kernel_tv_list.append(float(aux["kernel_pairwise_tv_mean"].detach().cpu().item()))
                else:
                    kernel_tv_list.append(0.0)

                if getattr(model, "ratk", None) is not None and "relation_dynamics_global" in aux:
                    ratk_mod = model.ratk
                    raw_r = int(ratk_mod.raw_num_rels)
                    ids = torch.arange(raw_r, device=ent_post.device)
                    alpha_0 = F.softplus(ratk_mod.process_prior(ratk_mod.dynamics_identity(ids))).to(torch.float64) + 1e-2
                    pi_0 = alpha_0 / alpha_0.sum(dim=-1, keepdim=True)
                    pi_t = aux["relation_dynamics_global"][:raw_r].to(torch.float64)
                    act_mask = aux.get("active_relation_mask")
                    l1_per_r = (pi_t - pi_0).abs().sum(dim=-1)
                    if act_mask is not None and bool(act_mask.any().item()):
                        pi_prior_post_l1_list.append(float(l1_per_r[act_mask].mean().item()))
                    else:
                        pi_prior_post_l1_list.append(float(l1_per_r.mean().item()))
                else:
                    pi_prior_post_l1_list.append(0.0)

                # Facet & retrieval proof metrics
                fb = aux.get("_qual_facet_bundle")
                num_pairs = int(pair_post.size(0))
                pair_has_facet = np.zeros(num_pairs, dtype=bool)
                pair_tier = np.zeros((num_pairs, 5), dtype=np.float64)
                pair_tier[:, 0] = 1.0
                pair_tail_res = np.zeros(num_pairs, dtype=bool)

                q_cpu = target_quads[:, :4].detach().cpu().numpy().astype(np.int64)
                query_keys_list.append(q_cpu)
                q2p_cpu = q_to_pair.detach().cpu().numpy()

                cand_hit_q = np.zeros(bsz_q, dtype=bool)
                if fb is not None:
                    eta_c = fb.get("precomputed_eta_comp")
                    eta_p = fb.get("precomputed_eta_perp")
                    if eta_c is not None and eta_p is not None:
                        diff_perp = (eta_c.to(torch.float64) - eta_p.to(torch.float64)).norm(dim=-1)
                        eta_perp_diff_list.append(diff_perp.detach().cpu().numpy()[q2p_cpu])

                if fb is not None and len(fb.get("eff_list", [])) > 0:
                    act_p = fb["active_pairs"].detach().cpu().numpy()
                    pair_has_facet[act_p] = True
                    tw = fb["tier_weights"].detach().to(torch.float64).cpu().numpy()
                    pair_tier[act_p] = tw

                    if "tail_has_residual" in fb:
                        t_has = fb["tail_has_residual"].detach().cpu().numpy().astype(bool)
                        pair_tail_res[act_p] = t_has
                        t_kb = fb["tail_kappa_bar"].detach().to(torch.float64)
                        t_rk = fb["tail_r_kappa"].detach().to(torch.float64)
                        t_off = fb["tail_evidence_offset_over_sqrt_d"].detach().to(torch.float64)
                        id_err = (t_off - t_kb * t_rk).abs()
                        if id_err.numel() > 0:
                            max_tail_identity_err = max(max_tail_identity_err, float(id_err.max().item()))

                    # Candidate pool recall check (exact entity facet match o* in F_top(q))
                    f_ent = fb["facet_ent_id"].detach().cpu().numpy()
                    f_val = fb["facet_valid"].detach().cpu().numpy()
                    pair_to_act = np.full(num_pairs, -1, dtype=np.int64)
                    pair_to_act[act_p] = np.arange(act_p.size, dtype=np.int64)
                    act_for_q = pair_to_act[q2p_cpu]
                    valid_q_idx = np.nonzero(act_for_q >= 0)[0]
                    if valid_q_idx.size > 0:
                        rows_a = act_for_q[valid_q_idx]
                        o_gt = q_cpu[valid_q_idx, 2][:, None]
                        matches = (f_ent[rows_a] == o_gt) & f_val[rows_a]
                        cand_hit_q[valid_q_idx] = np.any(matches, axis=1)

                    # Channel-decoupled concentration spread across active facets per query
                    if "facet_eta" in fb and fb.get("precomputed_eta_comp") is not None:
                        eta_0_act = fb["precomputed_eta_comp"][fb["active_pairs"]].to(torch.float64)
                        f_eta = fb["facet_eta"].to(torch.float64)
                        f_v = fb["facet_valid"]
                        f_eid = fb["facet_ent_id"]
                        top_mask = f_v & (f_eid >= 0)
                        d_sq = math.sqrt(float(f_eta.size(-1)))
                        ukap_est = (f_eta - eta_0_act[:, None, :]).norm(dim=-1) / d_sq
                        ukap_max = ukap_est.masked_fill(~top_mask, -torch.inf).amax(dim=1)
                        ukap_min = ukap_est.masked_fill(~top_mask, torch.inf).amin(dim=1)
                        multi_top = top_mask.sum(dim=1) >= 2
                        if bool(multi_top.any().item()):
                            spread = (ukap_max[multi_top] - ukap_min[multi_top]).clamp_min(0.0)
                            channel_kappa_spread_list.append(spread.detach().cpu().numpy())

                has_facet_list.append(pair_has_facet[q2p_cpu])
                cand_hit_list.append(cand_hit_q)
                tier_weights_list.append(pair_tier[q2p_cpu])
                tail_has_res_list.append(pair_tail_res[q2p_cpu])

                if "query_tilting_beta" in aux:
                    tilted_beta_list.append(aux["query_tilting_beta"].detach().to(torch.float64).cpu().numpy())

                # Exact post-tilt TV empirical error vs theoretical bound on B_{r*} when composer is present
                comp = getattr(model, "inductive_composer", None)
                if (
                    comp is not None
                    and ent_state is not None
                    and fb is not None
                    and fb.get("precomputed_eta_tilt") is not None
                    and "evidence_log_kernel" in aux
                ):
                    snaps = list(global_history)[-comp.max_history_len :] if global_history else list(history_graphs)
                    log_k = aux["evidence_log_kernel"]
                    if len(snaps) > 0 and log_k.size(1) > 0:
                        k_det = log_k.exp().detach()
                        win_topo = comp.graph_index.get_window(
                            snaps,
                            ent_state.size(0),
                            model.num_rels,
                            log_k.size(1),
                            comp.max_history_len,
                            ent_state.device,
                            ent_state.dtype,
                            kernel=k_det,
                            mass_eps=comp.kernel_mass_eps,
                            max_basis_per_rel=comp.max_basis_per_rel,
                            use_role=True,
                            use_basis=False,
                            use_local=False,
                        )
                        if win_topo is not None and win_topo.get("role_topo") is not None:
                            rt = win_topo["role_topo"]
                            src_e, rel_e, dst_e, tau_e = win_topo["events"]
                            ew = k_det[rel_e, tau_e].to(torch.float64)
                            n_ur = int(rt["n_u"])
                            rd_w = ew.new_zeros(n_ur).index_add(0, rt["rd_inv"], ew)
                            u_rel_r = rt["u_rel"]
                            u_dst_r = rt["u_dst"]
                            rel_tot = ew.new_zeros(model.num_rels).index_add(0, u_rel_r, rd_w)
                            keep_top = torch.zeros(n_ur, device=ent_state.device, dtype=torch.bool)
                            if rt["top_idx"].numel() > 0:
                                keep_top[rt["top_idx"]] = True

                            pair_q = aux["_qual_pair_queries"]
                            eta_t_p = fb["precomputed_eta_tilt"].to(torch.float64)
                            ent_d = ent_state.to(torch.float64)
                            inv_sd = 1.0 / math.sqrt(float(ent_d.size(-1)))
                            p_rels = pair_q[:, 1]
                            uniq_r = torch.unique(p_rels)
                            tv_emp_p = np.full(num_pairs, np.nan, dtype=np.float64)
                            tv_bnd_p = np.full(num_pairs, np.nan, dtype=np.float64)
                            for r_id_t in uniq_r:
                                r_id = int(r_id_t.item())
                                z_r = float(rel_tot[r_id].item())
                                if z_r <= 0.0:
                                    continue
                                mask_u = u_rel_r == r_id
                                p_full = rd_w[mask_u] / z_r
                                keep_r = keep_top[mask_u]
                                eps_r = float(p_full[~keep_r].sum().item())
                                p_rows = torch.nonzero(p_rels == r_id, as_tuple=False).squeeze(-1)
                                eta_sub = eta_t_p[p_rows]
                                beta_sub = eta_sub.norm(dim=-1)
                                dots = (eta_sub @ ent_d[u_dst_r[mask_u]].T) * inv_sd
                                log_w = (p_full.clamp_min(1e-300).log())[None, :] + dots
                                w_full = F.softmax(log_w, dim=-1)
                                disc_post = w_full[:, ~keep_r].sum(dim=-1)
                                # Bound holds on S_d where ||e_hat_o||_2 = sqrt(d) => tilt ratio <= exp(2 * beta_tilt)
                                max_ent_rad = float((ent_d[u_dst_r[mask_u]].norm(dim=-1) * inv_sd).max().item())
                                exp_span = (2.0 * max_ent_rad * beta_sub).clamp(max=80.0).exp()
                                bnd = (eps_r * exp_span) / ((1.0 - eps_r) + eps_r * exp_span).clamp_min(1e-300)
                                tv_emp_p[p_rows.cpu().numpy()] = disc_post.detach().cpu().numpy()
                                tv_bnd_p[p_rows.cpu().numpy()] = bnd.detach().cpu().numpy()

                            q_emp = tv_emp_p[q2p_cpu]
                            q_bnd = tv_bnd_p[q2p_cpu]
                            valid_tv = np.isfinite(q_emp) & np.isfinite(q_bnd)
                            if np.any(valid_tv):
                                tilted_tv_emp_list.append(q_emp[valid_tv])
                                tilted_tv_bound_list.append(q_bnd[valid_tv])

                # Causal regime classification (both variant's own window and fixed reference window K_ref for paired horizon comparison!)
                times_own = global_history_times if global_history_times else history_times
                win_start_own = int(min(times_own)) if times_own else t_val
                if self.reference_window_len is not None:
                    dt_int = int(round(float(trainer.dataset_config.get("time_interval", 1.0))))
                    win_start_ref = t_val - int(self.reference_window_len) * max(dt_int, 1)
                else:
                    win_start_ref = win_start_own

                for s_i, r_i, o_i, t_i in q_cpu.tolist():
                    info_own = self.regime_evaluator.classify_query(int(s_i), int(r_i), int(o_i), int(t_i), win_start_own)
                    info_ref = self.regime_evaluator.classify_query(int(s_i), int(r_i), int(o_i), int(t_i), win_start_ref)
                    regimes_own_list.append(info_own["regime"])
                    regimes_ref_list.append(info_ref["regime"])
                    subj_seen_list.append(bool(info_ref["subject_seen"]))
        finally:
            for h in hooks:
                h.remove()
            for _lname, mod in rgcn_modules:
                mod.capture_transport_trace = prev_trace_flags[id(mod)]
                mod.last_transport_trace = None
            model.train(was_training)

        post_ranks = np.concatenate(post_ranks_list) if post_ranks_list else np.empty(0, dtype=np.float64)
        base_ranks = np.concatenate(base_ranks_list) if base_ranks_list else np.empty(0, dtype=np.float64)
        rel_ranks = np.concatenate(rel_ranks_list) if rel_ranks_list else np.empty(0, dtype=np.float64)
        query_keys = np.concatenate(query_keys_list, axis=0) if query_keys_list else np.empty((0, 4), dtype=np.int64)
        has_facet = np.concatenate(has_facet_list) if has_facet_list else np.empty(0, dtype=bool)
        cand_hit = np.concatenate(cand_hit_list) if cand_hit_list else np.empty(0, dtype=bool)
        base_util = np.concatenate(base_util_list) if base_util_list else np.empty(0, dtype=np.float64)
        tier_weights = np.concatenate(tier_weights_list, axis=0) if tier_weights_list else np.empty((0, 5), dtype=np.float64)
        tail_has_res = np.concatenate(tail_has_res_list) if tail_has_res_list else np.empty(0, dtype=bool)

        regimes_ref = np.asarray(regimes_ref_list, dtype=object)
        regimes_own = np.asarray(regimes_own_list, dtype=object)
        subj_seen = np.asarray(subj_seen_list, dtype=bool)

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

        rr_post = 1.0 / post_ranks if post_ranks.size > 0 else np.empty(0, dtype=np.float64)
        rr_base = 1.0 / base_ranks if base_ranks.size > 0 else np.empty(0, dtype=np.float64)
        rr_rel = 1.0 / rel_ranks if rel_ranks.size > 0 else np.empty(0, dtype=np.float64)

        def _subset_summary(mask: np.ndarray) -> dict[str, float]:
            cnt = int(np.sum(mask))
            if cnt == 0:
                return {
                    "count": 0,
                    "share": 0.0,
                    "post_mrr": float("nan"),
                    "post_mrr_se": float("nan"),
                    "base_mrr": float("nan"),
                    "hits@1": float("nan"),
                    "hits@3": float("nan"),
                    "hits@10": float("nan"),
                    "cand_recall": float("nan"),
                    "facet_coverage": float("nan"),
                }
            rk_sub = post_ranks[mask]
            rr_sub = rr_post[mask]
            se = float(np.std(rr_sub, ddof=1) / math.sqrt(float(cnt))) if cnt > 1 else 0.0
            return {
                "count": cnt,
                "share": float(cnt) / float(max(num_evaluated_queries, 1)),
                "post_mrr": float(np.mean(rr_sub)),
                "post_mrr_se": se,
                "base_mrr": float(np.mean(rr_base[mask])),
                "hits@1": float(np.mean(rk_sub <= 1.0)),
                "hits@3": float(np.mean(rk_sub <= 3.0)),
                "hits@10": float(np.mean(rk_sub <= 10.0)),
                "cand_recall": float(np.mean(cand_hit[mask])),
                "facet_coverage": float(np.mean(has_facet[mask])),
            }

        by_regime_ref: dict[str, dict[str, float]] = {}
        by_regime_own: dict[str, dict[str, float]] = {}
        active_post_mrrs: list[float] = []
        active_base_mrrs: list[float] = []
        for reg in self.REGIME_ORDER:
            m_ref = regimes_ref == reg
            m_own = regimes_own == reg
            s_ref = _subset_summary(m_ref)
            by_regime_ref[reg] = s_ref
            by_regime_own[reg] = _subset_summary(m_own)
            if s_ref["count"] > 0:
                active_post_mrrs.append(s_ref["post_mrr"])
                active_base_mrrs.append(s_ref["base_mrr"])

        is_repeat_ref = np.isin(regimes_ref, ["repeat_in_window", "repeat_out_window"])
        groups_ref = {
            "all": _subset_summary(np.ones(num_evaluated_queries, dtype=bool)),
            "repeat_all": _subset_summary(is_repeat_ref),
            "inductive_all (non-repeat)": _subset_summary(~is_repeat_ref),
            "unseen_pair (seen_subject)": _subset_summary((regimes_ref == "unseen_pair") & subj_seen),
            "unseen_pair (cold_subject)": _subset_summary((regimes_ref == "unseen_pair") & (~subj_seen)),
        }

        eq_rms_pre = math.sqrt(sum_sq_lat_pre / valid_eq_instances) if valid_eq_instances > 0 else float("nan")
        eq_rms_post = math.sqrt(sum_sq_lat_post / valid_eq_instances) if valid_eq_instances > 0 else float("nan")
        tilted_beta_arr = np.concatenate(tilted_beta_list) if tilted_beta_list else np.empty(0, dtype=np.float64)
        tv_emp_arr = np.concatenate(tilted_tv_emp_list) if tilted_tv_emp_list else np.empty(0, dtype=np.float64)
        tv_bnd_arr = np.concatenate(tilted_tv_bound_list) if tilted_tv_bound_list else np.empty(0, dtype=np.float64)
        eta_diff_arr = np.concatenate(eta_perp_diff_list) if eta_perp_diff_list else np.empty(0, dtype=np.float64)
        kap_spread_arr = (
            np.concatenate(channel_kappa_spread_list) if channel_kappa_spread_list else np.empty(0, dtype=np.float64)
        )

        ind_mask = ~is_repeat_ref
        non_copy_ind_mask = np.isin(regimes_ref, ["new_tail", "unseen_pair"])
        nt_mask = regimes_ref == "new_tail"

        mechanistic_proofs = {
            "post_mrr": groups_ref["all"]["post_mrr"],
            "base_mrr": groups_ref["all"]["base_mrr"],
            "macro_post_mrr": float(np.mean(active_post_mrrs)) if active_post_mrrs else float("nan"),
            "macro_base_mrr": float(np.mean(active_base_mrrs)) if active_base_mrrs else float("nan"),
            "active_regimes_count": len(active_post_mrrs),
            "rel_filter_mrr": float(np.mean(rr_rel)) if rr_rel.size > 0 else float("nan"),
            "standalone_post_nll": post_nll_sum / float(max(num_evaluated_queries, 1)),
            "standalone_base_nll": base_nll_sum / float(max(num_evaluated_queries, 1)),
            "base_utilization_u0": float(np.mean(base_util)) if base_util.size > 0 else float("nan"),
            "max_candidate_norm_sd_err": max_candidate_norm_sd_err,
            "eq_rms_lat_pre_deg": eq_rms_pre,
            "eq_rms_lat_post_deg": eq_rms_post,
            "eq_max_abs_cos_post": max_eq_abs_cos_post if valid_eq_instances > 0 else float("nan"),
            "eq_valid_msg_instances": valid_eq_instances,
            "eq_excluded_zero_msg_instances": excluded_zero_msg,
            "pt_max_dst_abs_cos": max_pt_dst_abs_cos if pt_valid_instances > 0 else float("nan"),
            "pt_max_isometry_rel_err": max_pt_isometry_rel_err if pt_valid_instances > 0 else float("nan"),
            "pt_near_antipodal_instances": pt_near_antipodal_instances,
            "pt_valid_msg_instances": pt_valid_instances,
            "kernel_pairwise_tv_mean": float(np.mean(kernel_tv_list)) if kernel_tv_list else 0.0,
            "pi_prior_post_l1_mean": float(np.mean(pi_prior_post_l1_list)) if pi_prior_post_l1_list else 0.0,
            "facet_active_coverage": float(np.mean(has_facet)) if has_facet.size > 0 else 0.0,
            "all_cand_recall": groups_ref["all"]["cand_recall"],
            "inductive_cand_recall": float(np.mean(cand_hit[ind_mask])) if np.any(ind_mask) else float("nan"),
            "non_copy_inductive_cand_recall": (
                float(np.mean(cand_hit[non_copy_ind_mask])) if np.any(non_copy_ind_mask) else float("nan")
            ),
            "new_tail_cand_recall": float(np.mean(cand_hit[nt_mask])) if np.any(nt_mask) else float("nan"),
            "cold_subject_mrr": groups_ref["unseen_pair (cold_subject)"]["post_mrr"],
            "same_channel_prior_mass": float(np.mean(tier_weights[:, 1])) if tier_weights.size > 0 else 0.0,
            "cross_channel_prior_mass": float(np.mean(tier_weights[:, 2])) if tier_weights.size > 0 else 0.0,
            "peer_channel_prior_mass": float(np.mean(tier_weights[:, 3])) if tier_weights.size > 0 else 0.0,
            "range_channel_prior_mass": float(np.mean(tier_weights[:, 4])) if tier_weights.size > 0 else 0.0,
            "eta_perp_deflation_norm_mean": float(np.mean(eta_diff_arr)) if eta_diff_arr.size > 0 else 0.0,
            "query_tilting_beta_mean": float(np.mean(tilted_beta_arr)) if tilted_beta_arr.size > 0 else float("nan"),
            "tilted_tv_emp_median": float(np.median(tv_emp_arr)) if tv_emp_arr.size > 0 else float("nan"),
            "tilted_tv_bound_median": float(np.median(tv_bnd_arr)) if tv_bnd_arr.size > 0 else float("nan"),
            "tilted_tv_bound_verified": bool(np.all(tv_emp_arr <= tv_bnd_arr + 1e-9)) if tv_emp_arr.size > 0 else True,
            "channel_kappa_spread": float(np.mean(kap_spread_arr)) if kap_spread_arr.size > 0 else 0.0,
            "tail_residual_query_share": float(np.mean(tail_has_res)) if tail_has_res.size > 0 else 0.0,
            "max_tail_shrinkage_identity_err": max_tail_identity_err,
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
            "mechanistic_proofs": mechanistic_proofs,
            "_per_query": {
                "query_keys": query_keys,
                "rr_post": rr_post,
                "rr_base": rr_base,
                "rr_rel": rr_rel,
                "regimes_ref": regimes_ref,
                "subj_seen": subj_seen,
            },
        }


class AblationStudyRunner:
    """End-to-end ceteris paribus ablation runner, statistical proof verifier, and LaTeX/figure exporter."""

    def __init__(
        self,
        model_cls: Any,
        dataset_cls: Any,
        base_model_config: dict[str, Any],
        base_train_config: dict[str, Any],
        base_dataset_config: dict[str, Any],
        *,
        save_root: str = "SAVE/ablations",
        seed: int = 42,
    ):
        self.model_cls = model_cls
        self.dataset_cls = dataset_cls
        self.base_model_config = copy.deepcopy(base_model_config)
        self.base_train_config = copy.deepcopy(base_train_config)
        self.base_dataset_config = copy.deepcopy(base_dataset_config)
        self.save_root = str(save_root)
        self.seed = int(seed)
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
        resume: bool = True,
        train_variants: bool = True,
        max_train_epochs: Optional[int] = None,
        max_eval_batches: Optional[int] = None,
        num_bootstrap: int = 2000,
        show_progress: bool = False,
        cons_log: bool = True,
        out_dir: Optional[str] = None,
    ) -> dict[str, Any]:
        suite = list(specs) if specs is not None else build_ablation_suite(preset)
        if not suite:
            raise ValueError("Ablation suite must contain at least one AblationSpec.")

        ds_name = str(self.base_dataset_config.get("dataset", "TKG"))
        exp_dir = Path(out_dir or os.path.join(self.save_root, ds_name))
        exp_dir.mkdir(parents=True, exist_ok=True)

        # Build canonical reference regime classifier using base dataset config (fixed K_ref = max_global_len)
        _, _, ref_test_ds, ref_ds_cfg, _, _ = self._get_splits_and_filters(self.base_dataset_config)
        ref_regime_eval = HistoricalRegimeEvaluator(ref_test_ds)
        ref_window_len = int(ref_ds_cfg.get("max_global_len", 16))

        variant_results: dict[str, dict[str, Any]] = {}
        per_query_store: dict[str, dict[str, Any]] = {}

        ref_spec = next((s for s in suite if s.is_reference), suite[0])
        ordered_specs = [ref_spec] + [s for s in suite if s.variant_id != ref_spec.variant_id]

        for spec in ordered_specs:
            m_cfg = _deep_update(self.base_model_config, spec.model_overrides)
            t_cfg = _deep_update(self.base_train_config, spec.train_overrides)
            d_cfg = _deep_update(self.base_dataset_config, spec.dataset_overrides)
            if max_train_epochs is not None:
                t_cfg["max_epochs"] = int(max_train_epochs)

            variant_dir = exp_dir / spec.variant_id
            t_cfg["save_dir"] = str(variant_dir)

            train_ds, val_ds, test_ds, d_cfg_resolved, ent_ans, rel_ans = self._get_splits_and_filters(d_cfg)
            bs = int(t_cfg.get("batch_size", 1))
            train_loader = train_ds.get_loader(batch_size=bs)
            val_loader = val_ds.get_loader(batch_size=bs) if val_ds is not None else None
            test_loader = test_ds.get_loader(batch_size=bs)

            set_deterministic_seed(self.seed)
            model = self.model_cls.from_config(
                model_config=m_cfg,
                dataset_config=d_cfg_resolved,
                num_nodes=train_ds.num_nodes,
                num_rels=train_ds.num_rels,
            )

            logger = Logger(save_dir=str(variant_dir), version="run", cons_log=cons_log)
            try:
                trainer = Trainer(model, logger, m_cfg, t_cfg, d_cfg_resolved)
                trainer.save_configs()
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
                    set_deterministic_seed(self.seed)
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

            per_query = eval_out.pop("_per_query")
            per_query_store[spec.variant_id] = per_query

            variant_results[spec.variant_id] = {
                "spec": asdict(spec),
                "num_params": int(model.get_params()),
                "loaded_existing_checkpoint": loaded_existing,
                "epochs_ran": len(train_history.get("train", [])),
                "best_val_loss": float(min(train_history["val"])) if train_history.get("val") else float("nan"),
                **eval_out,
            }

        # Exact same-population paired statistical tests against reference variant
        ref_pq = per_query_store[ref_spec.variant_id]
        ref_keys = ref_pq["query_keys"]
        ref_rr_post = ref_pq["rr_post"]
        ref_rr_base = ref_pq["rr_base"]
        ref_regimes = ref_pq["regimes_ref"]
        ref_subj_seen = ref_pq["subj_seen"]
        is_rep = np.isin(ref_regimes, ["repeat_in_window", "repeat_out_window"])

        paired_masks: dict[str, np.ndarray] = {
            "all": np.ones(ref_rr_post.size, dtype=bool),
            "repeat_in_window": ref_regimes == "repeat_in_window",
            "repeat_out_window": ref_regimes == "repeat_out_window",
            "cross_relation": ref_regimes == "cross_relation",
            "new_tail": ref_regimes == "new_tail",
            "unseen_pair": ref_regimes == "unseen_pair",
            "inductive_all (non-repeat)": ~is_rep,
            "unseen_pair (seen_subject)": (ref_regimes == "unseen_pair") & ref_subj_seen,
            "unseen_pair (cold_subject)": (ref_regimes == "unseen_pair") & (~ref_subj_seen),
        }

        for spec in suite:
            vid = spec.variant_id
            vpq = per_query_store[vid]
            if not np.array_equal(vpq["query_keys"], ref_keys):
                raise RuntimeError(
                    f"Same-population query alignment violation between '{vid}' and '{ref_spec.variant_id}'!"
                )
            paired_stats: dict[str, Any] = {}
            for pop_name, mask in paired_masks.items():
                paired_stats[pop_name] = paired_bootstrap_test(
                    vpq["rr_post"][mask],
                    ref_rr_post[mask],
                    num_bootstrap=num_bootstrap,
                    seed=self.seed,
                )
            paired_stats["standalone_base_all"] = paired_bootstrap_test(
                vpq["rr_base"],
                ref_rr_base,
                num_bootstrap=num_bootstrap,
                seed=self.seed,
            )
            ref_macro = variant_results[ref_spec.variant_id]["mechanistic_proofs"]["macro_post_mrr"]
            var_macro = variant_results[vid]["mechanistic_proofs"]["macro_post_mrr"]
            paired_stats["macro_post_mrr_delta"] = float(var_macro - ref_macro)
            variant_results[vid]["paired_vs_reference"] = paired_stats

        suite_report = {
            "dataset": ds_name,
            "seed": self.seed,
            "reference_variant_id": ref_spec.variant_id,
            "variant_order": [s.variant_id for s in suite],
            "variants": variant_results,
        }

        # Persist JSON, Markdown, CSV, and LaTeX artifacts
        json_path = exp_dir / "ablation_report.json"
        md_path = exp_dir / "ablation_summary.md"
        tex_path = exp_dir / "ablation_table.tex"
        csv_path = exp_dir / "ablation_summary.csv"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(suite_report, f, indent=2)
        md_text = format_ablation_markdown(suite_report)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text)
        tex_text = format_ablation_latex(suite_report)
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(tex_text)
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
    """Format full regime-stratified & mechanistic proof Markdown table adhering to AGENTS.md."""
    ref_id = suite_report["reference_variant_id"]
    ref_res = suite_report["variants"][ref_id]
    cov = ref_res["coverage"]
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
        f"# RELATE Ceteris Paribus Ablation & Mechanistic Proof Report — `{suite_report['dataset']}`",
        f"- **Evaluation Scope**: {split_tag} | Seed: `{suite_report['seed']}`",
        (
            f"- **Regime Counts**: `repeat_in_window`={reg_counts['repeat_in_window']:,}, "
            f"`repeat_out_window`={reg_counts['repeat_out_window']:,}, "
            f"`cross_relation`={reg_counts['cross_relation']:,}, "
            f"`new_tail`={reg_counts['new_tail']:,}, "
            f"`unseen_pair`={reg_counts['unseen_pair']:,} "
            f"(`seen_subj`={int(ref_res['groups']['unseen_pair (seen_subject)']['count']):,}, "
            f"`cold_subj`={int(ref_res['groups']['unseen_pair (cold_subject)']['count']):,})"
        ),
        "",
        "## 1. Overall & Regime-Stratified Paired Ranking Comparison",
        (
            "| Variant | Params | Micro MRR | Delta Micro (p) | Macro MRR | Base P0 MRR | "
            "Rep-In | Cross-Rel | New-Tail | Unseen (Seen / Cold) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for vid in suite_report["variant_order"]:
        res = suite_report["variants"][vid]
        sp = res["spec"]
        mp = res["mechanistic_proofs"]
        by_r = res["by_regime_reference_window"]
        grps = res["groups"]
        p_all = res["paired_vs_reference"]["all"]
        is_ref = bool(sp["is_reference"])

        delta_str = (
            "Ref."
            if is_ref
            else f"{_fmt_num(p_all['delta'], '+.4f')}{_sig_marker(p_all['p_value'], False)} (p={_fmt_num(p_all['p_value'], '.3f')})"
        )
        unseen_str = (
            f"{_fmt_num(by_r['unseen_pair']['post_mrr'])} "
            f"({_fmt_num(grps['unseen_pair (seen_subject)']['post_mrr'])} / "
            f"{_fmt_num(grps['unseen_pair (cold_subject)']['post_mrr'])})"
        )
        lines.append(
            f"| `{vid}` {sp['display_name']} | {res['num_params']:,} | "
            f"{_fmt_num(mp['post_mrr'])} | {delta_str} | "
            f"{_fmt_num(mp['macro_post_mrr'])} | {_fmt_num(mp['base_mrr'])} | "
            f"{_fmt_num(by_r['repeat_in_window']['post_mrr'])} | "
            f"{_fmt_num(by_r['cross_relation']['post_mrr'])} | "
            f"{_fmt_num(by_r['new_tail']['post_mrr'])} | {unseen_str} |"
        )

    if small_n_notes:
        lines.append("")
        lines.append(f"*Note: Small-sample regimes (n < 50): {', '.join(small_n_notes)}; interpret with paired SE.*")

    lines.extend(
        [
            "",
            "## 2. Direct Mechanistic Proof Ledger (Native Forward Tensor Invariants)",
            (
                "| Variant | Primary Proof Metric | Observed Value | Norm Err | Eq Lat Post (deg) | "
                "PT Max Cos | Kernel TV | Dir L1 | Ind CandRec | Tilt beta / TV Bound |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for vid in suite_report["variant_order"]:
        res = suite_report["variants"][vid]
        sp = res["spec"]
        mp = res["mechanistic_proofs"]
        pkey = sp["primary_proof_metric"]
        pval = mp.get(pkey, float("nan"))
        tilt_str = f"{_fmt_num(mp['query_tilting_beta_mean'], '.3f')} / {_fmt_num(mp['tilted_tv_bound_median'], '.4f')}"
        lines.append(
            f"| `{vid}` | `{pkey}` | {_fmt_num(pval, '.4g')} | "
            f"{_fmt_num(mp['max_candidate_norm_sd_err'], '.2e')} | "
            f"{_fmt_num(mp['eq_rms_lat_post_deg'], '.2e')} | "
            f"{_fmt_num(mp['pt_max_dst_abs_cos'], '.2e')} | "
            f"{_fmt_num(mp['kernel_pairwise_tv_mean'], '.3f')} | "
            f"{_fmt_num(mp['pi_prior_post_l1_mean'], '.3f')} | "
            f"{_fmt_num(mp['inductive_cand_recall'] * 100.0, '.1f')}% | "
            f"{tilt_str} |"
        )

    return "\n".join(lines) + "\n"


def format_ablation_latex(suite_report: dict[str, Any]) -> str:
    """Export publication-grade LaTeX booktabs table with paired statistical significance."""
    ref_id = suite_report["reference_variant_id"]
    ref_res = suite_report["variants"][ref_id]
    cov = ref_res["coverage"]
    scope_caption = (
        f"Full Test Split ($N = {cov['evaluated_queries']:,}$, 100\\% coverage)"
        if cov["full_test_verified"]
        else f"Partial Test Evaluation ($N = {cov['evaluated_queries']:,}$)"
    )

    def _tex_escape(s: str) -> str:
        out = (
            s.replace("\\", "\\textbackslash{}")
            .replace("%", "\\%")
            .replace("&", "\\&")
            .replace("R^d", "@@RD@@")
            .replace("P_0", "@@P0@@")
            .replace("pi_0", "@@PI0@@")
            .replace("kappa_q", "@@KQ@@")
            .replace("F_tail", "@@FTAIL@@")
            .replace("eta_perp", "@@ETAP@@")
            .replace("lambda_r = 0", "@@LAM0@@")
            .replace("gamma = 0", "@@GAM0@@")
        )
        out = out.replace("_", "\\_")
        return (
            out.replace("@@RD@@", "$\\mathbb{R}^d$")
            .replace("@@P0@@", "$P_0$")
            .replace("@@PI0@@", "$\\pi_0$")
            .replace("@@KQ@@", "$\\kappa_q$")
            .replace("@@FTAIL@@", "$\\mathcal{F}_{\\mathrm{tail}}$")
            .replace("@@ETAP@@", "$\\eta_\\perp$")
            .replace("@@LAM0@@", "$\\lambda_r = 0$")
            .replace("@@GAM0@@", "$\\gamma = 0$")
        )

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Ceteris paribus ablation study on \\texttt{{{suite_report['dataset']}}} ({scope_caption}). "
        "$\\Delta$\\,MRR denotes exact same-population paired differences vs.\\ Full RELATE "
        "($^*p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$ via 2,000-sample paired bootstrap).}",
        "\\label{tab:relate_ablation}",
        "\\small",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Group & Variant & Micro MRR & $\\Delta$\\,MRR & Macro MRR & Base $P_0$ & Rep-In & New-Tail & Unseen \\\\",
        "\\midrule",
    ]

    last_grp = None
    for vid in suite_report["variant_order"]:
        res = suite_report["variants"][vid]
        sp = res["spec"]
        mp = res["mechanistic_proofs"]
        by_r = res["by_regime_reference_window"]
        p_all = res["paired_vs_reference"]["all"]
        grp = sp["contribution_group"]
        if last_grp is not None and grp != last_grp:
            lines.append("\\midrule")
        last_grp = grp

        is_ref = bool(sp["is_reference"])
        stars = _sig_marker(p_all["p_value"], is_ref)
        star_tex = f"$^{{{stars}}}$" if stars else ""
        delta_tex = "---" if is_ref else f"{_fmt_num(p_all['delta'], '+.4f')}{star_tex}"

        lines.append(
            f"{_tex_escape(grp)} & {_tex_escape(sp['display_name'])} & "
            f"{_fmt_num(mp['post_mrr'], '.4f', '--')} & {delta_tex} & "
            f"{_fmt_num(mp['macro_post_mrr'], '.4f', '--')} & "
            f"{_fmt_num(mp['base_mrr'], '.4f', '--')} & "
            f"{_fmt_num(by_r['repeat_in_window']['post_mrr'], '.4f', '--')} & "
            f"{_fmt_num(by_r['new_tail']['post_mrr'], '.4f', '--')} & "
            f"{_fmt_num(by_r['unseen_pair']['post_mrr'], '.4f', '--')} \\\\"
        )

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    return "\n".join(lines) + "\n"


def export_ablation_csv(suite_report: dict[str, Any], csv_path: str) -> None:
    import csv

    fieldnames = [
        "variant_id",
        "display_name",
        "contribution_group",
        "num_params",
        "full_test_verified",
        "evaluated_queries",
        "post_mrr",
        "delta_post_mrr",
        "delta_se",
        "p_value",
        "macro_post_mrr",
        "base_mrr",
        "rel_filter_mrr",
        "repeat_in_window_mrr",
        "repeat_out_window_mrr",
        "cross_relation_mrr",
        "new_tail_mrr",
        "unseen_pair_mrr",
        "unseen_seen_subject_mrr",
        "unseen_cold_subject_mrr",
        "primary_proof_metric",
        "primary_proof_value",
        "max_candidate_norm_sd_err",
        "eq_rms_lat_post_deg",
        "pt_max_dst_abs_cos",
        "kernel_pairwise_tv_mean",
        "pi_prior_post_l1_mean",
        "inductive_cand_recall",
        "query_tilting_beta_mean",
        "tilted_tv_bound_median",
        "base_utilization_u0",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for vid in suite_report["variant_order"]:
            res = suite_report["variants"][vid]
            sp = res["spec"]
            mp = res["mechanistic_proofs"]
            by_r = res["by_regime_reference_window"]
            grps = res["groups"]
            p_all = res["paired_vs_reference"]["all"]
            pkey = sp["primary_proof_metric"]
            writer.writerow(
                {
                    "variant_id": vid,
                    "display_name": sp["display_name"],
                    "contribution_group": sp["contribution_group"],
                    "num_params": res["num_params"],
                    "full_test_verified": res["coverage"]["full_test_verified"],
                    "evaluated_queries": res["coverage"]["evaluated_queries"],
                    "post_mrr": mp["post_mrr"],
                    "delta_post_mrr": p_all["delta"],
                    "delta_se": p_all["se_delta"],
                    "p_value": p_all["p_value"],
                    "macro_post_mrr": mp["macro_post_mrr"],
                    "base_mrr": mp["base_mrr"],
                    "rel_filter_mrr": mp["rel_filter_mrr"],
                    "repeat_in_window_mrr": by_r["repeat_in_window"]["post_mrr"],
                    "repeat_out_window_mrr": by_r["repeat_out_window"]["post_mrr"],
                    "cross_relation_mrr": by_r["cross_relation"]["post_mrr"],
                    "new_tail_mrr": by_r["new_tail"]["post_mrr"],
                    "unseen_pair_mrr": by_r["unseen_pair"]["post_mrr"],
                    "unseen_seen_subject_mrr": grps["unseen_pair (seen_subject)"]["post_mrr"],
                    "unseen_cold_subject_mrr": grps["unseen_pair (cold_subject)"]["post_mrr"],
                    "primary_proof_metric": pkey,
                    "primary_proof_value": mp.get(pkey, float("nan")),
                    "max_candidate_norm_sd_err": mp["max_candidate_norm_sd_err"],
                    "eq_rms_lat_post_deg": mp["eq_rms_lat_post_deg"],
                    "pt_max_dst_abs_cos": mp["pt_max_dst_abs_cos"],
                    "kernel_pairwise_tv_mean": mp["kernel_pairwise_tv_mean"],
                    "pi_prior_post_l1_mean": mp["pi_prior_post_l1_mean"],
                    "inductive_cand_recall": mp["inductive_cand_recall"],
                    "query_tilting_beta_mean": mp["query_tilting_beta_mean"],
                    "tilted_tv_bound_median": mp["tilted_tv_bound_median"],
                    "base_utilization_u0": mp["base_utilization_u0"],
                }
            )


def plot_ablation_summary(
    suite_report: dict[str, Any],
    *,
    save_path: Optional[str] = None,
    theme: str = "light",
    dpi: int = 300,
) -> plt.Figure:
    """Render clean 2D publication-grade paired ablation figure (`light` & `dark` themes).

    Panel (a): Same-population paired Micro-MRR & Inductive (non-repeat) MRR differences `Delta MRR (± 95% CI)`.
    Panel (b): Standalone Spherical Base `P_0` MRR vs. Full Mixture `P_post` MRR across variants.
    """
    is_dark = theme.strip().lower() == "dark"
    bg = "#121418" if is_dark else "#FFFFFF"
    fg = "#EAECEF" if is_dark else "#1A1D21"
    muted = "#9AA4B2" if is_dark else "#5C6672"
    grid_c = "#2A303C" if is_dark else "#E5E8EC"

    group_colors = {
        "Reference": "#2E7D32" if not is_dark else "#66BB6A",
        "C1: Spherical Geometry": "#1565C0" if not is_dark else "#64B5F6",
        "C2: Relation Dynamics": "#6A1B9A" if not is_dark else "#BA68C8",
        "C3: Retrieval & Tilting": "#D84315" if not is_dark else "#FF8A65",
        "C4: Conjugate vMF & Loss": "#00838F" if not is_dark else "#4DD0E1",
        "E: Horizon Sensitivity": "#546E7A" if not is_dark else "#B0BEC5",
    }

    ref_id = suite_report["reference_variant_id"]
    non_ref_ids = [v for v in suite_report["variant_order"] if v != ref_id]
    all_ids = [ref_id, *non_ref_ids]
    n_rows = len(all_ids)

    cov = suite_report["variants"][ref_id]["coverage"]
    scope_tag = (
        f"Full Test Split (N={cov['evaluated_queries']:,})"
        if cov["full_test_verified"]
        else f"Partial Test Eval (N={cov['evaluated_queries']:,}, cov={_fmt_num(cov['eval_coverage']*100, '.1f')}%)"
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
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
    }

    fig_h = max(4.2, 0.34 * n_rows + 1.4)
    with mpl.rc_context(rc_overrides):
        fig, (ax_delta, ax_abs) = plt.subplots(
            1,
            2,
            figsize=(11.8, fig_h),
            sharey=True,
            constrained_layout=True,
            gridspec_kw={"width_ratios": [1.18, 1.0]},
        )

        y_pos = np.arange(n_rows, dtype=np.float64)
        short_labels: list[str] = []
        bar_colors: list[str] = []
        delta_all = np.zeros(n_rows, dtype=np.float64)
        err_low_all = np.zeros(n_rows, dtype=np.float64)
        err_high_all = np.zeros(n_rows, dtype=np.float64)
        delta_ind = np.zeros(n_rows, dtype=np.float64)
        post_mrrs = np.zeros(n_rows, dtype=np.float64)
        base_mrrs = np.zeros(n_rows, dtype=np.float64)

        for idx, vid in enumerate(all_ids):
            res = suite_report["variants"][vid]
            sp = res["spec"]
            mp = res["mechanistic_proofs"]
            grp = sp["contribution_group"]
            bar_colors.append(group_colors.get(grp, muted))

            lbl = (
                sp["display_name"]
                .replace("Euclidean R^d", r"Euclidean $\mathbb{R}^d$")
                .replace("Base P_0", r"Base $P_0$")
                .replace("Prior pi_0", r"Prior $\pi_0$")
                .replace("Shared kappa_q", r"Shared $\kappa_q$")
                .replace("Drop F_tail", r"Drop $\mathcal{F}_{\mathrm{tail}}$")
                .replace("Unbounded eta_perp", r"Unbounded $\eta_\perp$")
                .replace("gamma = 0", r"$\gamma = 0$")
                .replace("lambda_r = 0", r"$\lambda_r = 0$")
            )
            if len(lbl) > 58 and "$" not in lbl:
                lbl = lbl[:55] + "..."
            short_labels.append(f"[{vid.split('_')[0]}] {lbl}")

            p_micro = res["paired_vs_reference"]["all"]
            p_ind = res["paired_vs_reference"]["inductive_all (non-repeat)"]
            d_m = 0.0 if sp["is_reference"] else float(p_micro["delta"])
            ci_l = d_m if sp["is_reference"] else float(p_micro["ci95_low"])
            ci_h = d_m if sp["is_reference"] else float(p_micro["ci95_high"])
            delta_all[idx] = d_m if np.isfinite(d_m) else 0.0
            err_low_all[idx] = max(0.0, delta_all[idx] - ci_l) if np.isfinite(ci_l) else 0.0
            err_high_all[idx] = max(0.0, ci_h - delta_all[idx]) if np.isfinite(ci_h) else 0.0

            d_i = 0.0 if sp["is_reference"] else float(p_ind["delta"])
            delta_ind[idx] = d_i if np.isfinite(d_i) else np.nan
            post_mrrs[idx] = float(mp["post_mrr"]) if np.isfinite(mp["post_mrr"]) else 0.0
            base_mrrs[idx] = float(mp["base_mrr"]) if np.isfinite(mp["base_mrr"]) else 0.0

        # Panel (a): Paired Delta MRR
        ax_delta.axvline(0.0, color=fg, linewidth=0.9, linestyle="--", alpha=0.75, zorder=2)
        ax_delta.barh(
            y_pos - 0.14,
            delta_all,
            height=0.28,
            color=bar_colors,
            alpha=0.88,
            edgecolor="none",
            label=r"Paired $\Delta$ Micro-MRR (95% CI)",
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
                s=22,
                color="#FFB300" if is_dark else "#E65100",
                edgecolor=fg,
                linewidth=0.5,
                label=r"Paired $\Delta$ Inductive MRR",
                zorder=5,
            )

        ax_delta.set_yticks(y_pos)
        ax_delta.set_yticklabels(short_labels)
        ax_delta.invert_yaxis()
        ax_delta.grid(axis="x", color=grid_c, linewidth=0.6, zorder=1)
        ax_delta.set_xlabel(r"Same-population paired $\Delta\,\mathrm{MRR}$ vs. Full RELATE")
        ax_delta.set_title("(a) Paired ablation effect", loc="left", fontweight="bold")
        ax_delta.text(
            1.0,
            1.02,
            scope_tag,
            transform=ax_delta.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=muted,
            style="italic",
        )
        ax_delta.legend(loc="lower left", frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=7.5)

        # Panel (b): Standalone Base P_0 vs Mixture Posterior P_post
        ref_post = post_mrrs[0]
        ax_abs.axvline(ref_post, color=group_colors["Reference"], linewidth=0.9, linestyle=":", alpha=0.85, zorder=2)
        ax_abs.barh(
            y_pos - 0.15,
            base_mrrs,
            height=0.28,
            color="#90A4AE" if not is_dark else "#546E7A",
            alpha=0.85,
            label=r"Standalone Base $P_0$",
            zorder=3,
        )
        ax_abs.barh(
            y_pos + 0.15,
            post_mrrs,
            height=0.28,
            color=bar_colors,
            alpha=0.90,
            label=r"Mixture Posterior $P_{\mathrm{post}}$",
            zorder=3,
        )
        ax_abs.grid(axis="x", color=grid_c, linewidth=0.6, zorder=1)
        ax_abs.set_xlim(0.0, min(1.05, max(float(np.max(post_mrrs)) * 1.12, 0.2)))
        ax_abs.set_xlabel("Filtered Entity MRR")
        ax_abs.set_title(r"(b) Base $P_0$ vs. Mixture $P_{\mathrm{post}}$", loc="left", fontweight="bold")
        ax_abs.text(
            1.0,
            1.02,
            suite_report["dataset"],
            transform=ax_abs.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=muted,
            style="italic",
        )
        ax_abs.legend(loc="lower right", frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=7.5)

        for ax in (ax_delta, ax_abs):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor=bg)
    return fig
