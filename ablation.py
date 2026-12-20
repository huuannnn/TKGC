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
import time
from typing import Any, Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from evaluation import (
    HistoricalRegimeEvaluator,
    RankingEvaluator,
    as_quad_tuples,
    build_filter_answers_from_quads,
    compute_filtered_ranks,
    compute_raw_ranks,
)
from logger import Logger
from losses import TrueAnswerMasker
from trainer import Trainer

# 5 diverse, widely separated prime / uncorrelated seeds across [10^1, 10^6)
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
    """Copy exact initial parameter tensors for all matching `(name, shape)` parameters.

    Guarantees identical starting coordinates for every shared weight matrix / embedding table
    even when module topology or instantiation order differs across ablation variants.
    """
    src_state = source_model.state_dict()
    tgt_state = target_model.state_dict()
    copied_tensors = 0
    copied_numel = 0
    with torch.no_grad():
        for name, tgt_tensor in tgt_state.items():
            src_tensor = src_state.get(name)
            if src_tensor is not None and src_tensor.shape == tgt_tensor.shape:
                tgt_tensor.copy_(src_tensor.to(device=tgt_tensor.device, dtype=tgt_tensor.dtype))
                copied_tensors += 1
                copied_numel += int(tgt_tensor.numel())
    return {"copied_tensors": copied_tensors, "copied_numel": copied_numel}


def measure_active_trainable_parameters(trainer: Trainer, sample_batch: Any) -> dict[str, int]:
    """Count total `requires_grad` parameters vs. parameters actually participating in the loss graph.

    Evaluates a non-mutating forward+backward probe on `sample_batch` (restoring `model.training`
    and clearing gradients in `finally:`) so inactive branches (e.g., `rel_normal_weight` when
    equatorial projection is disabled, `process_prior` under neural gating, or `rel_decoder` when
    `rel_weight == 0`) are transparently separated from active parameters.
    """
    model = trainer.model
    was_training = bool(model.training)
    total_trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    active_trainable = 0
    try:
        model.train()
        trainer.optimizer.zero_grad(set_to_none=True)
        ent_score, rel_score, target_quads = trainer._forward_batch(
            sample_batch, return_pair_only=True, sparse_loss_targets=True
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
                active_trainable += int(p.numel())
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

    @property
    def primary_proof_metric(self) -> str:
        return self.primary_evidence_metric


def build_ablation_suite(preset: str = "full") -> list[AblationSpec]:
    """Construct the systematic ablation matrix covering all RELATE mechanisms and reviewer controls.

    Presets:
      - `"full"`     : All 38 variants (`Reference` + Groups `A`, `B`, `C`, `D`, `E`)
      - `"core"`     : 35 fixed-window `(L=2, K=16)` architectural, retrieval, and objective variants (`A..D`)
      - `"geometry"` : `Reference` + 8-step Riemannian, Lie-product, Pullback Metric & Fisher-Bingham ladder (`A1..A8`)
      - `"dynamics"` : `Reference` + `2x2` relation-evolution/kernel factorial, neural gate & innovation counts (`B1`, `B1a`, `B1b`, `B2`, `B3`, `B4`)
      - `"channels"` : `Reference` + retrieval channels, tilting triad, sojourn/ortho split & detached coupling (`C1..C10`)
      - `"decoder"`  : `Reference` + single-vector pooling, concentration, tail triad & losses (`D0..D4`)
      - `"horizons"` : `Reference` + temporal horizon sensitivity (`E1..E3`)
    """
    ref = AblationSpec(
        variant_id="00_full_relate",
        display_name="RELATE (Full V8)",
        contribution_group="Reference",
        research_hypothesis=(
            "Unified spherical Riemannian evolution, causal innovation-driven Dirichlet soft-count lag kernels, "
            "pair-sojourn regime gating, channel-conditional conjugate tail compression, and complementary "
            "leave-in-window-repeat-out base supervision jointly improve extraction and induction."
        ),
        target_regimes=("all", "repeat_in_window", "cross_relation", "new_tail", "unseen_pair"),
        manipulation_check_metric="max_candidate_norm_sd_err",
        primary_evidence_metric="post_mrr",
        expected_mechanistic_signature=(
            "Candidate radius on S_d (~1e-7 err), zero polar message latitude, rho_transport = 1.0, beta_tilt < 1."
        ),
        is_reference=True,
    )

    # Group A: Geometric & Lie-Product Ladder: Ambient (A1) -> Euclidean+L2 (A4) -> Retraction (A2) -> +Equatorial (A3) -> Single-Sphere S_d (A5) -> w/o SU(2)^M Lie Action (A6) -> Full (S_4)^M Lie-Product RELATE
    group_a = [
        AblationSpec(
            variant_id="A1_euclidean_ambient",
            display_name="w/o Spherical Manifold (Unconstrained Ambient R^d)",
            contribution_group="C1: Spherical Geometry",
            research_hypothesis=(
                "Unconstrained Euclidean representations allow entity norm inflation (||e_o||_2 drift), "
                "confounding directional vMF scoring."
            ),
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="max_candidate_norm_sd_err",
            primary_evidence_metric="base_mrr",
            expected_mechanistic_signature="max_candidate_norm_sd_err > 0; hypothesized decrease in Base and Mixture MRR.",
            model_overrides={"spherical_manifold": False, "euclidean_l2_norm": False, "use_lie_group_product": False},
        ),
        AblationSpec(
            variant_id="A4_euclidean_l2_norm",
            display_name="Euclidean Evolution + Stepwise Clamped L2 Norm",
            contribution_group="C1: Spherical Geometry",
            research_hypothesis=(
                "Riemannian tangent-space gating, relation equatorial projection, and parallel transport provide "
                "geometric gains beyond cosine/vMF scoring and stepwise L2 normalization x <- proj_{S_d}(x + v)."
            ),
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="max_candidate_norm_sd_err",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature=(
                "Candidate norms remain on S_d (~1e-7 err), but lacks tangent gating, equatorial projection (eq_lat > 0), and PT."
            ),
            model_overrides={"spherical_manifold": False, "euclidean_l2_norm": True, "use_lie_group_product": False},
        ),
        AblationSpec(
            variant_id="A2_no_equatorial_proj",
            display_name="Spherical Retraction Only (w/o Equatorial Proj. & PT)",
            contribution_group="C1: Spherical Geometry",
            research_hypothesis=(
                "Comparing A2 against A3 isolates relation-conditioned equatorial projection Pi_{u_hat_r(t)}^perp "
                "(since Levi-Civita PT from T_{u_hat_r} S_d is naturally disabled when messages are not equatorial)."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="eq_rms_lat_post_deg",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature=(
                "eq_rms_lat_post_deg equals pre-projection latitude (> 0 deg); ambient messages projected directly onto T_{x_i} S_d."
            ),
            model_overrides={"use_equatorial_projection": False},
        ),
        AblationSpec(
            variant_id="A3_double_proj_no_pt",
            display_name="w/o Levi-Civita Parallel Transport (Double Projection)",
            contribution_group="C1: Spherical Geometry",
            research_hypothesis=(
                "Comparing A3 against Full RELATE isolates isometric Levi-Civita parallel transport "
                "Gamma_{u_hat_r -> x_hat_i} vs. double orthogonal projection Pi_{x_hat_i}^perp(Pi_{u_hat_r}^perp(z)), "
                "which attenuates equatorial message norms by rho_transport = ||Pi_{x_i}^perp(m)||_2 / ||m||_2 <= 1."
            ),
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="pt_rho_transport_mean",
            primary_evidence_metric="pt_rho_transport_mean",
            expected_mechanistic_signature=(
                "pt_rho_transport_mean < 1.0 (norm attenuation under double projection vs. exact 1.0000 under Levi-Civita PT)."
            ),
            model_overrides={"use_parallel_transport": False},
        ),
        AblationSpec(
            variant_id="A5_single_sphere_manifold",
            display_name="Single Homogeneous Sphere S_d (w/o (S_4)^M Product Sub-Spheres & Sub-Sphere Product-vMF)",
            contribution_group="C1: Spherical Geometry",
            research_hypothesis=(
                "Factorizing S_d into the Riemannian product manifold (S_4)^M subset S_d with sub-sphere Product-vMF "
                "concentrations kappa_{q,c}^{(m)} unlocks sparse sub-manifold selection across hundreds of relations at d=32."
            ),
            target_regimes=("all", "repeat_in_window", "cross_relation", "new_tail", "unseen_pair"),
            manipulation_check_metric="max_candidate_norm_sd_err",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature=(
                "Collapses M=8 sub-spheres into M=1 single sphere S_d (scalar per-channel kappa_{q,c}) at identical d=32."
            ),
            model_overrides={"subsphere_dim": 0},
        ),
        AblationSpec(
            variant_id="A6_no_lie_quaternion_action",
            display_name="w/o Non-Commutative SU(2)^M Lie Group Action & Quotient on (S_4)^M",
            contribution_group="C1: Spherical Geometry",
            research_hypothesis=(
                "Exploiting the closed Lie-group Hamilton action s *_H r and quotient s^* *_H o on (S_4)^M = (2 S^3)^M "
                "encodes asymmetric relational rotations and inverses in d=32 without re-normalization."
            ),
            target_regimes=("all", "cross_relation", "new_tail", "unseen_pair"),
            manipulation_check_metric="rel_filter_mrr",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature=(
                "Keeps (S_4)^M product manifold & Product-vMF while disabling SU(2)^M Hamilton pair action/quotient."
            ),
            model_overrides={"use_lie_group_product": False},
        ),
        AblationSpec(
            variant_id="A7_isotropic_product_metric",
            display_name="w/o Relation-Conditioned Pullback Metric g_{r,t} (Isotropic w_{r,m} = 1)",
            contribution_group="C1: Spherical Geometry",
            research_hypothesis=(
                "Relation-conditioned pullback metric g_{r,t} = sum_{m=1}^M w_{r,m}(t) g_{S_4} (sum_m w_{r,m} = M) "
                "re-weights intrinsic sub-sphere distances per relation while preserving exact ||Phi_{r,t}(e_o)||_2 = sqrt(d)."
            ),
            target_regimes=("all", "cross_relation", "new_tail", "unseen_pair"),
            manipulation_check_metric="base_mrr",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature=(
                "Fixes w_{r,m}(t) = 1 across all M=8 sub-spheres while keeping (S_4)^M, SU(2)^M, and Fisher-Bingham terms."
            ),
            model_overrides={"use_relation_pullback_metric": False},
        ),
        AblationSpec(
            variant_id="A8_no_fisher_bingham_quadratic",
            display_name="w/o Polar Fisher-Bingham Veronese Rank-104 Lift (Rank-32 Linear vMF Only)",
            contribution_group="C1: Spherical Geometry",
            research_hypothesis=(
                "Traceless quadratic Fisher-Bingham polar scoring sum_m beta_q^{(m)}(<p_r^{(m)}, e_o^{(m)}>^2 - 1) "
                "breaks the rank(Z) <= 32 bilinear ceiling up to rank 104 while keeping entity embeddings strictly in R^{32}."
            ),
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="base_mrr",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature=(
                "Removes 72-D Veronese quadratic lift, restricting component logit matrices Z to rank <= 32."
            ),
            model_overrides={"use_fisher_bingham_quadratic": False},
        ),
    ]

    # Group B: 2x2 Factorial on GlobalRelationDynamics + Dirichlet vs. Prior vs. Neural Softmax Gate
    group_b = [
        AblationSpec(
            variant_id="B1_no_global_dynamics",
            display_name="Static Relation R_base + Uniform Lag Kernel 1/H",
            contribution_group="C2: Relation Dynamics",
            research_hypothesis=(
                "Jointly disabling dynamic relation states R_hat(t) and adaptive lag kernels K_r(tau | t) "
                "(using 1/H over actual window length H <= K) degrades temporal recency and relation drift modeling."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="kernel_pairwise_tv_mean",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="kernel_pairwise_tv_mean = 0 and static R_base; hypothesized decrease in MRR.",
            model_overrides={"use_ratk": False},
        ),
        AblationSpec(
            variant_id="B1a_static_rel_adaptive_kernel",
            display_name="Static Relation R_base + Adaptive Lag Kernel K_r(tau|t)",
            contribution_group="C2: Relation Dynamics",
            research_hypothesis=(
                "2x2 Factorial Arm 1: Freezing downstream relation representations at R_base = proj_{S_d}(R_raw) "
                "while keeping GlobalRelationDynamics active for adaptive lag kernels K_r(tau | t) isolates R_hat(t) evolution."
            ),
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="rel_state_drift_deg_mean",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="rel_state_drift_deg_mean = 0 deg while kernel_pairwise_tv_mean > 0.",
            model_overrides={"use_ratk": True, "use_dynamic_rel_state": False, "use_adaptive_lag_kernel": True},
        ),
        AblationSpec(
            variant_id="B1b_dynamic_rel_uniform_kernel",
            display_name="Dynamic Relation R_hat(t) + Uniform Lag Kernel 1/H",
            contribution_group="C2: Relation Dynamics",
            research_hypothesis=(
                "2x2 Factorial Arm 2: Preserving dynamic relation evolution R_hat(t) while replacing K_r(tau | t) "
                "in retrieval/footprints with uniform 1/H isolates the contribution of learned multi-process lag kernels."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="kernel_pairwise_tv_mean",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="rel_state_drift_deg_mean > 0 deg while retrieval lag kernel is uniform 1/H.",
            model_overrides={"use_ratk": True, "use_dynamic_rel_state": True, "use_adaptive_lag_kernel": False},
        ),
        AblationSpec(
            variant_id="B2_prior_only_no_dirichlet",
            display_name="w/o Dirichlet Soft-Count Update (Static Prior pi_{r,0})",
            contribution_group="C2: Relation Dynamics",
            research_hypothesis=(
                "Online causal Negative-Binomial soft-count updates Dirichlet(alpha_r + n_hat_r(t)) adapt process "
                "weights pi_r(t) to active window dynamics beyond time-invariant relation priors pi_{r,0}."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="pi_prior_post_l1_mean",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="Intervention check: pi_prior_post_l1_mean = 0; tests predictive gain of online adaptation.",
            model_overrides={"use_dirichlet_posterior": False, "process_allocation_mode": "prior"},
        ),
        AblationSpec(
            variant_id="B3_neural_process_gate",
            display_name="Neural Softmax Process Gate (w/o NB Likelihood & Dirichlet)",
            contribution_group="C2: Relation Dynamics",
            research_hypothesis=(
                "Generative Negative-Binomial one-step count likelihood + Dirichlet soft-count posterior allocation "
                "outperforms a capacity-matched pure R^{3d} -> 4 neural softmax gate over identical 4-family kernels."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="pi_entropy_mean",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="Replaces NB-Dirichlet posterior with Softmax(MLP([e_id || h_level || h_drift])).",
            model_overrides={"process_allocation_mode": "neural_gate"},
        ),
        AblationSpec(
            variant_id="B4_raw_static_counts",
            display_name="Raw Static Persistence Edge Counts |E_{r,tau}| (w/o Symmetric Transition Filter)",
            contribution_group="C2: Relation Dynamics",
            research_hypothesis=(
                "Symmetric state-transition counts c_{r,tau}^Delta = |E_{r,tau} Delta E_{r,tau-1}| cancel frozen "
                "persistent edges while preserving overdispersed regime-shift bursts for NB-Dirichlet allocation."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="kernel_pairwise_tv_mean",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="Drives NB likelihood & Dirichlet soft-counts with raw snapshot counts |E_{r,tau}|.",
            model_overrides={"use_innovation_counts": False},
        ),
    ]

    # Group C: Multi-Channel Retrieval, Cold Anchoring, Ortho Split, Tilting Triad & Differentiable Coupling
    group_c = [
        AblationSpec(
            variant_id="C1_base_only_no_facets",
            display_name="w/o Historical/Inductive Facets (Standalone Base P_0)",
            contribution_group="C3: Retrieval & Tilting",
            research_hypothesis=(
                "Evaluates the overall contribution of historical and inductive memory facets on top of the "
                "context-enriched spherical compositional base expert P_0."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="facet_active_coverage",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="Intervention check: facet_active_coverage = 0%; Post MRR equals Base P_0 MRR.",
            model_overrides={"inductive_kwargs": {"use_memory_facets": False}},
        ),
        AblationSpec(
            variant_id="C2_local_1hop_only",
            display_name="Group Ablation: 1-Hop Copy Only (w/o Peer, Range & Roles)",
            contribution_group="C3: Retrieval & Tilting",
            research_hypothesis=(
                "Group-level control: 1-hop neighborhoods around s (Same + Cross) have a structural zero-recall "
                "ceiling on new_tail and unseen_pair where (s, o*) never interacted strictly before t."
            ),
            target_regimes=("new_tail", "unseen_pair", "unseen_pair (cold_subject)"),
            manipulation_check_metric="non_copy_inductive_cand_recall",
            primary_evidence_metric="inductive_mrr",
            expected_mechanistic_signature="Structural bound: non_copy_inductive_cand_recall = 0% on new_tail & unseen_pair.",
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
            research_hypothesis=(
                "1-hop cross-relation historical neighbors (s, r', o, tau) weighted by Markov transition T(r, r') "
                "support entity transfer on multi-relational subject-object pairs."
            ),
            target_regimes=("cross_relation", "all"),
            manipulation_check_metric="cross_channel_prior_mass",
            primary_evidence_metric="cross_relation_mrr",
            expected_mechanistic_signature="Intervention check: cross_channel_prior_mass = 0; tests cross_relation recall/MRR.",
            model_overrides={"inductive_kwargs": {"use_cross_channel": False}},
        ),
        AblationSpec(
            variant_id="C4_no_peer_bridge",
            display_name="w/o Bipartite Peer Co-Transition Bridge (Ch.2)",
            contribution_group="C3: Retrieval & Tilting",
            research_hypothesis=(
                "3-hop causal bipartite peer co-transitions (s, r') -> x <- (s', r') => (s', r) -> o retrieve "
                "subject-conditioned novel targets beyond marginal relation popularity."
            ),
            target_regimes=("new_tail", "unseen_pair (seen_subject)"),
            manipulation_check_metric="peer_channel_prior_mass",
            primary_evidence_metric="new_tail_mrr",
            expected_mechanistic_signature="Intervention check: peer_channel_prior_mass = 0; hypothesized drop in new_tail recall/MRR.",
            model_overrides={"inductive_kwargs": {"use_peer_bridge": False}},
        ),
        AblationSpec(
            variant_id="C5_no_range_basis",
            display_name="w/o Tilted Relation Range Basis (Ch.3)",
            contribution_group="C3: Retrieval & Tilting",
            research_hypothesis=(
                "Available-support relation target basis B_r supplies domain-consistent candidates when neither "
                "1-hop history nor peer co-transitions reach o*."
            ),
            target_regimes=("unseen_pair", "new_tail"),
            manipulation_check_metric="range_channel_prior_mass",
            primary_evidence_metric="unseen_pair_mrr",
            expected_mechanistic_signature="Intervention check: range_channel_prior_mass = 0; hypothesized drop on sparse unseen_pair.",
            model_overrides={"inductive_kwargs": {"use_range_basis": False}},
        ),
        AblationSpec(
            variant_id="C6_no_cold_anchoring",
            display_name="w/o Causal Cold-Subject Spherical Anchoring",
            contribution_group="C3: Retrieval & Tilting",
            research_hypothesis=(
                "Anchoring subjects unseen strictly < t onto proj_{S_d}(mu_sub(r)) mitigates unlearned embedding "
                "noise (reported separately for temporally cold < t subjects and strictly untrained subjects)."
            ),
            target_regimes=("unseen_pair (cold_subject)", "unseen_pair (untrained_subject)"),
            manipulation_check_metric="cold_subject_mrr",
            primary_evidence_metric="untrained_subject_mrr",
            expected_mechanistic_signature="Selective effect isolated to temporally cold (< t) and untrained subjects.",
            model_overrides={"inductive_kwargs": {"use_cold_subject_anchoring": False}},
        ),
        AblationSpec(
            variant_id="C7_no_repeat_ortho_tilting",
            display_name="w/o Repeat-Pole Orthogonal Deflation in Tilting",
            contribution_group="C3: Retrieval & Tilting",
            research_hypothesis=(
                "Projecting eta_0(q) orthogonal to the in-window same-relation mean pole Pi_{mu_hat_same(q)}^perp(eta_0(q)) "
                "prevents novel Peer/Range tilting from collapsing onto already-known 1-hop repeats."
            ),
            target_regimes=("new_tail", "repeat_in_window"),
            manipulation_check_metric="eta_perp_deflation_norm_mean",
            primary_evidence_metric="new_tail_mrr",
            expected_mechanistic_signature="eta_perp == eta_0 in novel-channel tilting while keeping sojourn vector in gate.",
            model_overrides={
                "inductive_kwargs": {
                    "use_repeat_orthogonal_tilting": False,
                    "use_repeat_orthogonal_gate_input": False,
                }
            },
        ),
        AblationSpec(
            variant_id="C7a_ortho_vec_in_gate",
            display_name="Replace Sojourn Gate Vector with Repeat-Orthogonal Vector eta_perp(q)",
            contribution_group="C3: Retrieval & Tilting",
            research_hypothesis=(
                "Scale-matched persistence-coherence sojourn vector mu_bar_same(q) + mean_{tau in L_same(q)} e_lag[tau] "
                "provides a cleaner regime-switching signal to scale_gate and conc_head than repeat-deflated residual eta_perp(q)."
            ),
            target_regimes=("new_tail", "repeat_in_window"),
            manipulation_check_metric="eta_perp_deflation_norm_mean",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="Feeds eta_perp(q) instead of same_sojourn_emb into scale_gate and conc_head.",
            model_overrides={
                "inductive_kwargs": {
                    "use_repeat_orthogonal_tilting": True,
                    "use_repeat_orthogonal_gate_input": True,
                }
            },
        ),
        AblationSpec(
            variant_id="C7b_no_sojourn_gate_vec",
            display_name="w/o Pair-Level Persistence Sojourn Vector in Gate & ConcHead",
            contribution_group="C3: Retrieval & Tilting",
            research_hypothesis=(
                "Isolates the contribution of the scale-matched persistence-coherence sojourn vector "
                "mu_bar_same(q) + mean_{tau in L_same(q)} e_lag[tau] beyond nearest-lag embedding e_lag[tau_min]."
            ),
            target_regimes=("new_tail", "repeat_in_window"),
            manipulation_check_metric="post_mrr",
            primary_evidence_metric="new_tail_mrr",
            expected_mechanistic_signature="Zeros out the 5th R^d persistence sojourn slot in scale_gate and conc_head.",
            model_overrides={
                "inductive_kwargs": {
                    "use_repeat_orthogonal_gate_input": False,
                    "use_sojourn_gate_input": False,
                }
            },
        ),
        AblationSpec(
            variant_id="C8_unbounded_raw_tilt",
            display_name="Unbounded Exponential Tilting (w/o Unit-Ball Contraction)",
            contribution_group="C3: Retrieval & Tilting",
            research_hypothesis=(
                "Tilting Triad Arm 1: Without unit-ball contraction eta_perp / sqrt(1 + ||eta_perp||_2^2), large "
                "||eta_perp||_2 loosens the conditional basis TV bound and can overwhelm historical frequency priors."
            ),
            target_regimes=("new_tail", "unseen_pair"),
            manipulation_check_metric="query_tilting_beta_mean",
            primary_evidence_metric="tilted_tv_bound_median",
            expected_mechanistic_signature="query_tilting_beta_mean unbounded (>= 0, often > 1 after training); looser TV bound.",
            model_overrides={"inductive_kwargs": {"use_exponential_tilting": True, "use_unit_ball_tilting": False}},
        ),
        AblationSpec(
            variant_id="C9_no_exponential_tilting",
            display_name="No Exponential Tilting (eta_tilt = 0, Historical Prior Only)",
            contribution_group="C3: Retrieval & Tilting",
            research_hypothesis=(
                "Tilting Triad Arm 2: Tests whether semantic query-aligned exponential tilting improves Peer/Range "
                "selection and weighting over pure kernel-weighted historical frequency priors P_tilde_r(o | t)."
            ),
            target_regimes=("new_tail", "unseen_pair"),
            manipulation_check_metric="query_tilting_beta_mean",
            primary_evidence_metric="inductive_mrr",
            expected_mechanistic_signature="Intervention check: query_tilting_beta_mean = 0; Peer/Range reduce to pure historical priors.",
            model_overrides={"inductive_kwargs": {"use_exponential_tilting": False}},
        ),
        AblationSpec(
            variant_id="C10_detached_retrieval_weights",
            display_name="Detached Retrieval Mass (Stop-Gradient sg(w_live))",
            contribution_group="C3: Retrieval & Tilting",
            research_hypothesis=(
                "Preserves exact forward numerical weights w_live while applying stop-gradient sg(w_live) during "
                "mass reconstruction, testing the benefit of end-to-end gradient coupling into K_r(tau|t) and eta_tilt."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="post_mrr",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="Identical forward pass at initialization; severs retrieval mass gradients during training.",
            model_overrides={"inductive_kwargs": {"detach_retrieval_weights": True}},
        ),
    ]

    # Group D: Multi-Facet Probability Mixture vs. Single Vector, Concentration, Tail Triad & Losses
    group_d = [
        AblationSpec(
            variant_id="D0_single_composed_vector",
            display_name="Single Composed Query Vector eta_single = sum_j alpha_j eta_{q,j}",
            contribution_group="C4: Conjugate vMF & Loss",
            research_hypothesis=(
                "Core multi-modality test: given identical retrieved candidates, concentrations, and weights alpha_j(q), "
                "probability-space vMF mixture sum_j alpha_j P_j(o|q) overcomes the unimodal spherical cap bottleneck "
                "of linear representation pooling P_single(o|q) = Softmax(<sum_j alpha_j eta_{q,j}, e_hat_o>/sqrt(d))."
            ),
            target_regimes=("all", "repeat_in_window", "new_tail"),
            manipulation_check_metric="facet_active_coverage",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="Uses 100% identical historical evidence & parameter count, collapsed into one vMF cap.",
            model_overrides={"inductive_kwargs": {"single_composed_vector_decoder": True}},
        ),
        AblationSpec(
            variant_id="D1_shared_concentration",
            display_name="w/o Channel-Decoupled Concentration (Shared Scalar kappa_q)",
            contribution_group="C4: Conjugate vMF & Loss",
            research_hypothesis=(
                "Channel-decoupled sharpness kappa_q(u) = sum_c P(c | q, u) kappa_{q,c} mitigates the sharpness "
                "trade-off between peaked Same-Rel extraction and broader Peer/Range induction."
            ),
            target_regimes=("repeat_in_window", "new_tail", "unseen_pair"),
            manipulation_check_metric="channel_kappa_spread",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="Intervention check: intra-query channel_kappa_spread = 0 across candidate facets.",
            model_overrides={"inductive_kwargs": {"decouple_channel_concentration": False}},
        ),
        AblationSpec(
            variant_id="D2_drop_residual_tail",
            display_name="Tail Triad Arm 1: Drop (1 - eps) Residual Tail & Renormalize",
            contribution_group="C4: Conjugate vMF & Loss",
            research_hypothesis=(
                "Discarding F_tail(q) and renormalizing incurs higher total-variation approximation error "
                "D_TV(P_uncompressed, P_drop) than conjugate natural-parameter tail pooling eta_bar_{q,tail}."
            ),
            target_regimes=("all", "new_tail"),
            manipulation_check_metric="tail_residual_query_share",
            primary_evidence_metric="tail_approx_tv_vs_uncompressed_mean",
            expected_mechanistic_signature="tail_residual_query_share = 0%; evaluated against uncompressed mixture P_full.",
            model_overrides={"inductive_kwargs": {"use_residual_tail_facet": False}},
        ),
        AblationSpec(
            variant_id="D2b_uncompressed_full_mixture",
            display_name="Tail Triad Arm 2: Uncompressed Full Facet Mixture (No Cap)",
            contribution_group="C4: Conjugate vMF & Loss",
            research_hypothesis=(
                "Oracle-budget reference keeping all retrieved candidates as individual vMF components without "
                "(1 - eps) compression, benchmarking D_TV(P_full, P_RELATE), NLL, MRR, and decoding latency."
            ),
            target_regimes=("all", "new_tail"),
            manipulation_check_metric="tail_residual_query_share",
            primary_evidence_metric="eval_decode_ms_per_batch",
            expected_mechanistic_signature="Zero tail compression (D_TV = 0 reference) at higher per-batch decoding cost.",
            model_overrides={"inductive_kwargs": {"uncompressed_facets": True}},
        ),
        AblationSpec(
            variant_id="D2c_pooled_marginal_truncation",
            display_name="Pooled Marginal (1 - eps) Truncation & Single Merged Tail",
            contribution_group="C4: Conjugate vMF & Loss",
            research_hypothesis=(
                "Posterior-equibudget channel-conditional truncation (eps_ch = eps / C_act) + per-channel conjugate tails "
                "retains active inductive support while folding negligible-prior channels into smooth channel tails."
            ),
            target_regimes=("new_tail", "unseen_pair", "all"),
            manipulation_check_metric="non_copy_inductive_cand_recall",
            primary_evidence_metric="new_tail_mrr",
            expected_mechanistic_signature="Truncates on pooled marginal alpha(u|q) with a single merged tail across channels.",
            model_overrides={"inductive_kwargs": {"use_channel_stratified_truncation": False}},
        ),
        AblationSpec(
            variant_id="D3_no_anti_starvation_base_loss",
            display_name="w/o Auxiliary Full-Graph Base Supervision (gamma = 0)",
            contribution_group="C4: Conjugate vMF & Loss",
            research_hypothesis=(
                "Auxiliary full-population supervision gamma * L_base mitigates gradient starvation of base expert "
                "P_0 when historical facets dominate posterior responsibility (U_0 << 1)."
            ),
            target_regimes=("new_tail", "unseen_pair", "all"),
            manipulation_check_metric="base_utilization_u0",
            primary_evidence_metric="base_mrr",
            expected_mechanistic_signature="Hypothesized increase in standalone_base_nll and decrease in Base / inductive MRR.",
            train_overrides={"base_weight": 0.0},
        ),
        AblationSpec(
            variant_id="D3b_non_complementary_base_loss",
            display_name="Standard Repeat-Overlapping Base Supervision (No Window-Repeat Mask)",
            contribution_group="C4: Conjugate vMF & Loss",
            research_hypothesis=(
                "Conditioning L_base on the complementary domain E \\ (O_{s,r}^{win}(<t) \\ {o_i}) keeps P_0 focused "
                "on novel non-repeat alternatives instead of duplicating Channel-0 in-window repeat memory."
            ),
            target_regimes=("new_tail", "unseen_pair", "all"),
            manipulation_check_metric="base_mrr",
            primary_evidence_metric="new_tail_mrr",
            expected_mechanistic_signature="Trains P_0 without masking causal in-window historical repeats O_{s,r}^{win}(<t) \\ {o_i}.",
            train_overrides={"complementary_base_loss": False},
        ),
        AblationSpec(
            variant_id="D4_no_rel_aux_loss",
            display_name="w/o Multi-Task Relation Prediction NLL (lambda_r = 0)",
            contribution_group="C4: Conjugate vMF & Loss",
            research_hypothesis=(
                "Joint relation prediction via ConvTransR regularizes entity-relation spherical alignment and "
                "Markov relation transition operators T_avail(r, r' | t)."
            ),
            target_regimes=("all", "unseen_pair", "cross_relation"),
            manipulation_check_metric="active_trainable_params",
            primary_evidence_metric="rel_filter_mrr",
            expected_mechanistic_signature="ConvTransR receives zero gradients (inactive params > 0); rel_filter_mrr decreases.",
            train_overrides={"rel_weight": 0.0},
        ),
    ]

    # Group E: Asymmetric Horizon Sensitivity (evaluated on fixed canonical regimes K_ref = 16)
    group_e = [
        AblationSpec(
            variant_id="E1_local_horizon_L1",
            display_name="Local Entity Evolution Horizon L = 1 (vs. L = 2)",
            contribution_group="E: Horizon Sensitivity",
            research_hypothesis="2-step local spherical RGCN evolution captures short-term structural transitions beyond L = 1.",
            target_regimes=("all", "new_tail", "unseen_pair"),
            manipulation_check_metric="base_mrr",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="Shallower local structural integration prior to inductive composition.",
            dataset_overrides={"history_len": 1},
        ),
        AblationSpec(
            variant_id="E2_global_horizon_K4",
            display_name="Global Dynamics & Retrieval Horizon K = 4 (vs. K = 16)",
            contribution_group="E: Horizon Sensitivity",
            research_hypothesis="Short global window K = 4 restricts identifiable periods (P <= 2 -> fallback) and window recall.",
            target_regimes=("repeat_in_window", "new_tail", "all"),
            manipulation_check_metric="all_cand_recall",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="Reduced historical candidate recall on canonical K_ref = 16 repeat/inductive splits.",
            dataset_overrides={"max_global_len": 4},
        ),
        AblationSpec(
            variant_id="E3_global_horizon_K8",
            display_name="Global Dynamics & Retrieval Horizon K = 8 (vs. K = 16)",
            contribution_group="E: Horizon Sensitivity",
            research_hypothesis="Extending global window from K = 8 to K = 16 unlocks periods P in {5..8} and medium-lag bridges.",
            target_regimes=("repeat_in_window", "new_tail", "all"),
            manipulation_check_metric="all_cand_recall",
            primary_evidence_metric="post_mrr",
            expected_mechanistic_signature="Intermediate candidate recall between K = 4 and K = 16.",
            dataset_overrides={"max_global_len": 8},
        ),
    ]

    key = preset.strip().lower()
    presets = {
        "full": [ref, *group_a, *group_b, *group_c, *group_d, *group_e],
        "core": [ref, *group_a, *group_b, *group_c, *group_d],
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
    """Step-down Holm-Bonferroni family-wise error rate (FWER) adjustment across tested hypotheses.

    Preserves `NaN` entries untouched without counting them toward the family size `m`.
    """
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
    """Exact same-population paired comparison supporting both query-level and timestamp block-clustered bootstrap.

    When `cluster_ids` (e.g. snapshot timestamps `t_i`) is provided and contains `G >= 2` unique blocks,
    performs cluster-robust block paired bootstrap by resampling whole temporal snapshots with replacement
    (weighted by block query size so `E*[Delta*] = Delta_micro`), accounting for intra-snapshot correlation.
    Returns explicit `NaN` (never `0.0`) when `n == 0` per AGENTS.md Rule 2.
    """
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

    uniq_clusters: Optional[np.ndarray] = None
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

    # 1. Query-level paired bootstrap
    boot_q = np.empty(n_boot, dtype=np.float64)
    chunk_q = max(1, min(256, int(2_000_000 // max(n, 1))))
    pos = 0
    while pos < n_boot:
        ed = min(n_boot, pos + chunk_q)
        idx = rng.integers(0, n, size=(ed - pos, n))
        boot_q[pos:ed] = np.mean(diff[idx], axis=1)
        pos = ed
    p_query = float((1 + np.sum(np.abs(boot_q - delta) >= abs(delta))) / float(n_boot + 1))

    # 2. Timestamp / snapshot block-clustered paired bootstrap (when G >= 4 blocks exist)
    if cluster_sums is not None and cluster_counts is not None and g_clusters >= 4:
        # Analytic Liang-Zeger / Hansen cluster-robust standard error for ratio estimator
        resid_c = cluster_sums - cluster_counts * delta
        se_cluster = float(
            math.sqrt((g_clusters / max(g_clusters - 1.0, 1.0)) * float(np.sum(resid_c**2))) / float(n)
        )
        boot_c = np.empty(n_boot, dtype=np.float64)
        chunk_c = max(1, min(512, int(2_000_000 // max(g_clusters, 1))))
        pos = 0
        while pos < n_boot:
            ed = min(n_boot, pos + chunk_c)
            c_idx = rng.integers(0, g_clusters, size=(ed - pos, g_clusters))
            num_star = np.sum(cluster_sums[c_idx], axis=1)
            den_star = np.maximum(np.sum(cluster_counts[c_idx], axis=1), 1.0)
            boot_c[pos:ed] = num_star / den_star
            pos = ed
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
    """Native forward-trace evaluator collecting per-query ranks, cold/untrained tags, and mechanistic evidence."""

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
        # Build exact set of entities observed during training (`train_quads`) to distinguish:
        #   - Temporally cold subjects: `first_seen < t` is False (unseen in `[0, t)` across train+val+test)
        #   - Strictly untrained subjects: never appeared anywhere in `train_quads` (received 0 gradient updates!)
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
        tail_tv_max_queries: int = 512,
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
                        m_pt_v = m_pt[v_pt]
                        xd_v = x_dst[v_pt]
                        mn_v = m_norm[v_pt]
                        ptn_v = pt_norm[v_pt]
                        xdn_v = xd_norm[v_pt]
                        cos_dst = ((m_pt_v * xd_v).sum(dim=-1).abs() / (ptn_v * xdn_v)).clamp(0.0, 1.0)
                        iso_err = (ptn_v - mn_v).abs() / mn_v

                        # Effective tangent norm preservation ratio after destination tangent projection:
                        #   rho_transport = ||Pi_{x_hat_i}^perp(m')||_2 / ||m||_2
                        # Under exact Levi-Civita PT: m' in T_{x_hat_i} S_d and ||m'||_2 = ||m||_2 => rho_transport = 1.
                        # Under Double Projection (no PT): m' = m_eq => rho_transport = sqrt(1 - cos^2(m_eq, x_i)) <= 1.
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
                        sum_rho_transport += float(rho_vec.sum().item())
                        min_rho_transport = min(min_rho_transport, float(rho_vec.min().item()))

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
        total_forward_sec = 0.0

        post_ranks_list: list[np.ndarray] = []
        base_ranks_list: list[np.ndarray] = []
        rel_ranks_list: list[np.ndarray] = []
        query_keys_list: list[np.ndarray] = []
        regimes_ref_list: list[str] = []
        regimes_own_list: list[str] = []
        subj_seen_list: list[bool] = []
        subj_trained_list: list[bool] = []

        has_facet_list: list[np.ndarray] = []
        cand_hit_list: list[np.ndarray] = []
        base_util_list: list[np.ndarray] = []
        tier_weights_list: list[np.ndarray] = []
        base_nll_sum = 0.0
        post_nll_sum = 0.0

        kernel_tv_list: list[float] = []
        pi_prior_post_l1_list: list[float] = []
        pi_entropy_list: list[float] = []
        rel_drift_deg_list: list[float] = []
        tilted_beta_list: list[np.ndarray] = []
        tilted_tv_emp_list: list[np.ndarray] = []
        tilted_tv_bound_list: list[np.ndarray] = []
        eta_perp_diff_list: list[np.ndarray] = []
        channel_kappa_spread_list: list[np.ndarray] = []
        tail_has_res_list: list[np.ndarray] = []
        tail_tv_vs_uncompressed_list: list[np.ndarray] = []
        tail_tv_evaluated = 0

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

                t_val = int(target_quads[0, 3].item())
                for h_times in (history_times, global_history_times):
                    if h_times:
                        for ht in h_times:
                            if float(ht) >= float(t_val):
                                causality_violations += 1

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
                total_forward_sec += time.perf_counter() - t0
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

                comp_la = aux["comp_log_alpha"].to(torch.float64)
                log_r0 = (
                    comp_la + ent_base_logp.to(torch.float64)[q_idx, targets] - ent_post.to(torch.float64)[q_idx, targets]
                ).clamp(max=0.0)
                base_util_list.append(log_r0.exp().detach().cpu().numpy())

                ent_state = aux.get("_qual_ent_state")
                rel_state_q = aux.get("_qual_rel_state")
                if ent_state is not None:
                    d_f = float(ent_state.size(-1))
                    norm_sd = ent_state.to(torch.float64).norm(dim=-1) / math.sqrt(d_f)
                    max_candidate_norm_sd_err = max(
                        max_candidate_norm_sd_err, float((norm_sd - 1.0).abs().max().item())
                    )

                # Dynamic relation drift angle from base relation embedding
                if rel_state_q is not None and hasattr(model, "relation_embedding"):
                    raw_r_base = model.relation_embedding().detach().to(torch.float64)
                    r_cur = rel_state_q.to(torch.float64)
                    n_b0 = raw_r_base.norm(dim=-1).clamp_min(1e-12)
                    n_rc = r_cur.norm(dim=-1).clamp_min(1e-12)
                    cos_r = ((raw_r_base * r_cur).sum(dim=-1) / (n_b0 * n_rc)).clamp(-1.0, 1.0)
                    rel_drift_deg_list.append(float(torch.rad2deg(torch.acos(cos_r)).mean().item()))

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
                    ent_pi = -(pi_t.clamp_min(1e-15) * pi_t.clamp_min(1e-15).log()).sum(dim=-1)
                    pi_entropy_list.append(float(ent_pi.mean().item()))
                    act_mask = aux.get("active_relation_mask")
                    l1_per_r = (pi_t - pi_0).abs().sum(dim=-1)
                    if act_mask is not None and bool(act_mask.any().item()):
                        pi_prior_post_l1_list.append(float(l1_per_r[act_mask].mean().item()))
                    else:
                        pi_prior_post_l1_list.append(float(l1_per_r.mean().item()))
                else:
                    pi_prior_post_l1_list.append(0.0)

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

                # Direct tail compression approximation error D_TV(P_uncompressed, P_variant) on tail-eligible pairs
                comp = getattr(model, "inductive_composer", None)
                if (
                    comp is not None
                    and getattr(comp, "use_memory_facets", False)
                    and (not getattr(comp, "single_composed_vector_decoder", False))
                    and tail_tv_evaluated < tail_tv_max_queries
                    and ent_state is not None
                    and rel_state_q is not None
                    and "evidence_log_kernel" in aux
                ):
                    if getattr(comp, "uncompressed_facets", False):
                        # By definition, uncompressed mixture has D_TV(P_uncompressed, P_uncompressed) = 0
                        tail_tv_vs_uncompressed_list.append(np.zeros(1, dtype=np.float64))
                        tail_tv_evaluated += 1
                    else:
                        # Re-decode uncompressed mixture on the exact same forward representations for tail-bearing pairs
                        prev_uncomp = bool(comp.uncompressed_facets)
                        prev_res_tail = bool(comp.use_residual_tail_facet)
                        try:
                            comp.uncompressed_facets = True
                            comp.use_residual_tail_facet = True
                            pair_enc = getattr(model.ent_decoder, "encode_pair_representations", None)
                            fb_enc = getattr(model.ent_decoder, "encode_fisher_bingham_query", None)
                            rel_poles_u = None
                            if getattr(model, "use_fisher_bingham_quadratic", False) and hasattr(model.evolution, "evolution_blocks"):
                                pole_w_u = model.evolution.evolution_blocks.local_extractor.rgcn1.rel_normal_weight
                                d0_u = int(getattr(model, "subsphere_dim", 4))
                                xv_u = F.linear(rel_state_q, pole_w_u).reshape(rel_state_q.size(0), -1, d0_u)
                                rel_poles_u = (xv_u * torch.rsqrt(xv_u.square().mean(dim=-1, keepdim=True).clamp_min(1e-12))).reshape_as(rel_state_q)
                            snaps_g = list(global_history)[-model.max_global_len :] if global_history else list(history_graphs)
                            snaps_l = list(history_graphs)[-model.L :]
                            dyn_e = aux.get("relation_dynamics_emb", rel_state_q)
                            q_sub_u, q_rel_u, fb_u, _ = comp(
                                ent_norm=ent_state,
                                rel_norm=rel_state_q,
                                dynamics_emb=dyn_e,
                                log_kernel=aux["evidence_log_kernel"],
                                local_history=snaps_l,
                                global_history=snaps_g,
                                pair_queries=aux["_qual_pair_queries"],
                                pair_encoder=pair_enc,
                                fb_encoder=fb_enc,
                                rel_poles=rel_poles_u,
                            )
                            # Identify pairs where compression actually truncated >= 1 tail candidate
                            has_tail_elig = np.zeros(num_pairs, dtype=bool)
                            if fb is not None and len(fb.get("eff_list", [])) > 0:
                                act_c = fb["active_pairs"].detach().cpu().numpy()
                                t_mass = fb["trunc_tail_mass"].detach().cpu().numpy()
                                has_tail_elig[act_c] = t_mass > 0.0
                            elig_pairs = np.nonzero(has_tail_elig)[0]
                            if elig_pairs.size > 0 and fb_u is not None:
                                take_p = elig_pairs[: max(1, tail_tv_max_queries - tail_tv_evaluated)]
                                pair_full_scores, _ = model.ent_decoder.forward_facets(
                                    q_sub_u, q_rel_u, ent_state, facet_bundle=fb_u
                                )
                                p_var = pair_post[take_p].to(torch.float64).exp()
                                p_full = pair_full_scores[take_p].to(torch.float64).exp()
                                d_tv = 0.5 * (p_full - p_var).abs().sum(dim=-1)
                                tail_tv_vs_uncompressed_list.append(d_tv.detach().cpu().numpy())
                                tail_tv_evaluated += int(take_p.size)
                        finally:
                            comp.uncompressed_facets = prev_uncomp
                            comp.use_residual_tail_facet = prev_res_tail

                has_facet_list.append(pair_has_facet[q2p_cpu])
                cand_hit_list.append(cand_hit_q)
                tier_weights_list.append(pair_tier[q2p_cpu])
                tail_has_res_list.append(pair_tail_res[q2p_cpu])

                if "query_tilting_beta" in aux:
                    tilted_beta_list.append(aux["query_tilting_beta"].detach().to(torch.float64).cpu().numpy())

                # Exact conditional post-tilt TV empirical error vs bound on B_{r*}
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
                            ent_raw_d = ent_state.to(torch.float64)
                            inv_sd = 1.0 / math.sqrt(float(ent_raw_d.size(-1)))
                            if eta_t_p.size(-1) > ent_raw_d.size(-1):
                                ent_d = torch.cat((ent_raw_d, analysis._s4_veronese_9_diag(ent_raw_d)), dim=-1)
                            else:
                                ent_d = ent_raw_d
                            beta_bound_p = (
                                fb["precomputed_tilt_beta_bound"].to(torch.float64)
                                if fb.get("precomputed_tilt_beta_bound") is not None
                                else eta_t_p.norm(dim=-1)
                            )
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
                                beta_sub = beta_bound_p[p_rows]
                                dots = (eta_sub @ ent_d[u_dst_r[mask_u]].T) * inv_sd
                                log_w = (p_full.clamp_min(1e-300).log())[None, :] + dots
                                w_full = F.softmax(log_w, dim=-1)
                                disc_post = w_full[:, ~keep_r].sum(dim=-1)
                                max_ent_rad = float((ent_raw_d[u_dst_r[mask_u]].norm(dim=-1) * inv_sd).max().item())
                                max_rad_scale = max(max_ent_rad, max_ent_rad * max_ent_rad)
                                exp_span = (2.0 * max_rad_scale * beta_sub).clamp(max=80.0).exp()
                                bnd = (eps_r * exp_span) / ((1.0 - eps_r) + eps_r * exp_span).clamp_min(1e-300)
                                tv_emp_p[p_rows.cpu().numpy()] = disc_post.detach().cpu().numpy()
                                tv_bnd_p[p_rows.cpu().numpy()] = bnd.detach().cpu().numpy()

                            q_emp = tv_emp_p[q2p_cpu]
                            q_bnd = tv_bnd_p[q2p_cpu]
                            valid_tv = np.isfinite(q_emp) & np.isfinite(q_bnd)
                            if np.any(valid_tv):
                                tilted_tv_emp_list.append(q_emp[valid_tv])
                                tilted_tv_bound_list.append(q_bnd[valid_tv])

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

        tilted_beta_arr = np.concatenate(tilted_beta_list) if tilted_beta_list else np.empty(0, dtype=np.float64)
        tv_emp_arr = np.concatenate(tilted_tv_emp_list) if tilted_tv_emp_list else np.empty(0, dtype=np.float64)
        tv_bnd_arr = np.concatenate(tilted_tv_bound_list) if tilted_tv_bound_list else np.empty(0, dtype=np.float64)
        eta_diff_arr = np.concatenate(eta_perp_diff_list) if eta_perp_diff_list else np.empty(0, dtype=np.float64)
        kap_spread_arr = (
            np.concatenate(channel_kappa_spread_list) if channel_kappa_spread_list else np.empty(0, dtype=np.float64)
        )
        tail_tv_arr = (
            np.concatenate(tail_tv_vs_uncompressed_list)
            if tail_tv_vs_uncompressed_list
            else np.empty(0, dtype=np.float64)
        )

        ind_mask = ~is_repeat_ref
        non_copy_ind_mask = np.isin(regimes_ref, ["new_tail", "unseen_pair"])
        nt_mask = regimes_ref == "new_tail"

        mechanistic_evidence = {
            "post_mrr": groups_ref["all"]["post_mrr"],
            "base_mrr": groups_ref["all"]["base_mrr"],
            "inductive_mrr": groups_ref["inductive_all (non-repeat)"]["post_mrr"],
            "cross_relation_mrr": by_regime_ref["cross_relation"]["post_mrr"],
            "new_tail_mrr": by_regime_ref["new_tail"]["post_mrr"],
            "unseen_pair_mrr": by_regime_ref["unseen_pair"]["post_mrr"],
            "cold_subject_mrr": groups_ref["unseen_pair (cold_subject)"]["post_mrr"],
            "untrained_subject_mrr": groups_ref["unseen_pair (untrained_subject)"]["post_mrr"],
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
            "pt_rho_transport_mean": rho_mean,
            "pt_rho_transport_min": rho_min,
            "pt_max_dst_abs_cos": max_pt_dst_abs_cos if pt_valid_instances > 0 else float("nan"),
            "pt_max_isometry_rel_err": max_pt_isometry_rel_err if pt_valid_instances > 0 else float("nan"),
            "pt_near_antipodal_instances": pt_near_antipodal_instances,
            "pt_valid_msg_instances": pt_valid_instances,
            "rel_state_drift_deg_mean": float(np.mean(rel_drift_deg_list)) if rel_drift_deg_list else 0.0,
            "kernel_pairwise_tv_mean": float(np.mean(kernel_tv_list)) if kernel_tv_list else 0.0,
            "pi_prior_post_l1_mean": float(np.mean(pi_prior_post_l1_list)) if pi_prior_post_l1_list else 0.0,
            "pi_entropy_mean": float(np.mean(pi_entropy_list)) if pi_entropy_list else float("nan"),
            "facet_active_coverage": float(np.mean(has_facet)) if has_facet.size > 0 else 0.0,
            "all_cand_recall": groups_ref["all"]["cand_recall"],
            "inductive_cand_recall": float(np.mean(cand_hit[ind_mask])) if np.any(ind_mask) else float("nan"),
            "non_copy_inductive_cand_recall": (
                float(np.mean(cand_hit[non_copy_ind_mask])) if np.any(non_copy_ind_mask) else float("nan")
            ),
            "new_tail_cand_recall": float(np.mean(cand_hit[nt_mask])) if np.any(nt_mask) else float("nan"),
            "same_channel_prior_mass": float(np.mean(tier_weights[:, 1])) if tier_weights.size > 0 else 0.0,
            "cross_channel_prior_mass": float(np.mean(tier_weights[:, 2])) if tier_weights.size > 0 else 0.0,
            "peer_channel_prior_mass": float(np.mean(tier_weights[:, 3])) if tier_weights.size > 0 else 0.0,
            "range_channel_prior_mass": float(np.mean(tier_weights[:, 4])) if tier_weights.size > 0 else 0.0,
            "eta_perp_deflation_norm_mean": float(np.mean(eta_diff_arr)) if eta_diff_arr.size > 0 else 0.0,
            "query_tilting_beta_mean": float(np.mean(tilted_beta_arr)) if tilted_beta_arr.size > 0 else float("nan"),
            "tilted_tv_emp_median": float(np.median(tv_emp_arr)) if tv_emp_arr.size > 0 else float("nan"),
            "tilted_tv_bound_median": float(np.median(tv_bnd_arr)) if tv_bnd_arr.size > 0 else float("nan"),
            "tilted_tv_bound_max": float(np.max(tv_bnd_arr)) if tv_bnd_arr.size > 0 else float("nan"),
            "tilted_tv_bound_verified": bool(np.all(tv_emp_arr <= tv_bnd_arr + 1e-9)) if tv_emp_arr.size > 0 else True,
            "channel_kappa_spread": float(np.mean(kap_spread_arr)) if kap_spread_arr.size > 0 else 0.0,
            "tail_residual_query_share": float(np.mean(tail_has_res)) if tail_has_res.size > 0 else 0.0,
            "max_tail_shrinkage_identity_err": max_tail_identity_err,
            "tail_approx_tv_vs_uncompressed_mean": float(np.mean(tail_tv_arr)) if tail_tv_arr.size > 0 else float("nan"),
            "tail_approx_tv_vs_uncompressed_median": (
                float(np.median(tail_tv_arr)) if tail_tv_arr.size > 0 else float("nan")
            ),
            "tail_approx_tv_sample_count": int(tail_tv_arr.size),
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
            "mechanistic_proofs": mechanistic_evidence,  # backward-compatible alias
            "_per_query": {
                "query_keys": query_keys,
                "timestamps": query_keys[:, 3] if query_keys.size > 0 else np.empty(0, dtype=np.int64),
                "rr_post": rr_post,
                "rr_base": rr_base,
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
        seeds: Optional[Sequence[int]] = None,
        resume: bool = True,
        train_variants: bool = True,
        max_train_epochs: Optional[int] = None,
        max_eval_batches: Optional[int] = None,
        tail_tv_max_queries: int = 512,
        num_bootstrap: int = 2000,
        show_progress: bool = False,
        cons_log: bool = True,
        out_dir: Optional[str] = None,
    ) -> dict[str, Any]:
        suite = list(specs) if specs is not None else build_ablation_suite(preset)
        if not suite:
            raise ValueError("Ablation suite must contain at least one AblationSpec.")
        active_seeds = tuple(int(s) for s in seeds) if seeds is not None else self.seeds

        ds_name = str(self.base_dataset_config.get("dataset", "TKG"))
        exp_dir = Path(out_dir or os.path.join(self.save_root, ds_name))
        exp_dir.mkdir(parents=True, exist_ok=True)

        ref_train_ds, _, ref_test_ds, ref_ds_cfg, _, _ = self._get_splits_and_filters(self.base_dataset_config)
        ref_regime_eval = HistoricalRegimeEvaluator(ref_test_ds)
        ref_window_len = int(ref_ds_cfg.get("max_global_len", 16))

        ref_spec = next((s for s in suite if s.is_reference), suite[0])
        ordered_specs = [ref_spec] + [s for s in suite if s.variant_id != ref_spec.variant_id]

        per_seed_runs: dict[str, list[dict[str, Any]]] = {s.variant_id: [] for s in suite}
        per_seed_rr_post: dict[str, list[np.ndarray]] = {s.variant_id: [] for s in suite}
        per_seed_rr_base: dict[str, list[np.ndarray]] = {s.variant_id: [] for s in suite}
        canonical_pq_meta: Optional[dict[str, np.ndarray]] = None
        param_audit_by_vid: dict[str, dict[str, int]] = {}

        for seed_idx, cur_seed in enumerate(active_seeds):
            # Construct canonical reference model at `cur_seed` for exact shared parameter initialization
            set_deterministic_seed(cur_seed)
            ref_m_cfg_0 = _deep_update(self.base_model_config, ref_spec.model_overrides)
            ref_init_model = self.model_cls.from_config(
                model_config=ref_m_cfg_0,
                dataset_config=ref_ds_cfg,
                num_nodes=ref_train_ds.num_nodes,
                num_rels=ref_train_ds.num_rels,
            )

            for spec in ordered_specs:
                m_cfg = _deep_update(self.base_model_config, spec.model_overrides)
                t_cfg = _deep_update(self.base_train_config, spec.train_overrides)
                d_cfg = _deep_update(self.base_dataset_config, spec.dataset_overrides)
                if max_train_epochs is not None:
                    t_cfg["max_epochs"] = int(max_train_epochs)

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
                        tail_tv_max_queries=tail_tv_max_queries,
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
                # Persist per-variant test metrics immediately so intermediate progress can be inspected without re-eval
                try:
                    with open(variant_dir / "eval_metrics.json", "w", encoding="utf-8") as f_ev:
                        json.dump(run_record, f_ev, indent=2)
                except OSError:
                    pass

                per_seed_rr_post[spec.variant_id].append(pq["rr_post"])
                per_seed_rr_base[spec.variant_id].append(pq["rr_base"])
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

        # Seed-averaged per-query reciprocal ranks: `\bar{RR}_i = (1/S) sum_{s=1}^S RR_{i,s}`
        ref_rr_post_mean = np.mean(np.stack(per_seed_rr_post[ref_spec.variant_id], axis=0), axis=0)
        ref_rr_base_mean = np.mean(np.stack(per_seed_rr_base[ref_spec.variant_id], axis=0), axis=0)
        ref_seed_post_mrrs = np.asarray(
            [float(np.mean(rr)) if rr.size > 0 else float("nan") for rr in per_seed_rr_post[ref_spec.variant_id]],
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
                    "tail_approx_tv_sample_count",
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

            var_rr_post_mean = np.mean(np.stack(per_seed_rr_post[vid], axis=0), axis=0)
            var_rr_base_mean = np.mean(np.stack(per_seed_rr_base[vid], axis=0), axis=0)

            var_seed_post_mrrs = np.asarray(
                [float(np.mean(rr)) if rr.size > 0 else float("nan") for rr in per_seed_rr_post[vid]],
                dtype=np.float64,
            )
            seed_paired_deltas = var_seed_post_mrrs - ref_seed_post_mrrs
            n_s = int(len(active_seeds))

            paired_stats: dict[str, Any] = {}
            for pop_name, mask in paired_masks.items():
                c_ids = timestamps[mask] if np.any(mask) else None
                paired_stats[pop_name] = paired_bootstrap_test(
                    var_rr_post_mean[mask],
                    ref_rr_post_mean[mask],
                    cluster_ids=c_ids,
                    num_bootstrap=num_bootstrap,
                    seed=active_seeds[0],
                )
            paired_stats["standalone_base_all"] = paired_bootstrap_test(
                var_rr_base_mean,
                ref_rr_base_mean,
                cluster_ids=timestamps,
                num_bootstrap=num_bootstrap,
                seed=active_seeds[0],
            )
            paired_stats["across_seeds"] = {
                "num_seeds": n_s,
                "seeds": list(active_seeds),
                "per_seed_post_mrr": var_seed_post_mrrs.tolist(),
                "per_seed_paired_delta_micro": seed_paired_deltas.tolist(),
                "post_mrr_seed_sd": float(np.std(var_seed_post_mrrs, ddof=1)) if n_s > 1 else 0.0,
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
                "mechanistic_proofs": me_mean,
                "paired_vs_reference": paired_stats,
                "per_seed_runs": runs,
            }

        # Apply Holm-Bonferroni multiple-hypothesis correction across all non-reference variants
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
            f"- **Canonical Regime Counts ($K_{{\\mathrm{{ref}}}}=16$)**: "
            f"`repeat_in_window`={reg_counts['repeat_in_window']:,}, "
            f"`repeat_out_window`={reg_counts['repeat_out_window']:,}, "
            f"`cross_relation`={reg_counts['cross_relation']:,}, "
            f"`new_tail`={reg_counts['new_tail']:,}, "
            f"`unseen_pair`={reg_counts['unseen_pair']:,} "
            f"(`seen_subj`={int(ref_res['groups']['unseen_pair (seen_subject)']['count']):,}, "
            f"`cold_<t`={int(ref_res['groups']['unseen_pair (cold_subject)']['count']):,}, "
            f"`untrained_subj`={int(ref_res['groups']['unseen_pair (untrained_subject)']['count']):,})"
        ),
        "",
        "## 1. Multi-Seed & Timestamp Block-Clustered Paired Ranking Comparison",
        (
            "| Variant | Active / Total Params | Micro MRR (±Seed SD) | Block Paired Delta (p_Holm) | "
            "Macro MRR | Base P0 | Rep-In | Cross-Rel [95% CI] | New-Tail | Unseen (Cold <t / Untrained) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for vid in suite_report["variant_order"]:
        res = suite_report["variants"][vid]
        sp = res["spec"]
        me = res["mechanistic_evidence"]
        by_r = res["by_regime_reference_window"]
        grps = res["groups"]
        p_all = res["paired_vs_reference"]["all"]
        p_cr = res["paired_vs_reference"]["cross_relation"]
        seed_info = res["paired_vs_reference"]["across_seeds"]
        is_ref = bool(sp["is_reference"])

        mrr_str = (
            f"{_fmt_num(me['post_mrr'])} (±{_fmt_num(seed_info['post_mrr_seed_sd'], '.4f')})"
            if len(seeds) > 1
            else _fmt_num(me["post_mrr"])
        )
        p_holm = p_all.get("p_value_holm", p_all["p_value"])
        delta_str = (
            "Ref."
            if is_ref
            else f"{_fmt_num(p_all['delta'], '+.4f')}{_sig_marker(p_holm, False)} (p_H={_fmt_num(p_holm, '.3f')})"
        )
        cr_mrr = _fmt_num(by_r["cross_relation"]["post_mrr"])
        if not is_ref and p_cr["count"] > 0:
            cr_str = f"{cr_mrr} [{_fmt_num(p_cr['ci95_low'], '+.3f')},{_fmt_num(p_cr['ci95_high'], '+.3f')}]"
        else:
            cr_str = cr_mrr

        unseen_str = (
            f"{_fmt_num(by_r['unseen_pair']['post_mrr'])} "
            f"({_fmt_num(grps['unseen_pair (cold_subject)']['post_mrr'])} / "
            f"{_fmt_num(grps['unseen_pair (untrained_subject)']['post_mrr'])})"
        )
        p_cnt_str = f"{res['active_num_params']:,} / {res['num_params']:,}"
        lines.append(
            f"| `{vid}` {sp['display_name']} | {p_cnt_str} | {mrr_str} | {delta_str} | "
            f"{_fmt_num(me['macro_post_mrr'])} | {_fmt_num(me['base_mrr'])} | "
            f"{_fmt_num(by_r['repeat_in_window']['post_mrr'])} | {cr_str} | "
            f"{_fmt_num(by_r['new_tail']['post_mrr'])} | {unseen_str} |"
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
            (
                "| Variant | Check Metric (Val) | Evidence Metric (Val) | Norm Err | Eq Lat° | "
                "rho_trans | Kernel TV | NonCopy Rec | Tilt beta / med TV Bnd | Tail D_TV (ms/b) |"
            ),
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|".replace("|---|---|---|---:", "|---|---|---|---"),
        ]
    )
    # Fix exact 10-column markdown separator
    lines[-1] = "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"

    for vid in suite_report["variant_order"]:
        res = suite_report["variants"][vid]
        sp = res["spec"]
        me = res["mechanistic_evidence"]
        m_chk = sp["manipulation_check_metric"]
        e_key = sp["primary_evidence_metric"]
        chk_str = f"`{m_chk}`={_fmt_num(me.get(m_chk, float('nan')), '.3g')}"
        ev_str = f"`{e_key}`={_fmt_num(me.get(e_key, float('nan')), '.4g')}"
        tilt_str = f"{_fmt_num(me['query_tilting_beta_mean'], '.3f')} / {_fmt_num(me['tilted_tv_bound_median'], '.4f')}"
        tail_str = (
            f"{_fmt_num(me['tail_approx_tv_vs_uncompressed_mean'], '.4f')} "
            f"({_fmt_num(me['eval_decode_ms_per_batch'], '.1f')})"
        )
        lines.append(
            f"| `{vid}` | {chk_str} | {ev_str} | "
            f"{_fmt_num(me['max_candidate_norm_sd_err'], '.2e')} | "
            f"{_fmt_num(me['eq_rms_lat_post_deg'], '.2e')} | "
            f"{_fmt_num(me['pt_rho_transport_mean'], '.4f')} | "
            f"{_fmt_num(me['kernel_pairwise_tv_mean'], '.3f')} | "
            f"{_fmt_num(me['non_copy_inductive_cand_recall'] * 100.0, '.1f')}% | "
            f"{tilt_str} | {tail_str} |"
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
        out = (
            s.replace("\\", "\\textbackslash{}")
            .replace("%", "\\%")
            .replace("&", "\\&")
            .replace("R^d", "@@RD@@")
            .replace("R_base", "@@RB@@")
            .replace("R_hat(t)", "@@RHT@@")
            .replace("K_r(tau|t)", "@@KRT@@")
            .replace("pi_{r,0}", "@@PIR0@@")
            .replace("P_0", "@@P0@@")
            .replace("pi_0", "@@PI0@@")
            .replace("kappa_q", "@@KQ@@")
            .replace("F_tail", "@@FTAIL@@")
            .replace("eta_perp", "@@ETAP@@")
            .replace("eta_tilt = 0", "@@ETAT0@@")
            .replace("sg(w_live)", "@@SGW@@")
            .replace("eta_single = sum_j alpha_j eta_{q,j}", "@@ETAS@@")
            .replace("lambda_r = 0", "@@LAM0@@")
            .replace("gamma = 0", "@@GAM0@@")
        )
        out = out.replace("_", "\\_")
        return (
            out.replace("@@RD@@", "$\\mathbb{R}^d$")
            .replace("@@RB@@", "$\\hat{R}_{\\mathrm{base}}$")
            .replace("@@RHT@@", "$\\hat{R}(t)$")
            .replace("@@KRT@@", "$K_r(\\tau\\mid t)$")
            .replace("@@PIR0@@", "$\\bar{\\pi}_{r,0}$")
            .replace("@@P0@@", "$P_0$")
            .replace("@@PI0@@", "$\\pi_0$")
            .replace("@@KQ@@", "$\\kappa_q$")
            .replace("@@FTAIL@@", "$\\mathcal{F}_{\\mathrm{tail}}$")
            .replace("@@ETAP@@", "$\\eta_\\perp$")
            .replace("@@ETAT0@@", "$\\tilde{\\eta}_{\\mathrm{tilt}}=0$")
            .replace("@@SGW@@", "$\\mathrm{sg}(w_{\\mathrm{live}})$")
            .replace("@@ETAS@@", "$\\eta_{\\mathrm{single}} = \\sum_j \\alpha_j \\eta_{q,j}$")
            .replace("@@LAM0@@", "$\\lambda_r = 0$")
            .replace("@@GAM0@@", "$\\gamma = 0$")
        )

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
        "Group & Variant & Act.\\ Params & Micro MRR & $\\Delta$\\,MRR & Macro & Base $P_0$ & Rep-In & New-Tail & Unseen \\\\",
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
            f"{_fmt_num(me['post_mrr'], '.4f', '--')} & {delta_tex} & "
            f"{_fmt_num(me['macro_post_mrr'], '.4f', '--')} & "
            f"{_fmt_num(me['base_mrr'], '.4f', '--')} & "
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
        "num_seeds",
        "total_num_params",
        "active_num_params",
        "inactive_num_params",
        "full_test_verified",
        "evaluated_queries",
        "post_mrr",
        "post_mrr_seed_sd",
        "delta_post_mrr",
        "delta_se_cluster",
        "p_value_cluster",
        "p_value_holm",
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
        "unseen_untrained_subject_mrr",
        "manipulation_check_metric",
        "manipulation_check_value",
        "primary_evidence_metric",
        "primary_evidence_value",
        "max_candidate_norm_sd_err",
        "eq_rms_lat_post_deg",
        "pt_rho_transport_mean",
        "pt_max_dst_abs_cos",
        "rel_state_drift_deg_mean",
        "kernel_pairwise_tv_mean",
        "pi_prior_post_l1_mean",
        "non_copy_inductive_cand_recall",
        "query_tilting_beta_mean",
        "tilted_tv_bound_median",
        "tail_approx_tv_vs_uncompressed_mean",
        "eval_decode_ms_per_batch",
        "base_utilization_u0",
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
            m_chk = sp["manipulation_check_metric"]
            e_key = sp["primary_evidence_metric"]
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
                    "post_mrr": me["post_mrr"],
                    "post_mrr_seed_sd": seed_info["post_mrr_seed_sd"],
                    "delta_post_mrr": p_all["delta"],
                    "delta_se_cluster": p_all["se_cluster"],
                    "p_value_cluster": p_all["p_value"],
                    "p_value_holm": p_all.get("p_value_holm", float("nan")),
                    "macro_post_mrr": me["macro_post_mrr"],
                    "base_mrr": me["base_mrr"],
                    "rel_filter_mrr": me["rel_filter_mrr"],
                    "repeat_in_window_mrr": by_r["repeat_in_window"]["post_mrr"],
                    "repeat_out_window_mrr": by_r["repeat_out_window"]["post_mrr"],
                    "cross_relation_mrr": by_r["cross_relation"]["post_mrr"],
                    "new_tail_mrr": by_r["new_tail"]["post_mrr"],
                    "unseen_pair_mrr": by_r["unseen_pair"]["post_mrr"],
                    "unseen_seen_subject_mrr": grps["unseen_pair (seen_subject)"]["post_mrr"],
                    "unseen_cold_subject_mrr": grps["unseen_pair (cold_subject)"]["post_mrr"],
                    "unseen_untrained_subject_mrr": grps["unseen_pair (untrained_subject)"]["post_mrr"],
                    "manipulation_check_metric": m_chk,
                    "manipulation_check_value": me.get(m_chk, float("nan")),
                    "primary_evidence_metric": e_key,
                    "primary_evidence_value": me.get(e_key, float("nan")),
                    "max_candidate_norm_sd_err": me["max_candidate_norm_sd_err"],
                    "eq_rms_lat_post_deg": me["eq_rms_lat_post_deg"],
                    "pt_rho_transport_mean": me["pt_rho_transport_mean"],
                    "pt_max_dst_abs_cos": me["pt_max_dst_abs_cos"],
                    "rel_state_drift_deg_mean": me["rel_state_drift_deg_mean"],
                    "kernel_pairwise_tv_mean": me["kernel_pairwise_tv_mean"],
                    "pi_prior_post_l1_mean": me["pi_prior_post_l1_mean"],
                    "non_copy_inductive_cand_recall": me["non_copy_inductive_cand_recall"],
                    "query_tilting_beta_mean": me["query_tilting_beta_mean"],
                    "tilted_tv_bound_median": me["tilted_tv_bound_median"],
                    "tail_approx_tv_vs_uncompressed_mean": me["tail_approx_tv_vs_uncompressed_mean"],
                    "eval_decode_ms_per_batch": me["eval_decode_ms_per_batch"],
                    "base_utilization_u0": me["base_utilization_u0"],
                }
            )


def plot_ablation_summary(
    suite_report: dict[str, Any],
    *,
    save_path: Optional[str] = None,
    theme: str = "light",
    dpi: int = 300,
) -> plt.Figure:
    """Render clean 2D publication-grade paired ablation figure (`light` & `dark` themes)."""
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
    seeds = suite_report.get("seeds", [suite_report.get("seed", 42)])
    scope_tag = (
        f"Full Test Split (N={cov['evaluated_queries']:,}, S={len(seeds)})"
        if cov["full_test_verified"]
        else f"Partial Test Eval (N={cov['evaluated_queries']:,}, cov={_fmt_num(cov['eval_coverage']*100, '.1f')}%, S={len(seeds)})"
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

    fig_h = max(4.6, 0.31 * n_rows + 1.4)
    with mpl.rc_context(rc_overrides):
        fig, (ax_delta, ax_abs) = plt.subplots(
            1,
            2,
            figsize=(12.4, fig_h),
            sharey=True,
            constrained_layout=True,
            gridspec_kw={"width_ratios": [1.20, 1.0]},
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
            me = res["mechanistic_evidence"]
            grp = sp["contribution_group"]
            bar_colors.append(group_colors.get(grp, muted))

            lbl = (
                sp["display_name"]
                .replace("Ambient R^d", r"Ambient $\mathbb{R}^d$")
                .replace("R_base", r"$\hat{R}_{\mathrm{base}}$")
                .replace("R_hat(t)", r"$\hat{R}(t)$")
                .replace("K_r(tau|t)", r"$K_r(\tau\mid t)$")
                .replace("pi_{r,0}", r"$\bar{\pi}_{r,0}$")
                .replace("Base P_0", r"Base $P_0$")
                .replace("eta_tilt = 0", r"$\tilde{\eta}_{\mathrm{tilt}}=0$")
                .replace("sg(w_live)", r"$\mathrm{sg}(w_{\mathrm{live}})$")
                .replace("eta_single = sum_j alpha_j eta_{q,j}", r"($\eta_{\mathrm{single}}$)")
                .replace("(1 - eps)", r"$(1 - \epsilon)$")
                .replace("kappa_q", r"$\kappa_q$")
                .replace("gamma = 0", r"$\gamma = 0$")
                .replace("lambda_r = 0", r"$\lambda_r = 0$")
            )
            if len(lbl) > 62 and "$" not in lbl:
                lbl = lbl[:59] + "..."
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
            post_mrrs[idx] = float(me["post_mrr"]) if np.isfinite(me["post_mrr"]) else 0.0
            base_mrrs[idx] = float(me["base_mrr"]) if np.isfinite(me["base_mrr"]) else 0.0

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
        ax_delta.text(
            1.0,
            1.005,
            scope_tag,
            transform=ax_delta.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.4,
            color=muted,
            style="italic",
        )
        ax_delta.legend(loc="lower left", frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=7.4)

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
            label=r"Decoded Posterior $P_{\mathrm{post}}$",
            zorder=3,
        )
        ax_abs.grid(axis="x", color=grid_c, linewidth=0.6, zorder=1)
        ax_abs.set_xlim(0.0, min(1.05, max(float(np.max(post_mrrs)) * 1.12, 0.2)))
        ax_abs.set_xlabel("Filtered Entity MRR")
        ax_abs.set_title(r"(b) Base $P_0$ vs. Posterior $P_{\mathrm{post}}$", loc="left", fontweight="bold", pad=12)
        ax_abs.text(
            1.0,
            1.005,
            suite_report["dataset"],
            transform=ax_abs.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.4,
            color=muted,
            style="italic",
        )
        ax_abs.legend(loc="lower right", frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=7.4)

        for ax in (ax_delta, ax_abs):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight", facecolor=bg)
    return fig
