"""4-Module Internal Representation X-Ray & Failure-Mode Attribution for RELATE.

Runs a zero-mutation, single-pass diagnostic over a trained checkpoint (`0` retraining, `0` model code changes)
to answer whether each of RELATE's 4 core modules is learning healthy representations or bottlenecking:

  1. Module 1 (Spherical Entity Evolution & Dormancy Recurrence):
     - Effective rank `r_eff in [1, d]` (Shannon entropy of normalized singular values) & isotropy of `E^0`, `E_L`, `E*`, `Phi`.
     - Learned dormancy retention curve `mean(g_dorm)` across dyadic log-lag bins `b = 0..K-1`.
     - Geodesic drift `angle(E^0, E_L)` and identity-anchored `angle(E^0, E*)` across active vs. dormant entities.

  2. Module 2 (RATK Relation Dynamics & Out-of-Window Survival):
     - Per-relation temporal profile: learned power-law decay `lambda_r`, recent lag mass `K_r(t-1)`,
       kernel entropy, and dynamic motion `angle(R_r^0, R_r(t))` (verifies static vs. event relation differentiation).
     - Geodesic angle distribution across distinct relations `angle(R_i(t), R_j(t))` (checks against relation collapse).

  3. Module 3 (Dual-Sphere `(E*, Phi, Psi)` & Exact Candidate Pole Recall):
     - Role-identity disentanglement: intra-role vs. inter-role geodesic angles on `Phi` vs. `E*`, plus linear CKA(`E*`, `Phi`).
     - Pre-decoder **Pole Recall@M** (`o_true` captured inside `M` Same poles, `M_c` Cross poles, or `M_p` Peer poles)
       vs. final post-decoder `Hits@1` / `Hits@10` per historical regime — cleanly separating **retrieval bottleneck**
       (Module 3 missed `o_true`) from **scoring/routing bottleneck** (Module 3 found `o_true`, Module 4 suppressed it).

  4. Module 4 (Multi-Pole vMF Routing & True-vs-Rival Logit Anatomy):
     - Family & sub-family mixture weights `(pi_same, pi_ind_base, pi_cross, pi_peer)` stratified by regime.
     - Exact inductive sub-score decomposition `(E* base, Phi role-spectrum, Psi target-receptivity)` comparing
       `score(o_true) - score(o_top1_wrong)` on missed inductive queries (`new_tail`, `cross_relation`, `unseen_pair`),
       plus hub-degree bias check (`deg(o_top1_wrong)` vs. `deg(o_true)`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from analysis.paper_proofs import PROOF_COLORS, PROOF_RC, _save_fig, _write_csv
from datasets.dataset import build_readable_maps
from training.evaluation import (
    HistoricalRegimeEvaluator,
    RankingEvaluator,
    SnapshotCoverage,
    as_quad_tuples,
    compute_pair_ranks,
    compute_raw_ranks,
)


def _effective_rank_and_spectrum(mat: torch.Tensor) -> tuple[float, float, np.ndarray]:
    """Compute Roy-Vetterli effective rank `exp(H(sigma / sum(sigma)))` and top-1 singular share on centered/raw matrix."""
    x = mat.detach().to(dtype=torch.float64, device="cpu")
    if x.ndim != 2 or min(x.shape) == 0:
        return 0.0, 0.0, np.zeros(0, dtype=np.float64)
    x_c = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x_c)
    s_pos = s.clamp_min(1e-15)
    p = s_pos / s_pos.sum()
    entropy = -(p * p.log()).sum().item()
    r_eff = float(math.exp(entropy))
    top1_share = float((s[0] / s_pos.sum()).item())
    p_np = (s / s_pos.sum()).numpy()
    return r_eff, top1_share, p_np


def _linear_cka(x: torch.Tensor, y: torch.Tensor, max_rows: int = 4096) -> float:
    """Linear Centered Kernel Alignment CKA(X, Y) in [0, 1] (`0` = orthogonal feature spaces, `1` = redundant)."""
    a = x.detach().to(dtype=torch.float64, device="cpu")
    b = y.detach().to(dtype=torch.float64, device="cpu")
    n = min(a.size(0), b.size(0))
    if n <= 2:
        return 0.0
    if n > max_rows:
        idx = torch.linspace(0, n - 1, steps=max_rows).round().to(torch.long)
        a = a[idx]
        b = b[idx]
    a = a - a.mean(dim=0, keepdim=True)
    b = b - b.mean(dim=0, keepdim=True)
    xty = a.T @ b
    xtx = a.T @ a
    yty = b.T @ b
    denom = float(torch.linalg. norm(xtx) * torch.linalg.norm(yty))
    if denom <= 1e-15:
        return 0.0
    return float((torch.linalg.norm(xty) ** 2) / denom)


def _geodesic_angles_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    na = F.normalize(a.to(torch.float64), dim=-1)
    nb = F.normalize(b.to(torch.float64), dim=-1)
    cos = (na * nb).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.acos(cos) * (180.0 / math.pi)


def _match_poles_to_targets(
    poles_sub: torch.Tensor,
    act_mask: torch.Tensor,
    ent_unit: torch.Tensor,
    targets_sub: torch.Tensor,
    cos_tol: float = 0.9995,
) -> np.ndarray:
    """Check whether each row's ground-truth target `o_true` is among its active `0`-deg unblurred poles `[N, M, d]`."""
    n_q = int(targets_sub.numel())
    if n_q == 0 or poles_sub is None:
        return np.zeros(n_q, dtype=bool)
    tgt_u = ent_unit[targets_sub].unsqueeze(1)  # [N, 1, d]
    p_u = F.normalize(poles_sub.to(ent_unit.dtype), dim=-1)
    cos = (p_u * tgt_u).sum(dim=-1)
    hit = (act_mask & (cos >= cos_tol)).any(dim=1)
    return hit.detach().cpu().numpy()


@torch.no_grad()
def audit_core_representations(
    trainer: Any,
    test_loader: Any,
    test_dataset: Any,
    ent_answers: Optional[dict] = None,
    *,
    out_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Run a single-pass 4-module internal representation X-Ray on `trainer.model` over `test_loader`."""
    mdl = trainer.model
    dec = mdl.ent_decoder
    evo = mdl.evolution
    ratk = mdl.ratk
    comp = mdl.inductive_composer

    modes_saved = [(m, m.training) for m in mdl.modules()]
    old_aux = getattr(mdl, "last_auxiliary", None)
    save_path = Path(out_dir) if out_dir is not None else (Path(trainer.save_dir) / "xray_audit")
    save_path.mkdir(parents=True, exist_ok=True)

    id2ent, id2rel = build_readable_maps(test_dataset)
    coverage = SnapshotCoverage(test_loader.dataset, "test")
    reg_eval = HistoricalRegimeEvaluator(coverage.ds)
    reg_order = list(HistoricalRegimeEvaluator.REGIME_ORDER)
    reg_to_idx = {k: i for i, k in enumerate(reg_order)}

    # Historical entity degree table from training + validation splits for hub-bias diagnosis:
    n_nodes = int(mdl.num_nodes)
    d = int(mdl.embedding_dim)
    inv_sd = 1.0 / math.sqrt(float(d))
    ent_hist_deg = np.zeros(n_nodes, dtype=np.int64)
    for split_q in (getattr(test_dataset, "train_quads", []), getattr(test_dataset, "valid_quads", [])):
        if split_q is not None and len(split_q):
            q_tups = list(as_quad_tuples(split_q))
            if q_tups:
                arr = np.asarray(q_tups, dtype=np.int64)
                np.add.at(ent_hist_deg, arr[:, 0], 1)
                np.add.at(ent_hist_deg, arr[:, 2], 1)

    cap: dict[str, Any] = {}

    def _dec_pre_hook(_module, args, kwargs):
        cap["args"] = tuple(a.detach() if torch.is_tensor(a) else a for a in args)
        cap["kwargs"] = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in kwargs.items()}

    hook = dec.register_forward_pre_hook(_dec_pre_hook, with_kwargs=True)

    # Accumulators across test snapshots:
    reg_list: list[np.ndarray] = []
    seen_list: list[np.ndarray] = []
    ranks_list: list[np.ndarray] = []

    same_hit_list: list[np.ndarray] = []
    cross_hit_list: list[np.ndarray] = []
    peer_hit_list: list[np.ndarray] = []
    same_cnt_list: list[np.ndarray] = []
    cross_cnt_list: list[np.ndarray] = []
    peer_cnt_list: list[np.ndarray] = []

    pi_same_list: list[np.ndarray] = []
    pi_base_list: list[np.ndarray] = []
    pi_cross_list: list[np.ndarray] = []
    pi_peer_list: list[np.ndarray] = []

    gap_ent_list: list[np.ndarray] = []
    gap_phi_list: list[np.ndarray] = []
    gap_psi_list: list[np.ndarray] = []
    gap_tot_ind_list: list[np.ndarray] = []
    deg_true_list: list[np.ndarray] = []
    deg_rival_list: list[np.ndarray] = []

    ratk_motion_acc: list[np.ndarray] = []
    ratk_k_recent_acc: list[np.ndarray] = []
    ratk_k_ent_acc: list[np.ndarray] = []

    last_e0 = None
    last_el = None
    last_estar = None
    last_phi = None
    last_psi = None
    last_r_base = None
    last_r_dyn = None
    last_gh = None

    try:
        mdl.eval()
        base_e0_proj = F.normalize(mdl.ent_embedding.detach().to(torch.float64), dim=-1) * math.sqrt(float(d))
        last_e0 = base_e0_proj

        for batch in test_loader:
            _, win_start = coverage.check(trainer, batch)
            hg, q, _, ht, t, gh, gt = trainer._prepare_batch(batch)
            if not len(q):
                continue
            cap.clear()
            _, _ = mdl(
                history_graphs=hg,
                target_quads=q,
                history_times=ht,
                target_time=t,
                global_history=gh,
                global_history_times=gt,
                _return_pair_only=True,
                _capture_qualitative=True,
            )
            aux = mdl.last_auxiliary
            pair_scores = aux["pair_ent_score"]
            q_to_pair = aux["q_to_pair"]
            targets = q[:, 2].long()
            n_q = int(len(q))

            flt = RankingEvaluator.lookup_entity_answers(batch[2][0], ent_answers) if ent_answers is not None else None
            if flt is not None:
                _, rk_t = compute_pair_ranks(pair_scores, q_to_pair, targets, flt, strict=True)
            else:
                rk_t = compute_raw_ranks(pair_scores[q_to_pair], targets)
            ranks_list.append(rk_t.detach().cpu().numpy())

            q_cpu = batch[2][0][:, :4].tolist()
            reg_arr = np.empty(n_q, dtype=np.int64)
            seen_arr = np.empty(n_q, dtype=bool)
            for qi, (s_i, r_i, o_i, t_i) in enumerate(q_cpu):
                info = reg_eval.classify_query(int(s_i), int(r_i), int(o_i), int(t_i), win_start)
                reg_arr[qi] = reg_to_idx[info["regime"]]
                seen_arr[qi] = bool(info["subject_seen"])
            reg_list.append(reg_arr)
            seen_list.append(seen_arr)

            # Save snapshot tables for Module 1/2/3 geometry inspection:
            s_args = cap["args"]
            s_kw = cap["kwargs"]
            subject, relation, history, ent_tbl = s_args[:4]
            enc_obj = s_kw.get("encoding")
            last_el = aux.get("_qual_evolved_ent_state", ent_tbl).detach()
            last_estar = ent_tbl.detach()
            phi_cur = enc_obj.role_signatures if enc_obj is not None else s_kw.get("role_signatures")
            if phi_cur is not None:
                last_phi = phi_cur.detach()
            if aux.get("base_rel_state") is not None:
                last_r_base = aux["base_rel_state"].detach()
            if aux.get("_qual_rel_state") is not None:
                last_r_dyn = aux["_qual_rel_state"].detach()
            if gh:
                last_gh = list(gh)

            # Module 2 per-snapshot RATK dynamics:
            if last_r_base is not None and last_r_dyn is not None:
                ang_r = _geodesic_angles_deg(last_r_base, last_r_dyn).cpu().numpy()
                ratk_motion_acc.append(ang_r)
            ev_lk = aux.get("evidence_log_kernel")
            if ev_lk is not None and ev_lk.size(1) > 0:
                k_prob = ev_lk.detach().to(torch.float64).exp().clamp_min(1e-15)
                k_prob = k_prob / k_prob.sum(dim=1, keepdim=True)
                ratk_k_recent_acc.append(k_prob[:, -1].cpu().numpy())
                k_ent = -(k_prob * k_prob.log()).sum(dim=1) / max(math.log(float(k_prob.size(1))), 1e-9)
                ratk_k_ent_acc.append(k_ent.cpu().numpy())

            # Module 3 Pole Recall@M on Unified Pole Pool (exact 0-deg unblurred poles vs `targets`):
            ent_unit = F.normalize(ent_tbl.to(torch.float64), dim=-1)
            sm = enc_obj.same_modes if enc_obj is not None else s_kw.get("same_modes")
            same_v = enc_obj.same if enc_obj is not None else s_kw.get("same")
            sp_poles = enc_obj.sparse_poles if enc_obj is not None else s_kw.get("sparse_poles")
            cm = s_kw.get("cross_modes")
            pm = s_kw.get("peer_modes")

            if sp_poles is not None:
                p_rows_sp, sm_act_sp = sp_poles[:2]
                p_len_cur = int(subject.size(0))
                cnt_p = torch.zeros(p_len_cur, dtype=torch.long, device=subject.device)
                if p_rows_sp.numel() > 0:
                    cnt_p = cnt_p.index_add(0, p_rows_sp, torch.ones_like(p_rows_sp))
                same_cnt_list.append(cnt_p[q_to_pair].detach().cpu().numpy())
                if p_rows_sp.numel() > 0:
                    p_u_sp = F.normalize(sm_act_sp.to(ent_unit.dtype), dim=-1)
                    matched_oids = (p_u_sp @ ent_unit.T).argmax(dim=-1)
                    by_p_sets: list[set[int]] = [set() for _ in range(p_len_cur)]
                    for pi_s, oi_s in zip(p_rows_sp.tolist(), matched_oids.tolist()):
                        by_p_sets[pi_s].add(oi_s)
                    same_hit_list.append(
                        np.array([int(t_o) in by_p_sets[int(p_i)] for p_i, t_o in zip(q_to_pair.tolist(), targets.tolist())], dtype=bool)
                    )
                else:
                    same_hit_list.append(np.zeros(n_q, dtype=bool))
            elif sm is not None:
                has_s0 = (same_v.norm(dim=-1) * inv_sd) > 1e-4 if same_v is not None else sm.new_zeros(sm.size(0), dtype=torch.bool)
                raw_ap = (sm.norm(dim=-1) * inv_sd) > 1e-4
                synth_1 = has_s0 & (~raw_ap.any(dim=1))
                eff_s0 = torch.where(synth_1.unsqueeze(1), same_v, sm[:, 0]) if same_v is not None else sm[:, 0]
                eff_sm = torch.cat((eff_s0.unsqueeze(1), sm[:, 1:]), dim=1)
                act_sm_p = (eff_sm.norm(dim=-1) * inv_sd) > 1e-4
                same_cnt_list.append(act_sm_p.sum(dim=1)[q_to_pair].detach().cpu().numpy())
                same_hit_list.append(_match_poles_to_targets(eff_sm[q_to_pair], act_sm_p[q_to_pair], ent_unit, targets))
            else:
                same_cnt_list.append(np.zeros(n_q, dtype=np.int64))
                same_hit_list.append(np.zeros(n_q, dtype=bool))

            cross_cnt_list.append(np.zeros(n_q, dtype=np.int64))
            cross_hit_list.append(np.zeros(n_q, dtype=bool))
            peer_cnt_list.append(np.zeros(n_q, dtype=np.int64))
            peer_hit_list.append(np.zeros(n_q, dtype=bool))

            # Module 4 Mixture Weights & True-vs-Top1-Wrong Inductive Logit Anatomy:
            cm_kw = dict(s_kw)
            cm_kw.pop("return_embedding", None)
            if sp_poles is not None and sm is None:
                # Materialize dense view for `compose_modes` diagnostics:
                p_rows_sp, sm_act_sp, ev_act_sp, pr_act_sp = sp_poles[:4]
                p_len_cur = int(subject.size(0))
                if p_rows_sp.numel() > 0:
                    deg_sp = torch.zeros(p_len_cur, dtype=torch.long, device=subject.device).index_add(
                        0, p_rows_sp, torch.ones_like(p_rows_sp)
                    )
                    w_cap_sp = max(int(dec.num_same_modes), int(deg_sp.amax().item()))
                    loc_rk = torch.arange(len(p_rows_sp), device=subject.device) - (deg_sp.cumsum(0) - deg_sp)[p_rows_sp]
                    f_idx = p_rows_sp * w_cap_sp + loc_rk
                    sm_d = subject.new_zeros(p_len_cur * w_cap_sp, d).index_copy(0, f_idx, sm_act_sp).view(p_len_cur, w_cap_sp, d)
                    ev_d = subject.new_zeros(p_len_cur * w_cap_sp, d).index_copy(0, f_idx, ev_act_sp).view(p_len_cur, w_cap_sp, d)
                    pr_d = subject.new_full((p_len_cur * w_cap_sp,), -torch.inf).index_copy(0, f_idx, pr_act_sp).view(p_len_cur, w_cap_sp)
                else:
                    w_cap_sp = int(dec.num_same_modes)
                    sm_d = subject.new_zeros(p_len_cur, w_cap_sp, d)
                    ev_d = subject.new_zeros(p_len_cur, w_cap_sp, d)
                    pr_d = subject.new_full((p_len_cur, w_cap_sp), -torch.inf)
                cm_kw["same_modes"] = sm_d
                cm_kw["pole_evidence"] = ev_d
                cm_kw["same_log_priors"] = pr_d
                sm = sm_d
            all_modes, log_w, _, q_ind_sig = dec.compose_modes(
                subject, relation, history, return_sig_query=True, **cm_kw
            )
            n_same_m = int(sm.size(1)) if (sm is not None and getattr(dec, "use_multi_pole_vmf", True)) else (1 if same_v is not None else 0)
            w_prob = log_w.to(torch.float64).exp()
            if n_same_m > 0 and all_modes.size(1) > n_same_m:
                p_same_pair = w_prob[:, :n_same_m].sum(dim=1)
                ind_w = w_prob[:, n_same_m:]
            else:
                p_same_pair = w_prob.new_zeros(w_prob.size(0))
                ind_w = w_prob

            p_base_pair = ind_w[:, 0] if ind_w.size(1) >= 1 else p_same_pair.new_zeros(w_prob.size(0))
            p_cross_pair = p_same_pair.new_zeros(w_prob.size(0))
            p_peer_pair = p_same_pair.new_zeros(w_prob.size(0))

            pi_same_list.append(p_same_pair[q_to_pair].cpu().numpy())
            pi_base_list.append(p_base_pair[q_to_pair].cpu().numpy())
            pi_cross_list.append(p_cross_pair[q_to_pair].cpu().numpy())
            pi_peer_list.append(p_peer_pair[q_to_pair].cpu().numpy())

            # Find top-1 wrong rival `o_rival != o_true` (excluding filtered true answers!) in vectorized pair chunks:
            q_ind_base0 = all_modes[:, n_same_m]  # [P, d]
            phi_tbl = phi_cur

            rival_ids = torch.empty(n_q, dtype=torch.long, device=pair_scores.device)
            blk_q = 2048
            for st_q in range(0, n_q, blk_q):
                ed_q = min(st_q + blk_q, n_q)
                sub_sc = pair_scores[q_to_pair[st_q:ed_q]].detach().clone()
                ar_c = torch.arange(ed_q - st_q, device=sub_sc.device)
                sub_sc[ar_c, targets[st_q:ed_q]] = -torch.inf
                if flt is not None:
                    r_idx_l: list[int] = []
                    c_idx_l: list[int] = []
                    for loc_i, ans_set in enumerate(flt[st_q:ed_q]):
                        if ans_set:
                            r_idx_l.extend([loc_i] * len(ans_set))
                            c_idx_l.extend(ans_set)
                    if r_idx_l:
                        sub_sc[
                            torch.tensor(r_idx_l, dtype=torch.long, device=sub_sc.device),
                            torch.tensor(c_idx_l, dtype=torch.long, device=sub_sc.device),
                        ] = -torch.inf
                rival_ids[st_q:ed_q] = torch.argmax(sub_sc, dim=-1)

            q_b0_exp = q_ind_base0[q_to_pair]
            e_true = ent_tbl[targets]
            e_riv = ent_tbl[rival_ids]
            g_ent = ((q_b0_exp * (e_true - e_riv)).sum(dim=-1) * inv_sd).detach().cpu().numpy()

            if phi_tbl is not None:
                q_sig_exp = q_ind_sig[q_to_pair]
                g_phi = ((q_sig_exp * (phi_tbl[targets] - phi_tbl[rival_ids])).sum(dim=-1) * inv_sd).detach().cpu().numpy()
            else:
                g_phi = np.zeros(n_q, dtype=np.float64)

            g_psi = np.zeros(n_q, dtype=np.float64)

            gap_ent_list.append(g_ent)
            gap_phi_list.append(g_phi)
            gap_psi_list.append(g_psi)
            gap_tot_ind_list.append(g_ent + g_phi + g_psi)
            deg_true_list.append(ent_hist_deg[targets.detach().cpu().numpy()])
            deg_rival_list.append(ent_hist_deg[rival_ids.detach().cpu().numpy()])

    finally:
        hook.remove()
        mdl.last_auxiliary = old_aux
        for m, flag in modes_saved:
            m.training = flag

    # Aggregate query-level arrays:
    reg_idx = np.concatenate(reg_list) if reg_list else np.zeros(0, dtype=np.int64)
    subj_seen = np.concatenate(seen_list) if seen_list else np.zeros(0, dtype=bool)
    ranks = np.concatenate(ranks_list) if ranks_list else np.zeros(0, dtype=np.int64)

    same_hit = np.concatenate(same_hit_list) if same_hit_list else np.zeros(0, dtype=bool)
    cross_hit = np.concatenate(cross_hit_list) if cross_hit_list else np.zeros(0, dtype=bool)
    peer_hit = np.concatenate(peer_hit_list) if peer_hit_list else np.zeros(0, dtype=bool)
    any_pole_hit = same_hit | cross_hit | peer_hit

    same_cnt = np.concatenate(same_cnt_list) if same_cnt_list else np.zeros(0, dtype=np.int64)
    cross_cnt = np.concatenate(cross_cnt_list) if cross_cnt_list else np.zeros(0, dtype=np.int64)
    peer_cnt = np.concatenate(peer_cnt_list) if peer_cnt_list else np.zeros(0, dtype=np.int64)

    pi_same = np.concatenate(pi_same_list) if pi_same_list else np.zeros(0, dtype=np.float64)
    pi_base = np.concatenate(pi_base_list) if pi_base_list else np.zeros(0, dtype=np.float64)
    pi_cross = np.concatenate(pi_cross_list) if pi_cross_list else np.zeros(0, dtype=np.float64)
    pi_peer = np.concatenate(pi_peer_list) if pi_peer_list else np.zeros(0, dtype=np.float64)

    gap_ent = np.concatenate(gap_ent_list) if gap_ent_list else np.zeros(0, dtype=np.float64)
    gap_phi = np.concatenate(gap_phi_list) if gap_phi_list else np.zeros(0, dtype=np.float64)
    gap_psi = np.concatenate(gap_psi_list) if gap_psi_list else np.zeros(0, dtype=np.float64)
    gap_tot_ind = np.concatenate(gap_tot_ind_list) if gap_tot_ind_list else np.zeros(0, dtype=np.float64)
    deg_true = np.concatenate(deg_true_list) if deg_true_list else np.zeros(0, dtype=np.int64)
    deg_rival = np.concatenate(deg_rival_list) if deg_rival_list else np.zeros(0, dtype=np.int64)

    # =========================================================================
    # MODULE 1: Spherical Entity Manifold Spectrum & Dormancy Gate Curve
    # =========================================================================
    seen_ent_mask = torch.from_numpy(ent_hist_deg > 0)
    r_e0, t1_e0, spec_e0 = _effective_rank_and_spectrum(last_e0[seen_ent_mask] if seen_ent_mask.any() else last_e0)
    r_el, t1_el, spec_el = _effective_rank_and_spectrum(last_el[seen_ent_mask] if (last_el is not None and seen_ent_mask.any()) else last_e0)
    r_es, t1_es, spec_es = _effective_rank_and_spectrum(last_estar[seen_ent_mask] if (last_estar is not None and seen_ent_mask.any()) else last_e0)
    r_phi, t1_phi, spec_phi = (
        _effective_rank_and_spectrum(last_phi[seen_ent_mask] if seen_ent_mask.any() else last_phi)
        if last_phi is not None
        else (0.0, 0.0, np.zeros(0))
    )

    drift_e0_el = (
        _geodesic_angles_deg(last_e0.to(last_el.device), last_el).cpu().numpy()
        if last_el is not None
        else np.zeros(n_nodes)
    )
    drift_e0_es = (
        _geodesic_angles_deg(last_e0.to(last_estar.device), last_estar).cpu().numpy()
        if last_estar is not None
        else np.zeros(n_nodes)
    )

    dormancy_curve: list[dict[str, Any]] = []
    if hasattr(evo, "dormancy_lag_emb") and hasattr(evo, "dormancy_gate"):
        n_bins = int(evo.dormancy_lag_emb.num_embeddings)
        wd, wl = evo.dormancy_gate.weight.detach().chunk(2, dim=1)
        b_g = evo.dormancy_gate.bias.detach()
        # Probe on actual tangent displacements `delta = E_L - E^0` of active entities:
        if last_el is not None and seen_ent_mask.any():
            e0_d = last_e0.to(device=wd.device, dtype=wd.dtype)[seen_ent_mask.to(wd.device)]
            el_d = last_el.to(device=wd.device, dtype=wd.dtype)[seen_ent_mask.to(wd.device)]
            if e0_d.size(0) > 2048:
                e0_d = e0_d[:2048]
                el_d = el_d[:2048]
            cos_d = (e0_d * el_d).sum(dim=-1, keepdim=True) / float(d)
            delta_sample = el_d - cos_d * e0_d
        else:
            delta_sample = torch.zeros((1, d), device=wd.device, dtype=wd.dtype)
        base_proj = torch.addmm(b_g, delta_sample, wd.T)
        for b_idx in range(n_bins):
            lag_v = evo.dormancy_lag_emb.weight[b_idx : b_idx + 1].detach()
            g_val = torch.sigmoid(base_proj + lag_v @ wl.T).mean().item()
            lo_gap = (1 << b_idx) - 1
            hi_gap = (1 << (b_idx + 1)) - 2
            dormancy_curve.append({
                "bin": b_idx,
                "gap_range": f"{lo_gap}" if lo_gap == hi_gap else (f"{lo_gap}..{hi_gap}" if b_idx < n_bins - 1 else f">={lo_gap}"),
                "mean_retention_gate": float(g_val),
            })

    module1_summary = {
        "dim_d": d,
        "seen_entities": int(seen_ent_mask.sum().item()),
        "cold_entities": int((~seen_ent_mask).sum().item()),
        "effective_rank_E0": r_e0,
        "effective_rank_EL": r_el,
        "effective_rank_Estar": r_es,
        "effective_rank_Phi": r_phi,
        "top1_singular_share_Estar": t1_es,
        "top1_singular_share_Phi": t1_phi,
        "spectrum_Estar": spec_es.tolist(),
        "spectrum_Phi": spec_phi.tolist(),
        "mean_drift_deg_E0_to_EL_seen": float(drift_e0_el[ent_hist_deg > 0].mean()) if (ent_hist_deg > 0).any() else 0.0,
        "mean_drift_deg_E0_to_Estar_seen": float(drift_e0_es[ent_hist_deg > 0].mean()) if (ent_hist_deg > 0).any() else 0.0,
        "mean_drift_deg_E0_to_Estar_cold": float(drift_e0_es[ent_hist_deg == 0].mean()) if (ent_hist_deg == 0).any() else 0.0,
        "dormancy_curve": dormancy_curve,
    }

    # =========================================================================
    # MODULE 2: RATK Relation Geometry, Motion & Out-of-Window Decay `lambda_r`
    # =========================================================================
    num_rels = int(mdl.num_rels)
    raw_rels = int(mdl.raw_num_rels)
    rel_lambdas = np.zeros(num_rels, dtype=np.float64)
    if comp is not None and last_r_dyn is not None:
        ratk_sl = None
        if ratk is not None and hasattr(ratk, "retention_rates") and last_r_base is not None:
            _, ratk_sl = ratk.retention_rates(last_r_base)
        lam_t = comp.compute_rel_lambda(last_r_dyn, ratk_slow=ratk_sl).squeeze(-1)
        rel_lambdas = lam_t.detach().cpu().numpy()

    mean_motion_r = np.mean(np.stack(ratk_motion_acc, axis=0), axis=0) if ratk_motion_acc else np.zeros(num_rels)
    mean_krecent_r = np.mean(np.stack(ratk_k_recent_acc, axis=0), axis=0) if ratk_k_recent_acc else np.zeros(num_rels)
    mean_kent_r = np.mean(np.stack(ratk_k_ent_acc, axis=0), axis=0) if ratk_k_ent_acc else np.zeros(num_rels)

    rel_pairwise_angles: np.ndarray = np.zeros(0, dtype=np.float64)
    rel_cos_matrix: np.ndarray = np.zeros((0, 0), dtype=np.float64)
    if last_r_dyn is not None:
        r_fwd = F.normalize(last_r_dyn[: min(raw_rels, 24)].to(torch.float64), dim=-1).cpu()
        cos_m = (r_fwd @ r_fwd.T).clamp(-1.0, 1.0)
        rel_cos_matrix = cos_m.numpy()
        r_all_fwd = F.normalize(last_r_dyn[:raw_rels].to(torch.float64), dim=-1).cpu()
        if r_all_fwd.size(0) >= 2:
            iu = torch.triu_indices(r_all_fwd.size(0), r_all_fwd.size(0), offset=1)
            ang_pairs = torch.acos((r_all_fwd[iu[0]] * r_all_fwd[iu[1]]).sum(dim=-1).clamp(-1.0, 1.0)) * (180.0 / math.pi)
            rel_pairwise_angles = ang_pairs.numpy()

    rel_profiles: list[dict[str, Any]] = []
    for rid in range(raw_rels):
        r_name = id2rel.get(rid, f"rel_{rid}")
        rel_profiles.append({
            "rel_id": rid,
            "relation": str(r_name),
            "lambda_out_decay": float(rel_lambdas[rid]),
            "recent_slot_mass_Kt1": float(mean_krecent_r[rid]),
            "normalized_kernel_entropy": float(mean_kent_r[rid]),
            "mean_motion_deg": float(mean_motion_r[rid]),
        })
    rel_profiles_sorted = sorted(rel_profiles, key=lambda x: x["lambda_out_decay"])

    module2_summary = {
        "raw_num_rels": raw_rels,
        "lambda_min": float(rel_lambdas[:raw_rels].min()) if raw_rels else 0.0,
        "lambda_median": float(np.median(rel_lambdas[:raw_rels])) if raw_rels else 0.0,
        "lambda_max": float(rel_lambdas[:raw_rels].max()) if raw_rels else 0.0,
        "lambda_std": float(rel_lambdas[:raw_rels].std()) if raw_rels else 0.0,
        "pairwise_rel_angle_min_deg": float(rel_pairwise_angles.min()) if rel_pairwise_angles.size else 90.0,
        "pairwise_rel_angle_median_deg": float(np.median(rel_pairwise_angles)) if rel_pairwise_angles.size else 90.0,
        "mean_dynamic_motion_deg": float(mean_motion_r[:raw_rels].mean()) if raw_rels else 0.0,
        "most_persistent_relations": rel_profiles_sorted[:5],
        "most_transient_relations": list(reversed(rel_profiles_sorted[-5:])),
        "rel_cos_matrix_top": rel_cos_matrix.tolist(),
        "rel_names_top": [str(id2rel.get(i, f"r{i}"))[:22] for i in range(min(raw_rels, 24))],
    }
    _write_csv(save_path / "xray_module2_relations.csv", rel_profiles_sorted)

    # =========================================================================
    # MODULE 3: Dual-Sphere `(E*, Phi, Psi)` Disentanglement & Pole Recall@M
    # =========================================================================
    cka_e_phi = (
        _linear_cka(last_estar[seen_ent_mask], last_phi[seen_ent_mask])
        if (last_estar is not None and last_phi is not None and int(seen_ent_mask.sum().item()) > 4)
        else 0.0
    )
    same_role_angle_e = float("nan")
    same_role_angle_phi = float("nan")
    rand_pair_angle_e = float("nan")
    rand_pair_angle_phi = float("nan")

    if last_estar is not None and last_phi is not None and last_gh:
        role_buckets: dict[int, set[int]] = {}
        for g in last_gh[-min(len(last_gh), 8) :]:
            if g.edge_index.numel():
                et_t = getattr(g, "edge_type", None)
                if et_t is None:
                    et_t = getattr(g, "edge_attr", None)
                if et_t is None:
                    continue
                s_l, r_l = torch.stack((g.edge_index[0], et_t.reshape(-1))).detach().cpu().numpy()
                for u_i, r_j in zip(s_l, r_l):
                    b_set = role_buckets.setdefault(int(r_j), set())
                    if len(b_set) < 48:
                        b_set.add(int(u_i))
        p_u_list: list[int] = []
        p_v_list: list[int] = []
        for ents_set in role_buckets.values():
            ents_l = sorted(ents_set)
            for idx_a in range(min(len(ents_l) - 1, 16)):
                p_u_list.append(ents_l[idx_a])
                p_v_list.append(ents_l[idx_a + 1])
                if len(p_u_list) >= 2048:
                    break
            if len(p_u_list) >= 2048:
                break
        if p_u_list:
            iu_t = torch.tensor(p_u_list, dtype=torch.long, device=last_estar.device)
            iv_t = torch.tensor(p_v_list, dtype=torch.long, device=last_estar.device)
            same_role_angle_e = float(_geodesic_angles_deg(last_estar[iu_t], last_estar[iv_t]).mean().item())
            same_role_angle_phi = float(_geodesic_angles_deg(last_phi[iu_t], last_phi[iv_t]).mean().item())

        seen_ids = torch.where(seen_ent_mask.to(last_estar.device))[0]
        if seen_ids.numel() >= 32:
            n_rp = min(2048, seen_ids.numel() // 2)
            ra = seen_ids[:n_rp]
            rb = seen_ids[n_rp : 2 * n_rp]
            rand_pair_angle_e = float(_geodesic_angles_deg(last_estar[ra], last_estar[rb]).mean().item())
            rand_pair_angle_phi = float(_geodesic_angles_deg(last_phi[ra], last_phi[rb]).mean().item())

    psi_seen_norm = (
        float(last_psi[seen_ent_mask.to(last_psi.device)].norm(dim=-1).mean().item())
        if (last_psi is not None and seen_ent_mask.any())
        else 0.0
    )
    psi_cold_norm = (
        float(last_psi[(~seen_ent_mask).to(last_psi.device)].norm(dim=-1).mean().item())
        if (last_psi is not None and (~seen_ent_mask).any())
        else 0.0
    )

    # =========================================================================
    # MODULE 3 + 4 Joint Regime Funnel: Pole Recall -> Routing Weights -> Logit Anatomy
    # =========================================================================
    regime_specs: list[tuple[str, np.ndarray]] = [
        (r_name, reg_idx == reg_to_idx[r_name]) for r_name in reg_order
    ]
    u_idx = reg_to_idx["unseen_pair"]
    regime_specs.extend([
        ("inductive_all", (reg_idx != reg_to_idx["repeat_in_window"]) & (reg_idx != reg_to_idx["repeat_out_window"])),
        ("unseen_pair (seen_subject)", (reg_idx == u_idx) & subj_seen),
        ("unseen_pair (cold_subject)", (reg_idx == u_idx) & (~subj_seen)),
    ])

    regime_xray_rows: list[dict[str, Any]] = []
    for label, mask in regime_specs:
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        rk_m = ranks[mask]
        miss_m = mask & (ranks > 1)
        n_miss = int(miss_m.sum())
        g_sel = miss_m if n_miss > 0 else mask

        s_rec = float(same_hit[mask].mean())
        c_rec = float(cross_hit[mask].mean())
        p_rec = float(peer_hit[mask].mean())
        any_rec = float(any_pole_hit[mask].mean())
        h1 = float((rk_m <= 1).mean())
        h10 = float((rk_m <= 10).mean())
        mrr_v = float((1.0 / rk_m.astype(np.float64)).mean())

        # Conditional Hit@10 GIVEN o_true WAS inside Cross/Peer poles vs NOT in poles:
        in_ind_pole = mask & (cross_hit | peer_hit)
        out_ind_pole = mask & (~any_pole_hit)
        h10_when_in_pole = float((ranks[in_ind_pole] <= 10).mean()) if in_ind_pole.any() else float("nan")
        h10_when_no_pole = float((ranks[out_ind_pole] <= 10).mean()) if out_ind_pole.any() else float("nan")

        regime_xray_rows.append({
            "regime": label,
            "count": cnt,
            "mrr": mrr_v,
            "hits@1": h1,
            "hits@10": h10,
            "same_pole_recall": s_rec,
            "cross_pole_recall": c_rec,
            "peer_pole_recall": p_rec,
            "any_pole_recall": any_rec,
            "mean_active_poles_S_C_P": f"{same_cnt[mask].mean():.1f}/{cross_cnt[mask].mean():.1f}/{peer_cnt[mask].mean():.1f}",
            "h10_given_in_ind_pole": h10_when_in_pole,
            "h10_given_no_pole": h10_when_no_pole,
            "mean_pi_same": float(pi_same[mask].mean()),
            "mean_pi_ind_base": float(pi_base[mask].mean()),
            "mean_pi_cross": float(pi_cross[mask].mean()),
            "mean_pi_peer": float(pi_peer[mask].mean()),
            "miss_gap_Estar": float(gap_ent[g_sel].mean()),
            "miss_gap_Phi": float(gap_phi[g_sel].mean()),
            "miss_gap_Psi": float(gap_psi[g_sel].mean()),
            "miss_gap_ind_total": float(gap_tot_ind[g_sel].mean()),
            "median_deg_true_on_miss": float(np.median(deg_true[g_sel])),
            "median_deg_rival_on_miss": float(np.median(deg_rival[g_sel])),
        })

    _write_csv(save_path / "xray_regime_funnel_and_logits.csv", regime_xray_rows)

    # Automated health diagnosis bullets based on quantitative thresholds:
    diagnoses: list[str] = []
    if r_es >= 0.70 * d:
        diagnoses.append(
            f"[OK - Module 1] Khong gian thuc the E* su dung tot chieu d={d} (Effective Rank = {r_es:.1f}/{d}, khong bi sup chieu)."
        )
    else:
        diagnoses.append(
            f"[WARN - Module 1] E* co dau hieu co cum chieu thap (Effective Rank = {r_es:.1f}/{d}, top-1 SV chiem {100*t1_es:.1f}%)."
        )

    if cka_e_phi <= 0.35 and (math.isnan(same_role_angle_phi) or same_role_angle_phi + 5.0 < same_role_angle_e):
        diagnoses.append(
            f"[OK - Module 3] Mat cau kep (E*, Phi) tach biet ro Dinh danh va Vai tro: CKA(E*, Phi) = {cka_e_phi:.3f}, "
            f"cung vai tro gom goc {same_role_angle_phi:.1f} deg tren Phi nhung van giu {same_role_angle_e:.1f} deg tren E*."
        )
    else:
        diagnoses.append(
            f"[WARN - Module 3] Tach biet (E*, Phi) chua triet de: CKA(E*, Phi) = {cka_e_phi:.3f}, "
            f"goc cung vai tro Phi={same_role_angle_phi:.1f} deg vs E*={same_role_angle_e:.1f} deg."
        )

    by_reg = {r["regime"]: r for r in regime_xray_rows}
    if "new_tail" in by_reg:
        nt = by_reg["new_tail"]
        if nt["mean_pi_same"] > 0.55:
            diagnoses.append(
                f"[BOTTLENECK - Module 4 on new_tail] Cong pi_same dang chiem trung binh {100*nt['mean_pi_same']:.1f}% xac suat "
                f"tren ca cac truy van `new_tail` (noi dap an dung KHONG nam trong Same), bop nghet nhanh Inductive con {100*(1-nt['mean_pi_same']):.1f}%!"
            )
        ind_pole_rec_nt = nt["cross_pole_recall"] + nt["peer_pole_recall"]
        if ind_pole_rec_nt < 0.15:
            diagnoses.append(
                f"[BOTTLENECK - Module 3 on new_tail] Pole Recall cua Cross+Peer tren `new_tail` chi dat {100*ind_pole_rec_nt:.1f}% "
                f"(Cross={100*nt['cross_pole_recall']:.1f}%, Peer={100*nt['peer_pole_recall']:.1f}%) -> da so ca `new_tail` phu thuoc vao nen lien tuc (E*, Phi, Psi)."
            )
        if nt["median_deg_rival_on_miss"] > 2.5 * max(nt["median_deg_true_on_miss"], 1.0):
            diagnoses.append(
                f"[BOTTLENECK - Hub Bias on new_tail] Khi doan sai tren `new_tail`, ung vien Top-1 sai co bac lich su trung vi "
                f"{nt['median_deg_rival_on_miss']:.0f} vs dap an dung {nt['median_deg_true_on_miss']:.0f} "
                f"(Delta logit E*={nt['miss_gap_Estar']:+.2f}, Phi={nt['miss_gap_Phi']:+.2f}, Psi={nt['miss_gap_Psi']:+.2f})."
            )

    if "repeat_out_window" in by_reg and by_reg["repeat_out_window"]["count"] > 0:
        ro = by_reg["repeat_out_window"]
        diagnoses.append(
            f"[DIAGNOSIS - repeat_out_window] Same Pole Recall ngoai cua so dat {100*ro['same_pole_recall']:.1f}% "
            f"(Hits@10 = {100*ro['hits@10']:.1f}%, pi_same = {100*ro['mean_pi_same']:.1f}%)."
        )

    bundle = {
        "dataset": str(trainer.dataset_config.get("dataset", "TKG")),
        "total_test_queries": int(ranks.size),
        "module1_entity_manifold": module1_summary,
        "module2_ratk_dynamics": module2_summary,
        "module3_dual_sphere": {
            "linear_cka_Estar_Phi": cka_e_phi,
            "same_role_angle_Estar_deg": same_role_angle_e,
            "same_role_angle_Phi_deg": same_role_angle_phi,
            "random_pair_angle_Estar_deg": rand_pair_angle_e,
            "random_pair_angle_Phi_deg": rand_pair_angle_phi,
            "mean_Psi_norm_seen": psi_seen_norm,
            "mean_Psi_norm_cold": psi_cold_norm,
        },
        "regime_funnel_and_logits": regime_xray_rows,
        "automated_diagnoses": diagnoses,
    }
    (save_path / "xray_audit_report.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    (save_path / "xray_audit_report.md").write_text(format_xray_report(bundle), encoding="utf-8")
    return bundle


def format_xray_report(bundle: dict[str, Any]) -> str:
    """Format a concise, actionable text/Markdown X-Ray report across all 4 core modules."""
    m1 = bundle["module1_entity_manifold"]
    m2 = bundle["module2_ratk_dynamics"]
    m3 = bundle["module3_dual_sphere"]
    rows = bundle["regime_funnel_and_logits"]

    lines = [
        f"# RELATE 4-Module Internal Representation X-Ray ({bundle['dataset']} | N={bundle['total_test_queries']:,})",
        "",
        "## 0. Automated Bottleneck & Representation Health Diagnosis",
    ]
    for d_line in bundle["automated_diagnoses"]:
        lines.append(f"- {d_line}")

    lines.extend([
        "",
        "## 1. Module 1 — Spherical Entity Manifold Spectrum & Dormancy Gate",
        f"- **Effective Rank (`r_eff / {m1['dim_d']}`):** `E^0 = {m1['effective_rank_E0']:.2f}` -> "
        f"`E_L = {m1['effective_rank_EL']:.2f}` -> `E* = {m1['effective_rank_Estar']:.2f}` | "
        f"`Phi = {m1['effective_rank_Phi']:.2f}` (Top-1 SV share: `E* = {100*m1['top1_singular_share_Estar']:.1f}%`, `Phi = {100*m1['top1_singular_share_Phi']:.1f}%`)",
        f"- **Geodesic Drift from Identity Anchor `E^0`:** `angle(E^0, E_L) = {m1['mean_drift_deg_E0_to_EL_seen']:.2f} deg` -> "
        f"`angle(E^0, E*) = {m1['mean_drift_deg_E0_to_Estar_seen']:.2f} deg` (seen) | `{m1['mean_drift_deg_E0_to_Estar_cold']:.4f} deg` (cold, exact 0 = sharp anchor)",
    ])
    if m1["dormancy_curve"]:
        dc_Sample = [m1["dormancy_curve"][i] for i in sorted({0, 1, 2, 4, 8, len(m1["dormancy_curve"]) - 1}) if i < len(m1["dormancy_curve"])]
        dc_str = " | ".join(f"gap `{c['gap_range']}`: `{c['mean_retention_gate']:.3f}`" for c in dc_Sample)
        lines.append(f"- **Dormancy Recurrence Gate `g_dorm` by Gap:** {dc_str}")

    lines.extend([
        "",
        "## 2. Module 2 — RATK Relation Dynamics & Out-of-Window Survival `lambda_r`",
        f"- **Pairwise Relation Geodesic Separation:** min `{m2['pairwise_rel_angle_min_deg']:.1f} deg` | median `{m2['pairwise_rel_angle_median_deg']:.1f} deg` "
        f"| mean dynamic motion `angle(R^0, R(t)) = {m2['mean_dynamic_motion_deg']:.2f} deg`",
        f"- **Out-of-Window Power-Law Decay `lambda_r`:** min `{m2['lambda_min']:.3f}` | median `{m2['lambda_median']:.3f}` | max `{m2['lambda_max']:.3f}` (std `{m2['lambda_std']:.3f}`)",
    ])
    if m2["most_persistent_relations"]:
        pers_s = ", ".join(f"`{r['relation']}` (lam={r['lambda_out_decay']:.2f}, K_t-1={r['recent_slot_mass_Kt1']:.2f})" for r in m2["most_persistent_relations"][:3])
        tran_s = ", ".join(f"`{r['relation']}` (lam={r['lambda_out_decay']:.2f}, K_t-1={r['recent_slot_mass_Kt1']:.2f})" for r in m2["most_transient_relations"][:3])
        lines.append(f"  - *Most persistent (long-memory):* {pers_s}")
        lines.append(f"  - *Most transient (fast-decay):* {tran_s}")

    lines.extend([
        "",
        "## 3. Module 3 — Dual-Sphere `(E*, Phi, Psi)` Disentanglement",
        f"- **Cross-Manifold Orthogonality:** `Linear CKA(E*, Phi) = {m3['linear_cka_Estar_Phi']:.4f}` (`0` = independent, `1` = duplicate)",
        f"- **Co-Role Clustering vs. Point Separation:** Entities sharing a role cluster at `{m3['same_role_angle_Phi_deg']:.1f} deg` on `Phi` "
        f"(vs. `{m3['random_pair_angle_Phi_deg']:.1f} deg` random) while remaining `{m3['same_role_angle_Estar_deg']:.1f} deg` apart on `E*` "
        f"(vs. `{m3['random_pair_angle_Estar_deg']:.1f} deg` random).",
        f"- **Concentration-Calibrated Receptivity `||Psi_v||_2`:** seen entities `{m3['mean_Psi_norm_seen']:.3f}` | cold entities `{m3['mean_Psi_norm_cold']:.4f}` (`0` = zero cold noise).",
        "",
        "## 4. Module 3 -> Module 4 Funnel: Pole Recall@M, Mixture Routing & Missed-Query Logit Gaps",
        "| Regime | N | MRR | H@10 | Pole Recall (Same / Cross / Peer) | H@10 (In-Ind-Pole / No-Pole) | Routing `pi` (Same / Base / Cross / Peer) | Miss Gap `(E* / Phi / Psi)` | Med. Deg `(True / Rival)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows:
        in_p = "  -  " if math.isnan(r["h10_given_in_ind_pole"]) else f"{100*r['h10_given_in_ind_pole']:4.1f}%"
        no_p = "  -  " if math.isnan(r["h10_given_no_pole"]) else f"{100*r['h10_given_no_pole']:4.1f}%"
        lines.append(
            f"| `{r['regime']}` | {r['count']:,} | {r['mrr']:.4f} | {100*r['hits@10']:5.1f}% | "
            f"`{100*r['same_pole_recall']:4.1f}% / {100*r['cross_pole_recall']:4.1f}% / {100*r['peer_pole_recall']:4.1f}%` | "
            f"`{in_p} / {no_p}` | "
            f"`{r['mean_pi_same']:.2f} / {r['mean_pi_ind_base']:.2f} / {r['mean_pi_cross']:.2f} / {r['mean_pi_peer']:.2f}` | "
            f"`{r['miss_gap_Estar']:+.2f} / {r['miss_gap_Phi']:+.2f} / {r['miss_gap_Psi']:+.2f}` | "
            f"`{r['median_deg_true_on_miss']:.0f} / {r['median_deg_rival_on_miss']:.0f}` |"
        )
    return "\n".join(lines)


def plot_xray_dashboard(
    bundle: dict[str, Any],
    *,
    out_dir: Optional[str | Path] = None,
    show: bool = True,
) -> Path:
    """Render a 2x2 publication-grade Internal Representation X-Ray Dashboard (saved as PDF + PNG)."""
    m1 = bundle["module1_entity_manifold"]
    m2 = bundle["module2_ratk_dynamics"]
    m3 = bundle["module3_dual_sphere"]
    rows = bundle["regime_funnel_and_logits"]
    by_reg = {r["regime"]: r for r in rows}

    with plt.rc_context(PROOF_RC):
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
        fig.suptitle(
            f"RELATE 4-Module Internal Representation X-Ray ({bundle['dataset']}, d={m1['dim_d']})",
            fontsize=11.5,
            fontweight="bold",
        )

        # Panel (a) Module 1: Singular Value Spectrum of E* & Phi + Dormancy Retention Inset
        ax1 = axes[0, 0]
        sp_e = np.asarray(m1["spectrum_Estar"], dtype=np.float64)
        sp_p = np.asarray(m1["spectrum_Phi"], dtype=np.float64)
        if sp_e.size:
            idx_x = np.arange(1, sp_e.size + 1)
            ax1.plot(idx_x, np.cumsum(sp_e), marker="o", markersize=3.5, color=PROOF_COLORS["blue"],
                     label=f"$E^*$ Point Manifold ($r_{{\\mathrm{{eff}}}}={m1['effective_rank_Estar']:.1f}/{m1['dim_d']}$)")
        if sp_p.size:
            idx_p = np.arange(1, sp_p.size + 1)
            ax1.plot(idx_p, np.cumsum(sp_p), marker="s", markersize=3.5, color=PROOF_COLORS["green"],
                     label=f"$\\Phi$ Role Manifold ($r_{{\\mathrm{{eff}}}}={m1['effective_rank_Phi']:.1f}/{m1['dim_d']}$)")
        if sp_e.size:
            ax1.plot(idx_x, idx_x / float(sp_e.size), linestyle=":", color=PROOF_COLORS["slate"],
                     label="Ideal Uniform Isotropy")
        ax1.set_title("(a) [Module 1 & 3] Dual-Sphere Singular Spectrum & CKA")
        ax1.set_xlabel("Singular Component Index $i$")
        ax1.set_ylabel("Cumulative Spectral Mass")
        ax1.set_ylim(0.0, 1.05)
        ax1.grid(True)
        ax1.legend(loc="lower right", frameon=True)
        ax1.text(
            0.04, 0.84,
            f"CKA($E^*, \\Phi$) = {m3['linear_cka_Estar_Phi']:.3f}\n"
            f"Co-role $\\angle\\Phi$: {m3['same_role_angle_Phi_deg']:.1f}° vs $\\angle E^*$: {m3['same_role_angle_Estar_deg']:.1f}°",
            transform=ax1.transAxes,
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
        )

        # Panel (b) Module 2: Per-Relation Dynamics (Recent Kernel Mass K_r(t-1) vs Out-of-Window Decay lambda_r)
        ax2 = axes[0, 1]
        r_top = m2["most_persistent_relations"] + m2["most_transient_relations"]
        seen_rids = set()
        uniq_r = []
        for item in r_top:
            if item["rel_id"] not in seen_rids:
                seen_rids.add(item["rel_id"])
                uniq_r.append(item)
        if uniq_r:
            xs = [r["lambda_out_decay"] for r in uniq_r]
            ys = [r["recent_slot_mass_Kt1"] for r in uniq_r]
            cs = [r["mean_motion_deg"] for r in uniq_r]
            sc = ax2.scatter(xs, ys, c=cs, cmap="viridis", s=58, edgecolors="black", linewidths=0.6, zorder=3)
            cbar = fig.colorbar(sc, ax=ax2, pad=0.02)
            cbar.set_label("Dynamic Drift $\\angle(R_r^0, R_r(t))$ (°)", fontsize=8.0)
            for r in uniq_r[:8]:
                ax2.annotate(
                    r["relation"][:18],
                    (r["lambda_out_decay"], r["recent_slot_mass_Kt1"]),
                    xytext=(4, 3),
                    textcoords="offset points",
                    fontsize=7.3,
                )
        ax2.set_title("(b) [Module 2] RATK Temporal Specialization ($\\lambda_r$ vs. $K_r(t-1)$)")
        ax2.set_xlabel("Learned Out-of-Window Decay Rate $\\lambda_r$")
        ax2.set_ylabel("Immediate Lag Kernel Weight $K_r(t-1)$")
        ax2.grid(True)

        # Panel (c) Module 3 -> 4 Funnel: Pre-Decoder Pole Recall@M vs Final Hits@10 across Non-Trivial Regimes
        ax3 = axes[1, 0]
        target_regs = [k for k in ("repeat_in_window", "repeat_out_window", "cross_relation", "new_tail", "unseen_pair") if k in by_reg]
        x_pos = np.arange(len(target_regs))
        w_bar = 0.26
        pole_vals = [100.0 * by_reg[k]["any_pole_recall"] for k in target_regs]
        h10_vals = [100.0 * by_reg[k]["hits@10"] for k in target_regs]
        pi_s_vals = [100.0 * by_reg[k]["mean_pi_same"] for k in target_regs]
        ax3.bar(x_pos - w_bar, pole_vals, width=w_bar, color=PROOF_COLORS["sky"], edgecolor="black", linewidth=0.5,
                label="Module 3 Any-Pole Recall@M (%)")
        ax3.bar(x_pos, h10_vals, width=w_bar, color=PROOF_COLORS["blue"], edgecolor="black", linewidth=0.5,
                label="Module 4 Final Filtered Hits@10 (%)")
        ax3.bar(x_pos + w_bar, pi_s_vals, width=w_bar, color=PROOF_COLORS["orange"], edgecolor="black", linewidth=0.5,
                label="Mean Gate $\\pi_{q,\\mathrm{same}}$ (%)")
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels([k.replace("_window", "").replace("_relation", "") for k in target_regs], rotation=12)
        ax3.set_ylabel("Percentage (%)")
        ax3.set_ylim(0.0, 108.0)
        ax3.set_title("(c) [Module 3 → 4] Candidate Pole Recall vs. Routing & Final Hits@10")
        ax3.grid(True, axis="y")
        ax3.legend(loc="upper right", frameon=True)

        # Panel (d) Module 4 Logit Anatomy on Missed Queries: score(o_true) - score(o_top1_wrong) by Subspace
        ax4 = axes[1, 1]
        ind_regs = [k for k in ("repeat_out_window", "cross_relation", "new_tail", "unseen_pair (seen_subject)", "unseen_pair (cold_subject)") if k in by_reg]
        if not ind_regs:
            ind_regs = target_regs
        x4 = np.arange(len(ind_regs))
        w4 = 0.25
        g_e = [by_reg[k]["miss_gap_Estar"] for k in ind_regs]
        g_p = [by_reg[k]["miss_gap_Phi"] for k in ind_regs]
        g_r = [by_reg[k]["miss_gap_Psi"] for k in ind_regs]
        ax4.axhline(0.0, color="black", linewidth=0.85, linestyle="-")
        ax4.bar(x4 - w4, g_e, width=w4, color=PROOF_COLORS["blue"], edgecolor="black", linewidth=0.5,
                label="$\\Delta$ Point Identity $\\langle z_q^{\\mathrm{ind,0}}, E^*\\rangle / \\sqrt{d}$")
        ax4.bar(x4, g_p, width=w4, color=PROOF_COLORS["green"], edgecolor="black", linewidth=0.5,
                label="$\\Delta$ Role Spectrum $\\langle z_q^{\\mathrm{sig}}, \\Phi\\rangle / \\sqrt{d}$")
        ax4.bar(x4 + w4, g_r, width=w4, color=PROOF_COLORS["vermillion"], edgecolor="black", linewidth=0.5,
                label="$\\Delta$ Target Receptivity $\\langle z_q^{\\mathrm{rec}}, \\Psi\\rangle / \\sqrt{d}$")
        ax4.set_xticks(x4)
        ax4.set_xticklabels(
            [k.replace("unseen_pair ", "unseen\n").replace("_window", "").replace("_relation", "") for k in ind_regs],
            fontsize=7.8,
        )
        ax4.set_ylabel("Logit Margin (`o_true - o_top1_wrong`)")
        ax4.set_title("(d) [Module 4] Missed-Query Logit Anatomy (`< 0` = Subspace Favors Wrong Rival)")
        ax4.grid(True, axis="y")
        ax4.legend(loc="best", frameon=True)

        if out_dir is not None:
            saved = _save_fig(fig, Path(out_dir), "fig_xray_4module_representations")
        else:
            saved = Path("fig_xray_4module_representations.pdf")
        if show:
            plt.show()
        plt.close(fig)
        return saved
