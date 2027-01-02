"""Read-only 1-pass validation bottleneck audit implementing Diagnostics 1, 2, and 3."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import csv
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from datasets import history_ops
from training.evaluation import HistoricalRegimeEvaluator, SnapshotCoverage, compute_filtered_ranks
from training import losses


def _save_csv(folder: Path | str | None, name: str, rows: list[dict[str, Any]]) -> None:
    if folder is None or not rows:
        return
    path = Path(folder) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _chunked_filtered_ranks(
    pair_scores: torch.Tensor, q_to_pair: torch.Tensor, targets: torch.Tensor, filters: list[set[int]]
) -> torch.Tensor:
    parts = []
    for st in range(0, len(q_to_pair), 512):
        ed = min(st + 512, len(q_to_pair))
        parts.append(
            compute_filtered_ranks(pair_scores[q_to_pair[st:ed]], targets[st:ed], filters[st:ed], strict=True)
        )
    return torch.cat(parts, dim=0) if parts else torch.empty(0, dtype=torch.long)


def _metrics_from_ranks(ranks: np.ndarray) -> dict[str, float]:
    if ranks.size == 0:
        return dict(count=0, mrr=float("nan"), h1=float("nan"), h3=float("nan"), h10=float("nan"))
    r = ranks.astype(np.float64)
    return dict(
        count=int(ranks.size),
        mrr=float(np.mean(1.0 / r)),
        h1=float(np.mean(r <= 1.0)),
        h3=float(np.mean(r <= 3.0)),
        h10=float(np.mean(r <= 10.0)),
    )


@torch.no_grad()
def audit_bottlenecks(trainer, val_loader, folder: str | Path | None = "validation_bottlenecks") -> dict[str, Any]:
    """Run Diagnostic 1 (Component Ranking), Diagnostic 2 (Mixture Responsibility), and Diagnostic 3 (Coverage)
    in a single read-only pass over the validation split (`0` test-split access, `0` state mutation)."""
    ds = val_loader.dataset
    coverage = SnapshotCoverage(ds, "valid")
    evaluator = HistoricalRegimeEvaluator(
        SimpleNamespace(train_quads=ds.train_quads, valid_quads=ds.valid_quads, raw_num_rels=ds.raw_num_rels)
    )
    answers = trainer._resolve_val_ent_answers(val_loader)
    model = trainer.model
    comp = model.inductive_composer
    dec = model.ent_decoder

    modes = [(m, m.training) for m in model.modules()]
    saved = (trainer._last_auxiliary, model.last_auxiliary)

    snapshots_meta = []
    full_ranks_all = []
    ind_ranks_all = []
    hist_ranks_all = []
    oracle_ranks_all = []
    has_hist_all = []

    pi_h_all = []
    pi_i_all = []
    gamma_h_all = []
    gamma_i_all = []
    neff_all = []
    max_alpha_all = []
    top1_agree_all = []
    ind_regret_all = []

    cov_same_all = []
    cov_cross_all = []
    cov_hop2_all = []
    cov_peer_all = []
    cov_uni_all = []
    cand_cnt_all = []

    try:
        model.eval()
        rng_devs = [trainer.device] if trainer.device.type == "cuda" else []
        with torch.no_grad(), torch.random.fork_rng(devices=rng_devs):
            for batch in val_loader:
                t, start = coverage.check(trainer, batch)
                captured: dict[str, Any] = {}

                def dec_pre_hook(_mod, args, kwargs):
                    captured["dec_args"] = args
                    captured["dec_kwargs"] = dict(kwargs)

                with ExitStack() as stack:
                    stack.enter_context(dec.register_forward_pre_hook(dec_pre_hook, with_kwargs=True))
                    _, _, q = trainer._forward_batch(batch, return_pair_only=True)

                aux = trainer._last_auxiliary
                scores_full = aux["pair_ent_score"]
                q_to_pair = aux["q_to_pair"]
                targets = q[:, 2]
                n_q = int(len(q))
                filters = [answers[s_i, r_i, t] for s_i, r_i in q[:, :2].tolist()]

                subject, relation, history, entities = captured["dec_args"]
                dkw = captured["dec_kwargs"]
                p_len = int(subject.size(0))
                d = int(dec.embedding_dim)
                inv_sd = 1.0 / math.sqrt(float(d))
                ent_scaled = entities * inv_sd

                # Reconstruct exact component log-distributions `(log P_I, log P_H)` and mixture weights `(pi_I, pi_H)`:
                temporal = dkw["temporal"]
                ind_history = dkw.get("ind_history")
                same = dkw.get("same")
                cross = dkw.get("cross")
                peer = dkw.get("peer")
                peer_ent = dkw.get("peer_ent")
                range_aligned = dkw.get("range_aligned")
                range_ent_burst = dkw.get("range_ent_burst")
                activity = dkw.get("activity")
                rel_persist = dkw.get("rel_persist")
                sr_persist = dkw.get("sr_persist")
                role_signatures = dkw.get("role_signatures")
                sub_role_sig = dkw.get("sub_role_sig")
                target_receptivity = dkw.get("target_receptivity")
                sparse_poles = dkw.get("sparse_poles")

                h_ind = history if ind_history is None else ind_history
                base, ctx = dec._non_same_base(
                    subject, relation, history, temporal=temporal, same=same,
                    cross=cross, activity=activity, rel_persist=rel_persist, use_cross_centroid=True,
                )
                ind_base = (
                    base
                    if ind_history is None
                    else dec._non_same_base(
                        subject, relation, h_ind, temporal=temporal, same=same,
                        cross=cross, activity=activity, rel_persist=rel_persist, use_cross_centroid=True,
                    )[0]
                )
                has_role_space = (role_signatures is not None) or (sub_role_sig is not None)
                q_ind_ent, _ = dec._inductive_ent_query(
                    ind_base, subject, relation, h_ind, temporal, ctx, same=same,
                    cross=cross, activity=activity, add_cross_to_ind_only=False,
                    peer_ent=peer_ent, range_ent_burst=range_ent_burst,
                    rel_persist=rel_persist, sr_persist=sr_persist, sub_role_sig=sub_role_sig,
                )
                q_ind_sig = dec._inductive_sig_query(
                    subject, relation, h_ind, temporal, ctx, same=same, peer=peer,
                    range_aligned=range_aligned, sub_role_sig=sub_role_sig, has_role_space=has_role_space,
                )
                q_ind_rec = dec._inductive_rec_query(
                    relation, temporal, rel_persist=rel_persist,
                    range_aligned=range_aligned, has_rec_space=(target_receptivity is not None),
                )
                ind_val_logit = (q_ind_sig @ dec.ind_val_weight) + (q_ind_ent @ dec.ind_ent_val_weight)
                l_base = dec._base_pole_logit(ctx, ind_val_logit, activity, rel_persist, sr_persist, base_vec=base)

                phi_scaled = (role_signatures * inv_sd) if role_signatures is not None else None
                psi_scaled = (target_receptivity * inv_sd) if target_receptivity is not None else None
                if phi_scaled is not None and psi_scaled is not None:
                    cand_aux = torch.cat((phi_scaled, psi_scaled), dim=-1)
                    q_aux = torch.cat((q_ind_sig, q_ind_rec), dim=-1)
                elif phi_scaled is not None:
                    cand_aux, q_aux = phi_scaled, q_ind_sig
                elif psi_scaled is not None:
                    cand_aux, q_aux = psi_scaled, q_ind_rec
                else:
                    cand_aux, q_aux = None, None

                ind_pt = q_ind_ent if cand_aux is not None else (q_ind_ent + q_ind_sig)
                ind_rows = torch.arange(p_len, device=subject.device, dtype=torch.long)
                empty_q = subject.new_empty((0, d))
                empty_w = subject.new_empty((0,))
                empty_r = torch.empty(0, dtype=torch.long, device=subject.device)
                log_p_ind = dec.__class__.__mro__[0]  # reference marker
                del log_p_ind
                # Pure `P_I(v | q)` log-probabilities via the same query-tiled evaluator with `ind_lw = 0`:
                iq_full = torch.cat((ind_pt, q_aux), dim=-1) if cand_aux is not None else ind_pt
                bank_i_t = (torch.cat((ent_scaled, cand_aux), dim=-1) if cand_aux is not None else ent_scaled).T.contiguous()
                ent_t = ent_scaled.T.contiguous()
                blk = max(1, min(4096, 16_777_216 // max(entities.size(0), 1)))
                log_p_i, _, _ = losses.eval_query_tiled_mixture(
                    iq_full, subject.new_zeros((p_len,)), ind_rows, bank_i_t,
                    empty_q, empty_w, empty_r, ent_t, p_len, blk, entities.dtype,
                )

                # Historical-only `log P_H(v | q)` and mixture routing diagnostics:
                u_sm, pole_u_inv = None, None
                if sparse_poles is not None:
                    if len(sparse_poles) >= 6:
                        pole_rows, sm_act, ev_act, p_act, u_sm, pole_u_inv = sparse_poles[:6]
                    else:
                        pole_rows, sm_act, ev_act, p_act = sparse_poles
                else:
                    sm_dense = dkw.get("same_modes")
                    pr_dense = dkw.get("same_log_priors")
                    ev_dense = dkw.get("pole_evidence")
                    if sm_dense is not None:
                        act_m = (sm_dense.norm(dim=-1) * inv_sd) > 1e-4
                        pole_rows, pole_cols = torch.where(act_m)
                        sm_act = sm_dense[pole_rows, pole_cols]
                        ev_act = ev_dense[pole_rows, pole_cols] if ev_dense is not None else None
                        p_act = pr_dense[pole_rows, pole_cols] if pr_dense is not None else None
                    else:
                        pole_rows, sm_act, ev_act, p_act = empty_r, empty_q, None, None

                has_p_pair = torch.zeros(p_len, dtype=torch.bool, device=subject.device)
                pi_i_pair = torch.ones(p_len, dtype=torch.float64, device=subject.device)
                pi_h_pair = torch.zeros(p_len, dtype=torch.float64, device=subject.device)
                neff_pair = torch.zeros(p_len, dtype=torch.float64, device=subject.device)
                max_a_pair = torch.zeros(p_len, dtype=torch.float64, device=subject.device)
                cand_cnt_pair = torch.zeros(p_len, dtype=torch.long, device=subject.device)

                if pole_rows.numel() > 0:
                    has_p_pair = has_p_pair.index_fill(0, pole_rows, True)
                    cand_cnt_pair = history_ops.group_counts(pole_rows, p_len)
                    ctx_proj_all = dec.pole_ctx_energy(ctx)
                    if u_sm is not None and pole_u_inv is not None:
                        u_sm_val = (dec._pole_energy(u_sm).squeeze(-1), u_sm @ dec.same_value_scale)
                        pole_e_act = dec._eval_pole_energies(
                            ctx_proj_all[pole_rows], sm_act, ev_act, p_act,
                            u_sm_val=u_sm_val, pole_u_inv=pole_u_inv,
                        )
                        pole_q_u = dec._scale_entity_poles(u_sm)
                    else:
                        pole_e_act = dec._eval_pole_energies(ctx_proj_all[pole_rows], sm_act, ev_act, p_act)
                        pole_q_u = dec._scale_entity_poles(sm_act)
                        pole_u_inv = None
                    ind_lw, _pole_lw, log_alpha = dec._route_active_poles(pole_e_act, pole_rows, l_base)
                    pi_i_pair = ind_lw.to(torch.float64).exp()
                    pi_h_pair = torch.where(has_p_pair, 1.0 - pi_i_pair, torch.zeros_like(pi_i_pair))

                    log_alpha64 = log_alpha.to(torch.float64)
                    alpha64 = log_alpha64.exp()
                    ent_h = torch.zeros(p_len, dtype=torch.float64, device=subject.device).index_add(
                        0, pole_rows, -(alpha64 * log_alpha64)
                    )
                    neff_pair = torch.where(has_p_pair, ent_h.exp(), torch.zeros_like(ent_h))
                    max_a_pair = torch.zeros(p_len, dtype=torch.float64, device=subject.device).scatter_reduce(
                        0, pole_rows, alpha64, reduce="amax", include_self=True
                    )
                    dummy_i_lw = torch.where(
                        has_p_pair, subject.new_full((p_len,), -1e30), subject.new_zeros((p_len,))
                    )
                    log_p_h, _, _ = losses.eval_query_tiled_mixture(
                        iq_full, dummy_i_lw, ind_rows, bank_i_t,
                        pole_q_u, log_alpha.to(pole_q_u.dtype), pole_rows, ent_t, p_len, blk, entities.dtype,
                        pole_u_inv=pole_u_inv,
                    )
                else:
                    log_p_h = log_p_i

                r_full = _chunked_filtered_ranks(scores_full, q_to_pair, targets, filters).cpu()
                r_ind = _chunked_filtered_ranks(log_p_i, q_to_pair, targets, filters).cpu()
                r_hist = _chunked_filtered_ranks(log_p_h, q_to_pair, targets, filters).cpu()
                has_h_q = has_p_pair[q_to_pair].cpu()
                r_oracle = torch.where(has_h_q, torch.minimum(r_ind, r_hist), r_ind)

                # Posterior target responsibilities `gamma_I, gamma_H` at true target `y_q`:
                lp_full_y = scores_full[q_to_pair, targets].to(torch.float64)
                lp_i_y = log_p_i[q_to_pair, targets].to(torch.float64)
                pi_i_q = pi_i_pair[q_to_pair]
                pi_h_q = pi_h_pair[q_to_pair]
                gamma_i_q = (pi_i_q.clamp_min(1e-300).log() + lp_i_y - lp_full_y).exp().clamp(0.0, 1.0)
                gamma_h_q = torch.where(has_p_pair[q_to_pair], (1.0 - gamma_i_q).clamp(0.0, 1.0), torch.zeros_like(gamma_i_q))

                top1_i = log_p_i.argmax(dim=-1)[q_to_pair]
                top1_h = log_p_h.argmax(dim=-1)[q_to_pair]
                agree_q = (top1_i == top1_h) & has_p_pair[q_to_pair]
                regret_q = (r_ind == 1) & (r_full > 1)

                # Diagnostic 3: Exact source-wise candidate coverage `(Same, Cross, 2-Hop, Peer, Unified U_q)`
                # matching the historical causal timeline strictly `< t`:
                glob_graphs = batch[6][0]
                win_graphs = list(glob_graphs)[-comp.max_history_len :]
                pairs_q = torch.unique(
                    q[:, 0] * model.num_rels + q[:, 1], sorted=True
                )
                pairs_mat = torch.stack((pairs_q // model.num_rels, pairs_q % model.num_rels), dim=1)
                win_ev = history_ops.collect_window_events(win_graphs, q.device)
                same_sets: list[set[int]] = [set() for _ in range(p_len)]
                cross_sets: list[set[int]] = [set() for _ in range(p_len)]
                hop2_sets: list[set[int]] = [set() for _ in range(p_len)]
                peer_sets: list[set[int]] = [set() for _ in range(p_len)]

                sub_to_p = defaultdict(list)
                for p_idx, (s_p, r_p) in enumerate(pairs_mat.tolist()):
                    sub_to_p[s_p].append((p_idx, r_p))

                win_adj = defaultdict(set)
                win_ro_subs = defaultdict(set)
                win_sr_objs = defaultdict(set)
                if win_ev is not None:
                    ws, wr, wd, _ = (x.tolist() for x in win_ev)
                    for u_e, r_e, v_e in zip(ws, wr, wd):
                        win_adj[u_e].add((r_e, v_e))
                        win_ro_subs[r_e, v_e].add(u_e)
                        win_sr_objs[u_e, r_e].add(v_e)
                        for p_idx, r_p in sub_to_p.get(u_e, ()):
                            if r_e == r_p:
                                same_sets[p_idx].add(v_e)
                            elif v_e != u_e:
                                cross_sets[p_idx].add(v_e)

                # Collaborative in-window Peer reachability `(s, j, a) & (p, j, a) & (p, r_q, o)`:
                for p_idx, (s_p, r_p) in enumerate(pairs_mat.tolist()):
                    for r_e, a_e in win_adj.get(s_p, ()):
                        for peer_u in win_ro_subs.get((r_e, a_e), ()):
                            if peer_u != s_p:
                                for o_p in win_sr_objs.get((peer_u, r_p), ()):
                                    if o_p != s_p:
                                        peer_sets[p_idx].add(o_p)

                cp = (
                    history_ops.causal_prefix_context(
                        win_graphs, pairs_mat,
                        horizon=comp.max_history_len,
                        max_same_poles=comp.num_same_modes,
                        num_cross_modes=comp.num_cross_modes,
                        num_peer_modes=comp.num_peer_modes,
                    )
                    if comp.use_causal_prefix
                    else None
                )
                if cp is not None:
                    s_cp, c_cp, h2_cp, _ = cp
                    if s_cp is not None:
                        for p_i, o_i in zip(s_cp[0].tolist(), s_cp[1].tolist()):
                            same_sets[p_i].add(o_i)
                    if c_cp is not None:
                        _, q_sub_inv, cu_s, cr_s, co_s, _, _ = c_cp
                        u_to_ps = defaultdict(list)
                        for p_i, u_i in enumerate(q_sub_inv.tolist()):
                            u_to_ps[u_i].append((p_i, int(pairs_mat[p_i, 1].item()), int(pairs_mat[p_i, 0].item())))
                        for u_i, r_i, o_i in zip(cu_s.tolist(), cr_s.tolist(), co_s.tolist()):
                            for p_i, r_p, s_p in u_to_ps.get(u_i, ()):
                                if r_i != r_p and o_i != s_p:
                                    cross_sets[p_i].add(o_i)
                    if h2_cp is not None:
                        q_idx_h2, _, pe2_h2 = comp._match_hop2_paths(h2_cp, pairs_mat, model.num_rels)
                        h2_o_arr = h2_cp[10]
                        for p_i, e2_i in zip(q_idx_h2.tolist(), pe2_h2.tolist()):
                            o_i = int(h2_o_arr[e2_i].item())
                            if o_i != int(pairs_mat[p_i, 0].item()):
                                hop2_sets[p_i].add(o_i)

                # Unified `U_q` exact target membership directly from `sm_act` unit directions on `S_d`:
                uni_sets: list[set[int]] = [set() for _ in range(p_len)]
                if pole_rows.numel() > 0:
                    # Match each pole vector in `sm_act` (`== E_o*`) back to its exact entity index:
                    # Batch inner-product in chunks of 2048 poles:
                    matched_o = []
                    for st_m in range(0, sm_act.size(0), 2048):
                        ed_m = min(st_m + 2048, sm_act.size(0))
                        matched_o.append((sm_act[st_m:ed_m] @ entities.T).argmax(dim=-1))
                    pole_oids = torch.cat(matched_o, dim=0)
                    for p_i, o_i in zip(pole_rows.tolist(), pole_oids.tolist()):
                        uni_sets[p_i].add(o_i)

                q2p_list = q_to_pair.tolist()
                tgt_list = targets.tolist()
                cov_same_all.append(np.array([y in same_sets[p] for p, y in zip(q2p_list, tgt_list)], dtype=bool))
                cov_cross_all.append(np.array([y in cross_sets[p] for p, y in zip(q2p_list, tgt_list)], dtype=bool))
                cov_hop2_all.append(np.array([y in hop2_sets[p] for p, y in zip(q2p_list, tgt_list)], dtype=bool))
                cov_peer_all.append(np.array([y in peer_sets[p] for p, y in zip(q2p_list, tgt_list)], dtype=bool))
                cov_uni_all.append(np.array([y in uni_sets[p] for p, y in zip(q2p_list, tgt_list)], dtype=bool))
                cand_cnt_all.append(cand_cnt_pair[q_to_pair].cpu().numpy())

                snapshots_meta.append((q.cpu(), start))
                full_ranks_all.append(r_full.numpy())
                ind_ranks_all.append(r_ind.numpy())
                hist_ranks_all.append(r_hist.numpy())
                oracle_ranks_all.append(r_oracle.numpy())
                has_hist_all.append(has_h_q.numpy())

                pi_h_all.append(pi_h_q.cpu().numpy())
                pi_i_all.append(pi_i_q.cpu().numpy())
                gamma_h_all.append(gamma_h_q.cpu().numpy())
                gamma_i_all.append(gamma_i_q.cpu().numpy())
                neff_all.append(neff_pair[q_to_pair].cpu().numpy())
                max_alpha_all.append(max_a_pair[q_to_pair].cpu().numpy())
                top1_agree_all.append(agree_q.cpu().numpy())
                ind_regret_all.append(regret_q.numpy())
    finally:
        trainer._last_auxiliary, model.last_auxiliary = saved
        for module, was_tr in modes:
            module.training = was_tr

    r_full_np = np.concatenate(full_ranks_all) if full_ranks_all else np.empty(0, dtype=np.int64)
    r_ind_np = np.concatenate(ind_ranks_all) if ind_ranks_all else np.empty(0, dtype=np.int64)
    r_hist_np = np.concatenate(hist_ranks_all) if hist_ranks_all else np.empty(0, dtype=np.int64)
    r_ora_np = np.concatenate(oracle_ranks_all) if oracle_ranks_all else np.empty(0, dtype=np.int64)
    has_h_np = np.concatenate(has_hist_all) if has_hist_all else np.empty(0, dtype=bool)

    pi_h_np = np.concatenate(pi_h_all) if pi_h_all else np.empty(0)
    pi_i_np = np.concatenate(pi_i_all) if pi_i_all else np.empty(0)
    gam_h_np = np.concatenate(gamma_h_all) if gamma_h_all else np.empty(0)
    gam_i_np = np.concatenate(gamma_i_all) if gamma_i_all else np.empty(0)
    neff_np = np.concatenate(neff_all) if neff_all else np.empty(0)
    max_a_np = np.concatenate(max_alpha_all) if max_alpha_all else np.empty(0)
    agree_np = np.concatenate(top1_agree_all) if top1_agree_all else np.empty(0, dtype=bool)
    regret_np = np.concatenate(ind_regret_all) if ind_regret_all else np.empty(0, dtype=bool)

    c_same_np = np.concatenate(cov_same_all) if cov_same_all else np.empty(0, dtype=bool)
    c_cross_np = np.concatenate(cov_cross_all) if cov_cross_all else np.empty(0, dtype=bool)
    c_hop2_np = np.concatenate(cov_hop2_all) if cov_hop2_all else np.empty(0, dtype=bool)
    c_peer_np = np.concatenate(cov_peer_all) if cov_peer_all else np.empty(0, dtype=bool)
    c_uni_np = np.concatenate(cov_uni_all) if cov_uni_all else np.empty(0, dtype=bool)
    cnt_np = np.concatenate(cand_cnt_all) if cand_cnt_all else np.empty(0, dtype=np.int64)

    counts = coverage.report(int(r_full_np.size), len(snapshots_meta))
    base_rep = evaluator.summarize_filtered(torch.from_numpy(r_full_np), snapshots_meta, counts)
    regimes_arr = np.array([rec["regime"] for rec in base_rep["records"]], dtype=object)

    diag1_rows, diag2_rows, diag3_rows = [], [], []
    regime_list = list(HistoricalRegimeEvaluator.REGIME_ORDER) + ["all"]
    for reg in regime_list:
        mask = np.ones(len(regimes_arr), dtype=bool) if reg == "all" else (regimes_arr == reg)
        n_g = int(mask.sum())
        if n_g == 0:
            continue
        m_sup = mask & has_h_np
        m_in = mask & c_uni_np
        m_out = mask & (~c_uni_np)
        diag1_rows.append(dict(
            regime=reg,
            count=n_g,
            hist_pole_support_rate=float(has_h_np[mask].mean()),
            inductive_only_mrr=_metrics_from_ranks(r_ind_np[mask])["mrr"],
            historical_only_mrr_supported=_metrics_from_ranks(r_hist_np[m_sup])["mrr"],
            full_mixture_mrr=_metrics_from_ranks(r_full_np[mask])["mrr"],
            oracle_router_mrr=_metrics_from_ranks(r_ora_np[mask])["mrr"],
        ))
        diag2_rows.append(dict(
            regime=reg,
            count=n_g,
            mean_pi_H=float(pi_h_np[mask].mean()),
            mean_pi_I=float(pi_i_np[mask].mean()),
            mean_gamma_H=float(gam_h_np[mask].mean()),
            mean_gamma_I=float(gam_i_np[mask].mean()),
            mean_N_eff=float(neff_np[m_sup].mean()) if m_sup.any() else 0.0,
            mean_max_alpha=float(max_a_np[m_sup].mean()) if m_sup.any() else 0.0,
            top1_agreement=float(agree_np[m_sup].mean()) if m_sup.any() else 0.0,
            ind_hits1_but_mix_misses=float(regret_np[mask].mean()),
        ))
        diag3_rows.append(dict(
            regime=reg,
            count=n_g,
            mean_U_q_size=float(cnt_np[mask].mean()),
            cov_same=float(c_same_np[mask].mean()),
            cov_cross=float(c_cross_np[mask].mean()),
            cov_hop2=float(c_hop2_np[mask].mean()),
            cov_peer=float(c_peer_np[mask].mean()),
            cov_unified=float(c_uni_np[mask].mean()),
            mrr_in_support=_metrics_from_ranks(r_full_np[m_in])["mrr"],
            mrr_out_support=_metrics_from_ranks(r_full_np[m_out])["mrr"],
        ))

    _save_csv(folder, "diagnostic1_component_ranking", diag1_rows)
    _save_csv(folder, "diagnostic2_mixture_responsibility", diag2_rows)
    _save_csv(folder, "diagnostic3_candidate_coverage", diag3_rows)

    return dict(
        coverage=counts,
        diagnostic1=diag1_rows,
        diagnostic2=diag2_rows,
        diagnostic3=diag3_rows,
    )
