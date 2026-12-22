from __future__ import annotations

from collections import OrderedDict
from typing import Optional
import weakref
import torch
import torch.nn as nn
import torch.nn.functional as F


class TrueAnswerMasker:
    """Sparse masking of other true answers sharing the same query within a snapshot."""

    _MASK_CACHE: OrderedDict = OrderedDict()
    _MAX_CACHE_SIZE: int = 1024

    @classmethod
    def clear_cache(cls) -> None:
        cls._MASK_CACHE.clear()

    @classmethod
    def cached_pair_answer_masks(
        cls, quads: torch.Tensor, q_to_pair: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = quads.size(0)
        if batch_size == 0:
            empty = torch.empty(0, device=quads.device, dtype=torch.long)
            return empty, empty, empty, empty

        cacheable = (
            not torch.is_inference_mode_enabled()
            and not torch.is_inference(quads)
        )
        key = None
        if cacheable:
            key = ("pair", id(quads), quads._version, str(quads.device), batch_size)
            hit = cls._MASK_CACHE.get(key)
            if hit is not None and hit[0]() is quads:
                cls._MASK_CACHE.move_to_end(key)
                return hit[1]

        po = torch.unique(torch.stack((q_to_pair, quads[:, 2]), dim=1), dim=0)
        rel_rows, rel_cols = cls.grouped_true_mask_indices(
            quads, query_columns=(0, 2, 3), answer_column=1
        )
        res = (po[:, 0].contiguous(), po[:, 1].contiguous(), rel_rows, rel_cols)
        if cacheable and key is not None:
            cls._MASK_CACHE[key] = (weakref.ref(quads), res)
            while len(cls._MASK_CACHE) > cls._MAX_CACHE_SIZE:
                cls._MASK_CACHE.popitem(last=False)
        return res

    @classmethod
    def cached_snapshot_masks(
        cls, quads: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = quads.size(0)
        if batch_size == 0:
            empty = torch.empty(0, device=quads.device, dtype=torch.long)
            return empty, empty, empty, empty

        cacheable = (
            not torch.is_inference_mode_enabled()
            and not torch.is_inference(quads)
        )
        key = None
        if cacheable:
            key = (id(quads), quads._version, str(quads.device), batch_size)
            hit = cls._MASK_CACHE.get(key)
            if hit is not None and hit[0]() is quads:
                cls._MASK_CACHE.move_to_end(key)
                return hit[1]

        ent_rows, ent_cols = cls.grouped_true_mask_indices(
            quads, query_columns=(0, 1, 3), answer_column=2
        )
        rel_rows, rel_cols = cls.grouped_true_mask_indices(
            quads, query_columns=(0, 2, 3), answer_column=1
        )
        res = (ent_rows, ent_cols, rel_rows, rel_cols)
        if cacheable and key is not None:
            cls._MASK_CACHE[key] = (weakref.ref(quads), res)
            while len(cls._MASK_CACHE) > cls._MAX_CACHE_SIZE:
                cls._MASK_CACHE.popitem(last=False)
        return res

    @staticmethod
    def grouped_true_mask_indices(
        quads: torch.Tensor,
        query_columns: tuple[int, ...],
        answer_column: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = quads.size(0)
        if batch_size == 0:
            empty = torch.empty(0, device=quads.device, dtype=torch.long)
            return empty, empty

        groups, group_ids = torch.unique(
            quads[:, list(query_columns)], dim=0, sorted=True, return_inverse=True
        )
        answers = quads[:, answer_column]
        group_answers = torch.unique(
            torch.stack((group_ids, answers), dim=1), dim=0, sorted=True
        )
        counts = torch.bincount(group_answers[:, 0], minlength=groups.size(0))
        offsets = counts.cumsum(0) - counts
        row_counts = counts[group_ids]
        row_counts = torch.where(row_counts > 1, row_counts, torch.zeros_like(row_counts))
        row_offsets = row_counts.cumsum(0) - row_counts
        rows = torch.repeat_interleave(
            torch.arange(batch_size, device=quads.device), row_counts
        )
        positions = (
            offsets[group_ids[rows]]
            + torch.arange(rows.numel(), device=quads.device)
            - row_offsets[rows]
        )
        candidates = group_answers[positions, 1]
        other_true = candidates != answers[rows]
        return rows[other_true], candidates[other_true]

    @staticmethod
    def exclude(scores: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        """Mask answer coordinates without changing scores, including duplicate labels."""
        flat = rows * scores.size(1) + cols
        return scores.flatten().index_fill(0, flat, -torch.inf).view_as(scores)

    @classmethod
    def mask_entities(cls, scores: torch.Tensor, quads: torch.Tensor) -> torch.Tensor:
        rows, candidates = cls.grouped_true_mask_indices(
            quads, query_columns=(0, 1, 3), answer_column=2
        )
        return cls.exclude(scores, rows, candidates)

    @classmethod
    def mask_relations(cls, scores: torch.Tensor, quads: torch.Tensor) -> torch.Tensor:
        rows, candidates = cls.grouped_true_mask_indices(
            quads, query_columns=(0, 2, 3), answer_column=1
        )
        return cls.exclude(scores, rows, candidates)


class TKGLossComposer(nn.Module):
    """Pure Predictive NLL Objective (Zero Auxiliary Temporal KL Losses):
        `L_RELATE(theta) = L_post + gamma * L_base + lambda_r * L_rel + L_range`
    P5 averages L_range over supported first-occurrence rows before truncation.
    The base expert retains its full-batch denominator.

    Components & Exact Gradient Scope:
    - `L_post` : Filtered mixture NLL `-log P_post(o_i | q_i, E_i) = -log P_post(o_i | q_i) + log P_post(E_i | q_i)`
                 evaluated via global conditioning over `E_i = E \\ (True_t(q_i) \\ {o_i})` (using strictly
                 same-snapshot answers `True_t(q_i)`, zero future/val/test leakage). Because `GlobalRelationDynamics`
                 (`K_r(tau | t)`, `pi_r(t)`), `EvolutionModule`, and `InductiveRepresentationComposer` are 100%
                 end-to-end differentiable, `L_post` trains the temporal lag kernels directly from predictive
                 likelihood without intermediate KL regularizers. Note that when `E_i != E`, `grad_theta L_post`
                 includes the normalization gradient `grad_theta log P_post(E_i | q_i)`.
    - `L_base` : Non-copy EM-weighted complementary base NLL `(1 / N) * sum_{i=1}^N r_{non_copy, i} * [-log P_0(o_i | q_i, E_i^{comp})]`
                 weighted by `gamma` (`base_weight = 0.5`), where `r_{non_copy, i} = sg(1 - P_same(o_i | q_i) / P_post(o_i | q_i))`
                 and `E_i^{comp} = E \\ ((True_t(q_i) U O_{s_i, r_i}^{win}(<t)) \\ {o_i})` when `complementary_base_loss=True`.
                 Eliminates expert starvation when historical facets dominate repeat events (`U_0 = (1 / N) * sum_i r_{0,i} << 1`)
                 without `1 / U_0` moving-target gradient explosion, while tracking `base_utilization` `U_0` and `base_resp_nll`
                 in `float64` log-space (`0/0`-free `1 / N` normalization).
    - `L_rel`  : Filtered relation prediction NLL (`ConvTransR`), weighted by `lambda_r` (`rel_weight = 0.2`).
    """

    def __init__(
        self,
        rel_weight: float = 0.2,
        base_weight: float = 0.5,
        auxiliary_weights: Optional[dict[str, float]] = None,
        mask_true_answers: bool = True,
        complementary_base_loss: bool = True,
        resp_denom_eps: float = 1e-6,
    ):
        super().__init__()
        self.rel_weight = max(float(rel_weight), 0.0)
        self.base_weight = max(float(base_weight), 0.0)
        self.mask_true_answers = bool(mask_true_answers)
        self.complementary_base_loss = bool(complementary_base_loss)
        self.resp_denom_eps = max(float(resp_denom_eps), 1e-12)

        self.rel_loss_fn = nn.CrossEntropyLoss()
        self.auxiliary_weights = dict(auxiliary_weights) if auxiliary_weights is not None else {}

    @classmethod
    def from_config(cls, train_config: dict) -> "TKGLossComposer":
        extra_aux = train_config.get("auxiliary_weights")
        aux_weights = (
            {str(key): float(weight) for key, weight in extra_aux.items()}
            if isinstance(extra_aux, dict)
            else {}
        )
        gamma = float(
            train_config.get("base_weight", train_config.get("comp_ent_ratio", 0.5))
        )
        lambda_r = float(train_config.get("rel_weight", 0.2))
        return cls(
            rel_weight=lambda_r,
            base_weight=gamma,
            auxiliary_weights=aux_weights,
            mask_true_answers=bool(train_config.get("mask_true_answers", True)),
            complementary_base_loss=bool(train_config.get("complementary_base_loss", True)),
        )

    @staticmethod
    def _masked_row_cross_entropy(
        scores: torch.Tensor,
        targets: torch.Tensor,
        mask_rows: torch.Tensor,
        mask_cols: torch.Tensor,
    ) -> torch.Tensor:
        """Clone-free exact filtered categorical cross-entropy over `{target_i} U (C \\ Masked_i)`.

        Uses exact `float64` partition subtraction `exp(lse_all) - sum_{c in Masked_i} exp(score_{i,c})`
        from a single `logsumexp(scores, dim=-1)` pass (zero `[B, |C|]` `.clone()`, zero `log_softmax` allocation),
        falling back to a sparse sub-row `logsumexp` ONLY on the rare rows approaching `float64` saturation.
        """
        n_rows = targets.size(0)
        if n_rows == 0:
            return scores.sum() * 0.0
        if mask_rows.numel() == 0:
            return F.cross_entropy(scores, targets, reduction="mean")

        ar = torch.arange(n_rows, device=scores.device)
        pos_q = scores[ar, targets]
        lse_all = torch.logsumexp(scores, dim=-1)

        # `grouped_true_mask_indices` already emits unique `(row, other_true_col)` pairs (`other_true_col != targets[row]`)
        lse_all64 = lse_all.to(torch.float64)
        m_diff64 = scores[mask_rows, mask_cols].to(torch.float64) - lse_all64[mask_rows]
        sum_mask_ratio64 = m_diff64.exp().new_zeros(n_rows).index_add(0, mask_rows, m_diff64.exp())
        rem_ratio64 = 1.0 - sum_mask_ratio64
        lse_neg = lse_all + rem_ratio64.clamp_min(1e-30).log().to(scores.dtype)

        with torch.no_grad():
            has_mask = torch.zeros(n_rows, device=scores.device, dtype=torch.bool)
            has_mask = has_mask.index_fill(0, mask_rows, True)
            need_fb = has_mask & (rem_ratio64.detach() <= 1e-11)

        if (rem_ratio64.detach().min() <= 1e-11) and bool(need_fb.any()):
            fb_rows = torch.nonzero(need_fb, as_tuple=False).squeeze(-1)
            row_to_fb = torch.full((n_rows,), -1, device=scores.device, dtype=torch.long)
            row_to_fb = row_to_fb.index_copy(0, fb_rows, torch.arange(fb_rows.numel(), device=scores.device))
            sub_scores = scores[fb_rows]  # Advanced indexing creates a tiny `[n_fb, |C|]` copy ONLY for saturated rows
            mr_fb = row_to_fb[mask_rows]
            keep_m = mr_fb >= 0
            sub_scores = TrueAnswerMasker.exclude(sub_scores, mr_fb[keep_m], mask_cols[keep_m])
            lse_fb = torch.logsumexp(sub_scores, dim=-1)
            lse_neg = lse_neg.index_copy(0, fb_rows, lse_fb)

        per_row = torch.where(
            torch.isfinite(lse_neg),
            lse_neg - pos_q,
            pos_q.new_zeros(pos_q.shape),
        )
        return per_row.mean()

    @staticmethod
    def _pair_masked_nll(
        pair_scores: torch.Tensor,
        q_to_pair: torch.Tensor,
        targets: torch.Tensor,
        p_ans: torch.Tensor,
        o_ans: torch.Tensor,
        lse_all: Optional[torch.Tensor] = None,
        assume_unique_mask: bool = False,
    ) -> torch.Tensor:
        """Clone-free exact categorical NLL `-log P(o_i | q_i)` normalized over `{o_i} U Neg(q_i)`.

        Replaces full `[N_p, |V|]` `.clone()` + masked `logsumexp` with exact `float64` partition subtraction:
            `lse_neg[p] = lse_all[p] + log(1 - sum_{o in M_p} exp(pair_scores[p, o] - lse_all[p]))`,
        reusing `lse_all = logsumexp(pair_scores, dim=-1)` across both `per_q_base_std` and `per_q_base`,
        and computing an exact sub-row `logsumexp` ONLY for the rare pairs with `rem_ratio64 <= 1e-11`.
        """
        n_q = targets.size(0)
        if n_q == 0:
            return pair_scores.new_empty(0)
        num_pairs, num_ent = pair_scores.shape
        if lse_all is None:
            lse_all = torch.logsumexp(pair_scores, dim=-1)
        pos_q = pair_scores[q_to_pair, targets]
        if p_ans.numel() == 0:
            lse_q0 = lse_all[q_to_pair]
            return torch.where(
                torch.isfinite(lse_q0),
                F.softplus(lse_q0 - pos_q),
                pos_q.new_zeros(pos_q.shape),
            )

        if not assume_unique_mask:
            u_keys = torch.unique(p_ans * num_ent + o_ans)
            u_p = u_keys // num_ent
            u_o = u_keys % num_ent
        else:
            u_p, u_o = p_ans, o_ans

        lse_all64 = lse_all.to(torch.float64)
        m_diff64 = pair_scores[u_p, u_o].to(torch.float64) - lse_all64[u_p]
        m_exp64 = m_diff64.exp()
        sum_mask_ratio64 = m_exp64.new_zeros(num_pairs).index_add(0, u_p, m_exp64)
        rem_ratio64 = 1.0 - sum_mask_ratio64
        lse_neg = lse_all + rem_ratio64.clamp_min(1e-30).log().to(pair_scores.dtype)

        with torch.no_grad():
            has_mask = torch.zeros(num_pairs, device=pair_scores.device, dtype=torch.bool)
            has_mask = has_mask.index_fill(0, u_p, True)
            need_fb = has_mask & (rem_ratio64.detach() <= 1e-11)

        if (rem_ratio64.detach().min() <= 1e-11) and bool(need_fb.any()):
            fb_pids = torch.nonzero(need_fb, as_tuple=False).squeeze(-1)
            p_to_fb = torch.full((num_pairs,), -1, device=pair_scores.device, dtype=torch.long)
            p_to_fb = p_to_fb.index_copy(0, fb_pids, torch.arange(fb_pids.numel(), device=pair_scores.device))
            sub_ps = pair_scores[fb_pids]
            mp_fb = p_to_fb[u_p]
            keep_m = mp_fb >= 0
            sub_ps = TrueAnswerMasker.exclude(sub_ps, mp_fb[keep_m], u_o[keep_m])
            lse_fb = torch.logsumexp(sub_ps, dim=-1)
            lse_neg = lse_neg.index_copy(0, fb_pids, lse_fb)

        lse_q = lse_neg[q_to_pair]
        return torch.where(
            torch.isfinite(lse_q),
            F.softplus(lse_q - pos_q),
            pos_q.new_zeros(pos_q.shape),
        )

    @staticmethod
    def _sparse_ans_masked_nll(
        ans_log_post: torch.Tensor,
        p_ans: torch.Tensor,
        o_ans: torch.Tensor,
        num_pairs: int,
        q_to_pair: torch.Tensor,
        targets: torch.Tensor,
        mask_true_answers: bool = True,
        dense_fallback_pairs: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact filtered categorical mixture NLL from sparse positive-answer log-probabilities.

        Given exact normalized mixture log-probabilities `ans_log_post[k] = log P_post(o_ans[k] | p_ans[k])`
        over unique snapshot-positive pairs `(p_ans[k], o_ans[k])` (`sum_{o in E} P_post(o | p) == 1`),
        computes for each query `i` with `p = q_to_pair[i]` and `o_i = targets[i]`:
            `-log P_post(o_i | p, E_i) = -log P_post(o_i | p) + log(1 - sum_{o' in A_p \\ {o_i}} P_post(o' | p))`
        in `float64` precision (identically `-log P_post(o_i | p)` whenever `|A_p| == 1` or `not mask_true_answers`).
        If any multi-answer pair approaches saturation (`sum_{o' in A_p} P_post(o' | p) > 1 - 1e-11`),
        `dense_fallback_pairs = (fb_pair_ids, fb_dense_log_probs)` supplies exact log-sum-exp over `E \\ A_p`.
        """
        n_q = targets.size(0)
        if n_q == 0:
            empty = ans_log_post.new_empty(0)
            return empty, empty

        # Map each query `(q_to_pair[i], targets[i])` to its index in sorted unique `(p_ans, o_ans)` (0 CPU-GPU sync!)
        if o_ans.numel() == 0:
            empty = ans_log_post.new_zeros(n_q)
            return empty, empty
        max_ent = torch.maximum(o_ans.max(), targets.max()) + 1
        ans_keys = p_ans * max_ent + o_ans
        q_keys = q_to_pair * max_ent + targets
        q_ans_idx = torch.searchsorted(ans_keys, q_keys).clamp(max=ans_keys.numel() - 1)
        log_ppost_tgt = ans_log_post[q_ans_idx]

        if not mask_true_answers:
            return -log_ppost_tgt, log_ppost_tgt

        # Compute `1 - sum_{o' in A_p \ {o_i}} P_post(o' | p)` purely on device in float64 (N_ans ~ 10^3, <0.02ms, 0 sync)
        ans_cnt = torch.bincount(p_ans, minlength=num_pairs)
        q_cnt = ans_cnt[q_to_pair]
        p_post_ans_f64 = ans_log_post.to(torch.float64).exp()
        pair_true_sum_f64 = p_post_ans_f64.new_zeros(num_pairs).index_add(0, p_ans, p_post_ans_f64)
        other_true_sum_f64 = (pair_true_sum_f64[q_to_pair] - p_post_ans_f64[q_ans_idx]).clamp(min=0.0)
        denom_f64 = (1.0 - other_true_sum_f64).clamp_min(1e-30)
        log_denom = denom_f64.log().to(ans_log_post.dtype)
        per_q_nll = torch.where(q_cnt > 1, -log_ppost_tgt + log_denom, -log_ppost_tgt)

        if dense_fallback_pairs is not None:
            fb_pids, fb_dense_scores = dense_fallback_pairs
            if fb_pids.numel() > 0:
                p_to_fb = torch.full((num_pairs,), -1, device=p_ans.device, dtype=torch.long)
                p_to_fb = p_to_fb.index_copy(0, fb_pids, torch.arange(fb_pids.numel(), device=p_ans.device))
                ans_fb = p_to_fb[p_ans]
                m_ans_fb = ans_fb >= 0
                masked_fb = TrueAnswerMasker.exclude(fb_dense_scores, ans_fb[m_ans_fb], o_ans[m_ans_fb])
                lse_neg_fb = torch.logsumexp(masked_fb, dim=-1)
                q_fb = p_to_fb[q_to_pair]
                is_q_fb = q_fb >= 0
                qi = torch.nonzero(is_q_fb, as_tuple=False).squeeze(-1)
                if qi.numel() > 0:
                    fbi = q_fb[qi]
                    pos_fb = fb_dense_scores[fbi, targets[qi]]
                    lse_q_fb = lse_neg_fb[fbi]
                    exact_fb_nll = torch.where(
                        torch.isfinite(lse_q_fb),
                        F.softplus(lse_q_fb - pos_fb),
                        pos_fb.new_zeros(pos_fb.shape),
                    )
                    per_q_nll = per_q_nll.index_copy(0, qi, exact_fb_nll)

        return per_q_nll, log_ppost_tgt

    @staticmethod
    def _non_copy_em_weighted_base_nll(
        per_q_base_nll: torch.Tensor,
        log_ppost_tgt: torch.Tensor,
        ans_same_log_prob: Optional[torch.Tensor] = None,
        p_ans: Optional[torch.Tensor] = None,
        o_ans: Optional[torch.Tensor] = None,
        q_to_pair: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        win_rep: Optional[torch.Tensor] = None,
        mix_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact `1 / N` fixed-denominator non-copy posterior responsibility EM loss for base expert `P_0`.

        Computes in `float64` under `torch.no_grad()`:
            `r_{non_copy, i} = sg(1 - P_same(o_i | q_i) / P_post(o_i | q_i)) in [0, 1]`,
            `L_base = (1 / N) * sum_{i=1}^N r_{non_copy, i} * ell_{base, i}`.
        Dividing strictly by fixed batch size `N` (never by dynamic `sum_i r_{non_copy, i}`!):
          1. Eliminates the self-shifting moving-target objective where `r_{non_copy, i} -> 0` on easy
             repeats concentrates 100% of the denominator onto cold/rare triples (`1 / U` gradient explosion
             and overfitting of `ConvTransE`).
          2. Guarantees monotonic epoch-to-epoch comparability (`0 <= L_base <= (1 / N) sum_i ell_{base, i}`)
             while still attenuating duplicate copy gradients once Channel 0 (`Same`) explains `o_i`!
        """
        n_q = per_q_base_nll.size(0)
        if n_q == 0:
            return per_q_base_nll.sum() * 0.0

        with torch.no_grad():
            resp_non_copy: Optional[torch.Tensor] = None
            if (
                torch.is_tensor(ans_same_log_prob)
                and torch.is_tensor(p_ans)
                and torch.is_tensor(o_ans)
                and torch.is_tensor(q_to_pair)
                and torch.is_tensor(targets)
                and o_ans.numel() > 0
            ):
                max_ent = torch.maximum(o_ans.max(), targets.max()) + 1
                ans_keys = p_ans * max_ent + o_ans
                q_keys = q_to_pair * max_ent + targets
                q_ans_idx = torch.searchsorted(ans_keys, q_keys).clamp(max=ans_keys.numel() - 1)
                lsame = ans_same_log_prob.detach()[q_ans_idx].to(torch.float64)
                lpp = log_ppost_tgt.detach().to(torch.float64)
                has_same = torch.isfinite(lsame) & torch.isfinite(lpp)
                log_r_same = torch.where(
                    has_same,
                    (lsame - lpp).clamp(max=0.0),
                    torch.full_like(lpp, -torch.inf),
                )
                r_same = torch.where(has_same, log_r_same.exp(), torch.zeros_like(lpp))
                resp_non_copy = (1.0 - r_same).clamp(0.0, 1.0)
            elif (
                torch.is_tensor(win_rep)
                and win_rep.ndim == 2
                and win_rep.size(0) > 0
                and torch.is_tensor(q_to_pair)
                and torch.is_tensor(targets)
            ):
                max_ent_w = torch.maximum(win_rep[:, 1].max(), targets.max()) + 1
                rep_keys = torch.sort(win_rep[:, 0] * max_ent_w + win_rep[:, 1]).values
                q_keys_w = q_to_pair * max_ent_w + targets
                pos_w = torch.searchsorted(rep_keys, q_keys_w).clamp(max=rep_keys.numel() - 1)
                is_in_win_rep = rep_keys[pos_w] == q_keys_w
                if torch.is_tensor(mix_w) and mix_w.size(0) == n_q:
                    p0_prior = mix_w[:, 0].detach().to(torch.float64).clamp(0.0, 1.0)
                    resp_non_copy = torch.where(is_in_win_rep, p0_prior, torch.ones_like(p0_prior))
                else:
                    resp_non_copy = (~is_in_win_rep).to(torch.float64)

            if resp_non_copy is None:
                return per_q_base_nll.mean()

        return (resp_non_copy * per_q_base_nll.double()).mean().to(per_q_base_nll.dtype)

    def _responsibility_weighted_base_nll(
        self,
        per_q_base_nll: torch.Tensor,
        log_p0_tgt: torch.Tensor,
        log_ppost_tgt: torch.Tensor,
        comp_log_alpha: Optional[torch.Tensor] = None,
        mix_w: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact `1 / N` absolute responsibility-weighted auxiliary loss for base expert `P_0`.

        Computes in `float64` under `torch.no_grad()`:
            `log r_{0,i} = log alpha_0(q_i) + log P_0(o_i | q_i) - log P_post(o_i | q_i)`
            `r_{0,i} = sg(exp(log r_{0,i})) in [0, 1]`
            `L_aux = (1 / N) * sum_{i=1}^N r_{0,i} * per_q_base_nll_i`.
        Dividing by batch size `N >= 1` is strictly free of `0/0` underflow hazards when `r_{0,i} -> 0`
        and avoids `1 / U_0` gradient explosion on rare non-repeat training triples.
        """
        n_q = per_q_base_nll.size(0)
        if n_q == 0:
            z = per_q_base_nll.sum() * 0.0
            return z, z.detach()

        has_log_alpha = torch.is_tensor(comp_log_alpha) and comp_log_alpha.size(0) == n_q
        has_mix_w = torch.is_tensor(mix_w) and mix_w.size(0) == n_q
        if has_log_alpha or has_mix_w:
            with torch.no_grad():
                if has_log_alpha:
                    log_a0 = comp_log_alpha.detach().to(torch.float64)
                else:
                    tiny64 = torch.finfo(torch.float64).tiny
                    log_a0 = mix_w[:, 0].detach().to(torch.float64).clamp_min(tiny64).log()
                lp0 = log_p0_tgt.detach().to(torch.float64)
                lpp = log_ppost_tgt.detach().to(torch.float64)
                log_r0 = (log_a0 + lp0 - lpp).clamp(max=0.0)
                resp_0_f64 = log_r0.exp()
                util_0 = resp_0_f64.mean().to(per_q_base_nll.dtype)
                weights = resp_0_f64.to(per_q_base_nll.dtype)
            loss_base = (weights.double() * per_q_base_nll.double()).mean().to(per_q_base_nll.dtype)
            return loss_base, util_0

        ones_util = per_q_base_nll.new_ones(())
        return per_q_base_nll.mean(), ones_util

    @staticmethod
    def _range_nll(scores, q_to_pair, targets, novel):
        """Return the conditional mean Range NLL and the number of eligible rows.

        Each eligible row counts once, even when several rows share a pair.
        Repeats still participate in filtering simultaneous true answers.
        An empty eligible set is reported as unavailable and contributes no loss.
        """
        if novel.dtype != torch.bool or novel.shape != targets.shape:
            raise ValueError("Expected one full-history novelty label per training query")
        found, positions = scores.locate(q_to_pair, targets)
        eligible = novel[found] & torch.isfinite(scores.logits[positions])
        selected = found[eligible]
        if selected.numel() == 0:
            return None, 0
        # Mask every simultaneous true answer, including out-of-window repeats.
        # Each positive is restored separately by softplus(log Z_neg - score_pos).
        negatives = scores.logits.index_fill(0, positions.unique(), -torch.inf)
        partitions = []
        for rows, _, block in scores.blocks(negatives):
            if not block.size(1):
                partitions.append(negatives.new_full(rows.shape, -torch.inf))
                continue
            has_neg = torch.isfinite(block).any(dim=1)
            safe = block.masked_fill(~has_neg[:, None], 0)
            partitions.append(torch.logsumexp(safe, 1).masked_fill(~has_neg, -torch.inf))
        log_z = negatives.new_empty(scores.order.shape).scatter(0, scores.order, torch.cat(partitions))
        positive = scores.logits[positions[eligible]]
        per_query = F.softplus(log_z[q_to_pair[selected]] - positive)
        return per_query.mean(), selected.numel()

    def forward(
        self,
        ent_score: Optional[torch.Tensor],
        rel_score: torch.Tensor,
        target_quads: torch.Tensor,
        auxiliary: Optional[dict] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        aux = auxiliary if isinstance(auxiliary, dict) else {}
        pair_scores = aux.get("pair_ent_score", None)
        ans_post_log_prob = aux.get("ans_post_log_prob", None)
        ans_same_log_prob = aux.get("ans_same_log_prob", None)
        comp_pair_scores = aux.get("comp_pair_ent_score", None)
        q_to_pair = aux.get("q_to_pair", None)
        mix_w = aux.get("facet_mixture_weights", None)
        comp_log_alpha = aux.get("comp_log_alpha", None)

        target_ent = target_quads[:, 2]
        target_rel = target_quads[:, 1]

        use_sparse_fast = (
            torch.is_tensor(ans_post_log_prob)
            and torch.is_tensor(q_to_pair)
            and ("ans_pair_idx" in aux)
            and ("ans_ent_idx" in aux)
        )
        use_pair_fast = torch.is_tensor(pair_scores) and torch.is_tensor(q_to_pair)
        standalone_base_nll = None
        resp_base_nll = None

        if use_sparse_fast:
            p_ans = aux["ans_pair_idx"]
            o_ans = aux["ans_ent_idx"]
            rel_rows = aux.get("ans_rel_rows", None)
            rel_cols = aux.get("ans_rel_cols", None)
            num_pairs_sp = int(aux.get("num_unique_pairs", int(q_to_pair.max().item()) + 1 if q_to_pair.numel() > 0 else 0))
            if self.mask_true_answers:
                if rel_rows is None or rel_cols is None:
                    _, _, rel_rows, rel_cols = TrueAnswerMasker.cached_pair_answer_masks(
                        target_quads, q_to_pair
                    )
                rel_nll = self._masked_row_cross_entropy(rel_score, target_rel, rel_rows, rel_cols)
            else:
                rel_nll = self.rel_loss_fn(rel_score, target_rel)

            per_q_post, log_ppost_tgt = self._sparse_ans_masked_nll(
                ans_post_log_prob,
                p_ans,
                o_ans,
                num_pairs_sp,
                q_to_pair,
                target_ent,
                mask_true_answers=self.mask_true_answers,
                dense_fallback_pairs=aux.get("ans_dense_fallback_pairs", None),
            )
            post_nll = per_q_post.mean()

            if torch.is_tensor(comp_pair_scores):
                lse_p0 = torch.logsumexp(comp_pair_scores, dim=-1)
                log_p0_tgt = comp_pair_scores[q_to_pair, target_ent] - lse_p0[q_to_pair]
                win_rep = aux.get("window_repeat_pairs", None)
                use_comp_rep = (
                    self.complementary_base_loss
                    and torch.is_tensor(win_rep)
                    and win_rep.ndim == 2
                    and win_rep.size(0) > 0
                )
                if use_comp_rep:
                    # Fast O(N_q) detached monitoring approximation during complementary training (eliminates duplicate _pair_masked_nll pass!)
                    per_q_base_std = -log_p0_tgt.detach()
                else:
                    per_q_base_std = (
                        self._pair_masked_nll(
                            comp_pair_scores,
                            q_to_pair,
                            target_ent,
                            p_ans,
                            o_ans,
                            lse_all=lse_p0,
                            assume_unique_mask=True,
                        )
                        if self.mask_true_answers
                        else -log_p0_tgt
                    )
                standalone_base_nll = per_q_base_std.mean().detach()
                resp_nll_det, base_util = self._responsibility_weighted_base_nll(
                    per_q_base_std.detach(), log_p0_tgt, log_ppost_tgt, comp_log_alpha=comp_log_alpha, mix_w=mix_w
                )
                resp_base_nll = resp_nll_det.detach()

                if use_comp_rep:
                    rep_p, rep_o = win_rep[:, 0], win_rep[:, 1]
                    if self.mask_true_answers and p_ans is not None and o_ans is not None:
                        all_p = torch.cat((p_ans, rep_p), dim=0)
                        all_o = torch.cat((o_ans, rep_o), dim=0)
                    else:
                        all_p, all_o = rep_p, rep_o
                    if self.base_weight > 0.0:
                        per_q_base = self._pair_masked_nll(
                            comp_pair_scores,
                            q_to_pair,
                            target_ent,
                            all_p,
                            all_o,
                            lse_all=lse_p0,
                            assume_unique_mask=False,
                        )
                    else:
                        with torch.no_grad():
                            per_q_base = self._pair_masked_nll(
                                comp_pair_scores.detach(),
                                q_to_pair,
                                target_ent,
                                all_p,
                                all_o,
                                lse_all=lse_p0.detach(),
                                assume_unique_mask=False,
                            )
                else:
                    per_q_base = per_q_base_std
                full_base_nll = (
                    self._non_copy_em_weighted_base_nll(
                        per_q_base,
                        log_ppost_tgt,
                        ans_same_log_prob=ans_same_log_prob,
                        p_ans=p_ans,
                        o_ans=o_ans,
                        q_to_pair=q_to_pair,
                        targets=target_ent,
                        win_rep=win_rep,
                        mix_w=mix_w,
                    )
                    if self.complementary_base_loss
                    else per_q_base.mean()
                )
                if self.base_weight > 0.0:
                    base_nll = full_base_nll
                    ent_nll = post_nll + self.base_weight * base_nll
                else:
                    base_nll = post_nll.detach() * 0.0
                    ent_nll = post_nll
            else:
                base_nll = post_nll.detach() * 0.0
                base_util = post_nll.new_ones(())
                ent_nll = post_nll
        elif use_pair_fast:
            if self.mask_true_answers:
                p_ans, o_ans, rel_rows, rel_cols = TrueAnswerMasker.cached_pair_answer_masks(
                    target_quads, q_to_pair
                )
                rel_nll = self._masked_row_cross_entropy(rel_score, target_rel, rel_rows, rel_cols)
                per_q_post = self._pair_masked_nll(
                    pair_scores, q_to_pair, target_ent, p_ans, o_ans, assume_unique_mask=True
                )
            else:
                p_ans = o_ans = None
                rel_nll = self.rel_loss_fn(rel_score, target_rel)
                per_q_post = -pair_scores[q_to_pair, target_ent]
            post_nll = per_q_post.mean()

            if torch.is_tensor(comp_pair_scores):
                lse_p0 = torch.logsumexp(comp_pair_scores, dim=-1)
                log_p0_tgt = comp_pair_scores[q_to_pair, target_ent] - lse_p0[q_to_pair]
                win_rep = aux.get("window_repeat_pairs", None)
                use_comp_rep = (
                    self.complementary_base_loss
                    and torch.is_tensor(win_rep)
                    and win_rep.ndim == 2
                    and win_rep.size(0) > 0
                )
                if use_comp_rep:
                    per_q_base_std = -log_p0_tgt.detach()
                else:
                    per_q_base_std = (
                        self._pair_masked_nll(
                            comp_pair_scores,
                            q_to_pair,
                            target_ent,
                            p_ans,
                            o_ans,
                            lse_all=lse_p0,
                            assume_unique_mask=True,
                        )
                        if self.mask_true_answers
                        else -log_p0_tgt
                    )
                standalone_base_nll = per_q_base_std.mean().detach()
                log_ppost_tgt = pair_scores[q_to_pair, target_ent]
                resp_nll_det, base_util = self._responsibility_weighted_base_nll(
                    per_q_base_std.detach(), log_p0_tgt, log_ppost_tgt, comp_log_alpha=comp_log_alpha, mix_w=mix_w
                )
                resp_base_nll = resp_nll_det.detach()

                # Leave-In-Window-Repeat-Out Complementary Base Conditioning:
                # Masks strictly `< t` in-window same-relation targets `O_{s,r}^{win}(t) \ {o_i}` from P_0's training
                # normalization domain so `eta_0(q)` learns novel/complementary target directions instead of cloning Ch.0!
                if use_comp_rep:
                    rep_p, rep_o = win_rep[:, 0], win_rep[:, 1]
                    if p_ans is not None and o_ans is not None:
                        all_p = torch.cat((p_ans, rep_p), dim=0)
                        all_o = torch.cat((o_ans, rep_o), dim=0)
                    else:
                        all_p, all_o = rep_p, rep_o
                    per_q_base = self._pair_masked_nll(
                        comp_pair_scores,
                        q_to_pair,
                        target_ent,
                        all_p,
                        all_o,
                        lse_all=lse_p0,
                        assume_unique_mask=False,
                    )
                else:
                    per_q_base = per_q_base_std
                full_base_nll = (
                    self._non_copy_em_weighted_base_nll(
                        per_q_base,
                        log_ppost_tgt,
                        p_ans=p_ans,
                        o_ans=o_ans,
                        q_to_pair=q_to_pair,
                        targets=target_ent,
                        win_rep=win_rep,
                        mix_w=mix_w,
                    )
                    if self.complementary_base_loss
                    else per_q_base.mean()
                )
                if self.base_weight > 0.0:
                    base_nll = full_base_nll
                    ent_nll = post_nll + self.base_weight * base_nll
                else:
                    base_nll = post_nll.detach() * 0.0
                    ent_nll = post_nll
            else:
                base_nll = post_nll.detach() * 0.0
                base_util = post_nll.new_ones(())
                ent_nll = post_nll
        else:
            if ent_score is None and torch.is_tensor(pair_scores) and torch.is_tensor(q_to_pair):
                ent_score = pair_scores[q_to_pair]
            comp_ent_score = aux.get("comp_ent_score", None)
            if comp_ent_score is None and torch.is_tensor(comp_pair_scores) and torch.is_tensor(q_to_pair):
                comp_ent_score = comp_pair_scores[q_to_pair]

            log_ppost_all = F.log_softmax(ent_score, dim=-1)
            log_p0_all = (
                F.log_softmax(comp_ent_score, dim=-1)
                if torch.is_tensor(comp_ent_score)
                else None
            )

            if self.mask_true_answers:
                ent_rows, ent_cols, rel_rows, rel_cols = TrueAnswerMasker.cached_snapshot_masks(
                    target_quads
                )
                ent_masked = TrueAnswerMasker.exclude(log_ppost_all, ent_rows, ent_cols)
                if log_p0_all is not None:
                    comp_masked = TrueAnswerMasker.exclude(log_p0_all, ent_rows, ent_cols)
                else:
                    comp_masked = None
                rel_masked = TrueAnswerMasker.exclude(rel_score, rel_rows, rel_cols)
                per_q_post = F.cross_entropy(ent_masked, target_ent, reduction="none")
            else:
                comp_masked = log_p0_all
                rel_masked = rel_score
                per_q_post = F.nll_loss(log_ppost_all, target_ent, reduction="none")

            post_nll = per_q_post.mean()
            rel_nll = self.rel_loss_fn(rel_masked, target_rel)

            if comp_masked is not None and log_p0_all is not None:
                per_q_base_std = (
                    F.cross_entropy(comp_masked, target_ent, reduction="none")
                    if self.mask_true_answers
                    else F.nll_loss(log_p0_all, target_ent, reduction="none")
                )
                standalone_base_nll = per_q_base_std.mean().detach()
                ar = torch.arange(target_ent.size(0), device=target_ent.device)
                resp_nll_det, base_util = self._responsibility_weighted_base_nll(
                    per_q_base_std.detach(),
                    log_p0_all[ar, target_ent],
                    log_ppost_all[ar, target_ent],
                    comp_log_alpha=comp_log_alpha,
                    mix_w=mix_w,
                )
                resp_base_nll = resp_nll_det.detach()

                win_rep = aux.get("window_repeat_pairs", None)
                if (
                    self.complementary_base_loss
                    and torch.is_tensor(win_rep)
                    and win_rep.ndim == 2
                    and win_rep.size(0) > 0
                    and torch.is_tensor(q_to_pair)
                    and q_to_pair.size(0) == target_ent.size(0)
                ):
                    comp_comp_m = comp_masked
                    num_p = int(q_to_pair.max().item()) + 1 if q_to_pair.numel() > 0 else 0
                    valid_rep = (win_rep[:, 0] >= 0) & (win_rep[:, 0] < num_p)
                    if bool(valid_rep.any().item()):
                        rep_sub = win_rep[valid_rep]
                        # Map `(pair_idx, dst_ent)` to `(query_row, dst_ent)` excluding each query's ground-truth `o_i`
                        q_match_m = q_to_pair[:, None] == rep_sub[None, :, 0]
                        if bool(q_match_m.any().item()):
                            q_idx_r, m_idx_r = torch.nonzero(q_match_m, as_tuple=True)
                            o_idx_r = rep_sub[m_idx_r, 1]
                            not_gt = o_idx_r != target_ent[q_idx_r]
                            if bool(not_gt.any().item()):
                                comp_comp_m = TrueAnswerMasker.exclude(comp_comp_m, q_idx_r[not_gt], o_idx_r[not_gt])
                    per_q_base = F.cross_entropy(comp_comp_m, target_ent, reduction="none")
                else:
                    per_q_base = per_q_base_std
                full_base_nll = (
                    self._non_copy_em_weighted_base_nll(
                        per_q_base,
                        log_ppost_all[ar, target_ent],
                        q_to_pair=q_to_pair,
                        targets=target_ent,
                        win_rep=win_rep,
                        mix_w=mix_w,
                    )
                    if self.complementary_base_loss
                    else per_q_base.mean()
                )
                if self.base_weight > 0.0:
                    base_nll = full_base_nll
                    ent_nll = post_nll + self.base_weight * base_nll
                else:
                    base_nll = post_nll.detach() * 0.0
                    ent_nll = post_nll
            else:
                base_nll = post_nll.detach() * 0.0
                base_util = post_nll.new_ones(())
                ent_nll = post_nll

        rel_term = self.rel_weight * rel_nll if self.rel_weight > 0.0 else ent_nll.detach() * 0.0
        eval_nll = (post_nll + rel_term).detach()
        predictive_loss = ent_nll + rel_term
        total_loss = predictive_loss
        zero = total_loss.new_zeros(())

        components: dict[str, torch.Tensor] = {
            "predictive": predictive_loss.detach(),
            "eval_nll": eval_nll,
            "entity_nll": post_nll.detach(),
            "base_em_nll": base_nll.detach(),
            "base_resp_nll": resp_base_nll if resp_base_nll is not None else base_nll.detach(),
            "standalone_base_nll": standalone_base_nll if standalone_base_nll is not None else post_nll.detach(),
            "base_utilization": base_util,
            "relation_nll": rel_nll.detach(),
        }

        if "range_scores" in aux:
            if "retrieval_novel" not in aux:
                raise ValueError("Range supervision requires full-history retrieval_novel labels")
            novel = aux["retrieval_novel"]
            range_loss, count = self._range_nll(aux["range_scores"], q_to_pair, target_ent, novel)
            components["range_novel_count"] = novel.sum()
            components["range_supported_count"] = novel.new_tensor(count, dtype=torch.long)
            components["range_nll"] = (
                range_loss.detach() if range_loss is not None else total_loss.new_full((), torch.nan)
            )
            if range_loss is not None:
                total_loss = total_loss + range_loss

        for aux_key, weight in self.auxiliary_weights.items():
            term = aux.get(aux_key, zero)
            if not torch.is_tensor(term):
                term = total_loss.new_tensor(float(term))
            if weight != 0.0:
                total_loss = total_loss + float(weight) * term
            short_name = aux_key[:-5] if aux_key.endswith("_loss") else aux_key
            components[short_name] = term.detach()

        components["total"] = total_loss.detach()
        return total_loss, components
