from __future__ import annotations

from collections import OrderedDict
from typing import Optional
import weakref
import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets.history_ops import group_counts


class TrueAnswerMasker:
    """Sparse masking of other true answers sharing the same query within a snapshot."""

    _MASK_CACHE: OrderedDict = OrderedDict()
    _MAX_CACHE_SIZE: int = 1024

    @classmethod
    def clear_cache(cls) -> None:
        cls._MASK_CACHE.clear()

    @classmethod
    def relation_mask(cls, quads, enabled):
        if not enabled:
            empty = quads.new_empty(0)
            return empty, empty
        return cls.grouped_true_mask_indices(quads, query_columns=(0, 2, 3), answer_column=1)

    @classmethod
    def cached_pair_answer_masks(
        cls, quads: torch.Tensor, q_to_pair: torch.Tensor, *, include_relations: bool = True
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
            key = ("pair", id(quads), quads._version, str(quads.device), batch_size, include_relations)
            hit = cls._MASK_CACHE.get(key)
            if hit is not None and hit[0]() is quads:
                cls._MASK_CACHE.move_to_end(key)
                return hit[1]

        po = torch.unique(torch.stack((q_to_pair, quads[:, 2]), dim=1), dim=0)
        rel_rows, rel_cols = cls.relation_mask(quads, include_relations)
        res = (po[:, 0].contiguous(), po[:, 1].contiguous(), rel_rows, rel_cols)
        if cacheable and key is not None:
            cls._MASK_CACHE[key] = (weakref.ref(quads), res)
            while len(cls._MASK_CACHE) > cls._MAX_CACHE_SIZE:
                cls._MASK_CACHE.popitem(last=False)
        return res

    @classmethod
    def cached_snapshot_masks(
        cls, quads: torch.Tensor, *, include_relations: bool = True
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
            key = (id(quads), quads._version, str(quads.device), batch_size, include_relations)
            hit = cls._MASK_CACHE.get(key)
            if hit is not None and hit[0]() is quads:
                cls._MASK_CACHE.move_to_end(key)
                return hit[1]

        ent_rows, ent_cols = cls.grouped_true_mask_indices(
            quads, query_columns=(0, 1, 3), answer_column=2
        )
        rel_rows, rel_cols = cls.relation_mask(quads, include_relations)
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
        counts = group_counts(group_answers[:, 0], groups.size(0))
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
    """Unified Predictive NLL + Population-Consistent Range Objective (Option C):
        `L_RELATE(theta) = L_post^full + (1 / N_t) * sum_{i in I_t} l_range,i`
    with zero balancing hyperparameters in the default configuration:
      - Eliminates B2.1 conditional post replacement (`L_post` is 100% unified between training and evaluation).
      - Eliminates default auxiliary Base supervision (`base_weight = 0.0` by default; `base_nll`,
        `standalone_base_nll`, `base_resp_nll`, and `base_utilization` remain detached diagnostics).
      - Normalizes pre-cut Range retrieval supervision over the full snapshot query population `N_t`
        (`range_weight = 1.0` by default, equivalent to `(M_t / N_t) * mean_{i in I_t} l_range,i`).
      - Optional `D4` relation ablation enables `ConvTransR` and adds `rel_weight * L_rel` (`0.2`).
    """

    def __init__(
        self,
        rel_weight: float = 0.0,
        base_weight: float = 0.0,
        range_weight: float = 1.0,
        auxiliary_weights: Optional[dict[str, float]] = None,
        mask_true_answers: bool = True,
        complementary_base_loss: bool = False,
    ):
        super().__init__()
        self.rel_weight = max(float(rel_weight), 0.0)
        self.base_weight = max(float(base_weight), 0.0)
        self.range_weight = max(float(range_weight), 0.0)
        self.mask_true_answers = bool(mask_true_answers)
        self.complementary_base_loss = bool(complementary_base_loss)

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
            train_config.get("base_weight", train_config.get("comp_ent_ratio", 0.0))
        )
        lambda_r = float(train_config.get("rel_weight", 0.0))
        range_w = float(train_config.get("range_weight", 1.0))
        return cls(
            rel_weight=lambda_r,
            base_weight=gamma,
            range_weight=range_w,
            auxiliary_weights=aux_weights,
            mask_true_answers=bool(train_config.get("mask_true_answers", True)),
            complementary_base_loss=bool(train_config.get("complementary_base_loss", False)),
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

        fb_rows = torch.where(need_fb)[0]
        if fb_rows.numel():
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

        fb_pids = torch.where(need_fb)[0]
        if fb_pids.numel():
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
        ans_cnt = group_counts(p_ans, num_pairs)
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

    def _responsibility_weighted_base_nll(
        self,
        per_q_base_nll: torch.Tensor,
        log_p0_tgt: torch.Tensor,
        log_ppost_tgt: torch.Tensor,
        comp_log_alpha: Optional[torch.Tensor] = None,
        mix_w: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Monitor Base responsibility and its weighted NLL outside the training objective."""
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
    def _range_nll(scores, q_to_pair, targets, novel, *, trace=None):
        """Return the conditional mean Range NLL and the number of eligible rows.

        Each eligible row counts once, even when several rows share a pair.
        Repeats still participate in filtering simultaneous true answers.
        An empty eligible set is reported as unavailable and contributes no loss.
        """
        if novel.dtype != torch.bool or novel.shape != targets.shape:
            raise ValueError("Expected one full-history novelty label per training query")
        found, positions = scores.locate(q_to_pair, targets)
        eligible = novel[found] & torch.isfinite(scores.logits[positions])
        active = torch.where(eligible)[0]
        selected = found[active]
        if trace is not None:
            trace["range_indices"] = selected
        if selected.numel() == 0:
            return None, 0
        # Mask every simultaneous true answer, including out-of-window repeats.
        # Each positive is restored separately by softplus(log Z_neg - score_pos).
        negatives = scores.logits.index_fill(0, positions.unique(), -torch.inf)
        log_z = scores.log_partitions(negatives)
        positive = scores.logits[positions[active]]
        per_query = F.softplus(log_z[q_to_pair[selected]] - positive)
        return per_query.mean(), selected.numel()

    def forward(
        self,
        ent_score: Optional[torch.Tensor],
        rel_score: Optional[torch.Tensor],
        target_quads: torch.Tensor,
        auxiliary: Optional[dict] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        aux = auxiliary if isinstance(auxiliary, dict) else {}
        pair_scores = aux.get("pair_ent_score", None)
        ans_post_log_prob = aux.get("ans_post_log_prob", None)
        comp_pair_scores = aux.get("comp_pair_ent_score", None)
        q_to_pair = aux.get("q_to_pair", None)
        mix_w = aux.get("facet_mixture_weights", None)
        comp_log_alpha = aux.get("comp_log_alpha", None)

        target_ent = target_quads[:, 2]
        predict_relations = self.rel_weight > 0
        if predict_relations and rel_score is None:
            raise ValueError("Positive rel_weight requires ConvTransR scores. Enable predict_relations.")
        rel_rows = rel_cols = None

        use_sparse_fast = (
            torch.is_tensor(ans_post_log_prob)
            and torch.is_tensor(q_to_pair)
            and ("ans_pair_idx" in aux)
            and ("ans_ent_idx" in aux)
        )
        use_pair_fast = torch.is_tensor(pair_scores) and torch.is_tensor(q_to_pair)

        if use_sparse_fast:
            p_ans = aux["ans_pair_idx"]
            o_ans = aux["ans_ent_idx"]
            rel_rows = aux.get("ans_rel_rows", None)
            rel_cols = aux.get("ans_rel_cols", None)
            if "num_unique_pairs" in aux:
                num_pairs_sp = int(aux["num_unique_pairs"])
            else:
                num_pairs_sp = int(q_to_pair.max().item()) + 1 if q_to_pair.numel() else 0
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
        elif use_pair_fast:
            if self.mask_true_answers:
                p_ans, o_ans, rel_rows, rel_cols = TrueAnswerMasker.cached_pair_answer_masks(
                    target_quads, q_to_pair, include_relations=predict_relations
                )
                per_q_post = self._pair_masked_nll(
                    pair_scores, q_to_pair, target_ent, p_ans, o_ans, assume_unique_mask=True
                )
            else:
                p_ans = o_ans = None
                per_q_post = -pair_scores[q_to_pair, target_ent]
            log_ppost_tgt = pair_scores[q_to_pair, target_ent]

        win_rep = aux.get("window_repeat_pairs")
        has_window_pairs = (
            torch.is_tensor(win_rep)
            and win_rep.ndim == 2 and win_rep.size(0) > 0 and torch.is_tensor(q_to_pair)
        )
        use_comp_rep = self.complementary_base_loss and has_window_pairs
        trace = aux.get("loss_trace")
        need_base_grad = (self.base_weight > 0.0) or (trace is not None)
        per_q_base = None
        if use_sparse_fast or use_pair_fast:
            if torch.is_tensor(comp_pair_scores):
                with torch.set_grad_enabled(torch.is_grad_enabled() and need_base_grad):
                    lse_p0 = torch.logsumexp(comp_pair_scores, dim=-1)
                    log_p0_tgt = comp_pair_scores[q_to_pair, target_ent] - lse_p0[q_to_pair]
                    if self.mask_true_answers:
                        mask_p, mask_o = p_ans, o_ans
                        if use_comp_rep:
                            mask_p = torch.cat((p_ans, win_rep[:, 0]))
                            mask_o = torch.cat((o_ans, win_rep[:, 1]))
                        per_q_base = self._pair_masked_nll(
                            comp_pair_scores, q_to_pair, target_ent, mask_p, mask_o,
                            lse_all=lse_p0, assume_unique_mask=not use_comp_rep,
                        )
                    elif use_comp_rep:
                        rows, idx = torch.where(q_to_pair[:, None] == win_rep[None, :, 0])
                        ids = win_rep[idx, 1]
                        other = ids != target_ent[rows]
                        masked = TrueAnswerMasker.exclude(comp_pair_scores[q_to_pair], rows[other], ids[other])
                        per_q_base = F.cross_entropy(masked, target_ent, reduction="none")
                    else:
                        per_q_base = -log_p0_tgt
        else:
            comp_ent_score = aux.get("comp_ent_score")
            if comp_ent_score is None and torch.is_tensor(comp_pair_scores) and torch.is_tensor(q_to_pair):
                comp_ent_score = comp_pair_scores[q_to_pair]

            # ConvTransE emits normalized log probabilities. Only condition again
            # when the set of competing answers changes.
            decoded = aux.get("entity_scores_are_log_probs", False)
            if self.mask_true_answers:
                ent_rows, ent_cols, rel_rows, rel_cols = TrueAnswerMasker.cached_snapshot_masks(
                    target_quads, include_relations=predict_relations
                )
            filter_entities = self.mask_true_answers and ent_rows.numel() > 0
            if filter_entities:
                filtered = TrueAnswerMasker.exclude(ent_score, ent_rows, ent_cols)
                per_q_post = F.cross_entropy(filtered, target_ent, reduction="none")
            elif decoded:
                per_q_post = F.nll_loss(ent_score, target_ent, reduction="none")
            else:
                per_q_post = F.cross_entropy(ent_score, target_ent, reduction="none")

            rows = torch.arange(target_ent.size(0), device=target_ent.device)
            log_ppost_tgt = ent_score[rows, target_ent]
            if not decoded:
                log_ppost_tgt = log_ppost_tgt - torch.logsumexp(ent_score, dim=1)
            if torch.is_tensor(comp_ent_score):
                with torch.set_grad_enabled(torch.is_grad_enabled() and need_base_grad):
                    comp_masked = (TrueAnswerMasker.exclude(comp_ent_score, ent_rows, ent_cols)
                                   if filter_entities else comp_ent_score)
                    if use_comp_rep:
                        q_idx, idx = torch.where(q_to_pair[:, None] == win_rep[None, :, 0])
                        ids = win_rep[idx, 1]
                        other = ids != target_ent[q_idx]
                        comp_masked = TrueAnswerMasker.exclude(comp_masked, q_idx[other], ids[other])
                    per_q_base = F.cross_entropy(comp_masked, target_ent, reduction="none")
                with torch.no_grad():
                    log_p0_tgt = comp_ent_score[rows, target_ent] - torch.logsumexp(comp_ent_score, dim=1)

        filtered_post = per_q_post.mean()
        post_nll = filtered_post
        if trace is not None:
            trace.update(filtered=filtered_post, post=post_nll, base=None, range=None, range_objective=None)

        if per_q_base is not None:
            # Preserve the P9.2 monitoring convention independently of the optimizer objective.
            per_q_base_std = -log_p0_tgt.detach() if has_window_pairs else per_q_base.detach()
            standalone_base_nll = per_q_base_std.mean().detach()
            resp_base_nll, base_util = self._responsibility_weighted_base_nll(
                per_q_base_std.detach(), log_p0_tgt, log_ppost_tgt, comp_log_alpha=comp_log_alpha, mix_w=mix_w
            )
            base_nll = per_q_base.mean()
            if trace is not None:
                trace["base"] = base_nll
            if self.base_weight == 1.0:
                ent_nll = post_nll + base_nll
            elif self.base_weight == 0.0:
                ent_nll = post_nll
            else:
                ent_nll = post_nll + self.base_weight * base_nll
        else:
            base_nll = base_util = standalone_base_nll = resp_base_nll = post_nll.new_full((), torch.nan)
            ent_nll = post_nll

        predictive_loss = ent_nll
        eval_nll = filtered_post.detach()
        if predict_relations:
            target_rel = target_quads[:, 1]
            if self.mask_true_answers:
                if rel_rows is None or rel_cols is None:
                    rel_rows, rel_cols = TrueAnswerMasker.relation_mask(target_quads, True)
                rel_nll = self._masked_row_cross_entropy(rel_score, target_rel, rel_rows, rel_cols)
            else:
                rel_nll = self.rel_loss_fn(rel_score, target_rel)
            rel_term = self.rel_weight * rel_nll
            predictive_loss = predictive_loss + rel_term
            eval_nll = eval_nll + rel_term.detach()
        total_loss = predictive_loss
        zero = total_loss.new_zeros(())

        components: dict[str, torch.Tensor] = {
            "predictive": predictive_loss.detach(),
            "eval_nll": eval_nll,
            "entity_nll": filtered_post.detach(),
            "post_objective": post_nll.detach(),
            "base_objective": (
                (self.base_weight * base_nll).detach()
                if (per_q_base is not None and self.base_weight > 0.0)
                else zero
            ),
            "base_nll": base_nll.detach(),
            "base_resp_nll": resp_base_nll,
            "standalone_base_nll": standalone_base_nll,
            "base_utilization": base_util,
        }
        if predict_relations:
            components["relation_nll"] = rel_nll.detach()

        if "range_scores" in aux:
            if "retrieval_novel" not in aux:
                raise ValueError("Range supervision requires full-history retrieval_novel labels")
            novel = aux["retrieval_novel"]
            n_queries = int(target_ent.size(0))
            need_range_grad = (self.range_weight > 0.0) or (trace is not None)
            with torch.set_grad_enabled(torch.is_grad_enabled() and need_range_grad):
                range_loss, count = self._range_nll(
                    aux["range_scores"], q_to_pair, target_ent, novel, trace=trace
                )
            pop_scale = (float(count) / float(n_queries)) if (count > 0 and n_queries > 0) else 0.0
            eff_range_scale = self.range_weight * pop_scale
            range_obj = (
                (range_loss * eff_range_scale)
                if (range_loss is not None and eff_range_scale > 0.0)
                else None
            )
            components["range_novel_count"] = novel.sum()
            components["range_supported_count"] = novel.new_tensor(count, dtype=torch.long)
            components["range_scale"] = total_loss.new_tensor(
                eff_range_scale if count > 0 else float("nan")
            )
            components["range_nll"] = (
                range_loss.detach() if range_loss is not None else total_loss.new_full((), torch.nan)
            )
            components["range_objective"] = range_obj.detach() if range_obj is not None else zero
            if trace is not None:
                # Gradient probes use native objectives from this forward.
                trace.update(
                    post=post_nll,
                    range_nll=range_loss,
                    range_objective=range_obj,
                    range=range_obj,
                )
            if range_obj is not None:
                total_loss = total_loss + range_obj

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


class PredictionNLL(nn.Module):
    """One full-domain prediction per distinct pair, filtered independently per answer."""

    def __init__(self, config: dict):
        super().__init__()
        self.mask_true_answers = config.get("mask_true_answers", True)
        self.rel_weight = float(config.get("rel_weight", 0.0))
        for name in ("base_weight", "comp_ent_ratio", "range_weight", "complementary_base_loss"):
            if config.get(name):
                raise ValueError(f"{name} belongs to the retired facet objective")

    def forward(self, ent_score, rel_score, target_quads, auxiliary=None):
        aux = auxiliary if auxiliary is not None else {}
        target = target_quads[:, 2]
        if ent_score is None:
            scores, inverse = aux["pair_ent_score"], aux["q_to_pair"]
            if self.mask_true_answers:
                rows, cols, _, _ = TrueAnswerMasker.cached_pair_answer_masks(
                    target_quads, inverse, include_relations=False)
                per_query = TKGLossComposer._pair_masked_nll(
                    scores, inverse, target, rows, cols, assume_unique_mask=True)
            else:
                per_query = -scores[inverse, target]
        elif self.mask_true_answers:
            rows, cols, _, _ = TrueAnswerMasker.cached_snapshot_masks(target_quads, include_relations=False)
            masked = TrueAnswerMasker.exclude(ent_score, rows, cols)
            per_query = F.cross_entropy(masked, target, reduction="none")
        else:
            per_query = F.nll_loss(ent_score, target, reduction="none")

        prediction = per_query.mean()
        trace = aux.get("loss_trace")
        if trace is not None:
            trace["filtered"] = prediction
        parts = dict(entity_nll=prediction.detach(), post_objective=prediction.detach())
        total = prediction
        # Optional relation-prediction control. The default model only predicts entities.
        if self.rel_weight > 0:
            if rel_score is None:
                raise ValueError("Positive rel_weight requires ConvTransR scores")
            if self.mask_true_answers:
                rows, cols = TrueAnswerMasker.relation_mask(target_quads, True)
                rel_score = TrueAnswerMasker.exclude(rel_score, rows, cols)
            relation = F.cross_entropy(rel_score, target_quads[:, 1])
            total = prediction + self.rel_weight * relation
            parts["relation_nll"] = relation.detach()
        parts.update(predictive=total.detach(), eval_nll=total.detach(), total=total.detach())
        return total, parts
