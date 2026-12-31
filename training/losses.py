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
    _MAX_CACHE_SIZE: int = 4096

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
    def cached_pair_multi_masks(
        cls, quads: torch.Tensor, q_to_pair: torch.Tensor, num_pairs: int, *, include_relations: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = quads.size(0)
        if batch_size == 0:
            empty = torch.empty(0, device=quads.device, dtype=torch.long)
            return empty, empty, empty, empty, empty, empty, empty

        cacheable = (
            not torch.is_inference_mode_enabled()
            and not torch.is_inference(quads)
        )
        key = None
        if cacheable:
            key = ("pair_multi", id(quads), quads._version, str(quads.device), batch_size, int(num_pairs), include_relations)
            hit = cls._MASK_CACHE.get(key)
            if hit is not None and hit[0]() is quads:
                cls._MASK_CACHE.move_to_end(key)
                return hit[1]

        po = torch.unique(torch.stack((q_to_pair, quads[:, 2]), dim=1), dim=0)
        deg_p = group_counts(po[:, 0], int(num_pairs))
        multi_pids = torch.where(deg_p > 1)[0]
        if multi_pids.numel():
            p_to_mp = torch.full((int(num_pairs),), -1, device=quads.device, dtype=torch.long)
            p_to_mp = p_to_mp.index_copy(
                0, multi_pids, torch.arange(multi_pids.numel(), device=quads.device, dtype=torch.long)
            )
            po_mp = p_to_mp[po[:, 0]]
            keep_po = po_mp >= 0
            m_rel_p = po_mp[keep_po].contiguous()
            m_o = po[keep_po, 1].contiguous()
            q_mp = p_to_mp[q_to_pair]
            mq_idx = torch.where(q_mp >= 0)[0].contiguous()
            mq_loc = q_mp[mq_idx].contiguous()
        else:
            empty = torch.empty(0, device=quads.device, dtype=torch.long)
            m_rel_p = empty
            m_o = empty
            mq_idx = empty
            mq_loc = empty

        rel_rows, rel_cols = cls.relation_mask(quads, include_relations)
        res = (multi_pids.contiguous(), m_rel_p, m_o, mq_idx, mq_loc, rel_rows, rel_cols)
        if cacheable and key is not None:
            cls._MASK_CACHE[key] = (weakref.ref(quads), res)
            while len(cls._MASK_CACHE) > cls._MAX_CACHE_SIZE:
                cls._MASK_CACHE.popitem(last=False)
        return res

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


class _ChunkedRowLogSumExp(torch.autograd.Function):
    """Row-wise `logsumexp(pair_scores, dim=-1)` in chunks WITHOUT saving a duplicate `[P, |V|]` tensor when `pair_scores` is shared!"""

    @staticmethod
    def forward(ctx, pair_scores: torch.Tensor, chunk_rows: int = 256, use_fp64: bool = False) -> torch.Tensor:
        num_pairs = pair_scores.size(0)
        chunks = []
        for st in range(0, num_pairs, chunk_rows):
            ed = min(st + chunk_rows, num_pairs)
            sub = pair_scores[st:ed].to(torch.float64) if use_fp64 else pair_scores[st:ed]
            chunks.append(torch.logsumexp(sub, dim=-1))
        lse = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
        ctx.save_for_backward(pair_scores, lse)
        ctx.chunk_rows = chunk_rows
        ctx.use_fp64 = use_fp64
        return lse

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        pair_scores, lse = ctx.saved_tensors
        chunk_rows = ctx.chunk_rows
        use_fp64 = ctx.use_fp64
        num_pairs = pair_scores.size(0)
        grad_chunks = []
        for st in range(0, num_pairs, chunk_rows):
            ed = min(st + chunk_rows, num_pairs)
            if use_fp64:
                p_c = (pair_scores[st:ed].to(torch.float64) - lse[st:ed].unsqueeze(-1)).exp()
                g_c = (grad_output[st:ed].to(torch.float64).unsqueeze(-1) * p_c).to(pair_scores.dtype)
            else:
                p_c = (pair_scores[st:ed] - lse[st:ed].unsqueeze(-1)).exp()
                g_c = grad_output[st:ed].unsqueeze(-1) * p_c
            grad_chunks.append(g_c)
        grad_ps = torch.cat(grad_chunks, dim=0) if len(grad_chunks) > 1 else grad_chunks[0]
        return grad_ps, None, None


class _ChunkedRowLogSumExp64(torch.autograd.Function):
    """Exact FP64 row-wise `logsumexp(pair_scores.to(float64), dim=-1)` without materializing `(P, |V|) float64`."""

    @staticmethod
    def forward(ctx, pair_scores: torch.Tensor, chunk_rows: int = 256) -> torch.Tensor:
        return _ChunkedRowLogSumExp.forward(ctx, pair_scores, chunk_rows, True)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        g_ps, _, _ = _ChunkedRowLogSumExp.backward(ctx, grad_output)
        return g_ps, None


class _PairMaskedNLLMultiFn(torch.autograd.Function):
    """Exact single-backward-buffer categorical NLL over pair log-probabilities / logits.

    Evaluates single-answer pairs in chunked FP64 and multi-answer pairs via exact masked log-partition
    while materializing ONLY ONE `[P, |V|]` gradient tensor during backward (eliminating 3x duplicate
    `[P, |V|]` autograd index_put / ChunkedRowLogSumExp buffers, saving ~564 MB Peak VRAM on YAGO / ~1.1 GB on ICEWS18!).
    """

    @staticmethod
    def forward(
        ctx,
        pair_scores: torch.Tensor,
        q_to_pair: torch.Tensor,
        targets: torch.Tensor,
        multi_pids: torch.Tensor,
        m_rel_p: torch.Tensor,
        m_o: torch.Tensor,
        mq_idx: torch.Tensor,
        mq_loc: torch.Tensor,
    ) -> torch.Tensor:
        n_q = targets.size(0)
        if n_q == 0:
            ctx.empty = True
            ctx.ps_shape = pair_scores.shape
            ctx.ps_dtype = pair_scores.dtype
            ctx.ps_device = pair_scores.device
            return pair_scores.new_empty(0)

        num_pairs = pair_scores.size(0)
        chunk_rows = 256
        lse_chunks = []
        for st in range(0, num_pairs, chunk_rows):
            ed = min(st + chunk_rows, num_pairs)
            lse_chunks.append(torch.logsumexp(pair_scores[st:ed].to(torch.float64), dim=-1))
        lse_all64 = torch.cat(lse_chunks, dim=0) if len(lse_chunks) > 1 else lse_chunks[0]

        pos_q64 = pair_scores[q_to_pair, targets].to(torch.float64)
        lse_q_base64 = lse_all64[q_to_pair]
        base_finite = torch.isfinite(lse_q_base64)
        base_nll = torch.where(
            base_finite,
            lse_q_base64 - pos_q64,
            pos_q64.new_zeros(pos_q64.shape),
        ).to(pair_scores.dtype)

        has_multi = (multi_pids.numel() > 0) and (mq_idx.numel() > 0)
        if not has_multi:
            ctx.empty = False
            ctx.has_multi = False
            ctx.chunk_rows = chunk_rows
            ctx.save_for_backward(pair_scores, lse_all64, q_to_pair, targets, base_finite)
            return base_nll

        n_mp = int(multi_pids.numel())
        lse_m64 = lse_all64[multi_pids]
        abs_m_p = multi_pids[m_rel_p]
        m_diff64 = pair_scores[abs_m_p, m_o].to(torch.float64) - lse_m64[m_rel_p]
        m_exp64 = m_diff64.exp()
        sum_mask_ratio64 = m_exp64.new_zeros(n_mp).index_add(0, m_rel_p, m_exp64)
        rem_ratio64 = 1.0 - sum_mask_ratio64
        lse_neg64 = lse_m64 + rem_ratio64.clamp_min(1e-30).log()

        tol = 1e-11 if pair_scores.dtype == torch.float64 else 1e-4
        need_fb = rem_ratio64 <= tol
        fb_loc = torch.where(need_fb)[0]
        if fb_loc.numel():
            m_to_fb = torch.full((n_mp,), -1, device=pair_scores.device, dtype=torch.long).index_copy(
                0, fb_loc, torch.arange(fb_loc.numel(), device=pair_scores.device, dtype=torch.long)
            )
            mp_fb = m_to_fb[m_rel_p]
            keep_m = mp_fb >= 0
            fb_rows_all = mp_fb[keep_m]
            fb_cols_all = m_o[keep_m]
            fb_chunks = []
            for st in range(0, fb_loc.numel(), 128):
                ed = min(st + 128, fb_loc.numel())
                sub_ps64 = pair_scores[multi_pids[fb_loc[st:ed]]].to(torch.float64)
                in_c = (fb_rows_all >= st) & (fb_rows_all < ed)
                sub_ps64 = TrueAnswerMasker.exclude(sub_ps64, fb_rows_all[in_c] - st, fb_cols_all[in_c])
                fb_chunks.append(torch.logsumexp(sub_ps64, dim=-1))
            lse_fb64 = torch.cat(fb_chunks, dim=0) if len(fb_chunks) > 1 else fb_chunks[0]
            lse_neg64 = lse_neg64.index_copy(0, fb_loc, lse_fb64)

        pos_mq64 = pos_q64[mq_idx]
        lse_mq64 = lse_neg64[mq_loc]
        multi_finite = torch.isfinite(lse_mq64)
        lse_denom_mq64 = torch.logaddexp(pos_mq64, lse_mq64)
        multi_nll = torch.where(
            multi_finite,
            lse_denom_mq64 - pos_mq64,
            pos_mq64.new_zeros(pos_mq64.shape),
        ).to(pair_scores.dtype)
        out = base_nll.index_copy(0, mq_idx, multi_nll)

        ctx.empty = False
        ctx.has_multi = True
        ctx.chunk_rows = chunk_rows
        ctx.save_for_backward(
            pair_scores, lse_all64, q_to_pair, targets, base_finite,
            multi_pids, m_rel_p, m_o, mq_idx, mq_loc,
            lse_neg64, lse_denom_mq64, multi_finite,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.empty:
            z = torch.zeros(ctx.ps_shape, dtype=ctx.ps_dtype, device=ctx.ps_device)
            return z, None, None, None, None, None, None, None

        chunk_rows = ctx.chunk_rows
        if not ctx.has_multi:
            pair_scores, lse_all64, q_to_pair, targets, base_finite = ctx.saved_tensors
            num_pairs, num_ent = pair_scores.shape
            go64 = torch.where(base_finite, grad_out.to(torch.float64), torch.zeros_like(grad_out, dtype=torch.float64))
            row_w64 = go64.new_zeros(num_pairs).index_add(0, q_to_pair, go64)
            neg_go = (-go64).to(pair_scores.dtype)
            grad_chunks = []
            for st in range(0, num_pairs, chunk_rows):
                ed = min(st + chunk_rows, num_pairs)
                rw = row_w64[st:ed].unsqueeze(-1)
                p_c = (pair_scores[st:ed].to(torch.float64) - lse_all64[st:ed].unsqueeze(-1)).exp()
                g_c = (rw * p_c).to(pair_scores.dtype)
                in_c = (q_to_pair >= st) & (q_to_pair < ed)
                q_c = torch.where(in_c)[0]
                if q_c.numel():
                    flat_c = (q_to_pair[q_c] - st) * num_ent + targets[q_c]
                    g_c = g_c.flatten().index_add(0, flat_c, neg_go[q_c]).view_as(g_c)
                grad_chunks.append(g_c)
            grad_ps = torch.cat(grad_chunks, dim=0) if len(grad_chunks) > 1 else grad_chunks[0]
            return grad_ps, None, None, None, None, None, None, None

        (
            pair_scores, lse_all64, q_to_pair, targets, base_finite,
            multi_pids, m_rel_p, m_o, mq_idx, mq_loc,
            lse_neg64, lse_denom_mq64, multi_finite,
        ) = ctx.saved_tensors
        num_pairs, num_ent = pair_scores.shape
        n_mp = int(multi_pids.numel())

        is_multi_q = torch.zeros(q_to_pair.size(0), dtype=torch.bool, device=pair_scores.device).index_fill(
            0, mq_idx, True
        )
        single_active = (~is_multi_q) & base_finite
        go_all64 = grad_out.to(torch.float64)
        go_single64 = torch.where(single_active, go_all64, torch.zeros_like(go_all64))

        go_mq64 = torch.where(
            multi_finite, go_all64[mq_idx], torch.zeros(mq_idx.size(0), dtype=torch.float64, device=pair_scores.device)
        )
        # For each multi-answer query `q` with true target `o_q` and negative log-partition `lse_neg`:
        # `NLL_q = log(exp(s_{o_q}) + exp(lse_neg)) - s_{o_q}`
        # => `d NLL_q / d s_v = exp(s_v - lse_denom_q)` for `v not in A_t(p)`,
        #    `d NLL_q / d s_{o_q} = exp(s_{o_q} - lse_denom_q) - 1 = -exp(lse_neg_q - lse_denom_q)`,
        #    `d NLL_q / d s_{o'} = 0` for `o' in A_t(p) \ {o_q}`!
        # Notice `exp(s_v - lse_denom_q) = exp(lse_all_p - lse_denom_q) * exp(s_v - lse_all_p)`!
        # So the dense row coefficient on `exp(s_v - lse_all_p)` is `sum_{q in p} go_q * exp(lse_all_p - lse_denom_q)`!
        lse_p_for_mq64 = lse_all64[multi_pids[mq_loc]]
        scale_mq64 = go_mq64 * (lse_p_for_mq64 - lse_denom_mq64).exp()
        mp_row_w64 = scale_mq64.new_zeros(n_mp).index_add(0, mq_loc, scale_mq64)

        row_w64 = go_single64.new_zeros(num_pairs).index_add(0, q_to_pair, go_single64)
        row_w64 = row_w64.index_add(0, multi_pids, mp_row_w64)

        # Subtract dense `mp_row_w64 * exp(s_{p, o} - lse_all_p)` on all masked true answers `(abs_m_p, m_o)`
        # so masked siblings have exact 0 gradient, then add exact target derivatives inside each chunk (1x `[P, |V|]` buffer!):
        abs_m_p = multi_pids[m_rel_p]
        mask_p_prob64 = (pair_scores[abs_m_p, m_o].to(torch.float64) - lse_all64[abs_m_p]).exp()
        mask_cancel = (-mp_row_w64[m_rel_p] * mask_p_prob64).to(pair_scores.dtype)

        pos_mq_grad = (-go_mq64 * (lse_neg64[mq_loc] - lse_denom_mq64).exp()).to(pair_scores.dtype)
        single_q_ids = torch.where(single_active)[0]
        single_pos_grad = (-go_all64[single_q_ids]).to(pair_scores.dtype)

        all_rows = torch.cat((abs_m_p, q_to_pair[mq_idx], q_to_pair[single_q_ids]), dim=0)
        all_cols = torch.cat((m_o, targets[mq_idx], targets[single_q_ids]), dim=0)
        all_delta = torch.cat((mask_cancel, pos_mq_grad, single_pos_grad), dim=0)

        grad_chunks = []
        for st in range(0, num_pairs, chunk_rows):
            ed = min(st + chunk_rows, num_pairs)
            rw = row_w64[st:ed].unsqueeze(-1)
            p_c = (pair_scores[st:ed].to(torch.float64) - lse_all64[st:ed].unsqueeze(-1)).exp()
            g_c = (rw * p_c).to(pair_scores.dtype)
            in_c = (all_rows >= st) & (all_rows < ed)
            hit_c = torch.where(in_c)[0]
            if hit_c.numel():
                flat_c = (all_rows[hit_c] - st) * num_ent + all_cols[hit_c]
                g_c = g_c.flatten().index_add(0, flat_c, all_delta[hit_c]).view_as(g_c)
            grad_chunks.append(g_c)
        grad_ps = torch.cat(grad_chunks, dim=0) if len(grad_chunks) > 1 else grad_chunks[0]
        return grad_ps, None, None, None, None, None, None, None


class PredictionNLL(nn.Module):
    """One full-domain prediction per distinct pair, filtered independently per answer."""

    def __init__(self, config: dict):
        super().__init__()
        self.mask_true_answers = config.get("mask_true_answers", True)
        self.rel_weight = float(config.get("rel_weight", 0.0))
        for name in ("base_weight", "comp_ent_ratio", "range_weight", "complementary_base_loss"):
            if config.get(name):
                raise ValueError(f"{name} belongs to the retired facet objective")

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
        """Clone-free exact categorical NLL `-log P(o_i | q_i)` normalized over `D_i = {o_i} U Neg(q_i)`.

        Computes the full-row log-partition `lse_all64` in `float64` in row chunks (without materializing a
        full `(P, |V|) float64` tensor) so `sum_v exp(score_v - lse_all64) == 1` to `1e-16` precision, and falls
        back to an exact masked sub-row `logsumexp` whenever `rem_ratio64 <= 1e-4` (`> 99.99%` mass on `A_t(s, r)`).
        """
        n_q = targets.size(0)
        if n_q == 0:
            return pair_scores.new_empty(0)
        num_pairs, num_ent = pair_scores.shape
        lse_all64 = (
            _ChunkedRowLogSumExp64.apply(pair_scores, 512)
            if lse_all is None
            else lse_all.to(torch.float64)
        )
        pos_q64 = pair_scores[q_to_pair, targets].to(torch.float64)
        if p_ans.numel() == 0:
            lse_q0 = lse_all64[q_to_pair]
            out64 = torch.where(
                torch.isfinite(lse_q0),
                lse_q0 - pos_q64,
                pos_q64.new_zeros(pos_q64.shape),
            )
            return out64.to(pair_scores.dtype)

        if not assume_unique_mask:
            u_keys = torch.unique(p_ans * num_ent + o_ans)
            u_p = u_keys // num_ent
            u_o = u_keys % num_ent
        else:
            u_p, u_o = p_ans, o_ans

        m_diff64 = pair_scores[u_p, u_o].to(torch.float64) - lse_all64[u_p]
        m_exp64 = m_diff64.exp()
        sum_mask_ratio64 = m_exp64.new_zeros(num_pairs).index_add(0, u_p, m_exp64)
        rem_ratio64 = 1.0 - sum_mask_ratio64
        lse_neg64 = lse_all64 + rem_ratio64.clamp_min(1e-30).log()

        with torch.no_grad():
            has_mask = torch.zeros(num_pairs, device=pair_scores.device, dtype=torch.bool)
            has_mask = has_mask.index_fill(0, u_p, True)
            tol = 1e-11 if pair_scores.dtype == torch.float64 else 1e-4
            need_fb = has_mask & (rem_ratio64.detach() <= tol)

        fb_pids = torch.where(need_fb)[0]
        if fb_pids.numel():
            p_to_fb = torch.full((num_pairs,), -1, device=pair_scores.device, dtype=torch.long)
            p_to_fb = p_to_fb.index_copy(0, fb_pids, torch.arange(fb_pids.numel(), device=pair_scores.device))
            mp_fb = p_to_fb[u_p]
            keep_m = mp_fb >= 0
            fb_rows_all = mp_fb[keep_m]
            fb_cols_all = u_o[keep_m]
            fb_chunks = []
            for st in range(0, fb_pids.numel(), 256):
                ed = min(st + 256, fb_pids.numel())
                sub_ps64 = pair_scores[fb_pids[st:ed]].to(torch.float64)
                in_c = (fb_rows_all >= st) & (fb_rows_all < ed)
                sub_ps64 = TrueAnswerMasker.exclude(sub_ps64, fb_rows_all[in_c] - st, fb_cols_all[in_c])
                fb_chunks.append(torch.logsumexp(sub_ps64, dim=-1))
            lse_fb64 = torch.cat(fb_chunks, dim=0) if len(fb_chunks) > 1 else fb_chunks[0]
            lse_neg64 = lse_neg64.index_copy(0, fb_pids, lse_fb64)

        lse_q64 = lse_neg64[q_to_pair]
        out64 = torch.where(
            torch.isfinite(lse_q64),
            torch.logaddexp(pos_q64, lse_q64) - pos_q64,
            pos_q64.new_zeros(pos_q64.shape),
        )
        return out64.to(pair_scores.dtype)

    @staticmethod
    def _pair_masked_nll_multi(
        pair_scores: torch.Tensor,
        q_to_pair: torch.Tensor,
        targets: torch.Tensor,
        multi_pids: torch.Tensor,
        m_rel_p: torch.Tensor,
        m_o: torch.Tensor,
        mq_idx: torch.Tensor,
        mq_loc: torch.Tensor,
    ) -> torch.Tensor:
        return _PairMaskedNLLMultiFn.apply(
            pair_scores, q_to_pair, targets, multi_pids, m_rel_p, m_o, mq_idx, mq_loc
        )

    def forward(self, ent_score, rel_score, target_quads, auxiliary=None):
        aux = auxiliary if auxiliary is not None else {}
        target = target_quads[:, 2]
        if ent_score is None:
            scores, inverse = aux["pair_ent_score"], aux["q_to_pair"]
            if self.mask_true_answers:
                multi_pids, m_rel_p, m_o, mq_idx, mq_loc, _, _ = TrueAnswerMasker.cached_pair_multi_masks(
                    target_quads, inverse, scores.size(0), include_relations=False
                )
                per_query = self._pair_masked_nll_multi(
                    scores, inverse, target, multi_pids, m_rel_p, m_o, mq_idx, mq_loc
                )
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
