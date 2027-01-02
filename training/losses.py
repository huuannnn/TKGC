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
    def cached_sparse_target_meta(
        cls,
        quads: torch.Tensor,
        q_to_pair: torch.Tensor,
        num_pairs: int,
        *,
        mask_true_answers: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Cached unique `(pair_id, target_o)` indexation for `_SparseTargetMultiPoleNLLFn`."""
        batch_size = int(quads.size(0))
        dev = quads.device
        if batch_size == 0:
            e = torch.empty(0, device=dev, dtype=torch.long)
            eb = torch.empty(0, device=dev, dtype=torch.bool)
            return e, e, e, eb, e, e, e, e, e

        cacheable = (not torch.is_inference_mode_enabled()) and (not torch.is_inference(quads))
        key = None
        if cacheable:
            key = (
                "sparse_po",
                id(quads),
                quads._version,
                str(dev),
                batch_size,
                int(num_pairs),
                bool(mask_true_answers),
            )
            hit = cls._MASK_CACHE.get(key)
            if hit is not None and hit[0]() is quads:
                cls._MASK_CACHE.move_to_end(key)
                return hit[1]

        targets = quads[:, 2]
        po, q_to_po = torch.unique(
            torch.stack((q_to_pair, targets), dim=1), dim=0, sorted=True, return_inverse=True
        )
        u_p = po[:, 0].contiguous()
        u_o = po[:, 1].contiguous()
        deg_p = group_counts(u_p, int(num_pairs))
        p_po_starts = (deg_p.cumsum(0) - deg_p).contiguous()
        p_po_deg = deg_p.contiguous()

        if mask_true_answers:
            multi_pids = torch.where(deg_p > 1)[0].contiguous()
            if multi_pids.numel() > 0:
                p_to_mp = torch.full((int(num_pairs),), -1, device=dev, dtype=torch.long)
                p_to_mp = p_to_mp.index_copy(
                    0, multi_pids, torch.arange(multi_pids.numel(), device=dev, dtype=torch.long)
                )
                po_mp = p_to_mp[u_p]
                is_multi_po = po_mp >= 0
                m_po_idx = torch.where(is_multi_po)[0].contiguous()
                m_po_mp = po_mp[m_po_idx].contiguous()
            else:
                is_multi_po = torch.zeros(u_p.numel(), device=dev, dtype=torch.bool)
                m_po_idx = torch.empty(0, device=dev, dtype=torch.long)
                m_po_mp = m_po_idx
        else:
            multi_pids = torch.empty(0, device=dev, dtype=torch.long)
            is_multi_po = torch.zeros(u_p.numel(), device=dev, dtype=torch.bool)
            m_po_idx = multi_pids
            m_po_mp = multi_pids

        res = (
            u_p,
            u_o,
            q_to_po.contiguous(),
            is_multi_po,
            multi_pids,
            m_po_idx,
            m_po_mp,
            p_po_starts,
            p_po_deg,
        )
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
                grad_chunks.append(g_c)
            grad_ps = torch.cat(grad_chunks, dim=0) if len(grad_chunks) > 1 else grad_chunks[0]
            del grad_chunks
            flat = q_to_pair * num_ent + targets
            grad_ps = grad_ps.flatten().index_add(0, flat, neg_go).view_as(grad_ps)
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
        # so masked siblings have exact 0 gradient, then add exact target derivatives.
        abs_m_p = multi_pids[m_rel_p]
        mask_p_prob64 = (pair_scores[abs_m_p, m_o].to(torch.float64) - lse_all64[abs_m_p]).exp()
        mask_cancel = (-mp_row_w64[m_rel_p] * mask_p_prob64).to(pair_scores.dtype)

        pos_mq_grad = (-go_mq64 * (lse_neg64[mq_loc] - lse_denom_mq64).exp()).to(pair_scores.dtype)
        # Apply sparse corrections once, after the bounded FP64 row computation.
        flat = torch.cat((abs_m_p * num_ent + m_o, q_to_pair[mq_idx] * num_ent + targets[mq_idx],
                          q_to_pair * num_ent + targets))
        delta = torch.cat((mask_cancel, pos_mq_grad, (-go_single64).to(pair_scores.dtype)))
        grad_chunks = []
        for st in range(0, num_pairs, chunk_rows):
            ed = min(st + chunk_rows, num_pairs)
            rw = row_w64[st:ed].unsqueeze(-1)
            p_c = (pair_scores[st:ed].to(torch.float64) - lse_all64[st:ed].unsqueeze(-1)).exp()
            grad_chunks.append((rw * p_c).to(pair_scores.dtype))
        grad_ps = torch.cat(grad_chunks, dim=0) if len(grad_chunks) > 1 else grad_chunks[0]
        del grad_chunks
        grad_ps = grad_ps.flatten().index_add(0, flat, delta).view_as(grad_ps)
        return grad_ps, None, None, None, None, None, None, None


def mixture_tiles(iq, iw, ir, bank_i, norm_i, sq, sw, sr, bank_s, norm_s, n_rows, budget, dtype, raw=None):
    """Reduce all poles for a candidate tile. Tile sizes depend only on tensor shapes."""
    width = max(1, budget // max(len(iq) + len(sq), n_rows, 1))
    for start in range(0, bank_i.size(1), width):
        end = start + width
        li = (raw[0] if raw is not None else iq @ bank_i[:, start:end]) + (iw[:, None] - norm_i)
        peak = li.new_full((n_rows, li.size(1)), -torch.inf).scatter_reduce(
            0, ir[:, None].expand_as(li), li, reduce="amax", include_self=True
        )
        if len(sq):
            ls = (raw[1] if raw is not None else sq @ bank_s[:, start:end]) + (sw[:, None] - norm_s)
            peak = peak.scatter_reduce(0, sr[:, None].expand_as(ls), ls, reduce="amax", include_self=True)
        mass = peak.new_zeros(peak.shape).index_add(0, ir, (li - peak[ir]).exp())
        del li
        if len(sq):
            mass = mass.index_add(0, sr, (ls - peak[sr]).exp())
            del ls
        yield start, peak.to(dtype) + mass.to(dtype).log()


def eval_query_tiled_mixture(
    iq: torch.Tensor,
    iw: torch.Tensor,
    ir: torch.Tensor,
    bank_i: torch.Tensor,
    sq: torch.Tensor,
    sw: torch.Tensor,
    sr: torch.Tensor,
    bank_s: torch.Tensor,
    n_rows: int,
    pole_block: int,
    dtype: torch.dtype,
    pole_u_inv: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync bounded-VRAM vMF log-mixture evaluation over historical poles.

    When `pole_u_inv` is provided (`sq` has shape `[U_o, d]` over unique candidate entities `U_o <= |V|`),
    evaluates `norm_s` once on the `U_o` unique entity poles and aggregates all `N_s = len(pole_u_inv)` query-candidate
    poles per candidate column tile via an exact FP64-stabilized sparse-dense product `[Q, U_o] @ [U_o, W]`.
    """
    n_ind = int(iq.size(0))
    n_same = int(sq.size(0))
    v_num = int(bank_i.size(1))
    blk = max(1, int(pole_block))

    if pole_u_inv is not None and int(pole_u_inv.numel()) > 0 and n_same > 0:
        n_poles_tot = n_ind + int(pole_u_inv.numel())
        if max(n_poles_tot, n_rows) <= blk:
            raw_i = iq @ bank_i
            norm_i = torch.logsumexp(raw_i, dim=1, keepdim=True)
            raw_u = sq @ bank_s
            norm_s = torch.logsumexp(raw_u, dim=1, keepdim=True)
            parts = [
                tile
                for _, tile in mixture_tiles(
                    iq, iw, ir, bank_i, norm_i,
                    sq[pole_u_inv], sw, sr, bank_s, norm_s[pole_u_inv],
                    n_rows, blk * v_num, dtype, (raw_i, raw_u[pole_u_inv]),
                )
            ]
            out = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
            return out, norm_i, norm_s

        norm_i = (
            torch.cat([torch.logsumexp(p @ bank_i, dim=1, keepdim=True) for p in iq.split(blk)], dim=0)
            if n_ind > 0
            else iq.new_empty((0, 1))
        )
        norm_s = torch.cat([torch.logsumexp(p @ bank_s, dim=1, keepdim=True) for p in sq.split(blk)], dim=0)
        sw64 = sw.to(torch.float64)
        max_sw = sw64.new_full((n_rows,), -torch.inf).scatter_reduce(
            0, sr, sw64, reduce="amax", include_self=True
        )
        has_p = torch.isfinite(max_sw)
        safe_max_sw = torch.where(has_p, max_sw, torch.zeros_like(max_sw))
        w_sc = (sw64 - safe_max_sw[sr]).exp()
        with torch.sparse.check_sparse_tensor_invariants(False):
            s_fwd = torch.sparse_coo_tensor(
                torch.stack((sr, pole_u_inv), dim=0),
                w_sc,
                size=(n_rows, n_same),
                dtype=torch.float64,
                device=sq.device,
            ).coalesce()

        single_ind_row = (n_ind == n_rows) and (int(ir.numel()) == n_rows)
        tile_w = min(2048, max(256, (blk * v_num) // max(n_rows + n_same, 1)))
        parts = []
        for st in range(0, v_num, tile_w):
            ed = min(st + tile_w, v_num)
            w_cur = ed - st
            if single_ind_row:
                li_t64 = (iq @ bank_i[:, st:ed] + (iw[:, None] - norm_i)).to(torch.float64)
            elif n_ind > 0:
                li_raw64 = (iq @ bank_i[:, st:ed] + (iw[:, None] - norm_i)).to(torch.float64)
                pk_i = li_raw64.new_full((n_rows, w_cur), -torch.inf).scatter_reduce(
                    0, ir[:, None].expand_as(li_raw64), li_raw64, reduce="amax", include_self=True
                )
                ms_i = pk_i.new_zeros(pk_i.shape).index_add(0, ir, (li_raw64 - pk_i[ir]).exp())
                li_t64 = pk_i + ms_i.log()
            else:
                li_t64 = sw64.new_full((n_rows, w_cur), -torch.inf)

            ru_t64 = (sq @ bank_s[:, st:ed] - norm_s).to(torch.float64)
            c_v64 = ru_t64.amax(dim=0, keepdim=True)
            eu_t64 = (ru_t64 - c_v64).exp()
            h_t64 = torch.sparse.mm(s_fwd, eu_t64)
            pos_h = h_t64 > 0.0
            safe_h = torch.where(pos_h, h_t64, torch.ones_like(h_t64))
            log_h64 = torch.where(
                pos_h,
                safe_max_sw.unsqueeze(1) + c_v64 + safe_h.log(),
                torch.full_like(h_t64, -torch.inf),
            )
            parts.append(torch.logaddexp(li_t64, log_h64).to(dtype))
        out = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return out, norm_i, norm_s

    raw = None
    if max(n_ind + n_same, n_rows) <= blk:
        raw_i = iq @ bank_i
        norm_i = torch.logsumexp(raw_i, dim=1, keepdim=True)
        if n_same > 0:
            raw_s = sq @ bank_s
            norm_s = torch.logsumexp(raw_s, dim=1, keepdim=True)
        else:
            raw_s = iq.new_empty((0, v_num))
            norm_s = iq.new_empty((0, 1))
        raw = (raw_i, raw_s)
    else:
        norm_i = (
            torch.cat([torch.logsumexp(p @ bank_i, dim=1, keepdim=True) for p in iq.split(blk)], dim=0)
            if n_ind > 0
            else iq.new_empty((0, 1))
        )
        norm_s = (
            torch.cat([torch.logsumexp(p @ bank_s, dim=1, keepdim=True) for p in sq.split(blk)], dim=0)
            if n_same > 0
            else iq.new_empty((0, 1))
        )

    parts = [
        tile
        for _, tile in mixture_tiles(
            iq, iw, ir, bank_i, norm_i,
            sq, sw, sr, bank_s, norm_s,
            n_rows, blk * v_num, dtype, raw,
        )
    ]
    out = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
    return out, norm_i, norm_s


class _SparseTargetMultiPoleNLLFn(torch.autograd.Function):
    """Exact per-query Filtered Categorical NLL over the Multi-Pole vMF Mixture without `[Q, |V|]` materialization.

    Evaluates exact per-pole log-partitions `lse_i` and `lse_s` in uniform BLAS blocks and evaluates mixture
    log-probabilities `log P(o | p)` and responsibilities exclusively at the active true target pairs `(u_p, u_o)`,
    matching `_PairMaskedNLLMultiFn(_UnifiedMultiPoleMixtureFn(...))` to machine precision (`< 1e-13` FP64).
    """

    @staticmethod
    def _eval_fallback_lse64(
        fb_pids: torch.Tensor,
        fb_mask_rows: torch.Tensor,
        fb_mask_cols: torch.Tensor,
        q_n: int,
        ind_q: torch.Tensor,
        ind_lw: torch.Tensor,
        lse_i: torch.Tensor,
        same_q: torch.Tensor,
        same_lw: torch.Tensor,
        same_rows: torch.Tensor,
        lse_s: torch.Tensor,
        query_aux: Optional[torch.Tensor],
        cand_aux: Optional[torch.Tensor],
        ent_scaled: torch.Tensor,
        comb_t: torch.Tensor,
        ent_t: torch.Tensor,
        blk_poles: int,
        pole_u_inv: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bounded-memory fallback returning `(lse_masked_fb64, lse_all_fb64)` of shape `[n_fb]` without `[n_fb, |V|]` saves."""
        n_fb = int(fb_pids.numel())
        v_num = int(ent_scaled.size(0))
        has_aux = (query_aux is not None) and (cand_aux is not None)
        if same_rows.numel() > 0:
            p_map = torch.full((q_n,), -1, device=fb_pids.device, dtype=torch.long).index_copy(
                0, fb_pids, torch.arange(n_fb, device=fb_pids.device, dtype=torch.long)
            )
            ms = p_map[same_rows]
            ks_all = torch.where(ms >= 0)[0]
            ms_all = ms[ks_all]
        else:
            ks_all = ms_all = same_rows

        qf = ind_q[fb_pids]
        if has_aux:
            qf = torch.cat((qf, query_aux[fb_pids]), dim=-1)
        rows = torch.arange(n_fb, device=fb_pids.device)
        if pole_u_inv is not None and ks_all.numel() > 0:
            u_ks = pole_u_inv[ks_all]
            sq_fb = same_q[u_ks]
            lse_s_fb = lse_s[u_ks]
        elif pole_u_inv is not None:
            sq_fb = same_q[:0]
            lse_s_fb = lse_s[:0]
        else:
            sq_fb = same_q[ks_all]
            lse_s_fb = lse_s[ks_all]
        lse_fb64 = lse_all_fb64 = qf.new_full((n_fb,), -torch.inf, dtype=torch.float64)
        for start, logp in mixture_tiles(
            qf, ind_lw[fb_pids], rows, comb_t, lse_i[fb_pids],
            sq_fb, same_lw[ks_all], ms_all, ent_t, lse_s_fb,
            n_fb, min(4_194_304, blk_poles * v_num), torch.float64,
        ):
            width = logp.size(1)
            local = fb_mask_cols - start
            # Ignore masks belonging to other tiles by routing them to a sentinel.
            flat = torch.where((local >= 0) & (local < width), fb_mask_rows * width + local, logp.numel())
            padded = torch.cat((logp.flatten(), logp.new_empty(1)))
            masked = padded.index_fill(0, flat, -torch.inf)[:-1].view_as(logp)
            lse_fb64 = torch.logaddexp(lse_fb64, torch.logsumexp(masked, dim=1))
            lse_all_fb64 = torch.logaddexp(lse_all_fb64, torch.logsumexp(logp, dim=1))
        return lse_fb64, lse_all_fb64

    @staticmethod
    def forward(
        ctx,
        ind_q: torch.Tensor,
        ind_lw: torch.Tensor,
        same_q: torch.Tensor,
        same_lw: torch.Tensor,
        same_rows: torch.Tensor,
        query_aux: Optional[torch.Tensor],
        cand_aux: Optional[torch.Tensor],
        ent_scaled: torch.Tensor,
        u_p: torch.Tensor,
        u_o: torch.Tensor,
        q_to_po: torch.Tensor,
        is_multi_po: torch.Tensor,
        multi_pids: torch.Tensor,
        m_po_idx: torch.Tensor,
        m_po_mp: torch.Tensor,
        p_po_starts: torch.Tensor,
        p_po_deg: torch.Tensor,
        pole_u_inv: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n_q = int(q_to_po.numel())
        q_n = int(ind_q.size(0))
        has_u_inv = pole_u_inv is not None
        n_u_sq = int(same_q.size(0))
        n_s = int(pole_u_inv.numel()) if has_u_inv else n_u_sq
        v_num = int(ent_scaled.size(0))
        has_aux = (query_aux is not None) and (cand_aux is not None)
        if n_q == 0 or q_n == 0:
            ctx.empty = True
            ctx.has_aux = has_aux
            ctx.has_u_inv = has_u_inv
            ctx.shapes = (
                ind_q.shape,
                ind_lw.shape,
                same_q.shape,
                same_lw.shape,
                query_aux.shape if has_aux else None,
                cand_aux.shape if has_aux else None,
                ent_scaled.shape,
            )
            ctx.dtype = ent_scaled.dtype
            ctx.device = ent_scaled.device
            return ent_scaled.new_empty(0)

        blk = max(256, min(4096, 16_777_216 // max(v_num, 1)))

        comb_bank = torch.cat((ent_scaled, cand_aux), dim=-1) if has_aux else ent_scaled
        comb_t = comb_bank.T.contiguous()
        qf_all = torch.cat((ind_q, query_aux), dim=-1) if has_aux else ind_q
        lse_i_parts = []
        for st in range(0, q_n, blk):
            ed = min(st + blk, q_n)
            lse_i_parts.append(torch.logsumexp(qf_all[st:ed] @ comb_t, dim=-1, keepdim=True))
        lse_i = torch.cat(lse_i_parts, dim=0) if len(lse_i_parts) > 1 else lse_i_parts[0]

        ent_t = ent_scaled.T.contiguous()
        if n_u_sq > 0:
            lse_s_parts = []
            for st in range(0, n_u_sq, blk):
                ed = min(st + blk, n_u_sq)
                lse_s_parts.append(torch.logsumexp(same_q[st:ed] @ ent_t, dim=-1, keepdim=True))
            lse_s = torch.cat(lse_s_parts, dim=0) if len(lse_s_parts) > 1 else lse_s_parts[0]
        else:
            lse_s = ent_scaled.new_empty((0, 1))

        base_dot = (ind_q[u_p] * ent_scaled[u_o]).sum(dim=-1)
        if has_aux:
            base_dot = base_dot + (query_aux[u_p] * cand_aux[u_o]).sum(dim=-1)
        t_base64 = (
            ind_lw[u_p].to(torch.float64)
            + base_dot.to(torch.float64)
            - lse_i[u_p, 0].to(torch.float64)
        )

        if n_s > 0 and n_u_sq > 0:
            if int(u_p.numel()) == q_n:
                m_idx = torch.arange(n_s, device=same_rows.device, dtype=torch.long)
                po_hit = same_rows
            else:
                deg_m = p_po_deg[same_rows]
                m_idx = torch.repeat_interleave(
                    torch.arange(n_s, device=same_rows.device, dtype=torch.long), deg_m
                )
                off_m = torch.arange(m_idx.numel(), device=same_rows.device, dtype=torch.long) - (
                    deg_m.cumsum(0) - deg_m
                )[m_idx]
                po_hit = p_po_starts[same_rows[m_idx]] + off_m

            if m_idx.numel() > 0:
                o_for_m = u_o[po_hit]
                sq_idx = pole_u_inv[m_idx] if has_u_inv else m_idx
                s_dot = (same_q[sq_idx] * ent_scaled[o_for_m]).sum(dim=-1)
                t_pole64 = (
                    same_lw[m_idx].to(torch.float64)
                    + s_dot.to(torch.float64)
                    - lse_s[sq_idx, 0].to(torch.float64)
                )
                max_po64 = t_base64.scatter_reduce(0, po_hit, t_pole64, reduce="amax", include_self=True)
                sum_po64 = (t_base64 - max_po64).exp().index_add(
                    0, po_hit, (t_pole64 - max_po64[po_hit]).exp()
                )
                log_p_po64 = max_po64 + sum_po64.clamp_min(1e-300).log()
            else:
                t_pole64 = t_base64.new_empty(0)
                log_p_po64 = t_base64
        else:
            m_idx = u_p.new_empty(0)
            po_hit = m_idx
            t_pole64 = t_base64.new_empty(0)
            log_p_po64 = t_base64

        nll_po64 = -log_p_po64
        n_mp = int(multi_pids.numel())
        fb_loc = u_p.new_empty(0)
        lse_all_fb64 = t_base64.new_empty(0)
        lse_neg64 = t_base64.new_empty(0)
        lse_denom_mpo64 = t_base64.new_empty(0)
        multi_finite = is_multi_po.new_empty(0)

        if n_mp > 0 and m_po_idx.numel() > 0:
            p_mpo64 = log_p_po64[m_po_idx].exp()
            sum_mask64 = p_mpo64.new_zeros(n_mp).index_add(0, m_po_mp, p_mpo64)
            rem_ratio64 = 1.0 - sum_mask64
            lse_neg64 = rem_ratio64.clamp_min(1e-300).log()

            tol = 1e-11 if ent_scaled.dtype == torch.float64 else 1e-4
            fb_loc = torch.where(rem_ratio64 <= tol)[0]
            if fb_loc.numel() > 0:
                fb_pids = multi_pids[fb_loc]
                mp_to_fb = torch.full((n_mp,), -1, device=u_p.device, dtype=torch.long).index_copy(
                    0, fb_loc, torch.arange(fb_loc.numel(), device=u_p.device, dtype=torch.long)
                )
                rel_fb = mp_to_fb[m_po_mp]
                keep_fb = rel_fb >= 0
                lse_fb64, lse_all_fb64 = _SparseTargetMultiPoleNLLFn._eval_fallback_lse64(
                    fb_pids,
                    rel_fb[keep_fb],
                    u_o[m_po_idx[keep_fb]],
                    q_n,
                    ind_q,
                    ind_lw,
                    lse_i,
                    same_q,
                    same_lw,
                    same_rows,
                    lse_s,
                    query_aux,
                    cand_aux,
                    ent_scaled,
                    comb_t,
                    ent_t,
                    blk,
                    pole_u_inv,
                )
                lse_neg64 = lse_neg64.index_copy(0, fb_loc, lse_fb64)

            pos_mpo64 = log_p_po64[m_po_idx]
            lse_mpo64 = lse_neg64[m_po_mp]
            multi_finite = torch.isfinite(lse_mpo64)
            lse_denom_mpo64 = torch.logaddexp(pos_mpo64, lse_mpo64)
            multi_nll64 = torch.where(
                multi_finite,
                lse_denom_mpo64 - pos_mpo64,
                pos_mpo64.new_zeros(pos_mpo64.shape),
            )
            nll_po64 = nll_po64.index_copy(0, m_po_idx, multi_nll64)

        per_query = nll_po64[q_to_po].to(ent_scaled.dtype)

        empty = ent_scaled.new_empty(0)
        empty_i = u_p.new_empty(0)
        ctx.empty = False
        ctx.has_aux = has_aux
        ctx.has_u_inv = has_u_inv
        ctx.blk = blk
        ctx.save_for_backward(
            ind_q, ind_lw, lse_i,
            same_q, same_lw, same_rows, lse_s,
            pole_u_inv if has_u_inv else empty_i,
            query_aux if has_aux else empty,
            cand_aux if has_aux else empty,
            ent_scaled,
            u_p, u_o, q_to_po, is_multi_po, multi_pids, m_po_idx, m_po_mp,
            m_idx, po_hit, t_base64, t_pole64, log_p_po64,
            lse_neg64, lse_denom_mpo64, multi_finite, fb_loc, lse_all_fb64,
        )
        return per_query

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.empty:
            s_iq, s_ilw, s_sq, s_slw, s_qa, s_ca, s_ent = ctx.shapes
            dt, dev = ctx.dtype, ctx.device
            return (
                torch.zeros(s_iq, dtype=dt, device=dev),
                torch.zeros(s_ilw, dtype=dt, device=dev),
                torch.zeros(s_sq, dtype=dt, device=dev),
                torch.zeros(s_slw, dtype=dt, device=dev),
                None,
                torch.zeros(s_qa, dtype=dt, device=dev) if ctx.has_aux else None,
                torch.zeros(s_ca, dtype=dt, device=dev) if ctx.has_aux else None,
                torch.zeros(s_ent, dtype=dt, device=dev),
                None, None, None, None, None, None, None, None, None, None,
            )

        (
            ind_q, ind_lw, lse_i,
            same_q, same_lw, same_rows, lse_s,
            pole_u_inv,
            query_aux, cand_aux, ent_scaled,
            u_p, u_o, q_to_po, is_multi_po, multi_pids, m_po_idx, m_po_mp,
            m_idx, po_hit, t_base64, t_pole64, log_p_po64,
            lse_neg64, lse_denom_mpo64, multi_finite, fb_loc, lse_all_fb64,
        ) = ctx.saved_tensors
        has_aux = ctx.has_aux
        has_u_inv = ctx.has_u_inv
        blk = ctx.blk
        q_n = int(ind_q.size(0))
        n_u_sq = int(same_q.size(0))
        n_s = int(pole_u_inv.numel()) if has_u_inv else n_u_sq
        d = int(ent_scaled.size(1))
        n_po = int(u_p.numel())
        n_mp = int(multi_pids.numel())
        dt = ent_scaled.dtype

        go64 = grad_out.to(torch.float64)
        go_po64 = go64.new_zeros(n_po).index_add(0, q_to_po, go64)
        g_logp_po64 = torch.where(is_multi_po, torch.zeros_like(go_po64), -go_po64)

        if n_mp > 0 and m_po_idx.numel() > 0:
            go_mpo64 = torch.where(multi_finite, go_po64[m_po_idx], torch.zeros_like(lse_denom_mpo64))
            if fb_loc.numel() == 0:
                scale_mpo64 = go_mpo64 * (-lse_denom_mpo64).exp()
                mp_scale64 = scale_mpo64.new_zeros(n_mp).index_add(0, m_po_mp, scale_mpo64)
                p_mpo64 = log_p_po64[m_po_idx].exp()
                g_mpo64 = (-go_mpo64 * (lse_neg64[m_po_mp] - lse_denom_mpo64).exp()) - (
                    p_mpo64 * mp_scale64[m_po_mp]
                )
                g_logp_po64 = g_logp_po64.index_copy(0, m_po_idx, g_mpo64)
            else:
                is_fb_mp = torch.zeros(n_mp, dtype=torch.bool, device=u_p.device).index_fill(0, fb_loc, True)
                is_fb_mpo = is_fb_mp[m_po_mp]
                go_reg64 = torch.where(~is_fb_mpo, go_mpo64, torch.zeros_like(go_mpo64))
                scale_reg64 = go_reg64 * (-lse_denom_mpo64).exp()
                mp_scale_reg64 = scale_reg64.new_zeros(n_mp).index_add(0, m_po_mp, scale_reg64)
                p_mpo64 = log_p_po64[m_po_idx].exp()
                g_reg64 = (-go_reg64 * (lse_neg64[m_po_mp] - lse_denom_mpo64).exp()) - (
                    p_mpo64 * mp_scale_reg64[m_po_mp]
                )

                go_fb64 = torch.where(is_fb_mpo, go_mpo64, torch.zeros_like(go_mpo64))
                mp_to_fb = torch.full((n_mp,), -1, device=u_p.device, dtype=torch.long).index_copy(
                    0, fb_loc, torch.arange(fb_loc.numel(), device=u_p.device, dtype=torch.long)
                )
                fb_idx_mpo = mp_to_fb[m_po_mp.clamp_min(0)]
                lse_row_for_fb = lse_all_fb64[fb_idx_mpo.clamp_min(0)]
                scale_fb_corr64 = go_fb64 * (lse_row_for_fb - lse_denom_mpo64).exp()
                mp_scale_fb64 = scale_fb_corr64.new_zeros(n_mp).index_add(0, m_po_mp, scale_fb_corr64)
                p_mpo_fb64 = (
                    log_p_po64[m_po_idx]
                    - torch.where(is_fb_mpo, lse_row_for_fb, torch.zeros_like(lse_row_for_fb))
                ).exp()
                g_fb64 = (-go_fb64 * (lse_neg64[m_po_mp] - lse_denom_mpo64).exp()) - (
                    p_mpo_fb64 * mp_scale_fb64[m_po_mp]
                )
                mp_scale64 = mp_scale_reg64 + mp_scale_fb64
                g_logp_po64 = g_logp_po64.index_copy(0, m_po_idx, g_reg64 + g_fb64)
        else:
            mp_scale64 = go64.new_empty(0)

        go_single_po64 = torch.where(is_multi_po, torch.zeros_like(go_po64), go_po64)
        c_pair64 = go_single_po64.new_zeros(q_n).index_add(0, u_p, go_single_po64)
        if n_mp > 0 and mp_scale64.numel() > 0:
            c_pair64 = c_pair64.index_add(0, multi_pids, mp_scale64)

        w_base_po64 = g_logp_po64 * (t_base64 - log_p_po64).exp()
        W_base64 = w_base_po64.new_zeros(q_n).index_add(0, u_p, w_base_po64)
        grad_ind_lw = (W_base64 + c_pair64 * ind_lw.to(torch.float64).exp()).to(dt)
        w_base_po = w_base_po64.to(dt)
        W_base = W_base64.to(dt)

        if n_s > 0 and m_idx.numel() > 0:
            w_pole_ma64 = g_logp_po64[po_hit] * (t_pole64 - log_p_po64[po_hit]).exp()
            W_pole64 = w_pole_ma64.new_zeros(n_s).index_add(0, m_idx, w_pole_ma64)
        else:
            w_pole_ma64 = t_pole64.new_empty(0)
            W_pole64 = go64.new_zeros(n_s)
        if n_s > 0:
            grad_same_lw = (W_pole64 + c_pair64[same_rows] * same_lw.to(torch.float64).exp()).to(dt)
        else:
            grad_same_lw = same_lw.new_zeros(same_lw.shape)
        w_pole_ma = w_pole_ma64.to(dt)
        W_u = W_pole64.new_zeros(n_u_sq).index_add(0, pole_u_inv, W_pole64).to(dt) if (has_u_inv and n_u_sq > 0) else W_pole64.to(dt)

        ent_uo = ent_scaled[u_o]
        wb_col = w_base_po.unsqueeze(-1)
        grad_ind_q = ind_q.new_zeros(ind_q.shape).index_add(0, u_p, wb_col * ent_uo)
        grad_ent = ent_scaled.new_zeros(ent_scaled.shape).index_add(0, u_o, wb_col * ind_q[u_p])

        if has_aux:
            ca_uo = cand_aux[u_o]
            grad_q_aux = query_aux.new_zeros(query_aux.shape).index_add(0, u_p, wb_col * ca_uo)
            grad_cand_aux = cand_aux.new_zeros(cand_aux.shape).index_add(0, u_o, wb_col * query_aux[u_p])
        else:
            grad_q_aux = None
            grad_cand_aux = None

        if n_s > 0 and n_u_sq > 0 and m_idx.numel() > 0:
            o_for_m = u_o[po_hit]
            sq_idx = pole_u_inv[m_idx] if has_u_inv else m_idx
            wp_col = w_pole_ma.unsqueeze(-1)
            grad_same_q = same_q.new_zeros(same_q.shape).index_add(0, sq_idx, wp_col * ent_scaled[o_for_m])
            grad_ent = grad_ent.index_add(0, o_for_m, wp_col * same_q[sq_idx])
        else:
            grad_same_q = same_q.new_zeros(same_q.shape)

        comb_bank = torch.cat((ent_scaled, cand_aux), dim=-1) if has_aux else ent_scaled
        comb_t = comb_bank.T.contiguous()
        qf_all = torch.cat((ind_q, query_aux), dim=-1) if has_aux else ind_q
        grad_comb_neg = comb_bank.new_zeros(comb_bank.shape)
        if q_n > 0:
            neg_qf_parts = []
            for st in range(0, q_n, blk):
                ed = min(st + blk, q_n)
                qf_c = qf_all[st:ed]
                wb_c = W_base[st:ed].unsqueeze(-1)
                pm_i = ((qf_c @ comb_t) - lse_i[st:ed]).exp()
                neg_qf_parts.append((-wb_c) * (pm_i @ comb_bank))
                grad_comb_neg = grad_comb_neg - (pm_i.T @ (wb_c * qf_c))
            neg_qf = torch.cat(neg_qf_parts, dim=0) if len(neg_qf_parts) > 1 else neg_qf_parts[0]
            if has_aux:
                grad_ind_q = grad_ind_q + neg_qf[:, :d]
                grad_q_aux = grad_q_aux + neg_qf[:, d:]
                grad_ent = grad_ent + grad_comb_neg[:, :d]
                grad_cand_aux = grad_cand_aux + grad_comb_neg[:, d:]
            else:
                grad_ind_q = grad_ind_q + neg_qf
                grad_ent = grad_ent + grad_comb_neg

        if n_u_sq > 0:
            ent_t = ent_scaled.T.contiguous()
            neg_sq_parts = []
            for st in range(0, n_u_sq, blk):
                ed = min(st + blk, n_u_sq)
                sq_c = same_q[st:ed]
                wp_c = W_u[st:ed].unsqueeze(-1)
                pm_s = ((sq_c @ ent_t) - lse_s[st:ed]).exp()
                neg_sq_parts.append((-wp_c) * (pm_s @ ent_scaled))
                grad_ent = grad_ent - (pm_s.T @ (wp_c * sq_c))
            neg_sq = torch.cat(neg_sq_parts, dim=0) if len(neg_sq_parts) > 1 else neg_sq_parts[0]
            grad_same_q = grad_same_q + neg_sq

        return (
            grad_ind_q,
            grad_ind_lw,
            grad_same_q,
            grad_same_lw,
            None,
            grad_q_aux,
            grad_cand_aux,
            grad_ent,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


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
        if ent_score is None and "sparse_per_query_nll" in aux:
            per_query = aux["sparse_per_query_nll"]
        elif ent_score is None:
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
