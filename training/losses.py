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
        if all_rows.numel() > 0:
            r_perm = torch.argsort(all_rows)
            s_rows = all_rows[r_perm]
            s_cols = all_cols[r_perm]
            s_delta = all_delta[r_perm]
            bounds = torch.arange(0, num_pairs + chunk_rows, chunk_rows, device=s_rows.device, dtype=s_rows.dtype)
            cut_offs = torch.searchsorted(s_rows, bounds).cpu().tolist()
        else:
            s_rows = all_rows
            s_cols = all_cols
            s_delta = all_delta
            cut_offs = [0] * ((num_pairs + chunk_rows - 1) // chunk_rows + 1)

        grad_chunks = []
        for c_i, st in enumerate(range(0, num_pairs, chunk_rows)):
            ed = min(st + chunk_rows, num_pairs)
            rw = row_w64[st:ed].unsqueeze(-1)
            p_c = (pair_scores[st:ed].to(torch.float64) - lse_all64[st:ed].unsqueeze(-1)).exp()
            g_c = (rw * p_c).to(pair_scores.dtype)
            h_st, h_ed = cut_offs[c_i], cut_offs[c_i + 1]
            if h_ed > h_st:
                flat_c = (s_rows[h_st:h_ed] - st) * num_ent + s_cols[h_st:h_ed]
                g_c = g_c.flatten().index_add(0, flat_c, s_delta[h_st:h_ed]).view_as(g_c)
            grad_chunks.append(g_c)
        grad_ps = torch.cat(grad_chunks, dim=0) if len(grad_chunks) > 1 else grad_chunks[0]
        return grad_ps, None, None, None, None, None, None, None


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
        k_ind: int,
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
        include_same: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bounded-memory fallback returning `(lse_masked_fb64, lse_all_fb64)` of shape `[n_fb]` without `[n_fb, |V|]` saves."""
        n_fb = int(fb_pids.numel())
        v_num = int(ent_scaled.size(0))
        has_aux = (query_aux is not None) and (cand_aux is not None)
        use_f64 = ent_scaled.dtype == torch.float64
        floor = 1e-300 if use_f64 else 1e-37
        max_fb_rows = max(8, min(128, 4_194_304 // max(v_num * max(k_ind, 1), 1)))
        d_ent = int(ind_q.size(-1))
        d_aux = int(query_aux.size(-1)) if has_aux else 0
        iq_3d = ind_q.view(q_n, k_ind, d_ent)
        ilw_2d = ind_lw.view(q_n, k_ind)
        lse_i_3d = lse_i.view(q_n, k_ind, 1)
        qa_per_q = has_aux and (int(query_aux.size(0)) == q_n)
        aux_t = cand_aux.T.contiguous() if (has_aux and qa_per_q and k_ind > 1) else None
        qa_3d = (
            None
            if qa_per_q
            else (query_aux.view(q_n, k_ind, d_aux) if has_aux else None)
        )

        if include_same and same_rows.numel() > 0:
            p_map = torch.full((q_n,), -1, device=fb_pids.device, dtype=torch.long).index_copy(
                0, fb_pids, torch.arange(n_fb, device=fb_pids.device, dtype=torch.long)
            )
            ms = p_map[same_rows]
            ks_all = torch.where(ms >= 0)[0]
            ms_all = ms[ks_all]
            s_cnt_fb = group_counts(ms_all, n_fb).cpu().tolist() if ks_all.numel() > 0 else [0] * n_fb
        else:
            ks_all = same_rows.new_empty(0)
            ms_all = ks_all
            s_cnt_fb = [0] * n_fb

        if fb_mask_rows.numel() > 0:
            m_perm = torch.argsort(fb_mask_rows)
            m_rows_s = fb_mask_rows[m_perm]
            m_cols_s = fb_mask_cols[m_perm]
        else:
            m_rows_s = fb_mask_rows
            m_cols_s = fb_mask_cols

        cuts: list[tuple[int, int, int, int]] = []
        r_st = 0
        s_st = 0
        acc_p = 0
        acc_s = 0
        for r_i, sc in enumerate(s_cnt_fb):
            p_i = k_ind + sc
            if r_i > r_st and ((acc_p + p_i > blk_poles) or (r_i - r_st >= max_fb_rows)):
                cuts.append((r_st, r_i, s_st, s_st + acc_s))
                r_st = r_i
                s_st = s_st + acc_s
                acc_p = p_i
                acc_s = sc
            else:
                acc_p = acc_p + p_i
                acc_s = acc_s + sc
        if n_fb > r_st:
            cuts.append((r_st, n_fb, s_st, s_st + acc_s))

        if m_rows_s.numel() > 0:
            b_tens = torch.tensor(
                [cuts[0][0], *[c[1] for c in cuts]], device=m_rows_s.device, dtype=m_rows_s.dtype
            )
            m_offs = torch.searchsorted(m_rows_s, b_tens).cpu().tolist()
        else:
            m_offs = [0] * (len(cuts) + 1)

        lse_mask_parts = []
        lse_all_parts = []
        for c_idx, (f_st, f_ed, k_st, k_ed) in enumerate(cuts):
            sub_pids = fb_pids[f_st:f_ed]
            c_rows = int(sub_pids.numel())
            iq_s = iq_3d[sub_pids].reshape(c_rows * k_ind, d_ent)
            if has_aux and qa_per_q and k_ind > 1:
                aux_sub = query_aux[sub_pids] @ aux_t
                ti_3d = (
                    (iq_s @ ent_t).view(c_rows, k_ind, v_num)
                    + aux_sub.unsqueeze(1)
                    + (ilw_2d[sub_pids].unsqueeze(-1) - lse_i_3d[sub_pids])
                )
            else:
                if has_aux:
                    qa_sub = query_aux[sub_pids] if qa_per_q else qa_3d[sub_pids].reshape(c_rows * k_ind, d_aux)
                    qf_sub = torch.cat((iq_s, qa_sub), dim=-1)
                else:
                    qf_sub = iq_s
                ti_3d = (
                    (qf_sub @ comb_t).view(c_rows, k_ind, v_num)
                    + (ilw_2d[sub_pids].unsqueeze(-1) - lse_i_3d[sub_pids])
                )
            if k_ind == 1:
                rm = ti_3d.squeeze(1)
                se_i = torch.ones_like(rm)
            else:
                rm = ti_3d.amax(dim=1)
                se_i = (ti_3d - rm.unsqueeze(1)).exp().sum(dim=1)

            if k_ed > k_st:
                ks_c = ks_all[k_st:k_ed]
                ms_c = ms_all[k_st:k_ed] - f_st
                ts_c = (same_q[ks_c] @ ent_t) + (same_lw[ks_c].unsqueeze(-1) - lse_s[ks_c])
                rm2 = rm.scatter_reduce(
                    0, ms_c[:, None].expand(ts_c.size(0), v_num), ts_c, reduce="amax", include_self=True
                )
                se = (se_i * (rm - rm2).exp()).index_add(0, ms_c, (ts_c - rm2[ms_c]).exp())
                row_logp64 = rm2.to(torch.float64) + se.to(torch.float64).clamp_min(floor).log()
            else:
                row_logp64 = rm.to(torch.float64) + se_i.to(torch.float64).clamp_min(floor).log()

            lse_all_parts.append(torch.logsumexp(row_logp64, dim=-1))
            m_lo, m_hi = m_offs[c_idx], m_offs[c_idx + 1]
            if m_hi > m_lo:
                masked_c64 = TrueAnswerMasker.exclude(
                    row_logp64, m_rows_s[m_lo:m_hi] - f_st, m_cols_s[m_lo:m_hi]
                )
                lse_mask_parts.append(torch.logsumexp(masked_c64, dim=-1))
            else:
                lse_mask_parts.append(lse_all_parts[-1])

        lse_fb64 = torch.cat(lse_mask_parts, dim=0) if len(lse_mask_parts) > 1 else lse_mask_parts[0]
        lse_all_fb64 = torch.cat(lse_all_parts, dim=0) if len(lse_all_parts) > 1 else lse_all_parts[0]
        return lse_fb64, lse_all_fb64

    @staticmethod
    def _masked_nll_from_logp64(
        log_p_po64: torch.Tensor,
        n_mp: int,
        multi_pids: torch.Tensor,
        m_po_idx: torch.Tensor,
        m_po_mp: torch.Tensor,
        u_o: torch.Tensor,
        q_n: int,
        k_ind: int,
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
        blk: int,
        include_same: bool,
    ):
        nll_po64 = -log_p_po64
        fb_loc = u_o.new_empty(0)
        lse_all_fb64 = log_p_po64.new_empty(0)
        lse_neg64 = log_p_po64.new_empty(0)
        lse_denom_mpo64 = log_p_po64.new_empty(0)
        multi_finite = torch.empty(0, dtype=torch.bool, device=u_o.device)

        if n_mp > 0 and m_po_idx.numel() > 0:
            p_mpo64 = log_p_po64[m_po_idx].exp()
            sum_mask64 = p_mpo64.new_zeros(n_mp).index_add(0, m_po_mp, p_mpo64)
            rem_ratio64 = 1.0 - sum_mask64
            lse_neg64 = rem_ratio64.clamp_min(1e-300).log()

            tol = 1e-11 if ent_scaled.dtype == torch.float64 else 1e-4
            fb_loc = torch.where(rem_ratio64 <= tol)[0]
            if fb_loc.numel() > 0:
                fb_pids = multi_pids[fb_loc]
                mp_to_fb = torch.full((n_mp,), -1, device=u_o.device, dtype=torch.long).index_copy(
                    0, fb_loc, torch.arange(fb_loc.numel(), device=u_o.device, dtype=torch.long)
                )
                rel_fb = mp_to_fb[m_po_mp]
                keep_fb = rel_fb >= 0
                lse_fb64, lse_all_fb64 = _SparseTargetMultiPoleNLLFn._eval_fallback_lse64(
                    fb_pids,
                    rel_fb[keep_fb],
                    u_o[m_po_idx[keep_fb]],
                    q_n,
                    k_ind,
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
                    include_same=include_same,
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
        return nll_po64, lse_neg64, lse_denom_mpo64, multi_finite, fb_loc, lse_all_fb64

    @staticmethod
    def _logp_grads64(
        go_po64: torch.Tensor,
        is_multi_po: torch.Tensor,
        q_n: int,
        u_p: torch.Tensor,
        n_mp: int,
        multi_pids: torch.Tensor,
        m_po_idx: torch.Tensor,
        m_po_mp: torch.Tensor,
        log_p_po64: torch.Tensor,
        lse_neg64: torch.Tensor,
        lse_denom_mpo64: torch.Tensor,
        multi_finite: torch.Tensor,
        fb_loc: torch.Tensor,
        lse_all_fb64: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
            mp_scale64 = go_po64.new_empty(0)

        go_single_po64 = torch.where(is_multi_po, torch.zeros_like(go_po64), go_po64)
        c_pair64 = go_single_po64.new_zeros(q_n).index_add(0, u_p, go_single_po64)
        if n_mp > 0 and mp_scale64.numel() > 0:
            c_pair64 = c_pair64.index_add(0, multi_pids, mp_scale64)
        return g_logp_po64, c_pair64

    @staticmethod
    def forward(
        ctx,
        ind_q: torch.Tensor,
        ind_lw: torch.Tensor,
        ind_prior_lw: torch.Tensor,
        q_n_in: int,
        return_prior_nll: bool,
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
    ):
        n_q = int(q_to_po.numel())
        q_n = int(q_n_in)
        n_i = int(ind_q.size(0))
        n_s = int(same_q.size(0))
        v_num = int(ent_scaled.size(0))
        has_aux = (query_aux is not None) and (cand_aux is not None)
        want_prior = bool(return_prior_nll)
        if n_q == 0 or q_n == 0 or n_i == 0:
            ctx.empty = True
            ctx.has_aux = has_aux
            ctx.want_prior = want_prior
            ctx.shapes = (
                ind_q.shape,
                ind_lw.shape,
                ind_prior_lw.shape,
                same_q.shape,
                same_lw.shape,
                query_aux.shape if has_aux else None,
                cand_aux.shape if has_aux else None,
                ent_scaled.shape,
            )
            ctx.dtype = ent_scaled.dtype
            ctx.device = ent_scaled.device
            e_out = ent_scaled.new_empty(0)
            return (e_out, e_out) if want_prior else e_out

        k_ind = n_i // q_n
        blk = max(256, min(4096, 16_777_216 // max(v_num, 1)))
        n_po = int(u_p.numel())
        d_ent = int(ent_scaled.size(1))
        d_aux = int(cand_aux.size(1)) if has_aux else 0
        qa_per_q = has_aux and (int(query_aux.size(0)) == q_n)

        ent_t = ent_scaled.T.contiguous()
        comb_bank = (
            torch.cat((ent_scaled, cand_aux), dim=-1)
            if (has_aux and not (qa_per_q and k_ind > 1))
            else ent_scaled
        )
        comb_t = comb_bank.T.contiguous() if (has_aux and not (qa_per_q and k_ind > 1)) else ent_t

        if qa_per_q and k_ind > 1:
            aux_t = cand_aux.T.contiguous()
            q_blk = max(32, blk // k_ind)
            iq_3d_fwd = ind_q.view(q_n, k_ind, d_ent)
            lse_i_parts = []
            for q_st in range(0, q_n, q_blk):
                q_ed = min(q_st + q_blk, q_n)
                q_c = q_ed - q_st
                aux_c = query_aux[q_st:q_ed] @ aux_t
                pt_c = (iq_3d_fwd[q_st:q_ed].reshape(q_c * k_ind, d_ent) @ ent_t).view(q_c, k_ind, v_num)
                lse_i_parts.append(torch.logsumexp(pt_c + aux_c.unsqueeze(1), dim=-1).reshape(q_c * k_ind, 1))
            lse_i = torch.cat(lse_i_parts, dim=0) if len(lse_i_parts) > 1 else lse_i_parts[0]
        else:
            qf_all = torch.cat((ind_q, query_aux), dim=-1) if has_aux else ind_q
            lse_i_parts = []
            for st in range(0, n_i, blk):
                ed = min(st + blk, n_i)
                lse_i_parts.append(torch.logsumexp(qf_all[st:ed] @ comb_t, dim=-1, keepdim=True))
            lse_i = torch.cat(lse_i_parts, dim=0) if len(lse_i_parts) > 1 else lse_i_parts[0]

        if n_s > 0:
            lse_s_parts = []
            for st in range(0, n_s, blk):
                ed = min(st + blk, n_s)
                lse_s_parts.append(torch.logsumexp(same_q[st:ed] @ ent_t, dim=-1, keepdim=True))
            lse_s = torch.cat(lse_s_parts, dim=0) if len(lse_s_parts) > 1 else lse_s_parts[0]
        else:
            lse_s = ent_scaled.new_empty((0, 1))

        iq_3d = ind_q.view(q_n, k_ind, d_ent)
        lse_i_2d = lse_i[:, 0].view(q_n, k_ind).to(torch.float64)
        ilw_2d = ind_lw.view(q_n, k_ind).to(torch.float64)
        iplw_2d = ind_prior_lw.view(q_n, k_ind).to(torch.float64)
        dot_k = (iq_3d[u_p] * ent_scaled[u_o].unsqueeze(1)).sum(dim=-1)
        if has_aux:
            if qa_per_q:
                dot_k = dot_k + (query_aux[u_p] * cand_aux[u_o]).sum(dim=-1, keepdim=True)
            else:
                qa_3d = query_aux.view(q_n, k_ind, d_aux)
                dot_k = dot_k + (qa_3d[u_p] * cand_aux[u_o].unsqueeze(1)).sum(dim=-1)
        log_vmf_k64 = dot_k.to(torch.float64) - lse_i_2d[u_p]
        t_ind_k64 = ilw_2d[u_p] + log_vmf_k64
        t_base64 = torch.logsumexp(t_ind_k64, dim=-1) if k_ind > 1 else t_ind_k64.squeeze(-1)

        if want_prior:
            t_pr_k64 = iplw_2d[u_p] + log_vmf_k64
            log_p_pr64 = torch.logsumexp(t_pr_k64, dim=-1) if k_ind > 1 else t_pr_k64.squeeze(-1)
        else:
            t_pr_k64 = t_ind_k64.new_empty((0, k_ind))
            log_p_pr64 = t_base64.new_empty(0)

        if n_s > 0:
            if n_po == q_n:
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
                s_dot = (same_q[m_idx] * ent_scaled[o_for_m]).sum(dim=-1)
                t_pole64 = (
                    same_lw[m_idx].to(torch.float64)
                    + s_dot.to(torch.float64)
                    - lse_s[m_idx, 0].to(torch.float64)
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

        n_mp = int(multi_pids.numel())
        nll_po64, lse_neg64, lse_denom_mpo64, multi_finite, fb_loc, lse_all_fb64 = (
            _SparseTargetMultiPoleNLLFn._masked_nll_from_logp64(
                log_p_po64, n_mp, multi_pids, m_po_idx, m_po_mp, u_o,
                q_n, k_ind, ind_q, ind_lw, lse_i, same_q, same_lw, same_rows, lse_s,
                query_aux, cand_aux, ent_scaled, comb_t, ent_t, blk, include_same=True,
            )
        )
        per_query = nll_po64[q_to_po].to(ent_scaled.dtype)

        if want_prior:
            nll_pr64, pr_lse_neg64, pr_lse_denom64, pr_multi_fin, pr_fb_loc, pr_lse_all_fb64 = (
                _SparseTargetMultiPoleNLLFn._masked_nll_from_logp64(
                    log_p_pr64, n_mp, multi_pids, m_po_idx, m_po_mp, u_o,
                    q_n, k_ind, ind_q, ind_prior_lw, lse_i, same_q, same_lw, same_rows, lse_s,
                    query_aux, cand_aux, ent_scaled, comb_t, ent_t, blk, include_same=False,
                )
            )
            per_query_prior = nll_pr64[q_to_po].to(ent_scaled.dtype)
        else:
            pr_lse_neg64 = lse_neg64.new_empty(0)
            pr_lse_denom64 = lse_denom_mpo64.new_empty(0)
            pr_multi_fin = multi_finite.new_empty(0)
            pr_fb_loc = fb_loc.new_empty(0)
            pr_lse_all_fb64 = lse_all_fb64.new_empty(0)
            per_query_prior = None

        empty = ent_scaled.new_empty(0)
        ctx.empty = False
        ctx.has_aux = has_aux
        ctx.want_prior = want_prior
        ctx.q_n = q_n
        ctx.k_ind = k_ind
        ctx.blk = blk
        ctx.save_for_backward(
            ind_q, ind_lw, ind_prior_lw, lse_i,
            same_q, same_lw, same_rows, lse_s,
            query_aux if has_aux else empty,
            cand_aux if has_aux else empty,
            ent_scaled,
            u_p, u_o, q_to_po, is_multi_po, multi_pids, m_po_idx, m_po_mp,
            m_idx, po_hit, t_ind_k64, t_base64, t_pole64, log_p_po64,
            lse_neg64, lse_denom_mpo64, multi_finite, fb_loc, lse_all_fb64,
            t_pr_k64, log_p_pr64, pr_lse_neg64, pr_lse_denom64, pr_multi_fin, pr_fb_loc, pr_lse_all_fb64,
        )
        return (per_query, per_query_prior) if want_prior else per_query

    @staticmethod
    def backward(ctx, *grad_outputs):
        grad_out = grad_outputs[0]
        grad_out_prior = grad_outputs[1] if (ctx.want_prior and len(grad_outputs) > 1) else None
        if ctx.empty:
            s_iq, s_ilw, s_iplw, s_sq, s_slw, s_qa, s_ca, s_ent = ctx.shapes
            dt, dev = ctx.dtype, ctx.device
            return (
                torch.zeros(s_iq, dtype=dt, device=dev),
                torch.zeros(s_ilw, dtype=dt, device=dev),
                torch.zeros(s_iplw, dtype=dt, device=dev),
                None,
                None,
                torch.zeros(s_sq, dtype=dt, device=dev),
                torch.zeros(s_slw, dtype=dt, device=dev),
                None,
                torch.zeros(s_qa, dtype=dt, device=dev) if ctx.has_aux else None,
                torch.zeros(s_ca, dtype=dt, device=dev) if ctx.has_aux else None,
                torch.zeros(s_ent, dtype=dt, device=dev),
                None, None, None, None, None, None, None, None, None,
            )

        (
            ind_q, ind_lw, ind_prior_lw, lse_i,
            same_q, same_lw, same_rows, lse_s,
            query_aux, cand_aux, ent_scaled,
            u_p, u_o, q_to_po, is_multi_po, multi_pids, m_po_idx, m_po_mp,
            m_idx, po_hit, t_ind_k64, t_base64, t_pole64, log_p_po64,
            lse_neg64, lse_denom_mpo64, multi_finite, fb_loc, lse_all_fb64,
            t_pr_k64, log_p_pr64, pr_lse_neg64, pr_lse_denom64, pr_multi_fin, pr_fb_loc, pr_lse_all_fb64,
        ) = ctx.saved_tensors
        has_aux = ctx.has_aux
        want_prior = ctx.want_prior
        q_n = ctx.q_n
        k_ind = ctx.k_ind
        n_i = q_n * k_ind
        blk = ctx.blk
        n_s = int(same_q.size(0))
        d = int(ent_scaled.size(1))
        d_aux = int(cand_aux.size(1)) if has_aux else 0
        n_po = int(u_p.numel())
        n_mp = int(multi_pids.numel())
        dt = ent_scaled.dtype

        go64 = grad_out.to(torch.float64) if grad_out is not None else log_p_po64.new_zeros(q_to_po.numel())
        go_po64 = go64.new_zeros(n_po).index_add(0, q_to_po, go64)
        g_logp_po64, c_pair64 = _SparseTargetMultiPoleNLLFn._logp_grads64(
            go_po64, is_multi_po, q_n, u_p, n_mp, multi_pids, m_po_idx, m_po_mp,
            log_p_po64, lse_neg64, lse_denom_mpo64, multi_finite, fb_loc, lse_all_fb64,
        )

        # Responsibility of each of the `k_ind` inductive modes under the full mixture posterior:
        w_ind_k_po64 = g_logp_po64.unsqueeze(-1) * (t_ind_k64 - log_p_po64.unsqueeze(-1)).exp()
        W_ind_2d64 = w_ind_k_po64.new_zeros((q_n, k_ind)).index_add(0, u_p, w_ind_k_po64)
        grad_ind_lw = (W_ind_2d64.reshape(n_i) + (c_pair64.unsqueeze(-1) * ind_lw.view(q_n, k_ind).to(torch.float64).exp()).reshape(n_i)).to(dt)

        if want_prior and grad_out_prior is not None:
            go_pr64 = grad_out_prior.to(torch.float64)
            go_pr_po64 = go_pr64.new_zeros(n_po).index_add(0, q_to_po, go_pr64)
            g_logp_pr64, c_pair_pr64 = _SparseTargetMultiPoleNLLFn._logp_grads64(
                go_pr_po64, is_multi_po, q_n, u_p, n_mp, multi_pids, m_po_idx, m_po_mp,
                log_p_pr64, pr_lse_neg64, pr_lse_denom64, pr_multi_fin, pr_fb_loc, pr_lse_all_fb64,
            )
            w_pr_k_po64 = g_logp_pr64.unsqueeze(-1) * (t_pr_k64 - log_p_pr64.unsqueeze(-1)).exp()
            W_pr_2d64 = w_pr_k_po64.new_zeros((q_n, k_ind)).index_add(0, u_p, w_pr_k_po64)
            grad_ind_prior_lw = (
                W_pr_2d64.reshape(n_i)
                + (c_pair_pr64.unsqueeze(-1) * ind_prior_lw.view(q_n, k_ind).to(torch.float64).exp()).reshape(n_i)
            ).to(dt)
            w_tot_k_po = (w_ind_k_po64 + w_pr_k_po64).to(dt)
            W_tot_i = (W_ind_2d64 + W_pr_2d64).reshape(n_i).to(dt)
        else:
            grad_ind_prior_lw = ind_prior_lw.new_zeros(ind_prior_lw.shape)
            w_tot_k_po = w_ind_k_po64.to(dt)
            W_tot_i = W_ind_2d64.reshape(n_i).to(dt)
        w_post_k_po = w_ind_k_po64.to(dt)
        W_post_i = W_ind_2d64.reshape(n_i).to(dt)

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
        W_pole = W_pole64.to(dt)

        ent_uo = ent_scaled[u_o]
        wk_col = w_tot_k_po.unsqueeze(-1)
        iq_3d = ind_q.view(q_n, k_ind, d)
        grad_iq_3d = ind_q.new_zeros((q_n, k_ind, d)).index_add(0, u_p, wk_col * ent_uo.unsqueeze(1))
        grad_ind_q = grad_iq_3d.reshape(n_i, d)
        pos_ent_from_ind = (wk_col * iq_3d[u_p]).sum(dim=1)
        grad_ent = ent_scaled.new_zeros(ent_scaled.shape).index_add(0, u_o, pos_ent_from_ind)

        qa_per_q = has_aux and (int(query_aux.size(0)) == q_n)
        if has_aux:
            ca_uo = cand_aux[u_o]
            if qa_per_q:
                w_sum_po = w_tot_k_po.sum(dim=1, keepdim=True)
                grad_q_aux = query_aux.new_zeros(query_aux.shape).index_add(0, u_p, w_sum_po * ca_uo)
                grad_cand_aux = cand_aux.new_zeros(cand_aux.shape).index_add(0, u_o, w_sum_po * query_aux[u_p])
            else:
                qa_3d = query_aux.view(q_n, k_ind, d_aux)
                grad_qa_3d = query_aux.new_zeros((q_n, k_ind, d_aux)).index_add(0, u_p, wk_col * ca_uo.unsqueeze(1))
                grad_q_aux = grad_qa_3d.reshape(n_i, d_aux)
                pos_ca_from_ind = (wk_col * qa_3d[u_p]).sum(dim=1)
                grad_cand_aux = cand_aux.new_zeros(cand_aux.shape).index_add(0, u_o, pos_ca_from_ind)
        else:
            grad_q_aux = None
            grad_cand_aux = None

        if n_s > 0 and m_idx.numel() > 0:
            o_for_m = u_o[po_hit]
            wp_col = w_pole_ma.unsqueeze(-1)
            grad_same_q = same_q.new_zeros(same_q.shape).index_add(0, m_idx, wp_col * ent_scaled[o_for_m])
            grad_ent = grad_ent.index_add(0, o_for_m, wp_col * same_q[m_idx])
        else:
            grad_same_q = same_q.new_zeros(same_q.shape)

        pole_thr = 0.0 if dt == torch.float64 else 1e-11
        ent_t = None
        if qa_per_q and k_ind > 1:
            W_tot_2d = W_tot_i.view(q_n, k_ind)
            act_q = torch.where((W_tot_2d.abs() > pole_thr).any(dim=1))[0]
            n_aq = int(act_q.numel())
            if n_aq > 0:
                v_num = int(ent_scaled.size(0))
                ent_t = ent_scaled.T.contiguous()
                aux_t = cand_aux.T.contiguous()
                lse_i_3d = lse_i.view(q_n, k_ind, 1)
                q_blk = max(32, blk // k_ind)
                neg_iq_parts = []
                neg_qa_parts = []
                for st in range(0, n_aq, q_blk):
                    ed = min(st + q_blk, n_aq)
                    q_idx = act_q[st:ed]
                    q_c = int(q_idx.numel())
                    qa_c = query_aux[q_idx]
                    iq_c_3d = iq_3d[q_idx]
                    iq_c_flat = iq_c_3d.reshape(q_c * k_ind, d)
                    wb_3d = W_tot_2d[q_idx].unsqueeze(-1)
                    wb_flat = wb_3d.reshape(q_c * k_ind, 1)
                    aux_c = qa_c @ aux_t
                    pt_c = (iq_c_flat @ ent_t).view(q_c, k_ind, v_num)
                    pm_3d = (pt_c + aux_c.unsqueeze(1) - lse_i_3d[q_idx]).exp()
                    pm_flat = pm_3d.reshape(q_c * k_ind, v_num)
                    neg_iq_parts.append(((-wb_flat) * (pm_flat @ ent_scaled)).view(q_c, k_ind, d))
                    grad_ent = grad_ent - (pm_flat.T @ (wb_flat * iq_c_flat))
                    pm_q = (wb_3d * pm_3d).sum(dim=1)
                    neg_qa_parts.append(-(pm_q @ cand_aux))
                    grad_cand_aux = grad_cand_aux - (pm_q.T @ qa_c)
                neg_iq = torch.cat(neg_iq_parts, dim=0) if len(neg_iq_parts) > 1 else neg_iq_parts[0]
                neg_qa = torch.cat(neg_qa_parts, dim=0) if len(neg_qa_parts) > 1 else neg_qa_parts[0]
                if n_aq == q_n:
                    grad_ind_q = grad_ind_q + neg_iq.reshape(n_i, d)
                    grad_q_aux = grad_q_aux + neg_qa
                else:
                    grad_ind_q = grad_ind_q.view(q_n, k_ind, d).index_add(0, act_q, neg_iq).reshape(n_i, d)
                    grad_q_aux = grad_q_aux.index_add(0, act_q, neg_qa)
        else:
            comb_bank = torch.cat((ent_scaled, cand_aux), dim=-1) if has_aux else ent_scaled
            comb_t = comb_bank.T.contiguous()
            qf_all = torch.cat((ind_q, query_aux), dim=-1) if has_aux else ind_q
            act_b = torch.where(W_tot_i.abs() > pole_thr)[0]
            n_ab = int(act_b.numel())
            grad_comb_neg = comb_bank.new_zeros(comb_bank.shape)
            if n_ab > 0:
                neg_qf_act_parts = []
                for st in range(0, n_ab, blk):
                    ed = min(st + blk, n_ab)
                    idx_c = act_b[st:ed]
                    qf_c = qf_all[idx_c]
                    wb_c = W_tot_i[idx_c].unsqueeze(-1)
                    pm_i = ((qf_c @ comb_t) - lse_i[idx_c]).exp()
                    neg_qf_act_parts.append((-wb_c) * (pm_i @ comb_bank))
                    grad_comb_neg = grad_comb_neg - (pm_i.T @ (wb_c * qf_c))
                neg_qf_act = (
                    torch.cat(neg_qf_act_parts, dim=0) if len(neg_qf_act_parts) > 1 else neg_qf_act_parts[0]
                )
                if n_ab == n_i:
                    if has_aux:
                        grad_ind_q = grad_ind_q + neg_qf_act[:, :d]
                        grad_q_aux = grad_q_aux + neg_qf_act[:, d:]
                    else:
                        grad_ind_q = grad_ind_q + neg_qf_act
                else:
                    if has_aux:
                        grad_ind_q = grad_ind_q.index_add(0, act_b, neg_qf_act[:, :d])
                        grad_q_aux = grad_q_aux.index_add(0, act_b, neg_qf_act[:, d:])
                    else:
                        grad_ind_q = grad_ind_q.index_add(0, act_b, neg_qf_act)
                if has_aux:
                    grad_ent = grad_ent + grad_comb_neg[:, :d]
                    grad_cand_aux = grad_cand_aux + grad_comb_neg[:, d:]
                else:
                    grad_ent = grad_ent + grad_comb_neg

        if n_s > 0:
            act_s = torch.where(W_pole.abs() > pole_thr)[0]
            n_as = int(act_s.numel())
            if n_as > 0:
                if ent_t is None:
                    ent_t = ent_scaled.T.contiguous()
                neg_sq_act_parts = []
                for st in range(0, n_as, blk):
                    ed = min(st + blk, n_as)
                    idx_s = act_s[st:ed]
                    sq_c = same_q[idx_s]
                    wp_c = W_pole[idx_s].unsqueeze(-1)
                    pm_s = ((sq_c @ ent_t) - lse_s[idx_s]).exp()
                    neg_sq_act_parts.append((-wp_c) * (pm_s @ ent_scaled))
                    grad_ent = grad_ent - (pm_s.T @ (wp_c * sq_c))
                neg_sq_act = (
                    torch.cat(neg_sq_act_parts, dim=0) if len(neg_sq_act_parts) > 1 else neg_sq_act_parts[0]
                )
                if n_as == n_s:
                    grad_same_q = grad_same_q + neg_sq_act
                else:
                    grad_same_q = grad_same_q.index_add(0, act_s, neg_sq_act)

        return (
            grad_ind_q,
            grad_ind_lw,
            grad_ind_prior_lw,
            None,
            None,
            grad_same_q,
            grad_same_lw,
            None,
            grad_q_aux,
            grad_cand_aux,
            grad_ent,
            None, None, None, None, None, None, None, None, None,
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

        eval_base = per_query.mean()
        trace = aux.get("loss_trace")
        prior_per_q = aux.get("sparse_prior_per_query_nll")
        if prior_per_q is not None:
            prior_nll = prior_per_q.mean()
            with torch.no_grad():
                w_prior = (eval_base.detach() / (eval_base.detach() + prior_nll.detach()).clamp_min(1e-8)).clamp(max=0.5)
            # Additive residual co-training (`1.0 * eval_base + w_prior * prior_nll`): preserves 100% of the exact
            # mixture posterior gradient `d(eval_base)/d(theta)` while curing `P_ind` gradient starvation!
            prediction = eval_base + w_prior * prior_nll
            parts = dict(
                entity_nll=eval_base.detach(),
                prior_nll=prior_nll.detach(),
                prior_weight=w_prior,
                post_objective=prediction.detach(),
            )
        else:
            prediction = eval_base
            parts = dict(entity_nll=prediction.detach(), post_objective=prediction.detach())
        if trace is not None:
            trace["filtered"] = prediction
        total = prediction
        # Optional relation-prediction control. The default model only predicts entities.
        if self.rel_weight > 0:
            if rel_score is None:
                raise ValueError("Positive rel_weight requires ConvTransR scores")
            if self.mask_true_answers:
                rows, cols = TrueAnswerMasker.relation_mask(target_quads, True)
                rel_score = TrueAnswerMasker.exclude(rel_score, rows, cols)
            relation = F.cross_entropy(rel_score, target_quads[:, 1])
            total = total + self.rel_weight * relation
            parts["relation_nll"] = relation.detach()
        eval_nll = eval_base + (self.rel_weight * parts["relation_nll"] if "relation_nll" in parts else 0.0)
        parts.update(predictive=total.detach(), eval_nll=eval_nll.detach(), total=total.detach())
        return total, parts
