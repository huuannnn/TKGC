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

        Uses exact `float64` partition subtraction for `Neg(q_i) = E \\ A_t(s_i, r_i)`:
            `lse_neg[p] = lse_all[p] + log(1 - sum_{o in M_p} exp(pair_scores[p, o] - lse_all[p]))`,
        and evaluates `-log P(o_i | D_i) = log(exp(pos_q) + exp(lse_neg)) - pos_q`,
        falling back to a sub-row `logsumexp` only for rare pairs with `rem_ratio64 <= 1e-11`.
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
                lse_q0 - pos_q,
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
            torch.logaddexp(pos_q, lse_q) - pos_q,
            pos_q.new_zeros(pos_q.shape),
        )

    def forward(self, ent_score, rel_score, target_quads, auxiliary=None):
        aux = auxiliary if auxiliary is not None else {}
        target = target_quads[:, 2]
        if ent_score is None:
            scores, inverse = aux["pair_ent_score"], aux["q_to_pair"]
            if self.mask_true_answers:
                rows, cols, _, _ = TrueAnswerMasker.cached_pair_answer_masks(
                    target_quads, inverse, include_relations=False)
                lse_known = (
                    scores.new_zeros(scores.size(0))
                    if aux.get("entity_scores_are_log_probs")
                    else None
                )
                per_query = self._pair_masked_nll(
                    scores, inverse, target, rows, cols, lse_all=lse_known, assume_unique_mask=True)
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
