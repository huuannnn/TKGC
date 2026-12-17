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

    @classmethod
    def mask_entities(cls, scores: torch.Tensor, quads: torch.Tensor, inplace: bool = False) -> torch.Tensor:
        out = scores if inplace else scores.clone()
        rows, candidates = cls.grouped_true_mask_indices(
            quads, query_columns=(0, 1, 3), answer_column=2
        )
        out[rows, candidates] = -torch.inf
        return out

    @classmethod
    def mask_relations(cls, scores: torch.Tensor, quads: torch.Tensor, inplace: bool = False) -> torch.Tensor:
        out = scores if inplace else scores.clone()
        rows, candidates = cls.grouped_true_mask_indices(
            quads, query_columns=(0, 2, 3), answer_column=1
        )
        out[rows, candidates] = -torch.inf
        return out


class TKGLossComposer(nn.Module):
    """Pure Masked Cross-Entropy Likelihood & Neural MoE Load-Balancing Regularizer."""

    def __init__(
        self,
        rel_weight: float = 0.2,
        auxiliary_weights: Optional[dict[str, float]] = None,
        mask_true_answers: bool = True,
    ):
        super().__init__()
        self.rel_weight = max(float(rel_weight), 0.0)
        self.mask_true_answers = bool(mask_true_answers)

        self.rel_loss_fn = nn.CrossEntropyLoss()
        self.auxiliary_weights = dict(auxiliary_weights) if auxiliary_weights is not None else {}

    @classmethod
    def from_config(cls, train_config: dict) -> "TKGLossComposer":
        aux_weights: dict[str, float] = {}
        extra_aux = train_config.get("auxiliary_weights")
        if isinstance(extra_aux, dict):
            for key, weight in extra_aux.items():
                aux_weights[str(key)] = float(weight)

        return cls(
            rel_weight=float(train_config.get("rel_weight", 0.2)),
            auxiliary_weights=aux_weights,
            mask_true_answers=bool(train_config.get("mask_true_answers", True)),
        )

    @staticmethod
    def _pair_masked_nll(
        pair_scores: torch.Tensor,
        q_to_pair: torch.Tensor,
        targets: torch.Tensor,
        p_ans: torch.Tensor,
        o_ans: torch.Tensor,
    ) -> torch.Tensor:
        """Exact conditional NLL `-log P(o_i | q_i, O in V_{-i})` on normalized or unnormalized log-scores."""
        masked_ps = pair_scores.clone()
        masked_ps[p_ans, o_ans] = -torch.inf
        lse_neg = torch.logsumexp(masked_ps, dim=-1)
        pos_q = pair_scores[q_to_pair, targets]
        lse_q = lse_neg[q_to_pair]
        return torch.where(
            torch.isfinite(lse_q),
            F.softplus(lse_q - pos_q),
            pos_q.new_zeros(pos_q.shape),
        )

    def forward(
        self,
        ent_score: Optional[torch.Tensor],
        rel_score: torch.Tensor,
        target_quads: torch.Tensor,
        auxiliary: Optional[dict] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        aux = auxiliary if isinstance(auxiliary, dict) else {}
        pair_scores = aux.get("pair_ent_score", None)
        q_to_pair = aux.get("q_to_pair", None)

        target_ent = target_quads[:, 2]
        target_rel = target_quads[:, 1]

        use_pair_fast = (
            self.mask_true_answers
            and torch.is_tensor(pair_scores)
            and torch.is_tensor(q_to_pair)
        )

        if use_pair_fast:
            p_ans, o_ans, rel_rows, rel_cols = TrueAnswerMasker.cached_pair_answer_masks(
                target_quads, q_to_pair
            )
            rel_masked = rel_score.clone()
            rel_masked[rel_rows, rel_cols] = -torch.inf
            rel_nll = self.rel_loss_fn(rel_masked, target_rel)
            ent_nll = self._pair_masked_nll(
                pair_scores, q_to_pair, target_ent, p_ans, o_ans
            ).mean()
        else:
            if ent_score is None and torch.is_tensor(pair_scores) and torch.is_tensor(q_to_pair):
                ent_score = pair_scores[q_to_pair]

            if self.mask_true_answers:
                ent_rows, ent_cols, rel_rows, rel_cols = TrueAnswerMasker.cached_snapshot_masks(
                    target_quads
                )
                ent_masked = ent_score.clone()
                ent_masked[ent_rows, ent_cols] = -torch.inf
                rel_masked = rel_score.clone()
                rel_masked[rel_rows, rel_cols] = -torch.inf
            else:
                ent_masked = ent_score
                rel_masked = rel_score

            ent_nll = F.cross_entropy(ent_masked, target_ent)
            rel_nll = self.rel_loss_fn(rel_masked, target_rel)

        predictive_loss = ent_nll + self.rel_weight * rel_nll
        total_loss = predictive_loss
        zero = total_loss.new_zeros(())

        components: dict[str, torch.Tensor] = {
            "predictive": predictive_loss.detach(),
            "entity_nll": ent_nll.detach(),
            "relation_nll": rel_nll.detach(),
        }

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
