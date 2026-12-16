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


class SelfAdversarialLoss(nn.Module):
    """Self-adversarial negative sampling pairwise margin loss."""

    def __init__(self, num_neg: int = 256, alpha: float = 1.0, margin: float = 0.5):
        super().__init__()
        self.num_neg = int(num_neg)
        self.alpha = float(alpha)
        self.margin = float(margin)

    def forward_pairs(
        self,
        masked_pair_scores: torch.Tensor,
        q_to_pair: torch.Tensor,
        positive_score: torch.Tensor,
        targets: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        batch_size = targets.size(0)
        num_candidates = masked_pair_scores.size(1)
        if batch_size == 0 or num_candidates <= 1 or self.num_neg <= 0:
            return masked_pair_scores.new_zeros(())

        k = min(self.num_neg, num_candidates - 1)
        negative_ids = torch.randint(
            0,
            num_candidates - 1,
            size=(batch_size, k),
            device=masked_pair_scores.device,
            generator=generator,
        )
        negative_ids += (negative_ids >= targets.unsqueeze(1)).long()

        negative_score = masked_pair_scores[q_to_pair[:, None], negative_ids]
        valid_negative = torch.isfinite(negative_score)
        has_negative = valid_negative.any(dim=1, keepdim=True)

        weight_logits = (self.alpha * negative_score.detach()).masked_fill(
            ~valid_negative, -torch.inf
        )
        weight_logits = torch.where(
            has_negative, weight_logits, torch.zeros_like(weight_logits)
        )
        adversarial_weight = (
            F.softmax(weight_logits, dim=1) * valid_negative.to(masked_pair_scores.dtype)
        )
        safe_negative_score = torch.where(
            valid_negative, negative_score, torch.zeros_like(negative_score)
        )
        pairwise_loss = F.relu(self.margin + safe_negative_score - positive_score.unsqueeze(1))
        return (adversarial_weight * pairwise_loss).sum(dim=1).mean()

    def forward(
        self,
        scores: torch.Tensor,
        targets: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        batch_size, num_candidates = scores.shape
        if num_candidates <= 1 or self.num_neg <= 0:
            return scores.new_zeros(())

        k = min(self.num_neg, num_candidates - 1)
        negative_ids = torch.randint(
            0,
            num_candidates - 1,
            size=(batch_size, k),
            device=scores.device,
            generator=generator,
        )
        negative_ids += (negative_ids >= targets.unsqueeze(1)).long()

        positive_score = scores.gather(1, targets.unsqueeze(1))
        negative_score = scores.gather(1, negative_ids)
        valid_negative = torch.isfinite(negative_score)
        has_negative = valid_negative.any(dim=1, keepdim=True)

        weight_logits = (self.alpha * negative_score.detach()).masked_fill(
            ~valid_negative, -torch.inf
        )
        weight_logits = torch.where(
            has_negative, weight_logits, torch.zeros_like(weight_logits)
        )
        adversarial_weight = (
            F.softmax(weight_logits, dim=1) * valid_negative.to(scores.dtype)
        )
        safe_negative_score = torch.where(
            valid_negative, negative_score, torch.zeros_like(negative_score)
        )
        pairwise_loss = F.relu(self.margin + safe_negative_score - positive_score)
        return (adversarial_weight * pairwise_loss).sum(dim=1).mean()


class TopKRankingLoss(nn.Module):
    """Zero-clone hard-negative top-k margin ranking surrogate targeting Top-1 competitors."""

    def __init__(self, k: int = 5, margin: float = 1.0):
        super().__init__()
        self.k = int(k)
        self.margin = float(margin)

    def forward(self, masked_scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        batch_size, num_candidates = masked_scores.shape
        if batch_size == 0 or num_candidates <= 1 or self.k <= 0:
            return masked_scores.new_zeros(())

        positive = masked_scores.gather(1, targets[:, None])
        with torch.no_grad():
            k_pull = min(self.k + 1, num_candidates)
            hard_indices = masked_scores.detach().topk(k_pull, dim=1).indices
        topk_scores = masked_scores.gather(1, hard_indices)
        valid_neg = torch.isfinite(topk_scores) & (hard_indices != targets[:, None])
        safe_neg = torch.where(valid_neg, topk_scores, torch.zeros_like(topk_scores))
        losses = F.relu(self.margin + safe_neg - positive) * valid_neg.to(masked_scores.dtype)
        denom = valid_neg.to(masked_scores.dtype).sum(dim=1).clamp_min(1.0)
        return (losses.sum(dim=1) / denom).mean()


class TKGLossComposer(nn.Module):
    """Modular composite loss for TKG entity/relation prediction and model auxiliary losses."""

    def __init__(
        self,
        ent_weight: float = 0.7,
        rel_weight: float = 0.2,
        comp_ent_ratio: float = 0.5,
        sans_weight: Optional[float] = None,
        use_sans: bool = True,
        sans_num_neg: int = 256,
        sans_alpha: float = 2.0,
        sans_margin: float = 0.5,
        use_topk: bool = False,
        topk_k: int = 5,
        topk_margin: float = 1.0,
        topk_weight: float = 0.1,
        auxiliary_weights: Optional[dict[str, float]] = None,
        mask_true_answers: bool = True,
    ):
        super().__init__()
        self.ent_weight = float(ent_weight)
        self.rel_weight = float(rel_weight)
        self.comp_ent_ratio = min(max(float(comp_ent_ratio), 0.0), 1.0)
        self.sans_weight = (
            float(sans_weight)
            if sans_weight is not None
            else max(0.0, 1.0 - self.ent_weight - self.rel_weight)
        )
        self.use_sans = bool(use_sans)
        self.use_topk = bool(use_topk)
        self.topk_weight = float(topk_weight)
        self.mask_true_answers = bool(mask_true_answers)

        self.ent_loss_fn = nn.CrossEntropyLoss()
        self.rel_loss_fn = nn.CrossEntropyLoss()
        self.sans_loss_fn = SelfAdversarialLoss(
            num_neg=sans_num_neg,
            alpha=sans_alpha,
            margin=sans_margin,
        )
        self.topk_loss_fn = TopKRankingLoss(k=topk_k, margin=topk_margin)
        self.auxiliary_weights = dict(
            auxiliary_weights
            if auxiliary_weights is not None
            else {
                "evidence_kernel_loss": 0.1,
                "dynamics_loss": 0.1,
            }
        )

    @classmethod
    def from_config(cls, train_config: dict) -> "TKGLossComposer":
        aux_weights = {
            "evidence_kernel_loss": float(train_config.get("evidence_kernel_weight", 0.1)),
            "dynamics_loss": float(train_config.get("dynamics_weight", 0.1)),
        }
        extra_aux = train_config.get("auxiliary_weights")
        if isinstance(extra_aux, dict):
            for key, weight in extra_aux.items():
                aux_weights[str(key)] = float(weight)

        return cls(
            ent_weight=float(train_config.get("ent_weight", 0.7)),
            rel_weight=float(train_config.get("rel_weight", 0.2)),
            comp_ent_ratio=float(train_config.get("comp_ent_ratio", 0.5)),
            sans_weight=train_config.get("sans_weight", None),
            use_sans=bool(train_config.get("use_sans", True)),
            sans_num_neg=int(train_config.get("sans_num_neg", 256)),
            sans_alpha=float(train_config.get("sans_alpha", 2.0)),
            sans_margin=float(train_config.get("sans_margin", 0.5)),
            use_topk=bool(train_config.get("use_topk", False)),
            topk_k=int(train_config.get("topk_k", 5)),
            topk_margin=float(train_config.get("topk_margin", 1.0)),
            topk_weight=float(train_config.get("topk_weight", 0.1)),
            auxiliary_weights=aux_weights,
            mask_true_answers=bool(train_config.get("mask_true_answers", True)),
        )

    @staticmethod
    def _pair_masked_ce(
        pair_scores: torch.Tensor,
        q_to_pair: torch.Tensor,
        targets: torch.Tensor,
        p_ans: torch.Tensor,
        o_ans: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_ent = pair_scores.size(1)
        masked_ps = pair_scores.clone()
        masked_ps[p_ans, o_ans] = -torch.inf
        lse_neg = torch.logsumexp(masked_ps, dim=-1)
        pos_q = pair_scores[q_to_pair, targets]
        lse_q = lse_neg[q_to_pair]
        per_q = torch.where(
            torch.isfinite(lse_q),
            F.softplus(lse_q - pos_q),
            pos_q.new_zeros(pos_q.shape),
        )
        return per_q, masked_ps, pos_q

    def forward(
        self,
        ent_score: Optional[torch.Tensor],
        rel_score: torch.Tensor,
        target_quads: torch.Tensor,
        auxiliary: Optional[dict] = None,
        sans_generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        aux = auxiliary if isinstance(auxiliary, dict) else {}
        pair_scores = aux.get("pair_ent_score", None)
        comp_pair_scores = aux.get("comp_pair_ent_score", None)
        q_to_pair = aux.get("q_to_pair", None)
        comp_is_novel = aux.get("comp_is_novel", None)

        target_ent = target_quads[:, 2]
        target_rel = target_quads[:, 1]

        use_pair_fast = (
            self.mask_true_answers
            and not (self.use_topk and self.topk_weight > 0.0)
            and torch.is_tensor(pair_scores)
            and torch.is_tensor(q_to_pair)
        )

        if use_pair_fast:
            p_ans, o_ans, rel_rows, rel_cols = TrueAnswerMasker.cached_pair_answer_masks(
                target_quads, q_to_pair
            )
            rel_score = rel_score.clone()
            rel_score[rel_rows, rel_cols] = -torch.inf
            rel_loss = self.rel_loss_fn(rel_score, target_rel)

            per_q_full, masked_ps, pos_full = self._pair_masked_ce(
                pair_scores, q_to_pair, target_ent, p_ans, o_ans
            )
            full_ent_loss = per_q_full.mean()

            if torch.is_tensor(comp_pair_scores):
                per_q_comp, masked_comp_ps, pos_comp = self._pair_masked_ce(
                    comp_pair_scores, q_to_pair, target_ent, p_ans, o_ans
                )
                if torch.is_tensor(comp_is_novel) and comp_is_novel.numel() == target_ent.numel():
                    novel_f = comp_is_novel.to(per_q_comp.dtype)
                    rep_f = 1.0 - novel_f
                    nov_sum = novel_f.sum()
                    rep_sum = rep_f.sum()
                    nov_mean = (per_q_comp * novel_f).sum() / nov_sum.clamp_min(1.0)
                    rep_mean = (per_q_comp * rep_f).sum() / rep_sum.clamp_min(1.0)
                    comp_ent_loss = torch.where(
                        (nov_sum > 0) & (rep_sum > 0),
                        0.5 * (nov_mean + rep_mean),
                        per_q_comp.mean(),
                    )
                else:
                    comp_ent_loss = per_q_comp.mean()
                ent_loss = (
                    (1.0 - self.comp_ent_ratio) * full_ent_loss
                    + self.comp_ent_ratio * comp_ent_loss
                )
                sans_ps, sans_pos = masked_comp_ps, pos_comp
            else:
                comp_ent_loss = full_ent_loss.detach() * 0.0
                ent_loss = full_ent_loss
                sans_ps, sans_pos = masked_ps, pos_full

            if self.use_sans and self.sans_weight > 0.0:
                sans_loss = self.sans_loss_fn.forward_pairs(
                    sans_ps, q_to_pair, sans_pos, target_ent, generator=sans_generator
                )
            else:
                sans_loss = rel_score.new_zeros(())
            topk_loss = rel_score.new_zeros(())
        else:
            if ent_score is None and torch.is_tensor(pair_scores) and torch.is_tensor(q_to_pair):
                ent_score = pair_scores[q_to_pair]
            comp_ent_score = aux.get("comp_ent_score", None)
            if comp_ent_score is None and torch.is_tensor(comp_pair_scores) and torch.is_tensor(q_to_pair):
                comp_ent_score = comp_pair_scores[q_to_pair]

            if self.mask_true_answers:
                ent_rows, ent_cols, rel_rows, rel_cols = TrueAnswerMasker.cached_snapshot_masks(
                    target_quads
                )
                ent_score = ent_score.clone()
                ent_score[ent_rows, ent_cols] = -torch.inf
                if torch.is_tensor(comp_ent_score):
                    masked_comp = comp_ent_score.clone()
                    masked_comp[ent_rows, ent_cols] = -torch.inf
                else:
                    masked_comp = None
                rel_score = rel_score.clone()
                rel_score[rel_rows, rel_cols] = -torch.inf
            else:
                masked_comp = comp_ent_score if torch.is_tensor(comp_ent_score) else None

            full_ent_loss = self.ent_loss_fn(ent_score, target_ent)
            rel_loss = self.rel_loss_fn(rel_score, target_rel)

            if masked_comp is not None:
                if torch.is_tensor(comp_is_novel) and comp_is_novel.numel() == target_ent.numel():
                    per_q_comp = F.cross_entropy(masked_comp, target_ent, reduction="none")
                    novel_f = comp_is_novel.to(per_q_comp.dtype)
                    rep_f = 1.0 - novel_f
                    nov_sum = novel_f.sum()
                    rep_sum = rep_f.sum()
                    nov_mean = (per_q_comp * novel_f).sum() / nov_sum.clamp_min(1.0)
                    rep_mean = (per_q_comp * rep_f).sum() / rep_sum.clamp_min(1.0)
                    comp_ent_loss = torch.where(
                        (nov_sum > 0) & (rep_sum > 0),
                        0.5 * (nov_mean + rep_mean),
                        per_q_comp.mean(),
                    )
                else:
                    comp_ent_loss = self.ent_loss_fn(masked_comp, target_ent)
                ent_loss = (
                    (1.0 - self.comp_ent_ratio) * full_ent_loss
                    + self.comp_ent_ratio * comp_ent_loss
                )
                sans_source = masked_comp
            else:
                comp_ent_loss = full_ent_loss.detach() * 0.0
                ent_loss = full_ent_loss
                sans_source = ent_score

            if self.use_sans and self.sans_weight > 0.0:
                sans_loss = self.sans_loss_fn(sans_source, target_ent, generator=sans_generator)
            else:
                sans_loss = ent_score.new_zeros(())

            if self.use_topk and self.topk_weight > 0.0:
                topk_loss = self.topk_loss_fn(ent_score, target_ent)
            else:
                topk_loss = ent_score.new_zeros(())

        predictive_loss = (
            self.ent_weight * ent_loss
            + self.rel_weight * rel_loss
            + self.sans_weight * sans_loss
            + self.topk_weight * topk_loss
        )
        total_loss = predictive_loss
        zero = total_loss.new_zeros(())

        components: dict[str, torch.Tensor] = {
            "predictive": predictive_loss.detach(),
            "entity_ce": full_ent_loss.detach(),
            "comp_entity_ce": comp_ent_loss.detach(),
            "relation_ce": rel_loss.detach(),
            "entity_adversarial": sans_loss.detach(),
            "entity_topk": topk_loss.detach(),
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
