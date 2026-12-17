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
    """Exact RELATE Objective:
        `L_RELATE(theta) = L_post + gamma * L_base^EM + lambda_r * L_rel + beta * F_rel`
    where `F_rel = L_DLM + D_KL(q_hat_tau || K_r)` (ZERO Hinge / Negative-Sampling / Extra KL Hyperparams).

    - `L_post`      : Marginal negative log-likelihood `-log P_post(o | s, r, t)` of the spherical vMF mixture.
    - `L_base^EM`   : Exact Bayes responsibility-weighted M-step for compositional base measure `P_0`,
                      weighted by `gamma` (`base_weight = 0.5`).
    - `L_rel`       : Relation prediction negative log-likelihood (`ConvTransR`), weighted by `lambda_r` (`rel_weight = 0.2`).
    - `F_rel`       : Global relational variational free energy `L_DLM + D_KL(q_hat_tau || K_r)`,
                      weighted by `beta` (`temporal_weight = 0.1`).
    """

    def __init__(
        self,
        rel_weight: float = 0.2,
        base_weight: float = 0.5,
        temporal_weight: float = 0.1,
        auxiliary_weights: Optional[dict[str, float]] = None,
        mask_true_answers: bool = True,
    ):
        super().__init__()
        self.rel_weight = max(float(rel_weight), 0.0)        # lambda_r
        self.base_weight = max(float(base_weight), 0.0)      # gamma
        self.temporal_weight = max(float(temporal_weight), 0.0)  # beta
        self.mask_true_answers = bool(mask_true_answers)

        self.rel_loss_fn = nn.CrossEntropyLoss()
        self.auxiliary_weights = dict(
            auxiliary_weights
            if auxiliary_weights is not None
            else {
                "dynamics_loss": self.temporal_weight,
                "evidence_kernel_loss": self.temporal_weight,
            }
        )

    @classmethod
    def from_config(cls, train_config: dict) -> "TKGLossComposer":
        beta = float(train_config.get("temporal_weight", 0.1))
        aux_weights = {
            "dynamics_loss": float(train_config.get("dynamics_weight", beta)),
            "evidence_kernel_loss": float(train_config.get("evidence_kernel_weight", beta)),
        }
        extra_aux = train_config.get("auxiliary_weights")
        if isinstance(extra_aux, dict):
            for key, weight in extra_aux.items():
                aux_weights[str(key)] = float(weight)

        gamma = float(
            train_config.get("base_weight", train_config.get("comp_ent_ratio", 0.5))
        )
        lambda_r = float(train_config.get("rel_weight", 0.2))
        return cls(
            rel_weight=lambda_r,
            base_weight=gamma,
            temporal_weight=beta,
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
        """Exact categorical NLL `-log P(o_i | q_i)` normalized over `{o_i} U Neg(q_i)`.

        Note: `pair_scores` can be either unnormalized logits or log-probabilities; subtracting
        `pos_q` from `logaddexp(pos_q, lse_neg)` cancels any additive per-query constant and equals
        `softplus(lse_neg - pos_q)` identically!
        """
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

    @staticmethod
    def _em_responsibility_base_nll(
        per_q_base: torch.Tensor,
        per_q_post: torch.Tensor,
        mix_w: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Exact Bayes posterior responsibility E-step & M-step for compositional base measure `P_0`:
        `r_{0,i} = P(z_i = 0 | s_i, r_i, o_i, t) = alpha_0(q_i) * P_0(o_i | q_i) / P_post(o_i | q_i)`
        evaluated under `stop_gradient` (exact coordinate-ascent EM E-step responsibility).
        """
        if torch.is_tensor(mix_w) and mix_w.size(0) == per_q_base.size(0):
            log_alpha0 = mix_w[:, 0].detach().to(per_q_base.dtype).clamp_min(1e-6).log()
            resp_0 = (log_alpha0 - per_q_base.detach() + per_q_post.detach()).clamp(max=0.0).exp()
            return (resp_0 * per_q_base).sum() / resp_0.sum().clamp_min(1e-6)
        return per_q_base.mean()

    def forward(
        self,
        ent_score: Optional[torch.Tensor],
        rel_score: torch.Tensor,
        target_quads: torch.Tensor,
        auxiliary: Optional[dict] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        aux = auxiliary if isinstance(auxiliary, dict) else {}
        pair_scores = aux.get("pair_ent_score", None)
        comp_pair_scores = aux.get("comp_pair_ent_score", None)
        q_to_pair = aux.get("q_to_pair", None)
        mix_w = aux.get("facet_mixture_weights", None)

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

            per_q_post = self._pair_masked_nll(
                pair_scores, q_to_pair, target_ent, p_ans, o_ans
            )
            post_nll = per_q_post.mean()

            if torch.is_tensor(comp_pair_scores) and self.base_weight > 0.0:
                per_q_base = self._pair_masked_nll(
                    comp_pair_scores, q_to_pair, target_ent, p_ans, o_ans
                )
                base_nll = self._em_responsibility_base_nll(per_q_base, per_q_post, mix_w)
                ent_nll = post_nll + self.base_weight * base_nll
            else:
                base_nll = post_nll.detach() * 0.0
                ent_nll = post_nll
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
                ent_masked = ent_score.clone()
                ent_masked[ent_rows, ent_cols] = -torch.inf
                if torch.is_tensor(comp_ent_score):
                    comp_masked = comp_ent_score.clone()
                    comp_masked[ent_rows, ent_cols] = -torch.inf
                else:
                    comp_masked = None
                rel_masked = rel_score.clone()
                rel_masked[rel_rows, rel_cols] = -torch.inf
            else:
                ent_masked = ent_score
                comp_masked = comp_ent_score if torch.is_tensor(comp_ent_score) else None
                rel_masked = rel_score

            per_q_post = F.cross_entropy(ent_masked, target_ent, reduction="none")
            post_nll = per_q_post.mean()
            rel_nll = self.rel_loss_fn(rel_masked, target_rel)

            if comp_masked is not None and self.base_weight > 0.0:
                per_q_base = F.cross_entropy(comp_masked, target_ent, reduction="none")
                base_nll = self._em_responsibility_base_nll(per_q_base, per_q_post, mix_w)
                ent_nll = post_nll + self.base_weight * base_nll
            else:
                base_nll = post_nll.detach() * 0.0
                ent_nll = post_nll

        predictive_loss = ent_nll + self.rel_weight * rel_nll
        total_loss = predictive_loss
        zero = total_loss.new_zeros(())

        components: dict[str, torch.Tensor] = {
            "predictive": predictive_loss.detach(),
            "entity_nll": post_nll.detach(),
            "base_em_nll": base_nll.detach(),
            "relation_nll": rel_nll.detach(),
        }

        f_rel = zero
        for aux_key, weight in self.auxiliary_weights.items():
            term = aux.get(aux_key, zero)
            if not torch.is_tensor(term):
                term = total_loss.new_tensor(float(term))
            if weight != 0.0:
                total_loss = total_loss + float(weight) * term
            if aux_key in ("dynamics_loss", "evidence_kernel_loss"):
                f_rel = f_rel + term.detach()
            short_name = aux_key[:-5] if aux_key.endswith("_loss") else aux_key
            components[short_name] = term.detach()

        components["F_rel"] = f_rel
        components["total"] = total_loss.detach()
        return total_loss, components
