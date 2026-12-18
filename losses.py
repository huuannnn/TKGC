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
    """Pure Predictive NLL Objective with Novelty-Focused / Anti-Copy Base Supervision:
        `L_RELATE(theta) = L_post + gamma * L_base + lambda_r * L_rel`

    Components & Exact Gradient Scope:
    - `L_post` : Filtered mixture NLL `-log P_post(o_i | q_i, E_i) = -log P_post(o_i | q_i) + log P_post(E_i | q_i)`
                 evaluated via global conditioning over `E_i = E \\ (True_t(q_i) \\ {o_i})` (using strictly
                 same-snapshot answers `True_t(q_i)`, zero future/val/test leakage). Because `GlobalRelationDynamics`
                 (`K_r(tau | t)`, `pi_r(t)`), `EvolutionModule`, and `InductiveRepresentationComposer` are 100%
                 end-to-end differentiable, `L_post` trains the temporal lag kernels directly from predictive
                 likelihood without intermediate KL regularizers. Note that when `E_i != E`, `grad_theta L_post`
                 includes the normalization gradient `grad_theta log P_post(E_i | q_i)`.
    - `L_base` : Novelty-focused / Anti-Copy responsibility-weighted base NLL (`0` extra hyperparameters):
                     `w_{0,i} = sg(1 - r_{same,i})`,
                     `L_base  = (1 / N) * sum_{i=1}^N w_{0,i} * [-log P_0(o_i | q_i, E_i)]`,
                 weighted by `gamma` (`base_weight = 0.5`), where `r_{same,i}` is the exact Bayes posterior
                 responsibility of Channel 0 (`Same-Rel` direct copy) at the observed target `o_i`:
                     `r_{same,i} = [sum_{u in U_{q_i,same}} alpha_{q_i,same}(u) P_{q_i,u}(o_i | q_i)] / P_post(o_i | q_i)`.
                 By Bayes partition of unity over the 5 mixture branches (`Base + Same + Cross + Peer + Range`),
                 `1 - r_{same,i} = r_{0,i} + r_{cross,i} + r_{peer,i} + r_{range,i} >= r_{0,i} > 0`:
                   1. Trivial in-window repeats explained by `Same-Rel` (`r_{same,i} -> 1`) naturally downweight
                      `w_{0,i} -> 0`, preventing 90% copy gradients from dominating `P_0`'s representation capacity.
                   2. Every non-copy event (`new_tail`, `unseen_pair`, `cross_relation`, or hard/broken repeats)
                      satisfies `r_{same,i} ~ 0 => w_{0,i} ~ 1`, focusing `P_0` directly on inductive generalization
                      while remaining strictly `0/0`-free (`1 / N` denominator).
    - `L_rel`  : Filtered relation prediction NLL (`ConvTransR`), weighted by `lambda_r` (`rel_weight = 0.2`).
    """

    def __init__(
        self,
        rel_weight: float = 0.2,
        base_weight: float = 0.5,
        auxiliary_weights: Optional[dict[str, float]] = None,
        mask_true_answers: bool = True,
        resp_denom_eps: float = 1e-6,
    ):
        super().__init__()
        self.rel_weight = max(float(rel_weight), 0.0)
        self.base_weight = max(float(base_weight), 0.0)
        self.mask_true_answers = bool(mask_true_answers)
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

    def _anti_copy_weighted_base_nll(
        self,
        per_q_base_nll: torch.Tensor,
        log_ppost_tgt: torch.Tensor,
        log_psame_tgt: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact `1 / N` anti-copy responsibility-weighted loss for base expert `P_0` (ZERO extra hyperparameters).

        Computes in `float64` under `torch.no_grad()`:
            `r_{same,i} = exp(clamp(log P_{same}(o_i | q_i) - log P_post(o_i | q_i), max=0)) in [0, 1]`
            `w_{0,i}    = sg(1 - r_{same,i}) in [0, 1]`
            `L_base     = (1 / N) * sum_{i=1}^N w_{0,i} * per_q_base_nll_i`.
        When Channel 0 (`Same-Rel`) has zero support for query `q_i` (`log_psame_tgt = -inf`),
        `r_{same,i} = 0` and `w_{0,i} = 1` identically. Dividing by `N >= 1` guarantees zero `0/0` hazard.
        """
        n_q = per_q_base_nll.size(0)
        if n_q == 0:
            z = per_q_base_nll.sum() * 0.0
            return z, z.detach()

        if torch.is_tensor(log_psame_tgt) and log_psame_tgt.size(0) == n_q:
            with torch.no_grad():
                lps = log_psame_tgt.detach().to(torch.float64)
                lpp = log_ppost_tgt.detach().to(torch.float64)
                has_same = torch.isfinite(lps) & torch.isfinite(lpp)
                log_rsame = torch.where(
                    has_same,
                    (lps - lpp).clamp(max=0.0),
                    torch.full_like(lps, -torch.inf),
                )
                r_same_f64 = torch.where(has_same, log_rsame.exp(), torch.zeros_like(lps))
                anti_copy_w_f64 = (1.0 - r_same_f64).clamp(0.0, 1.0)
                noncopy_util = anti_copy_w_f64.mean().to(per_q_base_nll.dtype)
            loss_base = (anti_copy_w_f64 * per_q_base_nll.double()).mean().to(per_q_base_nll.dtype)
            return loss_base, noncopy_util

        ones_util = per_q_base_nll.new_ones(())
        return per_q_base_nll.mean(), ones_util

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
        same_pair_lp = aux.get("same_pair_log_prob", None)
        same_ent_lp = aux.get("same_ent_log_prob", None)
        q_to_pair = aux.get("q_to_pair", None)
        mix_w = aux.get("facet_mixture_weights", None)
        comp_log_alpha = aux.get("comp_log_alpha", None)

        target_ent = target_quads[:, 2]
        target_rel = target_quads[:, 1]

        use_pair_fast = torch.is_tensor(pair_scores) and torch.is_tensor(q_to_pair)
        standalone_base_nll = None
        resp_base_nll = None
        noncopy_util = None

        if use_pair_fast:
            if self.mask_true_answers:
                p_ans, o_ans, rel_rows, rel_cols = TrueAnswerMasker.cached_pair_answer_masks(
                    target_quads, q_to_pair
                )
                rel_masked = rel_score.clone()
                rel_masked[rel_rows, rel_cols] = -torch.inf
                rel_nll = self.rel_loss_fn(rel_masked, target_rel)
                per_q_post = self._pair_masked_nll(
                    pair_scores, q_to_pair, target_ent, p_ans, o_ans
                )
            else:
                p_ans = o_ans = None
                rel_nll = self.rel_loss_fn(rel_score, target_rel)
                per_q_post = -pair_scores[q_to_pair, target_ent]
            post_nll = per_q_post.mean()

            if torch.is_tensor(comp_pair_scores):
                log_p0_pair = F.log_softmax(comp_pair_scores, dim=-1)
                per_q_base = (
                    self._pair_masked_nll(log_p0_pair, q_to_pair, target_ent, p_ans, o_ans)
                    if self.mask_true_answers
                    else -log_p0_pair[q_to_pair, target_ent]
                )
                full_base_nll = per_q_base.mean()
                standalone_base_nll = full_base_nll.detach()
                log_p0_tgt = log_p0_pair[q_to_pair, target_ent]
                log_ppost_tgt = pair_scores[q_to_pair, target_ent]
                log_psame_tgt = (
                    same_pair_lp[q_to_pair, target_ent]
                    if torch.is_tensor(same_pair_lp)
                    else None
                )
                resp_nll_det, base_util = self._responsibility_weighted_base_nll(
                    per_q_base.detach(), log_p0_tgt, log_ppost_tgt, comp_log_alpha=comp_log_alpha, mix_w=mix_w
                )
                resp_base_nll = resp_nll_det.detach()
                anti_copy_loss, noncopy_util = self._anti_copy_weighted_base_nll(
                    per_q_base, log_ppost_tgt, log_psame_tgt=log_psame_tgt
                )
                if self.base_weight > 0.0:
                    base_nll = anti_copy_loss
                    ent_nll = post_nll + self.base_weight * base_nll
                else:
                    base_nll = post_nll.detach() * 0.0
                    ent_nll = post_nll
            else:
                base_nll = post_nll.detach() * 0.0
                base_util = post_nll.new_ones(())
                noncopy_util = base_util
                ent_nll = post_nll
        else:
            if ent_score is None and torch.is_tensor(pair_scores) and torch.is_tensor(q_to_pair):
                ent_score = pair_scores[q_to_pair]
            comp_ent_score = aux.get("comp_ent_score", None)
            if comp_ent_score is None and torch.is_tensor(comp_pair_scores) and torch.is_tensor(q_to_pair):
                comp_ent_score = comp_pair_scores[q_to_pair]
            if same_ent_lp is None and torch.is_tensor(same_pair_lp) and torch.is_tensor(q_to_pair):
                same_ent_lp = same_pair_lp[q_to_pair]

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
                ent_masked = log_ppost_all.clone()
                ent_masked[ent_rows, ent_cols] = -torch.inf
                if log_p0_all is not None:
                    comp_masked = log_p0_all.clone()
                    comp_masked[ent_rows, ent_cols] = -torch.inf
                else:
                    comp_masked = None
                rel_masked = rel_score.clone()
                rel_masked[rel_rows, rel_cols] = -torch.inf
                per_q_post = F.cross_entropy(ent_masked, target_ent, reduction="none")
            else:
                comp_masked = log_p0_all
                rel_masked = rel_score
                per_q_post = F.nll_loss(log_ppost_all, target_ent, reduction="none")

            post_nll = per_q_post.mean()
            rel_nll = self.rel_loss_fn(rel_masked, target_rel)

            if comp_masked is not None and log_p0_all is not None:
                per_q_base = (
                    F.cross_entropy(comp_masked, target_ent, reduction="none")
                    if self.mask_true_answers
                    else F.nll_loss(log_p0_all, target_ent, reduction="none")
                )
                full_base_nll = per_q_base.mean()
                standalone_base_nll = full_base_nll.detach()
                ar = torch.arange(target_ent.size(0), device=target_ent.device)
                log_ppost_tgt = log_ppost_all[ar, target_ent]
                log_psame_tgt = (
                    same_ent_lp[ar, target_ent]
                    if torch.is_tensor(same_ent_lp)
                    else None
                )
                resp_nll_det, base_util = self._responsibility_weighted_base_nll(
                    per_q_base.detach(),
                    log_p0_all[ar, target_ent],
                    log_ppost_tgt,
                    comp_log_alpha=comp_log_alpha,
                    mix_w=mix_w,
                )
                resp_base_nll = resp_nll_det.detach()
                anti_copy_loss, noncopy_util = self._anti_copy_weighted_base_nll(
                    per_q_base, log_ppost_tgt, log_psame_tgt=log_psame_tgt
                )
                if self.base_weight > 0.0:
                    base_nll = anti_copy_loss
                    ent_nll = post_nll + self.base_weight * base_nll
                else:
                    base_nll = post_nll.detach() * 0.0
                    ent_nll = post_nll
            else:
                base_nll = post_nll.detach() * 0.0
                base_util = post_nll.new_ones(())
                noncopy_util = base_util
                ent_nll = post_nll

        predictive_loss = ent_nll + self.rel_weight * rel_nll
        total_loss = predictive_loss
        zero = total_loss.new_zeros(())

        components: dict[str, torch.Tensor] = {
            "predictive": predictive_loss.detach(),
            "entity_nll": post_nll.detach(),
            "base_em_nll": base_nll.detach(),
            "base_resp_nll": resp_base_nll if resp_base_nll is not None else base_nll.detach(),
            "standalone_base_nll": standalone_base_nll if standalone_base_nll is not None else post_nll.detach(),
            "base_utilization": base_util,
            "base_noncopy_utilization": noncopy_util if noncopy_util is not None else base_util,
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
