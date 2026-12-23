from __future__ import annotations

import os
import sys
import time
from contextlib import nullcontext
from typing import Any, Optional

import weakref
import torch
import yaml
from tqdm import tqdm

from evaluation import (
    HistoricalRegimeEvaluator,
    RankingEvaluator,
    build_filter_answers_from_quads,
    compute_filtered_ranks,
    compute_raw_ranks,
)
from losses import TKGLossComposer, TrueAnswerMasker
from profiling import EfficiencyProfiler
from training_diagnostics import EpochDiagnostics


class Trainer:
    """OOP training and evaluation engine for snapshot-based TKG models.

    Supports plug-and-play `loss_composer` and `evaluator` instances while keeping
    the standard dictionary-driven constructor signature:
        `Trainer(model, logger, model_config, train_config, dataset_config)`
    """

    def __init__(
        self,
        model: torch.nn.Module,
        logger: Any,
        model_config: dict,
        train_config: dict,
        dataset_config: dict,
        loss_composer: Optional[TKGLossComposer] = None,
        evaluator: Optional[RankingEvaluator] = None,
    ):
        self.model = model
        self.logger = logger
        self.model_config = model_config
        self.train_config = train_config
        self.dataset_config = dataset_config

        requested_device = train_config.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        if str(requested_device).startswith("cuda") and not torch.cuda.is_available():
            requested_device = "cpu"
        self.device = torch.device(requested_device)

        self.patience = train_config.get("patience", None)
        self.min_delta = float(train_config.get("min_delta", 0.0))
        self.num_epochs = int(train_config["max_epochs"])
        self.grad_norm = float(train_config.get("grad_norm", 1.0))
        val_monitor = str(train_config.get("val_monitor", "val_mrr")).strip().lower()
        if val_monitor not in ("val_mrr", "val_loss"):
            raise ValueError(f"Unsupported val_monitor={val_monitor!r}; expected 'val_mrr' or 'val_loss'.")
        self.val_monitor = val_monitor

        self.loss_composer = (
            loss_composer
            if loss_composer is not None
            else TKGLossComposer.from_config(train_config)
        )
        self.evaluator = evaluator if evaluator is not None else RankingEvaluator()

        self._last_auxiliary: Optional[dict] = None
        self._loss_component_values: dict[str, Any] = {}
        self._loss_component_cache: Optional[dict[str, float]] = None
        self._quads_device_cache: dict[int, tuple[Any, int, torch.Tensor]] = {}
        self._val_ent_answers_cache: dict[int, Optional[dict]] = {}
        self._val_pair_mask_cache: dict[tuple[int, int, int], tuple[Any, torch.Tensor, torch.Tensor]] = {}

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        self.save_dir = logger.get_log_dir()
        self.chkpt_dir = os.path.join(self.save_dir, "chkpt")
        os.makedirs(self.chkpt_dir, exist_ok=True)

        self._diagnostics = None
        self.diagnostics = []
        self.epoch_losses: list[float] = []
        self.val_losses: list[float] = []
        self.val_mrrs: list[float] = []

        self.model.to(self.device)
        self.loss_composer.to(self.device)
        self.efficiency_profiler = EfficiencyProfiler(
            model=self.model,
            device=self.device,
            forward_batch_fn=self._forward_batch,
            logger=self.logger,
        )

    def _build_optimizer(self) -> torch.optim.Optimizer:
        lr = float(self.train_config["lr"])
        wd = float(self.train_config["weight_decay"])
        # Eliminate direct L2 weight-decay shrinkage on raw embedding tables before spherical_project(x)
        # whenever initial embeddings are projected onto S_d (both full Riemannian and Euclidean + L2 norm).
        use_sphere_entry = bool(getattr(self.model, "spherical_manifold", True)) or bool(
            getattr(self.model, "euclidean_l2_norm", False)
        )
        no_decay_ids = (
            {
                id(p)
                for mod_name in ("entity_table", "relation_embedding")
                for p in getattr(getattr(self.model, mod_name, None), "parameters", lambda: ())()
            }
            if use_sphere_entry
            else set()
        )
        decay_params = [p for p in self.model.parameters() if p.requires_grad and id(p) not in no_decay_ids]
        nodecay_params = [p for p in self.model.parameters() if p.requires_grad and id(p) in no_decay_ids]
        param_groups = [{"params": decay_params, "weight_decay": wd}]
        if nodecay_params:
            param_groups.append({"params": nodecay_params, "weight_decay": 0.0})
        try:
            return torch.optim.AdamW(param_groups, lr=lr, fused=True)
        except (RuntimeError, TypeError):
            return torch.optim.AdamW(param_groups, lr=lr)

    def _build_scheduler(self):
        sched_mode = "max" if self.val_monitor == "val_mrr" else "min"
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode=sched_mode,
            factor=float(self.train_config.get("lr_factor", 0.5)),
            patience=int(self.train_config.get("lr_patience", 5)),
            min_lr=float(self.train_config.get("min_lr", 1e-6)),
        )

    def _prepare_batch(self, batch):
        if len(batch) == 8:
            (
                history_graph_batches,
                _target_graph_batches,
                target_quad_batches,
                _,
                history_time_batches,
                target_time_batches,
                global_history_batches,
                global_history_time_batches,
            ) = batch
        elif len(batch) == 5:
            (
                history_graph_batches,
                _target_graph_batches,
                target_quad_batches,
                history_time_batches,
                target_time_batches,
            ) = batch
            global_history_batches = None
            global_history_time_batches = None
        else:
            raise ValueError(f"Unsupported batch structure of length {len(batch)}.")

        if len(history_graph_batches) != 1:
            raise ValueError("Snapshot-level training requires batch_size=1.")

        history_graphs = history_graph_batches[0]
        src_quads = target_quad_batches[0]
        q_id = id(src_quads)
        cached_q = self._quads_device_cache.get(q_id)
        if (
            cached_q is not None
            and cached_q[0] is src_quads
            and cached_q[1] == src_quads._version
        ):
            raw_target_quads = cached_q[2]
        else:
            raw_target_quads = src_quads.to(device=self.device, dtype=torch.long)
            # An inference-only device copy cannot be saved for a later backward.
            if not torch.is_inference(raw_target_quads) and len(self._quads_device_cache) < 2048:
                self._quads_device_cache[q_id] = (
                    src_quads,
                    src_quads._version,
                    raw_target_quads,
                )

        history_times = history_time_batches[0] if history_time_batches is not None else None
        target_time = target_time_batches[0] if target_time_batches is not None else None
        global_history = (
            global_history_batches[0] if global_history_batches is not None else None
        )
        global_history_times = (
            global_history_time_batches[0]
            if global_history_time_batches is not None
            else None
        )

        return (
            history_graphs,
            raw_target_quads,
            None,  # Preserve positional unpacking in diagnostic scripts.
            history_times,
            target_time,
            global_history,
            global_history_times,
        )

    def _forward_batch(
        self,
        batch,
        return_pair_only: bool = False,
        sparse_loss_targets: bool = False,
    ):
        (
            history_graphs,
            target_quads,
            _,
            history_times,
            target_time,
            global_history,
            global_history_times,
        ) = self._prepare_batch(batch)

        kw = {}
        if return_pair_only and getattr(self.model, "_supports_pair_only", False):
            kw["_return_pair_only"] = True
        if sparse_loss_targets and getattr(self.model, "_supports_sparse_loss_targets", False):
            kw["_sparse_loss_targets"] = True

        if self._diagnostics is not None and self.model.training:
            kw["_capture_eta"] = True
        out = self.model(
            history_graphs=history_graphs,
            target_quads=target_quads,
            history_times=history_times,
            target_time=target_time,
            global_history=global_history,
            global_history_times=global_history_times,
            **kw,
        )

        if isinstance(out, tuple) and len(out) == 3:
            ent_score, rel_score, auxiliary = out
            self._last_auxiliary = auxiliary
        else:
            ent_score, rel_score = out
            self._last_auxiliary = getattr(self.model, "last_auxiliary", None)

        # Only attach labels after the complete model forward. Candidate construction
        # never consumes the current snapshot's labels, even in sparse training.
        if self._last_auxiliary is not None and "range_scores" in self._last_auxiliary:
            labels = getattr(batch[1][0], "retrieval_novel", None)
            if labels is not None:
                self._last_auxiliary["retrieval_novel"] = labels.to(target_quads.device, non_blocking=True)
        return ent_score, rel_score, target_quads

    @torch.no_grad()
    def _clip_gradients(self) -> None:
        """Global L2 clipping with PyTorch's coefficient and fresh gradient tensors."""
        params = [p for p in self.model.parameters() if p.grad is not None]
        if not params:
            return
        grads = [p.grad for p in params]
        norms = torch.stack(torch._foreach_norm(grads, 2.0))
        total_norm = torch.linalg.vector_norm(norms)
        scale = (self.grad_norm / (total_norm + 1e-6)).clamp(max=1.0)
        for p, clipped in zip(params, torch._foreach_mul(grads, scale), strict=True):
            p.grad = clipped

    def _step(self, batch, train: bool, _return_tensor: bool = False):
        if train:
            self.optimizer.zero_grad()

        ent_score, rel_score, target_quads = self._forward_batch(
            batch, return_pair_only=True, sparse_loss_targets=True
        )

        trace = {} if train and self._diagnostics is not None else None
        loss, components = self.loss_composer(
            ent_score=ent_score,
            rel_score=rel_score,
            target_quads=target_quads,
            auxiliary=self._last_auxiliary if trace is None else dict(self._last_auxiliary, loss_trace=trace),
        )
        if trace is not None:
            self._diagnostics.observe_step(self, batch, components, self._last_auxiliary.pop("_eta"), trace)
            del trace
        self.last_loss_components = components

        if not _return_tensor and not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite loss encountered; components={self.last_loss_components}"
            )

        if train:
            loss.backward()
            if self.grad_norm and self.grad_norm > 0:
                self._clip_gradients()
            self.optimizer.step()

        # Preserve the legacy snapshot monitor independently of epoch diagnostics.
        eval_metric = components.get("eval_nll", loss)
        reported = eval_metric.detach()
        return reported if _return_tensor else reported.item()

    def _run_epoch(self, loader, desc: str, train: bool) -> float:
        self.model.train(train)
        total_loss = torch.zeros((), device=self.device, dtype=torch.float64)
        range_counts = torch.zeros(2, device=self.device, dtype=torch.long)
        range_batches = 0
        num_batches = 0
        iterator = tqdm(loader, desc=desc, leave=False, file=sys.stdout) if train else loader
        grad_context = torch.enable_grad() if train else torch.no_grad()
        with grad_context:
            for batch in iterator:
                batch_loss = self._step(batch, train=train, _return_tensor=True)
                total_loss = total_loss + batch_loss
                parts = self._loss_component_values
                if train and "range_supported_count" in parts:
                    range_counts = range_counts + torch.stack((
                        parts["range_supported_count"], parts["range_novel_count"]
                    ))
                    range_batches = range_batches + 1
                num_batches = num_batches + 1
        if range_batches and self.logger is not None:
            supported, novel = range_counts.tolist()
            range_mean = getattr(getattr(loader, "dataset", None), "range_train_mean", float("nan"))
            self.logger.log(
                "TRAIN", f"Range before truncation | supported novel {supported}/{novel} "
                f"| outside support {novel - supported} | batches {range_batches}/{num_batches} "
                f"| Range loss scaled by 1/N | train support mean (diagnostic) {range_mean:.6f}",
            )
        mean_loss = total_loss.item() / max(num_batches, 1)
        if not (mean_loss == mean_loss and abs(mean_loss) != float("inf")):
            raise FloatingPointError(
                f"Non-finite epoch loss encountered ({mean_loss}); last_components={self.last_loss_components}"
            )
        return mean_loss

    def _resolve_val_ent_answers(self, val_loader, val_ent_answers: Optional[dict] = None) -> Optional[dict]:
        """Build strictly causal (`<= valid_time`) filtered entity answers from `val_loader.dataset` once."""
        if val_ent_answers is not None:
            return val_ent_answers
        ds = getattr(val_loader, "dataset", None)
        while ds is not None and hasattr(ds, "dataset") and not hasattr(ds, "valid_quads"):
            ds = getattr(ds, "dataset", None)
        if ds is None:
            return None
        ds_id = id(ds)
        if ds_id in self._val_ent_answers_cache:
            return self._val_ent_answers_cache[ds_id]
        train_q = getattr(ds, "train_quads", None)
        valid_q = getattr(ds, "valid_quads", None)
        if train_q is not None and valid_q is not None:
            raw_num_rels = getattr(ds, "raw_num_rels", self.dataset_config.get("raw_num_rels", None))
            add_inv = bool(getattr(ds, "add_inverse", self.dataset_config.get("add_inverse", True)))
            ent_ans, _ = build_filter_answers_from_quads(
                train_q,
                valid_q,
                raw_num_rels=raw_num_rels,
                add_inverse=add_inv, include_relations=False,
            )
        else:
            ent_ans = None
        self._val_ent_answers_cache[ds_id] = ent_ans
        return ent_ans

    def _get_cached_pair_filter_indices(
        self,
        target_quads: torch.Tensor,
        q_to_pair: torch.Tensor,
        num_pairs: int,
        num_candidates: int,
        ent_answers: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (id(target_quads), target_quads._version, id(ent_answers))
        hit = self._val_pair_mask_cache.get(key)
        if hit is not None and hit[0]() is target_quads:
            return hit[1], hit[2]

        q2p_list = q_to_pair.detach().cpu().tolist()
        quads_list = target_quads.detach().cpu().tolist()
        seen_pair = [False] * num_pairs
        p_rows: list[int] = []
        o_cols: list[int] = []
        for p_idx, (s, r, o, t) in zip(q2p_list, quads_list):
            if seen_pair[p_idx]:
                continue
            seen_pair[p_idx] = True
            ans_set = ent_answers.get((s, r, t))
            if ans_set:
                for ans in ans_set:
                    ans_i = int(ans)
                    if 0 <= ans_i < num_candidates:
                        p_rows.append(p_idx)
                        o_cols.append(ans_i)
            elif 0 <= int(o) < num_candidates:
                p_rows.append(p_idx)
                o_cols.append(int(o))

        if p_rows:
            p_t = torch.tensor(p_rows, device=target_quads.device, dtype=torch.long)
            o_t = torch.tensor(o_cols, device=target_quads.device, dtype=torch.long)
        else:
            p_t = torch.empty(0, device=target_quads.device, dtype=torch.long)
            o_t = p_t

        if len(self._val_pair_mask_cache) < 512:
            self._val_pair_mask_cache[key] = (weakref.ref(target_quads), p_t, o_t)
        return p_t, o_t

    def _compute_batch_filtered_reciprocal_ranks(
        self,
        ent_score: Optional[torch.Tensor],
        target_quads: torch.Tensor,
        auxiliary: Optional[dict],
        ent_answers: Optional[dict],
    ) -> torch.Tensor:
        """Exact filtered reciprocal ranks `1 / rank_i` matching `RankingEvaluator` without `[Q, |V|]` expansion."""
        targets = target_quads[:, 2]
        n_q = targets.numel()
        if n_q == 0:
            return torch.empty(0, device=self.device, dtype=torch.float64)

        pair_scores = auxiliary.get("pair_ent_score") if isinstance(auxiliary, dict) else None
        q_to_pair = auxiliary.get("q_to_pair") if isinstance(auxiliary, dict) else None
        if torch.is_tensor(pair_scores) and torch.is_tensor(q_to_pair):
            target_scores = pair_scores[q_to_pair, targets]
            if bool(torch.isfinite(target_scores).all()):
                num_pairs, num_cand = pair_scores.shape
                if ent_answers is not None:
                    p_mask, o_mask = self._get_cached_pair_filter_indices(
                        target_quads, q_to_pair, num_pairs, num_cand, ent_answers
                    )
                    if p_mask.numel() > 0:
                        masked_ps = TrueAnswerMasker.exclude(pair_scores, p_mask, o_mask)
                    else:
                        masked_ps = pair_scores
                else:
                    masked_ps = pair_scores

                col_ids = torch.arange(num_cand, device=pair_scores.device)
                rank_chunks = []
                for st in range(0, n_q, 2048):
                    ed = min(st + 2048, n_q)
                    ps_c = masked_ps[q_to_pair[st:ed]]
                    ts_c = target_scores[st:ed].unsqueeze(1)
                    ties_before = (ps_c == ts_c) & (col_ids < targets[st:ed, None])
                    rk_c = ((ps_c > ts_c) | ties_before).sum(dim=1) + 1
                    rank_chunks.append(1.0 / rk_c.to(torch.float64))
                return torch.cat(rank_chunks)

        scores = (
            ent_score
            if torch.is_tensor(ent_score)
            else pair_scores[q_to_pair]
        )
        flt = (
            RankingEvaluator.lookup_entity_answers(target_quads, ent_answers)
            if ent_answers is not None
            else None
        )
        ranks = (
            compute_filtered_ranks(scores, targets, flt, strict=self.evaluator.strict_filter)
            if flt is not None
            else compute_raw_ranks(scores, targets)
        )
        return 1.0 / ranks.to(torch.float64)

    def _run_val_epoch(
        self,
        loader,
        ent_answers: Optional[dict] = None,
    ) -> tuple[float, float]:
        """Single-pass validation computing exact predictive NLL (`val_loss`) and query-weighted Filtered MRR."""
        if ent_answers is None:
            ent_answers = self._resolve_val_ent_answers(loader)
        was_training = bool(self.model.training)
        total_loss = torch.zeros((), device=self.device, dtype=torch.float64)
        total_rr = torch.zeros((), device=self.device, dtype=torch.float64)
        num_batches = 0
        num_queries = 0
        try:
            self.model.eval()
            with torch.no_grad():
                for batch in loader:
                    ent_score, rel_score, target_quads = self._forward_batch(
                        batch, return_pair_only=True, sparse_loss_targets=False
                    )
                    loss, components = self.loss_composer(
                        ent_score=ent_score,
                        rel_score=rel_score,
                        target_quads=target_quads,
                        auxiliary=self._last_auxiliary,
                    )
                    self.last_loss_components = components
                    eval_metric = components.get("eval_nll", loss).detach()
                    total_loss = total_loss + eval_metric
                    num_batches = num_batches + 1

                    inv_ranks = self._compute_batch_filtered_reciprocal_ranks(
                        ent_score=ent_score,
                        target_quads=target_quads,
                        auxiliary=self._last_auxiliary,
                        ent_answers=ent_answers,
                    )
                    if self._diagnostics is not None:
                        self._diagnostics.observe_eval(self, "val", batch, target_quads, components)
                        self._diagnostics.observe_ranks(self, target_quads, ent_answers, inv_ranks)
                    total_rr = total_rr + inv_ranks.sum()
                    num_queries = num_queries + int(inv_ranks.numel())
        finally:
            self.model.train(was_training)

        mean_loss = total_loss.item() / max(num_batches, 1)
        if not (mean_loss == mean_loss and abs(mean_loss) != float("inf")):
            raise FloatingPointError(
                f"Non-finite validation loss encountered ({mean_loss}); last_components={self.last_loss_components}"
            )
        val_mrr = total_rr.item() / max(num_queries, 1)
        return mean_loss, val_mrr

    def _run_timed_val_epoch(self, loader, ent_answers: Optional[dict] = None):
        self._reset_peak_vram()
        start_time = time.time()
        val_loss, val_mrr = self._run_val_epoch(loader, ent_answers=ent_answers)
        elapsed_time = time.time() - start_time
        vram_msg = self._get_vram_msg("Validation")
        return val_loss, val_mrr, elapsed_time, vram_msg

    def _run_timed_epoch(self, loader, desc: str, train: bool):
        self._reset_peak_vram()
        start_time = time.time()
        loss = self._run_epoch(loader, desc=desc, train=train)
        elapsed_time = time.time() - start_time
        vram_msg = self._get_vram_msg("Train" if train else "Validation")
        return loss, elapsed_time, vram_msg

    def _reset_peak_vram(self) -> None:
        self.efficiency_profiler.vram.reset_peak()

    def _get_vram_msg(self, tag: str) -> Optional[str]:
        return self.efficiency_profiler.vram.get_message(tag)

    def _log_vram(self, tag: str) -> None:
        self.efficiency_profiler.vram.log(tag)

    def _log_vram_messages(self, *messages: Optional[str]) -> None:
        self.efficiency_profiler.vram.log_messages(*messages)

    def log_efficiency_stats(self, loader) -> None:
        self.efficiency_profiler.log_efficiency_stats(loader)

    def save_configs(self) -> None:
        clean_ds_cfg = {k: v for k, v in self.dataset_config.items() if not str(k).startswith("_")}
        config = {
            "model": self.model_config,
            "training": self.train_config,
            "dataset": clean_ds_cfg,
        }
        path = os.path.join(self.save_dir, "config.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        self.logger.log_config(self.model_config, self.train_config, clean_ds_cfg)
        self.logger.log("SAVE", f"Config saved to {path}")

    def save_checkpoint(self, filename: str) -> None:
        path = os.path.join(self.chkpt_dir, filename)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epoch_losses": self.epoch_losses,
                "diagnostics": self.diagnostics,
                "val_losses": self.val_losses,
                "val_mrrs": self.val_mrrs,
            },
            path,
        )
        self.logger.log_checkpoint_saved(path)

    def _upgrade_shared_query(self, state, optimizer_state):
        """Map a matching single-query checkpoint to two identity heads."""
        prefix = "inductive_composer."
        heads = {prefix + head + "." + name for head in ("base_head", "facet_head")
                 for name in ("weight", "bias")}
        current = self.model.state_dict()
        if set(current) - set(state) != heads or set(state) - set(current):
            return

        # AdamW restores slots by position. Insert unused IDs at the new positions
        # so that existing tensors keep their moments, even after the insertions.
        params = dict(self.model.named_parameters())
        added = {id(params[name]) for name in heads}
        groups = optimizer_state["param_groups"]
        next_id = max(i for group in groups for i in group["params"]) + 1
        for saved, live in zip(groups, self.optimizer.param_groups, strict=True):
            old = iter(saved["params"])
            ids = []
            for param in live["params"]:
                if id(param) in added:
                    ids.append(next_id)
                    next_id = next_id + 1
                else:
                    ids.append(next(old))
            if next(old, None) is not None:
                raise ValueError("Incompatible optimizer state for shared-query checkpoint")
            saved["params"] = ids
        for name in heads:
            ref = current[name]
            state[name] = (torch.eye(ref.size(0), device=ref.device, dtype=ref.dtype)
                           if name.endswith(".weight") else torch.zeros_like(ref))
        self.logger.log("INFO", "Restoring shared query as independent identity Base and Facet heads")

    def load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        state = checkpoint["model_state_dict"]
        self._upgrade_shared_query(state, checkpoint["optimizer_state_dict"])
        self.model.load_state_dict(state)
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.diagnostics = checkpoint.get("diagnostics", [])
        self.epoch_losses = checkpoint.get("epoch_losses", [])
        self.val_losses = checkpoint.get("val_losses", [])
        self.val_mrrs = checkpoint.get("val_mrrs", [])
        self.logger.log_checkpoint_loaded(path)

    def _step_scheduler(self, metric_value: float) -> None:
        old_lr = self.optimizer.param_groups[0]["lr"]
        self.scheduler.step(metric_value)
        new_lr = self.optimizer.param_groups[0]["lr"]
        if new_lr < old_lr:
            self.logger.log("INFO", f"Learning rate reduced: {old_lr} -> {new_lr}")

    def _update_best_checkpoint(
        self,
        metric_value: float,
        best_metric: float,
        bad_epochs: int,
        maximize: bool = False,
    ):
        improved = (
            metric_value > best_metric + self.min_delta
            if maximize
            else metric_value < best_metric - self.min_delta
        )
        if improved:
            self.save_checkpoint("best.pt")
            return metric_value, 0, True
        return best_metric, bad_epochs + 1, False

    def _should_stop_early(self, bad_epochs: int) -> bool:
        return self.patience is not None and bad_epochs >= self.patience

    def _log_training_summary(self, train_times: list[float], val_times: list[float]) -> None:
        if not self.epoch_losses:
            return
        avg_train_loss = sum(self.epoch_losses) / len(self.epoch_losses)
        avg_train_time = sum(train_times) / len(train_times)
        self.logger.log(
            "INFO",
            f"Avg online snapshot eval_nll: {avg_train_loss:.6f} | Avg Train Time: {avg_train_time:.2f}s",
        )
        if self.val_losses:
            avg_val_loss = sum(self.val_losses) / len(self.val_losses)
            avg_val_time = sum(val_times) / len(val_times)
            if self.val_mrrs:
                best_val_mrr = max(self.val_mrrs)
                self.logger.log(
                    "INFO",
                    f"Avg validation snapshot eval_nll: {avg_val_loss:.6f} | Best Val MRR: {best_val_mrr:.6f} | Avg Val Time: {avg_val_time:.2f}s",
                )
            else:
                self.logger.log(
                    "INFO",
                    f"Avg validation snapshot eval_nll: {avg_val_loss:.6f} | Avg Val Time: {avg_val_time:.2f}s",
                )

    def fit(
        self,
        train_loader,
        val_loader=None,
        val_ent_answers: Optional[dict] = None,
        *,
        diagnostics: bool = False,
    ) -> dict[str, Any]:
        try:
            return self._fit(train_loader, val_loader, val_ent_answers, diagnostics)
        finally:
            self._diagnostics = None

    def _fit(self, train_loader, val_loader, val_ent_answers, diagnostics):
        maximize_val = self.val_monitor == "val_mrr"
        best_val_metric = float("-inf") if maximize_val else float("inf")
        bad_epochs = 0
        train_times: list[float] = []
        val_times: list[float] = []
        fit_start_time = time.time()
        resolved_val_ent_ans = (
            self._resolve_val_ent_answers(val_loader, val_ent_answers)
            if val_loader is not None
            else None
        )

        self.logger.log(
            "INFO",
            f"Starting training for {self.num_epochs} epochs on device: {self.device} (monitor={self.val_monitor})",
        )

        for epoch in range(1, self.num_epochs + 1):
            if diagnostics:
                self._diagnostics = EpochDiagnostics(self, epoch, train_loader.dataset,
                                                     val_loader.dataset if val_loader is not None else None)
            train_loss, train_time, train_vram_msg = self._run_timed_epoch(
                train_loader,
                desc=f"[{epoch}/{self.num_epochs}] Train",
                train=True,
            )
            self.epoch_losses.append(train_loss)
            train_times.append(train_time)
            self.logger.log_train_epoch(epoch, train_loss, train_time)

            val_loss = None
            val_mrr = None
            if val_loader is not None:
                val_loss, val_mrr, val_time, val_vram_msg = self._run_timed_val_epoch(
                    val_loader,
                    ent_answers=resolved_val_ent_ans,
                )
                self.val_losses.append(val_loss)
                self.val_mrrs.append(val_mrr)
                val_times.append(val_time)
                try:
                    self.logger.log_val_epoch(epoch, val_loss, val_time, mrr=val_mrr)
                except TypeError:
                    self.logger.log_val_epoch(epoch, val_loss, val_time)

                self._log_vram_messages(train_vram_msg, val_vram_msg)
            else:
                self._log_vram_messages(train_vram_msg)

            try:
                self.logger.log_metrics(epoch, train_loss, val_loss, val_mrr)
            except TypeError:
                self.logger.log_metrics(epoch, train_loss, val_loss)

            if diagnostics:
                self._diagnostics.evaluate_train(self)
                self.diagnostics.append(self._diagnostics.finish(self))
                self._diagnostics = None
            if val_loader is not None:
                monitored_val = val_mrr if maximize_val else val_loss
                self._step_scheduler(monitored_val)

                best_val_metric, bad_epochs, _ = self._update_best_checkpoint(
                    monitored_val,
                    best_val_metric,
                    bad_epochs,
                    maximize=maximize_val,
                )

                if self._should_stop_early(bad_epochs):
                    elapsed_time = time.time() - fit_start_time
                    best_label = (
                        f"Best Val MRR: {best_val_metric:.6f}"
                        if maximize_val
                        else f"Best Val Loss: {best_val_metric:.6f}"
                    )
                    self.logger.log(
                        "INFO",
                        f"Stopped at epoch {epoch} | "
                        f"{best_label} | "
                        f"No improvement for {bad_epochs} epochs | "
                        f"Elapsed Time: {elapsed_time:.2f}s",
                    )
                    break
        self.save_checkpoint("final.pt")
        self.logger.log_training_completed()
        self._log_training_summary(train_times, val_times)

        history = {"train": self.epoch_losses, "val": self.val_losses, "val_mrr": self.val_mrrs}
        if diagnostics:
            history["diagnostics"] = self.diagnostics
        return history

    def _get_entity_filter_answers(self, quads: torch.Tensor, ent_answers: dict) -> list[set[int]]:
        return RankingEvaluator.lookup_entity_answers(quads, ent_answers)

    def _get_relation_filter_answers(self, quads: torch.Tensor, rel_answers: dict) -> list[set[int]]:
        return RankingEvaluator.lookup_relation_answers(quads, rel_answers)

    def _log_filter_metrics(self, name: str, metrics: dict) -> None:
        self.logger.log(
            "TEST",
            f"{name} Filter MRR: {metrics['mrr']:.6f} | "
            f"Hits@1: {metrics['hits@1']:.6f} | "
            f"Hits@3: {metrics['hits@3']:.6f} | "
            f"Hits@10: {metrics['hits@10']:.6f}",
        )

    @torch.no_grad()
    def test(
        self,
        test_loader,
        ent_answers: Optional[dict] = None,
        rel_answers: Optional[dict] = None,
        ks: tuple[int, ...] = (1, 3, 10),
        *,
        regime_dataset=None,
        retrieval_audit: bool = False,
    ) -> dict:
        """Collect optional regimes and retrieval diagnostics in the same ranking pass."""
        if retrieval_audit:
            from diagnose_retrieval import capture_retrieval, summarize_retrieval

            if regime_dataset is None or ent_answers is None:
                raise ValueError("Retrieval audit requires regime_dataset and ent_answers")
        self._reset_peak_vram()
        evaluator = self.evaluator if tuple(self.evaluator.ks) == tuple(ks) else RankingEvaluator(ks=ks)
        regimes = HistoricalRegimeEvaluator(regime_dataset, ks) if regime_dataset is not None else None
        modes = [(m, m.training) for m in self.model.modules()]
        try:
            self.model.eval()
            start_time = time.time()
            if regimes is None:
                ranks = evaluator.collect_ranks(
                    loader=test_loader, forward_batch_fn=self._forward_batch,
                    ent_answers=ent_answers, rel_answers=rel_answers,
                )
            else:
                capture = (capture_retrieval(self, ent_answers, evaluator.strict_filter)
                           if retrieval_audit else nullcontext((None, None)))
                with capture as (forward, observations):
                    ranks, snapshots, coverage = regimes.collect_ranks(
                        self, test_loader, evaluator, ent_answers, rel_answers, forward_batch_fn=forward
                    )
            test_time = time.time() - start_time
        finally:
            for module, mode in modes:
                module.training = mode

        metrics = evaluator.summarize_ranks(ranks)
        metrics["test_time"] = test_time
        self.logger.log("TEST", f"Ranking test completed in {test_time:.2f}s")
        self._log_filter_metrics("Entity", metrics["entity"]["filter"])
        if "relation" in metrics:
            self._log_filter_metrics("Relation", metrics["relation"]["filter"])
        self._log_vram("Test")

        if regimes is not None:
            report = regimes.summarize_filtered(ranks["ent_filter"], snapshots, coverage)
            metrics["regime_report"] = report
            if retrieval_audit:
                metrics["retrieval_report"] = summarize_retrieval(observations, report, regime_dataset.raw_num_rels)
            self._log_regime_report(report)
        return metrics

    def _log_regime_report(self, report):
        for line in HistoricalRegimeEvaluator.format_report(report).splitlines():
            self.logger.log("TEST", line)

    def test_by_regime(
        self,
        test_loader,
        dataset,
        ent_answers: Optional[dict] = None,
        ks: tuple[int, ...] = (1, 3, 10),
        log_report: bool = True,
    ) -> dict:
        """Evaluate filtered entity ranking split across Repeat, Cross-Relation, New-Tail, and Unseen."""
        regime_eval = HistoricalRegimeEvaluator(dataset=dataset, ks=ks)
        report = regime_eval.evaluate(
            trainer=self,
            loader=test_loader,
            ent_answers=ent_answers,
        )
        if log_report and self.logger is not None:
            self._log_regime_report(report)
        return report

    @property
    def last_loss_components(self) -> dict[str, float]:
        if self._loss_component_cache is None:
            values = dict(self._loss_component_values)
            tensors = [
                (key, value)
                for key, value in values.items()
                if torch.is_tensor(value)
            ]
            if tensors:
                device = tensors[0][1].device
                packed = torch.stack(
                    [
                        value.detach().to(device=device, dtype=torch.float64).reshape(())
                        for _, value in tensors
                    ]
                )
                numbers = packed.cpu().tolist()
                values.update({key: num for (key, _), num in zip(tensors, numbers)})
            self._loss_component_cache = values
        return self._loss_component_cache

    @last_loss_components.setter
    def last_loss_components(self, values: dict[str, Any]) -> None:
        self._loss_component_values = dict(values)
        self._loss_component_cache = None
