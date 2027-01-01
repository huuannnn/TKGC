from __future__ import annotations

import os
import sys
import time
from typing import Any, Optional

import weakref
import torch
import yaml
from tqdm import tqdm

from training.evaluation import (
    HistoricalRegimeEvaluator,
    RankingEvaluator,
    build_filter_answers_from_quads,
    compute_filtered_ranks,
    compute_raw_ranks,
)
from training.losses import PredictionNLL, TrueAnswerMasker
from profiling import EfficiencyProfiler
from training.training_diagnostics import EpochDiagnostics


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
        loss_composer: Optional[PredictionNLL] = None,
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

        if loss_composer is not None:
            self.loss_composer = loss_composer
        else:
            self.loss_composer = PredictionNLL(train_config)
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
        # Also exclude 1D bias/LayerNorm vectors and the spherical role-spectrum basis frame on S_d from L2 shrinkage:
        for pname, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or pname.endswith("role_spectrum_basis"):
                no_decay_ids.add(id(param))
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
            if not torch.is_inference(raw_target_quads) and len(self._quads_device_cache) < 8192:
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
        sparse_targets: bool = False,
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
            if sparse_targets and getattr(self.model, "_supports_sparse_target_nll", False):
                kw["_sparse_target_mask_true"] = bool(
                    getattr(self.loss_composer, "mask_true_answers", True)
                )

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

        return ent_score, rel_score, target_quads

    @torch.no_grad()
    def _clip_gradients(self, loss=None, batch=None, *, defer_check=False):
        """Return a device scalar for fused AdamW, or fail before a synchronous update."""
        named = [(name, p) for name, p in self.model.named_parameters() if p.grad is not None]
        params = [p for _, p in named]
        grads = [p.grad for p in params]
        if not grads and loss is None:
            return
        norms = torch.stack(torch._foreach_norm(grads, 2.0)) if grads else loss.new_empty(0)
        total_norm = torch.linalg.vector_norm(norms.double())
        valid = torch.isfinite(total_norm)
        if loss is not None:
            valid = valid & torch.isfinite(loss)
        if not defer_check and not torch.is_nonzero(valid):
            bad = [name for (name, _), ok in zip(named, torch.isfinite(norms).tolist()) if not ok]
            timestamp = batch[5 if len(batch) == 8 else 4] if batch is not None else None
            raise FloatingPointError(
                f"Non-finite training step before optimizer.step, target_time={timestamp}, "
                f"loss={loss}, grad_norm={total_norm}, invalid_gradient_norms={bad[:8]}"
            )
        if not grads or not self.grad_norm or self.grad_norm <= 0:
            return valid
        scale = (self.grad_norm / (total_norm + 1e-6)).clamp(max=1.0)
        for p, clipped in zip(params, torch._foreach_mul(grads, scale), strict=True):
            p.grad = clipped
        return valid

    def _guarded_update(self, loss, batch, failures):
        # Fused AdamW consumes the AMP found_inf scalar on device, including
        # weight decay, moments and step counters. Latch failures until epoch end.
        opt = self.optimizer
        fused = (failures is not None and isinstance(opt, torch.optim.AdamW)
                 and getattr(opt, "_step_supports_amp_scaling", False)
                 and all(group.get("fused") for group in opt.param_groups))
        valid = self._clip_gradients(loss, batch, defer_check=fused)
        if not fused:
            opt.step()
            return
        failed = ~valid
        if failures:
            failed = failed | failures[-1]
        failures.append(failed)
        opt.found_inf = failed.float()
        try:
            opt.step()
        finally:
            del opt.found_inf

    def _clear_step_auxiliary(self) -> None:
        self._last_auxiliary = None
        if hasattr(self.model, "last_auxiliary"):
            self.model.last_auxiliary = None

    def _step(self, batch, train: bool, _return_tensor: bool = False, *, _failures=None):
        if train:
            self.optimizer.zero_grad(set_to_none=True)

        use_sparse_nll = (
            bool(train)
            and float(getattr(self.loss_composer, "rel_weight", 0.0)) == 0.0
        )
        ent_score, rel_score, target_quads = self._forward_batch(
            batch, return_pair_only=True, sparse_targets=use_sparse_nll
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
        self._clear_step_auxiliary()

        if not train and not _return_tensor and not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite loss encountered; components={self.last_loss_components}"
            )

        standalone_cuda = train and _return_tensor and loss.is_cuda and _failures is None
        if standalone_cuda:
            _failures = []
        if train:
            loss.backward()
            self._guarded_update(loss.detach(), batch, _failures)
            self.optimizer.zero_grad(set_to_none=True)

        # Preserve the legacy snapshot monitor independently of epoch diagnostics.
        eval_metric = components.get("eval_nll", loss)
        reported = eval_metric.detach()
        if standalone_cuda and _failures:
            reported = reported.masked_fill(_failures[-1], float("nan"))
        return reported if _return_tensor else reported.item()

    def _run_epoch(self, loader, desc: str, train: bool) -> float:
        self.model.train(train)
        total_loss = torch.zeros((), device=self.device, dtype=torch.float64)
        num_batches = 0
        iterator = tqdm(loader, desc=desc, leave=False, file=sys.stdout) if train else loader
        grad_context = torch.enable_grad() if train else torch.no_grad()
        failures = [] if train and self.device.type == "cuda" else None
        with grad_context:
            for batch in iterator:
                batch_loss = self._step(batch, train=train, _return_tensor=True, _failures=failures)
                total_loss = total_loss + batch_loss
                num_batches = num_batches + 1
        if failures:
            total_loss = total_loss.masked_fill(failures[-1], float("nan"))
        mean_loss = total_loss.item() / max(num_batches, 1)
        if not (mean_loss == mean_loss and abs(mean_loss) != float("inf")):
            if failures and torch.is_nonzero(failures[-1]):
                first = torch.stack(failures).to(torch.int32).argmax().item()
                raise FloatingPointError(
                    f"Non-finite loss or gradient norm at batch {first + 1}. "
                    "Skipped this and all subsequent optimizer updates."
                )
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
        cpu_quads=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (id(target_quads), target_quads._version, id(ent_answers))
        hit = self._val_pair_mask_cache.get(key)
        if hit is not None and hit[0]() is target_quads:
            return hit[1], hit[2]

        # Build answer coordinates from the original snapshot. Pair IDs stay on device.
        source = target_quads if cpu_quads is None else cpu_quads
        seen = set()
        p_rows: list[int] = []
        o_cols: list[int] = []
        for p_idx, (s, r, o, t) in enumerate(source.detach().cpu().numpy()):
            pair = (int(s), int(r), int(t))
            if pair in seen:
                continue
            seen.add(pair)
            ans_set = ent_answers.get(pair)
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
            p_t = q_to_pair[torch.tensor(p_rows, device=target_quads.device, dtype=torch.long)]
            o_t = torch.tensor(o_cols, device=target_quads.device, dtype=torch.long)
        else:
            p_t = torch.empty(0, device=target_quads.device, dtype=torch.long)
            o_t = p_t

        if len(self._val_pair_mask_cache) < 4096:
            self._val_pair_mask_cache[key] = (weakref.ref(target_quads), p_t, o_t)
        return p_t, o_t

    def _compute_batch_filtered_reciprocal_ranks(
        self,
        ent_score: Optional[torch.Tensor],
        target_quads: torch.Tensor,
        auxiliary: Optional[dict],
        ent_answers: Optional[dict],
        cpu_quads=None,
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
            num_pairs, num_cand = pair_scores.shape
            if ent_answers is not None:
                p_mask, o_mask = self._get_cached_pair_filter_indices(
                    target_quads, q_to_pair, num_pairs, num_cand, ent_answers, cpu_quads
                )
                if p_mask.numel() > 0:
                    masked_ps = TrueAnswerMasker.exclude(pair_scores, p_mask, o_mask)
                else:
                    masked_ps = pair_scores
            else:
                masked_ps = pair_scores

            col_ids = torch.arange(num_cand, device=pair_scores.device)
            rank_chunks = []
            for st in range(0, n_q, 512):
                ed = min(st + 512, n_q)
                ps_c = masked_ps[q_to_pair[st:ed]]
                ts_c = target_scores[st:ed].unsqueeze(1)
                ties_before = (ps_c == ts_c) & (col_ids < targets[st:ed, None])
                rk_c = ((ps_c > ts_c) | ties_before).sum(dim=1) + 1
                rank_chunks.append(1.0 / rk_c.to(torch.float64))
            rr_fast = torch.cat(rank_chunks)
            invalid_ts = ~torch.isfinite(target_scores)
            if not invalid_ts.is_cuda and not torch.is_nonzero(invalid_ts.any()):
                return rr_fast
            if invalid_ts.is_cuda:
                # Zero-sync normal path: when all `target_scores` are finite, `torch.where` keeps exact `rr_fast`;
                # only fall through if any NaN/-inf target score actually occurred (checked once per epoch via `total_loss`).
                worst_rr = torch.full_like(rr_fast, 1.0 / float(max(num_cand, 1)))
                return torch.where(invalid_ts, worst_rr, rr_fast)

        scores = (
            ent_score
            if torch.is_tensor(ent_score)
            else pair_scores[q_to_pair]
        )
        flt = (
            RankingEvaluator.lookup_entity_answers(target_quads if cpu_quads is None else cpu_quads, ent_answers)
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
                        batch, return_pair_only=True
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
                        cpu_quads=batch[2][0],
                    )
                    if self._diagnostics is not None:
                        self._diagnostics.observe_eval(self, "val", batch, target_quads, components)
                        self._diagnostics.observe_ranks(self, target_quads, ent_answers, inv_ranks)
                    self._clear_step_auxiliary()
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
        try:
            self.efficiency_profiler.log_efficiency_stats(loader)
        finally:
            self._clear_step_auxiliary()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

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

    def load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        state = checkpoint["model_state_dict"]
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
        best_saved_metric: Optional[float] = None,
    ):
        prev_saved = best_metric if best_saved_metric is None else best_saved_metric
        strictly_better = (metric_value > prev_saved) if maximize else (metric_value < prev_saved)
        if strictly_better:
            self.save_checkpoint("best.pt")
            new_saved = metric_value
        else:
            new_saved = prev_saved

        patience_improved = (
            metric_value > best_metric + self.min_delta
            if maximize
            else metric_value < best_metric - self.min_delta
        )
        if patience_improved:
            return metric_value, 0, strictly_better, new_saved
        return best_metric, bad_epochs + 1, strictly_better, new_saved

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
        best_saved_val = best_val_metric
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

                best_val_metric, bad_epochs, _, best_saved_val = self._update_best_checkpoint(
                    monitored_val,
                    best_val_metric,
                    bad_epochs,
                    maximize=maximize_val,
                    best_saved_metric=best_saved_val,
                )

                if self._should_stop_early(bad_epochs):
                    elapsed_time = time.time() - fit_start_time
                    best_label = (
                        f"Best Val MRR: {best_saved_val:.6f}"
                        if maximize_val
                        else f"Best Val Loss: {best_saved_val:.6f}"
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
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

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
    ) -> dict:
        """Collect ranking metrics and optional historical regime breakdown in one pass."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self._reset_peak_vram()
        evaluator = self.evaluator if tuple(self.evaluator.ks) == tuple(ks) else RankingEvaluator(ks=ks)
        regimes = HistoricalRegimeEvaluator(regime_dataset, ks) if regime_dataset is not None else None
        modes = [(m, m.training) for m in self.model.modules()]
        try:
            self.model.eval()
            start_time = time.time()
            if regimes is None:
                def _pair_forward(b):
                    e_s, r_s, t_q = self._forward_batch(b, return_pair_only=True)
                    aux = self._last_auxiliary
                    self._clear_step_auxiliary()
                    return e_s, r_s, t_q, aux

                ranks = evaluator.collect_ranks(
                    loader=test_loader, forward_batch_fn=_pair_forward,
                    ent_answers=ent_answers, rel_answers=rel_answers,
                )
            else:
                ranks, snapshots, coverage = regimes.collect_ranks(
                    self, test_loader, evaluator, ent_answers, rel_answers
                )
                self._clear_step_auxiliary()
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
