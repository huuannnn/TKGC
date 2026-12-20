from __future__ import annotations

import os
import sys
import time
from typing import Any, Optional

import torch
import yaml
from tqdm import tqdm

from evaluation import (
    HistoricalRegimeEvaluator,
    RankingEvaluator,
    compute_filtered_ranks,
    compute_raw_ranks,
)
from losses import TKGLossComposer
from profiling import EfficiencyProfiler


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

        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

        self.save_dir = logger.get_log_dir()
        self.chkpt_dir = os.path.join(self.save_dir, "chkpt")
        os.makedirs(self.chkpt_dir, exist_ok=True)

        self.epoch_losses: list[float] = []
        self.val_losses: list[float] = []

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
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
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
                _history_quad_batches,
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
            if len(self._quads_device_cache) < 2048:
                self._quads_device_cache[q_id] = (
                    src_quads,
                    src_quads._version,
                    raw_target_quads,
                )
        history_triples = raw_target_quads[:0]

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
            history_triples,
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
            history_triples,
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

        out = self.model(
            history_graphs=history_graphs,
            target_quads=target_quads,
            history_triples=history_triples,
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

    def _step(self, batch, train: bool, _return_tensor: bool = False):
        if train:
            self.optimizer.zero_grad()

        ent_score, rel_score, target_quads = self._forward_batch(
            batch, return_pair_only=True, sparse_loss_targets=True
        )

        loss, components = self.loss_composer(
            ent_score=ent_score,
            rel_score=rel_score,
            target_quads=target_quads,
            auxiliary=self._last_auxiliary,
        )
        self.last_loss_components = components

        if not _return_tensor and not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite loss encountered; components={self.last_loss_components}"
            )

        if train:
            loss.backward()
            ent_dec = getattr(self.model, "ent_decoder", None)
            if ent_dec is not None:
                grads = [p.grad.detach() for p in ent_dec.parameters() if p.grad is not None]
                if grads:
                    g_norm = torch.sqrt(sum(g.double().square().sum() for g in grads))
                    components = dict(components)
                    components["base_decoder_grad_norm"] = g_norm.to(dtype=loss.dtype)
                    self.last_loss_components = components
            if self.grad_norm and self.grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
            self.optimizer.step()

        reported = loss.detach()
        return reported if _return_tensor else reported.item()

    def _run_epoch(self, loader, desc: str, train: bool) -> float:
        self.model.train(train)
        total_loss = torch.zeros((), device=self.device, dtype=torch.float64)
        num_batches = 0
        iterator = tqdm(loader, desc=desc, leave=False, file=sys.stdout) if train else loader
        grad_context = torch.enable_grad() if train else torch.no_grad()
        with grad_context:
            for batch in iterator:
                batch_loss = self._step(batch, train=train, _return_tensor=True)
                total_loss.add_(batch_loss.to(dtype=torch.float64))
                num_batches += 1
        mean_loss = total_loss.item() / max(num_batches, 1)
        if not (mean_loss == mean_loss and abs(mean_loss) != float("inf")):
            raise FloatingPointError(
                f"Non-finite epoch loss encountered ({mean_loss}); last_components={self.last_loss_components}"
            )
        return mean_loss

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
        config = {
            "model": self.model_config,
            "training": self.train_config,
            "dataset": self.dataset_config,
        }
        path = os.path.join(self.save_dir, "config.yaml")
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        self.logger.log_config(self.model_config, self.train_config, self.dataset_config)
        self.logger.log("SAVE", f"Config saved to {path}")

    def save_checkpoint(self, filename: str) -> None:
        path = os.path.join(self.chkpt_dir, filename)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epoch_losses": self.epoch_losses,
                "val_losses": self.val_losses,
            },
            path,
        )
        self.logger.log_checkpoint_saved(path)

    def load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epoch_losses = checkpoint.get("epoch_losses", [])
        self.val_losses = checkpoint.get("val_losses", [])
        self.logger.log_checkpoint_loaded(path)

    def _step_scheduler(self, val_loss: float) -> None:
        old_lr = self.optimizer.param_groups[0]["lr"]
        self.scheduler.step(val_loss)
        new_lr = self.optimizer.param_groups[0]["lr"]
        if new_lr < old_lr:
            self.logger.log("INFO", f"Learning rate reduced: {old_lr} -> {new_lr}")

    def _update_best_checkpoint(self, val_loss: float, best_val_loss: float, bad_epochs: int):
        improved = val_loss < best_val_loss - self.min_delta
        if improved:
            self.save_checkpoint("best.pt")
            return val_loss, 0, True
        return best_val_loss, bad_epochs + 1, False

    def _should_stop_early(self, bad_epochs: int) -> bool:
        return self.patience is not None and bad_epochs >= self.patience

    def _log_training_summary(self, train_times: list[float], val_times: list[float]) -> None:
        if not self.epoch_losses:
            return
        avg_train_loss = sum(self.epoch_losses) / len(self.epoch_losses)
        avg_train_time = sum(train_times) / len(train_times)
        self.logger.log(
            "INFO",
            f"Avg Train Loss: {avg_train_loss:.6f} | Avg Train Time: {avg_train_time:.2f}s",
        )
        if self.val_losses:
            avg_val_loss = sum(self.val_losses) / len(self.val_losses)
            avg_val_time = sum(val_times) / len(val_times)
            self.logger.log(
                "INFO",
                f"Avg Val Loss: {avg_val_loss:.6f} | Avg Val Time: {avg_val_time:.2f}s",
            )

    def fit(self, train_loader, val_loader=None) -> dict[str, list[float]]:
        best_val_loss = float("inf")
        bad_epochs = 0
        train_times: list[float] = []
        val_times: list[float] = []
        fit_start_time = time.time()

        self.logger.log(
            "INFO",
            f"Starting training for {self.num_epochs} epochs on device: {self.device}",
        )

        for epoch in range(1, self.num_epochs + 1):
            train_loss, train_time, train_vram_msg = self._run_timed_epoch(
                train_loader,
                desc=f"[{epoch}/{self.num_epochs}] Train",
                train=True,
            )
            self.epoch_losses.append(train_loss)
            train_times.append(train_time)
            self.logger.log_train_epoch(epoch, train_loss, train_time)

            val_loss = None
            if val_loader is not None:
                val_loss, val_time, val_vram_msg = self._run_timed_epoch(
                    val_loader,
                    desc=f"[{epoch}/{self.num_epochs}] Val",
                    train=False,
                )
                self.val_losses.append(val_loss)
                val_times.append(val_time)
                self.logger.log_val_epoch(epoch, val_loss, val_time)

                self._log_vram_messages(train_vram_msg, val_vram_msg)
                self._step_scheduler(val_loss)

                best_val_loss, bad_epochs, _ = self._update_best_checkpoint(
                    val_loss, best_val_loss, bad_epochs
                )

                if self._should_stop_early(bad_epochs):
                    elapsed_time = time.time() - fit_start_time
                    self.logger.log(
                        "INFO",
                        f"Stopped at epoch {epoch} | "
                        f"Best Val Loss: {best_val_loss:.6f} | "
                        f"No improvement for {bad_epochs} epochs | "
                        f"Elapsed Time: {elapsed_time:.2f}s",
                    )
                    break
            else:
                self._log_vram_messages(train_vram_msg)

            self.logger.log_metrics(epoch, train_loss, val_loss)

        self.save_checkpoint("final.pt")
        self.logger.log_training_completed()
        self._log_training_summary(train_times, val_times)

        return {"train": self.epoch_losses, "val": self.val_losses}

    def _get_entity_filter_answers(self, quads: torch.Tensor, ent_answers: dict) -> list[set[int]]:
        return RankingEvaluator.lookup_entity_answers(quads, ent_answers)

    def _get_relation_filter_answers(self, quads: torch.Tensor, rel_answers: dict) -> list[set[int]]:
        return RankingEvaluator.lookup_relation_answers(quads, rel_answers)

    @staticmethod
    def _compute_raw_and_filtered_ranks(scores, targets, filter_answers=None):
        raw_ranks = compute_raw_ranks(scores, targets)
        filtered_ranks = (
            raw_ranks
            if filter_answers is None
            else compute_filtered_ranks(scores, targets, filter_answers)
        )
        return raw_ranks, filtered_ranks

    def _log_filter_metrics(self, name: str, metrics: dict) -> None:
        self.logger.log(
            "TEST",
            f"{name} Filter MRR: {metrics['mrr']:.6f} | "
            f"Hits@1: {metrics['hits@1']:.6f} | "
            f"Hits@3: {metrics['hits@3']:.6f} | "
            f"Hits@10: {metrics['hits@10']:.6f}",
        )

    def test(
        self,
        test_loader,
        ent_answers: Optional[dict] = None,
        rel_answers: Optional[dict] = None,
        ks: tuple[int, ...] = (1, 3, 10),
    ) -> dict:
        self._reset_peak_vram()
        self.model.eval()
        evaluator = (
            self.evaluator
            if tuple(self.evaluator.ks) == tuple(ks)
            else RankingEvaluator(ks=ks)
        )

        start_time = time.time()
        ranks = evaluator.collect_ranks(
            loader=test_loader,
            forward_batch_fn=self._forward_batch,
            ent_answers=ent_answers,
            rel_answers=rel_answers,
        )
        test_time = time.time() - start_time

        metrics = evaluator.summarize_ranks(ranks)
        metrics["test_time"] = test_time

        self.logger.log("TEST", f"Ranking test completed in {test_time:.2f}s")
        self._log_filter_metrics("Entity", metrics["entity"]["filter"])
        self._log_filter_metrics("Relation", metrics["relation"]["filter"])
        self._log_vram("Test")

        return metrics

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
            for line in HistoricalRegimeEvaluator.format_report(report).splitlines():
                self.logger.log("TEST", line)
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
