"""Read-only, one-pass validation diagnostics for RELATE."""
from collections import defaultdict
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from training.evaluation import HistoricalRegimeEvaluator, SnapshotCoverage, compute_filtered_ranks


def _save(folder, name, rows):
    if folder is not None:
        path = Path(folder) / (name + ".csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            if not rows:
                return
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _filtered(scores, p, o, filters, strict):
    # Bound the temporary expanded query x vocabulary matrix.
    return torch.cat([
        compute_filtered_ranks(scores[p[i:i + 512]], o[i:i + 512], filters[i:i + 512], strict=strict)
        for i in range(0, len(p), 512)
    ])


@torch.no_grad()
def audit_validation(trainer, val_loader, folder="validation_audit"):
    """One native dense evaluation per validation snapshot, without accessing the test split."""
    ds = val_loader.dataset
    coverage = SnapshotCoverage(ds, "valid")
    evaluator = HistoricalRegimeEvaluator(SimpleNamespace(
        train_quads=ds.train_quads, valid_quads=ds.valid_quads, raw_num_rels=ds.raw_num_rels))
    answers = trainer._resolve_val_ent_answers(val_loader)
    model = trainer.model
    modes = [(m, m.training) for m in model.modules()]
    saved = trainer._last_auxiliary, model.last_auxiliary
    ranks, snapshots, changes, errors = [], [], [], []
    try:
        model.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=[trainer.device] if trainer.device.type == "cuda" else []):
            for batch in val_loader:
                t, start = coverage.check(trainer, batch)
                _, _, q = trainer._forward_batch(batch, return_pair_only=True)
                if not torch.equal(q.cpu(), batch[2][0].cpu()):
                    raise RuntimeError("Validation query order changed")
                aux = trainer._last_auxiliary
                scores, p = aux["pair_ent_score"], aux["q_to_pair"]
                if scores.size(1) != ds.num_nodes or not torch.isfinite(scores).all():
                    raise ValueError("Expected finite full-domain scores")
                errors.append(scores.logsumexp(1).abs().max().item())
                filters = [answers[s, r, t] for s, r in q[:, :2].tolist()]
                ranks.append(_filtered(scores, p, q[:, 2], filters, True).cpu())
                snapshots.append((q.cpu(), start))
                index = coverage.index[t]
                if index < 1 or ds.joint_times[index - 1] >= t:
                    raise ValueError("Expected an earlier snapshot")
                old, now = defaultdict(set), defaultdict(set)
                for s, r, o, _ in ds.msg_graph.get_quadruples_at(index - 1).tolist():
                    old[s, r].add(o)
                for s, r, o, _ in q.tolist():
                    now[s, r].add(o)
                for s, r, o, _ in q.tolist():
                    before, current = old[s, r], now[s, r]
                    changes.append(dict(
                        previous_t=int(ds.joint_times[index - 1]),
                        surviving=o in before,
                        mixed=bool(before & current and current - before),
                    ))
    finally:
        trainer._last_auxiliary, model.last_auxiliary = saved
        for module, training in modes:
            module.training = training
    counts = coverage.report(len(changes), len(snapshots))
    counts["max_abs_log_partition"] = max(errors, default=np.nan)
    report = evaluator.summarize_filtered(torch.cat(ranks) if ranks else torch.empty(0), snapshots, counts)
    for row, change in zip(report["records"], changes, strict=True):
        row.update(change)
    for name, surviving in (("mixed_new", False), ("mixed_surviving", True)):
        subset = [row for row in report["records"] if row["mixed"] and row["surviving"] == surviving]
        report["groups"][name] = evaluator._metrics_for_subset(subset, len(changes))
    text = evaluator.format_report(report).replace("Test", "Validation")
    report.update(text=text, validation_text=text, queries=report["records"])
    _save(folder, "coverage", [counts])
    _save(folder, "queries", report["queries"])
    _save(folder, "regimes", [dict(group=k, **v) for k, v in {**report["by_regime"], **report["groups"]}.items()])
    print(text)
    return report
