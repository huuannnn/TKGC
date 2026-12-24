"""Epoch diagnostics for RELATE. No optimizer or parameter-gradient writes."""
import csv
import itertools
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from training.evaluation import HistoricalRegimeEvaluator, SnapshotCoverage


def eta_metrics(trace, eta):
    """Native gradients on unique pair rows, before clipping. No backward into parameters."""
    gradients, norms, metrics = {}, {}, {}
    for name in ("post", "base", "range", "filtered"):
        term = trace["range_objective" if name == "range" else name]
        if name == "filtered" and term is trace["post"]:
            grad = gradients["post"]
        elif term is None:
            grad = None
        else:
            # A supported independent Range objective has zero derivative at eta.
            # An absent objective stays unavailable above. Zero norms have no cosine.
            grad, = torch.autograd.grad(term, eta, retain_graph=True,
                                        materialize_grads=(name == "range"))
            grad = grad.detach().flatten().double()
        gradients[name] = grad
        norms[name] = (torch.linalg.vector_norm(grad) if grad is not None
                       else eta.new_tensor(float("nan"), dtype=torch.double))
        metrics[f"norm_{name}"] = norms[name]
    for a, b in itertools.combinations(gradients, 2):
        u, v = gradients[a], gradients[b]
        value = eta.new_tensor(float("nan"), dtype=torch.double)
        if u is not None and v is not None:
            value = torch.where((norms[a] > 1e-12) & (norms[b] > 1e-12),
                                u.dot(v) / (norms[a] * norms[b]), value)
        metrics[f"cos_{a}_{b}"] = value
    return metrics


class EpochDiagnostics:
    def __init__(self, trainer, epoch, train, valid):
        self.row = dict(epoch=epoch, lr=trainer.optimizer.param_groups[0]["lr"])
        self.coverage = {"online": SnapshotCoverage(train, "train"),
                         "train": SnapshotCoverage(train, "train")}
        if valid is not None:
            self.coverage["val"] = SnapshotCoverage(valid, "valid")
        self.online = []
        self.nll = {"train": [], "val": []}
        self.snapshots = []
        self.ranks = {"post": []}

    def observe_step(self, trainer, batch, parts, eta, trace):
        self.coverage["online"].check(trainer, batch)
        grad, = torch.autograd.grad(trace["filtered"], eta, retain_graph=True)
        self.online.append(dict(total=parts["total"], post=parts["post_objective"],
                                norm_post=grad.detach().norm()))

    def _coverage(self, split, n, batches):
        counts = self.coverage[split].report(n, batches)
        self.row.update({f"{split}_{k}": v for k, v in counts.items() if k != "split"})
        if not counts["full"]:
            raise ValueError(f"Incomplete {split} diagnostics: {counts}")
        return counts

    def observe_eval(self, trainer, split, batch, q, parts):
        _, start = self.coverage[split].check(trainer, batch)
        if not torch.equal(q.cpu(), batch[2][0].cpu()):
            raise ValueError("Query order changed during evaluation")
        self.nll[split].append((len(q), parts["entity_nll"]))
        if split == "val":
            self.snapshots.append((q.cpu(), start))

    def observe_ranks(self, trainer, q, answers, post_rr):
        if answers is None:
            raise ValueError("Filtered ranking requires validation answers")
        self.ranks["post"].append(post_rr.reciprocal().round().long().cpu())

    @torch.no_grad()
    def evaluate_train(self, trainer):
        # Index directly to avoid a second pass through the shuffled sampler.
        ds = self.coverage["train"].ds
        model = trainer.model
        modes = [(m, m.training) for m in model.modules()]
        buffers = [(b, b.clone()) for b in model.buffers()]
        old_aux, model_aux = trainer._last_auxiliary, model.last_auxiliary
        py, np_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[trainer.device] if trainer.device.type == "cuda" else []):
                model.eval()
                for i in range(len(ds)):
                    batch = ds.collate_fn([ds[i]])
                    ent, rel, q = trainer._forward_batch(batch, return_pair_only=True, sparse_loss_targets=True)
                    _, parts = trainer.loss_composer(ent, rel, q, trainer._last_auxiliary)
                    self.observe_eval(trainer, "train", batch, q, parts)
        finally:
            random.setstate(py)
            np.random.set_state(np_state)
            trainer._last_auxiliary, model.last_auxiliary = old_aux, model_aux
            for b, saved in buffers:
                b.copy_(saved)
            for m, mode in modes:
                m.training = mode

    def finish(self, trainer):
        row = self.row
        self._coverage("online", self.coverage["online"].n, len(self.online))
        values = torch.stack([torch.stack(list(s.values())) for s in self.online]).cpu().numpy()
        for key, x in zip(self.online[0], values.T, strict=True):
            if not np.isfinite(x).all():
                raise FloatingPointError(key)
            row[key] = float(x.mean())
            row[key + "_batches"] = len(x)
        for split, entries in self.nll.items():
            if split not in self.coverage:
                continue
            n = sum(item[0] for item in entries)
            counts = self._coverage(split, n, len(entries))
            for i, branch in enumerate(("post",), 1):
                row[f"{split}_{branch}_nll"] = sum(k[0] * k[i].double() for k in entries).item() / n
                if not np.isfinite(row[f"{split}_{branch}_nll"]):
                    raise FloatingPointError(f"Non-finite {split} {branch} NLL")
            if split == "val":
                ds = self.coverage[split].ds
                evaluator = HistoricalRegimeEvaluator(SimpleNamespace(
                    raw_num_rels=ds.raw_num_rels, train_quads=ds.train_quads, valid_quads=ds.valid_quads))
                for name, ranks in self.ranks.items():
                    report = evaluator.summarize_filtered(torch.cat(ranks), self.snapshots, counts)
                    for group, data in {**report["by_regime"], **report["groups"]}.items():
                        prefix = f"{name}_{group.split()[0]}" if not group.startswith("unseen_pair (") else f"{name}_{group.split()[1][1:-1]}"
                        for key in ("count", "mrr", "mrr_se"):
                            row[f"{prefix}_{key}"] = data[key]
                        row[f"{prefix}_small_n"] = 0 < data["count"] < 50
                    for key in ("macro_mrr", "macro_mrr_se", "nonempty_regimes"):
                        row[f"{name}_{key}"] = report[key]
        path = Path(trainer.save_dir) / "epoch_diagnostics.csv"
        with path.open("w" if row["epoch"] == 1 else "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        trainer.logger.log("TRAIN", f"Epoch {row['epoch']} | LR {row['lr']:.5g} | "
                           + " | ".join(f"{k} {row[k]:.5f}" for k in
                                        ("total", "post", "train_post_nll", "val_post_nll") if k in row))
        return row


def plot_diagnostics(rows, folder=None, theme="light"):
    """Render four panels from native epoch records, including missing observations."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    if not rows or theme not in ("light", "dark"):
        raise ValueError("Expected epoch records and a light or dark theme")
    dark = theme == "dark"
    bg, fg = ("#101925", "#e3edf7") if dark else ("white", "#182b42")
    palette = (["#7dbaff", "#ffb562", "#59dbc6", "#d5a1ff", "#ff889b", "#c8d975"] if dark else
               ["#235ab0", "#bd550b", "#007d71", "#7943b5", "#ba3553", "#68781c"])
    style = {"figure.facecolor": bg, "axes.facecolor": bg, "axes.edgecolor": fg,
             "axes.labelcolor": fg, "text.color": fg, "xtick.color": fg, "ytick.color": fg,
             "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
             "font.family": "DejaVu Sans", "text.usetex": False, "savefig.facecolor": bg}
    epochs = [r["epoch"] for r in rows]
    last = rows[-1]
    has_val = "val_post_nll" in last
    with plt.rc_context(style):
        fig = plt.figure(figsize=(14, 10 if has_val else 7), layout="constrained")
        grid = fig.add_gridspec(3 if has_val else 2, 2,
                                height_ratios=[1.15, 1, 1.05] if has_val else [1.15, 1])
        def panel(place, title, ylabel, curves, columns=3):
            ax = fig.add_subplot(place)
            ax.set_title(title, loc="left", weight="bold", pad=9)
            ax.set_ylabel(ylabel)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(axis="y", color=fg, alpha=.13)
            ax.set_xlabel("Epoch")
            for i, (key, label) in enumerate(curves):
                if key not in last:
                    continue
                y = [r[key] for r in rows]
                if not np.isfinite(y).any():
                    label += " (n/a)"
                ax.plot(epochs, y, color=palette[i], marker="o", ms=3, lw=1.8,
                        linestyle="--" if i >= 3 else "-", label=label)
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.25), ncol=columns,
                      fontsize=9, frameon=False, columnspacing=1.2)
            return ax

        panel(grid[0, 0], "A    Training objective", "Loss", [("total", "Snapshot mean")])
        panel(grid[0, 1], "B    Filtered predictions", "NLL per query",
              [("train_post_nll", "Train"), ("val_post_nll", "Validation")])
        panel(grid[1, 0], "C    Decoder embedding gradient before clipping", "Mean L2 norm",
              [("norm_post", "Prediction")])
        if has_val:
            panel(grid[1, 1], "D    Validation  ·  filtered entity ranking", "MRR",
                  [("post_all_mrr", "Overall"), ("post_repeat_all_mrr", "Repeat"),
                   ("post_inductive_all_mrr", "Non-repeat"), ("post_macro_mrr", "Macro")])
            ax = fig.add_subplot(grid[2, :])
            ax.axis("off")
            ax.set_title(f"Validation at epoch {epochs[-1]}    /    {last['val_evaluated']:,} queries    "
                         "·    query-level SE    ·    * n < 50    ·    — unavailable",
                         loc="left", fontsize=11, weight="bold")
            labels = ["repeat_in_window", "repeat_out_window", "cross_relation", "new_tail", "unseen_pair"]
            def fmt(x):
                return f"{x:.5f}" if np.isfinite(x) else "—"
            data = []
            for group in labels + ["macro"]:
                count = last["post_" + group + "_count"] if group != "macro" else None
                n = (f"{count:,}" + (" *" if 0 < count < 50 else "") if count is not None
                     else f"{last['post_nonempty_regimes']} groups")
                data.append([group.replace("_", " "), n] +
                            [fmt(last[f"{model}_{group}_{metric}"]) for model in ("post",)
                             for metric in ("mrr", "mrr_se")])
            table = ax.table(cellText=data, colLabels=["Regime", "n", "MRR", "SE"],
                             bbox=[0, .02, 1, .94], cellLoc="center")
            for (i, j), cell in table.get_celld().items():
                cell.set_edgecolor(bg)
                cell.set_facecolor((palette[0] if i == 0 else bg))
                if i == 0:
                    cell.set_text_props(color=bg, weight="bold")
        if not has_val:
            panel(grid[1, 1], "D    Optimizer step size", "Learning rate", [("lr", "LR used during epoch")])
        if folder is not None:
            dest = Path(folder)
            dest.mkdir(parents=True, exist_ok=True)
            for ext in ("png", "pdf", "svg"):
                fig.savefig(dest / f"training_diagnostics_{theme}.{ext}", dpi=160)
    return fig
