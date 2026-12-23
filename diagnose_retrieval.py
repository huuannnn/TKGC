"""RELATE diagnostics for a live main.ipynb trainer. No fitting or checkpoint writes."""
import csv
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tqdm.auto import tqdm
from evaluation import (
    HistoricalRegimeEvaluator, RankingEvaluator, SnapshotCoverage, compute_filtered_ranks, compute_raw_ranks,
)


def _save(folder, name, rows):
    if folder is not None:
        path = Path(folder) / (name + ".csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            if not rows:
                return  # Do not leave rows from a previous audit in an empty split.
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


@contextmanager
def _probe(trainer, training):
    model = trainer.model
    comp = model.inductive_composer
    if not (comp.use_memory_facets and comp.use_range_basis and comp.use_role_prototype
            and comp.role_facets and comp.use_exponential_tilting):
        raise ValueError("Expected the neural Range configuration in main.ipynb")
    modes = [(m, m.training) for m in model.modules()]
    buffers = [(m, name, b) for m in model.modules()
               for name, b in m.named_buffers(recurse=False)] if training else []
    old = trainer._last_auxiliary, model.last_auxiliary
    with torch.random.fork_rng():
        try:
            # BatchNorm updates private copies during a train-mode probe.
            for m, name, b in buffers:
                setattr(m, name, b.detach().clone())
            model.train(training)
            with torch.set_grad_enabled(training):
                yield comp
        finally:
            with torch.no_grad():
                for m, name, b in buffers:
                    setattr(m, name, b)
                for m, mode in modes:
                    m.training = mode
                trainer._last_auxiliary, model.last_auxiliary = old


class _Coverage(SnapshotCoverage):
    def __init__(self, loader, split):
        super().__init__(loader.dataset, split)

    def report(self, n_eval, batches_eval):
        info = super().report(n_eval, batches_eval)
        n, b = info["expected"], info["batches_expected"]
        full, split = info["full"], info["split"]
        label = ("Full Test Split" if full else "Partial Test Evaluation") if split == "test" else "Train gradients"
        print(f"{label} | expected/seen/evaluated/skipped | queries {n}/{self.n}/{n_eval}/{n-n_eval}"
              f" | batches {b}/{len(self.seen)}/{batches_eval}/{b-batches_eval} | history < t verified")
        return info


@contextmanager
def _trace(comp):
    # Observe the native input to select() and the actual padded decoder bundle.
    trace = {}
    make = comp._range_scores
    compose = comp._compose_facets

    def observe(*args, **kwargs):
        scores = make(*args, **kwargs)
        scores.selection_trace = []
        trace["scores"] = scores
        return scores

    def capture(q_match, *args, **kwargs):
        group = q_match["cand_group"]
        trace["pool"] = None if group is None else (group["u_row"], group["u_dst"])
        trace["facets"] = compose(q_match, *args, **kwargs)
        return trace["facets"]

    with patch.object(comp, "_range_scores", new=observe), patch.object(comp, "_compose_facets", new=capture):
        yield trace


def _range(trace, aux, p, o):
    """Rank the full finite support before top-k, then read both native selection stages."""
    scores = trace["scores"]
    found, pos = scores.locate(p, o)
    hist = torch.zeros_like(p, dtype=torch.bool).index_fill(0, found, True)
    eligible = torch.zeros_like(hist).index_copy(0, found, torch.isfinite(scores.logits[pos]))
    if torch.isnan(scores.logits).any() or torch.isposinf(scores.logits).any():
        raise FloatingPointError("Invalid Range logits")
    packed = p.new_full(p.shape, -1).index_copy(0, found, pos)
    positions = torch.arange(len(scores.order), device=p.device)
    order = torch.empty_like(scores.order).scatter(0, scores.order, positions)[p]
    rank = torch.full_like(p, torch.nan, dtype=torch.float32)
    cap_hit = torch.zeros_like(hist)
    entropy = retained = torch.full_like(scores.order, torch.nan, dtype=scores.logits.dtype)
    start = 0
    traces = iter(scores.selection_trace)
    for rows, first, block in scores.blocks(scores.logits):
        end = start + len(rows)
        if block.size(1):
            observed, top, valid, h, mass = next(traces)
            if not torch.equal(observed, rows):
                raise ValueError("Range trace is out of order")
            entropy = entropy.index_copy(0, rows, h)
            retained = retained.index_copy(0, rows, mass)
            idx = torch.where(eligible & (order >= start) & (order < end))[0]
            # Every directed row competes with the actual inference candidates,
            # including other simultaneous answers. Columns are in entity ID order.
            for chunk in idx.split(512):
                local = order[chunk] - start
                col = packed[chunk] - scores.offsets[p[chunk]]
                rank = rank.index_copy(0, chunk, compute_raw_ranks(block[local], col))
                inside = (valid[local] & (top[local] == (first + col)[:, None])).any(1)
                cap_hit = cap_hit.index_copy(0, chunk, inside)
        start = end
    rows, ids = aux["range_selected_pairs"]
    n = scores.num_entities
    selected = torch.isin(p * n + o, rows * n + ids)
    if (selected & ~cap_hit).any() or not torch.equal(rank.isfinite(), eligible):
        raise RuntimeError("Range selection is inconsistent with pre-cut support")
    pool = torch.zeros_like(selected)
    if trace["pool"] is not None:
        rows, ids = trace["pool"]
        pool = torch.isin(p * n + o, rows * n + ids)
    if (selected & ~pool).any():
        raise RuntimeError("Range target missing from merged candidate set")
    return dict(historical_ro=hist, eligible=eligible, selected=selected, pool=pool,
                range_rank=rank, cap_hit=cap_hit, retained_mass=retained[p], range_entropy=entropy[p])


_CHANNELS = ("same", "cross", "peer", "range")
_GATE = ("alpha_base",) + tuple("alpha_" + c for c in _CHANNELS)
_KAPPA = tuple("kappa_" + c for c in _CHANNELS)


def _gate_context(bundle, p, base):
    # Pairs outside the active set use the native Base-only decoder.
    gate = torch.cat((base.new_ones(len(base), 1), base.new_zeros(len(base), 4)), dim=1)
    kappa = base.new_full((len(base), 4), torch.nan)
    if bundle is not None and len(bundle["active_pairs"]):
        active = bundle["active_pairs"]
        if (not torch.isfinite(bundle["tier_weights"]).all()
                or not torch.isfinite(bundle["channel_kappa"][bundle["channel_valid"]]).all()):
            raise FloatingPointError("Invalid gate prior or active channel concentration")
        gate = gate.index_copy(0, active, bundle["tier_weights"])
        channel = bundle["channel_kappa"].masked_fill(~bundle["channel_valid"], torch.nan)
        kappa = kappa.index_copy(0, active, channel)
    return dict(zip(_GATE + _KAPPA, torch.cat((gate[p], kappa[p]), dim=1).unbind(1), strict=True))


def _facets(bundle, p, o, num_pairs):
    # Prior rank among explicit valid IDs only. Break ties by smaller entity ID.
    rank = torch.full_like(p, torch.nan, dtype=torch.float32)
    if bundle is None or not len(bundle["active_pairs"]):
        return rank
    active = bundle["active_pairs"]
    reverse = p.new_full((num_pairs,), -1)
    reverse = reverse.index_copy(0, active, torch.arange(len(active), device=p.device))
    idx = torch.where(reverse[p] >= 0)[0]
    rows = reverse[p[idx]]
    ids = bundle["facet_ent_id"][rows]
    loga = bundle["facet_log_alpha"][rows]
    valid = bundle["facet_valid"][rows] & (ids >= 0)
    match = valid & (ids == o[idx, None])
    if (match.sum(1) > 1).any() or torch.isnan(loga[valid]).any():
        raise RuntimeError("Duplicate target facet or invalid log prior")
    i, j = torch.where(match)
    target = loga[i, j, None]
    before = (loga[i] > target) | ((loga[i] == target) & (ids[i] < o[idx[i], None]))
    return rank.index_copy(0, idx[i], 1 + (valid[i] & before).sum(1).float())


def _filtered(scores, p, o, filters, strict):
    # Bound the temporary expanded query x vocabulary matrix.
    return torch.cat([compute_filtered_ranks(scores[p[i:i+512]], o[i:i+512], filters[i:i+512], strict=strict)
                      for i in range(0, len(p), 512)])


_HISTORY_GROUPS = ("in_L", "K_only", "outside_K")


def _subject_history(subjects, local, horizon):
    """Use both endpoints of observed edges, including when inverse edges are disabled."""
    def endpoints(graphs):
        return {entity for graph in graphs for entity in graph.edge_index.flatten().tolist()}

    recent, window = endpoints(local), endpoints(horizon)
    return ["in_L" if s in recent else "K_only" if s in window else "outside_K" for s in subjects]


def _snapshot(q, aux, trace, answers, strict, local, horizon):
    p, o = aux["q_to_pair"], q[:, 2]
    base = aux["comp_pair_ent_score"]
    features = _range(trace, aux, p, o)
    features.update(_gate_context(trace["facets"], p, base))
    prior = _facets(trace["facets"], p, o, len(base))
    if (prior.isfinite() & ~features["pool"]).any():
        raise RuntimeError("Explicit target facet missing from merged candidate set")
    filters = RankingEvaluator.lookup_entity_answers(q, answers)
    if any(obj not in f for obj, f in zip(o.tolist(), filters)):
        raise ValueError("Incomplete ent_answers. Check inverse queries and test split")
    br = _filtered(base, p, o, filters, strict)
    features.update(prior_rank=prior, base_rank=br)
    columns = {name: value.tolist() for name, value in features.items()}
    history = _subject_history(q[:, 0].tolist(), local, horizon)
    for i, (s, r, obj, t) in enumerate(q.tolist()):
        item = {name: values[i] for name, values in columns.items()}
        yield dict(item, s=s, r=r, o=obj, t=t, subject_history=history[i], facet=bool(np.isfinite(item["prior_rank"])))


@contextmanager
def capture_retrieval(trainer, answers, strict):
    """Observe native retrieval before filtering. Post ranking belongs to RankingEvaluator."""
    observations = []
    with _probe(trainer, False) as comp, _trace(comp) as trace:
        def forward(batch):
            trace.clear()
            _, rel, q = trainer._forward_batch(batch, return_pair_only=True)
            aux = trainer._last_auxiliary
            # SnapshotCoverage has validated these histories before the forward.
            local = batch[0][0][-trainer.model.L:]
            horizon = batch[6][0] if len(batch) == 8 else None
            horizon = (local if horizon is None else horizon)[-trainer.model.max_global_len:]
            observations.extend(_snapshot(q, aux, trace, answers, strict, local, horizon))
            trace.clear()
            return aux["pair_ent_score"][aux["q_to_pair"]], rel, q

        yield forward, observations


def _mean(x):
    return float(np.mean(x)) if len(x) else np.nan


def _median(x):
    return float(np.median(x)) if len(x) else np.nan


def _se(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def _fmt(x):
    return f"{x:.6f}" if np.isfinite(x) else "N/A"


def _base_by_history(history, groups, base_ranks, post_rr, lines):
    """Partition native ranks by subject history, retaining duplicates and empty strata."""
    if not np.isin(history, _HISTORY_GROUPS).all():
        raise ValueError("Unknown subject history group")
    base_rr = 1 / base_ranks
    values = dict(base=base_rr, post=post_rr, delta=post_rr - base_rr,
                  base_h1=base_ranks <= 1, base_h3=base_ranks <= 3, base_h10=base_ranks <= 10)
    rows = []
    lines.append("Subject history | filtered MRR ± query SE | Base Hits@1/3/10 | * n < 50")
    for label in _HISTORY_GROUPS:
        selected = history == label
        nonempty = []
        for group, mask in groups.items():
            subset = selected & mask
            n = int(subset.sum())
            row = dict(subject_history=label, group=group, n=n, small_n=0 < n < 50)
            for key, series in values.items():
                sample = series[subset]
                row[key], row[key + "_se"] = _mean(sample), _se(sample)
            rows.append(row)
            if n and group in HistoricalRegimeEvaluator.REGIME_ORDER:
                nonempty.append(row)
        n = int(selected.sum())
        macro = dict(subject_history=label, group="macro", n=n, small_n=0 < n < 50)
        for key in values:
            macro[key] = _mean([row[key] for row in nonempty])
            macro[key + "_se"] = (np.sqrt(sum(row[key + "_se"] ** 2 for row in nonempty))
                                  / len(nonempty) if nonempty else np.nan)
        rows.append(macro)
    for row in rows:
        lines.append(f"{row['subject_history']:10} {row['group']:18} {row['n']:6}{'*' if row['small_n'] else ' '} "
                     + " ".join(f"{key} {_fmt(row[key])} ± {_fmt(row[key+'_se'])}" for key in ("base", "post", "delta"))
                     + " H " + "/".join(_fmt(row[k]) for k in ("base_h1", "base_h3", "base_h10")))
    return rows


def summarize_retrieval(observations, report, raw_num_rels):
    """Join by position, retaining duplicate queries and the exact filtered Post rank."""
    rows = []
    for obs, rec in zip(observations, report["records"], strict=True):
        if (obs["s"], obs["r"], obs["o"], obs["t"]) != (rec["s"], rec["relation_id"], rec["o"], rec["t"]):
            raise ValueError("Retrieval observations and filtered ranks are out of order")
        inverse = obs["r"] >= raw_num_rels
        rows.append(dict(obs, relation=obs["r"] % raw_num_rels, direction="inverse" if inverse else "forward",
                         window_start=rec["window_start"], regime=rec["regime"],
                         subject_seen=rec["subject_seen"], post_rank=int(rec["rank"])))
    info = report["coverage"]
    if info["evaluated"] != len(rows):
        raise ValueError("Retrieval coverage and filtered ranks differ")
    split = "Validation" if info["split"] == "valid" else "Test"
    label = f"Full {split} Split" if info["full"] else f"Partial {split} Evaluation"
    lines = [f"{label} | expected/seen/evaluated/skipped | "
             f"queries {info['expected']}/{info['seen']}/{info['evaluated']}/{info['skipped']} | "
             f"batches {info['batches_expected']}/{info['batches_seen']}/"
             f"{info['batches_evaluated']}/{info['batches_skipped']} | history < t verified"]
    canonical = dict(report["by_regime"], micro=report["groups"]["all"],
                     novel=report["groups"]["inductive_all (non-repeat)"],
                     unseen_seen=report["groups"]["unseen_pair (seen_subject)"],
                     unseen_cold=report["groups"]["unseen_pair (cold_subject)"])

    def col(name, dtype):
        return np.array([r[name] for r in rows], dtype=dtype)

    reg, seen = col("regime", str), col("subject_seen", bool)
    hist, elig, sel, pool, hit = (col(k, bool) for k in ("historical_ro", "eligible", "selected", "pool", "facet"))
    prior = col("prior_rank", float)
    base_ranks = col("base_rank", float)
    base, post = 1 / base_ranks, 1 / col("post_rank", float)
    delta = post - base
    regimes = {r: reg == r for r in HistoricalRegimeEvaluator.REGIME_ORDER}
    novel = regimes["cross_relation"] | regimes["new_tail"] | regimes["unseen_pair"]
    if not np.all(np.logical_or.reduce(list(regimes.values()))):
        raise ValueError("Unknown regime")
    groups = dict(regimes, novel=novel, unseen_seen=regimes["unseen_pair"] & seen,
                  unseen_cold=regimes["unseen_pair"] & ~seen, micro=np.ones(len(rows), bool))
    summary, paired = [], []
    lines.append("Counts | Hist=(r,o) in window, Elig=finite logit, Sel=Range kept, F=explicit facet (any channel)")
    lines.append("Pool = merged IDs before compression. Conditional rates use ID overlap. Prior ranks exclude residuals and base.")
    lines.append("Group                      n   Hist   Elig    Sel   Pool      F  Sel&F  Sel-F  F-Sel   Sel|Elig     F|Sel     F|Pool      F/n   priorMed|F   prior1|F")
    for name, m in groups.items():
        counts = [int((m & flag).sum()) for flag in (hist, elig, sel, pool, hit, sel & hit, sel & ~hit, hit & ~sel)]
        rates = [_mean(sel[m & elig]), _mean(hit[m & sel]), _mean(hit[m & pool]), _mean(hit[m]),
                 _median(prior[m & hit]), _mean(prior[m & hit] == 1)]
        summary.append(dict(group=name, n=int(m.sum()), **dict(zip(
            ("hist", "eligible", "selected", "pool", "facet", "both", "selected_only", "facet_only",
             "sel_given_eligible", "facet_given_sel", "facet_given_pool", "cand_recall",
             "prior_median_hit", "prior_top1_hit"), counts + rates))))
        lines.append(f"{name:20} {m.sum():7}" + "".join(f"{v:7}" for v in counts)
              + "".join(f"{_fmt(v):>11}" for v in rates))
        splits = {"all": m}
        if name != "micro":
            splits.update(facet_hit=m & hit, facet_miss=m & ~hit)
        if name in ("novel", "new_tail", "unseen_pair", "cross_relation"):
            splits.update(outside=m & ~elig, eligible_lost=m & elig & ~sel,
                          selected_only=m & sel & ~hit, both=m & sel & hit, facet_only=m & hit & ~sel,
                          pool_miss=m & ~pool, compressed_out=m & pool & ~hit)
        for subset, mask in splits.items():
            item = dict(group=name, subset=subset, n=int(mask.sum()))
            for key, rr in (("base", base), ("post", post), ("delta", delta)):
                if key == "post" and subset == "all":
                    if canonical[name]["count"] != item["n"]:
                        raise ValueError(f"Retrieval and regime population mismatch for {name}")
                    item.update(post=canonical[name]["mrr"], post_se=canonical[name]["mrr_se"])
                else:
                    item[key] = _mean(rr[mask])
                    item[key+"_se"] = _se(rr[mask])
            paired.append(item)
    present = [r for r in paired if r["group"] in regimes and r["subset"] == "all" and r["n"]]
    macro = dict(group="macro", subset="nonempty", n=sum(r["n"] for r in present))
    for k in ("base", "delta"):
        macro[k] = _mean([r[k] for r in present])
        macro[k+"_se"] = np.sqrt(sum(r[k+"_se"]**2 for r in present))/len(present) if present else np.nan
    macro.update(post=report["macro_mrr"], post_se=report["macro_mrr_se"])
    paired.append(macro)
    lines.append(f"Filtered MRR ± query SE | paired Δ = Post − Base | macro over {len(present)} nonempty regimes | * n < 50")
    for r in paired:
        if r["subset"] not in ("all", "nonempty") and (r["group"] not in ("novel", "new_tail", "unseen_pair")
                                                         or r["subset"] not in ("facet_hit", "facet_miss")):
            continue
        lines.append(f"{r['group']:18} {r['subset']:11} {r['n']:6}{'*' if 0 < r['n'] < 50 else ' '} "
              + " ".join(f"{k} {_fmt(r[k])} ± {_fmt(r[k+'_se'])}" for k in ("base", "post", "delta")))
    # Range ranks are intentionally unfiltered. "cap" records the model's
    # own top-k (ties can differ from the deterministic rank convention).
    ranks = col("range_rank", float)
    cap = col("cap_hit", bool)
    columns = {k: col(k, float) for k in _GATE + _KAPPA + ("retained_mass", "range_entropy")}
    relation = col("r", int)

    def retrieval_metrics(name, mask, **keys):
        active = mask & elig
        size = int(active.sum())
        rr = 1 / ranks[active]
        item = dict(group=name, **keys, n=int(mask.sum()), eligible=size, small_n=0 < size < 50,
                    range_mrr=_mean(rr), range_mrr_se=_se(rr))
        for k in (1, 3, 10, 24):
            item[f"recall@{k}"] = _mean(ranks[active] <= k)
        item.update(cap_hits=int(cap[active].sum()), cap_recall=_mean(cap[active]),
                    selected=int(sel[active].sum()), selected_recall=_mean(sel[active]),
                    prefix_lost=int((active & cap & ~sel).sum()),
                    facet_hits=int(hit[mask].sum()), facet_recall=_mean(hit[mask]))
        return item

    range_table = [retrieval_metrics(name, mask) for name, mask in groups.items()]
    lines.append("Range before truncation | raw rank, finite targets | cap = native top-k | kept = after prefix")
    lines.append("Group                 eligible       MRR ± SE           R@1       R@3      R@10      R@24       cap      kept")
    for row in range_table:
        flag = "*" if row["small_n"] else " "
        fields = ("recall@1", "recall@3", "recall@10", "recall@24", "cap_recall", "selected_recall")
        lines.append(f"{row['group']:20} {row['eligible']:8}{flag} {_fmt(row['range_mrr']):>9} ± "
                     f"{_fmt(row['range_mrr_se']):>8} " + " ".join(f"{_fmt(row[k]):>9}" for k in fields))

    relations = []
    for r in np.unique(relation):
        for name in (*regimes, "novel", "micro"):
            mask = groups[name] & (relation == r)
            relations.append(retrieval_metrics(name, mask, r=int(r), relation=int(r % raw_num_rels),
                                               direction="inverse" if r >= raw_num_rels else "forward"))
    lines.append("Novel by directed relation | eligible | Range MRR ± SE | R@24 | kept | facet/n")
    for row in relations:
        if row["group"] == "novel" and row["n"]:
            flag = "*" if row["small_n"] else " "
            lines.append(f"r={row['r']:3} {row['direction']:7} {row['eligible']:6}{flag} "
                         f"{_fmt(row['range_mrr'])} ± {_fmt(row['range_mrr_se'])} "
                         f"{_fmt(row['recall@24'])} {_fmt(row['selected_recall'])} {_fmt(row['facet_recall'])}")
    contexts = []
    lines.append("Facet subsets | query means of gate priors and valid channel concentrations | S/C/P/R")
    for name, group in groups.items():
        for label, mask in (("facet_hit", group & hit), ("facet_miss", group & ~hit)):
            item = dict(group=name, subset=label, n=int(mask.sum()), small_n=0 < mask.sum() < 50)
            for key, values in (("base", base), ("post", post), ("delta", delta)):
                item[key] = _mean(values[mask])
                item[key + "_se"] = _se(values[mask])
            for key, values in columns.items():
                valid = mask & np.isfinite(values)
                item[key + "_n"] = int(valid.sum())
                item[key] = _mean(values[valid])
            contexts.append(item)
            if name in ("new_tail", "unseen_pair", "novel"):
                alpha = "/".join(_fmt(item[k]) for k in _GATE)
                kappa = "/".join(_fmt(item[k]) for k in _KAPPA)
                lines.append(f"{name:12} {label:10} n={item['n']}{'*' if item['small_n'] else ''} "
                             f"gate B/S/C/P/R={alpha} kappa={kappa}")
    by_history = _base_by_history(col("subject_history", str), groups, base_ranks, post, lines)
    return dict(coverage=info, base_by_history=by_history, stages=summary, paired=paired, queries=rows, range_metrics=range_table,
                by_relation=relations, facet_context=contexts, text="\n".join(lines))


def report_retrieval(metrics, folder="retrieval_audit"):
    """Display and export a completed test pass without invoking the model again."""
    report = metrics["retrieval_report"]
    print(report["text"])
    for name in ("queries", "stages", "paired", "coverage", "range_metrics", "by_relation", "facet_context", "base_by_history"):
        _save(folder, name, [report[name]] if name == "coverage" else report[name])
    return report


def audit_retrieval(trainer, test_loader, ent_answers, folder="retrieval_audit"):
    """Standalone entry point. For an existing test pass use report_retrieval(metrics)."""
    metrics = trainer.test(test_loader, ent_answers=ent_answers, regime_dataset=test_loader.dataset,
                           retrieval_audit=True)
    return report_retrieval(metrics, folder)


def _vectors(grads, params):
    # Each affine layer contributes both its matrix and its bias.
    vectors = [(torch.zeros_like(p) if g is None else g).flatten()
               for g, p in zip(grads, params, strict=True)]
    return {"kernel": torch.cat(vectors),
            "input": torch.cat(vectors[:2]), "output": torch.cat(vectors[2:])}


def _grad_norm(grads):
    norms = [g.detach().norm() for g in grads if g is not None]
    return torch.linalg.vector_norm(torch.stack(norms)).item() if norms else np.nan


def _gradient_batch(trainer, batch, t, params):
    _, rel, q = trainer._forward_batch(batch, return_pair_only=True, sparse_loss_targets=True)
    aux, loss = trainer._last_auxiliary, trainer.loss_composer
    # At this fixed checkpoint use the native Option C training objective and the same
    # forward graph for population-scaled Range, Post, and the full pre-clipping gradient.
    trace = {}
    total, parts = loss(None, rel, q, dict(aux, loss_trace=trace))
    ran, post = trace["range_objective"], trace["post"]
    count = int(parts["range_supported_count"])
    snapshot = batch[1][0]
    expected = snapshot.range_eligible.to(q.device)
    actual = torch.zeros_like(aux["retrieval_novel"]).index_fill(0, trace["range_indices"], True)
    if expected.dtype != torch.bool or not torch.equal(actual, expected):
        raise ValueError(f"P8.1 train support differs from finite Range logits before selection at {t}")
    mean = snapshot.range_train_mean
    if not np.isfinite(mean) or mean < 0 or (count and mean == 0):
        raise ValueError("Invalid P8.1 train mean for the observed Range support")
    # Counterfactual P8.1 values rescale the unscaled P5 mean (`range_nll`) by `M_t / M_bar`.
    p81_scale = count / mean if mean else np.nan
    range_scale = parts["range_scale"].item() if count else np.nan
    range_nll_val = parts["range_nll"].item()
    objective = parts["range_objective"].item()
    p81_over_eff = (p81_scale / range_scale) if (count and range_scale > 0) else np.nan
    item = dict(t=t, queries=len(q), novel=int(parts["range_novel_count"]), supported=count,
                train_mean=mean, range_scale=range_scale,
                range_nll=range_nll_val, range_objective=objective,
                range_grad_norm=np.nan, p81_scale=p81_scale,
                p81_range_objective=p81_scale * range_nll_val if count else 0.0,
                p81_range_grad_norm=np.nan)
    trainable = tuple(x for x in trainer.model.parameters() if x.requires_grad)
    if ran is not None:
        pg = _vectors(torch.autograd.grad(post, params, retain_graph=True, allow_unused=True), params)
        grads = torch.autograd.grad(ran, trainable, retain_graph=True, allow_unused=True)
        item["range_grad_norm"] = _grad_norm(grads)
        item["p81_range_grad_norm"] = p81_over_eff * item["range_grad_norm"]
        by_id = {id(x): g for x, g in zip(trainable, grads, strict=True)}
        rg = _vectors([by_id[id(x)] for x in params], params)
        del by_id, grads
    item["total_grad_norm"] = _grad_norm(torch.autograd.grad(total, trainable, allow_unused=True))
    if not np.isfinite(item["total_grad_norm"]) or not torch.isfinite(total):
        raise FloatingPointError(f"Invalid total gradient or objective at {t}")
    item["above_clip_threshold"] = bool(trainer.grad_norm > 0 and item["total_grad_norm"] > trainer.grad_norm)
    if ran is None:
        return item, []
    if not np.isfinite(item["range_grad_norm"]) or not torch.isfinite(torch.stack((ran, post))).all():
        raise FloatingPointError(f"Invalid Range gradient or NLL at {t}")
    result = []
    for name in pg:
        a, b = rg[name].double(), pg[name].double()
        nr, npst, dot = torch.stack((a.norm(), b.norm(), a @ b)).tolist()
        if not np.isfinite([nr, npst, dot]).all():
            raise FloatingPointError(f"Invalid gradient at {t} in {name}")
        eps = 1e-12
        result.append(dict(**item, block=name, post_nll=post.item(),
                           range_norm=nr, p81_range_norm=p81_over_eff * nr, post_norm=npst,
                           ratio=nr/npst if npst > eps else np.nan,
                           cosine=dot/(nr*npst) if min(nr, npst) > eps else np.nan))
    return item, result


def audit_gradients(trainer, train_loader, folder="retrieval_audit"):
    """Train-mode snapshot gradients at fixed weights, no optimizer or .grad updates."""
    coverage = _Coverage(train_loader, "train")
    batches, rows = [], []
    with _probe(trainer, True) as comp:
        params = tuple(comp.kernel_potential.parameters())
        expected = ((comp.dim, comp.dim), (comp.dim,)) * 2
        if (tuple(p.shape for p in params) != expected or not all(p.requires_grad for p in params)
                or comp.detach_retrieval_weights):
            raise ValueError("Expected two trainable shared directional projections")
        for batch in tqdm(train_loader, desc="Train gradients"):
            t, _ = coverage.check(trainer, batch)
            item, values = _gradient_batch(trainer, batch, t, params)
            batches.append(item)
            rows.extend(values)
            # Release the completed sparse graph before the next snapshot.
            trainer._last_auxiliary = trainer.model.last_auxiliary = None
    evaluated = [b for b in batches if b["supported"]]
    info = coverage.report(sum(b["queries"] for b in batches), len(batches))
    info.update(novel=sum(b["novel"] for b in batches), supported=sum(b["supported"] for b in batches))
    print(f"Range supported novel {info['supported']}/{info['novel']} | batches without eligible novel {len(batches)-len(evaluated)}")
    magnitudes = [b["range_grad_norm"] for b in evaluated]
    above = [b["above_clip_threshold"] for b in batches]
    info.update(range_batches=len(evaluated), excluded_range_batches=len(batches)-len(evaluated),
                clip_threshold=trainer.grad_norm, above_clip_share=_mean(above))
    for pct in (10, 50, 90):
        info[f"range_grad_p{pct}"] = float(np.percentile(magnitudes, pct)) if magnitudes else np.nan
    print("Option C pre-clip, all trainable parameters | Range norm P10/P50/P90",
          "/".join(_fmt(info[f"range_grad_p{pct}"]) for pct in (10, 50, 90)),
          "| total above clip threshold", _fmt(info["above_clip_share"]))
    print("Fixed checkpoint, train mode | batch medians | ratio = ||g_range|| / ||g_post|| | cosine excludes norms ≤ 1e-12")
    for name in ("kernel", "input", "output"):
        block = [r for r in rows if r["block"] == name]
        cos = [r["cosine"] for r in block if np.isfinite(r["cosine"])]
        norms = {key: _median([r[key] for r in block if np.isfinite(r[key])])
                 for key in ("range_norm", "post_norm", "ratio")}
        print(name, " ".join(f"{key}={v:.5g}" if np.isfinite(v) else f"{key}=N/A" for key, v in norms.items()),
              f"cos={_fmt(_median(cos))} neg_share={_fmt(_mean(np.array(cos)<0))}"
              f" valid={len(cos)} excluded={len(block)-len(cos)}")
    _save(folder, "train_support", batches)
    _save(folder, "gradients", rows)
    _save(folder, "train_coverage", [info])
    return dict(coverage=info, batches=batches, gradients=rows)
