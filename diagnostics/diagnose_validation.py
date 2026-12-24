"""Stage A. Read-only, one-pass validation diagnostics for the native P9.2 model."""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch

from diagnostics.diagnose_retrieval import (
    _filtered, _fmt, _mean, _probe, _save, _se, _snapshot, _trace, summarize_retrieval,
)
from training.evaluation import HistoricalRegimeEvaluator, SnapshotCoverage, build_filter_answers_from_quads, compute_raw_ranks


def _responsibilities(base, post, pairs, objects, entities, bundle):
    """Separate matching explicit ID, different explicit IDs and residuals at the true object."""
    idx = torch.arange(len(pairs), device=pairs.device)
    native = post[pairs, objects]
    base_log = base.log_softmax(-1)[pairs, objects]
    pieces = base.new_full((len(pairs), 3), -torch.inf)
    other = residual = torch.zeros_like(objects, dtype=torch.bool)
    if bundle is not None and len(bundle["active_pairs"]):
        active = bundle["active_pairs"]
        reverse = pairs.new_full((len(base),), -1).index_copy(0, active, idx[:len(active)])
        take = torch.where(reverse[pairs] >= 0)[0]
        rows = reverse[pairs[take]]
        ids = bundle["facet_ent_id"][rows]
        valid = bundle["facet_valid"][rows]
        same = ids == objects[take, None]
        masks = (valid & same, valid & (ids >= 0) & ~same, valid & (ids < 0))
        other = other.index_copy(0, take, masks[1].any(1))
        residual = residual.index_copy(0, take, masks[2].any(1))
        raw = (bundle["facet_eta"][rows] * entities[objects[take], None]).sum(-1) / entities.size(1)**0.5
        joint = raw - bundle["log_z_facet"][rows] + bundle["facet_log_alpha"][rows]
        parts = [joint.masked_fill(~mask, -torch.inf).logsumexp(1) for mask in masks]
        pieces = pieces.index_copy(0, take, torch.stack(parts, 1))
        base_log = base_log.index_copy(0, take, base_log[take] + bundle["comp_log_alpha"][rows])
    joint = torch.cat((base_log[:, None], pieces), 1)
    rebuilt = joint.logsumexp(1)
    torch.testing.assert_close(rebuilt, native, rtol=1e-5, atol=1e-5)
    keys = ("gamma_base", "gamma_match", "gamma_other", "gamma_residual")
    return dict(zip(keys, (joint - native[:, None]).exp().T.tolist(), strict=True),
                has_other=other.tolist(), has_residual=residual.tolist(),
                abs_error=(rebuilt - native).abs().tolist())


def _previous_reference(present, absent_now, remaining, harmonic):
    # Filter all other simultaneous positives. Expectation over uniform within-tier ties.
    above = 0 if present else absent_now
    ties = absent_now + 1 if present else remaining - absent_now
    return dict(previous_rr=(harmonic[above + ties] - harmonic[above]) / ties,
                **{f"previous_h{k}": min(ties, max(0, k - above)) / ties for k in (1, 3, 10)})


def _transitions(rows, previous, pair_ids, base, post, harmonic):
    """Keep query rows for ranking. Count each distinct candidate comparison only once."""
    current = defaultdict(set)
    for row in rows:
        current[row["s"], row["r"]].add(row["o"])
    comparisons, groups = [], {}
    left, right, pair = [], [], []
    for row, p in zip(rows, pair_ids, strict=True):
        key = row["s"], row["r"]
        now, old = current[key], previous.get(key, set())
        if key not in groups:
            groups[key] = (old & now, now - old, old - now, p)
        surviving, new, expired, expected = groups[key]
        if p != expected:
            raise ValueError("Inconsistent pair index for one query")
        target = row["o"]
        kept = target in old
        row.update(surviving=kept, mixed=bool(surviving and new), n_surviving=len(surviving),
                   n_new=len(new), n_expired=len(expired),
                   **_previous_reference(kept, len(expired), base.size(1) - len(now) + 1, harmonic))
    for (s, r), (surviving, new, expired, p) in groups.items():
        if not expired:
            continue
        for label, positives in (("surviving", surviving), ("new", new)):
            if not positives:
                continue
            comparisons.append(dict(t=rows[0]["t"], s=s, r=r, positive=label,
                                    mixed=bool(surviving and new), n_pos=len(positives),
                                    n_expired=len(expired), pairs=len(positives)*len(expired)))
            for target in sorted(positives):
                left.extend([target] * len(expired))
                right.extend(sorted(expired))
                pair.extend([p] * len(expired))
    if comparisons:
        for name, scores in (("base", base), ("post", post)):
            a, b = scores[pair, left], scores[pair, right]
            wins, ties = (a > b).cpu().numpy(), (a == b).cpu().numpy()
            start = 0
            for item in comparisons:
                end = start + item["pairs"]
                item[name + "_wins"] = int(wins[start:end].sum())
                item[name + "_ties"] = int(ties[start:end].sum())
                start = end
    return comparisons


def _mixed_hits(items, p, o, base, post):
    """Joint success requires one unfiltered list, since filtered lists differ by target."""
    selected = [i for i, row in enumerate(items) if row["mixed"]]
    for name, scores in (("base", base), ("post", post)):
        for start in range(0, len(selected), 512):
            chunk = selected[start:start+512]
            ranks = compute_raw_ranks(scores[p[chunk]], o[chunk]).tolist()
            for i, rank in zip(chunk, ranks, strict=True):
                items[i][name + "_mixed_raw_rank"] = int(rank)
        for row in items:
            if not row["mixed"]:
                row[name + "_mixed_raw_rank"] = np.nan


def _mixed_summary(rows):
    queries = defaultdict(list)
    for row in rows:
        if row["mixed"]:
            queries[row["s"], row["r"], row["t"]].append(row)
    results = []
    for k in (3, 10):
        item = dict(k=k, queries=len(queries), small_n=0 < len(queries) < 50)
        joint = {}
        for model in ("base", "post"):
            flags = [{row["surviving"] for row in group if row[model+"_mixed_raw_rank"] <= k}
                     for group in queries.values()]
            joint[model] = np.array([len(f) == 2 for f in flags], dtype=float)
            for key, values in (("both", joint[model]), ("surviving", [True in f for f in flags]),
                                ("new", [False in f for f in flags])):
                item[model+"_"+key] = _mean(values)
                item[model+"_"+key+"_se"] = _se(values)
        delta = joint["post"] - joint["base"]
        item.update(delta_both=_mean(delta), delta_both_se=_se(delta))
        results.append(item)
    return results


def _comparison_summary(comparisons):
    result = []
    for label in ("surviving", "new"):
        for subset in ("all", "mixed"):
            items = [x for x in comparisons if x["positive"] == label and (subset == "all" or x["mixed"])]
            n = sum(x["pairs"] for x in items)
            row = dict(positive=label, subset=subset, queries=len(items), pairs=n, small_n=0 < len(items) < 50)
            for model in ("base", "post"):
                wins = [x[model + "_wins"] for x in items]
                rates = [x[model + "_wins"] / x["pairs"] for x in items]
                row[model + "_win"] = sum(wins)/n if n else np.nan
                row[model + "_tie"] = sum(x[model + "_ties"] for x in items)/n if n else np.nan
                row[model + "_query_win"] = _mean(rates)
                row[model + "_query_se"] = _se(rates)
            result.append(row)
    return result


def _metrics(group, rows):
    n = len(rows)
    item = dict(group=group, n=n, queries=len({(r["s"], r["r"], r["t"]) for r in rows}),
                small_n=0 < n < 50)
    base, post = (np.array([1 / row[k + "_rank"] for row in rows]) for k in ("base", "post"))
    previous = np.array([row["previous_rr"] for row in rows])
    values = dict(previous=previous, base=base, post=post, delta=post-base, post_vs_previous=post-previous)
    for k in (1, 3, 10):
        values[f"previous_h{k}"] = [row[f"previous_h{k}"] for row in rows]
        for name in ("base", "post"):
            values[f"{name}_h{k}"] = [row[name+"_rank"] <= k for row in rows]
    for key in ("gamma_base", "gamma_match", "gamma_other", "gamma_residual", "alpha_same"):
        values[key] = [row[key] for row in rows]
    for key, series in values.items():
        item[key], item[key+"_se"] = _mean(series), _se(series)
    return item


def _summary(rows):
    regimes = HistoricalRegimeEvaluator.REGIME_ORDER
    groups = {name: [r for r in rows if r["regime"] == name] for name in regimes}
    table = [_metrics(name, group) for name, group in groups.items()]
    nonempty = [item for item in table if item["n"]]
    macro = _metrics("macro", rows)
    for key in tuple(macro):
        if key.endswith("_se"):
            macro[key[:-3]] = _mean([item[key[:-3]] for item in nonempty])
            macro[key] = (np.sqrt(sum(item[key]**2 for item in nonempty))/len(nonempty)
                          if nonempty else np.nan)
    table.extend([macro, _metrics("micro", rows)])
    novel = [r for r in rows if r["regime"] in ("cross_relation", "new_tail", "unseen_pair")]
    subsets = dict(novel=novel, surviving=[r for r in rows if r["surviving"]],
                   new=[r for r in rows if not r["surviving"]],
                   reappearing=[r for r in rows if not r["surviving"] and r["is_repeat"]],
                   mixed=[r for r in rows if r["mixed"]])
    for label in ("surviving", "new"):
        subsets["mixed_"+label] = [r for r in subsets[label] if r["mixed"]]
        subsets[label+"_with_expired"] = [r for r in subsets[label] if r["n_expired"]]
    for label, group in subsets.items():
        table.append(_metrics(label, group))
    entities, transfer = [], []
    for label, group in (("all", rows), ("novel", novel), *groups.items()):
        for s in (True, False):
            for o in (True, False):
                subset = [r for r in group if r["subject_seen"] == s and r["object_seen"] == o]
                entities.append(dict(_metrics(label, subset), subject_seen=s, object_seen=o))
        for kind, subset in (
            ("hit", [r for r in group if r["facet"]]),
            ("miss", [r for r in group if not r["facet"]]),
            ("miss_other_explicit", [r for r in group if not r["facet"] and r["has_other"]]),
            ("miss_other_no_residual", [r for r in group if not r["facet"] and r["has_other"] and not r["has_residual"]]),
            ("miss_no_other", [r for r in group if not r["facet"] and not r["has_other"]]),
        ):
            transfer.append(dict(_metrics(label, subset), subset=kind))
    return table, entities, transfer


def _describe(report):
    c = report["coverage"]
    lines = [report["text"].splitlines()[0],
             f"Target log probability reconstruction max_abs_error={c['max_abs_error']:.6g}",
             "Filtered MRR ± query SE | Previous (expected over ties), Base, Post, Post − Base | * n < 50"]
    for item in report["transitions"]:
        lines.append(f"{item['group']:25} {item['n']:6}{'*' if item['small_n'] else ' '} "
                     + "  ".join(f"{_fmt(item[k])} ± {_fmt(item[k+'_se'])}"
                                 for k in ("previous", "base", "post", "delta")))
    for item in report["mixed_hits"]:
        lines.append(f"Mixed raw top-{item['k']} | n={item['queries']}{'*' if item['small_n'] else ''} | "
                     f"both surviving and new | Base {_fmt(item['base_both'])} Post {_fmt(item['post_both'])}")
    lines.append("Strict wins vs expired | query count, comparisons, pair-weighted Base / Post")
    for item in report["competition"]:
        lines.append(f"{item['positive']:10} {item['subset']:6} {item['queries']:5}"
                     f"{'*' if item['small_n'] else ' '} {item['pairs']:7} "
                     f"{_fmt(item['base_win'])} / {_fmt(item['post_win'])}")
    lines.append("Novel | Base / Post MRR and mean posterior responsibility of other explicit IDs")
    for item in report["transfer"] + report["entity_status"]:
        if item["group"] == "novel":
            name = item["subset"] if "subset" in item else (
                f"seen s={item['subject_seen']} o={item['object_seen']}")
            lines.append(f"{name:25} {item['n']:6}{'*' if item['small_n'] else ' '} "
                         f"{_fmt(item['base'])} / {_fmt(item['post'])}  {_fmt(item['gamma_other'])}")
    return "\n".join(lines)


@torch.no_grad()
def _audit_embeddings(trainer, loader, folder):
    """Rank each native validation prediction once and record changes since the previous snapshot."""
    ds = loader.dataset
    coverage = SnapshotCoverage(ds, "valid")
    evaluator = HistoricalRegimeEvaluator(SimpleNamespace(
        train_quads=ds.train_quads, valid_quads=ds.valid_quads, raw_num_rels=ds.raw_num_rels))
    answers = trainer._resolve_val_ent_answers(loader)
    model = trainer.model
    modes = [(m, m.training) for m in model.modules()]
    saved = trainer._last_auxiliary, model.last_auxiliary
    ranks, snapshots, changes, errors = [], [], [], []
    try:
        model.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=[trainer.device] if trainer.device.type == "cuda" else []):
            for batch in loader:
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
                if index < 1 or ds.joint_times[index-1] >= t:
                    raise ValueError("Expected an earlier snapshot")
                old, now = defaultdict(set), defaultdict(set)
                for s, r, o, _ in ds.msg_graph.get_quadruples_at(index-1).tolist():
                    old[s, r].add(o)
                for s, r, o, _ in q.tolist():
                    now[s, r].add(o)
                for s, r, o, _ in q.tolist():
                    before, current = old[s, r], now[s, r]
                    changes.append(dict(previous_t=int(ds.joint_times[index-1]), surviving=o in before,
                                        mixed=bool(before & current and current - before)))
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


def audit_validation(trainer, val_loader, folder="validation_audit"):
    """One native dense evaluation per validation snapshot, without accessing the test split."""
    if not hasattr(trainer.model.ent_decoder, "forward_facets"):
        return _audit_embeddings(trainer, val_loader, folder)
    ds = val_loader.dataset
    coverage = SnapshotCoverage(ds, "valid")
    history = SimpleNamespace(train_quads=ds.train_quads, valid_quads=ds.valid_quads,
                              raw_num_rels=ds.raw_num_rels)
    evaluator = HistoricalRegimeEvaluator(history)
    answers, _ = build_filter_answers_from_quads(ds.valid_quads, raw_num_rels=ds.raw_num_rels,
                                                  add_inverse=ds.add_inverse)
    harmonic = np.r_[0., np.cumsum(1. / np.arange(1, ds.num_nodes + 1))]
    observations, competition, snapshots, ranks = [], [], [], []
    with _probe(trainer, False) as comp, _trace(comp) as trace:
        def capture_table(module, args, output):
            trace["entities"] = output[3]["entity_state"]

        with comp.register_forward_hook(capture_table):
            for batch in val_loader:
                t, _ = coverage.check(trainer, batch)
                index = coverage.index[t]
                if index < 1:
                    raise ValueError("Previous-snapshot reference requires an earlier snapshot")
                previous_t = int(ds.joint_times[index-1])
                if previous_t >= t:
                    raise ValueError("Non-causal previous snapshot")
                local = batch[0][0][-trainer.model.L:]
                horizon = batch[6][0][-trainer.model.max_global_len:]
                times = batch[7][0][-trainer.model.max_global_len:]
                if not times or times[-1] != previous_t:
                    raise ValueError("Validation horizon must end at the previous snapshot")
                trace.clear()
                _, _, q = trainer._forward_batch(batch, return_pair_only=True)
                if not torch.equal(q.cpu(), batch[2][0].cpu()):
                    raise ValueError("Forward changed validation query order")
                aux = trainer._last_auxiliary
                p, o = aux["q_to_pair"], q[:, 2]
                base, post = aux["comp_pair_ent_score"], aux["pair_ent_score"]
                if base.shape != post.shape or base.size(1) != ds.num_nodes:
                    raise ValueError("Expected full-domain Base and Post scores")
                if not torch.isfinite(base).all() or not torch.isfinite(post).all():
                    raise FloatingPointError("Invalid validation logits")
                filters = [answers[s, r, t] for s, r in q[:, :2].tolist()]
                ranks.append(_filtered(post, p, o, filters, True).cpu())
                snapshots.append((q.cpu(), int(times[0])))
                items = list(_snapshot(q, aux, trace, answers, True, local, horizon))
                gamma = _responsibilities(base, post, p, o, trace["entities"], trace["facets"])
                for i, item in enumerate(items):
                    item.update({key: values[i] for key, values in gamma.items()}, previous_t=previous_t)
                previous = defaultdict(set)
                for s, r, obj, _ in ds.msg_graph.get_quadruples_at(index-1).tolist():
                    previous[s, r].add(obj)
                competition.extend(_transitions(items, previous, p.tolist(), base, post, harmonic))
                _mixed_hits(items, p, o, base, post)
                observations.extend(items)
                trace.clear()
                trainer._last_auxiliary = trainer.model.last_auxiliary = None
                del base, post, aux
    counts = coverage.report(len(observations), len(snapshots))
    counts["max_abs_error"] = max((x["abs_error"] for x in observations), default=np.nan)
    filtered = torch.cat(ranks) if ranks else torch.empty(0)
    regimes = evaluator.summarize_filtered(filtered, snapshots, counts)
    report = summarize_retrieval(observations, regimes, ds.raw_num_rels)
    for row, rec in zip(report["queries"], regimes["records"], strict=True):
        row.update(object_seen=rec["object_seen"], is_repeat=rec["is_repeat"])
    table, entities, transfer = _summary(report["queries"])
    report.update(mixed_hits=_mixed_summary(report["queries"]), transitions=table, entity_status=entities, transfer=transfer,
                  comparison_queries=competition, competition=_comparison_summary(competition))
    report["validation_text"] = _describe(report)
    print(report["validation_text"])
    for name, data in report.items():
        if isinstance(data, list):
            _save(folder, name, data)
    _save(folder, "coverage", [counts])
    return report
