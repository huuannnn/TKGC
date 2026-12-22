"""RELATE diagnostics for a live main.ipynb trainer. No fitting or checkpoint writes."""
import csv
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tqdm.auto import tqdm
from evaluation import HistoricalRegimeEvaluator, RankingEvaluator, compute_filtered_ranks


def _save(folder, name, rows):
    if folder is not None and rows:
        path = Path(folder) / (name + ".csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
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


class _Coverage:
    def __init__(self, loader, split):
        ds = self.ds = loader.dataset
        if ds.mode != split:
            raise ValueError(f"Expected {split}_loader, got {ds.mode}")
        self.index = {int(t): i for i, t in enumerate(ds.joint_times)}
        self.expected = {int(ds.joint_times[i]): ds.msg_graph.get_snapshot(i).edge_attr.numel()
                         for i in ds.target_indices}
        self.seen = set()
        self.n = 0

    def check(self, trainer, batch):
        local, q, _, lt, t, glob, gt = trainer._prepare_batch(batch)
        t = int(t)
        if t in self.seen or t not in self.expected:
            raise ValueError(f"Duplicate or unexpected snapshot {t}")
        graph = self.ds.msg_graph
        if not torch.equal(q.cpu(), graph.get_quadruples_at(self.index[t]).cpu()):
            raise ValueError(f"Snapshot mismatch at {t}")
        for graphs, times in ((local, lt), (glob, gt)):
            if graphs is None or times is None or len(graphs) != len(times):
                raise ValueError(f"Missing history timestamps at {t}")
            for g, stamp in zip(graphs, times):
                stamp = int(stamp)
                if stamp >= t:
                    raise ValueError(f"Non-causal history {stamp} at {t}")
                ref = graph.get_snapshot(self.index[stamp])
                if g is not ref and not (torch.equal(g.edge_index.cpu(), ref.edge_index.cpu())
                                         and torch.equal(g.edge_attr.cpu(), ref.edge_attr.cpu())):
                    raise ValueError(f"History mismatch at {stamp}")
        self.seen.add(t)
        self.n = self.n + len(q)
        return t, int(min(gt or lt or [t]))

    def report(self, n_eval, batches_eval):
        n, b = sum(self.expected.values()), len(self.expected)
        full = n == self.n == n_eval and b == len(self.seen) == batches_eval and n > 0
        split = self.ds.mode
        label = ("Full Test Split" if full else "Partial Test Evaluation") if split == "test" else "Train gradients"
        print(f"{label} | expected/seen/evaluated/skipped | queries {n}/{self.n}/{n_eval}/{n-n_eval}"
              f" | batches {b}/{len(self.seen)}/{batches_eval}/{b-batches_eval} | history < t verified")
        return dict(split=split, expected=n, seen=self.n, evaluated=n_eval, skipped=n-n_eval,
                    batches_expected=b, batches_seen=len(self.seen), batches_evaluated=batches_eval,
                    batches_skipped=b-batches_eval, full=full)


@contextmanager
def _trace(comp):
    # Observe the native input to select() and the actual padded decoder bundle.
    trace = {}
    make = comp._range_scores
    compose = comp._compose_facets

    def observe(*args, **kwargs):
        scores = make(*args, **kwargs)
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
    scores = trace["scores"]
    found, pos = scores.locate(p, o)
    hist = torch.zeros_like(p, dtype=torch.bool).index_fill(0, found, True)
    eligible = torch.zeros_like(hist).index_copy(0, found, torch.isfinite(scores.logits[pos]))
    rows, ids = aux["range_selected_pairs"]
    # IDs actually kept by top-k plus the mass prefix. Do not simulate selection.
    n = scores.num_entities
    selected = torch.isin(p * n + o, rows * n + ids)
    if (selected & ~eligible).any():
        raise RuntimeError("Selected target outside native Range support")
    pool = torch.zeros_like(selected)
    if trace["pool"] is not None:
        rows, ids = trace["pool"]
        pool = torch.isin(p * n + o, rows * n + ids)
    if (selected & ~pool).any():
        raise RuntimeError("Range target missing from merged candidate set")
    return hist, eligible, selected, pool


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


def _filtered(scores, p, o, filters):
    # Bound the temporary expanded query x vocabulary matrix.
    return torch.cat([compute_filtered_ranks(scores[p[i:i+512]], o[i:i+512], filters[i:i+512])
                      for i in range(0, len(p), 512)])


def _snapshot(trainer, batch, trace, ev, start, answers):
    trace.clear()
    _, _, q = trainer._forward_batch(batch, return_pair_only=True, sparse_loss_targets=False)
    aux = trainer._last_auxiliary
    p, o = aux["q_to_pair"], q[:, 2]
    base, post = aux["comp_pair_ent_score"], aux["pair_ent_score"]
    hist, eligible, selected, pool = _range(trace, aux, p, o)
    prior = _facets(trace["facets"], p, o, len(base))
    if (prior.isfinite() & ~pool).any():
        raise RuntimeError("Explicit target facet missing from merged candidate set")
    filters = RankingEvaluator.lookup_entity_answers(q, answers)
    if any(obj not in f for obj, f in zip(o.tolist(), filters)):
        raise ValueError("Incomplete ent_answers. Check inverse queries and test split")
    br = _filtered(base, p, o, filters)
    pr = _filtered(post, p, o, filters)
    values = torch.stack((hist, eligible, selected, pool, prior, br, pr), dim=1).tolist()
    for (s, r, obj, t), (h, e, sel, merged, a, b, z) in zip(q.tolist(), values):
        info = ev.classify_query(s, r, obj, t, start)
        yield dict(s=s, r=r, o=obj, t=t, window_start=start, regime=info["regime"],
                   subject_seen=info["subject_seen"], historical_ro=bool(h), eligible=bool(e),
                   selected=bool(sel), pool=bool(merged), facet=bool(np.isfinite(a)), prior_rank=a,
                   base_rank=int(b), post_rank=int(z))


def _mean(x):
    return float(np.mean(x)) if len(x) else np.nan


def _median(x):
    return float(np.median(x)) if len(x) else np.nan


def _se(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def _fmt(x):
    return f"{x:.4f}" if np.isfinite(x) else "N/A"


def _summarize(rows):
    def col(name, dtype):
        return np.array([r[name] for r in rows], dtype=dtype)

    reg, seen = col("regime", str), col("subject_seen", bool)
    hist, elig, sel, pool, hit = (col(k, bool) for k in ("historical_ro", "eligible", "selected", "pool", "facet"))
    prior = col("prior_rank", float)
    base, post = 1 / col("base_rank", float), 1 / col("post_rank", float)
    regimes = {r: reg == r for r in HistoricalRegimeEvaluator.REGIME_ORDER}
    novel = regimes["cross_relation"] | regimes["new_tail"] | regimes["unseen_pair"]
    if not np.all(np.logical_or.reduce(list(regimes.values()))):
        raise ValueError("Unknown regime")
    groups = dict(regimes, novel=novel, unseen_seen=regimes["unseen_pair"] & seen,
                  unseen_cold=regimes["unseen_pair"] & ~seen, micro=np.ones(len(rows), bool))
    summary, paired = [], []
    print("Counts | Hist=(r,o) in window, Elig=finite logit, Sel=Range kept, F=explicit facet (any channel)")
    print("Pool = merged IDs before compression. Conditional rates use ID overlap. Prior ranks exclude residuals and base.")
    print("Group                      n   Hist   Elig    Sel   Pool      F  Sel&F  Sel-F  F-Sel   Sel|Elig     F|Sel     F|Pool      F/n   priorMed|F   prior1|F")
    for name, m in groups.items():
        counts = [int((m & flag).sum()) for flag in (hist, elig, sel, pool, hit, sel & hit, sel & ~hit, hit & ~sel)]
        rates = [_mean(sel[m & elig]), _mean(hit[m & sel]), _mean(hit[m & pool]), _mean(hit[m]),
                 _median(prior[m & hit]), _mean(prior[m & hit] == 1)]
        summary.append(dict(group=name, n=int(m.sum()), **dict(zip(
            ("hist", "eligible", "selected", "pool", "facet", "both", "selected_only", "facet_only",
             "sel_given_eligible", "facet_given_sel", "facet_given_pool", "cand_recall",
             "prior_median_hit", "prior_top1_hit"), counts + rates))))
        print(f"{name:20} {m.sum():7}" + "".join(f"{v:7}" for v in counts)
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
            for key, rr in (("base", base), ("post", post), ("delta", post-base)):
                item[key] = _mean(rr[mask])
                item[key+"_se"] = _se(rr[mask])
            paired.append(item)
    present = [r for r in paired if r["group"] in regimes and r["subset"] == "all" and r["n"]]
    macro = dict(group="macro", subset="nonempty", n=sum(r["n"] for r in present))
    for k in ("base", "post", "delta"):
        macro[k] = _mean([r[k] for r in present])
        macro[k+"_se"] = np.sqrt(sum(r[k+"_se"]**2 for r in present))/len(present) if present else np.nan
    paired.append(macro)
    print(f"Filtered MRR ± query SE | paired Δ = Post − Base | macro over {len(present)} nonempty regimes | * n < 50")
    for r in paired:
        if r["subset"] not in ("all", "nonempty") and (r["group"] not in ("novel", "new_tail", "unseen_pair")
                                                         or r["subset"] not in ("facet_hit", "facet_miss")):
            continue
        print(f"{r['group']:18} {r['subset']:11} {r['n']:6}{'*' if 0 < r['n'] < 50 else ' '}",
              " ".join(f"{k} {_fmt(r[k])} ± {_fmt(r[k+'_se'])}" for k in ("base", "post", "delta")))
    return summary, paired


@torch.no_grad()
def audit_retrieval(trainer, test_loader, ent_answers, folder="retrieval_audit"):
    coverage = _Coverage(test_loader, "test")
    ev = HistoricalRegimeEvaluator(test_loader.dataset)
    rows = []
    with _probe(trainer, False) as comp, _trace(comp) as trace:
        for batch in tqdm(test_loader, desc="Test retrieval"):
            _, start = coverage.check(trainer, batch)
            rows.extend(_snapshot(trainer, batch, trace, ev, start, ent_answers))
    info = coverage.report(len(rows), len(coverage.seen))
    summary, paired = _summarize(rows)
    for name, data in (("queries", rows), ("stages", summary), ("paired", paired), ("coverage", [info])):
        _save(folder, name, data)
    return dict(coverage=info, stages=summary, paired=paired, queries=rows)


def _vectors(grads, params, q_dim):
    # Same 4d query / 3d key split as InductiveRepresentationComposer._range_scores.
    full = [torch.zeros_like(p) if g is None else g for g, p in zip(grads, params)]
    q, k = full[0][:, :q_dim], full[0][:, q_dim:]
    return {"kernel": torch.cat([g.flatten() for g in full]), "Wq": q.flatten(), "Wk": k.flatten()}


def _gradient_batch(trainer, batch, t, params, q_dim):
    _, _, q = trainer._forward_batch(batch, return_pair_only=True, sparse_loss_targets=True)
    aux, loss = trainer._last_auxiliary, trainer.loss_composer
    p, o, novel = aux["q_to_pair"], q[:, 2], aux["retrieval_novel"]
    # loss.forward() detaches its log components. Use the same differentiable
    # terms and denominators as the native sparse training path.
    ran, count = loss._range_nll(aux["range_scores"], p, o, novel)
    item = dict(t=t, queries=len(q), novel=int(novel.sum()), supported=int(count))
    if ran is None:
        return item, []
    per_query, _ = loss._sparse_ans_masked_nll(
        aux["ans_post_log_prob"], aux["ans_pair_idx"], aux["ans_ent_idx"],
        aux["num_unique_pairs"], p, o, mask_true_answers=loss.mask_true_answers,
        dense_fallback_pairs=aux["ans_dense_fallback_pairs"])
    post = per_query.mean()
    pg = _vectors(torch.autograd.grad(post, params, retain_graph=True, allow_unused=True), params, q_dim)
    rg = _vectors(torch.autograd.grad(ran, params, allow_unused=True), params, q_dim)
    if not torch.isfinite(torch.stack((post, ran))).all():
        raise FloatingPointError(f"Invalid NLL at {t}")
    result = []
    for name in pg:
        a, b = rg[name].double(), pg[name].double()
        nr, npst, dot = torch.stack((a.norm(), b.norm(), a @ b)).tolist()
        if not np.isfinite([nr, npst, dot]).all():
            raise FloatingPointError(f"Invalid gradient at {t} in {name}")
        eps = 1e-12
        result.append(dict(**item, block=name, range_nll=ran.item(), post_nll=post.item(),
                           range_norm=nr, post_norm=npst,
                           ratio=nr/npst if npst > eps else np.nan,
                           cosine=dot/(nr*npst) if min(nr, npst) > eps else np.nan))
    return item, result


def audit_gradients(trainer, train_loader, folder="retrieval_audit"):
    """Train-mode snapshot gradients at fixed weights, no optimizer or .grad updates."""
    coverage = _Coverage(train_loader, "train")
    batches, rows = [], []
    with _probe(trainer, True) as comp:
        params = tuple(comp.kernel_potential.parameters())
        q_dim = 4 * int(comp.dim)
        if (params[0] is not comp.kernel_potential[0].weight
                or params[0].size(1) != 7 * int(comp.dim)
                or comp.detach_retrieval_weights):
            raise ValueError("Expected the trainable shared 7d Range potential")
        for batch in tqdm(train_loader, desc="Train gradients"):
            t, _ = coverage.check(trainer, batch)
            item, values = _gradient_batch(trainer, batch, t, params, q_dim)
            batches.append(item)
            rows.extend(values)
            # Release the completed sparse graph before the next snapshot.
            trainer._last_auxiliary = trainer.model.last_auxiliary = None
    evaluated = [b for b in batches if b["supported"]]
    info = coverage.report(sum(b["queries"] for b in evaluated), len(evaluated))
    info.update(novel=sum(b["novel"] for b in batches), supported=sum(b["supported"] for b in batches))
    print(f"Range supported novel {info['supported']}/{info['novel']} | batches without eligible novel {len(batches)-len(evaluated)}")
    print("Fixed checkpoint, train mode | batch medians | ratio = ||g_range|| / ||g_post|| | cosine excludes norms ≤ 1e-12")
    for name in ("kernel", "Wq", "Wk"):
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
