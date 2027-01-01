"""Audit subject exclusion and relation conditioning in the YAGO object memory."""
import csv
import json
import math
import shutil
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from collections import defaultdict
from types import SimpleNamespace

import torch
import numpy as np
import yaml
from datasets.dataset import TKGDataset
from training.evaluation import (SnapshotCoverage, HistoricalRegimeEvaluator,
                        compute_filtered_ranks, build_filter_answers_from_quads)
from profiling.notebook import notebook_model

VARIANTS = ("Full", "NoMemory", "UnnormalizedSum", "NoGate")
REGIMES = HistoricalRegimeEvaluator.REGIME_ORDER
EPS = torch.finfo(torch.float32).eps


def save(folder, name, rows):
    if not rows:
        raise ValueError(f"Empty output: {name}")
    with (folder / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def unpack(batch):
    if len(batch) != 8 or len(batch[0]) != 1:
        raise ValueError("Expected one timestamp with local and global histories")
    local, _, q, _, lt, t, glob, gt = (item[0] for item in batch)
    return local, q, None, lt, t, glob, gt


def angle(a, b):
    a, b = a.double(), b.double()
    den = a.norm(dim=-1) * b.norm(dim=-1)
    valid = (a.norm(dim=-1) > EPS) & (b.norm(dim=-1) > EPS)
    cos = (a*b).sum(-1) / den
    return torch.where(valid, cos.clamp(-1, 1).acos().rad2deg(), torch.nan)


def check(errors, name, actual, ref):
    diff = (actual-ref).abs().max().item()
    errors[name] = max(errors.get(name, 0.), diff)
    torch.testing.assert_close(actual, ref, atol=2e-5, rtol=1e-5)


def snapshot(model, ns, batch, answers, evaluator, start, errors):
    local, q, _, lt, t, glob, gt = unpack(batch)
    device = next(model.parameters()).device
    ratk, comp = model.ratk, model.inductive_composer
    captured = {}
    write = ratk._object_memory

    def trace(writes, kernel):
        memory = write(writes, kernel)
        if memory is None:
            raise ValueError("No event writes for this YAGO test snapshot")
        captured["writes"], captured["memory"] = writes, memory
        return memory

    def gate_hook(module, args, out):
        captured["gate"] = out.sigmoid()

    def decoder_hook(module, args, kwargs):
        captured["decoder_kwargs"] = kwargs
        captured["decoder"] = args

    def composer_hook(module, args, kwargs):
        captured["step"] = kwargs["object_step"]

    with ExitStack() as stack:
        stack.enter_context(patch.object(ratk, "_object_memory", side_effect=trace))
        stack.enter_context(comp.object_query_gate.register_forward_hook(gate_hook))
        stack.enter_context(comp.register_forward_pre_hook(composer_hook, with_kwargs=True))
        stack.enter_context(model.ent_decoder.register_forward_pre_hook(decoder_hook, with_kwargs=True))
        model(local, q.to(device), lt, t, glob, gt, _return_pair_only=True,
              _capture_qualitative=True)
    aux = model.last_auxiliary
    pairs, inv = aux["_qual_pair_queries"], aux["q_to_pair"]
    torch.testing.assert_close(pairs[inv], q[:, :2].to(device), rtol=0, atol=0)
    e, conditioned, hist, table = captured["decoder"]
    gate, moved = captured["gate"], captured["step"]
    s, r = pairs.unbind(1)
    base, rel = aux["base_rel_state"], aux["_qual_rel_state"]
    pole, dyn = base[r], rel[r]
    log_k = aux["evidence_log_kernel"]
    keys, heads, idx, values = captured["writes"]
    _, by_sr, total, m_sr, m_tot, c_sr, c_tot = captured["memory"]
    ids = s*len(base)+r
    pos = torch.searchsorted(keys, ids).clamp_max(len(keys)-1)
    found = keys[pos] == ids
    raw_sum = total[r] - torch.where(found[:, None], by_sr[pos], 0.)
    project, retract = ns["tangent_project"], ns["spherical_retract"]
    # One occurrence per native directed write. Compute the denominator in FP64.
    def exclusive(weights):
        per_sr = weights.new_zeros(len(keys)).index_add(0, heads, weights)
        per_r = weights.new_zeros(len(base)).index_add(0, keys % len(base), per_sr)
        return per_r[r] - torch.where(found, per_sr[pos], 0.)
    mass = exclusive(log_k.exp().flatten()[idx].double())
    count = exclusive(torch.ones_like(idx))
    check(errors, "mass", m_tot[r] - torch.where(found, m_sr[pos], 0.), mass)
    check(errors, "count", (c_tot[r] - torch.where(found, c_sr[pos], 0)).double(), count.double())
    if ((mass <= 0) & (count > 0)).any():
        raise ArithmeticError("Nonpositive kernel mass for a nonempty history")
    denom = torch.where(count > 0, mass, 1.).to(raw_sum.dtype)
    raw = torch.where((count > 0)[:, None], raw_sum / denom[:, None], 0.)
    tangent = project(pole, raw)
    moved_ref = ns["spherical_parallel_transport"](pole, dyn, tangent)
    check(errors, "transport", moved, moved_ref)
    gated = gate*moved
    update = project(dyn, gated)
    check(errors, "relation", conditioned, retract(dyn, gated))
    unnorm_moved = ns["spherical_parallel_transport"](pole, dyn, project(pole, raw_sum))
    # Count distinct objects after removing all events of this subject.
    # Unique (subject, role, object) from forward rows, mirrored once.
    triples = set()
    for g in glob:
        for a, b, j in torch.cat((g.edge_index, g.edge_attr.reshape(1, -1))).T.tolist():
            if j < ratk.raw_num_rels:
                triples.add((a,j,b))
                triples.add((b,j+ratk.raw_num_rels,a))
    owners, objects, by_pair = defaultdict(set), defaultdict(set), defaultdict(set)
    for a, j, b in triples:
        owners[j,b].add(a)
        objects[j].add(b)
        by_pair[a,j].add(b)
    pair_data = torch.cat((pairs.flatten(), inv)).detach().cpu().numpy()
    pair_list = pair_data[:pairs.numel()].reshape(-1, 2)
    query_pairs = pair_data[pairs.numel():]
    nobj = [len(objects[j])-sum(len(owners[j,b]) == 1 for b in by_pair[a,j])
            for a,j in pair_list]
    variants = dict(Full=conditioned, NoMemory=dyn,
                    UnnormalizedSum=retract(dyn, gate*unnorm_moved), NoGate=retract(dyn, moved))
    quads = q.tolist()
    filters = [answers[a,j,time] for a,j,b,time in quads]
    if any(row[2] not in filt for row,filt in zip(quads, filters)):
        raise ValueError("Missing simultaneous true answer")
    target = q[:,2].to(device)
    ranks = {}
    finite = []
    for name, relation in variants.items():
        scores = model.ent_decoder(e, relation, hist, table, **captured["decoder_kwargs"])
        if name == "Full":
            check(errors, "decoder_logprob", scores, aux["pair_ent_score"])
            scores = aux["pair_ent_score"]
        finite.append(scores.isfinite().all())
        ranks[name] = compute_filtered_ranks(scores[inv], target, filters)
    fields = dict(events=count, mass=mass, raw=raw.norm(dim=1), raw_sum=raw_sum.norm(dim=1),
                  tangent=tangent.norm(dim=1), transported=moved.norm(dim=1), gated=gated.norm(dim=1),
                  update=update.norm(dim=1), rotation=angle(dyn, conditioned),
                  unnorm_rotation=angle(dyn, variants["UnnormalizedSum"]),
                  nogate_rotation=angle(dyn, variants["NoGate"]), gate_mean=gate.mean(1))
    rank_table = torch.cat((torch.stack(finite)[:, None], torch.stack(list(ranks.values()))), dim=1).cpu().numpy()
    for name, ok in zip(ranks, rank_table[:, 0]):
        if not ok:
            raise ArithmeticError(f"Nonfinite scores: {name}")
    ranks = dict(zip(ranks, rank_table[:, 1:]))
    arrays = dict(zip(fields, torch.stack(list(fields.values())).double().cpu().numpy()))
    rows = []
    for i, ((a,j,b,time), p) in enumerate(zip(quads, query_pairs)):
        info = evaluator.classify_query(a,j,b,time,start)
        rows.append(dict(t=time,s=a,r=j,o=b,regime=info["regime"],seen=info["subject_seen"],
                         objects=nobj[p],supported=bool(owners[j,b]-{a}),
                         **{k:v[p] for k,v in arrays.items()}, **{k:v[i] for k,v in ranks.items()}))
    vectors = {name:values.double().cpu().numpy() for name,values in
               dict(Full=conditioned, NoMemory=dyn, UnnormalizedSum=variants["UnnormalizedSum"],
                    NoGate=variants["NoGate"], Update=update, Gate=gate).items()}
    return rows, {(int(t),j,a):{name:x[i] for name,x in vectors.items()}
                  for i,(a,j) in enumerate(pair_list)}


def groups(rows):
    yield "all", rows
    for regime in REGIMES:
        yield regime, [x for x in rows if x["regime"] == regime]
    yield "non_repeat", [x for x in rows if not x["regime"].startswith("repeat_")]
    unseen = [x for x in rows if x["regime"] == "unseen_pair"]
    for seen in (True, False):
        yield ("unseen_seen" if seen else "unseen_cold"), [x for x in unseen if x["seen"] == seen]
    for regime in ("new_tail", "unseen_pair"):
        for yes in (True, False):
            yield regime+("_supported" if yes else "_outside"), [
                x for x in rows if x["regime"] == regime and x["supported"] == yes]


def mean(a):
    return float(np.mean(a)) if len(a) else math.nan


def se(a):
    return float(np.std(a,ddof=1)/math.sqrt(len(a))) if len(a)>1 else math.nan


def summarize(rows, vectors, folder):
    p1, p2, p3, detail = [], [], [], []
    print("P1: query weighted | medians | rotation in degrees | gate across query x feature")
    for group, block in groups(rows):
        n = len(block)
        ids = [(x["t"],x["r"],x["s"]) for x in block]
        meta = dict(group=group,N=n,small_n=n<50)
        d = dict(meta)
        for k in ("events","objects","mass","raw","raw_sum","tangent","transported","gated","update",
                  "rotation","unnorm_rotation","nogate_rotation","gate_mean","gate"):
            a = (np.asarray([vectors[i]["Gate"] for i in ids]).ravel() if k=="gate"
                 else np.asarray([x[k] for x in block]))
            valid = a[np.isfinite(a)]
            d[k+"_excluded"] = len(a)-len(valid)
            d[k+"_mean"] = mean(valid)
            for pct in (10,50,90):
                d[k+str(pct)] = float(np.percentile(valid,pct)) if len(valid) else math.nan
        p1.append(d)
        print(f"{group:23} {n:6}  objects={d['objects50']:6g}  raw={d['raw50']:8.2f}  "
              f"update={d['update50']:8.2f}  rot={d['rotation50']:6.2f}  unnorm_rot={d['unnorm_rotation50']:6.2f}  "
              f"gate={d['gate_mean']:.3f} [{'%.3f'%d['gate10']}, {'%.3f'%d['gate90']}]")
        full = np.array([x["Full"] for x in block],float)
        for name in VARIANTS:
            rank = np.array([x[name] for x in block],float)
            rr, diff = 1/rank, 1/rank-1/full
            rec = dict(meta,variant=name,MRR=mean(rr),SE=se(rr),delta=mean(diff),
                       deltaSE=se(diff),improved=int((diff>0).sum()),worse=int((diff<0).sum()))
            for k in (1,3,10):
                hits = (rank<=k).astype(float)
                delta = hits-(full<=k)
                rec.update({f"H{k}":mean(hits), f"dH{k}":mean(delta), f"dH{k}SE":se(delta)})
            p2.append(rec)
        buckets = defaultdict(set)
        for t,r,s in ids:
            buckets[t,r].add(s)
        for name in (*VARIANTS,"Update"):
            acc = []
            for (t,r), subjects in buckets.items():
                x = np.array([vectors[t,r,s][name] for s in sorted(subjects)])
                norm = np.linalg.norm(x,axis=1)
                ok = norm>EPS
                units = x[ok]/norm[ok,None]
                m = len(units)
                pairs = m*(m-1)//2
                # Exact sum over distinct unordered subject pairs, without forming a Gram matrix.
                cosine = ((units.sum(0)**2).sum()-m)/(2*pairs) if pairs else math.nan
                item = dict(group=group,variant=name,t=t,r=r,subjects=len(x),valid=m,
                            excluded=len(x)-m,pairs=pairs,cosine=cosine,small_n=m<50)
                detail.append(item)
                acc.append(item)
            good = [a for a in acc if a["pairs"]]
            pairs = sum(a["pairs"] for a in good)
            p3.append(dict(group=group,variant=name,unique_queries=len(set(ids)),
                           excluded=sum(a["excluded"] for a in acc),groups=len(acc),
                           comparable=len(good),pairs=pairs,
                           mean_cos=mean([a["cosine"] for a in good]),
                           pair_cos=sum(a["cosine"]*a["pairs"] for a in good)/pairs if pairs else math.nan))
    macro = []
    print("\nP2: MRR and paired change versus Full (positive favors variant)")
    for name in VARIANTS:
        reg = [x for x in p2 if x["variant"]==name and x["group"] in REGIMES and x["N"]]
        rec = dict(variant=name,regimes=len(reg),MRR=mean([x["MRR"] for x in reg]),
                   delta=mean([x["delta"] for x in reg]))
        for key in ("SE","deltaSE"):
            rec[key] = math.sqrt(sum(x[key]**2 for x in reg))/len(reg) if reg else math.nan
        macro.append(rec)
        print(name, "Macro",rec)
        for x in p2:
            if x["variant"]==name:
                print(f"{x['group']:23} {x['N']:6}{'*' if x['small_n'] else ' '}  "
                      f"{x['MRR']:.6f} ±{x['SE']:.6f}  Δ{x['delta']:+.6f} ±{x['deltaSE']:.6f}  "
                      f"H@1/3/10 {x['H1']:.5f} {x['H3']:.5f} {x['H10']:.5f}")
    print("\nP3: mean cosine, equal weight per comparable (relation,time)")
    for group,_ in groups(rows):
        items = [a for a in p3 if a["group"]==group]
        print(f"{group:23} {items[0]['comparable']:3}/{items[0]['groups']:3}",
              " ".join(f"{x['variant']}={x['mean_cos']:.6f}" for x in items))
    for name,data in [("queries",rows),("P1",p1),("P2",p2),("macro",macro),
                      ("P3",p3),("P3_by_relation_time",detail)]:
        save(folder,name,data)


@torch.no_grad()
def audit(checkpoint, device=None):
    path = Path(checkpoint).resolve(strict=True)
    root = path.parent.parent
    cfg = yaml.safe_load((root/"config.yaml").read_text())
    dc = cfg["dataset"]
    if dc["dataset"].upper()!="YAGO" or not dc["add_inverse"]:
        raise ValueError("Expected YAGO with inverse relations")
    ds = TKGDataset(mode="test", **dc)
    ns = notebook_model()
    with torch.random.fork_rng(devices=[]):
        model = ns["Model"].from_config(cfg["model"], dc, ds.num_nodes, ds.num_rels)
    state = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
    model.load_state_dict(state, strict=True)
    del state
    if not (model.spherical_manifold and model.use_parallel_transport and
            hasattr(model.ratk, "object_memory_gate") and hasattr(model.inductive_composer, "object_query_gate")):
        raise ValueError("Expected spherical RATK object memory with parallel transport")
    model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    answers,_ = build_filter_answers_from_quads(ds.train_quads,ds.valid_quads,ds.test_quads,
                           raw_num_rels=ds.raw_num_rels,add_inverse=True,include_relations=False)
    evaluator = HistoricalRegimeEvaluator(ds)
    coverage = SnapshotCoverage(ds,"test")
    adapter = SimpleNamespace(_prepare_batch=unpack)
    rows, vectors, errors, batches = [], {}, {}, 0
    modes = [(m,m.training) for m in model.modules()]
    old = model.last_auxiliary
    print("Checkpoint",path)
    try:
        model.eval()
        for batch in ds.get_loader(batch_size=1):
            t,start = coverage.check(adapter,batch)
            block, vec = snapshot(model,ns,batch,answers,evaluator,start,errors)
            if len(block)!=coverage.expected[t] or len(vec)!=len(set((x["s"],x["r"]) for x in block)):
                raise ValueError("Query coverage mismatch")
            rows.extend(block)
            vectors.update(vec)
            batches += 1
            model.last_auxiliary = None
    finally:
        model.last_auxiliary = old
        for module,mode in modes:
            module.training = mode
    counts = coverage.report(len(rows),batches)
    print("Coverage",counts)
    if not counts["full"]:
        raise ValueError("Partial Test Evaluation")
    print("Full Test Split | history < t verified | max abs errors",errors)
    from tempfile import mkdtemp
    folder = Path(mkdtemp(prefix="ObjectMemory_"+path.stem+"_", dir=root))
    summary = dict(checkpoint=str(path),coverage=counts,max_abs_errors=errors,
                   angle_eps=EPS,history_before_target=True,device=str(next(model.parameters()).device),
                   variants=list(VARIANTS),version=torch.__version__)
    (folder/"coverage.json").write_text(json.dumps(summary,indent=2))
    summarize(rows,vectors,folder)
    print("* N < 50. Query-level SE only. Overlapping histories. NaN = unavailable.")
    print("Saved",shutil.make_archive(str(folder),"zip",root_dir=folder))
    return folder


if __name__ == "__main__":
    if "get_ipython" in globals():
        # Paste the entire file into one cell after the YAGO run.
        if "best_ckpt_path" not in globals():
            raise ValueError("Set best_ckpt_path to the YAGO B2.1a best.pt before running this cell.")
        object_audit_dir = audit(best_ckpt_path)
    else:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("checkpoint")
        audit(parser.parse_args().checkpoint)
