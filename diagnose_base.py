# Paste into one cell after loading the checkpoint, or use %run -i diagnose_base.py
def diagnose_base(trainer, loader):
    """Fixed-checkpoint objective and pre-clip VJPs. No backward(), step(), or file writes."""
    from contextlib import ExitStack
    from unittest.mock import patch
    import numpy as np
    import torch
    import torch.nn.functional as F
    from evaluation import HistoricalRegimeEvaluator, SnapshotCoverage

    model, loss = trainer.model, trainer.loss_composer
    comp, decoder = model.inductive_composer, model.ent_decoder
    if not (comp.use_memory_facets and comp.use_same_channel and comp.use_range_basis
            and comp.use_role_prototype and comp.role_facets and not comp.single_composed_vector_decoder):
        raise ValueError("Expected the Full Same + Range mixture")
    if not loss.mask_true_answers or loss.complementary_base_loss or loss.rel_weight or any(loss.auxiliary_weights.values()):
        raise ValueError("Expected filtered Post + optional standard Base and Range objectives")
    ds = loader.dataset
    coverage = SnapshotCoverage(ds, ds.mode)
    regimes = HistoricalRegimeEvaluator(ds)
    names = (*regimes.REGIME_ORDER, "new_mixed", "repeat_mixed", "new_no_repeat",
             "new_no_Same", "unseen_seen", "unseen_cold", "all")
    params = tuple(p for p in decoder.parameters() if p.requires_grad)
    if not params:
        raise ValueError("Expected trainable ConvTransE parameters")
    bw, rw = loss.base_weight, loss.range_weight
    eps = 1e-12
    queries, pairs, conflicts, checks = [], [], [], []
    param_rows = []

    def arrays(**fields):
        return {k: v.detach().cpu().numpy() for k, v in fields.items()}

    def snapshot(batch):
        t, start = coverage.check(trainer, batch)
        cache = {}
        native_decode = decoder.forward_facets_sparse_targets

        def split_base_input(module, args):
            # Probe the direct branch in the same coordinates as the shared query.
            cache["direct"] = args[0].clone()
            return (cache["direct"],)

        def decode(*args, facet_bundle, **kwargs):
            if "shared_query" in facet_bundle:
                cache.update(eta=facet_bundle["shared_query"], bundle=facet_bundle)
                return native_decode(*args, facet_bundle=facet_bundle, **kwargs)
            eta = facet_bundle["precomputed_eta_comp"]
            # Only the standalone Base logits consume this identity copy.
            # The other paths still see the original eta, so dL/deta includes both.
            direct = eta.clone()
            cache.update(eta=eta, direct=direct, bundle=facet_bundle)
            return native_decode(*args, facet_bundle=dict(facet_bundle, precomputed_eta_comp=direct), **kwargs)

        def tap(fn, key):
            def capture(*args, **kwargs):
                value = fn(*args, **kwargs)
                cache[key] = value
                return value
            return capture

        with ExitStack() as stack:
            if hasattr(comp, "base_head"):
                stack.enter_context(comp.base_head.register_forward_pre_hook(split_base_input))
            stack.enter_context(patch.object(decoder, "forward_facets_sparse_targets", new=decode))
            stack.enter_context(patch.object(comp, "_range_scores", new=tap(comp._range_scores, "range")))
            _, rel, q = trainer._forward_batch(batch, return_pair_only=True, sparse_loss_targets=True)
            if not torch.equal(q.cpu(), batch[2][0].cpu()):
                raise RuntimeError("Query order changed")
            aux = trainer._last_auxiliary
            p, target = aux["q_to_pair"], q[:, 2]
            eta, direct = cache["eta"], cache["direct"]
            counts = len(eta)
            n = len(q)
            # Labels are computed only after the complete model forward.
            labels = [regimes.classify_query(s, r, o, stamp, start) for s, r, o, stamp in q.tolist()]
            group = np.array([v["regime"] for v in labels])
            seen = np.array([v["subject_seen"] for v in labels])
            novel = torch.tensor([not v["is_repeat"] for v in labels], device=q.device)
            if "retrieval_novel" in aux and not torch.equal(novel, aux["retrieval_novel"]):
                raise ValueError("Historical novelty mismatch")
            trace = {}
            work = dict(aux, loss_trace=trace, retrieval_novel=novel)
            # Composer exposes Range scores to training only. Use the native pre-selection
            # scores captured above to evaluate the same objective in eval mode.
            if "range" in cache:
                work["range_scores"] = cache["range"]
            elif aux["evidence_log_kernel"].size(1):
                raise RuntimeError("Expected native Range scores")
            for fn, key in [("_sparse_ans_masked_nll", "post"), ("_pair_masked_nll", "base")]:
                stack.enter_context(patch.object(loss, fn, new=tap(getattr(loss, fn), key)))
            total, parts = loss(None, rel, q, work)

        post, log_post = cache["post"]
        base = cache["base"]
        torch.testing.assert_close(base.mean(), trace["base"])
        torch.testing.assert_close(post.mean(), trace["post"])
        with torch.no_grad():
            logits = aux["comp_pair_ent_score"]
            log_base = logits[p, target] - torch.logsumexp(logits, 1)[p]
            log_alpha = aux["comp_log_alpha"].double()
            gamma = (log_alpha + log_base.double() - log_post.double()).exp()
            bundle = cache["bundle"]
            valid = torch.zeros(counts, dtype=torch.bool, device=p.device)
            active = bundle["active_pairs"]
            if len(active):
                valid = valid.index_copy(0, active, bundle["channel_valid"][:, 0])
            supported = torch.zeros_like(novel)
            range_rows = torch.zeros_like(post)
            if "range" in cache:
                scores = cache["range"]
                found, pos = scores.locate(p, target)
                keep = novel[found] & torch.isfinite(scores.logits[pos])
                idx = found[keep]
                if not torch.equal(idx, trace["range_indices"]):
                    raise RuntimeError("Range support mismatch")
                if len(idx):
                    neg = scores.logits.index_fill(0, pos.unique(), -torch.inf)
                    per = F.softplus(scores.log_partitions(neg)[p[idx]] - scores.logits[pos[keep]])
                    torch.testing.assert_close(per.mean(), parts["range_nll"])
                    range_rows = range_rows.index_copy(0, idx, per)
                    supported = supported.index_fill(0, idx, True)
            objective = post + bw * base + rw * range_rows
            torch.testing.assert_close(objective.mean(), total)
            if not torch.isfinite(objective).all() or not torch.isfinite(gamma).all():
                raise FloatingPointError(f"Invalid objective or responsibility at {t}")
            check = dict(t=t, n=n, objective_error=float((total - objective.mean()).abs()))
            if trace["range_objective"] is not None:
                term = trace["range_objective"]
                if not term.requires_grad:
                    raise RuntimeError("Detached Range objective")
                rg, = torch.autograd.grad(term, eta, retain_graph=True, allow_unused=True)
                if rg is not None and torch.count_nonzero(rg):
                    raise RuntimeError("Range now depends on eta. Revisit the gradient decomposition.")
            pair_ids = p.cpu().numpy()
            same = valid[p].cpu().numpy()
            rep = group == "repeat_in_window"
            new = group == "new_tail"
            mixed = np.intersect1d(pair_ids[rep], pair_ids[new & same])
            in_mixed = np.isin(pair_ids, mixed)
            details = dict(new_mixed=new & same & in_mixed, repeat_mixed=rep & in_mixed,
                           new_no_repeat=new & same & ~in_mixed, new_no_Same=new & ~same,
                           unseen_seen=(group == "unseen_pair") & seen,
                           unseen_cold=(group == "unseen_pair") & ~seen)
            meta = arrays(q=q, post=post, base=base, raw_post=-log_post, raw_base=-log_base,
                          alpha=log_alpha.exp(), gamma=gamma, support=supported, range_loss=range_rows,
                          objective=objective)
            queries.append(dict(meta, regime=group, **details))
            keys = torch.unique(q[:, 0] * model.num_rels + q[:, 1])
            if not torch.equal(keys[p], q[:, 0] * model.num_rels + q[:, 1]):
                raise RuntimeError("Unexpected pair index mapping")

        # One VJP per nonempty regime. Every selected row keeps the complete
        # snapshot answer mask. Sum by pair before computing norms or cosines.
        summed = torch.zeros_like(eta)
        by_regime = {}
        for name in regimes.REGIME_ORDER:
            mask = torch.as_tensor(group == name, device=p.device)
            if not mask.any():
                continue
            ids, num = torch.unique(p[mask], return_counts=True)
            gp, gd = torch.autograd.grad(post[mask].sum(), (eta, direct), retain_graph=True)
            gb, = torch.autograd.grad(base[mask].sum(), eta, retain_graph=True)
            summed = summed + gp + bw * gb
            block = torch.stack((gp, gd, gb), 1)
            if not torch.isfinite(block).all():
                raise FloatingPointError(f"Nonfinite gradients at {t}, {name}")
            outside = torch.ones(counts, device=p.device, dtype=torch.bool).index_fill(0, ids, False)
            if torch.count_nonzero(block[outside]):
                raise RuntimeError("Cross-pair coupling detected")
            by_regime[name] = block
            records = arrays(key=keys[ids], n=num, grad=block[ids].double())
            labels_by_pair = {label: np.isin(ids.cpu().numpy(), pair_ids[sel & (group == name)])
                              for label, sel in details.items()}
            pairs.append(dict(records, t=np.full(len(ids), t), regime=np.full(len(ids), name),
                              **labels_by_pair))

        native, = torch.autograd.grad(total, eta, retain_graph=True)
        torch.testing.assert_close(summed / n, native, atol=1e-6, rtol=1e-4)
        check["gradient_error"] = float((summed / n - native).abs().max())
        checks.append(check)

        def param_grad(v):
            gs = torch.autograd.grad(eta, params, grad_outputs=v, retain_graph=True)
            result = torch.cat([g.detach().flatten() for g in gs]).double()
            if not torch.isfinite(result).all():
                raise FloatingPointError("Invalid ConvTransE gradient")
            return result

        # ConvTransE is upstream of eta. This VJP retains parameter sharing
        # between different queries within a snapshot.
        joint = param_grad(native)
        for name, block in by_regime.items():
            masks = {name: group == name}
            masks.update({label: selected & (group == name) for label, selected in details.items()})
            for label, selected in masks.items():
                if not selected.any():
                    continue
                ids = torch.as_tensor(np.unique(pair_ids[selected]), device=p.device)
                sub = torch.zeros_like(block).index_copy(0, ids, block[ids]) / int(selected.sum())
                a, b = param_grad(sub[:, 0]), param_grad(sub[:, 2])
                param_rows.append(dict(t=t, group=label, n=int(selected.sum()),
                                       post=float(a.norm()), base=float(b.norm()), dot=float(a @ b),
                                       joint=float(joint.norm()), post_joint=float(a @ joint),
                                       contribution=float((a + bw*b).norm()) * selected.sum()/n))
        if len(mixed):
            ids = torch.as_tensor(mixed, device=p.device)
            conflicts.append(arrays(key=keys[ids], t=torch.full_like(ids, t), joint=native[ids].double(),
                                    new=by_regime["new_tail"][ids].double(),
                                    repeat=by_regime["repeat_in_window"][ids].double()))

    saved = trainer._last_auxiliary, model.last_auxiliary
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        with torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng():
            for batch in loader:
                snapshot(batch)
                trainer._last_auxiliary = model.last_auxiliary = None
                print(f"Base audit | {len(checks)}/{len(coverage.expected)} snapshots | {coverage.n} rows", flush=True)
    finally:
        trainer._last_auxiliary, model.last_auxiliary = saved
        for module, mode in modes:
            module.training = mode

    info = coverage.report(sum(c["n"] for c in checks), len(checks))
    print(("Full Test Split" if info["full"] else "Partial Test Evaluation") if ds.mode == "test" else ds.mode, info)
    if not checks:
        return dict(coverage=info)
    def join(parts):
        return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]} if parts else {}
    rows, table, mixed = map(join, (queries, pairs, conflicts))
    def mean(x):
        return x.mean(dtype=float) if len(x) else np.nan
    def se(x):
        return x.std(dtype=float, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    def norm(x):
        return np.linalg.norm(x, axis=-1)
    def angle(x, y):
        a, b = norm(x), norm(y)
        keep = (a > eps) & (b > eps)
        cos = (x[keep] * y[keep]).sum(-1) / (a[keep] * b[keep])
        return len(cos), len(a)-len(cos), mean(cos), se(cos), mean(cos < 0)
    def label(name, n):
        return f"{name:19} {n:6}{'*' if 0 < n < 50 else ' '}"
    print(f"Eval checkpoint | Post + {bw:g} Base + {rw:g} Range | max_abs_error",
          {k: max(c[k] for c in checks) for k in ("objective_error", "gradient_error")})
    print("All NLLs filtered except rawPost/rawBase. Range mean on nR only. Obj includes zero contribution outside support.")
    print("Query group              n    Post    Base    rawPost  rawBase     alpha0     gamma0    nR  Range     Obj    ObjSE")
    for name in names:
        if name == "all":
            mask = np.ones(len(rows["q"]), bool)
        elif name in regimes.REGIME_ORDER:
            mask = rows["regime"] == name
        else:
            mask = rows[name]
        supported = mask & rows["support"]
        values = [mean(rows[k][mask]) for k in ("post","base","raw_post","raw_base")]
        print(label(name, mask.sum()), *(f"{v:8.4f}" for v in values),
              *(f"{mean(rows[k][mask]):10.3g}" for k in ("alpha","gamma")),
              f"{supported.sum():5} {mean(rows['range_loss'][supported]):7.3f}",
              f"{mean(rows['objective'][mask]):7.3f} {se(rows['objective'][mask]):7.4f}")

    print("Shared query | per (s,r,t,regime) mean gradient | P=Post D=direct Base branch I=remaining paths B=standalone Base")
    print("Group                 pairs      ||P||     ||D||     ||I||     ||B||   valid excl   cos(P,B)     SE    neg%")
    for name in names[:-1]:
        mask = table["regime"] == name if name in regimes.REGIME_ORDER else table[name]
        g = table["grad"][mask] / table["n"][mask, None, None]
        a, d, b = g[:, 0], g[:, 1], g[:, 2]
        valid, excluded, cos, err, neg = angle(a,b)
        print(label(name, len(g)), *(f"{mean(norm(x)):9.3g}" for x in (a,d,a-d,b)),
              f"{valid:6} {excluded:4} {cos:10.4f} {err:7.4f} {100*neg:7.2f}")

    print("ConvTransE | norms of group mean gradients, averaged equally across nonempty snapshots")
    print("Contrib = norm of group contribution to snapshot objective gradient. J = full objective gradient.")
    print("Group              snapshots    ||Post||   ||Base||    Contrib   valid excl   cos(P,B)   neg%  valid excl  cos(P,J)")
    for name in names[:-1]:
        records = [r for r in param_rows if r["group"] == name]
        cos = np.array([r["dot"]/(r["post"]*r["base"]) for r in records if min(r["post"], r["base"]) > eps])
        cj = np.array([r["post_joint"]/(r["post"]*r["joint"]) for r in records if min(r["post"], r["joint"]) > eps])
        print(f"{name:19} {len(records):5}", *(f"{mean(np.array([r[k] for r in records])):11.4g}" for k in ("post","base","contribution")),
              f"{len(cos):6} {len(records)-len(cos):4} {mean(cos):9.4f} {100*mean(cos<0):7.2f}",
              f"{len(cj):6} {len(records)-len(cj):4} {mean(cj):9.4f}")

    print("Mixed pairs | summed gradients per (s,r,t), including every answer of each indicated regime")
    print("Directions                    valid excl     cosine       SE     neg%")
    if mixed:
        new, rep, joint = mixed["new"], mixed["repeat"], mixed["joint"]
        for title, x, y in [("Post new vs Post repeat", new[:,0], rep[:,0]),
                            ("Base new vs Base repeat", new[:,2], rep[:,2]),
                            ("Base new vs Post repeat", new[:,2], rep[:,0]),
                            ("Post new vs joint", new[:,0], joint),
                            ("Post repeat vs joint", rep[:,0], joint),
                            ("Base new vs joint", new[:,2], joint)]:
            valid, excluded, cos, err, neg = angle(x, y)
            print(f"{title:28} {valid:6} {excluded:4} {cos:10.4f} {err:8.4f} {100*neg:8.2f}")
    else:
        print("No mixed pairs available")
    print("* n < 50. Cosines exclude either norm <= 1e-12. SE uses the displayed unit, without clustering.")
    return dict(coverage=info, queries=rows, pairs=table, mixed=mixed, conv=param_rows, checks=checks)


if __name__ == "__main__":
    base_audit = diagnose_base(trainer, test_loader)
