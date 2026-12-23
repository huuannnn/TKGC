# Paste this whole file into one cell after loading the checkpoint in main.ipynb.
def diagnose_same(trainer, test_loader, ent_answers):
    import inspect
    from unittest.mock import patch
    import numpy as np
    import torch
    from evaluation import HistoricalRegimeEvaluator, RankingEvaluator, SnapshotCoverage
    from diagnose_retrieval import _filtered, _gate_context

    model = trainer.model
    comp = model.inductive_composer
    if not (comp and getattr(comp, "use_memory_facets", False) and comp.use_same_channel):
        raise ValueError("Full requires memory facets and Same enabled")
    if comp.single_composed_vector_decoder:
        raise ValueError("Expected the mixture decoder")
    evaluator = HistoricalRegimeEvaluator(test_loader.dataset)
    coverage = SnapshotCoverage(test_loader.dataset, "test")
    variants = ("Full", "NoSameFusion", "NoSameRetrieval")
    compose = comp._compose_facets
    match = comp.graph_index.match_queries
    snapshots, chunks = [], {name: [] for name in variants}

    def without_same(*args, **kwargs):
        # Also remove Same events from local subject context, which use_same_channel alone leaves active.
        kwargs["use_same"] = False
        return match(*args, **kwargs)

    def forward(batch):
        captured = {}
        def capture(*args, **kwargs):
            inputs = inspect.signature(compose).bind(*args, **kwargs).arguments
            captured.update(inputs)
            captured["bundle"] = compose(*args, **kwargs)
            return captured["bundle"]

        with patch.object(comp, "_compose_facets", new=capture):
            _, _, q = trainer._forward_batch(batch, return_pair_only=True)
        if not torch.equal(q.cpu(), batch[2][0].cpu()):
            raise RuntimeError("Query order changed")
        aux = trainer._last_auxiliary
        if not captured and aux["evidence_log_kernel"].size(1):
            raise RuntimeError("Missing native facet composition")
        bundle = captured.pop("bundle", None)
        result = (aux["pair_ent_score"], aux["comp_pair_ent_score"], bundle)
        trainer._last_auxiliary = model.last_auxiliary = None
        return q, aux["q_to_pair"], result, captured

    def replay(inputs):
        # Only w_s reads kernel inside _compose_facets. Cross uses the captured source weights.
        # Reuse the identical q_match, candidate groups, Peer/Range masses and Base.
        masked = dict(inputs, kernel=torch.zeros_like(inputs["kernel"]))
        bundle = compose(**masked)
        if bundle is None:
            # Native Base-only path for a batch with no remaining history support.
            bundle = dict(precomputed_eta_comp=inputs["eta_comp"], eff_list=[],
                          active_pairs=inputs["q_relation"].new_empty(0))
        post, base = model.ent_decoder.forward_facets(
            inputs["q_sub_state"], inputs["q_rel_state"], inputs["ent_norm"], facet_bundle=bundle)
        return post, base, bundle

    def measure(name, result, p, o, filters, pool):
        post, base, bundle = result
        if not torch.isfinite(post).all() or not torch.isfinite(base).all():
            raise FloatingPointError(f"Nonfinite decoder scores in {name}")
        gate = _gate_context(bundle, p, base)
        weights = torch.stack([gate["alpha_" + c] for c in ("same", "cross", "peer", "range")], 1)
        rho = weights.sum(1)
        same = gate["alpha_same"]
        valid = gate["kappa_same"].isfinite()
        if name != "Full" and (valid.any() or same.ne(0).any()):
            raise RuntimeError(f"Same still active in {name}")
        pi = same / rho.masked_fill(rho == 0, torch.nan)
        hit = torch.zeros_like(o, dtype=torch.bool)
        if pool is not None:
            ids = pool["u_row"] * post.size(1) + pool["u_dst"]
            hit = torch.isin(p * post.size(1) + o, ids)
        values = dict(
            post_rank=_filtered(post, p, o, filters, True),
            base_rank=_filtered(base, p, o, filters, True),
            logp=post[p, o], rho=rho, pi_same=pi, same_valid=valid, pool_hit=hit, **gate)
        chunks[name].append({k: v.detach().cpu().numpy() for k, v in values.items()})

    def run_batch(batch):
        _, start = coverage.check(trainer, batch)
        q, p, full, inputs = forward(batch)
        filters = RankingEvaluator.lookup_entity_answers(q, ent_answers)
        o = q[:, 2]
        if any(y not in f for y, f in zip(o.tolist(), filters, strict=True)):
            raise ValueError("Incomplete entity filters, including inverse answers")
        pool = inputs["q_match"]["cand_group"] if inputs else None
        measure("Full", full, p, o, filters, pool)
        fusion = replay(inputs) if inputs else full
        torch.testing.assert_close(fusion[1], full[1], rtol=0, atol=0)
        measure("NoSameFusion", fusion, p, o, filters, pool)
        del full, fusion, inputs, pool
        with patch.object(comp, "use_same_channel", False), patch.object(
                comp.graph_index, "match_queries", new=without_same):
            other_q, other_p, result, other = forward(batch)
        if not torch.equal(q, other_q) or not torch.equal(p, other_p):
            raise RuntimeError("Unpaired retrieval run")
        if other and other["q_match"]["row_s"].numel():
            raise RuntimeError("Same candidates still retrieved")
        measure("NoSameRetrieval", result, p, o, filters,
                other["q_match"]["cand_group"] if other else None)
        snapshots.append((q.cpu(), start))

    modes = [(m, m.training) for m in model.modules()]
    saved = trainer._last_auxiliary, model.last_auxiliary
    try:
        model.eval()
        with torch.no_grad(), torch.random.fork_rng():
            for batch in test_loader:
                run_batch(batch)
                print(f"Same audit | batches {len(snapshots)}/{len(coverage.expected)} | queries {coverage.n}",
                      flush=True)
    finally:
        trainer._last_auxiliary, model.last_auxiliary = saved
        for module, mode in modes:
            module.training = mode

    n = sum(len(q) for q, _ in snapshots)
    info = coverage.report(n, len(snapshots))
    if not n:
        print("Partial Test Evaluation", info)
        return dict(coverage=info, reports={}, data={})
    reports, data = {}, {}
    for name, parts in chunks.items():
        cols = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
        if len(parts) != len(snapshots) or any(len(col) != n for col in cols.values()):
            raise RuntimeError(f"Coverage mismatch in {name}")
        data[name] = cols
        report = evaluator.summarize_filtered(torch.from_numpy(cols["post_rank"]), snapshots, info)
        reports[name] = report
        print("\n", name)
        print(evaluator.format_report(report))

    rows = reports["Full"]["records"]
    regime = np.array([r["regime"] for r in rows])
    seen = np.array([r["subject_seen"] for r in rows])
    groups = {r: regime == r for r in evaluator.REGIME_ORDER}
    new = groups["new_tail"]
    same = data["Full"]["same_valid"]
    # Ground truth is consulted here only for post-hoc stratification.
    repeat_keys = {(r["s"], r["relation_id"], r["t"]) for r in rows if r["regime"] == "repeat_in_window"}
    mixed = np.array([(r["s"], r["relation_id"], r["t"]) in repeat_keys for r in rows])
    groups.update(unseen_seen=groups["unseen_pair"] & seen, unseen_cold=groups["unseen_pair"] & ~seen,
                  new_with_Same=new & same, new_no_Same=new & ~same,
                  new_mixed=new & same & mixed, new_no_repeat=new & same & ~mixed,
                  micro=np.ones(n, dtype=bool))

    def mean(x):
        return x.mean(dtype=np.float64) if len(x) else np.nan

    def se(x):
        return x.std(ddof=1, dtype=np.float64) / np.sqrt(len(x)) if len(x) > 1 else np.nan

    def label(key, mask):
        return f"{key:18} {mask.sum():6}{'*' if 0 < mask.sum() < 50 else ' '}"

    print("\nFull gate means conditional on valid Same. piS = alphaS/rho for rho > 0.")
    print("new_mixed / new_no_repeat split new_with_Same by a repeat answer at the same (s,r,t).")
    print("Group                   n     nS    nPi     rho     piS  alphaS  kappaS")
    full = data["Full"]
    for key, mask in groups.items():
        eligible = mask & same
        pi_ok = eligible & np.isfinite(full["pi_same"])
        values = [mean(full["rho"][eligible]), mean(full["pi_same"][pi_ok]),
                  mean(full["alpha_same"][eligible]), mean(full["kappa_same"][eligible])]
        print(label(key, mask), f"{eligible.sum():5} {pi_ok.sum():6}", *(f"{v:7.4f}" for v in values))

    print("\nFull channel kappa, paired only where both channels are valid. Each block = count, Same, other.")
    print("Group                  Same vs Cross             Same vs Peer              Same vs Range")
    for key, mask in groups.items():
        blocks = []
        for channel in ("cross", "peer", "range"):
            k = full["kappa_" + channel]
            both = mask & same & np.isfinite(k)
            blocks.append(f"{both.sum():6} {mean(full['kappa_same'][both]):9.4f} {mean(k[both]):9.4f}")
        print(f"{key:18}", *blocks)

    print("\nQuery means. Pool = target in retrieved IDs before fusion and compression.")
    print("Group                   n     BaseR     PostR   BaseMRR   PostMRR   Pool    rho     aB     aS     aC     aP     aR")
    for name, cols in data.items():
        print(name)
        for key, mask in groups.items():
            br, pr = cols["base_rank"][mask], cols["post_rank"][mask]
            stats = [mean(br), mean(pr), mean(1./br.astype(float)), mean(1./pr.astype(float))]
            features = ["pool_hit", "rho", "alpha_base", "alpha_same", "alpha_cross", "alpha_peer", "alpha_range"]
            print(label(key, mask), *(f"{v:9.4f}" for v in stats),
                  *(f"{mean(cols[k][mask]):6.3f}" for k in features))

    print("\nPaired differences, left minus right. Positive dMRR or dLogP favors left.")
    print("dLogP uses unfiltered target log probabilities. Ranks use filtered scores. Query SE, * n < 50.")
    paired = {}
    for left, right in [(variants[1], variants[0]), (variants[2], variants[0]), (variants[2], variants[1])]:
        print(left, "-", right)
        print("Group                   n       dMRR         SE     dLogP       SE      wins    ties  losses")
        a, b = data[left], data[right]
        rr = 1./a["post_rank"].astype(float) - 1./b["post_rank"].astype(float)
        lp = a["logp"].astype(float) - b["logp"].astype(float)
        paired[left, right] = {}
        for key, mask in groups.items():
            x, y = rr[mask], lp[mask]
            stats = dict(n=len(x), delta_mrr=mean(x), se=se(x), delta_logp=mean(y), logp_se=se(y),
                         wins=int((x>0).sum()), ties=int((x==0).sum()), losses=int((x<0).sum()))
            paired[left, right][key] = stats
            print(label(key, mask), f"{mean(x):10.6f} {se(x):10.6f} {mean(y):9.5f} {se(y):9.5f}",
                  f"{stats['wins']:7} {stats['ties']:7} {stats['losses']:7}")
    return dict(coverage=info, reports=reports, data=data, groups=groups, paired=paired)


if __name__ == "__main__":
    same_audit = diagnose_same(trainer, test_loader, ent_answers)
