from __future__ import annotations

import bisect
from collections import defaultdict
import sys
from typing import Any, Callable, Iterable, Optional

import numpy as np
import torch
from tqdm import tqdm


def with_rows(base: np.ndarray, indices: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Place unique diagnostic rows in their original order without modifying the input."""
    table = torch.from_numpy(base)
    rows = torch.as_tensor(indices, dtype=torch.long, device="cpu")
    updates = torch.as_tensor(values, dtype=table.dtype, device="cpu")
    return table.index_copy(0, rows, updates).numpy()


def as_quad_tuples(quadruples: Iterable) -> Iterable[tuple[int, int, int, int]]:
    if torch.is_tensor(quadruples):
        for row in quadruples.detach().cpu().numpy():
            yield tuple(map(int, row[:4]))
        return

    for quad in quadruples:
        if hasattr(quad, "sub") and hasattr(quad, "rel") and hasattr(quad, "obj") and hasattr(quad, "tim"):
            yield int(quad.sub), int(quad.rel), int(quad.obj), int(quad.tim)
        elif hasattr(quad, "src") and hasattr(quad, "rel") and hasattr(quad, "dst") and hasattr(quad, "tim"):
            yield int(quad.src), int(quad.rel), int(quad.dst), int(quad.tim)
        else:
            yield int(quad[0]), int(quad[1]), int(quad[2]), int(quad[3])


def infer_raw_num_rels(dataset: Any, add_inverse: bool) -> int:
    raw_num_rels = getattr(dataset, "raw_num_rels", None)
    if raw_num_rels is not None:
        return int(raw_num_rels)
    num_rels = int(getattr(dataset, "num_rels"))
    return num_rels // 2 if add_inverse else num_rels


class FilterAnswerBuilder:
    """Build filtered-ranking ground-truth answer sets from TKG splits."""

    @staticmethod
    def from_quads(
        *quad_sources,
        include_relations: bool = True,
        raw_num_rels: int | None = None,
        add_inverse: bool = False,
    ) -> tuple[dict[tuple[int, int, int], set[int]], dict[tuple[int, int, int], set[int]]]:
        ent_answers: dict[tuple[int, int, int], set[int]] = defaultdict(set)
        rel_answers: dict[tuple[int, int, int], set[int]] = defaultdict(set)

        for quadruples in quad_sources:
            for s, r, o, t in as_quad_tuples(quadruples):
                ent_answers[(s, r, t)].add(o)
                if include_relations:
                    rel_answers[(s, o, t)].add(r)
                if add_inverse:
                    if raw_num_rels is None:
                        raise ValueError("raw_num_rels is required when add_inverse=True")
                    inv_r = int(r) + int(raw_num_rels)
                    ent_answers[(o, inv_r, t)].add(s)
                    if include_relations:
                        rel_answers[(o, s, t)].add(inv_r)

        return ent_answers, rel_answers

    @classmethod
    def from_datasets(cls, *datasets, add_inverse: bool = True):
        ent_answers: dict[tuple[int, int, int], set[int]] = defaultdict(set)
        rel_answers: dict[tuple[int, int, int], set[int]] = defaultdict(set)

        for dataset in datasets:
            raw_num_rels = infer_raw_num_rels(dataset, add_inverse=add_inverse)
            graph_or_ds = getattr(dataset, "graph", dataset)
            quadruples = graph_or_ds.quadruples if hasattr(graph_or_ds, "quadruples") else dataset
            quad_list = list(as_quad_tuples(quadruples))
            already_has_inverse = add_inverse and any(r >= raw_num_rels for _, r, _, _ in quad_list)

            for s, r, o, t in quad_list:
                ent_answers[(s, r, t)].add(o)
                rel_answers[(s, o, t)].add(r)
                if add_inverse and (not already_has_inverse) and r < raw_num_rels:
                    inv_r = r + raw_num_rels
                    ent_answers[(o, inv_r, t)].add(s)
                    rel_answers[(o, s, t)].add(inv_r)

        return ent_answers, rel_answers


def build_filter_answers_from_quads(*quad_sources, raw_num_rels: int | None = None, add_inverse: bool = False,
                                    include_relations: bool = True):
    return FilterAnswerBuilder.from_quads(
        *quad_sources, raw_num_rels=raw_num_rels, add_inverse=add_inverse, include_relations=include_relations
    )


def build_filter_answers_from_datasets(*datasets, add_inverse: bool = True):
    return FilterAnswerBuilder.from_datasets(*datasets, add_inverse=add_inverse)


def compute_raw_ranks(scores: torch.Tensor, targets: torch.Tensor, *, chunk_size: int = 256) -> torch.Tensor:
    """Exact chunked O(Q * N) rank computation matching stable descending sort tie-breaking with O(chunk_size * N) peak memory."""
    n_q = scores.size(0)
    if n_q == 0:
        return scores.new_empty(0, dtype=torch.float32)
    targets = targets.to(device=scores.device, dtype=torch.long)
    col_ids = torch.arange(scores.size(1), device=scores.device).unsqueeze(0)
    rank_chunks = []
    for st in range(0, n_q, chunk_size):
        ed = min(st + chunk_size, n_q)
        sc_c = scores[st:ed]
        tg_c = targets[st:ed].unsqueeze(1)
        ts_c = sc_c.gather(1, tg_c)
        rk_c = ((sc_c > ts_c) | ((sc_c == ts_c) & (col_ids < tg_c))).sum(dim=1) + 1
        rank_chunks.append(rk_c.float())
    return torch.cat(rank_chunks) if len(rank_chunks) > 1 else rank_chunks[0]


def mask_filtered_scores(
    scores: torch.Tensor,
    targets: torch.Tensor,
    filter_answers: list[set[int]] | None = None,
    strict: bool = True,
) -> torch.Tensor:
    if filter_answers is None:
        return scores

    num_candidates = scores.size(1)

    rows: list[int] = []
    cols: list[int] = []
    for i, answers in enumerate(filter_answers):
        if not answers:
            continue
        for ans in answers:
            ans = int(ans)
            if 0 <= ans < num_candidates:
                rows.append(i)
                cols.append(ans)
            elif strict:
                raise ValueError(
                    f"Filter answer id {ans} out of range [0, {num_candidates}) at sample {i}."
                )

    if rows:
        row_t = torch.tensor(rows, device=scores.device, dtype=torch.long)
        col_t = torch.tensor(cols, device=scores.device, dtype=torch.long)
        masked = scores.flatten().index_fill(0, row_t * num_candidates + col_t, -torch.inf).view_as(scores)
        idx = targets.to(device=scores.device, dtype=torch.long)[:, None]
        return masked.scatter(1, idx, scores.gather(1, idx))

    return scores


def compute_filtered_ranks(
    scores: torch.Tensor,
    targets: torch.Tensor,
    filter_answers: list[set[int]] | None = None,
    strict: bool = True,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    n_q = scores.size(0)
    if n_q == 0:
        return scores.new_empty(0, dtype=torch.float32)
    if filter_answers is None:
        return compute_raw_ranks(scores, targets, chunk_size=chunk_size)
    targets = targets.to(device=scores.device, dtype=torch.long)
    rank_chunks = []
    for st in range(0, n_q, chunk_size):
        ed = min(st + chunk_size, n_q)
        flt_c = mask_filtered_scores(scores[st:ed], targets[st:ed], filter_answers[st:ed], strict=strict)
        rank_chunks.append(compute_raw_ranks(flt_c, targets[st:ed], chunk_size=chunk_size))
    return torch.cat(rank_chunks) if len(rank_chunks) > 1 else rank_chunks[0]


def compute_pair_ranks(
    pair_scores: torch.Tensor,
    q_to_pair: torch.Tensor,
    targets: torch.Tensor,
    filter_answers: list[set[int]] | None = None,
    strict: bool = True,
    *,
    chunk_size: int = 256,
    cpu_targets_list: Optional[list[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact `(ent_raw, ent_filter)` ranks directly from `[P, |V|]` pair scores without `[Q, |V|]` expansion."""
    n_q = targets.numel()
    if n_q == 0:
        empty = pair_scores.new_empty(0, dtype=torch.float32)
        return empty, empty
    num_candidates = pair_scores.size(1)
    targets = targets.to(device=pair_scores.device, dtype=torch.long)
    q_to_pair = q_to_pair.to(device=pair_scores.device, dtype=torch.long)

    m_rows: list[int] = []
    m_cols: list[int] = []
    row_t = None
    col_t = None
    if filter_answers is not None:
        for i, answers in enumerate(filter_answers):
            if not answers:
                continue
            for ans in answers:
                ans_i = int(ans)
                if cpu_targets_list is not None and ans_i == cpu_targets_list[i]:
                    continue
                if 0 <= ans_i < num_candidates:
                    m_rows.append(i)
                    m_cols.append(ans_i)
                elif strict:
                    raise ValueError(
                        f"Filter answer id {ans_i} out of range [0, {num_candidates}) at sample {i}."
                    )
        if m_rows:
            row_t = torch.tensor(m_rows, device=pair_scores.device, dtype=torch.long)
            col_t = torch.tensor(m_cols, device=pair_scores.device, dtype=torch.long)

    col_ids = torch.arange(num_candidates, device=pair_scores.device).unsqueeze(0)
    raw_chunks = []
    flt_chunks = []
    m_st = 0
    for st in range(0, n_q, chunk_size):
        ed = min(st + chunk_size, n_q)
        sc_c = pair_scores[q_to_pair[st:ed]]
        tg_c = targets[st:ed].unsqueeze(1)
        ts_c = sc_c.gather(1, tg_c)
        raw_rk = ((sc_c > ts_c) | ((sc_c == ts_c) & (col_ids < tg_c))).sum(dim=1) + 1
        raw_c = raw_rk.float()
        raw_chunks.append(raw_c)
        if filter_answers is None:
            flt_chunks.append(raw_c)
        else:
            m_ed = bisect.bisect_left(m_rows, ed, lo=m_st) if row_t is not None else 0
            if m_ed > m_st:
                flat_idx = (row_t[m_st:m_ed] - st) * num_candidates + col_t[m_st:m_ed]
                masked_c = sc_c.flatten().index_fill(0, flat_idx, -torch.inf).view_as(sc_c)
                if cpu_targets_list is None:
                    masked_c = masked_c.scatter(1, tg_c, ts_c)
                flt_rk = ((masked_c > ts_c) | ((masked_c == ts_c) & (col_ids < tg_c))).sum(dim=1) + 1
                flt_chunks.append(flt_rk.float())
            else:
                flt_chunks.append(raw_c)
            m_st = m_ed
    raw_out = torch.cat(raw_chunks) if len(raw_chunks) > 1 else raw_chunks[0]
    flt_out = torch.cat(flt_chunks) if len(flt_chunks) > 1 else flt_chunks[0]
    return raw_out, flt_out


def compute_mrr(ranks: torch.Tensor) -> float:
    if ranks.numel() == 0:
        return float("nan")
    return ranks.double().reciprocal().mean().item()


def compute_hits_at_k(ranks: torch.Tensor, k: int) -> float:
    if ranks.numel() == 0:
        return float("nan")
    return (ranks <= k).double().mean().item()


def compute_ranking_metrics(ranks: torch.Tensor, ks: tuple[int, ...] = (1, 3, 10)) -> dict[str, float]:
    n = ranks.numel()
    se = ranks.double().reciprocal().std().item() / n**0.5 if n > 1 else float("nan")
    metrics = {"count": n, "mrr": compute_mrr(ranks), "mrr_se": se}
    for k in ks:
        metrics[f"hits@{k}"] = compute_hits_at_k(ranks, k)
    return metrics


class RankingEvaluator:
    """OOP evaluator for raw and filtered entity/relation ranking on TKG snapshot batches."""

    def __init__(self, ks: tuple[int, ...] = (1, 3, 10), strict_filter: bool = True):
        self.ks = tuple(int(k) for k in ks)
        self.strict_filter = bool(strict_filter)

    @staticmethod
    def lookup_entity_answers(quads: torch.Tensor, ent_answers: dict) -> list[set[int]]:
        quads_list = as_quad_tuples(quads)
        return [ent_answers.get((s, r, t), set()) for s, r, _, t in quads_list]

    @staticmethod
    def lookup_relation_answers(quads: torch.Tensor, rel_answers: dict) -> list[set[int]]:
        quads_list = as_quad_tuples(quads)
        return [rel_answers.get((s, o, t), set()) for s, _, o, t in quads_list]

    def rank_batch(
        self,
        ent_score: Optional[torch.Tensor],
        rel_score: Optional[torch.Tensor],
        target_quads: torch.Tensor,
        ent_answers: Optional[dict] = None,
        rel_answers: Optional[dict] = None,
        *,
        pair_scores: Optional[torch.Tensor] = None,
        q_to_pair: Optional[torch.Tensor] = None,
        keep_on_device: bool = False,
        cpu_quads: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        ent_targets = target_quads[:, 2]
        rel_targets = target_quads[:, 1]
        lookup_quads = cpu_quads if cpu_quads is not None else target_quads
        if ent_answers is not None or (rel_score is not None and rel_answers is not None):
            lookup_quads = lookup_quads.detach().cpu()
        cpu_tgt_list = (
            lookup_quads[:, 2].tolist()
            if (not lookup_quads.is_cuda and ent_answers is not None)
            else None
        )

        ent_filter = (
            self.lookup_entity_answers(lookup_quads, ent_answers)
            if ent_answers is not None
            else None
        )
        rel_filter = (
            self.lookup_relation_answers(lookup_quads, rel_answers)
            if rel_score is not None and rel_answers is not None
            else None
        )

        if ent_score is None and pair_scores is not None and q_to_pair is not None:
            ent_raw, ent_flt = compute_pair_ranks(
                pair_scores, q_to_pair, ent_targets, ent_filter, strict=self.strict_filter,
                cpu_targets_list=cpu_tgt_list,
            )
        else:
            ent_raw = compute_raw_ranks(ent_score, ent_targets)
            ent_flt = (
                compute_filtered_ranks(ent_score, ent_targets, ent_filter, strict=self.strict_filter)
                if ent_filter is not None
                else ent_raw
            )

        out_fn = (lambda x: x.detach()) if keep_on_device else (lambda x: x.detach().cpu())
        ranks = {"ent_raw": out_fn(ent_raw), "ent_filter": out_fn(ent_flt)}
        if rel_score is None:
            return ranks
        rel_raw = compute_raw_ranks(rel_score, rel_targets)
        rel_flt = (
            compute_filtered_ranks(rel_score, rel_targets, rel_filter, strict=self.strict_filter)
            if rel_filter is not None
            else rel_raw
        )

        ranks.update(rel_raw=out_fn(rel_raw), rel_filter=out_fn(rel_flt))
        return ranks

    def collect_ranks(
        self,
        loader,
        forward_batch_fn: Callable,
        ent_answers: Optional[dict] = None,
        rel_answers: Optional[dict] = None,
        show_progress: bool = True,
    ) -> dict[str, torch.Tensor]:
        buffers: dict[str, list[torch.Tensor]] = {
            "ent_raw": [],
            "ent_filter": [],
        }
        iterator = (
            tqdm(loader, desc="Test Ranking", leave=False, file=sys.stdout)
            if show_progress
            else loader
        )
        with torch.no_grad():
            for batch in iterator:
                fwd_out = forward_batch_fn(batch)
                if len(fwd_out) == 4:
                    ent_score, rel_score, target_quads, aux = fwd_out
                else:
                    ent_score, rel_score, target_quads = fwd_out
                    aux = None
                pair_sc = aux.get("pair_ent_score") if isinstance(aux, dict) else None
                q2p = aux.get("q_to_pair") if isinstance(aux, dict) else None
                src_cpu_q = (
                    batch[2][0]
                    if (
                        isinstance(batch, (tuple, list))
                        and len(batch) >= 3
                        and batch[2]
                        and torch.is_tensor(batch[2][0])
                        and not batch[2][0].is_cuda
                        and batch[2][0].shape == target_quads.shape
                    )
                    else None
                )
                ranks = self.rank_batch(
                    ent_score=ent_score,
                    rel_score=rel_score,
                    target_quads=target_quads,
                    ent_answers=ent_answers,
                    rel_answers=rel_answers,
                    pair_scores=pair_sc,
                    q_to_pair=q2p,
                    keep_on_device=True,
                    cpu_quads=src_cpu_q,
                )
                if not buffers["ent_raw"] and "rel_raw" in ranks:
                    buffers.update(rel_raw=[], rel_filter=[])
                if buffers.keys() != ranks.keys():
                    raise ValueError("Prediction tasks changed between batches")
                for key in buffers:
                    buffers[key].append(ranks[key])

        return {key: torch.cat(values).cpu() if values else torch.empty(0) for key, values in buffers.items()}

    def summarize_ranks(self, ranks: dict[str, torch.Tensor]) -> dict[str, dict[str, dict[str, float]]]:
        tasks = {"entity": "ent"}
        if "rel_raw" in ranks:
            tasks["relation"] = "rel"
        return {task: {mode: compute_ranking_metrics(ranks[f"{prefix}_{mode}"], self.ks)
                       for mode in ("raw", "filter")} for task, prefix in tasks.items()}


class SnapshotCoverage:
    """Verify snapshot identities, chronological histories and evaluation coverage."""

    def __init__(self, dataset, split):
        ds = self.ds = dataset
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
        # The loader reuses the graph's quadruple view. Compare against snapshot
        # edges independently so a stale or misordered target cannot match itself.
        snapshot = graph.get_snapshot(self.index[t])
        src_q = batch[2][0] if (len(batch) >= 3 and batch[2] and torch.is_tensor(batch[2][0])) else None
        rows = src_q if (src_q is not None and not src_q.is_cuda and q.shape == src_q.shape) else q.cpu()
        if src_q is not None and rows is src_q and q.is_cuda:
            # Verify on-device without D2H sync if `q` came from `_quads_device_cache` of `src_q`:
            cached_q = getattr(trainer, "_quads_device_cache", {}).get(id(src_q))
            if not (cached_q is not None and cached_q[0] is src_q and cached_q[1] == src_q._version and cached_q[2] is q):
                rows = q.cpu()
        snap_ei = snapshot.edge_index if not snapshot.edge_index.is_cuda else snapshot.edge_index.cpu()
        snap_ea = snapshot.edge_attr if not snapshot.edge_attr.is_cuda else snapshot.edge_attr.cpu()
        if (rows.shape != (self.expected[t], 4)
                or not torch.equal(rows[:, 0], snap_ei[0])
                or not torch.equal(rows[:, 1], snap_ea)
                or not torch.equal(rows[:, 2], snap_ei[1])
                or not torch.equal(rows[:, 3], rows.new_full((len(rows),), t))):
            raise ValueError(f"Snapshot mismatch at {t}")
        histories = [(local, lt)]
        if len(batch) == 8:
            histories.append((glob, gt))
        for graphs, times in histories:
            if graphs is None or times is None or len(graphs) != len(times):
                raise ValueError(f"Missing history timestamps at {t}")
            for g, stamp in zip(graphs, times):
                stamp = int(stamp)
                if stamp >= t:
                    raise ValueError(f"Non-causal history {stamp} at {t}")
                ref = graph.get_snapshot(self.index[stamp])
                if g is not ref:
                    if not (
                        (g.edge_index is ref.edge_index or torch.equal(g.edge_index.cpu(), ref.edge_index.cpu()))
                        and (g.edge_attr is ref.edge_attr or torch.equal(g.edge_attr.cpu(), ref.edge_attr.cpu()))
                    ):
                        raise ValueError(f"History mismatch at {stamp}")
        self.seen.add(t)
        self.n = self.n + len(q)
        return t, int(min(gt or lt or [t]))

    def report(self, n_eval, batches_eval, *, verbose: bool = False):
        n, b = sum(self.expected.values()), len(self.expected)
        full = n == self.n == n_eval and b == len(self.seen) == batches_eval and n > 0
        split = self.ds.mode
        info = dict(split=split, expected=n, seen=self.n, evaluated=n_eval, skipped=n-n_eval,
                    batches_expected=b, batches_seen=len(self.seen), batches_evaluated=batches_eval,
                    batches_skipped=b-batches_eval, full=full)
        if verbose:
            split_name = "Validation" if split == "valid" else "Test" if split == "test" else "Train"
            label = f"Full {split_name} Split" if full else f"Partial {split_name} Evaluation"
            print(
                f"{label} | expected/seen/evaluated/skipped | queries {n}/{self.n}/{n_eval}/{n-n_eval}"
                f" | batches {b}/{len(self.seen)}/{batches_eval}/{b-batches_eval} | history < t verified"
            )
        return info


class HistoricalRegimeEvaluator:
    """Evaluate entity prediction broken down by causal historical regimes (< t).

    Regimes (mutually exclusive, ordered from pure extraction to pure induction):
      1. `repeat_in_window`  : exact `(s, r, o)` occurred inside `[window_start, t)`
      2. `repeat_out_window` : exact `(s, r, o)` occurred strictly `< window_start`
      3. `cross_relation`    : `(s, r, o)` never occurred `< t`, but `(s, r', o)` occurred `< t`
      4. `new_tail`          : `(s, r)` occurred `< t`, and `(s, o)` never interacted `< t`
      5. `unseen_pair`       : neither `(s, r)` nor `(s, o)` ever occurred `< t`
                               (sub-tagged into `seen_subject` vs `unseen_subject`)
    """

    REGIME_ORDER = (
        "repeat_in_window",
        "repeat_out_window",
        "cross_relation",
        "new_tail",
        "unseen_pair",
    )

    def __init__(self, dataset: Any, ks: tuple[int, ...] = (1, 3, 10)):
        self.dataset = dataset
        self.ks = tuple(int(k) for k in ks)
        self._index = self._build_causal_index(dataset)

    @staticmethod
    def _build_causal_index(dataset: Any) -> dict[str, Any]:
        raw_r = int(dataset.raw_num_rels)
        all_quads = (
            list(getattr(dataset, "train_quads", []))
            + list(getattr(dataset, "valid_quads", []))
            + list(getattr(dataset, "test_quads", []))
        )
        sro_times: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        so_first: dict[tuple[int, int], int] = {}
        sr_first: dict[tuple[int, int], int] = {}
        ro_first: dict[tuple[int, int], int] = {}
        ent_first: dict[int, int] = {}

        for q in all_quads:
            s, r, o, t = q.as_tuple() if hasattr(q, "as_tuple") else tuple(q)
            s, r, o, t = int(s), int(r), int(o), int(t)
            for a, rel, b in ((s, r, o), (o, r + raw_r, s)):
                sro_times[(a, rel, b)].append(t)
                so_first[(a, b)] = min(so_first.get((a, b), t), t)
                sr_first[(a, rel)] = min(sr_first.get((a, rel), t), t)
                ro_first[(rel, b)] = min(ro_first.get((rel, b), t), t)
            for e in (s, o):
                ent_first[e] = min(ent_first.get(e, t), t)

        for ts in sro_times.values():
            ts.sort()

        return {
            "sro_times": sro_times,
            "so_first": so_first,
            "sr_first": sr_first,
            "ro_first": ro_first,
            "ent_first": ent_first,
        }

    @staticmethod
    def _has_event_in(times: list[int], lo: int, hi: int) -> bool:
        return bisect.bisect_left(times, hi) > bisect.bisect_left(times, lo)

    def classify_query(self, s: int, r: int, o: int, t: int, window_start: int) -> dict[str, Any]:
        idx = self._index
        times_sro = idx["sro_times"].get((s, r, o), [])
        inf = 10**15

        if times_sro and self._has_event_in(times_sro, window_start, t):
            regime = "repeat_in_window"
        elif times_sro and times_sro[0] < t:
            regime = "repeat_out_window"
        elif idx["so_first"].get((s, o), inf) < t:
            regime = "cross_relation"
        elif idx["sr_first"].get((s, r), inf) < t:
            regime = "new_tail"
        else:
            regime = "unseen_pair"

        return {
            "regime": regime,
            "is_repeat": regime in {"repeat_in_window", "repeat_out_window"},
            "subject_seen": idx["ent_first"].get(s, inf) < t,
            "object_seen": idx["ent_first"].get(o, inf) < t,
            "object_in_rel_range": idx["ro_first"].get((r, o), inf) < t,
        }

    def collect_ranks(self, trainer, loader, evaluator, ent_answers, rel_answers, show_progress=True,
                      *, forward_batch_fn=None):
        """Keep the exact query order and history boundary of each ranked snapshot."""
        coverage = SnapshotCoverage(self.dataset, "test")
        snapshots = []
        forward_batch = trainer._forward_batch if forward_batch_fn is None else forward_batch_fn

        def forward(batch):
            t, start = coverage.check(trainer, batch)
            if forward_batch_fn is None:
                ent, rel, quads = trainer._forward_batch(batch, return_pair_only=True)
                aux = trainer._last_auxiliary
                if hasattr(trainer, "_clear_step_auxiliary"):
                    trainer._clear_step_auxiliary()
            else:
                fwd_res = forward_batch(batch)
                if len(fwd_res) == 4:
                    ent, rel, quads, aux = fwd_res
                else:
                    ent, rel, quads = fwd_res
                    aux = trainer._last_auxiliary
            src_q = batch[2][0]
            cached_q = getattr(trainer, "_quads_device_cache", {}).get(id(src_q))
            if (
                not src_q.is_cuda
                and cached_q is not None
                and cached_q[0] is src_q
                and cached_q[1] == src_q._version
                and cached_q[2] is quads
            ):
                rows = src_q
            else:
                rows = quads.detach().cpu()
                if not torch.equal(rows, src_q.cpu()):
                    raise ValueError(f"Forward changed query order at {t}")
            snapshots.append((rows, start))
            return ent, rel, quads, aux

        ranks = evaluator.collect_ranks(
            loader=loader, forward_batch_fn=forward, ent_answers=ent_answers,
            rel_answers=rel_answers, show_progress=show_progress,
        )
        counts = coverage.report(ranks["ent_filter"].numel(), len(snapshots))
        if counts["evaluated"] != counts["seen"]:
            raise ValueError("Filtered ranks and observed queries have different lengths")
        return ranks, snapshots, counts

    def summarize_filtered(self, filtered_ranks, snapshots, coverage):
        """Classify the rows used for entity filtering, without a second model pass."""
        records = []
        chunks = filtered_ranks.split([len(rows) for rows, _ in snapshots])
        for (rows, start), ranks in zip(snapshots, chunks, strict=True):
            for (s, r, o, t), rank in zip(rows.tolist(), ranks.tolist(), strict=True):
                info = self.classify_query(s, r, o, t, start)
                records.append(dict(info, rank=float(rank), relation_id=r, s=s, o=o, t=t, window_start=start))
        return dict(self._summarize_records(records), coverage=coverage)

    @torch.no_grad()
    def evaluate(
        self,
        trainer: Any,
        loader: Any,
        ent_answers: Optional[dict] = None,
        show_progress: bool = False,
    ) -> dict[str, Any]:
        """Standalone evaluation. Use Trainer.test with regime_dataset for both reports."""
        modes = [(m, m.training) for m in trainer.model.modules()]
        try:
            trainer.model.eval()
            ranks, snapshots, coverage = self.collect_ranks(
                trainer, loader, RankingEvaluator(self.ks), ent_answers, None, show_progress
            )
            return self.summarize_filtered(ranks["ent_filter"], snapshots, coverage)
        finally:
            for module, mode in modes:
                module.training = mode

    def _metrics_for_subset(self, subset: list[dict[str, Any]], total: int) -> dict[str, float]:
        ranks = torch.tensor([row["rank"] for row in subset], dtype=torch.float64, device="cpu")
        return dict(compute_ranking_metrics(ranks, self.ks), share=len(subset) / total if total else float("nan"))

    def _summarize_records(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(records)
        by_regime: dict[str, dict[str, float]] = {}
        for reg in self.REGIME_ORDER:
            subset = [r for r in records if r["regime"] == reg]
            by_regime[reg] = self._metrics_for_subset(subset, total)

        repeats = [r for r in records if r["is_repeat"]]
        inductive = [r for r in records if not r["is_repeat"]]
        unseen_subj = [r for r in records if r["regime"] == "unseen_pair" and not r["subject_seen"]]
        unseen_seen_subj = [r for r in records if r["regime"] == "unseen_pair" and r["subject_seen"]]

        macro_groups = {
            "all": self._metrics_for_subset(records, total),
            "repeat_all": self._metrics_for_subset(repeats, total),
            "inductive_all (non-repeat)": self._metrics_for_subset(inductive, total),
            "unseen_pair (seen_subject)": self._metrics_for_subset(unseen_seen_subj, total),
            "unseen_pair (cold_subject)": self._metrics_for_subset(unseen_subj, total),
        }

        present = [m for m in by_regime.values() if m["count"]]
        n = len(present)
        macro_mrr = sum(m["mrr"] for m in present) / n if n else float("nan")
        macro_se = sum(m["mrr_se"] ** 2 for m in present)**0.5 / n if n else float("nan")
        return {
            "by_regime": by_regime,
            "groups": macro_groups,
            "records": records,
            "macro_mrr": macro_mrr,
            "macro_mrr_se": macro_se,
            "nonempty_regimes": n,
        }

    @staticmethod
    def format_report(report: dict[str, Any]) -> str:
        lines = []
        coverage = report.get("coverage")
        if coverage:
            label = "Full Test Split" if coverage["full"] else "Partial Test Evaluation"
            lines.append(
                f"{label} | expected/seen/evaluated/skipped | "
                f"queries {coverage['expected']}/{coverage['seen']}/{coverage['evaluated']}/{coverage['skipped']} | "
                f"batches {coverage['batches_expected']}/{coverage['batches_seen']}/"
                f"{coverage['batches_evaluated']}/{coverage['batches_skipped']}"
            )
        header = (f"{'Regime / Group':<29} | {'Count':>7} | {'Share':>7} | {'MRR':>8} | "
                  f"{'MRR SE':>8} | {'H@1':>8} | {'H@3':>8} | {'H@10':>8}")
        lines.append(header)
        for groups in (report["by_regime"], report["groups"]):
            lines.append("-" * len(header))
            for name, m in groups.items():
                flag = "*" if 0 < m["count"] < 50 else ""
                values = " | ".join(f"{m.get(k, float('nan')):8.6f}"
                                    for k in ("mrr", "mrr_se", "hits@1", "hits@3", "hits@10"))
                lines.append(f"{name:<29} | {m['count']:7d} | {m['share']*100:6.2f}% | {values} {flag}".rstrip())
        lines.append(f"Macro-MRR {report['macro_mrr']:.6f} | SE {report['macro_mrr_se']:.6f} | "
                     f"{report['nonempty_regimes']} nonempty regimes | query-level SE | * n < 50")
        return "\n".join(lines)
