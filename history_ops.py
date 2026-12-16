from __future__ import annotations

from collections import OrderedDict
import weakref
import torch


EVIDENCE_TYPES = (
    "lặp sau 1",
    "lặp 2-4",
    "lặp 5-16",
    "lặp 17-64",
    "lặp >64",
    "chéo relation",
    "mới",
)
NUM_EVIDENCE = len(EVIDENCE_TYPES)
DEFAULT_LAG_BOUNDARIES = (1, 4, 16, 64)


class SnapshotEventCache:
    """Device-aware LRU cache for snapshot and window edge tensors."""

    def __init__(self, max_snapshots: int = 4096):
        self.max_snapshots = max(1, int(max_snapshots))
        self._snapshot_events: OrderedDict = OrderedDict()
        self._last_window: dict = {"key": None, "refs": None, "value": None, "graphs": None}

    def clear(self) -> None:
        self._snapshot_events.clear()
        self._last_window = {"key": None, "refs": None, "value": None, "graphs": None}

    def get_snapshot_events(self, snapshot, device) -> torch.Tensor:
        attrs = snapshot.edge_attr
        key = (id(attrs), str(device))
        hit = self._snapshot_events.get(key)
        if hit is not None and hit[0]() is attrs and hit[1] == attrs._version:
            self._snapshot_events.move_to_end(key)
            return hit[2]

        with torch.inference_mode(False):
            rel = attrs.reshape(-1)
            ev = (
                torch.stack((snapshot.edge_index[0], rel, snapshot.edge_index[1]))
                .to(device=device, dtype=torch.long)
                .clone()
            )

        if not torch.is_inference(attrs):
            self._snapshot_events[key] = (weakref.ref(attrs), attrs._version, ev)
            while len(self._snapshot_events) > self.max_snapshots:
                self._snapshot_events.popitem(last=False)
        return ev

    def collect_window_events(self, history_graphs, device):
        """Flatten all edges in `history_graphs` into `(src, rel, dst, tau)` with `tau in 0..T-1`."""
        graphs = list(history_graphs)
        key = (tuple((id(g.edge_attr), g.edge_attr._version) for g in graphs), str(device))
        refs = [id(g.edge_attr) for g in graphs]
        if self._last_window["key"] == key and self._last_window["refs"] == refs:
            return self._last_window["value"]

        parts, taus = [], []
        for tau, g in enumerate(graphs):
            if g.edge_attr.numel() == 0:
                continue
            ev = self.get_snapshot_events(g, device)
            parts.append(ev)
            taus.append(torch.full((ev.size(1),), tau, dtype=torch.long, device=ev.device))

        value = None
        if parts:
            src, rel, dst = torch.cat(parts, dim=1)
            value = (src, rel, dst, torch.cat(taus))

        self._last_window = {"key": key, "refs": refs, "value": value, "graphs": graphs}
        return value


_DEFAULT_EVENT_CACHE = SnapshotEventCache()


def snapshot_events(snapshot, device) -> torch.Tensor:
    return _DEFAULT_EVENT_CACHE.get_snapshot_events(snapshot, device)


def collect_window_events(history_graphs, device):
    return _DEFAULT_EVENT_CACHE.collect_window_events(history_graphs, device)


def clear_event_cache() -> None:
    _DEFAULT_EVENT_CACHE.clear()


def expand_ranges(sorted_prefix: torch.Tensor, query_prefix: torch.Tensor):
    """For each query `u`, enumerate every index `i` where `sorted_prefix[i] == query_prefix[u]`."""
    sorted_prefix = sorted_prefix.contiguous()
    query_prefix = query_prefix.contiguous()
    starts = torch.searchsorted(sorted_prefix, query_prefix)
    lengths = torch.searchsorted(sorted_prefix, query_prefix, right=True) - starts
    row = torch.repeat_interleave(
        torch.arange(query_prefix.numel(), device=query_prefix.device), lengths
    )
    offset = torch.arange(row.numel(), device=row.device) - (lengths.cumsum(0) - lengths)[row]
    return row, starts[row] + offset


def timestamp_int(value) -> int:
    """Convert scalar tensor/number timestamp to exact Python int without float64 precision loss."""
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError("Expected a single scalar timestamp per batch.")
        value = value.item()
    result = int(value)
    if result != value:
        raise ValueError(f"Timestamp must be an integer, got {value!r}.")
    return result


def cutoff_time(t, span: int) -> int:
    """Clamp lookup cutoff to `[0, span]` while keeping real `t` untouched for lag computation."""
    return max(0, min(timestamp_int(t), span))


def expand_before(combo: torch.Tensor, keys: torch.Tensor, t, span: int):
    """Like `expand_ranges`, restricted to entries with timestamp strictly `< t`."""
    combo = combo.contiguous()
    base = (keys * span).contiguous()
    starts = torch.searchsorted(combo, base)
    ends = torch.searchsorted(combo, (base + cutoff_time(t, span)).contiguous())
    lengths = ends - starts
    row = torch.repeat_interleave(torch.arange(keys.numel(), device=keys.device), lengths)
    offset = torch.arange(row.numel(), device=row.device) - (lengths.cumsum(0) - lengths)[row]
    return row, starts[row] + offset


def mlp_blocks(mlp: torch.nn.Sequential, blocks: list):
    """Evaluate `mlp(cat(blocks))` block-by-block without materializing the concatenated tensor."""
    first, out, col = mlp[0], None, 0
    for block in blocks:
        if isinstance(block, tuple):
            table, idx = block
            width = table.size(1)
            part = (table @ first.weight[:, col : col + width].T)[idx]
        else:
            width = block.size(1)
            part = block @ first.weight[:, col : col + width].T
        out = part if out is None else out + part
        col += width
    hidden = out + first.bias
    for layer in list(mlp)[1:]:
        hidden = layer(hidden)
    return hidden


class CausalEvidenceClassifier:
    """Causally classify historical events `(s, r, o, t)` into 7 evidence categories using only `< t`."""

    def __init__(self, lag_boundaries: tuple[int, ...] = DEFAULT_LAG_BOUNDARIES):
        self.lag_boundaries = tuple(int(x) for x in lag_boundaries)
        self.num_types = len(self.lag_boundaries) + 3

    def classify_events(
        self,
        s: torch.Tensor,
        r: torch.Tensor,
        o: torch.Tensor,
        t: torch.Tensor,
        num_entities: int,
        num_rels: int,
        step: float,
    ):
        n_ent, n_rel = int(num_entities), int(num_rels)
        span = int(t.max()) + 2
        key3 = (s * n_rel + r) * n_ent + o
        combo = torch.unique(key3 * span + t)
        key3, t = combo // span, combo % span
        s, r, o = key3 // (n_rel * n_ent), (key3 // n_ent) % n_rel, key3 % n_ent

        same = torch.zeros_like(key3, dtype=torch.bool)
        same[1:] = key3[1:] == key3[:-1]
        prev_t = torch.zeros_like(t)
        prev_t[1:] = t[:-1]
        lag = ((t - prev_t).double() / float(step)).round().clamp_min(1)
        boundaries = torch.tensor(self.lag_boundaries, dtype=lag.dtype, device=lag.device)
        kind = torch.bucketize(lag, boundaries, right=False)

        cross_id = len(self.lag_boundaries) + 1
        novel_id = len(self.lag_boundaries) + 2

        key2, inv2 = torch.unique(s * n_ent + o, return_inverse=True)
        first_ab = torch.full(
            (key2.numel(),), torch.iinfo(torch.long).max, dtype=torch.long, device=t.device
        ).scatter_reduce(0, inv2, t, reduce="amin", include_self=True)
        cross = first_ab[inv2] < t
        kind = torch.where(
            same,
            kind,
            torch.where(cross, torch.full_like(kind, cross_id), torch.full_like(kind, novel_id)),
        )
        return s, r, o, t, kind

    def build_tables(
        self,
        s: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        kind: torch.Tensor,
        num_rels: int,
        times_sorted: torch.Tensor,
    ):
        n_rel = int(num_rels)
        times_sorted = times_sorted.contiguous()
        tidx = torch.searchsorted(times_sorted, t.contiguous())
        hist_table = torch.zeros(times_sorted.numel(), n_rel, self.num_types)
        hist_table.index_put_((tidx, r, kind), torch.ones(kind.numel()), accumulate=True)

        span = int(t.max()) + 2
        pair_combo, order = torch.sort((s * n_rel + r) * span + t)
        onehot = torch.zeros(kind.numel(), self.num_types)
        onehot[torch.arange(kind.numel()), kind[order]] = 1.0
        cum = torch.cat((torch.zeros(1, self.num_types), onehot.cumsum(0)))
        return hist_table, (pair_combo, cum, span)


_DEFAULT_CLASSIFIER = CausalEvidenceClassifier()


def evidence_types(s, r, o, t, num_entities, num_rels, step):
    return _DEFAULT_CLASSIFIER.classify_events(s, r, o, t, num_entities, num_rels, step)


def evidence_tables(s, r, t, kind, num_rels, times_sorted):
    return _DEFAULT_CLASSIFIER.build_tables(s, r, t, kind, num_rels, times_sorted)


class WindowDiffusionIndex:
    """LRU-cached K-step historical index for O(|E_K|) 1-hop & Relation-Temporal Target Basis (ZERO 2-hop walks)."""

    def __init__(self, max_entries: int = 2048):
        self.max_entries = max(1, int(max_entries))
        self._win_cache: OrderedDict = OrderedDict()
        self._query_cache: OrderedDict = OrderedDict()

    def clear(self) -> None:
        self._win_cache.clear()
        self._query_cache.clear()

    @staticmethod
    def _topk_per_group(
        group_ids: torch.Tensor,
        scores: torch.Tensor,
        num_groups: int,
        k: int,
        *payloads: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        if group_ids.numel() == 0:
            return (group_ids, scores, *payloads)
        o1 = torch.argsort(scores, descending=True)
        o2 = torch.argsort(group_ids[o1], stable=True)
        perm = o1[o2]
        g = group_ids[perm].contiguous()
        cnt = torch.bincount(g, minlength=num_groups)
        rank = torch.arange(g.numel(), device=g.device) - (cnt.cumsum(0) - cnt)[g]
        keep = rank < k
        return (
            g[keep].contiguous(),
            scores[perm][keep],
            *(p[perm][keep] for p in payloads),
        )

    @torch.no_grad()
    def get_window(
        self,
        snapshots: list,
        num_entities: int,
        num_rels: int,
        window: int,
        max_lag: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        use_role: bool = True,
        use_basis: bool = True,
        use_local: bool = True,
    ) -> dict | None:
        cacheable = (
            not torch.is_inference_mode_enabled()
            and all(not torch.is_inference(g.edge_attr) for g in snapshots)
        )
        hist_sig = tuple((id(g.edge_attr), g.edge_attr._version) for g in snapshots)
        sig = (
            hist_sig,
            str(device),
            dtype,
            num_entities,
            num_rels,
            window,
            max_lag,
            use_role or use_basis,
            use_local,
        )
        if cacheable:
            hit = self._win_cache.get(sig)
            if hit is not None and all(r() is g.edge_attr for r, g in zip(hit[0], snapshots)):
                self._win_cache.move_to_end(sig)
                return hit[1]

        events = collect_window_events(snapshots, device)
        if events is None:
            return None

        src, rel, dst, tau = events
        inv_win = 1.0 / float(max(window, 1))
        edge_pos = (tau.to(dtype) + 1.0) * inv_win
        lag_step = (window - 1 - tau).clamp(min=0, max=max_lag - 1)

        # 1. Exact O(|E_K|) sorted 1-hop source index + unique (s, r, o) table for novel check
        src_order = src_sorted = None
        if use_local:
            src_order = torch.argsort(src)
            src_sorted = src[src_order].contiguous()

        srd_key = (
            torch.unique((src * num_rels + rel) * num_entities + dst)
            if src.numel() > 0
            else torch.empty(0, device=device, dtype=torch.long)
        )

        # 2. Relation-Temporal Target Basis Index: unique (r, o) active targets in K=16 window (O(|E_K|), ZERO 2-hop!)
        role_topo = None
        if (use_role or use_basis) and rel.numel() > 0:
            rd_key, rd_inv = torch.unique(rel * num_entities + dst, return_inverse=True)
            n_u = rd_key.numel()
            rd_cnt = torch.bincount(rd_inv, minlength=n_u).to(dtype)
            rd_rec = edge_pos.new_zeros(n_u).scatter_reduce(
                0, rd_inv, edge_pos, reduce="amax", include_self=False
            )
            rd_lag = torch.full((n_u,), max_lag - 1, device=device, dtype=torch.long).scatter_reduce(
                0, rd_inv, lag_step, reduce="amin", include_self=True
            )
            u_rel, u_dst = rd_key // num_entities, rd_key % num_entities
            top_rel, _, top_dst, top_idx, top_rec, top_lag = self._topk_per_group(
                u_rel,
                rd_rec + 0.1 * rd_cnt.log1p(),
                num_rels,
                16,
                u_dst,
                torch.arange(n_u, device=device),
                rd_rec,
                rd_lag,
            )
            role_topo = (n_u, rd_inv, top_rel, top_dst, top_idx, top_rec, top_lag)

        topo = {
            "hist_sig": hist_sig,
            "events": events,
            "has_any_rel": bool(rel.numel() > 0),
            "lag_step": lag_step,
            "srd_key": srd_key,
            "src_order": src_order,
            "src_sorted": src_sorted,
            "role_topo": role_topo,
        }
        if cacheable:
            self._win_cache[sig] = (tuple(weakref.ref(g.edge_attr) for g in snapshots), topo)
            while len(self._win_cache) > self.max_entries:
                self._win_cache.popitem(last=False)
        return topo

    @torch.no_grad()
    def match_queries(
        self,
        win_topo: dict,
        pair_queries: torch.Tensor,
        window: int,
        max_lag: int,
        max_facets: int,
        cross_facets: int,
        basis_facets: int,
        role_facets: int,
        num_entities: int,
        num_rels: int,
        dtype: torch.dtype,
        *,
        use_cross: bool = True,
        use_basis: bool = True,
        use_role: bool = True,
    ) -> dict:
        q_subject, q_relation = pair_queries[:, 0], pair_queries[:, 1]
        num_pairs = pair_queries.size(0)
        device = pair_queries.device
        cacheable = not torch.is_inference_mode_enabled() and not torch.is_inference(pair_queries)
        q_sig = None
        if cacheable and num_pairs > 0:
            q_sig = (
                win_topo["hist_sig"],
                id(pair_queries),
                pair_queries._version,
                str(device),
                dtype,
                window,
                max_lag,
                max_facets,
                cross_facets,
                basis_facets,
                role_facets,
                use_cross,
                use_basis,
                use_role,
            )
            hit = self._query_cache.get(q_sig)
            if hit is not None and hit[0]() is pair_queries:
                self._query_cache.move_to_end(q_sig)
                return hit[1]

        _, rel, dst, tau = win_topo["events"]
        lag_step = win_topo["lag_step"]
        inv_win = 1.0 / float(max(window, 1))
        empty_l = torch.empty(0, device=device, dtype=torch.long)
        empty_f = torch.empty(0, device=device, dtype=dtype)
        row_s = dst_s = te_s = rq_s = lag_s = empty_l
        row_c = dst_c = te_c = rq_c = re_c = lag_c = empty_l
        pos_s = pos_c = empty_f

        # 1. O(|E_q|) Direct 1-Hop Same-Relation & Cross-Relation Events
        src_order, src_sorted = win_topo["src_order"], win_topo["src_sorted"]
        if src_order is not None and src_sorted is not None and num_pairs > 0:
            row, pos = expand_ranges(src_sorted, q_subject)
            if row.numel() > 0:
                ev = src_order[pos]
                rq, re, te, de, le = q_relation[row], rel[ev], tau[ev], dst[ev], lag_step[ev]
                same = re == rq
                if same.any():
                    row_s, dst_s, te_s, rq_s, lag_s = row[same], de[same], te[same], rq[same], le[same]
                    pos_s = (te_s.to(dtype) + 1.0) * inv_win
                if use_cross and (~same).any():
                    cm = ~same
                    row_c, rq_c, re_c, te_c, dst_c, lag_c = row[cm], rq[cm], re[cm], te[cm], de[cm], le[cm]
                    pos_c = (te_c.to(dtype) + 1.0) * inv_win

        has_same = torch.zeros(num_pairs, device=device, dtype=torch.bool)
        has_local = torch.zeros(num_pairs, device=device, dtype=torch.bool)
        if row_s.numel() > 0:
            has_same[row_s] = True
            has_local[row_s] = True
        if row_c.numel() > 0:
            has_local[row_c] = True
            cm_f = ~has_same[row_c]
            row_cf, dst_cf, te_cf, rq_cf, re_cf, lag_cf, pos_cf = (
                row_c[cm_f], dst_c[cm_f], te_c[cm_f], rq_c[cm_f], re_c[cm_f], lag_c[cm_f], pos_c[cm_f]
            )
        else:
            row_cf = dst_cf = te_cf = rq_cf = re_cf = lag_cf = empty_l
            pos_cf = empty_f

        # 2. O(P * B_basis) Relation-Temporal Novel Target Basis (replaces 2-3 hop completely!)
        # Only allocated for non-repeat pairs (~has_same), keeping repeat pairs fast & crisp!
        role_topo = win_topo["role_topo"]
        srd_key = win_topo["srd_key"]
        row_b = dst_b = rd_idx_b = lag_b = empty_l
        pos_b = empty_f
        row_r = dst_r = rd_idx_r = lag_r = empty_l
        pos_r = empty_f

        if role_topo is not None and num_pairs > 0:
            _, _, top_rel, top_dst, top_idx, top_rec, top_lag = role_topo
            if top_rel.numel() > 0:
                cnt_r = torch.bincount(top_rel, minlength=num_rels)
                rk_r = torch.arange(top_rel.numel(), device=device) - (cnt_r.cumsum(0) - cnt_r)[top_rel]

                if use_basis and basis_facets > 0:
                    non_rep_pairs = torch.nonzero(has_local & (~has_same), as_tuple=False).squeeze(-1)
                    if non_rep_pairs.numel() > 0:
                        kb = rk_r < min(16, basis_facets + 4)
                        b_rel, b_dst, b_idx, b_rec, b_lag = (
                            top_rel[kb].contiguous(), top_dst[kb], top_idx[kb], top_rec[kb], top_lag[kb]
                        )
                        if b_rel.numel() > 0:
                            sub_pr, pos_bb = expand_ranges(b_rel, q_relation[non_rep_pairs])
                            if sub_pr.numel() > 0:
                                pr_b = non_rep_pairs[sub_pr]
                                cand_o = b_dst[pos_bb]
                                nov = cand_o != q_subject[pr_b]
                                pr_b = pr_b[nov]
                                if pr_b.numel() > 0:
                                    cand_o = cand_o[nov]
                                    cand_idx = b_idx[pos_bb][nov]
                                    cand_rec = b_rec[pos_bb][nov]
                                    cand_lag = b_lag[pos_bb][nov]
                                    cnt_pb = torch.bincount(pr_b, minlength=num_pairs)
                                    rk_pb = torch.arange(pr_b.numel(), device=device) - (cnt_pb.cumsum(0) - cnt_pb)[pr_b]
                                    keep_pb = rk_pb < basis_facets
                                    row_b, dst_b, rd_idx_b, pos_b, lag_b = (
                                        pr_b[keep_pb],
                                        cand_o[keep_pb],
                                        cand_idx[keep_pb],
                                        cand_rec[keep_pb],
                                        cand_lag[keep_pb],
                                    )

                if use_role and role_facets > 0:
                    kr = rk_r < role_facets
                    s_rel, s_dst, s_idx, s_rec, s_lag = (
                        top_rel[kr].contiguous(), top_dst[kr], top_idx[kr], top_rec[kr], top_lag[kr]
                    )
                    if s_rel.numel() > 0:
                        pr_r, pos_rr = expand_ranges(s_rel, q_relation)
                        if pr_r.numel() > 0:
                            row_r, dst_r, rd_idx_r, pos_r, lag_r = (
                                pr_r, s_dst[pos_rr], s_idx[pos_rr], s_rec[pos_rr], s_lag[pos_rr]
                            )

        facet_plan = self._build_static_facet_plan(
            row_s, dst_s, pos_s, lag_s,
            row_cf, dst_cf, pos_cf, lag_cf,
            row_b, dst_b, pos_b, lag_b,
            row_r, dst_r, pos_r, lag_r,
            num_pairs, num_entities, max_lag, max_facets, cross_facets, basis_facets, dtype,
        )

        res = {
            "row_s": row_s,
            "dst_s": dst_s,
            "te_s": te_s,
            "rq_s": rq_s,
            "lag_s": lag_s,
            "pos_s": pos_s,
            "row_c": row_c,
            "dst_c": dst_c,
            "te_c": te_c,
            "rq_c": rq_c,
            "re_c": re_c,
            "lag_c": lag_c,
            "pos_c": pos_c,
            "row_cf": row_cf,
            "dst_cf": dst_cf,
            "te_cf": te_cf,
            "rq_cf": rq_cf,
            "re_cf": re_cf,
            "lag_cf": lag_cf,
            "pos_cf": pos_cf,
            "row_b": row_b,
            "dst_b": dst_b,
            "rd_idx_b": rd_idx_b,
            "pos_b": pos_b,
            "lag_b": lag_b,
            "row_r": row_r,
            "dst_r": dst_r,
            "rd_idx_r": rd_idx_r,
            "pos_r": pos_r,
            "lag_r": lag_r,
            "has_same": has_same,
            "facet_plan": facet_plan,
        }
        if cacheable and q_sig is not None:
            self._query_cache[q_sig] = (weakref.ref(pair_queries), res)
            while len(self._query_cache) > self.max_entries:
                self._query_cache.popitem(last=False)
        return res

    @staticmethod
    def _build_static_facet_plan(
        row_s: torch.Tensor,
        dst_s: torch.Tensor,
        pos_s: torch.Tensor,
        lag_s: torch.Tensor,
        row_cf: torch.Tensor,
        dst_cf: torch.Tensor,
        pos_cf: torch.Tensor,
        lag_cf: torch.Tensor,
        row_b: torch.Tensor,
        dst_b: torch.Tensor,
        pos_b: torch.Tensor,
        lag_b: torch.Tensor,
        row_r: torch.Tensor,
        dst_r: torch.Tensor,
        pos_r: torch.Tensor,
        lag_r: torch.Tensor,
        num_pairs: int,
        num_ent: int,
        max_lag: int,
        max_facets: int,
        cross_facets: int,
        basis_facets: int,
        dtype: torch.dtype,
    ) -> dict | None:
        n_s, n_c, n_b, n_r = row_s.numel(), row_cf.numel(), row_b.numel(), row_r.numel()
        if n_s + n_c + n_b + n_r == 0:
            return None
        device = row_s.device
        max_lag_id = max_lag - 1

        has_local = torch.zeros(num_pairs, device=device, dtype=torch.bool)
        if n_s > 0:
            has_local[row_s] = True
        if n_c > 0:
            has_local[row_cf] = True

        cat_row = torch.cat((row_s, row_cf, row_b, row_r))
        cat_dst = torch.cat((dst_s, dst_cf, dst_b, dst_r))
        cat_pos = torch.cat((pos_s, pos_cf, pos_b, pos_r))
        cat_lag = torch.cat((lag_s, lag_cf, lag_b, lag_r))
        cat_sc = torch.cat((
            torch.zeros(n_s, device=device, dtype=torch.long),
            torch.ones(n_c, device=device, dtype=torch.long),
            torch.full((n_b,), 2, device=device, dtype=torch.long),
            torch.full((n_r,), 3, device=device, dtype=torch.long),
        ))

        rd_key, rd_inv = torch.unique(cat_row * num_ent + cat_dst, return_inverse=True)
        num_u = rd_key.numel()
        u_row, u_dst = rd_key // num_ent, rd_key % num_ent
        flat_idx = rd_inv * 4 + cat_sc

        ev_id = torch.arange(cat_row.numel(), device=device)
        ord_pos = torch.argsort(cat_pos, descending=True)
        ord_grp = torch.argsort(flat_idx[ord_pos], stable=True)
        perm_ev = ord_pos[ord_grp]
        grp_sorted = flat_idx[perm_ev]
        is_first = torch.ones(grp_sorted.numel(), device=device, dtype=torch.bool)
        if grp_sorted.numel() > 1:
            is_first[1:] = grp_sorted[1:] != grp_sorted[:-1]
        peak_grp_idx = grp_sorted[is_first]
        peak_ev_idx = ev_id[perm_ev[is_first]]

        u_is_same = torch.zeros(num_u, device=device, dtype=torch.bool)
        u_is_cross = torch.zeros(num_u, device=device, dtype=torch.bool)
        u_is_basis = torch.zeros(num_u, device=device, dtype=torch.bool)
        if n_s > 0:
            u_is_same[rd_inv[:n_s]] = True
        if n_c > 0:
            u_is_cross[rd_inv[n_s : n_s + n_c]] = True
        if n_b > 0:
            u_is_basis[rd_inv[n_s + n_c : n_s + n_c + n_b]] = True
        u_is_nonrole = u_is_same | u_is_cross | u_is_basis

        local_ev = cat_sc < 2
        lag_src = torch.where(local_ev | (~has_local[cat_row]), cat_lag, torch.full_like(cat_lag, max_lag_id))
        u_min_lag = torch.full((num_u,), max_lag_id, device=device, dtype=torch.long).scatter_reduce(
            0, rd_inv, lag_src, reduce="amin", include_self=True
        )
        p_min_lag = torch.full((num_pairs,), max_lag_id, device=device, dtype=torch.long).scatter_reduce(
            0, u_row, u_min_lag, reduce="amin", include_self=True
        )
        u_gap_lag = (u_min_lag - p_min_lag[u_row]).clamp(0, max_lag_id)
        u_rec = pos_s.new_zeros(num_u).scatter_reduce(0, rd_inv, cat_pos, reduce="amax", include_self=False)

        sort_key = (
            u_is_same.to(dtype) * 8.0
            + u_is_cross.to(dtype) * 4.0
            + u_is_basis.to(dtype) * 2.0
            + u_rec
        )
        w_ord = torch.argsort(sort_key, descending=True)
        perm = w_ord[torch.argsort(u_row[w_ord], stable=True)]

        s_row, s_dst = u_row[perm], u_dst[perm]
        s_same = u_is_same[perm]
        s_basis_only = u_is_basis[perm] & (~s_same) & (~u_is_cross[perm])
        s_nonrole = u_is_nonrole[perm]

        cnt = torch.bincount(s_row, minlength=num_pairs)
        same_cnt = torch.bincount(s_row[s_same], minlength=num_pairs)
        basis_cnt = torch.bincount(s_row[s_basis_only], minlength=num_pairs).clamp(max=basis_facets)
        nonrole_cnt = torch.bincount(s_row[s_nonrole], minlength=num_pairs)
        role_only_cnt = torch.where(nonrole_cnt == 0, cnt, torch.zeros_like(cnt))
        pair_cap = torch.where(
            same_cnt > 0,
            same_cnt.clamp(max=max_facets),
            torch.where(
                nonrole_cnt > 0,
                (cross_facets + basis_cnt.clamp(max=2)).clamp(max=max_facets),
                role_only_cnt.clamp(max=max_facets),
            ),
        )
        eff_cnt = torch.minimum(cnt, pair_cap) + (cnt > pair_cap).long()
        act_pairs = torch.nonzero(eff_cnt > 0, as_tuple=False).squeeze(-1)
        if act_pairs.numel() == 0:
            return None

        sort_act = torch.argsort(eff_cnt[act_pairs])
        sorted_pairs = act_pairs[sort_act]
        eff_list = eff_cnt[sorted_pairs].tolist()
        num_act = len(eff_list)
        max_b = int(eff_list[-1])

        pair_to_act = torch.full((num_pairs,), -1, device=device, dtype=torch.long)
        pair_to_act[sorted_pairs] = torch.arange(num_act, device=device)

        rank = torch.arange(s_row.numel(), device=device) - (cnt.cumsum(0) - cnt)[s_row]
        top = rank < pair_cap[s_row]
        rem = ~top

        top_u = perm[top]
        top_act = pair_to_act[s_row[top]]
        top_slot = rank[top]
        top_dst = s_dst[top]
        top_pair = s_row[top]

        rem_u = perm[rem]
        rem_act = pair_to_act[s_row[rem]]
        rem_dst = s_dst[rem]
        has_rem = rem_u.numel() > 0
        if has_rem:
            res_has = torch.zeros(num_act, device=device, dtype=torch.bool)
            res_has[rem_act] = True
            res_act = torch.nonzero(res_has, as_tuple=False).squeeze(-1)
            res_pair = sorted_pairs[res_act]
            res_slot = pair_cap[res_pair]
        else:
            res_act = res_pair = res_slot = torch.empty(0, device=device, dtype=torch.long)

        return {
            "n_s": n_s,
            "n_c": n_c,
            "n_b": n_b,
            "n_r": n_r,
            "has_local": has_local,
            "cat_row": cat_row,
            "cat_lag": cat_lag,
            "cat_sc": cat_sc,
            "num_u": num_u,
            "u_row": u_row,
            "rd_inv": rd_inv,
            "flat_idx": flat_idx,
            "peak_grp_idx": peak_grp_idx,
            "peak_ev_idx": peak_ev_idx,
            "u_min_lag": u_min_lag,
            "u_gap_lag": u_gap_lag,
            "sorted_pairs": sorted_pairs,
            "eff_list": eff_list,
            "num_act": num_act,
            "max_b": max_b,
            "top_u": top_u,
            "top_act": top_act,
            "top_slot": top_slot,
            "top_dst": top_dst,
            "top_pair": top_pair,
            "has_rem": has_rem,
            "rem_u": rem_u,
            "rem_act": rem_act,
            "rem_dst": rem_dst,
            "res_act": res_act,
            "res_pair": res_pair,
            "res_slot": res_slot,
        }


# Backward-compatible underscore aliases for experimental cells
_snapshot_events = snapshot_events
_collect_window_events = collect_window_events
_expand_ranges = expand_ranges
_timestamp_int = timestamp_int
_cutoff = cutoff_time
_expand_before = expand_before
_mlp_blocks = mlp_blocks
