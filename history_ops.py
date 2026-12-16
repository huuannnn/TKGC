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
    """LRU-cached K-step historical graph index for attention-free multi-scale Markov diffusion."""

    def __init__(self, max_entries: int = 512):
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
        use_peer: bool = True,
        use_local: bool = True,
        use_paths: bool = True,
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
            use_role,
            use_peer,
            use_local,
            use_paths,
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

        peer_topo = None
        if use_peer:
            u_sub, sub_inv = torch.unique(src, return_inverse=True)
            n_sub = u_sub.numel()
            u_item, item_inv = torch.unique(rel * num_entities + dst, return_inverse=True)
            n_items = u_item.numel()
            if n_sub > 1 and n_items > 0:
                si_key, si_inv = torch.unique(sub_inv * n_items + item_inv, return_inverse=True)
                peer_topo = (u_sub, n_sub, n_items, si_key.numel(), si_inv, si_key // n_items, si_key % n_items)
            else:
                peer_topo = (u_sub, n_sub, n_items, 0, None, None, None)

        src_order = src_sorted = None
        if use_local:
            src_order = torch.argsort(src)
            src_sorted = src[src_order].contiguous()

        role_topo = None
        if use_role and rel.numel() > 0:
            rd_key, rd_inv = torch.unique(rel * num_entities + dst, return_inverse=True)
            n_u = rd_key.numel()
            rd_rec = edge_pos.new_zeros(n_u).scatter_reduce(0, rd_inv, edge_pos, reduce="amax", include_self=False)
            rd_lag = torch.full((n_u,), max_lag - 1, device=device, dtype=torch.long).scatter_reduce(
                0, rd_inv, lag_step, reduce="amin", include_self=True
            )
            role_topo = (n_u, rd_inv, rd_key // num_entities, rd_key % num_entities, rd_rec, rd_lag)

        path_topo = None
        if use_paths and src.numel() > 0:
            srd_key, srd_inv = torch.unique(
                (src * num_rels + rel) * num_entities + dst, return_inverse=True
            )
            srd_rec = edge_pos.new_zeros(srd_key.numel()).scatter_reduce(
                0, srd_inv, edge_pos, reduce="amax", include_self=False
            )
            srd_lag = torch.full((srd_key.numel(),), max_lag - 1, device=device, dtype=torch.long).scatter_reduce(
                0, srd_inv, lag_step, reduce="amin", include_self=True
            )
            srd_s = srd_key // (num_rels * num_entities)
            srd_r = (srd_key // num_entities) % num_rels
            srd_o = srd_key % num_entities

            u_it, it_inv = torch.unique(srd_r * num_entities + srd_o, return_inverse=True)
            n_it = u_it.numel()
            it_deg = torch.bincount(it_inv, minlength=n_it).to(dtype).clamp_min(1.0)
            stat_iw = srd_rec / it_deg[it_inv]

            sub_s, sub_w, sub_it = self._topk_per_group(srd_s, stat_iw, num_entities, 12, it_inv)
            it_id, _, it_sp, it_w = self._topk_per_group(it_inv, srd_rec, n_it, 24, srd_s, stat_iw)

            sr_pair = srd_s * num_rels + srd_r
            osr1 = torch.argsort(srd_rec, descending=True)
            osr2 = torch.argsort(sr_pair[osr1], stable=True)
            psr = osr1[osr2]
            sr_k, sr_o, sr_idx = sr_pair[psr].contiguous(), srd_o[psr], psr
            is_new = torch.ones(sr_k.numel(), device=device, dtype=torch.bool)
            if sr_k.numel() > 1:
                is_new[1:] = sr_k[1:] != sr_k[:-1]
            gid = is_new.long().cumsum(0) - 1
            gc = torch.bincount(gid)
            ksr = (torch.arange(sr_k.numel(), device=device) - (gc.cumsum(0) - gc)[gid]) < 6
            sr_k, sr_o, sr_idx = sr_k[ksr].contiguous(), sr_o[ksr], sr_idx[ksr]

            sd_key, sd_inv = torch.unique(src * num_entities + dst, return_inverse=True)
            sd_rec = edge_pos.new_zeros(sd_key.numel()).scatter_reduce(
                0, sd_inv, edge_pos, reduce="amax", include_self=False
            )
            sd_lag = torch.full((sd_key.numel(),), max_lag - 1, device=device, dtype=torch.long).scatter_reduce(
                0, sd_inv, lag_step, reduce="amin", include_self=True
            )
            sd_s, sd_d = sd_key // num_entities, sd_key % num_entities
            deg_m = torch.bincount(sd_s, minlength=num_entities).to(dtype).clamp_min(1.0)
            s1, _, d1, sd_idx = self._topk_per_group(
                sd_s, sd_rec, num_entities, 12, sd_d, torch.arange(sd_s.numel(), device=device)
            )
            path_topo = {
                "num_ent": num_entities,
                "num_rels": num_rels,
                "srd_key": srd_key,
                "srd_inv": srd_inv,
                "srd_rec": srd_rec,
                "srd_lag": srd_lag,
                "u_it": u_it,
                "sub_s": sub_s,
                "sub_it": sub_it,
                "sub_w": sub_w,
                "it_id": it_id,
                "it_sp": it_sp,
                "it_w": it_w,
                "sr_k": sr_k,
                "sr_o": sr_o,
                "sr_idx": sr_idx,
                "sd_rec": sd_rec,
                "sd_lag": sd_lag,
                "deg_m": deg_m,
                "s1": s1,
                "d1": d1,
                "sd_idx": sd_idx,
            }

        topo = {
            "hist_sig": hist_sig,
            "events": events,
            "lag_step": lag_step,
            "peer_topo": peer_topo,
            "src_order": src_order,
            "src_sorted": src_sorted,
            "role_topo": role_topo,
            "path_topo": path_topo,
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
        peer_facets: int,
        dtype: torch.dtype,
        *,
        use_cross: bool = True,
    ) -> dict:
        q_subject, q_relation = pair_queries[:, 0], pair_queries[:, 1]
        num_pairs = pair_queries.size(0)
        device = pair_queries.device
        cacheable = not torch.is_inference_mode_enabled() and not torch.is_inference(pair_queries)
        q_sig = None
        if cacheable and num_pairs > 0:
            h0 = int(q_subject[0].item()) * 1000003 + int(q_relation[0].item())
            h1 = int(q_subject[-1].item()) * 1000003 + int(q_relation[-1].item())
            q_sig = (win_topo["hist_sig"], str(device), dtype, window, max_lag, peer_facets, num_pairs, h0, h1, use_cross)
            hit = self._query_cache.get(q_sig)
            if hit is not None and torch.equal(hit[0], pair_queries):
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

        peer_pos = peer_in_win = None
        peer_topo = win_topo["peer_topo"]
        if peer_topo is not None and peer_topo[3] > 0 and num_pairs > 0:
            u_sub, n_sub = peer_topo[0], peer_topo[1]
            peer_pos = torch.searchsorted(u_sub, q_subject.contiguous()).clamp(max=n_sub - 1)
            peer_in_win = u_sub[peer_pos] == q_subject

        row_p = dst_p = srd_idx_p = lag_p = empty_l
        walk_w_p = pos_p = empty_f
        pt = win_topo["path_topo"]
        if pt is not None and num_pairs > 0:
            num_ent, num_rels = pt["num_ent"], pt["num_rels"]
            srd_key, srd_rec, srd_lag, u_it = pt["srd_key"], pt["srd_rec"], pt["srd_lag"], pt["u_it"]
            u_qs, qs_inv = torch.unique(q_subject, return_inverse=True)
            cp_l, co_l, cw_l, crc_l, clg_l, cidx_l = [], [], [], [], [], []

            r1, idx1 = expand_ranges(pt["sub_s"], u_qs)
            r2, idx2 = expand_ranges(pt["it_id"], pt["sub_it"][idx1])
            u2, sp2 = r1[r2], pt["it_sp"][idx2]
            w2 = pt["sub_w"][idx1][r2] * pt["it_w"][idx2]
            ns_m = sp2 != u_qs[u2]
            u2, sp2, w2 = u2[ns_m], sp2[ns_m], w2[ns_m]
            if u2.numel() > 0:
                uk, uinv = torch.unique(u2 * num_ent + sp2, return_inverse=True)
                uw = w2.new_zeros(uk.numel()).index_add(0, uinv, w2)
                uu, uw, usp = self._topk_per_group(uk // num_ent, uw, u_qs.numel(), 24, uk % num_ent)
                pr, idx3 = expand_ranges(uu, qs_inv)
                r4, idx4 = expand_ranges(pt["sr_k"], usp[idx3] * num_rels + q_relation[pr])
                if r4.numel() > 0:
                    cp_id, co_id, e_idx = pr[r4], pt["sr_o"][idx4], pt["sr_idx"][idx4]
                    q_srd = (q_subject[cp_id] * num_rels + q_relation[cp_id]) * num_ent + co_id
                    pos_srd = torch.searchsorted(srd_key, q_srd.contiguous()).clamp(max=srd_key.numel() - 1)
                    nov = srd_key[pos_srd] != q_srd
                    if nov.any():
                        cp_l.append(cp_id[nov])
                        co_l.append(co_id[nov])
                        cw_l.append(uw[idx3][r4][nov])
                        crc_l.append(srd_rec[e_idx[nov]])
                        clg_l.append(srd_lag[e_idx[nov]])
                        cidx_l.append(e_idx[nov])

            s1, d1, sd_idx = pt["s1"], pt["d1"], pt["sd_idx"]
            sd_rec, sd_lag, deg_m = pt["sd_rec"], pt["sd_lag"], pt["deg_m"]
            ra, idxa = expand_ranges(s1, u_qs)
            rb, idxb = expand_ranges(s1, d1[idxa])
            u_2h, o_2h = ra[rb], d1[idxb]
            w_2h = (sd_rec[sd_idx[idxa][rb]] * sd_rec[sd_idx[idxb]]) / deg_m[d1[idxa][rb]]
            rc_2h = torch.minimum(sd_rec[sd_idx[idxa][rb]], sd_rec[sd_idx[idxb]])
            lg_2h = torch.maximum(sd_lag[sd_idx[idxa][rb]], sd_lag[sd_idx[idxb]])
            ns_2h = o_2h != u_qs[u_2h]
            u_2h, o_2h, w_2h, rc_2h, lg_2h = u_2h[ns_2h], o_2h[ns_2h], w_2h[ns_2h], rc_2h[ns_2h], lg_2h[ns_2h]
            if u_2h.numel() > 0 and u_it.numel() > 0:
                uk2, uinv2 = torch.unique(u_2h * num_ent + o_2h, return_inverse=True)
                uw2 = w_2h.new_zeros(uk2.numel()).index_add(0, uinv2, w_2h)
                urc2 = rc_2h.new_zeros(uk2.numel()).scatter_reduce(0, uinv2, rc_2h, reduce="amax", include_self=False)
                ulg2 = torch.full((uk2.numel(),), max_lag - 1, device=device, dtype=torch.long).scatter_reduce(
                    0, uinv2, lg_2h, reduce="amin", include_self=True
                )
                uu2, uw2, uo2, urc2, ulg2 = self._topk_per_group(
                    uk2 // num_ent, uw2, u_qs.numel(), 24, uk2 % num_ent, urc2, ulg2
                )
                pr2, idx_2 = expand_ranges(uu2, qs_inv)
                co2 = uo2[idx_2]
                ro_q = q_relation[pr2] * num_ent + co2
                in_ro = u_it[torch.searchsorted(u_it, ro_q.contiguous()).clamp(max=u_it.numel() - 1)] == ro_q
                q_srd2 = (q_subject[pr2] * num_rels + q_relation[pr2]) * num_ent + co2
                nov2 = in_ro & (srd_key[torch.searchsorted(srd_key, q_srd2.contiguous()).clamp(max=srd_key.numel() - 1)] != q_srd2)
                if nov2.any():
                    cp_l.append(pr2[nov2])
                    co_l.append(co2[nov2])
                    cw_l.append(uw2[idx_2][nov2])
                    crc_l.append(urc2[idx_2][nov2])
                    clg_l.append(ulg2[idx_2][nov2])
                    cidx_l.append(torch.full_like(pr2[nov2], -1))

            if cp_l:
                cat_p, cat_o = torch.cat(cp_l), torch.cat(co_l)
                cat_w, cat_rc = torch.cat(cw_l), torch.cat(crc_l)
                cat_lg, cat_idx = torch.cat(clg_l), torch.cat(cidx_l)
                pok, poinv = torch.unique(cat_p * num_ent + cat_o, return_inverse=True)
                pow_v = cat_w.new_zeros(pok.numel()).index_add(0, poinv, cat_w)
                porc = cat_rc.new_zeros(pok.numel()).scatter_reduce(0, poinv, cat_rc, reduce="amax", include_self=False)
                polg = torch.full((pok.numel(),), max_lag - 1, device=device, dtype=torch.long).scatter_reduce(
                    0, poinv, cat_lg, reduce="amin", include_self=True
                )
                poidx = torch.full((pok.numel(),), -1, device=device, dtype=torch.long).scatter_reduce(
                    0, poinv, cat_idx, reduce="amax", include_self=True
                )
                row_p, walk_w_p, dst_p, pos_p, lag_p, srd_idx_p = self._topk_per_group(
                    pok // num_ent, pow_v, num_pairs, peer_facets, pok % num_ent, porc, polg, poidx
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
            "row_p": row_p,
            "dst_p": dst_p,
            "walk_w_p": walk_w_p,
            "pos_p": pos_p,
            "lag_p": lag_p,
            "srd_idx_p": srd_idx_p,
            "peer_pos": peer_pos,
            "peer_in_win": peer_in_win,
        }
        if cacheable and q_sig is not None:
            self._query_cache[q_sig] = (pair_queries.detach().clone(), res)
            while len(self._query_cache) > self.max_entries:
                self._query_cache.popitem(last=False)
        return res

    @staticmethod
    def select_role_candidates(
        role_topo: tuple | None,
        edge_w: torch.Tensor,
        q_relation: torch.Tensor,
        fallback_pairs: torch.Tensor,
        num_rels: int,
        role_facets: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device, dtype = edge_w.device, edge_w.dtype
        empty_l = torch.empty(0, device=device, dtype=torch.long)
        empty_f = edge_w.new_empty(0)
        if role_topo is None or fallback_pairs.numel() == 0 or edge_w.numel() == 0:
            return empty_l, empty_l, empty_f, empty_f, empty_l

        n_u, rd_inv, u_rel, u_dst, rd_rec, rd_lag = role_topo
        rd_w = edge_w.new_zeros(n_u).index_add(0, rd_inv, edge_w)
        s_rel, _, s_dst, s_w, s_rec, s_lag = WindowDiffusionIndex._topk_per_group(
            u_rel, rd_w + torch.finfo(dtype).tiny * rd_rec, num_rels, role_facets, u_dst, rd_w, rd_rec, rd_lag
        )
        if s_rel.numel() == 0:
            return empty_l, empty_l, empty_f, empty_f, empty_l
        idx_in_fb, pos = expand_ranges(s_rel, q_relation[fallback_pairs])
        if idx_in_fb.numel() == 0:
            return empty_l, empty_l, empty_f, empty_f, empty_l
        return fallback_pairs[idx_in_fb], s_dst[pos], s_w[pos], s_rec[pos], s_lag[pos]

    @staticmethod
    def pack_candidate_facets(
        u_row: torch.Tensor,
        u_dst: torch.Tensor,
        u_ch_w: torch.Tensor,
        u_ch_pw: torch.Tensor,
        u_rec: torch.Tensor,
        u_traj_vec: torch.Tensor,
        ent_norm: torch.Tensor,
        num_pairs: int,
        max_facets: int,
        cross_facets: int,
        peer_facets: int,
    ) -> dict[str, torch.Tensor | list[int]] | None:
        """Pack variable-degree diffused candidates per query pair into compact bucketed tensors + tail residual."""
        device, dtype = ent_norm.device, ent_norm.dtype
        d = ent_norm.size(1)
        eps = torch.finfo(dtype).tiny

        u_tot_w = u_ch_w.sum(dim=-1)
        u_peak_comb = u_ch_pw.sum(dim=-1)
        u_is_same = u_ch_w[:, 0] > eps
        u_is_peer = u_ch_w[:, 2] > eps

        with torch.no_grad():
            max_m = float(u_peak_comb.max().item()) + 1.0
            sort_key = (
                u_is_same.to(dtype) * (6.0 * max_m)
                + u_is_peer.to(dtype) * (2.0 * max_m)
                + u_rec * max_m
                + u_peak_comb
            )
            w_ord = torch.argsort(sort_key, descending=True)
            perm = w_ord[torch.argsort(u_row[w_ord], stable=True)]

        s_row, s_dst = u_row[perm], u_dst[perm]
        s_cw, s_cpw, s_tot = u_ch_w[perm], u_ch_pw[perm], u_tot_w[perm]
        s_same, s_peer = u_is_same[perm], u_is_peer[perm]
        s_traj = u_traj_vec[perm]

        cnt = torch.bincount(s_row, minlength=num_pairs)
        same_cnt = torch.bincount(s_row[s_same], minlength=num_pairs)
        peer_cnt = torch.bincount(s_row[s_peer & (~s_same)], minlength=num_pairs).clamp(max=peer_facets)
        sparse_peer = torch.where(same_cnt <= 3, peer_cnt.clamp(max=2), torch.zeros_like(peer_cnt))
        pair_cap = torch.where(
            same_cnt > 0,
            (same_cnt + sparse_peer).clamp(max=max_facets),
            (peer_cnt + cross_facets).clamp(max=max_facets),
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
        top_act = pair_to_act[s_row[top]]
        top_slot = rank[top]
        top_vec = ent_norm[s_dst[top]]
        top_cw, top_cpw, top_traj = s_cw[top], s_cpw[top], s_traj[top]
        top_pair = s_row[top]

        rem = ~top
        if rem.any():
            rs_act = pair_to_act[s_row[rem]]
            rs_tot = s_tot[rem]
            res_cw_all = ent_norm.new_zeros(num_act, 4).index_add(0, rs_act, s_cw[rem])
            res_cpw_all = ent_norm.new_zeros(num_act, 4).scatter_reduce(
                0, rs_act[:, None].expand(-1, 4), s_cpw[rem], reduce="amax", include_self=False
            )
            res_tot_all = res_cw_all.sum(dim=-1)
            res_vec_all = ent_norm.new_zeros(num_act, d).index_add(
                0, rs_act, ent_norm[s_dst[rem]] * rs_tot[:, None]
            )
            res_traj_all = ent_norm.new_zeros(num_act, s_traj.size(1)).index_add(
                0, rs_act, s_traj[rem] * rs_tot[:, None]
            ) / res_tot_all[:, None].clamp_min(eps)
            res_act = torch.nonzero(res_tot_all > eps, as_tuple=False).squeeze(-1)
            res_pair = sorted_pairs[res_act]
            res_slot = pair_cap[res_pair]
            res_vec = torch.nn.functional.rms_norm(res_vec_all[res_act], (d,))

            flat_act = torch.cat((top_act, res_act))
            flat_slot = torch.cat((top_slot, res_slot))
            flat_vec = torch.cat((top_vec, res_vec))
            flat_cw = torch.cat((top_cw, res_cw_all[res_act]))
            flat_cpw = torch.cat((top_cpw, res_cpw_all[res_act]))
            flat_traj = torch.cat((top_traj, res_traj_all[res_act]))
            flat_pair = torch.cat((top_pair, res_pair))
        else:
            flat_act, flat_slot, flat_vec = top_act, top_slot, top_vec
            flat_cw, flat_cpw, flat_traj, flat_pair = top_cw, top_cpw, top_traj, top_pair

        return {
            "sorted_pairs": sorted_pairs,
            "eff_list": eff_list,
            "num_act": num_act,
            "max_b": max_b,
            "flat_act": flat_act,
            "flat_slot": flat_slot,
            "flat_vec": flat_vec,
            "flat_cw": flat_cw,
            "flat_cpw": flat_cpw,
            "flat_traj": flat_traj,
            "flat_pair": flat_pair,
        }


# Backward-compatible underscore aliases for experimental cells
_snapshot_events = snapshot_events
_collect_window_events = collect_window_events
_expand_ranges = expand_ranges
_timestamp_int = timestamp_int
_cutoff = cutoff_time
_expand_before = expand_before
_mlp_blocks = mlp_blocks
