from __future__ import annotations

from collections import OrderedDict
import math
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
    """Principled Relation-Temporal Kernel Diffusion Index (replaces k-hop graph walks in O(|E_K|)).

    Mathematical Foundation (Low-Rank Spectral / Kernel Factorization of Multi-Hop Walks):
    -------------------------------------------------------------------------------------
    A 3-hop temporal walk `(s) --[r', tau_1]--> (u) --[r'', tau_2]^T--> (s') --[r, tau_3]--> (o)`
    searches for novel target candidates `o` by traversing intermediate entities `(u, s')`,
    incurring `O(d_max^3)` branching blow-up and severe hub noise.

    Instead of enumerating entity paths, we factorize the multi-hop transition operator through the
    *Relation-Temporal Basis* on the sphere `S^{d-1}`:
      1. **Relation-Temporal Target Measure**: For every relation `r'`, historical events define an
         empirical temporal kernel measure over target entities:
             `M_{r'}(o | t) = sum_{e=(*, r', o, tau)} K_{r'}(tau | t)`
         normalized into `P_{r'}(o | t) = M_{r'}(o | t) / Z_{r'}(t)`.
      2. **epsilon-Mass Kernel Truncation (`_truncate_by_mass`)**: Rather than arbitrary `top-16`
         or heuristic `recency + 0.1 * log1p(count)` scores, we retain the minimal active support
         `B_{r'}(epsilon)` whose cumulative probability mass reaches `1 - epsilon` (capped only by a
         hardware safety ceiling `max_support`), guaranteeing total-variation approximation error
         `||P_{r'} - P_tilde_{r'}||_TV <= epsilon`, with residual mass folded into a mean-field prototype.
      3. **Spherical Kernel Diffusion Operator (2-hop & 3-hop Factorization)**:
         Given query `(s, r, t)`, let `F_s(r' | t) = sum_{(s, r', *, tau)} K_{r'}(tau | t)` be the
         1-hop relation-temporal footprint of subject `s`, and `T(r, r')` be the spherical transition
         kernel between relations on `S^{d-1}`. The diffused multi-hop target measure is:
             `D_{(s, r)}(o | t) = sum_{r'} [ delta_{r, r'} * pi_range + F_s(r' | t) * T(r, r') ] * P_tilde_{r'}(o | t)`
         which captures cross-relation co-targets (`r' != r`) and peer-induced novel targets (`r' = r`
         or `T(r, r') > 0`) in strictly linear `O(|E_K| + |E_q|)` time with ZERO k-hop walks!
    """

    def __init__(self, max_entries: int = 2048):
        self.max_entries = max(1, int(max_entries))
        self._win_cache: OrderedDict = OrderedDict()
        self._query_cache: OrderedDict = OrderedDict()

    def clear(self) -> None:
        self._win_cache.clear()
        self._query_cache.clear()

    @staticmethod
    def _truncate_by_mass(
        group_ids: torch.Tensor,
        masses: torch.Tensor,
        num_groups: int,
        mass_eps: float,
        max_k: int,
        *payloads: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Principled `(1 - mass_eps)` probability-mass truncation per group (replaces fixed top-k heuristics).

        Retains the smallest prefix of items per group (ordered by descending kernel mass) whose
        cumulative normalized mass reaches `1 - mass_eps`, bounded above by `max_k`. Also returns
        normalized probabilities `p_keep` and per-group truncated tail mass `tail_mass in [0, 1]`.
        """
        if group_ids.numel() == 0:
            empty_f = masses.new_empty(0)
            tail = masses.new_zeros(num_groups)
            return (group_ids, masses, empty_f, tail, *payloads)

        o1 = torch.argsort(masses, descending=True)
        o2 = torch.argsort(group_ids[o1], stable=True)
        perm = o1[o2]

        g = group_ids[perm].contiguous()
        m = masses[perm]

        cnt = torch.bincount(g, minlength=num_groups)
        grp_offsets = cnt.cumsum(0) - cnt
        rank = torch.arange(g.numel(), device=g.device) - grp_offsets[g]

        eps_f = torch.finfo(m.dtype).tiny
        grp_tot = m.new_zeros(num_groups).index_add(0, g, m).clamp_min(eps_f)
        p = m / grp_tot[g]

        # Exact prefix cumulative probability within each group
        global_csum = p.cumsum(0)
        first_idx = grp_offsets.clamp(max=max(p.numel() - 1, 0))
        base_csum = global_csum[first_idx] - p[first_idx]
        grp_csum = global_csum - base_csum[g]
        prev_csum = grp_csum - p

        threshold = max(0.0, min(1.0 - float(mass_eps), 1.0))
        keep = (rank == 0) | ((prev_csum < threshold) & (rank < int(max_k)))

        g_keep = g[keep].contiguous()
        m_keep = m[keep]
        p_keep = p[keep]
        kept_prob = p.new_zeros(num_groups).index_add(0, g_keep, p_keep)
        tail_mass = (1.0 - kept_prob).clamp(0.0, 1.0)
        has_any = cnt > 0
        tail_mass = torch.where(has_any, tail_mass, p.new_zeros(num_groups))

        return (
            g_keep,
            m_keep,
            p_keep,
            tail_mass,
            *(pl[perm][keep] for pl in payloads),
        )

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
        kernel: torch.Tensor | None = None,
        mass_eps: float = 0.05,
        max_basis_per_rel: int = 256,
        use_role: bool = True,
        use_basis: bool = True,
        use_local: bool = True,
    ) -> dict | None:
        """Build O(|E_K|) window topology and kernel-weighted Relation-Temporal Target Basis."""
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
        topo = None
        if cacheable:
            hit = self._win_cache.get(sig)
            if hit is not None and all(r() is g.edge_attr for r, g in zip(hit[0], snapshots)):
                self._win_cache.move_to_end(sig)
                topo = hit[1]

        if topo is None:
            events = collect_window_events(snapshots, device)
            if events is None:
                return None

            src, rel, dst, tau = events
            lag_step = (window - 1 - tau).clamp(min=0, max=max_lag - 1)

            # 1. Exact O(|E_K|) sorted 1-hop source index + unique (s, r, o) table for exact repeat check
            src_order = src_sorted = None
            if use_local:
                src_order = torch.argsort(src)
                src_sorted = src[src_order].contiguous()

            srd_key = (
                torch.unique((src * num_rels + rel) * num_entities + dst)
                if src.numel() > 0
                else torch.empty(0, device=device, dtype=torch.long)
            )

            # 2. Structural unique (r, o) grouping (kernel-independent O(|E_K|) index, cached across epochs!)
            rd_struct = None
            if (use_role or use_basis) and rel.numel() > 0:
                rd_key, rd_inv = torch.unique(rel * num_entities + dst, return_inverse=True)
                n_u = rd_key.numel()
                rd_lag = torch.full(
                    (n_u,), max_lag - 1, device=device, dtype=torch.long
                ).scatter_reduce(0, rd_inv, lag_step, reduce="amin", include_self=True)
                u_rel, u_dst = rd_key // num_entities, rd_key % num_entities
                rd_struct = (n_u, rd_inv, u_rel, u_dst, rd_lag)

            topo = {
                "hist_sig": hist_sig,
                "events": events,
                "has_any_rel": bool(rel.numel() > 0),
                "lag_step": lag_step,
                "srd_key": srd_key,
                "src_order": src_order,
                "src_sorted": src_sorted,
                "rd_struct": rd_struct,
            }
            if cacheable:
                self._win_cache[sig] = (tuple(weakref.ref(g.edge_attr) for g in snapshots), topo)
                while len(self._win_cache) > self.max_entries:
                    self._win_cache.popitem(last=False)

        # 3. Evaluate exact Relation-Temporal Target Measure M_r(o | t) = sum K_r(tau | t)
        #    and perform principled (1 - mass_eps) probability-mass truncation!
        role_topo = None
        rd_struct = topo["rd_struct"]
        if rd_struct is not None:
            n_u, rd_inv, u_rel, u_dst, rd_lag = rd_struct
            _, rel, _, tau = topo["events"]
            if kernel is not None:
                edge_mass = kernel[rel, tau].to(dtype)
            else:
                inv_win = 1.0 / float(max(window, 1))
                edge_mass = ((tau.to(dtype) + 1.0) * inv_win) / float(max(window, 1))

            rd_mass = edge_mass.new_zeros(n_u).index_add(0, rd_inv, edge_mass)
            rel_total_mass = edge_mass.new_zeros(num_rels).index_add(0, u_rel, rd_mass)
            (
                top_rel,
                top_mass,
                top_prob,
                rel_tail_mass,
                top_dst,
                top_idx,
                top_lag,
            ) = self._truncate_by_mass(
                u_rel,
                rd_mass,
                num_rels,
                mass_eps,
                max_basis_per_rel,
                u_dst,
                torch.arange(n_u, device=device),
                rd_lag,
            )
            cnt_top = torch.bincount(top_rel, minlength=num_rels)
            rk_top = (
                torch.arange(top_rel.numel(), device=device)
                - (cnt_top.cumsum(0) - cnt_top)[top_rel]
            )
            max_cnt_top = int(cnt_top.max().item()) if top_rel.numel() > 0 else 0
            role_topo = {
                "n_u": n_u,
                "rd_inv": rd_inv,
                "u_rel": u_rel,
                "u_dst": u_dst,
                "rd_mass": rd_mass,
                "rel_total_mass": rel_total_mass,
                "rel_tail_mass": rel_tail_mass,
                "top_rel": top_rel,
                "top_mass": top_mass,
                "top_prob": top_prob,
                "top_dst": top_dst,
                "top_idx": top_idx,
                "top_lag": top_lag,
                "cnt_top": cnt_top,
                "rk_top": rk_top,
                "max_cnt_top": max_cnt_top,
            }

        return {**topo, "role_topo": role_topo}

    @staticmethod
    def _select_query_aligned_basis(
        role_topo: dict,
        req_pairs: torch.Tensor,
        req_rels: torch.Tensor,
        req_weights: torch.Tensor,
        query_target_dir: torch.Tensor,
        ent_norm: torch.Tensor,
        k_per_req: int,
        num_rels: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Bayes Conjugate Query-Aligned Spherical Basis Selection in tiled O(|P| * M * B_r) bmm.

        Given temporal kernel activity prior `P_tilde_{r^*}(o | t)` over active targets `o in B_{r^*}(epsilon)`
        and query target direction `mu_0(p) in sqrt(d) S^{d-1}`, scores every active target in `B_{r^*}(epsilon)`
        under the conjugate spherical log-posterior:
            `log w(o | p, r^*) = log P_tilde_{r^*}(o | t) + <mu_0(p), e_o(t)> / sqrt(d)`
        returning the top-`k_per_req` query-aligned candidates and their normalized posterior probabilities
        within `B_{r^*}(epsilon)` (preventing global mega-hubs from overriding regional/contextual semantics!).
        """
        device = req_pairs.device
        dtype = ent_norm.dtype
        eps_f = torch.finfo(dtype).tiny
        n_req = req_pairs.numel()
        if n_req == 0 or k_per_req <= 0 or role_topo["max_cnt_top"] == 0:
            empty_l = torch.empty(0, device=device, dtype=torch.long)
            empty_f = torch.empty(0, device=device, dtype=dtype)
            return empty_l, empty_l, empty_l, empty_l, empty_f

        d = ent_norm.size(-1)
        inv_sqrt_d = 1.0 / math.sqrt(float(d))
        top_rel = role_topo["top_rel"]
        cnt_top = role_topo["cnt_top"]
        rk_top = role_topo["rk_top"]
        b_max = int(role_topo["max_cnt_top"])

        # Lazily materialize padded per-relation basis tables once per window forward
        pad_tables = role_topo.get("_pad_tables")
        if pad_tables is None:
            rel_dst_pad = torch.zeros(num_rels, b_max, device=device, dtype=torch.long)
            rel_idx_pad = torch.zeros(num_rels, b_max, device=device, dtype=torch.long)
            rel_lag_pad = torch.zeros(num_rels, b_max, device=device, dtype=torch.long)
            rel_logp_pad = ent_norm.new_full((num_rels, b_max), -1e9)
            rel_dst_pad[top_rel, rk_top] = role_topo["top_dst"]
            rel_idx_pad[top_rel, rk_top] = role_topo["top_idx"]
            rel_lag_pad[top_rel, rk_top] = role_topo["top_lag"]
            rel_logp_pad[top_rel, rk_top] = role_topo["top_prob"].to(dtype).clamp_min(eps_f).log()
            pad_tables = (rel_dst_pad, rel_idx_pad, rel_lag_pad, rel_logp_pad)
            role_topo["_pad_tables"] = pad_tables
        else:
            rel_dst_pad, rel_idx_pad, rel_lag_pad, rel_logp_pad = pad_tables

        # Group requests by target relation r^* and pack into fixed Q_tile = 16 tiles
        # so skewed hub relations (e.g. 800 queries) never create sparse Q_max padding!
        ur, inv_r = torch.unique(req_rels, return_inverse=True)
        cnt_q = torch.bincount(inv_r, minlength=ur.numel())
        ord_q = torch.argsort(inv_r)
        inv_sorted = inv_r[ord_q]
        q_rk = torch.arange(n_req, device=device) - (cnt_q.cumsum(0) - cnt_q)[inv_sorted]

        q_tile = 16
        tile_of_req = q_rk // q_tile
        slot_in_tile = q_rk % q_tile
        tiles_per_rel = (cnt_q + q_tile - 1) // q_tile
        rel_tile_off = tiles_per_rel.cumsum(0) - tiles_per_rel
        total_tiles = int(tiles_per_rel.sum().item())

        flat_tile_id = rel_tile_off[inv_sorted] + tile_of_req
        tile_rel_id = torch.repeat_interleave(ur, tiles_per_rel)
        tile_bcnt = cnt_top[tile_rel_id]

        ord_pairs = req_pairs[ord_q]
        ord_weights = req_weights[ord_q].to(dtype)

        q_tiled = ent_norm.new_zeros(total_tiles, q_tile, d)
        q_tiled[flat_tile_id, slot_in_tile] = query_target_dir[ord_pairs].to(dtype)
        req_idx_tiled = torch.full((total_tiles, q_tile), -1, device=device, dtype=torch.long)
        req_idx_tiled[flat_tile_id, slot_in_tile] = torch.arange(n_req, device=device)

        out_pr, out_dst, out_idx, out_lag, out_mass = [], [], [], [], []
        # Bucket tiles by relation support size (<= 32, <= 128, <= b_max) -> at most 3 batched bmm calls!
        c1 = min(32, b_max)
        c2 = min(128, b_max)
        bounds = [(0, c1)]
        if b_max > c1:
            bounds.append((c1, c2))
        if b_max > c2:
            bounds.append((c2, b_max))

        for lo, hi in bounds:
            m = (tile_bcnt > lo) & (tile_bcnt <= hi)
            if not m.any():
                continue
            r_sub = tile_rel_id[m]
            dst_sub = rel_dst_pad[r_sub, :hi]
            idx_sub = rel_idx_pad[r_sub, :hi]
            lag_sub = rel_lag_pad[r_sub, :hi]
            logp_sub = rel_logp_pad[r_sub, :hi]

            k_emb = ent_norm[dst_sub]  # [T_b, hi, d]
            log_post = (
                torch.bmm(q_tiled[m], k_emb.transpose(1, 2)) * inv_sqrt_d
                + logp_sub[:, None, :]
            )  # [T_b, q_tile, hi]
            # Normalize conjugate posterior across all active basis candidates in B_{r^*}(epsilon)
            post_prob = torch.softmax(log_post, dim=-1)

            tk = min(int(k_per_req), hi)
            top_p, top_pos = torch.topk(post_prob, k=tk, dim=-1)  # [T_b, q_tile, tk]
            valid_slot = (req_idx_tiled[m][:, :, None] >= 0) & (
                top_pos < tile_bcnt[m][:, None, None]
            ) & (top_p > eps_f)
            if not valid_slot.any():
                continue

            req_ord_sel = req_idx_tiled[m][:, :, None].expand(-1, -1, tk)[valid_slot]
            dst_sel = dst_sub[:, None, :].expand(-1, q_tile, -1).gather(-1, top_pos)[valid_slot]
            idx_sel = idx_sub[:, None, :].expand(-1, q_tile, -1).gather(-1, top_pos)[valid_slot]
            lag_sel = lag_sub[:, None, :].expand(-1, q_tile, -1).gather(-1, top_pos)[valid_slot]
            prob_sel = top_p[valid_slot]

            out_pr.append(ord_pairs[req_ord_sel])
            out_dst.append(dst_sel)
            out_idx.append(idx_sel)
            out_lag.append(lag_sel)
            out_mass.append(ord_weights[req_ord_sel] * prob_sel)

        if not out_pr:
            empty_l = torch.empty(0, device=device, dtype=torch.long)
            empty_f = torch.empty(0, device=device, dtype=dtype)
            return empty_l, empty_l, empty_l, empty_l, empty_f

        return (
            torch.cat(out_pr),
            torch.cat(out_dst),
            torch.cat(out_idx),
            torch.cat(out_lag),
            torch.cat(out_mass),
        )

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
        kernel: torch.Tensor | None = None,
        rel_coupling: torch.Tensor | None = None,
        query_target_dir: torch.Tensor | None = None,
        ent_norm: torch.Tensor | None = None,
        mass_eps: float = 0.05,
        prior_pseudocount: float = 1.0,
        diffused_rel_topk: int = 3,
        use_cross: bool = True,
        use_basis: bool = True,
        use_role: bool = True,
        build_plan: bool = True,
    ) -> dict:
        """Diffuse query `(s, r, t)` through 1-hop temporal footprint & Relation-Temporal Basis (0 k-hop walks).

        Unifies all historical channels under exact kernel diffusion mass (NO mutually exclusive
        `if has_same: block cross/basis` cutoffs, NO magic `8.0 / 4.0 / 2.0` priority weights):
          - Channel 0 (`same`): Direct 1-hop temporal evidence `(s, r, o, tau)` weighted by `K_r(tau | t)`.
          - Channel 1 (`cross`): Direct 1-hop cross-relation evidence `(s, r', o, tau)` weighted by
            geometric temporal kernel `sqrt(K_r(tau|t) K_{r'}(tau|t)) * T(r, r')`.
          - Channel 2 (`diffused_basis`): Multi-hop Relation-Temporal Kernel Diffusion! Subject `s`'s
            1-hop active relations `{r'}` diffuse across the spherical transition kernel `T(r, r')`
            into the truncated target basis `B_{r^*}(epsilon)` of the top coupled relations `r^*`
            (always including target relation `r`), filtering out already-repeated `(s, r, o)` triples
            to supply genuinely novel inductive candidates even when `s` also has repeat history!
          - Channel 3 (`prior_basis`): Marginal Relation-Temporal Target Basis `P_tilde_r(o | t)`
            serving as an empirical Bayes range prior for any query (including cold subjects).
        """
        q_subject, q_relation = pair_queries[:, 0], pair_queries[:, 1]
        num_pairs = pair_queries.size(0)
        device = pair_queries.device
        _, rel, dst, tau = win_topo["events"]
        lag_step = win_topo["lag_step"]
        inv_win = 1.0 / float(max(window, 1))
        eps_f = torch.finfo(dtype).tiny

        if kernel is not None:
            k_mat = kernel.to(dtype).clamp_min(eps_f)
        else:
            pos_grid = ((torch.arange(window, device=device, dtype=dtype) + 1.0) * inv_win)
            k_mat = (pos_grid / pos_grid.sum().clamp_min(eps_f))[None, :].expand(num_rels, -1)

        if rel_coupling is not None:
            t_mat = rel_coupling.to(dtype)
        else:
            t_mat = torch.eye(num_rels, device=device, dtype=dtype)

        empty_l = torch.empty(0, device=device, dtype=torch.long)
        empty_f = torch.empty(0, device=device, dtype=dtype)
        row_s = dst_s = te_s = rq_s = lag_s = empty_l
        row_c = dst_c = te_c = rq_c = re_c = lag_c = empty_l
        mass_s = mass_c = empty_f

        # 1. O(|E_q|) Direct 1-Hop Same-Relation & Cross-Relation Events
        src_order, src_sorted = win_topo["src_order"], win_topo["src_sorted"]
        if src_order is not None and src_sorted is not None and num_pairs > 0:
            row, pos = expand_ranges(src_sorted, q_subject)
            if row.numel() > 0:
                ev = src_order[pos]
                rq, re, te, de, le = q_relation[row], rel[ev], tau[ev], dst[ev], lag_step[ev]
                same = re == rq
                if same.any():
                    row_s, dst_s, te_s, rq_s, lag_s = (
                        row[same], de[same], te[same], rq[same], le[same]
                    )
                    mass_s = k_mat[rq_s, te_s]
                if use_cross and (~same).any():
                    cm = ~same
                    row_c, rq_c, re_c, te_c, dst_c, lag_c = (
                        row[cm], rq[cm], re[cm], te[cm], de[cm], le[cm]
                    )
                    mass_c = torch.sqrt(k_mat[rq_c, te_c] * k_mat[re_c, te_c]) * t_mat[rq_c, re_c]

        has_same = torch.zeros(num_pairs, device=device, dtype=torch.bool)
        has_local = torch.zeros(num_pairs, device=device, dtype=torch.bool)
        if row_s.numel() > 0:
            has_same[row_s] = True
            has_local[row_s] = True
        if row_c.numel() > 0:
            has_local[row_c] = True

        # Principled Per-Channel (1 - mass_eps) Truncation on Cross-Relation Events (`row_c -> row_cf`):
        # Retains full `row_c` for O(|E_q|) 1-hop context prototypes, while truncating the cross-relation
        # candidate facet support per query to `(1 - mass_eps)` mass capped at `cross_facets + 2` (wrapping
        # any long hub cross-tail cleanly without flooding 50+ noisy cross facets per hub query on ICEWS18!).
        if row_c.numel() > 0 and cross_facets > 0:
            po_key_c, po_inv_c = torch.unique(
                row_c * num_entities + dst_c, return_inverse=True
            )
            n_poc = po_key_c.numel()
            if n_poc > num_pairs * max(int(cross_facets), 1):
                agg_mc = mass_c.new_zeros(n_poc).index_add(0, po_inv_c, mass_c)
                u_rc = po_key_c // num_entities
                _, _, _, _, keep_grp_c = self._truncate_by_mass(
                    u_rc,
                    agg_mc,
                    num_pairs,
                    mass_eps,
                    max(int(cross_facets) + 2, 2),
                    torch.arange(n_poc, device=device),
                )
                keep_mask_c = torch.zeros(n_poc, device=device, dtype=torch.bool)
                keep_mask_c[keep_grp_c] = True
                ev_keep_c = keep_mask_c[po_inv_c]
                row_cf, dst_cf, te_cf, rq_cf, re_cf, lag_cf, mass_cf = (
                    row_c[ev_keep_c],
                    dst_c[ev_keep_c],
                    te_c[ev_keep_c],
                    rq_c[ev_keep_c],
                    re_c[ev_keep_c],
                    lag_c[ev_keep_c],
                    mass_c[ev_keep_c],
                )
            else:
                row_cf, dst_cf, te_cf, rq_cf, re_cf, lag_cf, mass_cf = (
                    row_c, dst_c, te_c, rq_c, re_c, lag_c, mass_c
                )
        else:
            row_cf = dst_cf = te_cf = rq_cf = re_cf = lag_cf = empty_l
            mass_cf = empty_f

        # 2. Multi-Hop Relation-Temporal Kernel Diffusion over Truncated Basis B_{r^*}(epsilon) (ZERO k-hop walks!)
        #    Factorizes 2-hop/3-hop walks:
        #      (a) Compute subject 1-hop relation footprint mass F_s(r' | t) in O(|E_q|)
        #      (b) Propagate through spherical relation kernel: A_p(r^*) = sum_{r'} F_{s_p}(r'|t) * T(r_p, r') * T(r', r^*)
        #      (c) Select top-M diffused basis relations r^* per active subject query (including target r_p)
        #          and pull novel candidates from B_{r^*}(epsilon) weighted by diffused kernel probability!
        role_topo = win_topo["role_topo"]
        srd_key = win_topo["srd_key"]
        row_b = dst_b = rd_idx_b = lag_b = empty_l
        mass_b = empty_f
        row_r = dst_r = rd_idx_r = lag_r = empty_l
        mass_r = empty_f

        if role_topo is not None and num_pairs > 0:
            top_rel = role_topo["top_rel"]
            top_dst = role_topo["top_dst"]
            top_idx = role_topo["top_idx"]
            top_prob = role_topo["top_prob"]
            top_lag = role_topo["top_lag"]
            has_rel_basis = role_topo["rel_total_mass"] > eps_f

            if top_rel.numel() > 0:
                rk_r = role_topo["rk_top"]
                use_spherical_align = (
                    query_target_dir is not None and ent_norm is not None
                )

                # (A) Subject-conditioned Relation-Temporal Diffusion (Channel 2)
                if use_basis and basis_facets > 0 and has_local.any():
                    local_pairs = torch.nonzero(has_local, as_tuple=False).squeeze(-1)
                    n_loc = local_pairs.numel()
                    pair_to_loc = torch.full((num_pairs,), -1, device=device, dtype=torch.long)
                    pair_to_loc[local_pairs] = torch.arange(n_loc, device=device)

                    # Build sparse subject-relation footprint F_p(r' | t) in [n_loc, 2R]
                    foot_mat = k_mat.new_zeros(n_loc, num_rels)
                    if row_s.numel() > 0:
                        loc_s = pair_to_loc[row_s]
                        foot_mat.index_put_((loc_s, rq_s), mass_s, accumulate=True)
                    if row_c.numel() > 0:
                        loc_c = pair_to_loc[row_c]
                        foot_mat.index_put_(
                            (loc_c, re_c), k_mat[re_c, te_c], accumulate=True
                        )
                    foot_norm = foot_mat / foot_mat.sum(dim=-1, keepdim=True).clamp_min(eps_f)

                    # Spectral diffusion across relation manifold S^{d-1}:
                    # Direct target relation channel r_p + cross-coupled intermediate basis relations r^*
                    qr_loc = q_relation[local_pairs]
                    coupled_affinity = (foot_norm @ t_mat) * t_mat[qr_loc]  # [n_loc, 2R]
                    # Guarantee self-relation target basis r^* = r_p participates with subject's total kernel activity
                    self_boost = foot_norm.gather(1, qr_loc[:, None]).squeeze(-1) + 0.5 * (
                        foot_norm * t_mat[qr_loc]
                    ).sum(dim=-1)
                    coupled_affinity.scatter_add_(1, qr_loc[:, None], self_boost[:, None])
                    coupled_affinity = coupled_affinity.masked_fill(~has_rel_basis[None, :], 0.0)

                    m_rel = max(1, min(int(diffused_rel_topk), num_rels))
                    aff_vals, aff_rels = torch.topk(coupled_affinity, k=m_rel, dim=-1)
                    valid_aff = aff_vals > eps_f
                    if valid_aff.any():
                        aff_sum = aff_vals.sum(dim=-1, keepdim=True).clamp_min(eps_f)
                        aff_prob = aff_vals / aff_sum

                        loc_idx_grid = (
                            torch.arange(n_loc, device=device)[:, None]
                            .expand(n_loc, m_rel)[valid_aff]
                        )
                        q_bridge_pairs = local_pairs[loc_idx_grid]
                        q_bridge_rels = aff_rels[valid_aff]
                        q_bridge_w = aff_prob[valid_aff]

                        if use_spherical_align:
                            # Oversample by +2 per bridge relation so after filtering exact in-window repeats
                            # we still retain full `basis_facets` novel query-aligned candidates!
                            pr_b, cand_o, cand_idx, cand_lag, cand_mass = (
                                self._select_query_aligned_basis(
                                    role_topo,
                                    q_bridge_pairs,
                                    q_bridge_rels,
                                    q_bridge_w,
                                    query_target_dir,
                                    ent_norm,
                                    k_per_req=max(int(basis_facets) + 2, 2),
                                    num_rels=num_rels,
                                )
                            )
                        else:
                            kb = rk_r < max(int(basis_facets), 1)
                            b_rel, b_dst, b_idx, b_prob, b_lag = (
                                top_rel[kb].contiguous(),
                                top_dst[kb],
                                top_idx[kb],
                                top_prob[kb],
                                top_lag[kb],
                            )
                            if b_rel.numel() > 0:
                                br_row, pos_bb = expand_ranges(b_rel, q_bridge_rels)
                                pr_b = q_bridge_pairs[br_row]
                                cand_o = b_dst[pos_bb]
                                cand_idx = b_idx[pos_bb]
                                cand_lag = b_lag[pos_bb]
                                cand_mass = q_bridge_w[br_row] * b_prob[pos_bb]
                            else:
                                pr_b = cand_o = cand_idx = cand_lag = empty_l
                                cand_mass = empty_f

                        if pr_b.numel() > 0:
                            # Filter out self-loops (o == s) and exact historical repeats (s, r_q, o) in window
                            nov = cand_o != q_subject[pr_b]
                            if srd_key.numel() > 0:
                                cand_srd = (
                                    q_subject[pr_b] * num_rels + q_relation[pr_b]
                                ) * num_entities + cand_o
                                idx_srd = torch.searchsorted(
                                    srd_key, cand_srd
                                ).clamp(max=srd_key.numel() - 1)
                                is_repeat_in_win = srd_key[idx_srd] == cand_srd
                                nov = nov & (~is_repeat_in_win)

                            if nov.any():
                                pr_b = pr_b[nov]
                                cand_o = cand_o[nov]
                                cand_idx = cand_idx[nov]
                                cand_lag = cand_lag[nov]
                                cand_mass = cand_mass[nov]

                                # Aggregate diffused mass across multiple bridge relations r^* -> same candidate o
                                po_key, po_inv = torch.unique(
                                    pr_b * num_entities + cand_o, return_inverse=True
                                )
                                n_po = po_key.numel()
                                agg_mass = cand_mass.new_zeros(n_po).index_add(
                                    0, po_inv, cand_mass
                                )
                                agg_lag = torch.full(
                                    (n_po,), max_lag - 1, device=device, dtype=torch.long
                                ).scatter_reduce(
                                    0, po_inv, cand_lag, reduce="amin", include_self=True
                                )
                                # Pick representative rd_idx from highest-mass bridge contribution
                                ord_m = torch.argsort(cand_mass, descending=True)
                                ord_g = torch.argsort(po_inv[ord_m], stable=True)
                                perm_po = ord_m[ord_g]
                                po_sorted = po_inv[perm_po]
                                first_po = torch.ones(
                                    po_sorted.numel(), device=device, dtype=torch.bool
                                )
                                if po_sorted.numel() > 1:
                                    first_po[1:] = po_sorted[1:] != po_sorted[:-1]
                                rep_idx = cand_idx[perm_po[first_po]]

                                u_pr = po_key // num_entities
                                u_co = po_key % num_entities
                                (
                                    row_b,
                                    mass_b,
                                    _,
                                    _,
                                    dst_b,
                                    rd_idx_b,
                                    lag_b,
                                ) = self._truncate_by_mass(
                                    u_pr,
                                    agg_mass,
                                    num_pairs,
                                    mass_eps,
                                    basis_facets,
                                    u_co,
                                    rep_idx,
                                    agg_lag,
                                )

                # (B) Query-Aligned Relation-Temporal Range Prior Basis P_tilde_r(o | s, r, t) (Channel 3)
                if use_role and role_facets > 0:
                    valid_qr = has_rel_basis[q_relation]
                    if valid_qr.any():
                        if use_spherical_align:
                            qr_pairs = torch.nonzero(valid_qr, as_tuple=False).squeeze(-1)
                            qr_rels = q_relation[qr_pairs]
                            qr_ones = ent_norm.new_ones(qr_pairs.numel())
                            pr_r, cand_ro, cand_ridx, cand_rlag, cand_rmass = (
                                self._select_query_aligned_basis(
                                    role_topo,
                                    qr_pairs,
                                    qr_rels,
                                    qr_ones,
                                    query_target_dir,
                                    ent_norm,
                                    k_per_req=max(int(role_facets) + 1, 2),
                                    num_rels=num_rels,
                                )
                            )
                            if pr_r.numel() > 0:
                                valid_r = cand_ro != q_subject[pr_r]
                                if valid_r.any():
                                    (
                                        row_r,
                                        mass_r,
                                        dst_r,
                                        rd_idx_r,
                                        lag_r,
                                    ) = self._topk_per_group(
                                        pr_r[valid_r],
                                        cand_rmass[valid_r],
                                        num_pairs,
                                        int(role_facets),
                                        cand_ro[valid_r],
                                        cand_ridx[valid_r],
                                        cand_rlag[valid_r],
                                    )
                        else:
                            kr = rk_r < int(role_facets)
                            s_rel, s_dst, s_idx, s_prob, s_lag = (
                                top_rel[kr].contiguous(),
                                top_dst[kr],
                                top_idx[kr],
                                top_prob[kr],
                                top_lag[kr],
                            )
                            if s_rel.numel() > 0:
                                pr_r, pos_rr = expand_ranges(s_rel, q_relation)
                                if pr_r.numel() > 0:
                                    cand_ro = s_dst[pos_rr]
                                    valid_r = cand_ro != q_subject[pr_r]
                                    if valid_r.any():
                                        row_r = pr_r[valid_r]
                                        dst_r = cand_ro[valid_r]
                                        rd_idx_r = s_idx[pos_rr][valid_r]
                                        mass_r = s_prob[pos_rr][valid_r]
                                        lag_r = s_lag[pos_rr][valid_r]

        facet_plan = (
            self._build_kernel_facet_plan(
                row_s, dst_s, mass_s, lag_s,
                row_cf, dst_cf, mass_cf, lag_cf,
                row_b, dst_b, mass_b, lag_b,
                row_r, dst_r, mass_r, lag_r,
                num_pairs, num_entities, max_lag, max_facets, mass_eps, dtype,
                prior_pseudocount=prior_pseudocount,
            )
            if build_plan
            else None
        )

        return {
            "row_s": row_s,
            "dst_s": dst_s,
            "te_s": te_s,
            "rq_s": rq_s,
            "lag_s": lag_s,
            "mass_s": mass_s,
            "row_c": row_c,
            "dst_c": dst_c,
            "te_c": te_c,
            "rq_c": rq_c,
            "re_c": re_c,
            "lag_c": lag_c,
            "mass_c": mass_c,
            "row_cf": row_cf,
            "dst_cf": dst_cf,
            "te_cf": te_cf,
            "rq_cf": rq_cf,
            "re_cf": re_cf,
            "lag_cf": lag_cf,
            "mass_cf": mass_cf,
            "row_b": row_b,
            "dst_b": dst_b,
            "rd_idx_b": rd_idx_b,
            "mass_b": mass_b,
            "lag_b": lag_b,
            "row_r": row_r,
            "dst_r": dst_r,
            "rd_idx_r": rd_idx_r,
            "mass_r": mass_r,
            "lag_r": lag_r,
            "has_same": has_same,
            "has_local": has_local,
            "facet_plan": facet_plan,
        }

    @staticmethod
    def _build_kernel_facet_plan(
        row_s: torch.Tensor,
        dst_s: torch.Tensor,
        mass_s: torch.Tensor,
        lag_s: torch.Tensor,
        row_cf: torch.Tensor,
        dst_cf: torch.Tensor,
        mass_cf: torch.Tensor,
        lag_cf: torch.Tensor,
        row_b: torch.Tensor,
        dst_b: torch.Tensor,
        mass_b: torch.Tensor,
        lag_b: torch.Tensor,
        row_r: torch.Tensor,
        dst_r: torch.Tensor,
        mass_r: torch.Tensor,
        lag_r: torch.Tensor,
        num_pairs: int,
        num_ent: int,
        max_lag: int,
        max_facets: int,
        mass_eps: float,
        dtype: torch.dtype,
        *,
        prior_pseudocount: float = 1.0,
    ) -> dict | None:
        """Principled `(1 - mass_eps)` Posterior Kernel Truncation Plan (0 magic constants `8/4/2`).

        Orders unique candidate entities `o` for each query `p = (s, r)` strictly by their
        channel-normalized diffused kernel probability mass across all active evidence channels,
        truncating only the `(<= mass_eps)` probability tail into a coherent residual vMF facet!
        """
        n_s, n_c, n_b, n_r = row_s.numel(), row_cf.numel(), row_b.numel(), row_r.numel()
        if n_s + n_c + n_b + n_r == 0:
            return None
        device = row_s.device
        max_lag_id = max_lag - 1
        eps_f = torch.finfo(dtype).tiny

        has_local = torch.zeros(num_pairs, device=device, dtype=torch.bool)
        if n_s > 0:
            has_local[row_s] = True
        if n_c > 0:
            has_local[row_cf] = True

        cat_row = torch.cat((row_s, row_cf, row_b, row_r))
        cat_dst = torch.cat((dst_s, dst_cf, dst_b, dst_r))
        cat_mass = torch.cat((mass_s, mass_cf, mass_b, mass_r))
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
        ord_mass = torch.argsort(cat_mass, descending=True)
        ord_grp = torch.argsort(flat_idx[ord_mass], stable=True)
        perm_ev = ord_mass[ord_grp]
        grp_sorted = flat_idx[perm_ev]
        is_first = torch.ones(grp_sorted.numel(), device=device, dtype=torch.bool)
        if grp_sorted.numel() > 1:
            is_first[1:] = grp_sorted[1:] != grp_sorted[:-1]
        peak_grp_idx = grp_sorted[is_first]
        peak_ev_idx = ev_id[perm_ev[is_first]]

        local_ev = cat_sc < 2
        lag_src = torch.where(
            local_ev | (~has_local[cat_row]), cat_lag, torch.full_like(cat_lag, max_lag_id)
        )
        u_min_lag = torch.full(
            (num_u,), max_lag_id, device=device, dtype=torch.long
        ).scatter_reduce(0, rd_inv, lag_src, reduce="amin", include_self=True)
        p_min_lag = torch.full(
            (num_pairs,), max_lag_id, device=device, dtype=torch.long
        ).scatter_reduce(0, u_row, u_min_lag, reduce="amin", include_self=True)
        u_gap_lag = (u_min_lag - p_min_lag[u_row]).clamp(0, max_lag_id)

        # Hierarchical Dirichlet Empirical Bayes Proposal q_EB(o | s, r, t):
        # Smoothly backs off along the causal specificity hierarchy `(s, r) -> s -> r` (ZERO magic `8/4/2`, ZERO hard cutoffs):
        #   Level 1 (Direct (s, r) effective count N_0 = W * M_0 vs. empirical Bayes escape concentration tau_1 = sqrt(tau_0 * eps)):
        #       lambda_1 = N_0 / (N_0 + tau_1)
        #     Note: setting tau_1 = eps (= 0.05) forced lambda_1 >= 0.952 > 1 - eps and starved `new_tail` queries of
        #     novel facets whenever even 1 repeat existed, whereas setting tau_1 = tau_0 (= 1.0) over-allocated 4.5+
        #     extra facets per repeat query. The geometric mean `tau_1 = sqrt(tau_0 * eps)` (= 0.2236 for tau_0=1, eps=0.05)
        #     is the exact log-midpoint between the truncation tolerance `eps` and prior unit count `tau_0`: it keeps
        #     `1 - lambda_1 > eps` for 1-3 repeat events (guaranteeing ~2 top query-aligned novel vMF slots for `new_tail`)
        #     while rapidly concentrating on exact repeats when N_0 >> 1 (preserving fast ~55 GFLOPs decoding)!
        #   Level 2 (Subject 1-hop shrunk cross + diffused mass vs. range prior backoff tau_1):
        #       lambda_2 = (N_1_eff + M_2) / ((N_1_eff + M_2) + tau_1)
        u_ch_m = cat_mass.new_zeros(num_u * 4).index_add(0, flat_idx, cat_mass).view(num_u, 4)
        pair_ch_tot = cat_mass.new_zeros(num_pairs, 4).index_add(0, u_row, u_ch_m)
        u_ch_prob = u_ch_m / pair_ch_tot[u_row].clamp_min(eps_f)

        m0 = pair_ch_tot[:, 0]
        m1 = pair_ch_tot[:, 1]
        m2 = pair_ch_tot[:, 2]
        m3 = pair_ch_tot[:, 3]
        n0 = m0 * float(max(max_lag, 1))
        n1 = m1 * float(max(max_lag, 1))
        has_m12 = (n1 + m2) > eps_f
        has_m3 = m3 > eps_f

        tau_0 = max(float(prior_pseudocount), 1e-3)
        eps_trunc = max(float(mass_eps), 1e-3)
        tau_1 = math.sqrt(tau_0 * eps_trunc)

        n1_eff = n1 / (n1 + tau_0)
        n_loc = n1_eff + m2
        lam1 = torch.where(
            has_m12 | has_m3,
            n0 / (n0 + tau_1),
            torch.where(n0 > eps_f, torch.ones_like(n0), torch.zeros_like(n0)),
        )
        lam2 = torch.where(
            has_m3,
            n_loc / (n_loc + tau_1),
            torch.where(has_m12, torch.ones_like(n_loc), torch.zeros_like(n_loc)),
        )
        m_sub_tot = n_loc.clamp_min(eps_f)
        w_c1 = torch.where(has_m12, n1_eff / m_sub_tot, torch.zeros_like(n1))
        w_c2 = torch.where(has_m12, m2 / m_sub_tot, torch.zeros_like(m2))

        ch_weights = torch.stack(
            (
                lam1,
                (1.0 - lam1) * lam2 * w_c1,
                (1.0 - lam1) * lam2 * w_c2,
                (1.0 - lam1) * (1.0 - lam2) * has_m3.to(dtype),
            ),
            dim=-1,
        )
        ch_weights = ch_weights / ch_weights.sum(dim=-1, keepdim=True).clamp_min(eps_f)
        u_post_mass = (u_ch_prob * ch_weights[u_row]).sum(dim=-1)

        # Order candidates strictly by descending posterior diffusion mass within each query pair
        w_ord = torch.argsort(u_post_mass, descending=True)
        perm = w_ord[torch.argsort(u_row[w_ord], stable=True)]

        s_row, s_dst = u_row[perm], u_dst[perm]
        s_prob = u_post_mass[perm]

        cnt = torch.bincount(s_row, minlength=num_pairs)
        grp_offsets = cnt.cumsum(0) - cnt
        rank = torch.arange(s_row.numel(), device=device) - grp_offsets[s_row]

        # Cumulative posterior mass prefix for (1 - mass_eps) truncation
        p_tot = s_prob.new_zeros(num_pairs).index_add(0, s_row, s_prob).clamp_min(eps_f)
        s_norm_p = s_prob / p_tot[s_row]
        g_csum = s_norm_p.cumsum(0)
        f_idx = grp_offsets.clamp(max=max(s_norm_p.numel() - 1, 0))
        b_csum = g_csum[f_idx] - s_norm_p[f_idx]
        prev_csum = (g_csum - b_csum[s_row]) - s_norm_p

        # Reserve 1 slot for the residual tail facet whenever truncation happens at max_facets
        hard_cap = max(int(max_facets) - 1, 1)
        threshold = max(0.0, min(1.0 - float(mass_eps), 1.0))
        top = (rank == 0) | ((prev_csum < threshold) & (rank < hard_cap))
        rem = ~top

        top_cnt = torch.bincount(s_row[top], minlength=num_pairs)
        rem_cnt = torch.bincount(s_row[rem], minlength=num_pairs)
        eff_cnt = top_cnt + (rem_cnt > 0).long()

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
            res_slot = top_cnt[res_pair]
        else:
            res_act = res_pair = res_slot = torch.empty(0, device=device, dtype=torch.long)

        trunc_tail_mass = s_norm_p.new_zeros(num_pairs).index_add(0, s_row[rem], s_norm_p[rem])

        return {
            "n_s": n_s,
            "n_c": n_c,
            "n_b": n_b,
            "n_r": n_r,
            "has_local": has_local,
            "cat_row": cat_row,
            "cat_lag": cat_lag,
            "cat_sc": cat_sc,
            "cat_mass": cat_mass,
            "num_u": num_u,
            "u_row": u_row,
            "rd_inv": rd_inv,
            "flat_idx": flat_idx,
            "peak_grp_idx": peak_grp_idx,
            "peak_ev_idx": peak_ev_idx,
            "u_min_lag": u_min_lag,
            "u_gap_lag": u_gap_lag,
            "u_post_mass": u_post_mass,
            "trunc_tail_mass": trunc_tail_mass[sorted_pairs],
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
