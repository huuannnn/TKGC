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
    """Relation-Transition Kernel Basis Index (`O(|E_K| + U_K log U_K)`, zero k-hop graph walks).

    Mathematical Formulation:
    -------------------------
    1. **Causal Boundary-Continued Available-Relation Target Distribution (`R_avail(t)`)**:
       For each relation `r'`, combine in-window kernel evidence
       `M_{r'}^{(K)}(o | t) = sum_{e=(*, r', o, tau) in H_K} K_{r'}(tau | t)` (`Z_{r'}^{(K)}(t) = sum_o M_{r'}^{(K)}(o | t)`)
       with the strictly causal pre-window empirical target distribution `P_{r'}^{(< t_win)}(o)` (`t_win` = start of the
       `K`-snapshot window, zero overlap with `[t_win, t)`) continued via the neural boundary kernel weight `K_{r'}(0 | t)`:
           `M_{r'}(o | t) = M_{r'}^{(K)}(o | t) + Z_tilde_{r'}(t) * K_{r'}(0 | t) * P_{r'}^{(< t_win)}(o)`,
       where `Z_tilde_{r'}(t) = Z_{r'}^{(K)}(t)` if `Z_{r'}^{(K)}(t) > 0` else `1` when `r'` occurred in `< t_win` (`0` otherwise).
       Defining `Z_{r'}(t) = sum_{o in E} M_{r'}(o | t)` and `R_avail(t) = {r' : Z_{r'}(t) > 0}`,
       the target distribution is defined strictly for `r' in R_avail(t)`:
           `P_{r'}(o | t) = M_{r'}(o | t) / Z_{r'}(t)`.
    2. **Conditional `(1 - epsilon)`-Mass Truncation (`_truncate_by_mass`)**:
       For `r' in R_avail(t)`, retains the minimal positive-mass prefix `B_{r'}` reaching `1 - epsilon`
       cumulative mass (bounded by `max_support`), renormalizing into:
           `P_tilde_{r'}(o | t) = P_{r'}(o | t) 1[o in B_{r'}] / P_{r'}(B_{r'})`
       with exact conditional total-variation error:
           `||P_{r'} - P_tilde_{r'}||_TV = 1 - P_{r'}(B_{r'}) = eps_tilde_{r'}`.
    3. **Repeat-Subspace Orthogonal Tangential Exponential Tilting with TV Bound**:
       Because novel-only channels (`Peer Bridge` and `Range`) explicitly exclude in-window repeat targets
       `O_{s,r}^{(K)}(t)`, queries are tilted by the repeat-orthogonal natural parameter `eta_perp(q) in R^d`
       (`beta_{q,perp} = ||eta_perp(q)||_2`, reducing identically to `eta_0(q)` when `O_{s,r}^{(K)}(t) = empty`).
       Using `T_avail(r, r' | t)` renormalized strictly over `r' in R_avail(t)` (when non-empty), candidates in
       `B_{r^*}` are reweighted via `w_q(o) = exp(<eta_perp(q), e_hat_o(t)> / sqrt(d))`, matching `ConvTransE`'s
       exact `1 / sqrt(d)` natural-parameter scaling and satisfying:
           `||P_{q, r^*} - P_tilde_{q, r^*}||_TV <= (eps_tilde_{r^*} * exp(2 * beta_{q,perp})) / ((1 - eps_tilde_{r^*}) + eps_tilde_{r^*} * exp(2 * beta_{q,perp}))`.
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
        """Conditional `(1 - mass_eps)` truncation strictly on positive-mass support (`Z_g > 0`).

        Filters out any non-positive mass entries first so `Z_g = sum_{i in g} m_i > 0` holds
        strictly for every active group, retains the minimal prefix reaching `1 - mass_eps`
        (bounded by `max_k`), and returns **renormalized** probabilities `p_tilde_keep` summing
        to `1.0` per active group along with truncated `tail_mass = 1 - P_g(B_g) in [0, 1)`.
        """
        if group_ids.numel() == 0:
            empty_l = group_ids.new_empty(0)
            empty_f = masses.new_empty(0)
            tail = masses.new_zeros(num_groups)
            return (empty_l, empty_f, empty_f, tail, *(pl.new_empty(0) for pl in payloads))

        pos = masses > 0
        if not pos.any():
            empty_l = group_ids.new_empty(0)
            empty_f = masses.new_empty(0)
            tail = masses.new_zeros(num_groups)
            return (empty_l, empty_f, empty_f, tail, *(pl.new_empty(0) for pl in payloads))

        group_ids = group_ids[pos]
        masses = masses[pos]
        payloads = tuple(pl[pos] for pl in payloads)

        o1 = torch.argsort(masses, descending=True)
        o2 = torch.argsort(group_ids[o1], stable=True)
        perm = o1[o2]

        g = group_ids[perm].contiguous()
        m = masses[perm]

        cnt = torch.bincount(g, minlength=num_groups)
        grp_offsets = cnt.cumsum(0) - cnt
        rank = torch.arange(g.numel(), device=g.device) - grp_offsets[g]

        # Every group appearing in `g` has at least one strictly positive entry (`grp_tot[g] > 0`)
        grp_tot = m.new_zeros(num_groups).index_add(0, g, m)
        p = m / grp_tot[g]

        global_csum = p.cumsum(0)
        first_idx = grp_offsets.clamp(max=max(p.numel() - 1, 0))
        base_csum = global_csum[first_idx] - p[first_idx]
        grp_csum = global_csum - base_csum[g]
        prev_csum = grp_csum - p

        threshold = max(0.0, min(1.0 - float(mass_eps), 1.0))
        keep = (rank == 0) | ((prev_csum < threshold) & (rank < int(max_k)))

        g_keep = g[keep].contiguous()
        m_keep = m[keep]
        p_raw_keep = p[keep]
        kept_prob = p.new_zeros(num_groups).index_add(0, g_keep, p_raw_keep)
        # Renormalize strictly over B_g so sum_{o in B_g} P_tilde_g(o) == 1.0 identically
        p_tilde_keep = p_raw_keep / kept_prob[g_keep]

        has_any = cnt > 0
        tail_mass = torch.where(has_any, (1.0 - kept_prob).clamp(0.0, 1.0), p.new_zeros(num_groups))

        return (
            g_keep,
            m_keep,
            p_tilde_keep,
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

            # 2. Structural unique (r, o) grouping (unifying K-window + strictly causal `< t_win` out-of-window range)
            #    + Bipartite (s, r, o) Peer Co-Transition Index (cached across epochs!)
            rd_struct = None
            peer_struct = None
            prior_range_struct = None
            if (use_role or use_basis) and (rel.numel() > 0 or len(snapshots) > 0):
                first_snap = snapshots[0] if len(snapshots) > 0 else None
                cutoff_snap = getattr(first_snap, "snapshot_idx", 0) if first_snap is not None else 0
                c_idx = getattr(first_snap, "causal_range_index", None) if first_snap is not None else None

                p_ro_keys = torch.empty(0, device=device, dtype=torch.long)
                p_ro_cnts = torch.empty(0, device=device, dtype=dtype)
                if c_idx is not None and int(cutoff_snap) > 0:
                    ro_ends = torch.searchsorted(
                        c_idx["ev_combo"], c_idx["ro_base"] + int(cutoff_snap)
                    )
                    raw_cnts = ro_ends - c_idx["ro_starts"]
                    pos_prior = raw_cnts > 0
                    if bool(pos_prior.any().item()):
                        p_rel = c_idx["u_rel"][pos_prior].to(device=device)
                        p_dst = c_idx["u_dst"][pos_prior].to(device=device)
                        p_ro_keys = p_rel * num_entities + p_dst
                        p_ro_cnts = raw_cnts[pos_prior].to(device=device, dtype=dtype)

                rd_key_win = (
                    rel * num_entities + dst
                    if rel.numel() > 0
                    else torch.empty(0, device=device, dtype=torch.long)
                )
                if rd_key_win.numel() > 0 or p_ro_keys.numel() > 0:
                    all_ro_keys = (
                        torch.cat((rd_key_win, p_ro_keys))
                        if p_ro_keys.numel() > 0
                        else rd_key_win
                    )
                    rd_key = torch.unique(all_ro_keys)
                    n_u = rd_key.numel()
                    rd_inv = (
                        torch.searchsorted(rd_key, rd_key_win)
                        if rd_key_win.numel() > 0
                        else torch.empty(0, device=device, dtype=torch.long)
                    )
                    rd_lag = torch.full(
                        (n_u,), max_lag - 1, device=device, dtype=torch.long
                    )
                    if rd_inv.numel() > 0:
                        rd_lag.scatter_reduce_(0, rd_inv, lag_step, reduce="amin", include_self=True)
                    u_rel, u_dst = rd_key // num_entities, rd_key % num_entities
                    rd_struct = (n_u, rd_inv, u_rel, u_dst, rd_lag)

                    if p_ro_keys.numel() > 0:
                        p_uidx = torch.searchsorted(rd_key, p_ro_keys)
                        prior_cnt_u = p_ro_cnts.new_zeros(n_u).index_add(0, p_uidx, p_ro_cnts)
                        prior_rel_tot = p_ro_cnts.new_zeros(num_rels).index_add(0, u_rel, prior_cnt_u)
                        has_prior_r = prior_rel_tot[u_rel] > 0
                        prior_prob_u = torch.where(
                            has_prior_r,
                            prior_cnt_u / prior_rel_tot[u_rel].clamp_min(torch.finfo(dtype).tiny),
                            torch.zeros_like(prior_cnt_u),
                        )
                        prior_range_struct = (prior_prob_u, prior_rel_tot > 0)

                # Unique (s, r, o) bipartite edges within window K for 3-hop peer co-action:
                #   (s, r) --[anchor x]--> (r, x) --[peer s' != s]--> (s', r) --[novel o]--> o
                if rel.numel() > 0 and rd_struct is not None:
                    sr_each = src * num_rels + rel
                    sro_each = sr_each * num_entities + dst
                    u_sro, sro_inv = torch.unique(sro_each, return_inverse=True)
                    n_sro = u_sro.numel()
                    u_sr = u_sro // num_entities
                    u_s = u_sr // num_rels
                    u_r = u_sr % num_rels
                    u_o = u_sro % num_entities
                    u_ro = u_r * num_entities + u_o
                    u_rd_idx = torch.searchsorted(rd_key, u_ro).clamp(max=max(n_u - 1, 0))
                    u_min_lag = torch.full(
                        (n_sro,), max_lag - 1, device=device, dtype=torch.long
                    ).scatter_reduce(0, sro_inv, lag_step, reduce="amin", include_self=True)
                    _, u_ro_grp = torch.unique(u_ro, return_inverse=True)
                    _, u_sr_grp = torch.unique(u_sr, return_inverse=True)
                    peer_struct = {
                        "n_sro": n_sro,
                        "sro_inv": sro_inv,
                        "u_sro": u_sro,
                        "u_sr": u_sr,
                        "u_s": u_s,
                        "u_r": u_r,
                        "u_o": u_o,
                        "u_ro": u_ro,
                        "u_rd_idx": u_rd_idx,
                        "u_min_lag": u_min_lag,
                        "u_ro_grp": u_ro_grp,
                        "u_sr_grp": u_sr_grp,
                        "n_ro_grp": int(u_ro_grp.max().item()) + 1 if n_sro > 0 else 0,
                        "n_sr_grp": int(u_sr_grp.max().item()) + 1 if n_sro > 0 else 0,
                    }

            topo = {
                "hist_sig": hist_sig,
                "events": events,
                "has_any_rel": bool(rel.numel() > 0 or prior_range_struct is not None),
                "lag_step": lag_step,
                "srd_key": srd_key,
                "src_order": src_order,
                "src_sorted": src_sorted,
                "rd_struct": rd_struct,
                "prior_range_struct": prior_range_struct,
                "peer_struct": peer_struct,
            }
            if cacheable:
                self._win_cache[sig] = (tuple(weakref.ref(g.edge_attr) for g in snapshots), topo)
                while len(self._win_cache) > self.max_entries:
                    self._win_cache.popitem(last=False)

        # 3. Evaluate exact Relation-Temporal Target Measure combining K-window kernel evidence
        #    with strictly causal (< t_win) out-of-window historical range weighted by K_r(tau = 0 | t),
        #    followed by principled (1 - mass_eps) probability-mass truncation!
        role_topo = None
        rd_struct = topo["rd_struct"]
        prior_range_struct = topo.get("prior_range_struct")
        if rd_struct is not None:
            n_u, rd_inv, u_rel, u_dst, rd_lag = rd_struct
            _, rel, _, tau = topo["events"]
            if kernel is not None:
                k_to = kernel.to(dtype)
                edge_mass = k_to[rel, tau] if rel.numel() > 0 else k_to.new_empty(0)
                oldest_k = k_to[:, 0]
            else:
                inv_win = 1.0 / float(max(window, 1))
                edge_mass = (
                    ((tau.to(dtype) + 1.0) * inv_win) / float(max(window, 1))
                    if rel.numel() > 0
                    else torch.empty(0, device=device, dtype=dtype)
                )
                oldest_k = torch.full((num_rels,), inv_win / float(max(window, 1)), device=device, dtype=dtype)

            rd_win_mass = oldest_k.new_zeros(n_u)
            if rd_inv.numel() > 0:
                rd_win_mass.index_add_(0, rd_inv, edge_mass)
            rel_win_mass = oldest_k.new_zeros(num_rels).index_add(0, u_rel, rd_win_mass)

            prior_prob_u = None
            prior_rel_scale = None
            if prior_range_struct is not None:
                prior_prob_u, prior_has_r = prior_range_struct
                # Neural boundary continuation mass: for relations active in K, scale by Z_r^{(K)}(t) * K_r(0 | t);
                # for relations absent from K-window (`rel_win_mass == 0`) but observed `< t_win`, use `K_r(0 | t)`.
                base_rel_scale = torch.where(rel_win_mass > 0, rel_win_mass * oldest_k, oldest_k)
                prior_rel_scale = torch.where(prior_has_r, base_rel_scale, torch.zeros_like(base_rel_scale))
                rd_mass = rd_win_mass + prior_rel_scale[u_rel] * prior_prob_u
            else:
                rd_mass = rd_win_mass

            rel_total_mass = oldest_k.new_zeros(num_rels).index_add(0, u_rel, rd_mass)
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
            avail_rel_mask = (cnt_top > 0) & (rel_total_mass > 0)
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
                "prior_prob_u": prior_prob_u,
                "rel_total_mass": rel_total_mass,
                "rel_tail_mass": rel_tail_mass,
                "avail_rel_mask": avail_rel_mask,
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

        # 4. Build Kernel-Weighted Bipartite Peer Co-Transition Tables for 3-hop Collaborative Induction
        peer_topo = None
        peer_struct = topo.get("peer_struct")
        if use_basis and peer_struct is not None and role_topo is not None and peer_struct["n_sro"] > 0:
            n_sro = peer_struct["n_sro"]
            sro_inv = peer_struct["sro_inv"]
            _, rel_ev, _, tau_ev = topo["events"]
            if kernel is not None:
                ev_w = kernel[rel_ev, tau_ev].to(dtype)
            else:
                inv_win = 1.0 / float(max(window, 1))
                ev_w = ((tau_ev.to(dtype) + 1.0) * inv_win) / float(max(window, 1))

            sro_mass = ev_w.new_zeros(n_sro).index_add(0, sro_inv, ev_w)
            u_ro_grp = peer_struct["u_ro_grp"]
            u_sr_grp = peer_struct["u_sr_grp"]
            n_ro_grp = peer_struct["n_ro_grp"]
            n_sr_grp = peer_struct["n_sr_grp"]

            # Principled (1 - mass_eps) probability-mass truncation using existing `max_basis_per_rel`
            # (ZERO hardcoded degree caps; `_truncate_by_mass` normalizes by full unpruned Z_{r,x} and Z_{s',r}
            #  first and returns exact renormalized conditional distributions summing to 1.0 per group):
            _, _, ro_p_keep, _, ro_key_keep, ro_s_keep = self._truncate_by_mass(
                u_ro_grp,
                sro_mass,
                n_ro_grp,
                mass_eps,
                max_basis_per_rel,
                peer_struct["u_ro"],
                peer_struct["u_s"],
            )
            _, _, sr_p_keep, _, sr_key_keep, sr_o_keep, sr_rd_keep, sr_lag_keep = self._truncate_by_mass(
                u_sr_grp,
                sro_mass,
                n_sr_grp,
                mass_eps,
                max_basis_per_rel,
                peer_struct["u_sr"],
                peer_struct["u_o"],
                peer_struct["u_rd_idx"],
                peer_struct["u_min_lag"],
            )

            peer_topo = {
                "ro_keys": ro_key_keep.contiguous(),
                "ro_peer_s": ro_s_keep,
                "ro_peer_prob": ro_p_keep,
                "sr_keys": sr_key_keep.contiguous(),
                "sr_obj": sr_o_keep,
                "sr_obj_prob": sr_p_keep,
                "sr_rd_idx": sr_rd_keep,
                "sr_lag": sr_lag_keep,
            }

        return {**topo, "role_topo": role_topo, "peer_topo": peer_topo}

    @staticmethod
    def _select_query_aligned_basis(
        role_topo: dict,
        req_pairs: torch.Tensor,
        req_rels: torch.Tensor,
        req_weights: torch.Tensor,
        query_eta: torch.Tensor,
        ent_norm: torch.Tensor,
        k_per_req: int,
        num_rels: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exponentially Tilted Query-Aligned Basis Retrieval in tiled `O(|P| * M * B_r)` batched GEMM.

        Given truncated relation target prior `P_tilde_{r^*}(o | t)` over `o in B_{r^*}` and repeat-orthogonal
        query natural parameter `eta_perp(p) in R^d`, tilts `P_tilde_{r^*}` by the canonical inner product
        `<eta_perp(p), e_hat_o(t)> / sqrt(d)`:
            `log w(o | p, r^*) = log P_tilde_{r^*}(o | t) + <eta_perp(p), e_hat_o(t)> / sqrt(d)`
        and returns the top-`k_per_req` tilted basis candidates, their normalized tilted probabilities,
        and their structural prior weights `req_weights * P_tilde_{r^*}(o | t)` for differentiable tilting.
        """
        device = req_pairs.device
        dtype = ent_norm.dtype
        eps_f = torch.finfo(dtype).tiny
        n_req = req_pairs.numel()
        if n_req == 0 or k_per_req <= 0 or role_topo["max_cnt_top"] == 0:
            empty_l = torch.empty(0, device=device, dtype=torch.long)
            empty_f = torch.empty(0, device=device, dtype=dtype)
            return empty_l, empty_l, empty_l, empty_l, empty_f, empty_f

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
            rel_logp_pad = ent_norm.new_full((num_rels, b_max), -torch.inf)
            rel_dst_pad[top_rel, rk_top] = role_topo["top_dst"]
            rel_idx_pad[top_rel, rk_top] = role_topo["top_idx"]
            rel_lag_pad[top_rel, rk_top] = role_topo["top_lag"]
            rel_logp_pad[top_rel, rk_top] = role_topo["top_prob"].to(dtype).clamp_min(eps_f).log()
            pad_tables = (rel_dst_pad, rel_idx_pad, rel_lag_pad, rel_logp_pad)
            role_topo["_pad_tables"] = pad_tables
        else:
            rel_dst_pad, rel_idx_pad, rel_lag_pad, rel_logp_pad = pad_tables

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
        q_tiled[flat_tile_id, slot_in_tile] = query_eta[ord_pairs].to(dtype)
        req_idx_tiled = torch.full((total_tiles, q_tile), -1, device=device, dtype=torch.long)
        req_idx_tiled[flat_tile_id, slot_in_tile] = torch.arange(n_req, device=device)

        out_pr, out_dst, out_idx, out_lag, out_mass, out_prior = [], [], [], [], [], []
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
            post_prob = torch.softmax(log_post, dim=-1)

            tk = min(int(k_per_req), hi)
            top_p, top_pos = torch.topk(post_prob, k=tk, dim=-1)
            valid_slot = (req_idx_tiled[m][:, :, None] >= 0) & (
                top_pos < tile_bcnt[m][:, None, None]
            ) & (top_p > eps_f)
            if not valid_slot.any():
                continue

            req_ord_sel = req_idx_tiled[m][:, :, None].expand(-1, -1, tk)[valid_slot]
            dst_sel = dst_sub[:, None, :].expand(-1, q_tile, -1).gather(-1, top_pos)[valid_slot]
            idx_sel = idx_sub[:, None, :].expand(-1, q_tile, -1).gather(-1, top_pos)[valid_slot]
            lag_sel = lag_sub[:, None, :].expand(-1, q_tile, -1).gather(-1, top_pos)[valid_slot]
            prior_p_sel = logp_sub.exp()[:, None, :].expand(-1, q_tile, -1).gather(-1, top_pos)[valid_slot]
            prob_sel = top_p[valid_slot]

            out_pr.append(ord_pairs[req_ord_sel])
            out_dst.append(dst_sel)
            out_idx.append(idx_sel)
            out_lag.append(lag_sel)
            out_mass.append(ord_weights[req_ord_sel] * prob_sel)
            out_prior.append(ord_weights[req_ord_sel] * prior_p_sel)

        if not out_pr:
            empty_l = torch.empty(0, device=device, dtype=torch.long)
            empty_f = torch.empty(0, device=device, dtype=dtype)
            return empty_l, empty_l, empty_l, empty_l, empty_f, empty_f

        return (
            torch.cat(out_pr),
            torch.cat(out_dst),
            torch.cat(out_idx),
            torch.cat(out_lag),
            torch.cat(out_mass),
            torch.cat(out_prior),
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
        rel_transition_avail: torch.Tensor | None = None,
        query_eta: torch.Tensor | None = None,
        query_target_dir: torch.Tensor | None = None,
        ent_norm: torch.Tensor | None = None,
        mass_eps: float = 0.05,
        diffused_rel_topk: int = 3,
        use_cross: bool = True,
        use_basis: bool = True,
        use_role: bool = True,
        build_plan: bool = True,
    ) -> dict:
        """Retrieve candidate entities across 4 temporal evidence channels (`0` k-hop entity walks).

        Channels:
          - Channel 0 (`same`): Direct 1-hop same-relation events `(s, r, o, tau)` weighted by `K_r(tau | t)`.
          - Channel 1 (`cross`): Direct 1-hop cross-relation events `(s, r', o, tau)` (`r' != r`) weighted by
            `sqrt(K_r(tau | t) * K_{r'}(tau | t)) * T(r, r')`.
          - Channel 2 (`bridge` / `peer`): Kernel-weighted Bipartite Peer Co-Transition Bridge
            `(s, r') --[anchor x]--> (r', x) --[peer s' != s]--> (s', r) --[novel o]--> o`
            with exact anti-hub degree normalization, canonical `1/sqrt(d)` exponential tilting, and fallback
            to the Available-Support Relation Markov Bridge for queries without active 3-hop peer paths.
          - Channel 3 (`range`): Exponentially tilted marginal relation basis `P_tilde_{q, r}(o | t)` over `B_r`.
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

        # Per-channel (1 - mass_eps) truncation on Cross-Relation candidate facets (`row_c -> row_cf`)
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
                    max(int(cross_facets), 1),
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

        # 2. Markov Relation Bridge & Exponentially Tilted Basis Retrieval over B_{r^*}
        role_topo = win_topo["role_topo"]
        srd_key = win_topo["srd_key"]
        row_b = dst_b = rd_idx_b = lag_b = empty_l
        mass_b = prior_b = empty_f
        row_r = dst_r = rd_idx_r = lag_r = empty_l
        mass_r = prior_r = empty_f

        q_tilt_vec = query_eta if query_eta is not None else query_target_dir

        if role_topo is not None and num_pairs > 0:
            avail_rel_mask = role_topo["avail_rel_mask"]
            n_avail_rels = int(avail_rel_mask.sum().item())
            top_rel = role_topo["top_rel"]
            top_dst = role_topo["top_dst"]
            top_idx = role_topo["top_idx"]
            top_prob = role_topo["top_prob"]
            top_lag = role_topo["top_lag"]

            # Strictly require R_avail(t) != empty before invoking basis or Markov bridge channels
            if n_avail_rels > 0 and top_rel.numel() > 0:
                rk_r = role_topo["rk_top"]
                use_spherical_align = (
                    q_tilt_vec is not None and ent_norm is not None
                )
                # Ensure transition into R_avail(t) is strictly masked and row-renormalized
                if rel_transition_avail is not None:
                    t_avail = rel_transition_avail.to(dtype)
                else:
                    t_masked = t_mat.masked_fill(~avail_rel_mask[None, :], 0.0)
                    t_row_sum = t_masked.sum(dim=-1, keepdim=True)
                    unif_avail = avail_rel_mask.to(dtype)[None, :] / float(n_avail_rels)
                    t_avail = torch.where(t_row_sum > 0, t_masked / t_row_sum.clamp_min(eps_f), unif_avail)

                # (A) Kernel-Weighted Bipartite Peer Co-Transition Bridge + Available-Support Relation Fallback (Channel 2)
                if use_basis and basis_facets > 0 and has_local.any():
                    peer_topo = win_topo.get("peer_topo")
                    has_peer_cands = torch.zeros(num_pairs, device=device, dtype=torch.bool)
                    pr_b_parts, cand_o_parts, cand_idx_parts, cand_lag_parts, cand_mass_parts, cand_prior_parts = (
                        [],
                        [],
                        [],
                        [],
                        [],
                        [],
                    )

                    # (A.1) 3-Hop Bipartite Peer Co-Transition: (s, r') -> x <- (s', r') => (s', r) -> novel o
                    #       Prioritizes exact same-relation co-action `(s, r) -> x <- (s', r)` and blends
                    #       cross-relation anchors `(s, r') -> x` weighted by `T_avail(r, r')`.
                    if peer_topo is not None and (row_s.numel() > 0 or row_cf.numel() > 0):
                        anc_row_l, anc_rel_l, anc_obj_l, anc_w_l = [], [], [], []
                        if row_s.numel() > 0:
                            anc_row_l.append(row_s)
                            anc_rel_l.append(rq_s)
                            anc_obj_l.append(dst_s)
                            anc_w_l.append(mass_s)
                        if row_cf.numel() > 0:
                            anc_row_l.append(row_cf)
                            anc_rel_l.append(re_cf)
                            anc_obj_l.append(dst_cf)
                            anc_w_l.append(mass_cf * t_mat[rq_cf, re_cf])

                        a_row = torch.cat(anc_row_l)
                        a_ro = torch.cat(anc_rel_l) * num_entities + torch.cat(anc_obj_l)
                        a_w = torch.cat(anc_w_l)
                        n_ro_space = num_rels * num_entities
                        aro_key, aro_inv = torch.unique(
                            a_row * n_ro_space + a_ro, return_inverse=True
                        )
                        aro_mass = a_w.new_zeros(aro_key.numel()).index_add(0, aro_inv, a_w)
                        u_arow = aro_key // n_ro_space
                        u_aro = aro_key % n_ro_space
                        # Principled (1 - mass_eps) probability-mass truncation on 1-hop anchors (no hardcoded cap)
                        kp_row, _, kp_prob, _, kp_ro = self._truncate_by_mass(
                            u_arow,
                            aro_mass,
                            num_pairs,
                            mass_eps,
                            basis_facets,
                            u_aro,
                        )
                        if kp_row.numel() > 0:
                            # Hop 2: shared anchor `(r', x) -> peer subject s' != s`
                            r2_idx, p2_pos = expand_ranges(peer_topo["ro_keys"], kp_ro)
                            if r2_idx.numel() > 0:
                                p_pair = kp_row[r2_idx]
                                peer_s = peer_topo["ro_peer_s"][p2_pos]
                                valid_peer = peer_s != q_subject[p_pair]
                                if valid_peer.any():
                                    p_pair = p_pair[valid_peer]
                                    peer_s = peer_s[valid_peer]
                                    w_peer = kp_prob[r2_idx][valid_peer] * peer_topo["ro_peer_prob"][p2_pos][valid_peer]

                                    # Deduplicate `(query_pair, peer_s)` across shared anchors and truncate by (1 - mass_eps)
                                    ps_key, ps_inv = torch.unique(
                                        p_pair * num_entities + peer_s, return_inverse=True
                                    )
                                    ps_w = w_peer.new_zeros(ps_key.numel()).index_add(0, ps_inv, w_peer)
                                    u_ppair = ps_key // num_entities
                                    u_peers = ps_key % num_entities

                                    sp_pair, sp_w, _, _, sp_s = self._truncate_by_mass(
                                        u_ppair,
                                        ps_w,
                                        num_pairs,
                                        mass_eps,
                                        basis_facets,
                                        u_peers,
                                    )
                                    peer_sr_req = sp_s * num_rels + q_relation[sp_pair]

                                    # Hop 3: `(peer_s, q_relation) -> candidate novel object o`
                                    r3_idx, p3_pos = expand_ranges(peer_topo["sr_keys"], peer_sr_req)
                                    if r3_idx.numel() > 0:
                                        c_pair = sp_pair[r3_idx]
                                        c_obj = peer_topo["sr_obj"][p3_pos]
                                        c_w = sp_w[r3_idx] * peer_topo["sr_obj_prob"][p3_pos]
                                        c_rd = peer_topo["sr_rd_idx"][p3_pos]
                                        c_lag = peer_topo["sr_lag"][p3_pos]

                                        nov_p = (c_obj != q_subject[c_pair]) & (c_w > 0)
                                        if srd_key.numel() > 0:
                                            c_srd = (
                                                q_subject[c_pair] * num_rels + q_relation[c_pair]
                                            ) * num_entities + c_obj
                                            idx_srd_p = torch.searchsorted(
                                                srd_key, c_srd
                                            ).clamp(max=srd_key.numel() - 1)
                                            nov_p = nov_p & (srd_key[idx_srd_p] != c_srd)

                                        if nov_p.any():
                                            c_pair = c_pair[nov_p]
                                            c_obj = c_obj[nov_p]
                                            c_w = c_w[nov_p]
                                            c_rd = c_rd[nov_p]
                                            c_lag = c_lag[nov_p]

                                            # Aggregate co-transition prior mass M_peer(o | q) per unique (pair, o)
                                            po_p_key, po_p_inv = torch.unique(
                                                c_pair * num_entities + c_obj, return_inverse=True
                                            )
                                            n_pop = po_p_key.numel()
                                            pop_mass = c_w.new_zeros(n_pop).index_add(0, po_p_inv, c_w)
                                            pop_lag = torch.full(
                                                (n_pop,), max_lag - 1, device=device, dtype=torch.long
                                            ).scatter_reduce(
                                                0, po_p_inv, c_lag, reduce="amin", include_self=True
                                            )
                                            ord_pm = torch.argsort(c_w, descending=True)
                                            ord_pg = torch.argsort(po_p_inv[ord_pm], stable=True)
                                            perm_pop = ord_pm[ord_pg]
                                            pop_sorted = po_p_inv[perm_pop]
                                            first_pop = torch.ones(
                                                pop_sorted.numel(), device=device, dtype=torch.bool
                                            )
                                            if pop_sorted.numel() > 1:
                                                first_pop[1:] = pop_sorted[1:] != pop_sorted[:-1]
                                            pop_rd = c_rd[perm_pop[first_pop]]
                                            pop_pair = po_p_key // num_entities
                                            pop_obj = po_p_key % num_entities

                                            # Single canonical exponential tilting normalization over novel peer support:
                                            #   P_tilde_{q, peer}(o) = Softmax_o(log M_peer(o | q) + <eta_0(q), e_hat_o(t)> / sqrt(d))
                                            if use_spherical_align:
                                                inv_sqrt_d = 1.0 / math.sqrt(float(ent_norm.size(-1)))
                                                tilt_dot = (
                                                    q_tilt_vec[pop_pair].to(dtype) * ent_norm[pop_obj]
                                                ).sum(dim=-1) * inv_sqrt_d
                                                log_tilted = pop_mass.clamp_min(eps_f).log() + tilt_dot
                                                max_lt = log_tilted.new_full((num_pairs,), -torch.inf).scatter_reduce(
                                                    0, pop_pair, log_tilted, reduce="amax", include_self=True
                                                )
                                                max_lt = torch.where(
                                                    torch.isfinite(max_lt), max_lt, torch.zeros_like(max_lt)
                                                )
                                                exp_lt = (log_tilted - max_lt[pop_pair]).exp()
                                                sum_lt = exp_lt.new_zeros(num_pairs).index_add(0, pop_pair, exp_lt)
                                                pop_final_mass = exp_lt / sum_lt[pop_pair].clamp_min(eps_f)
                                            else:
                                                pair_tot_pop = pop_mass.new_zeros(num_pairs).index_add(
                                                    0, pop_pair, pop_mass
                                                )
                                                pop_final_mass = pop_mass / pair_tot_pop[pop_pair].clamp_min(eps_f)

                                            has_peer_cands[pop_pair] = True
                                            pr_b_parts.append(pop_pair)
                                            cand_o_parts.append(pop_obj)
                                            cand_idx_parts.append(pop_rd)
                                            cand_lag_parts.append(pop_lag)
                                            cand_mass_parts.append(pop_final_mass)
                                            cand_prior_parts.append(pop_mass)

                    # (A.2) Fallback to Available-Support Relation Markov Bridge ONLY for local queries without 3-hop peer paths
                    fallback_mask = has_local & (~has_peer_cands)
                    if fallback_mask.any():
                        local_pairs = torch.nonzero(fallback_mask, as_tuple=False).squeeze(-1)
                        n_loc = local_pairs.numel()
                        pair_to_loc = torch.full((num_pairs,), -1, device=device, dtype=torch.long)
                        pair_to_loc[local_pairs] = torch.arange(n_loc, device=device)

                        foot_mat = k_mat.new_zeros(n_loc, num_rels)
                        if row_s.numel() > 0:
                            loc_s = pair_to_loc[row_s]
                            ms_fb = loc_s >= 0
                            if ms_fb.any():
                                foot_mat.index_put_((loc_s[ms_fb], rq_s[ms_fb]), mass_s[ms_fb], accumulate=True)
                        if row_c.numel() > 0:
                            loc_c = pair_to_loc[row_c]
                            mc_fb = loc_c >= 0
                            if mc_fb.any():
                                foot_mat.index_put_(
                                    (loc_c[mc_fb], re_c[mc_fb]), k_mat[re_c[mc_fb], te_c[mc_fb]], accumulate=True
                                )
                        foot_sum = foot_mat.sum(dim=-1)
                        pos_loc = foot_sum > 0
                        if pos_loc.any():
                            local_pairs = local_pairs[pos_loc]
                            foot_norm = foot_mat[pos_loc] / foot_sum[pos_loc, None]
                            n_loc_pos = local_pairs.numel()

                            # Transition strictly into R_avail(t): entries outside R_avail(t) are identically 0.0
                            qr_loc = q_relation[local_pairs]
                            coupled_affinity = (foot_norm @ t_avail) * t_avail[qr_loc]
                            coupled_affinity = coupled_affinity.masked_fill(~avail_rel_mask[None, :], 0.0)

                            m_rel = max(1, min(int(diffused_rel_topk), n_avail_rels))
                            aff_vals, aff_rels = torch.topk(coupled_affinity, k=m_rel, dim=-1)
                            row_aff_sum = aff_vals.sum(dim=-1, keepdim=True)
                            valid_aff = (aff_vals > 0) & (row_aff_sum > 0)
                            if valid_aff.any():
                                aff_prob = torch.where(
                                    row_aff_sum > 0,
                                    aff_vals / row_aff_sum.clamp_min(eps_f),
                                    torch.zeros_like(aff_vals),
                                )
                                loc_idx_grid = (
                                    torch.arange(n_loc_pos, device=device)[:, None]
                                    .expand(n_loc_pos, m_rel)[valid_aff]
                                )
                                q_bridge_pairs = local_pairs[loc_idx_grid]
                                q_bridge_rels = aff_rels[valid_aff]
                                q_bridge_w = aff_prob[valid_aff]

                                if use_spherical_align:
                                    fb_pr, fb_o, fb_idx, fb_lag, fb_mass, fb_prior = (
                                        self._select_query_aligned_basis(
                                            role_topo,
                                            q_bridge_pairs,
                                            q_bridge_rels,
                                            q_bridge_w,
                                            q_tilt_vec,
                                            ent_norm,
                                            k_per_req=max(int(basis_facets), 1),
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
                                        fb_pr = q_bridge_pairs[br_row]
                                        fb_o = b_dst[pos_bb]
                                        fb_idx = b_idx[pos_bb]
                                        fb_lag = b_lag[pos_bb]
                                        fb_mass = q_bridge_w[br_row] * b_prob[pos_bb]
                                        fb_prior = fb_mass
                                    else:
                                        fb_pr = fb_o = fb_idx = fb_lag = empty_l
                                        fb_mass = fb_prior = empty_f

                                if fb_pr.numel() > 0:
                                    nov_fb = (fb_o != q_subject[fb_pr]) & (fb_mass > 0)
                                    if srd_key.numel() > 0:
                                        cand_srd = (
                                            q_subject[fb_pr] * num_rels + q_relation[fb_pr]
                                        ) * num_entities + fb_o
                                        idx_srd = torch.searchsorted(
                                            srd_key, cand_srd
                                        ).clamp(max=srd_key.numel() - 1)
                                        nov_fb = nov_fb & (srd_key[idx_srd] != cand_srd)
                                    if nov_fb.any():
                                        pr_b_parts.append(fb_pr[nov_fb])
                                        cand_o_parts.append(fb_o[nov_fb])
                                        cand_idx_parts.append(fb_idx[nov_fb])
                                        cand_lag_parts.append(fb_lag[nov_fb])
                                        cand_mass_parts.append(fb_mass[nov_fb])
                                        cand_prior_parts.append(fb_prior[nov_fb])

                    if pr_b_parts:
                        pr_b = torch.cat(pr_b_parts)
                        cand_o = torch.cat(cand_o_parts)
                        cand_idx = torch.cat(cand_idx_parts)
                        cand_lag = torch.cat(cand_lag_parts)
                        cand_mass = torch.cat(cand_mass_parts)
                        cand_prior = torch.cat(cand_prior_parts)

                        po_key, po_inv = torch.unique(
                            pr_b * num_entities + cand_o, return_inverse=True
                        )
                        n_po = po_key.numel()
                        agg_mass = cand_mass.new_zeros(n_po).index_add(
                            0, po_inv, cand_mass
                        )
                        agg_prior = cand_prior.new_zeros(n_po).index_add(
                            0, po_inv, cand_prior
                        )
                        agg_lag = torch.full(
                            (n_po,), max_lag - 1, device=device, dtype=torch.long
                        ).scatter_reduce(
                            0, po_inv, cand_lag, reduce="amin", include_self=True
                        )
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
                            prior_b,
                        ) = self._truncate_by_mass(
                            u_pr,
                            agg_mass,
                            num_pairs,
                            mass_eps,
                            basis_facets,
                            u_co,
                            rep_idx,
                            agg_lag,
                            agg_prior,
                        )

                # (B) Exponentially Tilted Relation Target Basis P_tilde_{q, r}(o | t) strictly for r in R_avail(t)
                if use_role and role_facets > 0:
                    valid_qr = avail_rel_mask[q_relation]
                    if valid_qr.any():
                        if use_spherical_align:
                            qr_pairs = torch.nonzero(valid_qr, as_tuple=False).squeeze(-1)
                            qr_rels = q_relation[qr_pairs]
                            qr_ones = ent_norm.new_ones(qr_pairs.numel())
                            # Extra headroom accounts for self-loop (o != s) and in-window repeat exclusions
                            k_role_fetch = min(
                                int(role_facets) + max(int(basis_facets), 16) + 1,
                                int(role_topo["max_cnt_top"]),
                            )
                            pr_r, cand_ro, cand_ridx, cand_rlag, cand_rmass, cand_rprior = (
                                self._select_query_aligned_basis(
                                    role_topo,
                                    qr_pairs,
                                    qr_rels,
                                    qr_ones,
                                    q_tilt_vec,
                                    ent_norm,
                                    k_per_req=k_role_fetch,
                                    num_rels=num_rels,
                                )
                            )
                            if pr_r.numel() > 0:
                                valid_r = (cand_ro != q_subject[pr_r]) & (cand_rmass > 0)
                                if srd_key.numel() > 0:
                                    cand_srd_r = (
                                        q_subject[pr_r] * num_rels + q_relation[pr_r]
                                    ) * num_entities + cand_ro
                                    idx_srd_r = torch.searchsorted(
                                        srd_key, cand_srd_r
                                    ).clamp(max=srd_key.numel() - 1)
                                    is_rep_r = srd_key[idx_srd_r] == cand_srd_r
                                    valid_r = valid_r & (~is_rep_r)
                                if valid_r.any():
                                    (
                                        row_r,
                                        mass_r,
                                        dst_r,
                                        rd_idx_r,
                                        lag_r,
                                        prior_r,
                                    ) = self._topk_per_group(
                                        pr_r[valid_r],
                                        cand_rmass[valid_r],
                                        num_pairs,
                                        int(role_facets),
                                        cand_ro[valid_r],
                                        cand_ridx[valid_r],
                                        cand_rlag[valid_r],
                                        cand_rprior[valid_r],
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
                                    if srd_key.numel() > 0:
                                        cand_srd_r = (
                                            q_subject[pr_r] * num_rels + q_relation[pr_r]
                                        ) * num_entities + cand_ro
                                        idx_srd_r = torch.searchsorted(
                                            srd_key, cand_srd_r
                                        ).clamp(max=srd_key.numel() - 1)
                                        valid_r = valid_r & (srd_key[idx_srd_r] != cand_srd_r)
                                    if valid_r.any():
                                        row_r = pr_r[valid_r]
                                        dst_r = cand_ro[valid_r]
                                        rd_idx_r = s_idx[pos_rr][valid_r]
                                        mass_r = s_prob[pos_rr][valid_r]
                                        prior_r = mass_r
                                        lag_r = s_lag[pos_rr][valid_r]

        cand_group = (
            self._group_candidate_channels(
                row_s, dst_s, lag_s,
                row_cf, dst_cf, lag_cf,
                row_b, dst_b, lag_b,
                row_r, dst_r, lag_r,
                num_pairs, num_entities, max_lag,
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
            "prior_b": prior_b,
            "lag_b": lag_b,
            "row_r": row_r,
            "dst_r": dst_r,
            "rd_idx_r": rd_idx_r,
            "mass_r": mass_r,
            "prior_r": prior_r,
            "lag_r": lag_r,
            "has_same": has_same,
            "has_local": has_local,
            "cand_group": cand_group,
        }

    @staticmethod
    def _group_candidate_channels(
        row_s: torch.Tensor,
        dst_s: torch.Tensor,
        lag_s: torch.Tensor,
        row_cf: torch.Tensor,
        dst_cf: torch.Tensor,
        lag_cf: torch.Tensor,
        row_b: torch.Tensor,
        dst_b: torch.Tensor,
        lag_b: torch.Tensor,
        row_r: torch.Tensor,
        dst_r: torch.Tensor,
        lag_r: torch.Tensor,
        num_pairs: int,
        num_ent: int,
        max_lag: int,
    ) -> dict | None:
        """Pure structural deduplication of `(query_pair, candidate_entity)` indices across the 4 channels.

        Performs zero heuristic weighting or pseudocount shrinkage; all scoring, regime gating, and
        `(1 - epsilon)` posterior mass truncation are executed directly by the neural network.
        """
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

        # Per-(candidate, channel) minimum lag event index (for exact peak kernel mass k_{r}(min_lag))
        ev_id = torch.arange(cat_row.numel(), device=device)
        ord_lag = torch.argsort(cat_lag, descending=False)
        ord_grp = torch.argsort(flat_idx[ord_lag], stable=True)
        perm_ev = ord_lag[ord_grp]
        grp_sorted = flat_idx[perm_ev]
        is_first = torch.ones(grp_sorted.numel(), device=device, dtype=torch.bool)
        if grp_sorted.numel() > 1:
            is_first[1:] = grp_sorted[1:] != grp_sorted[:-1]
        peak_grp_idx = grp_sorted[is_first]
        peak_ev_idx = ev_id[perm_ev[is_first]]

        return {
            "n_s": n_s,
            "n_c": n_c,
            "n_b": n_b,
            "n_r": n_r,
            "cat_row": cat_row,
            "cat_lag": cat_lag,
            "cat_sc": cat_sc,
            "num_u": num_u,
            "u_row": u_row,
            "u_dst": u_dst,
            "rd_inv": rd_inv,
            "flat_idx": flat_idx,
            "peak_grp_idx": peak_grp_idx,
            "peak_ev_idx": peak_ev_idx,
            "u_min_lag": u_min_lag,
            "u_gap_lag": u_gap_lag,
        }


# Backward-compatible underscore aliases for experimental cells
_snapshot_events = snapshot_events
_collect_window_events = collect_window_events
_expand_ranges = expand_ranges
_timestamp_int = timestamp_int
_cutoff = cutoff_time
_expand_before = expand_before
_mlp_blocks = mlp_blocks
