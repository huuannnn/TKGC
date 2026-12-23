from __future__ import annotations

from collections import OrderedDict
import math
import weakref
import torch


def _snapshot_signature(g):
    """Both endpoints and relation IDs determine the graph. Inference tensors have no version."""
    if torch.is_inference(g.edge_attr) or torch.is_inference(g.edge_index):
        return None
    return (id(g.edge_attr), g.edge_attr._version, id(g.edge_index), g.edge_index._version)


class SnapshotEventCache:
    """Device-aware LRU cache for snapshot and window edge tensors."""

    def __init__(self, max_snapshots: int = 4096):
        self.max_snapshots = max(1, int(max_snapshots))
        self._snapshot_events: OrderedDict = OrderedDict()
        self._last_window: dict = {"key": None, "refs": None, "value": None}

    def clear(self) -> None:
        self._snapshot_events.clear()
        self._last_window = {"key": None, "refs": None, "value": None}

    def get_snapshot_events(self, snapshot, device) -> torch.Tensor:
        attrs = snapshot.edge_attr
        signature = _snapshot_signature(snapshot)
        key = (signature, str(device))
        hit = self._snapshot_events.get(key)
        if hit is not None and hit[0]() is attrs and hit[1]() is snapshot.edge_index:
            self._snapshot_events.move_to_end(key)
            return hit[2]

        with torch.inference_mode(False):
            rel = attrs.reshape(-1)
            ev = torch.stack((snapshot.edge_index[0], rel, snapshot.edge_index[1])).to(
                device=device, dtype=torch.long
            )
            if torch.is_inference(ev):
                ev = ev.clone()

        if signature is not None:
            self._snapshot_events[key] = (weakref.ref(attrs), weakref.ref(snapshot.edge_index), ev)
            while len(self._snapshot_events) > self.max_snapshots:
                self._snapshot_events.popitem(last=False)
        return ev

    def collect_window_events(self, history_graphs, device):
        """Flatten all edges in `history_graphs` into `(src, rel, dst, tau)` with `tau in 0..T-1`."""
        graphs = list(history_graphs)
        signatures = tuple(_snapshot_signature(g) for g in graphs)
        key = (signatures, str(device))
        cacheable = None not in signatures and not torch.is_inference_mode_enabled()
        if cacheable and self._last_window["key"] == key:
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

        if cacheable:
            refs = [(g.edge_attr, g.edge_index) for g in graphs]
            self._last_window = {"key": key, "refs": refs, "value": value}
        return value


_DEFAULT_EVENT_CACHE = SnapshotEventCache()


def snapshot_events(snapshot, device) -> torch.Tensor:
    return _DEFAULT_EVENT_CACHE.get_snapshot_events(snapshot, device)


def collect_window_events(history_graphs, device):
    return _DEFAULT_EVENT_CACHE.collect_window_events(history_graphs, device)


def clear_event_cache() -> None:
    _DEFAULT_EVENT_CACHE.clear()


def _as_dtype(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return x if x.dtype == dtype else x.to(dtype)


def group_counts(ids: torch.Tensor, size: int) -> torch.Tensor:
    """Histogram for IDs already known to be in [0, size). No device max to size the output."""
    return ids.new_zeros(size, dtype=torch.long).index_add(0, ids, torch.ones_like(ids, dtype=torch.long))


def cross_event_weight(kernel, strength, receiver, source, tau):
    """The historical source determines lag support, even for out-of-phase relations."""
    return kernel[source, tau] * strength[receiver, source]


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


def group_sort_perm_desc(group_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Single-pass stable radix argsort ordering by `(group_ids ASC, scores DESC)`.

    Packs `group_ids` (`0 <= g < 2^31`) into the upper 32 bits and the order-preserving inverted
    IEEE-754 `float32` representation of `scores` into the lower 32 bits of a single `int64` key,
    replacing two sequential `torch.argsort` passes + intermediate index gather with one radix sort.
    """
    n = group_ids.numel()
    if n <= 1:
        return torch.arange(n, device=group_ids.device, dtype=torch.long)
    s32 = scores if scores.dtype == torch.float32 else scores.to(torch.float32)
    bits32 = s32.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    desc_u32 = torch.where(bits32 < 0x80000000, bits32 ^ 0x7FFFFFFF, bits32)
    g64 = group_ids if group_ids.dtype == torch.int64 else group_ids.to(torch.int64)
    comp_key = (g64 << 32) | desc_u32
    return torch.argsort(comp_key, stable=True)


class RangeScores:
    """Packed directional logits with one reusable key per historical (relation, object).
    C9 alone uses the historical prior. Mask self and Same before selection and loss.
    """

    def __init__(self, pairs, role, num_entities, query, keys, mass, local):
        self.num_entities = num_entities
        self.selection_trace = None  # Enabled only during a retrieval audit.
        self.relations = pairs[:, 1]
        rel, dst = role["u_rel"], role["u_dst"]
        self.rd_keys = rel * num_entities + dst  # sorted by get_window
        n_rel = role["avail_rel_mask"].numel()
        # The history index owns one layout per cached window. Reuse only structure,
        # never logits, learned temporal mass, or anything depending on target objects.
        layout = role.get("_range_layout")
        cacheable = (layout is not None and not torch.is_inference_mode_enabled()
                     and not torch.is_inference(pairs) and not torch.is_inference(rel))
        signature = (pairs._version, rel._version, n_rel) if cacheable else None
        counts = group_counts(rel, n_rel)
        self.starts = counts.cumsum(0) - counts
        self.order = self.relations.argsort()
        self.widths = counts[self.relations[self.order]]
        self.offsets = torch.empty_like(self.widths).scatter(
            0, self.order, self.widths.cumsum(0) - self.widths)
        if (cacheable and layout.get("signature") == signature
                and layout["pairs"]() is pairs and layout["rel"]() is rel):
            nq, nk = layout["sizes"]
        else:
            nq, nk = torch.stack((group_counts(self.relations, n_rel), counts)).tolist()
            if cacheable:
                layout.update(signature=signature, pairs=weakref.ref(pairs), rel=weakref.ref(rel),
                              sizes=(nq, nk))
        # Split once so backward concatenates gradients instead of allocating
        # a full zero-filled gradient for every slice.
        self.shapes = []
        blocks = []
        supported = mass > 0
        prior_only = query is None and keys is None
        if prior_only:
            key_parts = mass.masked_fill(~supported, 1).log().split(nk)
            queries = self.order.split(nq)
        else:
            key_parts = keys.split(nk)
            queries = query.index_select(0, self.order).split(nq)
        rd_start = 0
        for q, k, valid in zip(queries, key_parts, supported.split(nk), strict=True):
            if len(q):
                self.shapes.append((len(q), len(k), rd_start))
                block = k.expand(len(q), -1) if prior_only else q @ k.T
                blocks.append(block.masked_fill(~valid, -torch.inf).flatten())
            rd_start = rd_start + len(k)
        scores = torch.cat(blocks) if blocks else mass.new_empty(0)
        if not prior_only:
            scores = scores / math.sqrt(query.size(-1))
        rows = torch.cat((torch.arange(len(pairs), device=pairs.device), local["row_s"]))
        objects = torch.cat((pairs[:, 0], local["dst_s"]))
        _, excluded = self.locate(rows, objects)
        self.logits = scores.index_fill(0, excluded.unique(), -torch.inf)

    def locate(self, rows, objects):
        """Return matching input indices and packed positions. Never insert missing objects."""
        ids = self.relations[rows] * self.num_entities + objects
        pos = torch.searchsorted(self.rd_keys, ids)
        if not self.rd_keys.numel():
            return rows[:0], rows[:0]
        matched = torch.where((pos < self.rd_keys.numel()) &
                              (self.rd_keys[pos.clamp_max(self.rd_keys.numel() - 1)] == ids))[0]
        p = rows[matched]
        return matched, self.offsets[p] + pos[matched] - self.starts[self.relations[p]]

    def blocks(self, values):
        pieces = values.split([n * w for n, w, _ in self.shapes])
        rows = self.order.split([n for n, _, _ in self.shapes])
        for ids, flat, (n, width, first) in zip(rows, pieces, self.shapes, strict=True):
            yield ids, first, flat.view(n, width)

    def _sum_rows(self, values):
        # widths are constructed from the exact packed layout, including empty rows.
        return torch.segment_reduce(values, "sum", lengths=self.widths, unsafe=True)

    def log_partitions(self, values):
        """One stable reduction over the packed rows. All-masked rows have zero gradient."""
        peak = torch.segment_reduce(values.detach(), "max", lengths=self.widths, unsafe=True,
                                    initial=-torch.inf)
        valid = torch.isfinite(peak)
        shift = peak.masked_fill(~valid, 0)
        expanded = shift.repeat_interleave(self.widths, output_size=values.numel())
        total = self._sum_rows((values - expanded).exp())
        log_z = shift + total.masked_fill(~valid, 1).log()
        return log_z.new_empty(log_z.shape).scatter(0, self.order, log_z.masked_fill(~valid, -torch.inf))

    def select(self, cap, mass_eps):
        """Keep native topk tie choices, then process all mass prefixes and gradients together."""
        tail = self.logits.new_full(self.relations.shape, torch.nan)
        if not self.logits.numel() or not cap:
            empty = self.order[:0]
            return empty, empty, self.logits[:0], tail
        with torch.no_grad():
            # Only topk depends on the exact relation width. No per-block mask compaction.
            cap = min(cap, max(w for _, w, _ in self.shapes))
            parts = []
            for _, _, block in self.blocks(self.logits):
                k = min(cap, block.size(1))
                pos = block.topk(k, dim=1).indices
                parts.append(torch.nn.functional.pad(pos, (0, cap - k)) if k < cap else pos)
            pos = torch.cat(parts)
            rows = self.order
            in_bounds = torch.arange(cap, device=rows.device) < self.widths[:, None]
            packed = (self.offsets[rows, None] + pos).masked_fill(~in_bounds, 0)
            best = self.logits[packed].masked_fill(~in_bounds, -torch.inf)
            valid = torch.isfinite(best)
            available = valid[:, 0]
            shift = best[:, 0].masked_fill(~available, 0)
            full = (self.logits - shift.repeat_interleave(self.widths, output_size=self.logits.numel())).exp()
            total = self._sum_rows(full)
            ranked = full[packed].masked_fill(~valid, 0)
            previous = torch.nn.functional.pad(ranked[:, :-1].cumsum(1), (1, 0))
            keep = valid & (previous < (1.0 - mass_eps) * total[:, None])
            # The extra sentinel prevents padded entries from overwriting a real omitted score.
            omitted = torch.nn.functional.pad(full, (0, 1)).index_fill(
                0, packed.masked_fill(~keep, full.numel()).flatten(), 0)[:-1]
            z = total.masked_fill(~available, torch.nan)
            tail = tail.index_copy(0, rows, self._sum_rows(omitted) / z)
            indices = pos + self.starts[self.relations[rows], None]
            if self.selection_trace is not None:
                entropy = z.log() - self._sum_rows(torch.xlogy(full, full)) / z
                retained = ranked.masked_fill(~keep, 0).sum(1) / z
                sizes = [n for n, _, _ in self.shapes]
                fields = (rows, indices, valid, entropy, retained)
                parts = zip(*(v.split(sizes) for v in fields), strict=True)
                self.selection_trace.extend(data for data, (_, w, _) in zip(parts, self.shapes, strict=True) if w)
        kept = (self.logits[packed] - shift[:, None]).masked_fill(~keep, -torch.inf).exp()
        weights = kept / kept.sum(1, keepdim=True).masked_fill(~available[:, None], 1)
        row, col = torch.where(keep)
        return rows[row], indices[row, col], weights[row, col], tail


class WindowDiffusionIndex:
    """Historical basis and Peer path index.

    Mathematical Formulation:
    -------------------------
    1. **Available-Relation Target Distribution (`R_avail(t)`)**:
       For each relation `r'`, let `M_{r'}(o | t) = sum_{e=(*, r', o, tau)} K_{r'}(tau | t)` and
       `Z_{r'}(t) = sum_{o in E} M_{r'}(o | t)`. Defining `R_avail(t) = {r' : Z_{r'}(t) > 0}`,
       the empirical target distribution is defined strictly for `r' in R_avail(t)`:
           `P_{r'}(o | t) = M_{r'}(o | t) / Z_{r'}(t)`.
    The following basis compression applies to the relation bridge.
    RangeScores uses the complete rd_struct before any basis pruning.
    2. **Conditional `(1 - epsilon)`-Mass Truncation (`_truncate_by_mass`)**:
       For `r' in R_avail(t)`, retains the minimal positive-mass prefix `B_{r'}` reaching `1 - epsilon`
       cumulative mass (bounded by `max_support`), renormalizing into:
           `P_tilde_{r'}(o | t) = P_{r'}(o | t) 1[o in B_{r'}] / P_{r'}(B_{r'})`
       with exact conditional total-variation error:
           `||P_{r'} - P_tilde_{r'}||_TV = 1 - P_{r'}(B_{r'}) = eps_tilde_{r'}`.
    3. Peer walks and fallback relation bridges supply paths. The composer pools
       paths by (query, object) before neural scoring and support selection.
    """

    def __init__(self, max_entries: int = 2048, max_cache_bytes: int = 768 * 1024**2):
        self.max_entries = max(1, int(max_entries))
        self.max_cache_bytes = max(32 * 1024**2, int(max_cache_bytes))
        self._win_cache: OrderedDict = OrderedDict()
        self._win_cache_bytes: int = 0

    def clear(self) -> None:
        self._win_cache.clear()
        self._win_cache_bytes = 0

    @staticmethod
    def _estimate_topo_bytes(topo: dict) -> int:
        total = 0
        for k, v in topo.items():
            if k == "events":
                continue
            if torch.is_tensor(v):
                total = total + v.numel() * v.element_size()
            elif isinstance(v, (tuple, list)):
                total = total + sum(x.numel() * x.element_size() for x in v if torch.is_tensor(x))
            elif isinstance(v, dict):
                total = total + sum(x.numel() * x.element_size() for x in v.values() if torch.is_tensor(x))
        return total

    @staticmethod
    def _truncate_by_mass(
        group_ids: torch.Tensor,
        masses: torch.Tensor,
        num_groups: int,
        mass_eps: float,
        max_k: int,
        *payloads: torch.Tensor,
        support_only: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Conditional `(1 - mass_eps)` truncation strictly on positive-mass support (`Z_g > 0`).

        Filters out any non-positive mass entries first so `Z_g = sum_{i in g} m_i > 0` holds
        strictly for every active group, retains the minimal prefix reaching `1 - mass_eps`
        (bounded by `max_k`), and returns **renormalized** probabilities `p_tilde_keep` summing
        to `1.0` per active group along with truncated `tail_mass = 1 - P_g(B_g) in [0, 1)`.
        With support_only, return original indices and omitted mass without reweighting.
        """
        pos = torch.where(masses > 0)[0]
        group_ids = group_ids[pos]
        if group_ids.numel() == 0:
            empty_l = group_ids.new_empty(0)
            empty_f = masses.new_empty(0)
            tail = masses.new_zeros(num_groups)
            if support_only:
                return empty_l, tail
            return (empty_l, empty_f, tail, *(pl.new_empty(0) for pl in payloads))
        masses = masses[pos]

        perm = group_sort_perm_desc(group_ids, masses)
        g = group_ids[perm].contiguous()
        m = masses[perm]

        cnt = group_counts(g, num_groups)
        grp_offsets = cnt.cumsum(0) - cnt
        rank = torch.arange(g.numel(), device=g.device) - grp_offsets[g]

        # Every group appearing in `g` has at least one strictly positive entry (`grp_tot[g] > 0`)
        grp_tot = m.new_zeros(num_groups).index_add(0, g, m)
        p = m / grp_tot[g]

        global_csum = p.cumsum(0, dtype=torch.float64 if support_only else p.dtype)
        first_idx = grp_offsets.clamp(max=max(p.numel() - 1, 0))
        base_csum = global_csum[first_idx] - p[first_idx]
        grp_csum = global_csum - base_csum[g]
        prev_csum = grp_csum - p

        threshold = max(0.0, min(1.0 - float(mass_eps), 1.0))
        keep = (rank == 0) | ((prev_csum < threshold) & (rank < int(max_k)))

        kept_idx = torch.where(keep)[0]
        g_keep = g[kept_idx]
        selected = pos[perm[kept_idx]]
        if support_only:
            # Peer needs indices only. Its live logits are normalized on retained objects.
            discarded = p.new_zeros(num_groups).index_add(0, g, p.masked_fill(keep, 0))
            return selected, discarded
        p_raw_keep = p[kept_idx]
        kept_prob = p.new_zeros(num_groups).index_add(0, g_keep, p_raw_keep)
        # Renormalize strictly over B_g so sum_{o in B_g} P_tilde_g(o) == 1.0 identically
        p_tilde_keep = p_raw_keep / kept_prob[g_keep]

        has_any = cnt > 0
        tail_mass = torch.where(has_any, (1.0 - kept_prob).clamp(0.0, 1.0), p.new_zeros(num_groups))

        return (
            g_keep,
            p_tilde_keep,
            tail_mass,
            *(pl[selected] for pl in payloads),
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
        max_basis_per_rel: int = 1024,
        use_role: bool = True,
        use_basis: bool = True,
        use_local: bool = True,
    ) -> dict | None:
        """Build historical event indices, binary relation connectivity and the target basis."""
        hist_sig = tuple(_snapshot_signature(g) for g in snapshots)
        cacheable = None not in hist_sig and not torch.is_inference_mode_enabled()
        sig = (
            hist_sig,
            str(device),
            dtype,
            num_entities,
            num_rels,
            window,
            max_lag,
            use_role, use_basis,
            use_local,
        )
        topo = None
        if cacheable:
            hit = self._win_cache.get(sig)
            if hit is not None and all(
                a() is g.edge_attr and e() is g.edge_index for (a, e), g in zip(hit[0], snapshots)
            ):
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

            sro_each = (src * num_rels + rel) * num_entities + dst
            srd_key, sro_inv = torch.unique(sro_each, return_inverse=True)
            avail_rel_mask_static = (
                group_counts(rel, num_rels) > 0
                if rel.numel() > 0
                else torch.zeros(num_rels, device=device, dtype=torch.bool)
            )
            n_avail_rels_static = int(avail_rel_mask_static.sum().item())
            # Sorted unique historical (subject, relation) groups for the shared event encoder.
            sr_groups, sr_inverse = torch.unique_consecutive(srd_key // num_entities, return_inverse=True)

            # 2. Structural unique (r, o) grouping + Bipartite (s, r, o) Peer Co-Transition Index
            #    (kernel-independent O(|E_K| log |E_K|) topology, cached across epochs!)
            rd_struct = None
            peer_struct = None
            if (use_role or use_basis) and rel.numel() > 0:
                rd_key_val = rel * num_entities + dst
                rd_key, rd_inv = torch.unique(rd_key_val, return_inverse=True)
                n_u = rd_key.numel()
                u_rel, u_dst = rd_key // num_entities, rd_key % num_entities
                rd_struct = (n_u, rd_inv, u_rel, u_dst)

                # Unique (s, r, o) bipartite edges within window K for 3-hop peer co-action:
                #   (s, r) --[anchor x]--> (r, x) --[peer s' != s]--> (s', r) --[novel o]--> o
                u_sro = srd_key
                n_sro = u_sro.numel()
                u_sr = u_sro // num_entities
                u_s = u_sr // num_rels
                u_r = u_sr % num_rels
                u_o = u_sro % num_entities
                u_ro = u_r * num_entities + u_o
                u_rd_idx = torch.searchsorted(rd_key, u_ro).clamp(max=max(n_u - 1, 0))
                u_ro_grp = u_rd_idx
                peer_struct = {
                    "n_sro": n_sro,
                    "sro_inv": sro_inv,
                    "u_sr": u_sr,
                    "u_s": u_s,
                    "u_o": u_o,
                    "u_ro": u_ro,
                    "u_rd_idx": u_rd_idx,
                    "u_ro_grp": u_ro_grp,
                    "u_sr_grp": sr_inverse,
                    "n_ro_grp": n_u,
                    "n_sr_grp": sr_groups.numel(),
                }

            # A relation is adjacent to itself and to relations sharing either
            # endpoint in this historical window. Only the Boolean mask is cached.
            neighbors = None
            if use_role:
                nodes, idx = torch.unique(torch.cat((src, dst)), return_inverse=True)
                incidence = torch.zeros(num_rels * nodes.numel(), device=device, dtype=torch.float32)
                incidence = incidence.index_fill(0, rel.repeat(2) * nodes.numel() + idx, 1)
                incidence = incidence.view(num_rels, nodes.numel())
                neighbors = (incidence @ incidence.T) > 0

            topo = {
                "_range_layout": {},
                "relation_neighbors": neighbors,
                "events": events,
                "has_any_rel": bool(rel.numel() > 0),
                "avail_rel_mask_static": avail_rel_mask_static,
                "n_avail_rels_static": n_avail_rels_static,
                "subject_relation": (sr_groups, sr_inverse[sro_inv]),
                "lag_step": lag_step,
                "srd_key": srd_key,
                "src_order": src_order,
                "src_sorted": src_sorted,
                "rd_struct": rd_struct,
                "peer_struct": peer_struct,
            }
            if cacheable:
                t_bytes = self._estimate_topo_bytes(topo)
                while self._win_cache and (
                    len(self._win_cache) >= self.max_entries
                    or (self._win_cache_bytes + t_bytes > self.max_cache_bytes)
                ):
                    _, old_val = self._win_cache.popitem(last=False)
                    self._win_cache_bytes = max(0, self._win_cache_bytes - old_val[2])
                self._win_cache[sig] = (
                    tuple((weakref.ref(g.edge_attr), weakref.ref(g.edge_index)) for g in snapshots),
                    topo,
                    t_bytes,
                )
                self._win_cache_bytes = self._win_cache_bytes + t_bytes

        # 3. Evaluate exact Relation-Temporal Target Measure M_r(o | t) = sum K_r(tau | t)
        #    and perform principled (1 - mass_eps) probability-mass truncation!
        role_topo = None
        rd_struct = topo["rd_struct"]
        edge_mass_shared: torch.Tensor | None = None
        if rd_struct is not None:
            n_u, rd_inv, u_rel, u_dst = rd_struct
            _, rel, _, tau = topo["events"]
            if kernel is not None:
                edge_mass = _as_dtype(kernel[rel, tau], dtype)
            else:
                inv_win = 1.0 / float(max(window, 1))
                edge_mass = ((_as_dtype(tau, dtype) + 1.0) * inv_win) / float(max(window, 1))
            edge_mass_shared = edge_mass

            rd_mass = edge_mass.new_zeros(n_u).index_add(0, rd_inv, edge_mass)
            rel_total_mass = edge_mass.new_zeros(num_rels).index_add(0, u_rel, rd_mass)
            (
                top_rel,
                top_prob,
                rel_tail_mass,
                top_dst,
                top_idx,
            ) = self._truncate_by_mass(
                u_rel,
                rd_mass,
                num_rels,
                mass_eps,
                max_basis_per_rel,
                u_dst,
                torch.arange(n_u, device=device),
            )
            cnt_top = group_counts(top_rel, num_rels)
            avail_rel_mask = (cnt_top > 0) & (rel_total_mass > 0)
            role_topo = {
                "_range_layout": topo["_range_layout"],
                "n_u": n_u,
                "rd_inv": rd_inv,
                "u_rel": u_rel,
                "u_dst": u_dst,
                "rd_mass": rd_mass,
                "rel_total_mass": rel_total_mass,
                "rel_tail_mass": rel_tail_mass,
                "avail_rel_mask": avail_rel_mask,
                "n_avail_rels": int(topo["n_avail_rels_static"]),
                "top_rel": top_rel,
                "top_prob": top_prob,
                "top_dst": top_dst,
                "top_idx": top_idx,
            }

        # 4. Build Kernel-Weighted Bipartite Peer Co-Transition Tables for 3-hop Collaborative Induction
        peer_topo = None
        peer_struct = topo.get("peer_struct")
        if use_basis and peer_struct is not None and role_topo is not None and peer_struct["n_sro"] > 0:
            n_sro = peer_struct["n_sro"]
            sro_inv = peer_struct["sro_inv"]
            if edge_mass_shared is not None:
                ev_w = edge_mass_shared
            else:
                _, rel_ev, _, tau_ev = topo["events"]
                if kernel is not None:
                    ev_w = _as_dtype(kernel[rel_ev, tau_ev], dtype)
                else:
                    inv_win = 1.0 / float(max(window, 1))
                    ev_w = ((_as_dtype(tau_ev, dtype) + 1.0) * inv_win) / float(max(window, 1))

            sro_mass = ev_w.new_zeros(n_sro).index_add(0, sro_inv, ev_w)
            u_ro_grp = peer_struct["u_ro_grp"]
            u_sr_grp = peer_struct["u_sr_grp"]
            n_ro_grp = peer_struct["n_ro_grp"]
            n_sr_grp = peer_struct["n_sr_grp"]

            # Principled (1 - mass_eps) probability-mass truncation using existing `max_basis_per_rel`
            # (ZERO hardcoded degree caps; `_truncate_by_mass` normalizes by full unpruned Z_{r,x} and Z_{s',r}
            #  first and returns exact renormalized conditional distributions summing to 1.0 per group):
            _, ro_p_keep, ro_tail_mass, ro_key_keep, ro_s_keep = self._truncate_by_mass(
                u_ro_grp,
                sro_mass,
                n_ro_grp,
                mass_eps,
                max_basis_per_rel,
                peer_struct["u_ro"],
                peer_struct["u_s"],
            )
            _, sr_p_keep, sr_tail_mass, sr_key_keep, sr_o_keep, sr_rd_keep = self._truncate_by_mass(
                u_sr_grp,
                sro_mass,
                n_sr_grp,
                mass_eps,
                max_basis_per_rel,
                peer_struct["u_sr"],
                peer_struct["u_o"],
                peer_struct["u_rd_idx"],
            )

            peer_topo = {
                "ro_keys": ro_key_keep.contiguous(),
                "ro_peer_s": ro_s_keep,
                "ro_peer_prob": ro_p_keep,
                "ro_tail_mass": ro_tail_mass,
                "sr_keys": sr_key_keep.contiguous(),
                "sr_obj": sr_o_keep,
                "sr_obj_prob": sr_p_keep,
                "sr_tail_mass": sr_tail_mass,
                "sr_rd_idx": sr_rd_keep,
            }

        return {**topo, "role_topo": role_topo, "peer_topo": peer_topo}

    @torch.no_grad()
    def match_queries(
        self,
        win_topo: dict,
        pair_queries: torch.Tensor,
        window: int,
        max_facets: int,
        cross_facets: int,
        basis_facets: int,
        role_facets: int,
        num_entities: int,
        num_rels: int,
        dtype: torch.dtype,
        *,
        kernel: torch.Tensor | None = None,
        relation_strength: torch.Tensor,
        mass_eps: float = 0.05,
        diffused_rel_topk: int = 3,
        use_cross: bool = True,
        use_basis: bool = True,
        use_role: bool = True,
        use_same: bool = True,
        build_plan: bool = True,
        precomputed_local: dict | None = None,
        range_selection: tuple | None = None,
    ) -> dict:
        """Retrieve candidate entities across four temporal evidence channels.

        Channels:
          - Channel 0 (`same`): Direct 1-hop same-relation events `(s, r, o, tau)` weighted by `K_r(tau | t)`.
          - Channel 1 (`cross`): Direct 1-hop cross-relation events `(s, r', o, tau)` (`r' != r`) weighted by
            `K_{r'}(tau | t) * strength(r, r')`.
          - Channel 2 (`bridge` / `peer`): Kernel-weighted Bipartite Peer Co-Transition Bridge
            `(s, r') --[anchor x]--> (r', x) --[peer s' != s]--> (s', r) --[novel o]--> o`
            with structural path weights and fallback
            to the available neural relation bridge for queries without active 3-hop peer paths.
          - Channel 3 (`range`): Subject-conditioned retrieval over all historical targets of r.
        """
        q_subject, q_relation = pair_queries[:, 0], pair_queries[:, 1]
        num_pairs = pair_queries.size(0)
        device = pair_queries.device
        _, rel, dst, tau = win_topo["events"]
        lag_step = win_topo["lag_step"]
        eps_f = torch.finfo(dtype).tiny

        if kernel is not None:
            k_mat = _as_dtype(kernel, dtype)
        else:
            inv_win = 1.0 / float(max(window, 1))
            pos_grid = ((torch.arange(window, device=device, dtype=dtype) + 1.0) * inv_win)
            k_mat = (pos_grid / pos_grid.sum().clamp_min(eps_f))[None, :].expand(num_rels, -1)

        if relation_strength.shape != (num_rels, num_rels):
            raise ValueError("Expected a directed neural strength for each relation pair")
        strength = _as_dtype(relation_strength, dtype)

        empty_l = torch.empty(0, device=device, dtype=torch.long)
        empty_f = torch.empty(0, device=device, dtype=dtype)
        row_s = dst_s = te_s = rq_s = lag_s = empty_l
        row_c = dst_c = te_c = rq_c = re_c = lag_c = empty_l
        mass_s = mass_c = empty_f

        # 1. O(|E_q|) Direct 1-Hop Same-Relation & Cross-Relation Events (reuse `precomputed_local` when available!)
        src_order, src_sorted = win_topo["src_order"], win_topo["src_sorted"]
        if precomputed_local is not None:
            if use_same:
                row_s = precomputed_local["row_s"]
                dst_s = precomputed_local["dst_s"]
                te_s = precomputed_local["te_s"]
                rq_s = precomputed_local["rq_s"]
                lag_s = precomputed_local["lag_s"]
                mass_s = precomputed_local["mass_s"]
            if use_cross:
                row_c = precomputed_local["row_c"]
                dst_c = precomputed_local["dst_c"]
                te_c = precomputed_local["te_c"]
                rq_c = precomputed_local["rq_c"]
                re_c = precomputed_local["re_c"]
                lag_c = precomputed_local["lag_c"]
                mass_c = precomputed_local["mass_c"]
        elif src_order is not None and src_sorted is not None and num_pairs > 0:
            row, pos = expand_ranges(src_sorted, q_subject)
            if row.numel() > 0:
                ev = src_order[pos]
                rq, re, te, de, le = q_relation[row], rel[ev], tau[ev], dst[ev], lag_step[ev]
                same = re == rq
                if use_same:
                    same_idx = torch.where(same)[0]
                    row_s, dst_s, te_s, rq_s, lag_s = (
                        row[same_idx], de[same_idx], te[same_idx], rq[same_idx], le[same_idx]
                    )
                    if row_s.numel() > 0:
                        mass_s = k_mat[rq_s, te_s]
                if use_cross:
                    cm = torch.where(~same)[0]
                    row_c, rq_c, re_c, te_c, dst_c, lag_c = (
                        row[cm], rq[cm], re[cm], te[cm], de[cm], le[cm]
                    )
                    if row_c.numel() > 0:
                        mass_c = cross_event_weight(k_mat, strength, rq_c, re_c, te_c)

        # Context includes all observed source relations before any candidate budget.
        context_rows = context_slot = empty_l
        if precomputed_local is None and src_sorted is not None and (use_same or use_cross):
            groups, _ = win_topo["subject_relation"]
            context_rows, context_slot = expand_ranges(groups // num_rels, q_subject)
            if not (use_same and use_cross):
                same_group = groups[context_slot] % num_rels == q_relation[context_rows]
                keep = same_group if use_same else ~same_group
                context_rows, context_slot = context_rows[keep], context_slot[keep]

        # Per-channel (1 - mass_eps) truncation on Cross-Relation candidate facets (`row_c -> row_cf`)
        cross_tail_mass = empty_f.new_zeros(num_pairs)
        if (
            precomputed_local is not None
            and use_cross
            and cross_facets > 0
            and precomputed_local.get("_cross_facets_used", -1) == int(cross_facets)
        ):
            row_cf = precomputed_local["row_cf"]
            dst_cf = precomputed_local["dst_cf"]
            te_cf = precomputed_local["te_cf"]
            rq_cf = precomputed_local["rq_cf"]
            re_cf = precomputed_local["re_cf"]
            lag_cf = precomputed_local["lag_cf"]
            mass_cf = precomputed_local["mass_cf"]
            cross_tail_mass = precomputed_local["cross_trunc_tail_mass"]
        elif row_c.numel() > 0 and cross_facets > 0:
            po_key_c, po_inv_c = torch.unique(
                row_c * num_entities + dst_c, return_inverse=True
            )
            n_poc = po_key_c.numel()
            # Rank distinct objects per query. A large neighborhood must not borrow
            # budget from other queries in the same snapshot.
            agg_mc = mass_c.new_zeros(n_poc).index_add(0, po_inv_c, mass_c)
            keep_grp_c, cross_tail_mass = self._truncate_by_mass(
                po_key_c // num_entities, agg_mc, num_pairs, mass_eps, cross_facets,
                support_only=True,
            )
            keep_mask_c = torch.zeros(n_poc, device=device, dtype=torch.bool)
            ev_keep_c = torch.where(keep_mask_c.index_fill(0, keep_grp_c, True)[po_inv_c])[0]
            row_cf, dst_cf, te_cf, rq_cf, re_cf, lag_cf, mass_cf = (
                v[ev_keep_c] for v in (row_c, dst_c, te_c, rq_c, re_c, lag_c, mass_c)
            )
        else:
            row_cf = dst_cf = te_cf = rq_cf = re_cf = lag_cf = empty_l
            mass_cf = empty_f

        # 2. Structural Peer evidence. The composer scores unique objects before applying the Peer budget.
        role_topo = win_topo["role_topo"]
        srd_key = win_topo["srd_key"]
        row_b = dst_b = rd_idx_b = peer_source = empty_l
        prior_b = empty_f
        row_r = dst_r = rd_idx_r = empty_l
        mass_r = empty_f
        peer_anc_tail_mass = empty_f.new_zeros(num_pairs)
        peer_sub_tail_mass = empty_f.new_zeros(num_pairs)
        peer_query_tail_mass = empty_f.new_zeros(num_pairs)
        role_query_tail_mass = empty_f.new_zeros(num_pairs)

        if role_topo is not None and num_pairs > 0:
            avail_rel_mask = role_topo["avail_rel_mask"]
            n_avail_rels = int(role_topo.get("n_avail_rels", 0) or int(avail_rel_mask.sum().item()))
            top_rel = role_topo["top_rel"]
            top_dst = role_topo["top_dst"]
            top_idx = role_topo["top_idx"]
            top_prob = role_topo["top_prob"]

            # Strictly require R_avail(t) != empty before invoking basis or relation bridge channels
            if n_avail_rels > 0 and top_rel.numel() > 0:
                has_any_local = (row_s.numel() > 0) or (row_c.numel() > 0)
                if use_basis and basis_facets > 0 and has_any_local:
                    peer_topo = win_topo.get("peer_topo")
                    has_peer_cands = torch.zeros(num_pairs, device=device, dtype=torch.bool)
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
                            anc_w_l.append(mass_cf)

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
                        # Principled (1 - mass_eps) probability-mass truncation on 1-hop anchors (renormalized P_tilde_anc)
                        kp_row, kp_prob, peer_anc_tail_mass, kp_ro = self._truncate_by_mass(
                            u_arow,
                            aro_mass,
                            num_pairs,
                            mass_eps,
                            max_facets,
                            u_aro,
                        )
                        if kp_row.numel() > 0:
                            # Hop 2: shared anchor `(r', x) -> peer subject s' != s`
                            r2_idx, p2_pos = expand_ranges(peer_topo["ro_keys"], kp_ro)
                            if r2_idx.numel() > 0:
                                p_pair = kp_row[r2_idx]
                                peer_s = peer_topo["ro_peer_s"][p2_pos]
                                valid_peer = torch.where(peer_s != q_subject[p_pair])[0]
                                p_pair = p_pair[valid_peer]
                                if p_pair.numel() > 0:
                                    peer_s = peer_s[valid_peer]
                                    w_peer = kp_prob[r2_idx[valid_peer]] * peer_topo["ro_peer_prob"][p2_pos[valid_peer]]

                                    # Deduplicate `(query_pair, peer_s)` across shared anchors
                                    # and apply conditional (1 - mass_eps) truncation within max_facets budget
                                    ps_key, ps_inv = torch.unique(
                                        p_pair * num_entities + peer_s, return_inverse=True
                                    )
                                    ps_w = w_peer.new_zeros(ps_key.numel()).index_add(0, ps_inv, w_peer)
                                    u_ppair = ps_key // num_entities
                                    u_peers = ps_key % num_entities

                                    sp_pair, sp_prob, peer_sub_tail_mass, sp_s = self._truncate_by_mass(
                                        u_ppair, ps_w, num_pairs, mass_eps, max_facets, u_peers,
                                    )
                                    peer_sr_req = sp_s * num_rels + q_relation[sp_pair]

                                    # Hop 3: `(peer_s, q_relation) -> candidate novel object o`
                                    r3_idx, p3_pos = expand_ranges(peer_topo["sr_keys"], peer_sr_req)
                                    if r3_idx.numel() > 0:
                                        c_pair = sp_pair[r3_idx]
                                        c_obj = peer_topo["sr_obj"][p3_pos]
                                        c_w = sp_prob[r3_idx] * peer_topo["sr_obj_prob"][p3_pos]
                                        c_rd = peer_topo["sr_rd_idx"][p3_pos]

                                        nov_p = (c_obj != q_subject[c_pair]) & (c_w > 0)
                                        if srd_key.numel() > 0:
                                            c_srd = (
                                                q_subject[c_pair] * num_rels + q_relation[c_pair]
                                            ) * num_entities + c_obj
                                            idx_srd_p = torch.searchsorted(
                                                srd_key, c_srd
                                            ).clamp(max=srd_key.numel() - 1)
                                            nov_p = nov_p & (srd_key[idx_srd_p] != c_srd)

                                        nov_idx = torch.where(nov_p)[0]
                                        c_pair = c_pair[nov_idx]
                                        if c_pair.numel() > 0:
                                            row_b = c_pair
                                            dst_b = c_obj[nov_idx]
                                            rd_idx_b = c_rd[nov_idx]
                                            prior_b = c_w[nov_idx]
                                            peer_source = sp_s[r3_idx[nov_idx]]
                                            has_peer_cands = has_peer_cands.index_fill(0, row_b, True)

                    has_same = torch.zeros_like(has_peer_cands).index_fill(0, row_s, True)
                    has_local = has_same.index_fill(0, row_c, True)
                    fallback_mask = has_local & (~has_peer_cands)
                    local_pairs = torch.nonzero(fallback_mask, as_tuple=False).squeeze(-1)
                    if local_pairs.numel() > 0:
                        n_loc = local_pairs.numel()
                        pair_to_loc = torch.full((num_pairs,), -1, device=device, dtype=torch.long)
                        pair_to_loc = pair_to_loc.index_copy(0, local_pairs, torch.arange(n_loc, device=device))

                        foot_mat = k_mat.new_zeros(n_loc, num_rels)
                        if row_s.numel() > 0:
                            loc_s = pair_to_loc[row_s]
                            ms_fb = torch.where(loc_s >= 0)[0]
                            foot_mat = foot_mat.index_put((loc_s[ms_fb], rq_s[ms_fb]), mass_s[ms_fb], accumulate=True)
                        if row_c.numel() > 0:
                            loc_c = pair_to_loc[row_c]
                            mc_fb = torch.where(loc_c >= 0)[0]
                            rc_fb = re_c[mc_fb]
                            foot_mat = foot_mat.index_put(
                                (loc_c[mc_fb], rc_fb), k_mat[rc_fb, te_c[mc_fb]], accumulate=True
                            )
                        foot_sum = foot_mat.sum(dim=-1)
                        pos_loc = torch.where(foot_sum > 0)[0]
                        local_pairs = local_pairs[pos_loc]
                        if local_pairs.numel() > 0:
                            n_loc_pos = local_pairs.numel()

                            # Normalize once on the retained bridge sources. The common footprint scale cancels.
                            qr_loc = q_relation[local_pairs]
                            coupled_affinity = (foot_mat[pos_loc] @ strength) * strength[qr_loc]
                            coupled_affinity = coupled_affinity.masked_fill(~avail_rel_mask[None, :], 0.0)

                            m_rel = max(1, min(int(diffused_rel_topk), n_avail_rels))
                            aff_vals, aff_rels = torch.topk(coupled_affinity, k=m_rel, dim=-1)
                            row_aff_sum = aff_vals.sum(dim=-1, keepdim=True)
                            valid_aff = (aff_vals > 0) & (row_aff_sum > 0)
                            loc_idx_grid, col_idx = torch.where(valid_aff)
                            if loc_idx_grid.numel() > 0:
                                aff_prob = torch.where(
                                    row_aff_sum > 0,
                                    aff_vals / row_aff_sum.clamp_min(eps_f),
                                    torch.zeros_like(aff_vals),
                                )
                                q_bridge_pairs = local_pairs[loc_idx_grid]
                                q_bridge_rels = aff_rels[loc_idx_grid, col_idx]
                                q_bridge_w = aff_prob[loc_idx_grid, col_idx]

                                # Enumerate the historical relation basis. Exclude self and Same
                                # before ranking. A shared object can have several bridge relations.
                                request, pos = expand_ranges(top_rel, q_bridge_rels)
                                rows, objects = q_bridge_pairs[request], top_dst[pos]
                                weights = q_bridge_w[request] * top_prob[pos]
                                valid = (objects != q_subject[rows]) & (weights > 0)
                                if srd_key.numel():
                                    keys = (q_subject[rows] * num_rels + q_relation[rows]) * num_entities + objects
                                    idx = torch.searchsorted(srd_key, keys).clamp_max(srd_key.numel() - 1)
                                    valid = valid & (srd_key[idx] != keys)
                                valid_idx = torch.where(valid)[0]
                                row_b = torch.cat((row_b, rows[valid_idx]))
                                dst_b = torch.cat((dst_b, objects[valid_idx]))
                                rd_idx_b = torch.cat((rd_idx_b, top_idx[pos[valid_idx]]))
                                prior_b = torch.cat((prior_b, weights[valid_idx]))

        if use_role and role_facets > 0 and role_topo is not None:
            if range_selection is None:
                raise ValueError("Range requires scores from the directional encoder")
            row_r, rd_idx_r, mass_r, role_query_tail_mass = range_selection
            dst_r = role_topo["u_dst"][rd_idx_r]

        cand_group = (
            self._group_candidate_channels(
                row_s, dst_s, lag_s,
                row_cf, dst_cf, lag_cf,
                row_b, dst_b,
                row_r, dst_r,
                num_entities,
            )
            if build_plan
            else None
        )

        return {
            "context_rows": context_rows,
            "context_slot": context_slot,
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
            "prior_b": prior_b,
            # Walk rows precede bridge rows. Each walk row has a historical subject.
            "peer_source": peer_source,
            "row_r": row_r,
            "dst_r": dst_r,
            "rd_idx_r": rd_idx_r,
            "mass_r": mass_r,
            "cross_trunc_tail_mass": cross_tail_mass,
            "peer_anchor_trunc_tail_mass": peer_anc_tail_mass,
            "peer_subject_trunc_tail_mass": peer_sub_tail_mass,
            "peer_query_trunc_tail_mass": peer_query_tail_mass,
            "role_query_trunc_tail_mass": role_query_tail_mass,
            "_cross_facets_used": int(cross_facets) if (use_cross and cross_facets > 0) else -1,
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
        row_r: torch.Tensor,
        dst_r: torch.Tensor,
        num_ent: int,
    ) -> dict | None:
        """Pure structural deduplication of `(query_pair, candidate_entity)` indices across the 4 channels.

        Performs zero min/max lag reductions, zero heuristic weighting, and zero pseudocount shrinkage.
        """
        n_s, n_c, n_b, n_r = row_s.numel(), row_cf.numel(), row_b.numel(), row_r.numel()
        if n_s + n_c + n_b + n_r == 0:
            return None
        device = row_s.device

        cat_row = torch.cat((row_s, row_cf, row_b, row_r))
        cat_dst = torch.cat((dst_s, dst_cf, dst_b, dst_r))
        local_lags = torch.cat((lag_s, lag_cf))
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

        return {
            "n_s": n_s,
            "n_c": n_c,
            "n_b": n_b,
            "n_r": n_r,
            "cat_row": cat_row,
            "local_lags": local_lags,
            "cat_sc": cat_sc,
            "num_u": num_u,
            "u_row": u_row,
            "u_dst": u_dst,
            "rd_inv": rd_inv,
            "flat_idx": flat_idx,
        }
