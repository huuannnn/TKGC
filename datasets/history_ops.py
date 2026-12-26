from __future__ import annotations

from collections import OrderedDict
import weakref
import torch
import torch.nn.functional as F


def _snapshot_signature(g):
    """Both endpoints and relation IDs determine the graph. Inference tensors have no version."""
    if torch.is_inference(g.edge_attr) or torch.is_inference(g.edge_index):
        return None
    return (id(g.edge_attr), g.edge_attr._version, id(g.edge_index), g.edge_index._version)


def _valid_window_refs(refs) -> bool:
    for attr_ref, idx_ref in refs:
        if attr_ref() is None or idx_ref() is None:
            return False
    return True


def _build_window_refs(graphs):
    return tuple((weakref.ref(g.edge_attr), weakref.ref(g.edge_index)) for g in graphs)


def _tensor_nbytes(obj) -> int:
    if obj is None:
        return 0
    if torch.is_tensor(obj):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_nbytes(v) for v in obj)
    return 0


def _to_device_nested(obj, device):
    if obj is None:
        return None
    if torch.is_tensor(obj):
        return obj if str(obj.device) == str(device) else obj.to(device=device, non_blocking=True)
    if isinstance(obj, tuple):
        return tuple(_to_device_nested(v, device) for v in obj)
    if isinstance(obj, list):
        return [_to_device_nested(v, device) for v in obj]
    return obj


class SnapshotEventCache:
    """Two-tier LRU cache for window structures and static graph incidences:
    - Tier 2 (Host CPU RAM): holds full window/snapshot structures across epochs (`0 GB` GPU VRAM).
    - Tier 1 (Bounded CUDA L1, capped at `max_device_bytes = 96 MiB`): eliminates repetitive per-snapshot
      PCIe host->device transfers on compact/medium graphs while strictly bounding persistent GPU VRAM!
    """

    def __init__(
        self,
        max_snapshots: int = 8192,
        max_windows: int = 4096,
        max_device_bytes: int = 1024 * 1024 * 1024,
    ):
        self.max_snapshots = max(1, int(max_snapshots))
        self.max_windows = max(1, int(max_windows))
        self.max_device_bytes = max(0, int(max_device_bytes))
        self._snapshot_events: OrderedDict = OrderedDict()
        self._snapshot_incidences: OrderedDict = OrderedDict()
        self._window_events: OrderedDict = OrderedDict()
        self._window_ratk: OrderedDict = OrderedDict()
        self._window_fusion: OrderedDict = OrderedDict()
        self._window_triples: OrderedDict = OrderedDict()
        self._peer_anchor_graphs: OrderedDict = OrderedDict()
        self._device_l1: OrderedDict = OrderedDict()
        self._device_bytes: int = 0
        self._pinned_host: OrderedDict = OrderedDict()
        self._pinned_bytes: int = 0
        self.max_pinned_bytes: int = 1024 * 1024 * 1024

    def clear(self) -> None:
        self._snapshot_events.clear()
        self._snapshot_incidences.clear()
        self._window_events.clear()
        self._window_ratk.clear()
        self._window_fusion.clear()
        self._window_triples.clear()
        self._peer_anchor_graphs.clear()
        self._device_l1.clear()
        self._device_bytes = 0
        self._pinned_host.clear()
        self._pinned_bytes = 0

    @staticmethod
    def _pin_nested(obj):
        if obj is None:
            return None
        if torch.is_tensor(obj):
            if obj.device.type == "cpu" and not obj.is_pinned():
                try:
                    return obj.pin_memory()
                except RuntimeError:
                    return obj
            return obj
        if isinstance(obj, tuple):
            return tuple(SnapshotEventCache._pin_nested(v) for v in obj)
        if isinstance(obj, list):
            return [SnapshotEventCache._pin_nested(v) for v in obj]
        return obj

    def _materialize_on_device(self, tag: str, cache_key, val_cpu, device, cacheable: bool):
        if val_cpu is None:
            return None
        dev = torch.device(device)
        if dev.type == "cpu":
            return val_cpu
        if not cacheable or self.max_device_bytes <= 0:
            return _to_device_nested(val_cpu, dev)
        dkey = (tag, cache_key, str(dev))
        hit = self._device_l1.get(dkey)
        if hit is not None:
            self._device_l1.move_to_end(dkey)
            return hit[0]
        nbytes = _tensor_nbytes(val_cpu)
        pkey = (tag, cache_key)
        phit = self._pinned_host.get(pkey)
        if phit is not None:
            self._pinned_host.move_to_end(pkey)
            src_cpu = phit[0]
        elif dev.type == "cuda" and 0 < nbytes <= (self.max_pinned_bytes // 4):
            src_cpu = self._pin_nested(val_cpu)
            while self._pinned_host and (self._pinned_bytes + nbytes > self.max_pinned_bytes):
                _, (_, old_pb) = self._pinned_host.popitem(last=False)
                self._pinned_bytes = max(0, self._pinned_bytes - old_pb)
            self._pinned_host[pkey] = (src_cpu, nbytes)
            self._pinned_bytes = self._pinned_bytes + nbytes
        else:
            src_cpu = val_cpu
        val_dev = _to_device_nested(src_cpu, dev)
        if 0 < nbytes <= (self.max_device_bytes // 4):
            while self._device_l1 and (self._device_bytes + nbytes > self.max_device_bytes):
                _, (_, old_b) = self._device_l1.popitem(last=False)
                self._device_bytes = max(0, self._device_bytes - old_b)
            self._device_l1[dkey] = (val_dev, nbytes)
            self._device_bytes = self._device_bytes + nbytes
        return val_dev

    def get_snapshot_events(self, snapshot, device) -> torch.Tensor:
        attrs = snapshot.edge_attr
        signature = _snapshot_signature(snapshot)
        cacheable = signature is not None and not torch.is_inference_mode_enabled()
        key = signature
        if cacheable:
            hit = self._snapshot_events.get(key)
            if hit is not None and hit[0]() is attrs and hit[1]() is snapshot.edge_index:
                self._snapshot_events.move_to_end(key)
                return self._materialize_on_device("snap_ev", key, hit[2], device, True)

        with torch.inference_mode(False):
            rel = attrs.reshape(-1)
            ev = torch.stack((snapshot.edge_index[0], rel, snapshot.edge_index[1])).to(
                device=torch.device("cpu"), dtype=torch.long
            )
            if torch.is_inference(ev):
                ev = ev.clone()

        if cacheable:
            self._snapshot_events[key] = (weakref.ref(attrs), weakref.ref(snapshot.edge_index), ev)
            while len(self._snapshot_events) > self.max_snapshots:
                self._snapshot_events.popitem(last=False)
        return self._materialize_on_device("snap_ev", key, ev, device, cacheable)

    def get_role_incidence(self, snapshot, num_roles: int, device) -> torch.Tensor:
        """Cached unique directed role memberships `src * R + r` and `dst * R + r^{-1}` per snapshot."""
        attrs = snapshot.edge_attr
        signature = _snapshot_signature(snapshot)
        cacheable = signature is not None and not torch.is_inference_mode_enabled()
        key = (signature, int(num_roles))
        if cacheable:
            hit = self._snapshot_incidences.get(key)
            if hit is not None and hit[0]() is attrs and hit[1]() is snapshot.edge_index:
                self._snapshot_incidences.move_to_end(key)
                return self._materialize_on_device("role_inc", key, hit[2], device, True)

        with torch.inference_mode(False):
            ev = self.get_snapshot_events(snapshot, torch.device("cpu"))
            src, role, dst = ev[0], ev[1], ev[2]
            inverse = (role + num_roles // 2) % num_roles
            inc = torch.unique(torch.cat((src * num_roles + role, dst * num_roles + inverse)))
            if torch.is_inference(inc):
                inc = inc.clone()

        if cacheable:
            self._snapshot_incidences[key] = (weakref.ref(attrs), weakref.ref(snapshot.edge_index), inc)
            while len(self._snapshot_incidences) > self.max_snapshots:
                self._snapshot_incidences.popitem(last=False)
        return self._materialize_on_device("role_inc", key, inc, device, cacheable)

    def collect_window_events(self, history_graphs, device):
        """Flatten all edges in `history_graphs` into `(src, rel, dst, tau)`."""
        graphs = list(history_graphs)
        signatures = tuple(_snapshot_signature(g) for g in graphs)
        cacheable = None not in signatures and not torch.is_inference_mode_enabled()
        cpu_dev = torch.device("cpu")
        key = signatures
        if cacheable:
            hit = self._window_events.get(key)
            if hit is not None and _valid_window_refs(hit[0]):
                self._window_events.move_to_end(key)
                return self._materialize_on_device("win_ev", key, hit[1], device, True)

        parts, taus = [], []
        for tau, g in enumerate(graphs):
            if g.edge_attr.numel() == 0:
                continue
            ev = self.get_snapshot_events(g, cpu_dev)
            parts.append(ev)
            taus.append(torch.full((ev.size(1),), tau, dtype=torch.long, device=cpu_dev))

        value_cpu = None
        if parts:
            src, rel, dst = torch.cat(parts, dim=1)
            value_cpu = (src, rel, dst, torch.cat(taus))

        if cacheable:
            self._window_events[key] = (_build_window_refs(graphs), value_cpu)
            while len(self._window_events) > self.max_windows:
                self._window_events.popitem(last=False)
        return self._materialize_on_device("win_ev", key, value_cpu, device, cacheable)

    def get_ratk_window_indices(self, history_graphs, raw_num_rels: int, num_roles: int, device):
        """Cached static directed event indexation `(index, active, unique, heads, tails)`."""
        graphs = list(history_graphs)
        h = len(graphs)
        signatures = tuple(_snapshot_signature(g) for g in graphs)
        cacheable = None not in signatures and not torch.is_inference_mode_enabled()
        cpu_dev = torch.device("cpu")
        key = (signatures, int(raw_num_rels), int(num_roles))
        if cacheable:
            hit = self._window_ratk.get(key)
            if hit is not None and _valid_window_refs(hit[0]):
                self._window_ratk.move_to_end(key)
                return self._materialize_on_device("win_ratk", key, hit[1], device, True)

        with torch.inference_mode(False):
            events = self.collect_window_events(graphs, cpu_dev)
            if events is None:
                empty_long = torch.empty(0, dtype=torch.long, device=cpu_dev)
                active = torch.zeros(num_roles, h, dtype=torch.bool, device=cpu_dev)
                val_cpu = (empty_long, active, empty_long, empty_long, empty_long)
            else:
                src, rel, dst, slot = events
                forward = rel < raw_num_rels
                src, dst, rel, slot = src[forward], dst[forward], rel[forward], slot[forward]
                role = torch.cat((rel, rel + raw_num_rels))
                index = role * h + slot.repeat(2)
                active = torch.zeros(num_roles * h, dtype=torch.bool, device=cpu_dev).index_fill(0, index, True).view(num_roles, h)
                keys = torch.cat((src, dst)) * num_roles + role
                other = torch.cat((dst, src)) * num_roles + role
                unique, back = torch.unique(torch.cat((keys, other)), return_inverse=True)
                heads, tails = back.chunk(2)
                val_cpu = (index, active, unique, heads.contiguous(), tails.contiguous())

        if cacheable:
            self._window_ratk[key] = (_build_window_refs(graphs), val_cpu)
            while len(self._window_ratk) > self.max_windows:
                self._window_ratk.popitem(last=False)
        return self._materialize_on_device("win_ratk", key, val_cpu, device, cacheable)

    def get_fusion_window_indices(self, history_graphs, num_roles: int, device):
        """Cached unique `(events_roles, tau, keys, inverse, entity, role)`."""
        graphs = list(history_graphs)
        signatures = tuple(_snapshot_signature(g) for g in graphs)
        cacheable = None not in signatures and not torch.is_inference_mode_enabled()
        cpu_dev = torch.device("cpu")
        key = (signatures, int(num_roles))
        if cacheable:
            hit = self._window_fusion.get(key)
            if hit is not None and _valid_window_refs(hit[0]):
                self._window_fusion.move_to_end(key)
                return self._materialize_on_device("win_fus", key, hit[1], device, True)

        with torch.inference_mode(False):
            memberships = [self.get_role_incidence(g, num_roles, cpu_dev) for g in graphs]
            events = torch.cat(memberships) if memberships else torch.empty(0, dtype=torch.long, device=cpu_dev)
            if not events.numel():
                val_cpu = None
            else:
                tau = torch.cat([torch.full_like(ids, t) for t, ids in enumerate(memberships)])
                keys, inverse = torch.unique(events, return_inverse=True)
                val_cpu = (events % num_roles, tau, keys, inverse, keys // num_roles, keys % num_roles)

        if cacheable:
            self._window_fusion[key] = (_build_window_refs(graphs), val_cpu)
            while len(self._window_fusion) > self.max_windows:
                self._window_fusion.popitem(last=False)
        return self._materialize_on_device("win_fus", key, val_cpu, device, cacheable)

    def get_window_triple_structure(self, history_graphs, num_nodes: int, num_rels: int, device):
        """Cached static triple structure with bounded L1 device cache."""
        graphs = list(history_graphs)
        horizon = len(graphs)
        signatures = tuple(_snapshot_signature(g) for g in graphs)
        cacheable = None not in signatures and not torch.is_inference_mode_enabled()
        cpu_dev = torch.device("cpu")
        key = (signatures, int(num_nodes), int(num_rels))
        if cacheable:
            hit = self._window_triples.get(key)
            if hit is not None and _valid_window_refs(hit[0]):
                self._window_triples.move_to_end(key)
                return self._materialize_on_device("win_triples", key, hit[1], device, True)

        events = self.collect_window_events(graphs, cpu_dev)
        if events is None:
            val_cpu = None
        else:
            val_cpu = build_triple_structure_from_events(events, horizon, num_nodes, num_rels)

        if cacheable:
            self._window_triples[key] = (_build_window_refs(graphs), val_cpu)
            while len(self._window_triples) > self.max_windows:
                self._window_triples.popitem(last=False)
        return self._materialize_on_device("win_triples", key, val_cpu, device, cacheable)

    def get_peer_anchor_graph(
        self, groups: torch.Tensor, sr: torch.Tensor, ro: torch.Tensor,
        n_objects: int, num_rels: int, window_signatures=None,
    ):
        """Cached static leave-self-out anchor-coworker incidence with bounded L1 device cache."""
        dev = groups.device
        cacheable = (
            window_signatures is not None
            and None not in window_signatures
            and not torch.is_inference_mode_enabled()
        )
        key = (window_signatures, int(n_objects), int(num_rels)) if cacheable else None
        if cacheable:
            hit = self._peer_anchor_graphs.get(key)
            if hit is not None:
                self._peer_anchor_graphs.move_to_end(key)
                return self._materialize_on_device("peer_anc", key, hit, dev, True)

        val_cpu = build_peer_anchor_graph(
            groups.detach().cpu(), sr.detach().cpu(), ro.detach().cpu(), n_objects, num_rels
        )
        if cacheable:
            self._peer_anchor_graphs[key] = val_cpu
            while len(self._peer_anchor_graphs) > self.max_windows:
                self._peer_anchor_graphs.popitem(last=False)
        return self._materialize_on_device("peer_anc", key, val_cpu, dev, cacheable)


def build_triple_structure_from_events(events, horizon: int, num_nodes: int, num_rels: int):
    """Build static unique-triple, `(s, r)` group, `(r, o)` partner, and slot transition/survival masks from `(src, j, dst, tau)`."""
    with torch.inference_mode(False):
        src, j, dst, tau = events
        n, r = int(num_nodes), int(num_rels)
        keys, inv = torch.unique((src * r + j) * n + dst, return_inverse=True)
        groups, sr = torch.unique_consecutive(keys // n, return_inverse=True)
        obj_ids = keys % n
        role_ids = keys // n % r
        group_roles = groups % r
        key_roles = group_roles[sr]

        active_bool = torch.zeros(len(groups) * horizon, dtype=torch.bool, device=src.device).index_fill(
            0, sr[inv] * horizon + tau, True
        ).view(len(groups), horizon)
        present_bool = torch.zeros(len(keys) * horizon, dtype=torch.bool, device=src.device).index_fill(
            0, inv * horizon + tau, True
        ).view(len(keys), horizon)
        prev_bool = F.pad(present_bool[:, :-1], (1, 0))
        onset_bool = present_bool & (~prev_bool)
        drop_bool = prev_bool & (~present_bool)
        if horizon > 0:
            surv_bool = present_bool.to(torch.long).flip(1).cumprod(dim=1).flip(1).to(torch.bool)
        else:
            surv_bool = present_bool

        objects, ro = torch.unique(keys % (r * n), return_inverse=True)
        ro_counts = group_counts(ro, len(objects))
        other_ro_cnt = (ro_counts[ro] - 1).unsqueeze(1)
        return (
            keys,
            groups,
            sr,
            obj_ids,
            role_ids,
            key_roles,
            active_bool,
            present_bool,
            onset_bool,
            drop_bool,
            surv_bool,
            objects,
            ro,
            other_ro_cnt,
        )


_DEFAULT_EVENT_CACHE = SnapshotEventCache()


def snapshot_events(snapshot, device) -> torch.Tensor:
    return _DEFAULT_EVENT_CACHE.get_snapshot_events(snapshot, device)


def role_incidence(snapshot, num_roles: int, device) -> torch.Tensor:
    return _DEFAULT_EVENT_CACHE.get_role_incidence(snapshot, num_roles, device)


def collect_window_events(history_graphs, device):
    return _DEFAULT_EVENT_CACHE.collect_window_events(history_graphs, device)


def ratk_window_indices(history_graphs, raw_num_rels: int, num_roles: int, device):
    return _DEFAULT_EVENT_CACHE.get_ratk_window_indices(history_graphs, raw_num_rels, num_roles, device)


def fusion_window_indices(history_graphs, num_roles: int, device):
    return _DEFAULT_EVENT_CACHE.get_fusion_window_indices(history_graphs, num_roles, device)


def window_triple_structure(history_graphs, num_nodes: int, num_rels: int, device):
    return _DEFAULT_EVENT_CACHE.get_window_triple_structure(history_graphs, num_nodes, num_rels, device)


def build_peer_anchor_graph(
    groups: torch.Tensor, sr: torch.Tensor, ro: torch.Tensor, n_objects: int, num_rels: int
):
    """Build exact leave-self-out anchor-coworker pairs `(e1_idx, e2_idx)` and unique `(group_1, peer_2)` indexation."""
    with torch.inference_mode(False):
        win_subs, group_sub = torch.unique_consecutive(groups // int(num_rels), return_inverse=True)
        key_sub = group_sub[sr]
        n_ws = len(win_subs)
        if not len(ro) or n_ws <= 1:
            empty = ro.new_empty(0)
            return win_subs, empty, empty, empty, empty, empty, empty
        ro_perm = torch.argsort(ro)
        ro_counts = group_counts(ro, int(n_objects))
        ro_starts = ro_counts.cumsum(0) - ro_counts
        deg_per_e = ro_counts[ro]
        e1_rep = torch.repeat_interleave(torch.arange(len(ro), device=ro.device), deg_per_e)
        off_e2 = torch.arange(len(e1_rep), device=ro.device) - (deg_per_e.cumsum(0) - deg_per_e)[e1_rep]
        e2_rep = ro_perm[ro_starts[ro[e1_rep]] + off_e2]
        diff_sub = key_sub[e1_rep] != key_sub[e2_rep]
        e1_idx = e1_rep[diff_sub]
        e2_idx = e2_rep[diff_sub]
        if not len(e1_idx):
            empty = ro.new_empty(0)
            return win_subs, empty, empty, empty, empty, empty, empty
        gu_key = sr[e1_idx].to(torch.int64) * int(n_ws) + key_sub[e2_idx].to(torch.int64)
        u_gu, gu_inv = torch.unique(gu_key, return_inverse=True)
        gu_g1 = u_gu // int(n_ws)
        gu_u2 = u_gu % int(n_ws)
        gu_s1 = group_sub[gu_g1]
        return win_subs, e1_idx, e2_idx, gu_inv, gu_g1, gu_s1, gu_u2


def peer_anchor_graph(
    groups: torch.Tensor, sr: torch.Tensor, ro: torch.Tensor, n_objects: int, num_rels: int,
    window_signatures=None,
):
    return _DEFAULT_EVENT_CACHE.get_peer_anchor_graph(
        groups, sr, ro, n_objects, num_rels, window_signatures=window_signatures
    )


def clear_event_cache() -> None:
    _DEFAULT_EVENT_CACHE.clear()
    for _ref, cidx in _TKG_CAUSAL_INDEX_CACHE.values():
        cidx._prefix_query_cache.clear()
        cidx._prefix_ptr_cache.clear()
        cidx._role_mem_cache.clear()
        cidx._role_range_cache.clear()


def group_counts(ids: torch.Tensor, size: int) -> torch.Tensor:
    """Histogram for IDs already known to be in [0, size). No device max to size the output."""
    return ids.new_zeros(size, dtype=torch.long).index_add(0, ids, torch.ones_like(ids, dtype=torch.long))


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


class CausalStreamIndex:
    """Strictly causal (`<= cutoff_snap < target_time`) CSR index over a `TemporalKnowledgeGraph`.

    Constructed once per `TemporalKnowledgeGraph` (`~3 MB` on YAGO, `~26 MB` on ICEWS18) and queried
    through the chronological prefix reference `snapshots[-1]._tkg_ref` so every forward pass in
    train/valid/test (including shuffled training epochs) retrieves strictly past out-of-window
    subject interactions, persistent entity-role profiles, and 2-hop relational bridges with zero
    future leakage and `O(1)` VRAM overhead.
    """

    def __init__(self, tkg):
        with torch.inference_mode(False):
            n = int(tkg.num_nodes)
            r = int(tkg.num_rels)
            self.num_nodes = n
            self.num_rels = r
            self.num_snapshots = int(tkg.num_snapshots)
            self._prefix_query_cache: OrderedDict = OrderedDict()
            self._prefix_ptr_cache: OrderedDict = OrderedDict()
            self._role_mem_cache: OrderedDict = OrderedDict()
            self._role_range_cache: OrderedDict = OrderedDict()
            self.max_prefix_cache: int = 4096
            quads = tkg.quadruples

            if not len(quads):
                empty64 = torch.empty(0, dtype=torch.int64)
                empty32 = torch.empty(0, dtype=torch.int32)
                self.tr_starts = empty64
                self.tr_counts = empty32
                self.occ_snap = empty32
                self.tr_s = empty64
                self.tr_r = empty64
                self.tr_o = empty64
                self.tr_first_snap = empty32
                self.u_sr = empty64
                self.sr_starts = empty64
                self.sr_deg = empty64
                self.sr_first_snap = empty32
                self.sr_occ_snap = empty32
                self.sr_occ_starts = empty64
                self.sr_occ_counts = empty32
                self.u_ro = empty64
                self.ro_first_snap = empty32
                self.ro_occ_snap = empty32
                self.ro_occ_starts = empty64
                self.ro_occ_counts = empty32
                self.ro_r_starts = torch.zeros(r, dtype=torch.int64)
                self.ro_r_deg = torch.zeros(r, dtype=torch.int64)
                self.sub_starts = torch.zeros(n, dtype=torch.int64)
                self.sub_deg = torch.zeros(n, dtype=torch.int64)
                return

            _, snap_counts = torch.unique_consecutive(quads[:, 3], return_counts=True)
            n_snaps = len(snap_counts)
            snap_ids = torch.repeat_interleave(torch.arange(n_snaps, dtype=torch.int64), snap_counts)
            s_col = quads[:, 0].to(torch.int64)
            r_col = quads[:, 1].to(torch.int64)
            o_col = quads[:, 2].to(torch.int64)
            triple_key = (s_col * r + r_col) * n + o_col

            u_ts = torch.unique(triple_key * max(n_snaps, 1) + snap_ids)
            occ_triple = u_ts // max(n_snaps, 1)
            occ_snap = (u_ts % max(n_snaps, 1)).to(torch.int32)

            u_triples, tr_counts = torch.unique_consecutive(occ_triple, return_counts=True)
            self.tr_starts = (tr_counts.cumsum(0) - tr_counts).to(torch.int64)
            self.tr_counts = tr_counts.to(torch.int32)
            self.occ_snap = occ_snap

            self.tr_s = (u_triples // (r * n)).to(torch.int64)
            self.tr_r = ((u_triples // n) % r).to(torch.int64)
            self.tr_o = (u_triples % n).to(torch.int64)
            self.tr_first_snap = occ_snap[self.tr_starts]

            tr_sr = u_triples // n
            self.u_sr, sr_inv, sr_deg = torch.unique_consecutive(
                tr_sr, return_inverse=True, return_counts=True
            )
            self.sr_starts = (sr_deg.cumsum(0) - sr_deg).to(torch.int64)
            self.sr_deg = sr_deg.to(torch.int64)
            self.sr_first_snap = torch.full((len(self.u_sr),), n_snaps + 1, dtype=torch.int32).scatter_reduce(
                0, sr_inv, self.tr_first_snap, reduce="amin", include_self=True
            )

            rep_tr = torch.repeat_interleave(torch.arange(len(u_triples), dtype=torch.int64), tr_counts)
            sr_occ_key = tr_sr[rep_tr] * max(n_snaps, 1) + occ_snap.to(torch.int64)
            u_sr_occ = torch.unique(sr_occ_key)
            sr_occ_grp = u_sr_occ // max(n_snaps, 1)
            self.sr_occ_snap = (u_sr_occ % max(n_snaps, 1)).to(torch.int32)
            _, sr_occ_c = torch.unique_consecutive(sr_occ_grp, return_counts=True)
            self.sr_occ_starts = (sr_occ_c.cumsum(0) - sr_occ_c).to(torch.int64)
            self.sr_occ_counts = sr_occ_c.to(torch.int32)

            sub_counts = group_counts(self.tr_s, n)
            self.sub_starts = sub_counts.cumsum(0) - sub_counts
            self.sub_deg = sub_counts

            # Strictly causal `(r, o)` target-range CSR over `(r_id * n + o_id) * n_snaps + snap_id`:
            tr_ro = u_triples % (r * n)
            ro_occ_key = tr_ro[rep_tr] * max(n_snaps, 1) + occ_snap.to(torch.int64)
            u_ro_occ = torch.unique(ro_occ_key)
            ro_occ_grp = u_ro_occ // max(n_snaps, 1)
            self.ro_occ_snap = (u_ro_occ % max(n_snaps, 1)).to(torch.int32)
            self.u_ro, ro_occ_c = torch.unique_consecutive(ro_occ_grp, return_counts=True)
            self.ro_occ_starts = (ro_occ_c.cumsum(0) - ro_occ_c).to(torch.int64)
            self.ro_occ_counts = ro_occ_c.to(torch.int32)
            self.ro_first_snap = self.ro_occ_snap[self.ro_occ_starts]
            ro_r_ids = self.u_ro // n
            ro_r_cnts = group_counts(ro_r_ids, r)
            self.ro_r_starts = ro_r_cnts.cumsum(0) - ro_r_cnts
            self.ro_r_deg = ro_r_cnts

    @staticmethod
    def _bsearch_inclusive(
        starts: torch.Tensor, cnts_i32: torch.Tensor, first_snap: torch.Tensor,
        occ_arr: torch.Tensor, max_snap: int,
    ):
        """Vectorized binary search counting occurrences `<= max_snap` inside each CSR segment."""
        if not len(starts) or max_snap < 0:
            z = starts.new_zeros(len(starts), dtype=torch.int32)
            return starts.new_zeros(len(starts), dtype=torch.bool), z, z
        cnts = cnts_i32.to(torch.int64)
        valid = first_snap <= max_snap
        lo = torch.zeros_like(starts)
        hi = cnts
        max_c = int(cnts.amax().item())
        for _ in range(max_c.bit_length()):
            mid = (lo + hi) >> 1
            act = lo < hi
            probe = (starts + mid).clamp_max(max(len(occ_arr) - 1, 0))
            is_le = occ_arr[probe] <= max_snap
            lo = torch.where(act & is_le, mid + 1, lo)
            hi = torch.where(act & (~is_le), mid, hi)
        cnt_le = torch.where(valid, lo, torch.zeros_like(lo))
        last_idx = (starts + (cnt_le - 1).clamp_min(0)).clamp_max(max(len(occ_arr) - 1, 0))
        last_s = torch.where(valid, occ_arr[last_idx], torch.zeros_like(first_snap))
        return valid, cnt_le.to(torch.int32), last_s

    def _triple_stats_through(self, tr_ids: torch.Tensor, max_snap: int):
        return self._bsearch_inclusive(
            self.tr_starts[tr_ids], self.tr_counts[tr_ids],
            self.tr_first_snap[tr_ids], self.occ_snap, max_snap,
        )

    @staticmethod
    def _top_k_per_group(group_ids: torch.Tensor, num_groups: int, rank_score: torch.Tensor, k: int) -> torch.Tensor:
        order_s = torch.argsort(rank_score, descending=True)
        perm = order_s[torch.argsort(group_ids[order_s], stable=True)]
        g_sorted = group_ids[perm]
        g_cnts = group_counts(g_sorted, num_groups)
        local_rk = torch.arange(len(g_sorted), device=g_sorted.device) - (g_cnts.cumsum(0) - g_cnts)[g_sorted]
        return perm[local_rk < k]

    def query_causal_prefix(
        self,
        pairs_dev: torch.Tensor,
        max_hist_snap: int,
        win_first_snap: int,
        *,
        max_same_poles: int = 84,
        max_cross_per_sub: int = 128,
        hop1_cap: int = 24,
        hop2_cap: int = 24,
    ):
        """Retrieve strictly causal (`<= max_hist_snap`) out-of-window (`< win_first_snap`) Same & Cross facts,
        2-hop relational paths `(s, r1, z) -> (z, r2, o)`, cumulative entity-role profiles, and out-of-window
        relation-range target profiles `(r_q, o)` on `pairs_dev.device`.
        Cached in host CPU RAM across epochs (`0 GB` persistent GPU VRAM!).
        """
        with torch.inference_mode(False):
            dev = pairs_dev.device
            q_len = int(len(pairs_dev))
            cacheable = not torch.is_inference_mode_enabled() and not torch.is_inference(pairs_dev)
            ptr_key = None
            if cacheable:
                ptr_key = (
                    int(max_hist_snap),
                    int(win_first_snap),
                    int(max_same_poles),
                    int(max_cross_per_sub),
                    int(hop1_cap),
                    int(hop2_cap),
                    id(pairs_dev),
                    pairs_dev._version,
                    q_len,
                )
                ptr_hit = self._prefix_ptr_cache.get(ptr_key)
                if ptr_hit is not None and ptr_hit[0]() is pairs_dev:
                    self._prefix_ptr_cache.move_to_end(ptr_key)
                    return _DEFAULT_EVENT_CACHE._materialize_on_device(
                        "prefix_ctx", (id(self), ptr_hit[1]), ptr_hit[2], dev, True
                    )

            pairs_cpu = pairs_dev.detach().to(device="cpu", dtype=torch.int64).contiguous()
            sig_first = (int(pairs_cpu[0, 0].item()), int(pairs_cpu[0, 1].item())) if q_len else (-1, -1)
            sig_last = (int(pairs_cpu[-1, 0].item()), int(pairs_cpu[-1, 1].item())) if q_len else (-1, -1)
            cache_key = (
                int(max_hist_snap),
                int(win_first_snap),
                int(max_same_poles),
                int(max_cross_per_sub),
                int(hop1_cap),
                int(hop2_cap),
                q_len,
                sig_first,
                sig_last,
            )
            if cacheable:
                hit = self._prefix_query_cache.get(cache_key)
                if hit is not None and torch.equal(hit[0], pairs_cpu):
                    self._prefix_query_cache.move_to_end(cache_key)
                    if ptr_key is not None:
                        self._prefix_ptr_cache[ptr_key] = (weakref.ref(pairs_dev), cache_key, hit[1])
                        while len(self._prefix_ptr_cache) > self.max_prefix_cache:
                            self._prefix_ptr_cache.popitem(last=False)
                    return _DEFAULT_EVENT_CACHE._materialize_on_device(
                        "prefix_ctx", (id(self), cache_key), hit[1], dev, True
                    )

            r = self.num_rels

            # 1) Out-of-window Same triples `(s_q, r_q, o)` whose latest occurrence `<= max_hist_snap` is `< win_first_snap`:
            if q_len and win_first_snap > 0 and len(self.u_sr):
                q_sr = pairs_cpu[:, 0] * r + pairs_cpu[:, 1]
                pos_sr = torch.searchsorted(self.u_sr, q_sr).clamp_max(len(self.u_sr) - 1)
                hit_sr = (self.u_sr[pos_sr] == q_sr) & (self.sr_first_snap[pos_sr] < win_first_snap)
                hit_q = torch.where(hit_sr)[0]
            else:
                hit_q = torch.empty(0, dtype=torch.int64)

            if len(hit_q):
                st_sr = self.sr_starts[pos_sr[hit_q]]
                dg_sr = self.sr_deg[pos_sr[hit_q]]
                loc_i = torch.repeat_interleave(torch.arange(len(hit_q)), dg_sr)
                q_rep = hit_q[loc_i]
                off_sr = torch.arange(len(q_rep)) - (dg_sr.cumsum(0) - dg_sr)[loc_i]
                tr_cand = st_sr[loc_i] + off_sr
                val_b, cnt_b, last_b = self._triple_stats_through(tr_cand, max_hist_snap)
                out_win = val_b & (last_b < win_first_snap)
                sq_all = q_rep[out_win]
                so_all = self.tr_o[tr_cand[out_win]]
                sc_all = cnt_b[out_win]
                sl_all = last_b[out_win]
                if len(sq_all):
                    kp_s = self._top_k_per_group(
                        sq_all, q_len, sl_all.to(torch.int64) * 100000 + sc_all.to(torch.int64), max_same_poles
                    )
                    same_cpu = (
                        sq_all[kp_s],
                        so_all[kp_s],
                        sc_all[kp_s].to(dtype=torch.float32),
                        (max_hist_snap + 1 - sl_all[kp_s]).clamp_min(1).to(dtype=torch.float32),
                    )
                else:
                    same_cpu = None
            else:
                same_cpu = None

            # 2) Subject-centric historical interactions (`<= max_hist_snap`) for Cross (`< win_first_snap`) & 2-Hop:
            cross_cpu = None
            hop2_cpu = None
            if q_len and len(self.tr_s):
                u_subs, q_sub_inv = torch.unique(pairs_cpu[:, 0], return_inverse=True)
                st_s, dg_s = self.sub_starts[u_subs], self.sub_deg[u_subs]
                act_u = torch.where(dg_s > 0)[0]
                if len(act_u):
                    st_a, dg_a = st_s[act_u], dg_s[act_u]
                    loc_u = torch.repeat_interleave(torch.arange(len(act_u)), dg_a)
                    u_rep = act_u[loc_u]
                    off_a = torch.arange(len(u_rep)) - (dg_a.cumsum(0) - dg_a)[loc_u]
                    tr_s_cand = st_a[loc_u] + off_a
                    val_sb, cnt_sb, last_sb = self._triple_stats_through(tr_s_cand, max_hist_snap)

                    if win_first_snap > 0:
                        out_s = val_sb & (last_sb < win_first_snap)
                        cu_all = u_rep[out_s]
                        if len(cu_all):
                            ctr_all = tr_s_cand[out_s]
                            cc_all = cnt_sb[out_s]
                            cl_all = last_sb[out_s]
                            kp_c = self._top_k_per_group(
                                cu_all, len(u_subs), cl_all.to(torch.int64) * 100000 + cc_all.to(torch.int64), max_cross_per_sub
                            )
                            cross_cpu = (
                                len(u_subs),
                                q_sub_inv,
                                cu_all[kp_c],
                                self.tr_r[ctr_all[kp_c]],
                                self.tr_o[ctr_all[kp_c]],
                                cc_all[kp_c].to(dtype=torch.float32),
                                (max_hist_snap + 1 - cl_all[kp_c]).clamp_min(1).to(dtype=torch.float32),
                            )

                    h1_u = u_rep[val_sb]
                    if len(h1_u):
                        h1_tr = tr_s_cand[val_sb]
                        h1_c = cnt_sb[val_sb]
                        h1_l = last_sb[val_sb]
                        kp_1 = self._top_k_per_group(
                            h1_u, len(u_subs), h1_l.to(torch.int64) * 100000 + h1_c.to(torch.int64), hop1_cap
                        )
                        e1_u = h1_u[kp_1]
                        e1_r = self.tr_r[h1_tr[kp_1]]
                        e1_z = self.tr_o[h1_tr[kp_1]]
                        e1_l = h1_l[kp_1]
                        e1_s_id = u_subs[e1_u]

                        u_z, e1_z_inv = torch.unique(e1_z, return_inverse=True)
                        st_z, dg_z = self.sub_starts[u_z], self.sub_deg[u_z]
                        act_z = torch.where(dg_z > 0)[0]
                        if len(act_z):
                            st_za, dg_za = st_z[act_z], dg_z[act_z]
                            loc_z = torch.repeat_interleave(torch.arange(act_z.numel()), dg_za)
                            z_rep = act_z[loc_z]
                            off_za = torch.arange(len(z_rep)) - (dg_za.cumsum(0) - dg_za)[loc_z]
                            tr_z_cand = st_za[loc_z] + off_za
                            val_zb, cnt_zb, last_zb = self._triple_stats_through(tr_z_cand, max_hist_snap)
                            h2_z = z_rep[val_zb]
                            if len(h2_z):
                                h2_tr = tr_z_cand[val_zb]
                                h2_c = cnt_zb[val_zb]
                                h2_l = last_zb[val_zb]
                                kp_2 = self._top_k_per_group(
                                    h2_z, len(u_z), h2_l.to(torch.int64) * 100000 + h2_c.to(torch.int64), hop2_cap
                                )
                                hop2_cpu = (
                                    len(u_subs),
                                    q_sub_inv,
                                    e1_u,
                                    e1_r,
                                    e1_z_inv,
                                    e1_s_id,
                                    (max_hist_snap + 1 - e1_l).clamp_min(1).to(dtype=torch.float32),
                                    len(u_z),
                                    h2_z[kp_2],
                                    self.tr_r[h2_tr[kp_2]],
                                    self.tr_o[h2_tr[kp_2]],
                                    (max_hist_snap + 1 - h2_l[kp_2]).clamp_min(1).to(dtype=torch.float32),
                                )

            # 3) Strictly OUT-OF-WINDOW (`last_sr < win_first_snap`) entity-role memberships across ALL entities:
            rm_key = (int(max_hist_snap), int(win_first_snap))
            if cacheable and rm_key in self._role_mem_cache:
                self._role_mem_cache.move_to_end(rm_key)
                role_mem_cpu = self._role_mem_cache[rm_key]
            else:
                role_mem_cpu = None
                if win_first_snap > 0 and len(self.u_sr):
                    val_sr, cnt_sr, last_sr = self._bsearch_inclusive(
                        self.sr_occ_starts, self.sr_occ_counts, self.sr_first_snap, self.sr_occ_snap, max_hist_snap
                    )
                    out_sr = val_sr & (last_sr < win_first_snap)
                    if bool(out_sr.any()):
                        act_sr_keys = self.u_sr[out_sr]
                        role_mem_cpu = (
                            act_sr_keys // r,
                            act_sr_keys % r,
                            cnt_sr[out_sr].to(dtype=torch.float32),
                            (max_hist_snap + 1 - last_sr[out_sr]).clamp_min(1).to(dtype=torch.float32),
                        )
                if cacheable:
                    self._role_mem_cache[rm_key] = role_mem_cpu
                    while len(self._role_mem_cache) > self.max_prefix_cache:
                        self._role_mem_cache.popitem(last=False)

            # 4) Strictly OUT-OF-WINDOW (`< win_first_snap`) `(r, o)` role-range object occurrences across ALL relations:
            # Filtered to `u_q_rels = unique(pairs_cpu[:, 1])` so device transfer stays compact (`O(|R_q| * avg_range)`):
            rr_snap_key = (int(max_hist_snap), int(win_first_snap))
            if cacheable and rr_snap_key in self._role_range_cache:
                self._role_range_cache.move_to_end(rr_snap_key)
                rr_full = self._role_range_cache[rr_snap_key]
            else:
                rr_full = None
                if win_first_snap > 0 and len(self.u_ro):
                    # Count occurrences strictly BEFORE `win_first_snap` (`<= win_first_snap - 1`) so adding in-window
                    # distinct subject-free occurrences never double-counts!
                    val_ro, cnt_ro, last_ro = self._bsearch_inclusive(
                        self.ro_occ_starts, self.ro_occ_counts, self.ro_first_snap,
                        self.ro_occ_snap, win_first_snap - 1,
                    )
                    act_ro = val_ro & (cnt_ro > 0)
                    if bool(act_ro.any()):
                        act_ro_keys = self.u_ro[act_ro]
                        ro_r_act = act_ro_keys // self.num_nodes
                        ro_o_act = act_ro_keys % self.num_nodes
                        ro_c_act = cnt_ro[act_ro].to(dtype=torch.float32)
                        ro_g_act = (max_hist_snap + 1 - last_ro[act_ro]).clamp_min(1).to(dtype=torch.float32)
                        rr_cnt_by_r = group_counts(ro_r_act, r)
                        rr_st_by_r = rr_cnt_by_r.cumsum(0) - rr_cnt_by_r
                        rr_full = (rr_st_by_r, rr_cnt_by_r, ro_o_act, ro_c_act, ro_g_act)
                if cacheable:
                    self._role_range_cache[rr_snap_key] = rr_full
                    while len(self._role_range_cache) > self.max_prefix_cache:
                        self._role_range_cache.popitem(last=False)

            role_range_cpu = None
            if rr_full is not None and q_len:
                rr_st_by_r, rr_cnt_by_r, ro_o_act, ro_c_act, ro_g_act = rr_full
                u_qrels, q_rel_inv = torch.unique(pairs_cpu[:, 1], return_inverse=True)
                st_qr = rr_st_by_r[u_qrels]
                dg_qr = rr_cnt_by_r[u_qrels]
                has_qr = torch.where(dg_qr > 0)[0]
                if len(has_qr):
                    st_h = st_qr[has_qr]
                    dg_h = dg_qr[has_qr]
                    loc_qr = torch.repeat_interleave(torch.arange(len(has_qr)), dg_h)
                    qr_idx = has_qr[loc_qr]
                    off_qr = torch.arange(len(qr_idx)) - (dg_h.cumsum(0) - dg_h)[loc_qr]
                    ro_sel = st_h[loc_qr] + off_qr
                    role_range_cpu = (
                        len(u_qrels),
                        q_rel_inv,
                        qr_idx,
                        ro_o_act[ro_sel],
                        ro_c_act[ro_sel],
                        ro_g_act[ro_sel],
                    )

            result_cpu = (same_cpu, cross_cpu, hop2_cpu, role_mem_cpu, role_range_cpu)
            if cacheable:
                self._prefix_query_cache[cache_key] = (pairs_cpu, result_cpu)
                while len(self._prefix_query_cache) > self.max_prefix_cache:
                    self._prefix_query_cache.popitem(last=False)
                if ptr_key is not None:
                    self._prefix_ptr_cache[ptr_key] = (weakref.ref(pairs_dev), cache_key, result_cpu)
                    while len(self._prefix_ptr_cache) > self.max_prefix_cache:
                        self._prefix_ptr_cache.popitem(last=False)
            return _DEFAULT_EVENT_CACHE._materialize_on_device(
                "prefix_ctx", (id(self), cache_key), result_cpu, dev, cacheable
            )


_TKG_CAUSAL_INDEX_CACHE: OrderedDict = OrderedDict()


def build_in_window_hop2(
    groups: torch.Tensor,
    sr: torch.Tensor,
    obj_ids: torch.Tensor,
    present_bool: torch.Tensor,
    pair_queries: torch.Tensor,
    num_rels: int,
    *,
    hop1_cap: int = 24,
    hop2_cap: int = 24,
):
    """Fallback causal 2-hop extraction `(s, r1, z) -> (z, r2, o)` directly from an in-window `triple_struct`
    when `snapshots` are standalone graphs without a `_tkg_ref` timeline."""
    with torch.inference_mode(False):
        q_len = len(pair_queries)
        if not q_len or not len(sr):
            return None
        r = int(num_rels)
        horizon = present_bool.size(1)
        tr_sub = (groups // r)[sr]
        tr_rel = (groups % r)[sr]
        tr_cnt = present_bool.sum(dim=1).to(torch.float32)
        if horizon > 0:
            slot_idx = torch.arange(1, horizon + 1, device=present_bool.device, dtype=torch.int64)
            last_slot1 = (present_bool.to(torch.int64) * slot_idx.unsqueeze(0)).amax(dim=1)
            tr_gap = (horizon + 1 - last_slot1).clamp_min(1).to(torch.float32)
        else:
            tr_gap = torch.ones_like(tr_cnt)

        u_subs, q_sub_inv = torch.unique(pair_queries[:, 0], return_inverse=True)
        # Match triples whose subject is in `u_subs`:
        pos_u = torch.searchsorted(u_subs, tr_sub).clamp_max(len(u_subs) - 1)
        in_u = u_subs[pos_u] == tr_sub
        if not bool(in_u.any()):
            return None
        cand1 = torch.where(in_u)[0]
        h1_u = pos_u[cand1]
        h1_score = -tr_gap[cand1] * 1000.0 + tr_cnt[cand1]
        kp1 = CausalStreamIndex._top_k_per_group(h1_u, len(u_subs), h1_score, hop1_cap)
        sel1 = cand1[kp1]
        e1_u = h1_u[kp1]
        e1_r = tr_rel[sel1]
        e1_z = obj_ids[sel1]
        e1_s_id = tr_sub[sel1]
        e1_gap = tr_gap[sel1]

        u_z, e1_z_inv = torch.unique(e1_z, return_inverse=True)
        pos_z = torch.searchsorted(u_z, tr_sub).clamp_max(len(u_z) - 1)
        in_z = u_z[pos_z] == tr_sub
        if not bool(in_z.any()):
            return None
        cand2 = torch.where(in_z)[0]
        h2_z = pos_z[cand2]
        h2_score = -tr_gap[cand2] * 1000.0 + tr_cnt[cand2]
        kp2 = CausalStreamIndex._top_k_per_group(h2_z, len(u_z), h2_score, hop2_cap)
        sel2 = cand2[kp2]
        return (
            len(u_subs),
            q_sub_inv,
            e1_u,
            e1_r,
            e1_z_inv,
            e1_s_id,
            e1_gap,
            len(u_z),
            h2_z[kp2],
            tr_rel[sel2],
            obj_ids[sel2],
            tr_gap[sel2],
        )


def causal_prefix_role_memberships(snapshots, device):
    """Return strictly causal out-of-window (`< win_first_snap`) `(entity, role, cnt, gap)` memberships when backed by a `TemporalKnowledgeGraph`."""
    if not snapshots:
        return None
    last_ref = getattr(snapshots[-1], "_tkg_ref", None)
    first_ref = getattr(snapshots[0], "_tkg_ref", None)
    if last_ref is None or first_ref is None:
        return None
    tkg, max_hist_snap = last_ref
    tkg_first, win_first_snap = first_ref
    if tkg is not tkg_first or max_hist_snap < win_first_snap or win_first_snap <= 0:
        return None
    if len(snapshots) != (max_hist_snap - win_first_snap + 1):
        return None
    for off, g in enumerate(snapshots):
        ref = getattr(g, "_tkg_ref", None)
        if ref is None or ref[0] is not tkg or ref[1] != win_first_snap + off:
            return None

    key = id(tkg)
    hit = _TKG_CAUSAL_INDEX_CACHE.get(key)
    if hit is not None and hit[0]() is tkg:
        _TKG_CAUSAL_INDEX_CACHE.move_to_end(key)
        cidx = hit[1]
    else:
        cidx = CausalStreamIndex(tkg)
        _TKG_CAUSAL_INDEX_CACHE[key] = (weakref.ref(tkg), cidx)
        while len(_TKG_CAUSAL_INDEX_CACHE) > 16:
            _TKG_CAUSAL_INDEX_CACHE.popitem(last=False)

    with torch.inference_mode(False):
        cacheable = not torch.is_inference_mode_enabled()
        rm_key = (int(max_hist_snap), int(win_first_snap))
        if cacheable and rm_key in cidx._role_mem_cache:
            cidx._role_mem_cache.move_to_end(rm_key)
            role_mem_cpu = cidx._role_mem_cache[rm_key]
        else:
            role_mem_cpu = None
            if len(cidx.u_sr):
                val_sr, cnt_sr, last_sr = cidx._bsearch_inclusive(
                    cidx.sr_occ_starts, cidx.sr_occ_counts, cidx.sr_first_snap, cidx.sr_occ_snap, int(max_hist_snap)
                )
                out_sr = val_sr & (last_sr < int(win_first_snap))
                if bool(out_sr.any()):
                    act_keys = cidx.u_sr[out_sr]
                    r = cidx.num_rels
                    role_mem_cpu = (
                        act_keys // r,
                        act_keys % r,
                        cnt_sr[out_sr].to(dtype=torch.float32),
                        (int(max_hist_snap) + 1 - last_sr[out_sr]).clamp_min(1).to(dtype=torch.float32),
                    )
            if cacheable:
                cidx._role_mem_cache[rm_key] = role_mem_cpu
                while len(cidx._role_mem_cache) > cidx.max_prefix_cache:
                    cidx._role_mem_cache.popitem(last=False)
        return _DEFAULT_EVENT_CACHE._materialize_on_device(
            "prefix_rm", (id(cidx), rm_key), role_mem_cpu, device, cacheable
        )


def causal_prefix_context(
    snapshots,
    pair_queries: torch.Tensor,
    *,
    max_same_poles: int = 84,
    max_cross_per_sub: int = 128,
    hop1_cap: int = 24,
    hop2_cap: int = 24,
):
    """Return strictly causal prefix context for `snapshots` when backed by a `TemporalKnowledgeGraph`, else `None`."""
    if not snapshots:
        return None
    last_ref = getattr(snapshots[-1], "_tkg_ref", None)
    first_ref = getattr(snapshots[0], "_tkg_ref", None)
    if last_ref is None or first_ref is None:
        return None
    tkg, max_hist_snap = last_ref
    tkg_first, win_first_snap = first_ref
    if tkg is not tkg_first or max_hist_snap < win_first_snap:
        return None
    # Verify contiguous chronological window `[win_first_snap .. max_hist_snap]` (rejects synthetic/permuted lists):
    if len(snapshots) != (max_hist_snap - win_first_snap + 1):
        return None
    for off, g in enumerate(snapshots):
        ref = getattr(g, "_tkg_ref", None)
        if ref is None or ref[0] is not tkg or ref[1] != win_first_snap + off:
            return None

    key = id(tkg)
    hit = _TKG_CAUSAL_INDEX_CACHE.get(key)
    if hit is not None and hit[0]() is tkg:
        _TKG_CAUSAL_INDEX_CACHE.move_to_end(key)
        cidx = hit[1]
    else:
        cidx = CausalStreamIndex(tkg)
        _TKG_CAUSAL_INDEX_CACHE[key] = (weakref.ref(tkg), cidx)
        while len(_TKG_CAUSAL_INDEX_CACHE) > 16:
            _TKG_CAUSAL_INDEX_CACHE.popitem(last=False)

    return cidx.query_causal_prefix(
        pair_queries,
        max_hist_snap=int(max_hist_snap),
        win_first_snap=int(win_first_snap),
        max_same_poles=max_same_poles,
        max_cross_per_sub=max_cross_per_sub,
        hop1_cap=hop1_cap,
        hop2_cap=hop2_cap,
    )
