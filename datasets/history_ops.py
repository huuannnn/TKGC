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


class SnapshotEventCache:
    """Device-aware LRU cache for snapshot events, window event tables, and static graph incidences."""

    def __init__(self, max_snapshots: int = 4096, max_windows: int = 1024):
        self.max_snapshots = max(1, int(max_snapshots))
        self.max_windows = max(1, int(max_windows))
        self._snapshot_events: OrderedDict = OrderedDict()
        self._snapshot_incidences: OrderedDict = OrderedDict()
        self._window_events: OrderedDict = OrderedDict()
        self._window_ratk: OrderedDict = OrderedDict()
        self._window_fusion: OrderedDict = OrderedDict()
        self._window_triples: OrderedDict = OrderedDict()
        self._peer_anchor_graphs: OrderedDict = OrderedDict()

    def clear(self) -> None:
        self._snapshot_events.clear()
        self._snapshot_incidences.clear()
        self._window_events.clear()
        self._window_ratk.clear()
        self._window_fusion.clear()
        self._window_triples.clear()
        self._peer_anchor_graphs.clear()

    def get_snapshot_events(self, snapshot, device) -> torch.Tensor:
        attrs = snapshot.edge_attr
        signature = _snapshot_signature(snapshot)
        key = (signature, str(device))
        if signature is not None and not torch.is_inference_mode_enabled():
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

        if signature is not None and not torch.is_inference_mode_enabled():
            self._snapshot_events[key] = (weakref.ref(attrs), weakref.ref(snapshot.edge_index), ev)
            while len(self._snapshot_events) > self.max_snapshots:
                self._snapshot_events.popitem(last=False)
        return ev

    def get_role_incidence(self, snapshot, num_roles: int, device) -> torch.Tensor:
        """Cached unique directed role memberships `src * R + r` and `dst * R + r^{-1}` per snapshot."""
        attrs = snapshot.edge_attr
        signature = _snapshot_signature(snapshot)
        key = (signature, int(num_roles), str(device))
        if signature is not None and not torch.is_inference_mode_enabled():
            hit = self._snapshot_incidences.get(key)
            if hit is not None and hit[0]() is attrs and hit[1]() is snapshot.edge_index:
                self._snapshot_incidences.move_to_end(key)
                return hit[2]

        with torch.inference_mode(False):
            ev = self.get_snapshot_events(snapshot, device)
            src, role, dst = ev[0], ev[1], ev[2]
            inverse = (role + num_roles // 2) % num_roles
            inc = torch.unique(torch.cat((src * num_roles + role, dst * num_roles + inverse)))
            if torch.is_inference(inc):
                inc = inc.clone()

        if signature is not None and not torch.is_inference_mode_enabled():
            self._snapshot_incidences[key] = (weakref.ref(attrs), weakref.ref(snapshot.edge_index), inc)
            while len(self._snapshot_incidences) > self.max_snapshots:
                self._snapshot_incidences.popitem(last=False)
        return inc

    def collect_window_events(self, history_graphs, device):
        """Flatten all edges in `history_graphs` into `(src, rel, dst, tau)` with `tau in 0..T-1`."""
        graphs = list(history_graphs)
        signatures = tuple(_snapshot_signature(g) for g in graphs)
        cacheable = None not in signatures and not torch.is_inference_mode_enabled()
        key = (signatures, str(device))
        if cacheable:
            hit = self._window_events.get(key)
            if hit is not None and _valid_window_refs(hit[0]):
                self._window_events.move_to_end(key)
                return hit[1]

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
            self._window_events[key] = (_build_window_refs(graphs), value)
            while len(self._window_events) > self.max_windows:
                self._window_events.popitem(last=False)
        return value

    def get_ratk_window_indices(self, history_graphs, raw_num_rels: int, num_roles: int, device):
        """Cached static directed event indexation `(index, active, unique, heads, tails)` for RATK."""
        graphs = list(history_graphs)
        h = len(graphs)
        signatures = tuple(_snapshot_signature(g) for g in graphs)
        cacheable = None not in signatures and not torch.is_inference_mode_enabled()
        key = (signatures, int(raw_num_rels), int(num_roles), str(device))
        if cacheable:
            hit = self._window_ratk.get(key)
            if hit is not None and _valid_window_refs(hit[0]):
                self._window_ratk.move_to_end(key)
                return hit[1]

        with torch.inference_mode(False):
            events = self.collect_window_events(graphs, device)
            if events is None:
                empty_long = torch.empty(0, dtype=torch.long, device=device)
                active = torch.zeros(num_roles, h, dtype=torch.bool, device=device)
                val = (empty_long, active, empty_long, empty_long, empty_long)
            else:
                src, rel, dst, slot = events
                forward = rel < raw_num_rels
                src, dst, rel, slot = src[forward], dst[forward], rel[forward], slot[forward]
                role = torch.cat((rel, rel + raw_num_rels))
                index = role * h + slot.repeat(2)
                active = torch.zeros(num_roles * h, dtype=torch.bool, device=device).index_fill(0, index, True).view(num_roles, h)
                keys = torch.cat((src, dst)) * num_roles + role
                other = torch.cat((dst, src)) * num_roles + role
                unique, back = torch.unique(torch.cat((keys, other)), return_inverse=True)
                heads, tails = back.chunk(2)
                val = (index, active, unique, heads.contiguous(), tails.contiguous())

        if cacheable:
            self._window_ratk[key] = (_build_window_refs(graphs), val)
            while len(self._window_ratk) > self.max_windows:
                self._window_ratk.popitem(last=False)
        return val

    def get_fusion_window_indices(self, history_graphs, num_roles: int, device):
        """Cached unique `(events_roles, tau, keys, inverse, entity, role)` across window snapshots."""
        graphs = list(history_graphs)
        signatures = tuple(_snapshot_signature(g) for g in graphs)
        cacheable = None not in signatures and not torch.is_inference_mode_enabled()
        key = (signatures, int(num_roles), str(device))
        if cacheable:
            hit = self._window_fusion.get(key)
            if hit is not None and _valid_window_refs(hit[0]):
                self._window_fusion.move_to_end(key)
                return hit[1]

        with torch.inference_mode(False):
            memberships = [self.get_role_incidence(g, num_roles, device) for g in graphs]
            events = torch.cat(memberships) if memberships else torch.empty(0, dtype=torch.long, device=device)
            if not events.numel():
                val = None
            else:
                tau = torch.cat([torch.full_like(ids, t) for t, ids in enumerate(memberships)])
                keys, inverse = torch.unique(events, return_inverse=True)
                val = (events % num_roles, tau, keys, inverse, keys // num_roles, keys % num_roles)

        if cacheable:
            self._window_fusion[key] = (_build_window_refs(graphs), val)
            while len(self._window_fusion) > self.max_windows:
                self._window_fusion.popitem(last=False)
        return val

    def get_window_triple_structure(self, history_graphs, num_nodes: int, num_rels: int, device):
        """Cached static triple structure `(keys, groups, sr, obj_ids, role_ids, key_roles, active_bool, present_bool, onset_bool, drop_bool, surv_bool, objects, ro, other_ro_cnt)`."""
        graphs = list(history_graphs)
        horizon = len(graphs)
        signatures = tuple(_snapshot_signature(g) for g in graphs)
        cacheable = None not in signatures and not torch.is_inference_mode_enabled()
        key = (signatures, int(num_nodes), int(num_rels), str(device))
        if cacheable:
            hit = self._window_triples.get(key)
            if hit is not None and _valid_window_refs(hit[0]):
                self._window_triples.move_to_end(key)
                return hit[1]

        events = self.collect_window_events(graphs, device)
        if events is None:
            val = None
        else:
            val = build_triple_structure_from_events(events, horizon, num_nodes, num_rels)

        if cacheable:
            self._window_triples[key] = (_build_window_refs(graphs), val)
            while len(self._window_triples) > self.max_windows:
                self._window_triples.popitem(last=False)
        return val

    def get_peer_anchor_graph(
        self, groups: torch.Tensor, sr: torch.Tensor, ro: torch.Tensor,
        n_objects: int, num_rels: int,
    ):
        """Cached static leave-self-out anchor-coworker incidence `(win_subs, e1_idx, e2_idx, gu_inv, gu_g1, gu_s1, gu_u2)`."""
        cacheable = (
            not torch.is_inference_mode_enabled()
            and not torch.is_inference(groups)
            and not torch.is_inference(sr)
            and not torch.is_inference(ro)
        )
        key = (
            (
                id(groups), groups._version,
                id(sr), sr._version,
                id(ro), ro._version,
                int(n_objects), int(num_rels), str(groups.device),
            )
            if cacheable
            else None
        )
        if cacheable:
            hit = self._peer_anchor_graphs.get(key)
            if (
                hit is not None
                and hit[0]() is groups
                and hit[1]() is sr
                and hit[2]() is ro
            ):
                self._peer_anchor_graphs.move_to_end(key)
                return hit[3]

        val = build_peer_anchor_graph(groups, sr, ro, n_objects, num_rels)
        if cacheable:
            self._peer_anchor_graphs[key] = (
                weakref.ref(groups), weakref.ref(sr), weakref.ref(ro), val
            )
            while len(self._peer_anchor_graphs) > self.max_windows:
                self._peer_anchor_graphs.popitem(last=False)
        return val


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
    groups: torch.Tensor, sr: torch.Tensor, ro: torch.Tensor, n_objects: int, num_rels: int
):
    return _DEFAULT_EVENT_CACHE.get_peer_anchor_graph(groups, sr, ro, n_objects, num_rels)


def clear_event_cache() -> None:
    _DEFAULT_EVENT_CACHE.clear()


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
