from __future__ import annotations

from collections import OrderedDict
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
