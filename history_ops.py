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


# Backward-compatible underscore aliases for experimental cells
_snapshot_events = snapshot_events
_collect_window_events = collect_window_events
_expand_ranges = expand_ranges
_timestamp_int = timestamp_int
_cutoff = cutoff_time
_expand_before = expand_before
_mlp_blocks = mlp_blocks
