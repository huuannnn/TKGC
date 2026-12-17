from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional
import weakref
import torch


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


@dataclass(frozen=True)
class CausalStepView:
    """Lightweight O(1) causal view into `CausalHistoryStream` strictly before `target_idx`."""

    stream: "CausalHistoryStream"
    target_idx: int

    @property
    def prefix_len(self) -> int:
        return max(0, min(int(self.target_idx), self.stream.num_snapshots))

    def prefix_counts_and_times(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.prefix_len
        dev = self.stream.on_device(device)
        return dev["raw_counts"][:n].to(dtype=dtype), dev["snapshot_times"][:n]

    def slice_subject_streams(
        self,
        pair_queries: torch.Tensor,
        max_events: int = 32,
        use_cross: bool = True,
    ) -> dict[str, torch.Tensor]:
        return self.stream.slice_pair_events(
            target_idx=self.prefix_len,
            pair_queries=pair_queries,
            max_events=max_events,
            use_cross=use_cross,
        )


class CausalHistoryStream:
    """Pre-sorted causal stream over snapshots `0..S-1` supporting O(1) prefix count slices
    and O(P log |E|) parallel subject interaction tape extraction for Pure Neural SSMs.
    """

    def __init__(
        self,
        quadruples: torch.Tensor,
        snapshot_times: list[int] | torch.Tensor,
        num_nodes: int,
        raw_num_rels: int,
        num_rels: int,
    ):
        self.num_nodes = int(num_nodes)
        self.raw_num_rels = int(raw_num_rels)
        self.num_rels = int(num_rels)

        times_t = (
            snapshot_times.detach().cpu().to(torch.long).reshape(-1)
            if torch.is_tensor(snapshot_times)
            else torch.tensor(list(snapshot_times), dtype=torch.long)
        )
        self.num_snapshots = int(times_t.numel())
        self.span = self.num_snapshots + 1
        self._snapshot_times_cpu = times_t.to(torch.float64).contiguous()

        if quadruples is None or quadruples.numel() == 0 or self.num_snapshots == 0:
            self._raw_counts_cpu = torch.zeros((self.num_snapshots, self.raw_num_rels), dtype=torch.float32)
            empty = torch.empty(0, dtype=torch.long)
            self._sr_key_cpu = empty
            self._sr_dst_cpu = empty
            self._sr_tau_cpu = empty
            self._s_key_cpu = empty
            self._s_rel_cpu = empty
            self._s_dst_cpu = empty
            self._s_tau_cpu = empty
        else:
            q = quadruples.detach().cpu().to(torch.long)
            src, rel, dst, tim = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            snap_idx = torch.searchsorted(times_t.contiguous(), tim.contiguous()).clamp(
                0, max(self.num_snapshots - 1, 0)
            )

            fwd_mask = (rel >= 0) & (rel < self.raw_num_rels)
            if fwd_mask.any():
                flat_tr = snap_idx[fwd_mask] * self.raw_num_rels + rel[fwd_mask]
                counts = torch.bincount(
                    flat_tr, minlength=self.num_snapshots * self.raw_num_rels
                ).reshape(self.num_snapshots, self.raw_num_rels)
                self._raw_counts_cpu = counts.to(torch.float32).contiguous()
            else:
                self._raw_counts_cpu = torch.zeros(
                    (self.num_snapshots, self.raw_num_rels), dtype=torch.float32
                )

            sr_raw = (src * self.num_rels + rel) * self.span + snap_idx
            sr_perm = torch.argsort(sr_raw, stable=True)
            self._sr_key_cpu = sr_raw[sr_perm].contiguous()
            self._sr_dst_cpu = dst[sr_perm].contiguous()
            self._sr_tau_cpu = snap_idx[sr_perm].contiguous()

            s_raw = src * self.span + snap_idx
            s_perm = torch.argsort(s_raw, stable=True)
            self._s_key_cpu = s_raw[s_perm].contiguous()
            self._s_rel_cpu = rel[s_perm].contiguous()
            self._s_dst_cpu = dst[s_perm].contiguous()
            self._s_tau_cpu = snap_idx[s_perm].contiguous()

        self._device_cache: dict[str, dict[str, torch.Tensor]] = {}

    @classmethod
    def from_tkg(cls, tkg, snapshot_times: list[int]) -> "CausalHistoryStream":
        return cls(
            quadruples=tkg.quadruples,
            snapshot_times=snapshot_times,
            num_nodes=tkg.num_nodes,
            raw_num_rels=tkg.raw_num_rels,
            num_rels=tkg.num_rels,
        )

    @classmethod
    def view_from_snapshots(
        cls,
        snapshots: list,
        history_times: Optional[list],
        num_nodes: int,
        raw_num_rels: int,
        num_rels: int,
    ) -> CausalStepView:
        graphs = list(snapshots)
        horizon = len(graphs)
        times = (
            list(history_times)[-horizon:]
            if history_times is not None and len(history_times) >= horizon
            else list(range(horizon))
        )
        rows = []
        for idx, (g, tim) in enumerate(zip(graphs, times)):
            if g.edge_attr.numel() == 0:
                continue
            s = g.edge_index[0].detach().cpu().to(torch.long)
            d = g.edge_index[1].detach().cpu().to(torch.long)
            r = g.edge_attr.reshape(-1).detach().cpu().to(torch.long)
            t_col = torch.full_like(s, int(tim) if isinstance(tim, (int, float)) else idx)
            rows.append(torch.stack((s, r, d, t_col), dim=1))
        quads = torch.cat(rows, dim=0) if rows else torch.empty((0, 4), dtype=torch.long)
        int_times = [int(t) if isinstance(t, (int, float)) else i for i, t in enumerate(times)]
        stream = cls(
            quadruples=quads,
            snapshot_times=int_times,
            num_nodes=num_nodes,
            raw_num_rels=raw_num_rels,
            num_rels=num_rels,
        )
        return stream.at(horizon)

    def at(self, target_idx: int) -> CausalStepView:
        return CausalStepView(stream=self, target_idx=int(target_idx))

    def on_device(self, device: torch.device) -> dict[str, torch.Tensor]:
        key = str(device)
        cached = self._device_cache.get(key)
        if cached is not None:
            return cached

        with torch.inference_mode(False):
            dev_tensors = {
                "snapshot_times": self._snapshot_times_cpu.to(device=device).clone(),
                "raw_counts": self._raw_counts_cpu.to(device=device).clone(),
                "sr_key": self._sr_key_cpu.to(device=device).clone(),
                "sr_dst": self._sr_dst_cpu.to(device=device).clone(),
                "sr_tau": self._sr_tau_cpu.to(device=device).clone(),
                "s_key": self._s_key_cpu.to(device=device).clone(),
                "s_rel": self._s_rel_cpu.to(device=device).clone(),
                "s_dst": self._s_dst_cpu.to(device=device).clone(),
                "s_tau": self._s_tau_cpu.to(device=device).clone(),
            }
        self._device_cache[key] = dev_tensors
        return dev_tensors

    @torch.no_grad()
    def slice_pair_events(
        self,
        target_idx: int,
        pair_queries: torch.Tensor,
        max_events: int = 32,
        use_cross: bool = True,
    ) -> dict[str, torch.Tensor]:
        device = pair_queries.device
        num_pairs = int(pair_queries.size(0))
        cutoff = max(0, min(int(target_idx), self.num_snapshots))
        cap = max(0, int(max_events))
        empty = torch.empty(0, device=device, dtype=torch.long)

        if num_pairs == 0 or cutoff == 0 or cap == 0:
            return {
                "row_s": empty,
                "dst_s": empty,
                "tau_s": empty,
                "row_c": empty,
                "rel_c": empty,
                "dst_c": empty,
                "tau_c": empty,
            }

        dev = self.on_device(device)
        q_s = pair_queries[:, 0].contiguous()
        q_r = pair_queries[:, 1].contiguous()
        pair_ids = torch.arange(num_pairs, device=device, dtype=torch.long)

        # 1. Last `cap` causal interactions of (q_s, q_r) strictly before `cutoff`
        sr_key = dev["sr_key"]
        if sr_key.numel() > 0:
            base_sr = (q_s * self.num_rels + q_r) * self.span
            lo_sr = torch.searchsorted(sr_key, base_sr.contiguous())
            hi_sr = torch.searchsorted(sr_key, (base_sr + cutoff).contiguous())
            st_sr = torch.maximum(lo_sr, hi_sr - cap)
            len_sr = (hi_sr - st_sr).clamp_min(0)
            row_s = torch.repeat_interleave(pair_ids, len_sr)
            if row_s.numel() > 0:
                off_s = torch.arange(row_s.numel(), device=device) - (len_sr.cumsum(0) - len_sr)[row_s]
                idx_s = st_sr[row_s] + off_s
                dst_s = dev["sr_dst"][idx_s]
                tau_s = dev["sr_tau"][idx_s]
            else:
                dst_s = tau_s = empty
        else:
            row_s = dst_s = tau_s = empty

        # 2. Last `cap` causal 1-hop interactions of q_s strictly before `cutoff`, excluding r_e == q_r
        s_key = dev["s_key"]
        if use_cross and s_key.numel() > 0:
            base_s = q_s * self.span
            lo_s = torch.searchsorted(s_key, base_s.contiguous())
            hi_s = torch.searchsorted(s_key, (base_s + cutoff).contiguous())
            st_s = torch.maximum(lo_s, hi_s - cap)
            len_s = (hi_s - st_s).clamp_min(0)
            row_c0 = torch.repeat_interleave(pair_ids, len_s)
            if row_c0.numel() > 0:
                off_c0 = torch.arange(row_c0.numel(), device=device) - (len_s.cumsum(0) - len_s)[row_c0]
                idx_c0 = st_s[row_c0] + off_c0
                rel_c0 = dev["s_rel"][idx_c0]
                diff_rel = rel_c0 != q_r[row_c0]
                row_c = row_c0[diff_rel]
                idx_c = idx_c0[diff_rel]
                rel_c = rel_c0[diff_rel]
                dst_c = dev["s_dst"][idx_c]
                tau_c = dev["s_tau"][idx_c]
            else:
                row_c = rel_c = dst_c = tau_c = empty
        else:
            row_c = rel_c = dst_c = tau_c = empty

        return {
            "row_s": row_s,
            "dst_s": dst_s,
            "tau_s": tau_s,
            "row_c": row_c,
            "rel_c": rel_c,
            "dst_c": dst_c,
            "tau_c": tau_c,
        }


# Backward-compatible underscore aliases
_snapshot_events = snapshot_events
_collect_window_events = collect_window_events
_expand_ranges = expand_ranges
_timestamp_int = timestamp_int
_cutoff = cutoff_time
_expand_before = expand_before
_mlp_blocks = mlp_blocks
