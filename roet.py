"""Orthogonal transport of ambient evidence in Module 3 of RELATE."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _unit(axis):
    # Safe squared norm avoids `0/0` backward at exact `axis == 0` while matching
    # the log-map and parallel-transport `O(sqrt(eps))` near-antipodal boundary.
    sq = axis.square().sum(dim=-1, keepdim=True)
    tol_sq = float(axis.shape[-1]) * float(torch.finfo(axis.dtype).eps)
    resolved = sq > tol_sq
    inv_norm = torch.rsqrt(torch.where(resolved, sq, torch.ones_like(sq)))
    return torch.where(resolved, axis * inv_norm, torch.zeros_like(axis))


def _reflect(v, unit):
    return v - 2 * (unit * v).sum(-1, keepdim=True) * unit


def change_frame(h, source, destination, *, transpose=False):
    """Extend spherical parallel transport by mapping the radial axis too.

    H_(x+y) H_x is the minimal rotation taking x to y for equal radii.
    At the exact cut locus use H_x, i.e. retain the shared tangent space.
    No division by the small difference 1 + cos(angle) is required.
    """
    bisector = _unit(source + destination)
    source = _unit(source)
    if transpose:
        return _reflect(_reflect(h, bisector), source)
    return _reflect(_reflect(h, source), bisector)


def butterfly(h, angles):
    """Rotate all pairs differing in bit k simultaneously at stage k."""
    return _rotate(h, angles.cos(), angles.sin())


def _rotate(h, cos, sin, reuse=None):
    n, d = h.shape
    # Gather `cos` and `sin` once per chunk (`2` gathers total instead of `2 * stages`),
    # eliminating 80% of memory-bandwidth traffic across expanded candidate blocks!
    if reuse is not None:
        cos = cos.index_select(0, reuse)
        sin = sin.index_select(0, reuse)
    for bit, (c, s) in enumerate(zip(cos.unbind(1), sin.unbind(1))):
        stride = 1 << bit
        shape = (n, d // (2 * stride), stride)
        u, v = h.reshape(n, shape[1], 2, stride).unbind(2)
        c_b = c.reshape(shape)
        s_b = s.reshape(shape)
        h = torch.stack((c_b * u - s_b * v, s_b * u + c_b * v), 2).reshape(n, d)
    return h


class OrthogonalEvidenceTransport(nn.Module):
    """One angular generator shared by direct, cross and multi-hop paths."""

    def __init__(self, dim, log_map):
        super().__init__()
        if dim < 2 or dim & (dim - 1):
            raise ValueError("ROET requires a power-of-two embedding dimension >= 2")
        self.stages = dim.bit_length() - 1
        self.log_map = log_map
        self.event = nn.Linear(dim, dim, bias=True)
        self.motion = nn.Linear(dim, dim, bias=True)
        self.offset = nn.Linear(dim, dim, bias=True)
        self.angles = nn.Linear(dim, self.stages * (dim // 2), bias=True)

    def prepare(self, event, motion, query, edge, spherical, same=False):
        """Compute coefficients on distinct edges only, before route expansion."""
        work = torch.float64 if event.dtype == torch.float64 else torch.float32
        x, y = query.to(work), edge.to(work)
        if same:
            # Q = I, Log_x(x) = 0. Keep the learned affine offset bias.
            offset = self.offset.bias
        else:
            delta = self.log_map(y, x)[0] if spherical else x - y
            offset = self.offset(delta.to(event.dtype))
        z = self.event(event) + self.motion(motion) + offset
        theta = self.angles(F.gelu(z)).to(work).reshape(len(event), self.stages, event.shape[-1] // 2)
        axes = (_unit(x), _unit(x + y)) if spherical and not same else (None, None)
        return theta.cos(), theta.sin(), *axes

    @staticmethod
    def transport(h, coefficients, reuse=None):
        cos, sin, source, bisector = coefficients
        v = h.to(cos.dtype)
        if source is not None:
            if reuse is not None:
                source = source.index_select(0, reuse)
                bisector = bisector.index_select(0, reuse)
            v = _reflect(_reflect(v, source), bisector)
        v = _rotate(v, cos, sin, reuse)
        if source is not None:
            v = _reflect(_reflect(v, bisector), source)
        return v.to(h.dtype)

    def forward(self, h, event, motion, query, edge, spherical=True, reuse=None):
        return self.transport(h, self.prepare(event, motion, query, edge, spherical), reuse)


def edge_layout(indices, queries, count):
    """Static sparse (edge, query relation) keys. Cache indices, never learned values."""
    keys, reuse = torch.unique(indices.to(torch.int64) * int(count) + queries.to(torch.int64), return_inverse=True)
    return keys // int(count), keys % int(count), reuse


def peer_layout(gu_inv, gu_act, qt_inv, qt_q, qt_tg, e1, e2, pairs, count):
    """Group shared suffixes and prefixes once per query topology."""
    from datasets.history_ops import expand_ranges
    order = gu_inv.argsort()
    active, pos = expand_ranges(gu_inv[order], gu_act)
    # Keep identical query/peer groups adjacent for the dynamic top-k join.
    link = qt_inv[active]
    perm = link.argsort()
    link, active, witness = link[perm], active[perm], order[pos[perm]]
    query = qt_q[link]
    rel = pairs[query, 1]
    left = edge_layout(e1[witness], rel, count)
    right = edge_layout(e2[witness], rel, count)
    # A left edge and r determine (s,r). A right edge and r determine (p,r).
    def representative(inverse, n):
        return inverse.new_full((n,), len(inverse)).scatter_reduce(
            0, inverse, torch.arange(len(inverse), device=inverse.device), reduce="amin")
    return (active, witness, link, left, right,
            query[representative(left[2], len(left[0]))],
            qt_tg[link[representative(right[2], len(right[0]))]])


class EvidencePaths:
    """Per-forward path evaluator. No activations escape to the topology cache."""

    def __init__(self, operator, relations, motion, spherical):
        self.operator = operator
        self.relations = relations
        self.motion = motion
        self.spherical = spherical

    def prepare(self, roles, events, layout, same=False):
        rows, queries, _ = layout
        ids = roles[rows]
        return self.operator.prepare(events[rows], self.motion[ids], self.relations[queries],
                                     self.relations[ids], self.spherical, same)

    def apply(self, h, coeff, reuse=None):
        # Keep sorting, neural projection and trig outside backward recomputation.
        # Only checkpoint expanded messages. Bound workspace for large sparse joins.
        block = 65536
        if reuse is None:
            return self.operator.transport(h, coeff)
        parts = []
        for start in range(0, len(h), block):
            rows = slice(start, start + block)
            args = h[rows], coeff, reuse[rows]
            if torch.is_grad_enabled() and len(h) > block:
                v = checkpoint(self.operator.transport, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                v = self.operator.transport(*args)
            parts.append(v)
        return torch.cat(parts) if len(parts) > 1 else (parts[0] if parts else h)

    def reduce(self, table, src, coeff, reuse, weights, dest, size):
        """Apply the last rotation and scatter without a full path × d table."""
        def weighted(values, ids, params, operator_ids, w):
            h = self.operator.transport(values.index_select(0, ids), params, operator_ids)
            return h * w

        block = 65536
        out = table.new_zeros(size, table.size(-1))
        for start in range(0, len(src), block):
            span = slice(start, start + block)
            args = table, src[span], coeff, reuse[span], weights[span]
            if torch.is_grad_enabled() and len(src) > block:
                part = checkpoint(weighted, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                part = weighted(*args)
            out = out.index_add(0, dest[span], part)
        return out

    def __call__(self, seed, targets, query_roles, *edges, same=False):
        h = seed[targets]
        for roles, events, indices in reversed(edges):
            coeff = self.prepare(roles, events, (indices, query_roles, None), same)
            h = self.apply(h, coeff)
        return h
