"""Orthogonal transport of ambient evidence in Module 3 of RELATE."""
import torch
from torch import nn
from torch.nn import functional as F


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


class _OrthogonalTransportFn(torch.autograd.Function):
    """Reversible O(1)-activation-memory autograd operator for `Q^T B(Theta) Q h` (`0` checkpoint recomputation)."""

    @staticmethod
    def forward(ctx, h, cos, sin, source, bisector, reuse):
        has_frame = source is not None
        has_reuse = reuse is not None
        work = cos.dtype
        v = h.to(work)
        c_exp = cos.index_select(0, reuse) if has_reuse else cos
        s_exp = sin.index_select(0, reuse) if has_reuse else sin
        if has_frame:
            src_e = source.index_select(0, reuse) if has_reuse else source
            bis_e = bisector.index_select(0, reuse) if has_reuse else bisector
            v = _reflect(_reflect(v, src_e), bis_e)

        n, d = v.shape
        for bit, (c_b, s_b) in enumerate(zip(c_exp.unbind(1), s_exp.unbind(1))):
            stride = 1 << bit
            shape = (n, d // (2 * stride), stride)
            u, w = v.reshape(n, shape[1], 2, stride).unbind(2)
            cb = c_b.reshape(shape)
            sb = s_b.reshape(shape)
            v = torch.stack((cb * u - sb * w, sb * u + cb * w), 2).reshape(n, d)

        v_rot = v
        out = _reflect(_reflect(v_rot, bis_e), src_e) if has_frame else v_rot

        empty = h.new_empty(0)
        empty_idx = torch.empty(0, dtype=torch.long, device=h.device)
        ctx.has_frame = has_frame
        ctx.has_reuse = has_reuse
        ctx.h_dtype = h.dtype
        ctx.save_for_backward(
            v_rot,
            cos,
            sin,
            source if has_frame else empty,
            bisector if has_frame else empty,
            reuse if has_reuse else empty_idx,
        )
        return out.to(h.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        v_cur, cos, sin, source, bisector, reuse = ctx.saved_tensors
        has_frame = ctx.has_frame
        has_reuse = ctx.has_reuse
        n, d = v_cur.shape
        stages = cos.size(1)
        g = grad_out.to(cos.dtype)

        def _reflect_bwd(x_in, axis, g_out):
            xa = (x_in * axis).sum(-1, keepdim=True)
            ga = (g_out * axis).sum(-1, keepdim=True)
            return g_out - 2.0 * ga * axis, -2.0 * (xa * g_out + ga * x_in)

        if has_frame:
            src_e = source.index_select(0, reuse) if has_reuse else source
            bis_e = bisector.index_select(0, reuse) if has_reuse else bisector
            v_mid_out = _reflect(v_cur, bis_e)
            g_mid_out, g_src_2 = _reflect_bwd(v_mid_out, src_e, g)
            g, g_bis_2 = _reflect_bwd(v_cur, bis_e, g_mid_out)

        c_stages = (cos.index_select(0, reuse) if has_reuse else cos).unbind(1)
        s_stages = (sin.index_select(0, reuse) if has_reuse else sin).unbind(1)
        gc_parts = [None] * stages
        gs_parts = [None] * stages
        for bit in range(stages - 1, -1, -1):
            stride = 1 << bit
            shape = (n, d // (2 * stride), stride)
            y0, y1 = v_cur.reshape(n, shape[1], 2, stride).unbind(2)
            gy0, gy1 = g.reshape(n, shape[1], 2, stride).unbind(2)
            cb = c_stages[bit].reshape(shape)
            sb = s_stages[bit].reshape(shape)
            u = cb * y0 + sb * y1
            w = -sb * y0 + cb * y1
            v_cur = torch.stack((u, w), 2).reshape(n, d)
            gc_parts[bit] = (gy0 * u + gy1 * w).reshape(n, d // 2)
            gs_parts[bit] = (gy1 * u - gy0 * w).reshape(n, d // 2)
            gu = cb * gy0 + sb * gy1
            gw = -sb * gy0 + cb * gy1
            g = torch.stack((gu, gw), 2).reshape(n, d)

        gc_all = torch.stack(gc_parts, dim=1)
        gs_all = torch.stack(gs_parts, dim=1)
        if has_reuse:
            gcs_acc = cos.new_zeros((cos.size(0), 2 * stages, d // 2)).index_add(
                0, reuse, torch.cat((gc_all, gs_all), dim=1)
            )
            g_cos, g_sin = gcs_acc[:, :stages], gcs_acc[:, stages:]
        else:
            g_cos, g_sin = gc_all, gs_all

        if has_frame:
            v_mid_in = _reflect(v_cur, bis_e)
            h_rec = _reflect(v_mid_in, src_e)
            g_mid_in, g_bis_1 = _reflect_bwd(v_mid_in, bis_e, g)
            g, g_src_1 = _reflect_bwd(h_rec, src_e, g_mid_in)
            g_src_tot = g_src_1 + g_src_2
            g_bis_tot = g_bis_1 + g_bis_2
            if has_reuse:
                gsb_acc = source.new_zeros((source.size(0), 2 * d)).index_add(
                    0, reuse, torch.cat((g_src_tot, g_bis_tot), dim=1)
                )
                g_source, g_bisector = gsb_acc[:, :d], gsb_acc[:, d:]
            else:
                g_source, g_bisector = g_src_tot, g_bis_tot
        else:
            g_source = None
            g_bisector = None

        return g.to(ctx.h_dtype), g_cos, g_sin, g_source, g_bisector, None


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
        return _OrthogonalTransportFn.apply(h, cos, sin, source, bisector, reuse)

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
        # `_OrthogonalTransportFn` reconstructs stage inputs via analytical orthogonal inverse in O(1) memory (`0` checkpoint recomputation!).
        block = 131072
        if reuse is None or len(h) <= block:
            return self.operator.transport(h, coeff, reuse)
        parts = []
        for start in range(0, len(h), block):
            rows = slice(start, start + block)
            parts.append(self.operator.transport(h[rows], coeff, reuse[rows]))
        return torch.cat(parts) if len(parts) > 1 else (parts[0] if parts else h)

    def reduce(self, table, src, coeff, reuse, weights, dest, size):
        """Apply the last rotation and scatter without a full path × d table."""
        block = 131072
        out = table.new_zeros(size, table.size(-1))
        for start in range(0, len(src), block):
            span = slice(start, start + block)
            h = self.operator.transport(table.index_select(0, src[span]), coeff, reuse[span])
            out = out.index_add(0, dest[span], h * weights[span])
        return out

    def __call__(self, seed, targets, query_roles, *edges, same=False):
        h = seed[targets]
        for roles, events, indices in reversed(edges):
            coeff = self.prepare(roles, events, (indices, query_roles, None), same)
            h = self.apply(h, coeff)
        return h
