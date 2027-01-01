"""Orthogonal transport of ambient evidence in Module 3 of RELATE."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _reflect(v, axis):
    norm = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
    unit = axis / torch.where(norm > 0, norm, torch.ones_like(norm))
    return v - 2 * (unit * v).sum(-1, keepdim=True) * unit


def change_frame(h, source, destination, *, transpose=False):
    """Extend spherical parallel transport by mapping the radial axis too.

    H_(x+y) H_x is the minimal rotation taking x to y for equal radii.
    At the exact cut locus use H_x, i.e. retain the shared tangent space.
    No division by the small difference 1 + cos(angle) is required.
    """
    bisector = source + destination
    if transpose:
        return _reflect(_reflect(h, bisector), source)
    return _reflect(_reflect(h, source), bisector)


def butterfly(h, angles):
    """Rotate all pairs differing in bit k simultaneously at stage k."""
    n, d = h.shape
    for bit, stage in enumerate(angles.unbind(1)):
        stride = 1 << bit
        shape = (n, d // (2 * stride), stride)
        u, v = h.reshape(n, shape[1], 2, stride).unbind(2)
        theta = stage.reshape(shape)
        c, s = theta.cos(), theta.sin()
        h = torch.stack((c * u - s * v, s * u + c * v), 2).reshape(n, d)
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

    def forward(self, h, event, motion, query, edge, spherical=True, reuse=None):
        """Apply Qᵀ B Q. Inputs are rows, motion is based at the edge relation."""
        dtype = h.dtype
        work = torch.float64 if dtype == torch.float64 else torch.float32
        x, y = query.to(work), edge.to(work)
        delta = self.log_map(y, x)[0] if spherical else x - y
        z = self.event(event) + self.motion(motion) + self.offset(delta.to(event.dtype))
        theta = self.angles(F.gelu(z)).to(work).reshape(len(event), self.stages, h.shape[-1] // 2)
        if reuse is not None:
            x, y, theta = x[reuse], y[reuse], theta[reuse]
        local = change_frame(h.to(work), x, y) if spherical else h.to(work)
        rotated = butterfly(local, theta)
        return (change_frame(rotated, x, y, transpose=True) if spherical else rotated).to(dtype)


class EvidencePaths:
    """Ephemeral per-forward tables. Edges are supplied in source-to-target order.

    Each edge bank is (role IDs, event vectors, sparse row indices). Only the
    indices need expansion at joins. Checkpoint the gathers as well as rotations.
    """
    def __init__(self, operator, relations, motion, spherical):
        self.operator = operator
        self.relations = relations
        self.motion = motion
        self.spherical = spherical

    def _block(self, seed, targets, query_roles, *edges):
        h = seed[targets]
        for roles, events, indices in reversed(edges):
            if len(edges) > 1:
                # Reuse one angle vector per (directed edge, query relation).
                count = len(self.relations)
                keys, reuse = torch.unique(indices * count + query_roles, return_inverse=True)
                rows, queries = keys // count, keys % count
            else:
                rows, queries, reuse = indices, query_roles, None
            ids = roles[rows]
            h = self.operator(h, events[rows], self.motion[ids], self.relations[queries],
                              self.relations[ids], self.spherical, reuse)
        return h

    def __call__(self, seed, targets, query_roles, *edges, weights=None, groups=None, size=None):
        """Optionally reduce weighted messages directly into sparse destination rows."""
        # Bound temporaries independently of the total number of paths.
        block = 65536

        def run(seed, targets, query_roles, weights, *edges):
            out = self._block(seed, targets, query_roles, *edges)
            return out if weights is None else out * weights

        pieces = []
        destinations = []
        for start in range(0, len(targets), block):
            span = slice(start, start + block)
            args = (seed, targets[span], query_roles[span],
                    None if weights is None else weights[span],
                    *((roles, events, indices[span]) for roles, events, indices in edges))
            if torch.is_grad_enabled():
                values = checkpoint(run, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                values = run(*args)
            if groups is not None:
                ids, inverse = torch.unique(groups[span], return_inverse=True)
                destinations.append(ids)
                values = values.new_zeros(len(ids), seed.size(1)).index_add(0, inverse, values)
            pieces.append(values)
        if groups is None:
            return torch.cat(pieces) if pieces else seed[:0]
        result = seed.new_zeros(size, seed.size(1))
        if not pieces:
            return result
        return result.index_add(0, torch.cat(destinations), torch.cat(pieces))
