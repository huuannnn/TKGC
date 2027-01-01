"""Test ordered memories, innovation and independent vector fusion."""
import unittest
import torch
import torch.nn.functional as F
from profiling.notebook import notebook_model


class TemporalEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng())
        torch.manual_seed(37)
        self.ns = notebook_model()
        self.m = self.ns["GlobalRelationDynamics"](2, 8).double()
        self.base = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))

    def test_retention_inactive_decay_and_previous_background(self):
        m, r = self.m, self.base
        u = torch.rand_like(r)
        v = torch.rand_like(r)
        slow = m.long_retention(r).sigmoid()
        fast = slow * m.short_fraction(r).sigmoid()
        self.assertTrue(((0 < fast) & (fast < slow) & (slow < 1)).all())
        first = m._memories(r, u[:, None])
        a, b, c = m._memories(r, torch.stack([u, torch.zeros_like(u)], dim=1))
        for out, start, retention in zip((a, b, c), first, (fast, slow, fast)):
            torch.testing.assert_close(out, start * retention)
        now, past = F.softplus(m.burst_current), F.softplus(m.burst_history)
        opening = (v @ now.T - b @ past.T + m.burst_bias).sigmoid()
        self.assertTrue((opening < (v @ now.T + m.burst_bias).sigmoid()).all())
        states = m._memories(r, torch.stack([u, torch.zeros_like(u), v], dim=1))
        torch.testing.assert_close(states[0], fast*a + (1-fast)*v)
        torch.testing.assert_close(states[1], slow*b + (1-slow)*v)
        torch.testing.assert_close(states[2], fast*c + (1-fast)*v*opening)

    def test_memory_vectorization_matches_recurrence_and_gradients(self):
        m = self.m
        base = self.base.requires_grad_()
        inputs = (base, m.burst_current, m.burst_history, m.burst_bias,
                  *m.long_retention.parameters(), *m.short_fraction.parameters())
        for length in (1, 16):
            seq = torch.randn(4, length, 8, dtype=torch.double, requires_grad=True)
            actual = m._memories(base, seq)
            slow = m.long_retention(base).sigmoid()
            fast = slow * m.short_fraction(base).sigmoid()
            now, past = F.softplus(m.burst_current), F.softplus(m.burst_history)
            short = long = burst = torch.zeros_like(base)
            for u in seq.unbind(1):
                gate = (torch.addmm(m.burst_bias, u, now.T) - long @ past.T).sigmoid()
                burst = fast * burst + (1 - fast) * (u * gate)
                short = fast * short + (1 - fast) * u
                long = slow * long + (1 - slow) * u
            expected = short, long, burst
            torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-12)
            go = tuple(torch.randn_like(x) for x in actual)
            torch.testing.assert_close(torch.autograd.grad(actual, (*inputs, seq), go),
                                       torch.autograd.grad(expected, (*inputs, seq), go),
                                       rtol=1e-11, atol=1e-12)

    def test_direct_sum_and_retraction(self):
        m, r = self.m, self.base
        states = [torch.randn_like(r, requires_grad=True) for _ in range(4)]
        relation, delta, parts = m._fuse(r, states)
        raw = []
        for layer, state, logits in zip(m.temporal_proj, states, m.relation_gate(r).chunk(4, dim=1)):
            projected = state @ layer
            d = projected / (1 + projected.norm(dim=1, keepdim=True)**2 / m.dim).sqrt()
            raw.append(d * (logits + (d @ m.content_gate)).sigmoid())
        ref = self.ns["spherical_retract"](r, sum(raw))
        torch.testing.assert_close(relation, ref)
        torch.testing.assert_close(delta, parts.sum(1))
        torch.testing.assert_close((parts*r[:, None]).sum(-1), r.new_zeros(4, 4))
        for g in torch.autograd.grad(relation[:, 0].sum(), states):
            self.assertTrue(g.isfinite().all() and g.norm() > 0)
        self.assertFalse(m._fuse(r, [torch.zeros_like(r)] * 4)[1].any())

    def test_independent_radial_bounds_before_gate(self):
        from unittest.mock import patch
        m, r = self.m, self.base
        states = [torch.randn_like(r) * s for s in (0., .01, 100., 10000.)]
        captured = []
        orig_rsqrt = torch.rsqrt
        def spy_rsqrt(inp):
            res = orig_rsqrt(inp)
            captured.append(res)
            return res
        _, _, parts = m._fuse(r, states)
        raw_s = torch.stack([x @ p for p, x in zip(m.temporal_proj, states)], dim=1)
        content = raw_s * torch.rsqrt(1 + raw_s.square().mean(dim=-1, keepdim=True))
        self.assertFalse(content[:, 0].any())
        self.assertTrue((content.norm(dim=-1) < m.dim**.5).all())
        self.assertTrue((parts.norm(dim=-1) < m.dim**.5).all())
        for i in (1, 2, 3):
            projected = states[i] @ m.temporal_proj[i]
            torch.testing.assert_close(F.normalize(content[:, i]), F.normalize(projected))

    def test_all_ratk_parameters_receive_finite_gradients(self):
        from types import SimpleNamespace
        m, r = self.m, self.base
        entities = r.detach().clone().requires_grad_()
        graphs = [SimpleNamespace(edge_index=torch.tensor([[0, 1], [i, 2]]),
                                  edge_attr=torch.tensor([0, 1])) for i in range(4)]
        state, aux = m(r, graphs, entity_state=entities)
        loss = state[:, 2].sum() + aux["evidence_log_kernel"][:, 1].sum()
        pairs = torch.tensor([[3, 0], [3, 1]])
        step = m.read_object_memory(aux["object_memory"], pairs, r, state, True)
        loss = loss + step[:, 0].sum()
        for g in torch.autograd.grad(loss, (entities, *m.parameters())):
            self.assertTrue(g.isfinite().all() and g.norm() > 0)
