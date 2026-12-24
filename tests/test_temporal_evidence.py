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

    def test_direct_sum_and_retraction(self):
        m, r = self.m, self.base
        states = [torch.randn_like(r, requires_grad=True) for _ in range(4)]
        relation, delta, parts = m._fuse(r, states)
        raw = []
        for layer, state, logits in zip(m.temporal_proj, states, m.relation_gate(r).chunk(4, dim=1)):
            projected = layer(state)
            d = projected / (1 + projected.norm(dim=1, keepdim=True)**2 / m.dim).sqrt()
            raw.append(d * (logits + m.content_gate(d)).sigmoid())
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
        with patch.object(m.content_gate, "forward", wraps=m.content_gate.forward) as hook:
            _, _, parts = m._fuse(r, states)
        content, = hook.call_args.args
        self.assertFalse(content[:, 0].any())
        self.assertTrue((content.norm(dim=-1) < m.dim**.5).all())
        self.assertTrue((parts.norm(dim=-1) < m.dim**.5).all())
        for i in (1, 2, 3):
            projected = m.temporal_proj[i](states[i])
            torch.testing.assert_close(F.normalize(content[:, i]), F.normalize(projected))

    def test_l1_heatmap_preserves_ratios_and_marks_undefined(self):
        import numpy as np
        from unittest.mock import patch
        from analysis.profiles import RelationDynamicsVisualizer
        viz = RelationDynamicsVisualizer(None)
        norms = np.array([[0., 1., 2., 7.], [0., 0., 0., 0.]])
        stats = dict(active_windows=np.array([2, 1]), components=self.m.COMPONENTS,
                     mean_norm=norms, label="Test fixture")
        with patch.object(viz, "collect_dynamics", return_value=stats):
            result = viz.plot_heatmap(None, show=False)
        shares = result["heatmap_values"]
        np.testing.assert_allclose(shares[0], [0., .1, .2, .7])
        self.assertTrue(np.isnan(shares[1]).all())
        labels = [t.get_text() for t in result["figure"].axes[0].texts]
        self.assertEqual(labels.count("N/A"), 4)
        self.assertIn("0.0%", labels)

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
