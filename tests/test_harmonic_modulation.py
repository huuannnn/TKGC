"""Tests against the actual GlobalRelationDynamics class from main.ipynb."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_range_retrieval import notebook_model


class HarmonicModulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_model()

    def setUp(self):
        rng = torch.random.fork_rng()
        rng.__enter__()
        self.addCleanup(rng.__exit__, None, None, None)
        torch.manual_seed(7)
        self.model = self.ns['GlobalRelationDynamics'](2, 8, dropout=0.).double()
        self.base = self.ns['spherical_project'](torch.randn(4, 8, dtype=torch.double))

    def test_per_snapshot_formula_tangency_and_mask(self):
        m, r = self.model, self.base
        u = self.ns['tangent_project'](r[:, None], torch.randn(4, 3, 8, dtype=r.dtype))
        lag = r.new_tensor([8., 3., 1.])
        active = torch.tensor([[[True], [False], [True]]]).expand(4, -1, -1)
        w = m.period_harm_head(r).softmax(-1)
        actual = m._harmonic_modulation(r, u, lag, w, active)
        for layer in (m.period_harm_head, m.periodic_gate, m.periodic_semantic,
                      m.periodic_output, m.periodic_score):
            self.assertIsNotNone(layer.bias)
            self.assertGreater(layer.in_features, 1)

        def affine(layer, x):
            return layer.weight @ x + layer.bias

        for i, pole in enumerate(r):
            for j, delta in enumerate(lag):
                theta = 2 * math.pi * delta / m.periods.double()
                x = torch.cat((w[i] * theta.cos(), w[i] * theta.sin(), pole))
                gate = affine(m.periodic_gate, x).tanh()
                value = affine(m.periodic_semantic, u[i, j])
                out = affine(m.periodic_output, value * gate)
                ref = out - pole.dot(out) * pole / pole.numel()
                torch.testing.assert_close(actual[i, j], ref * active[i, j])
        torch.testing.assert_close((actual * r[:, None]).sum(-1), r.new_zeros(4, 3))
        # Other snapshots cannot alter the local modulation through temporal pooling.
        single = m._harmonic_modulation(r, u[:, 2:], lag[2:], w, active[:, 2:])
        torch.testing.assert_close(single, actual[:, 2:])

    def test_native_logits_time_distribution_and_gradients(self):
        m, r = self.model, self.base
        history = [SimpleNamespace(edge_index=torch.tensor([[0], [1]]),
                                   edge_attr=torch.tensor([rel])) for rel in (0, 1, 0)]
        with patch.object(m.periodic_score, 'forward', wraps=m.periodic_score.forward) as score:
            _, aux = m(r, history, [1, 4, 6], 8)
        score.assert_called_once()
        state = score.call_args.args[0]
        logits = m.periodic_score(state).squeeze(-1)
        valid = torch.tensor([[True, False, True], [False, True, False]])
        expected = logits[:2].masked_fill(~valid, -torch.inf).softmax(-1)
        torch.testing.assert_close(aux['expert_time_weights'][:, :, 2], expected)
        torch.testing.assert_close(aux['period_weights'], m.period_harm_head(r[:2]).softmax(-1))
        torch.testing.assert_close(state[:2][~valid], torch.zeros_like(state[:2][~valid]))
        weights = [l.weight for l in (m.period_harm_head, m.periodic_gate,
                                       m.periodic_semantic, m.periodic_output, m.periodic_score)]
        grads = torch.autograd.grad(-aux['evidence_log_kernel'][0, 0], weights)
        for grad in grads:
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_empty_window_and_euclidean_ablation(self):
        m, r = self.model, self.base
        out, aux = m(r, [], [], 9)
        torch.testing.assert_close(out, r)
        self.assertEqual(aux['expert_time_weights'].shape, (2, 0, 4))
        torch.testing.assert_close(aux['period_weights'], m.period_harm_head(r[:2]).softmax(-1))
        m.spherical_manifold = False
        m.detach_period_weights = True
        snap = SimpleNamespace(edge_index=torch.tensor([[0], [1]]), edge_attr=torch.tensor([0]))
        with patch.object(m, '_harmonic_modulation', wraps=m._harmonic_modulation) as mod:
            _, info = m(r, [snap], [7], 9)
        self.assertFalse(mod.call_args.args[3].requires_grad)
        self.assertTrue(torch.isfinite(info['evidence_log_kernel']).all())
