"""Short/Long checks on the notebook's native temporal kernel."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_range_retrieval import notebook_model


class DirectEnergyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng())
        torch.manual_seed(17)
        ns = notebook_model()
        self.model = ns['GlobalRelationDynamics'](2, 8, dropout=0.).double()
        self.base = ns['spherical_project'](torch.randn(4, 8, dtype=torch.double))
        self.history = [
            SimpleNamespace(edge_index=torch.tensor([[0], [1]]), edge_attr=torch.tensor([r]))
            for r in (0, 1, 0, 0)
        ]

    def test_direct_energies_mask_and_gradient(self):
        m = self.model
        self.assertTrue(m.long_cell.bias)
        self.assertIsNotNone(m.short_conv.bias)
        with patch.object(m.short_score, 'forward', wraps=m.short_score.forward) as short, \
             patch.object(m.long_score, 'forward', wraps=m.long_score.forward) as long:
            _, aux = m(self.base, self.history, [1, 2, 4, 8], 10)
        valid = torch.tensor([[True, False, True, True], [False, True, False, False]])
        for index, (layer, call) in enumerate(((m.short_score, short), (m.long_score, long))):
            call.assert_called_once()
            features, = call.call_args.args
            self.assertEqual(features.shape, (4, 4, 8))
            logits = (features[:2] @ layer.weight.T + layer.bias).squeeze(-1)
            ref = logits.masked_fill(~valid, -torch.inf).softmax(1)
            torch.testing.assert_close(aux['expert_time_weights'][:, :, index], ref)
        loss = -aux['evidence_log_kernel'][0, 2]
        params = (m.short_score.weight, m.long_score.weight, m.short_conv.weight,
                  m.long_cell.weight_ih, m.long_cell.weight_hh)
        for grad in torch.autograd.grad(loss, params):
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_memory_skips_absent_steps_and_is_causal(self):
        m = self.model
        x = torch.randn(2, 4, 8, dtype=self.base.dtype, requires_grad=True)
        mask = torch.tensor([[True, False, True, False], [False] * 4])
        states, last = m._long_states(x, mask)
        h0 = m.long_cell(x[0, 0], torch.zeros_like(x[0, 0]))
        h2 = m.long_cell(x[0, 2], h0)
        torch.testing.assert_close(states[0, 0], h0)
        torch.testing.assert_close(states[0, 2], h2)
        torch.testing.assert_close(last[0], h2)
        self.assertFalse(states[~mask].any() or last[1].any())
        grad, = torch.autograd.grad(states[0, 0].sum(), x)
        self.assertFalse(grad[:, 1:].any())

    def test_no_elapsed_time_feature_or_forced_decay(self):
        m = self.model
        _, a = m(self.base, self.history, [1, 2, 3, 4], 5)
        _, b = m(self.base, self.history, [1, 4, 9, 16], 23)
        torch.testing.assert_close(a['expert_time_weights'][..., :2], b['expert_time_weights'][..., :2])
        for old in ('short_decay', 'long_decay', 'shared_sharpness'):
            self.assertNotIn(old, a)
        for mode in ('dirichlet', 'neural_gate', 'prior'):
            m.process_allocation_mode = mode
            _, info = m(self.base, self.history[:1], [1], 2)
            self.assertTrue(info['evidence_log_kernel'].isfinite().all())
            torch.testing.assert_close(info['expert_time_weights'], torch.ones_like(info['expert_time_weights']))
