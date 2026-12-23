"""Direct relation and displacement lag logits in the notebook model."""
import unittest
from types import SimpleNamespace

import torch
from profiling.notebook import notebook_model


class DirectEnergyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng())
        torch.manual_seed(23)
        ns = notebook_model()
        self.model = ns["GlobalRelationDynamics"](2, 5, max_history_len=6).double()
        self.base, self.entity = ns["spherical_project"](torch.randn(2, 4, 5, dtype=torch.double))
        self.event = SimpleNamespace(edge_index=torch.tensor([[0], [1]]), edge_attr=torch.tensor([0]))
        self.empty = SimpleNamespace(edge_index=torch.empty(2, 0, dtype=torch.long),
                                     edge_attr=torch.empty(0, dtype=torch.long))

    def test_lag_order_support_and_gradients(self):
        r = self.model
        result, aux = r(self.base, [self.event, self.empty, self.event], [2, 5, 7], 8, self.entity)
        k = aux["evidence_log_kernel"]
        delta = aux["relation_delta"]
        logits = self.base @ r.base_lag.weight.T + delta @ r.dynamic_lag.weight.T
        expected = logits[:, [2, 1, 0]]
        expected[[0, 2], 1] = -torch.inf
        torch.testing.assert_close(k, expected.log_softmax(1))
        torch.testing.assert_close(aux["kernel_delta"], k.new_tensor([6, 3, 1]))
        torch.testing.assert_close(result[[1, 3]], self.base[[1, 3]], atol=0, rtol=0)
        grads = torch.autograd.grad(k[:, 0].sum(), (r.base_lag.weight, r.dynamic_lag.weight, delta))
        for g in grads:
            self.assertTrue(g.isfinite().all() and g.norm() > 0)

    def test_empty_singleton_and_inactive(self):
        for graphs in ([], [self.empty], [self.empty] * 3):
            state, aux = self.model(self.base, graphs, entity_state=self.entity)
            torch.testing.assert_close(state, self.base, atol=0, rtol=0)
            self.assertEqual(aux["evidence_log_kernel"].shape, (4, len(graphs)))
            self.assertFalse(aux["component_displacements"].any())
        _, aux = self.model(self.base, [self.event], entity_state=self.entity)
        self.assertFalse(aux["evidence_log_kernel"].any())

    def test_future_and_misaligned_timestamps_rejected(self):
        for times in ([2, 4], [2], [1, 1], [2, 1]):
            with self.assertRaises(ValueError):
                self.model(self.base, [self.event]*2, times, 4, self.entity)
