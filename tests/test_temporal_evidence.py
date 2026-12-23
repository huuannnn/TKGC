"""A+C.3 on the native notebook model."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from profiling.notebook import notebook_model


class TemporalEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng())
        torch.manual_seed(37)
        ns = notebook_model()
        self.m = ns["GlobalRelationDynamics"](2, 8, dropout=0.).double()
        self.base = ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))
        self.history = [
            SimpleNamespace(edge_index=torch.tensor([[0], [1]]), edge_attr=torch.tensor([r]))
            for r in (0, 1, 0, 0)
        ]

    def test_shared_operator_and_dirichlet_match_direct_exp(self):
        m = self.m
        self.assertIsNotNone(m.evidence_proj.bias)
        self.assertIsNotNone(m.evidence_out.bias)
        with patch.object(m.evidence_proj, "forward", wraps=m.evidence_proj.forward) as proj:
            _, aux = m(self.base, self.history, [1, 2, 4, 8], 10)
        proj.assert_called_once()
        states, = proj.call_args.args
        self.assertEqual(states.shape, (4, 4, 4, 8))
        prior = F.softplus(m.process_prior(self.base)) + 1e-2
        rows = []
        for r in range(4):
            mass = prior[r]
            previous = None
            for t in ([0, 2, 3] if r % 2 == 0 else [1]):
                current = m.evidence_proj(states[r, t])
                v = current if previous is None else current + current * previous
                evidence = m.evidence_out(F.gelu(v)).squeeze(-1).exp()
                mass = mass + evidence
                if r < 2:
                    torch.testing.assert_close(aux["expert_responsibility_time"][r, t],
                                               evidence / evidence.sum())
                previous = current
            rows.append(mass / mass.sum())
        expected = torch.stack(rows)
        actual = aux["relation_dynamics"]
        torch.testing.assert_close(actual, expected)
        params = (*m.evidence_proj.parameters(), *m.evidence_out.parameters(),
                  *m.process_prior.parameters())
        ref = torch.autograd.grad(expected[:, 0].sum(), params, retain_graph=True)
        grads = torch.autograd.grad(actual[:, 0].sum(), params)
        for g, target in zip(grads, ref):
            self.assertTrue(g.isfinite().all() and g.norm() > 0)
            torch.testing.assert_close(g, target)

    def test_extreme_log_evidence_and_absent_relation(self):
        m = self.m
        logits = torch.full((4, 3, 4), 2000., dtype=torch.double)
        logits[:, 0] = torch.tensor([1000., 1000., -1000., -1000.])
        logits[:, 2] = torch.tensor([1000., -1000., 1000., -1000.])
        logits.requires_grad_()
        history = [self.history[0], SimpleNamespace(
            edge_index=torch.empty(2, 0, dtype=torch.long),
            edge_attr=torch.empty(0, dtype=torch.long)), self.history[0]]
        with patch.object(m.evidence_out, "forward", return_value=logits.unsqueeze(-1)):
            _, aux = m(self.base, history, [1, 2, 3], 4)
        pi = aux["relation_dynamics"]
        torch.testing.assert_close(pi[0], pi.new_tensor([.5, .25, .25, 0.]))
        torch.testing.assert_close(pi[1], aux["relation_dynamics_prior"][1], rtol=0, atol=0)
        g, = torch.autograd.grad(pi[:, 0].sum(), logits)
        self.assertTrue(g.isfinite().all() and g[0].norm() > 0)
        self.assertFalse(g[1::2].any() or g[:, 1].any())
