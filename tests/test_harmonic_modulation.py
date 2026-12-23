"""Target-relative Fourier transform and content-dependent filters."""
import math
import unittest
import torch
from profiling.notebook import notebook_model


class HarmonicModulationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng())
        torch.manual_seed(17)
        ns = notebook_model()
        self.m = ns["GlobalRelationDynamics"](1, 4, max_history_len=8).double()
        self.r = ns["spherical_project"](torch.randn(2, 4, dtype=torch.double))
        self.u = torch.rand(2, 8, 4, dtype=torch.double, requires_grad=True)

    def test_per_frequency_reference(self):
        m = self.m
        lags = self.r.new_tensor([12, 11, 9, 7, 4, 3, 2, .5])
        actual = m._periodic(self.r, self.u, lags)
        expected = torch.zeros_like(self.r)
        for k in range(1, 5):
            angles = 2 * math.pi * k * lags / 8
            c = sum(x * a.cos() for x, a in zip(self.u.unbind(1), angles))
            s = sum(x * a.sin() for x, a in zip(self.u.unbind(1), angles))
            gate = torch.sigmoid(m.phase_cos(c) + m.phase_sin(s) + m.phase_relation(self.r))
            expected = expected + gate * (m.cos_filter[k-1] * c + m.sin_filter[k-1] * s)
        torch.testing.assert_close(actual, expected)
        weights = (self.u, m.cos_filter, m.sin_filter, m.phase_cos.weight,
                   m.phase_sin.weight, m.phase_relation.weight)
        for grad in torch.autograd.grad(actual.sum(), weights):
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_no_dc_and_phase_dependence(self):
        lags = torch.arange(8, 0, -1, dtype=torch.double)
        periodic = self.m._periodic
        torch.testing.assert_close(periodic(self.r, torch.ones_like(self.u), lags), torch.zeros_like(self.r))
        y = periodic(self.r, self.u, lags)
        self.assertFalse(torch.allclose(y, periodic(self.r, self.u, lags+1)))
        torch.testing.assert_close(y, periodic(self.r, self.u, lags+8))

    def test_single_slot_basis_is_empty(self):
        m = notebook_model()["GlobalRelationDynamics"](1, 4, max_history_len=1).double()
        self.assertEqual(m.frequencies.numel(), 0)
        self.assertFalse(m._periodic(self.r, self.u[:, :1], self.r.new_ones(1)).any())
