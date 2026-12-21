"""Regression tests for the Periodic operator in the training notebook."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_range_retrieval import notebook_model
from trainer import Trainer


class HarmonicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_model()

    def setUp(self):
        torch.manual_seed(17)
        self.layer = self.ns["GlobalRelationDynamics"](1, 8, dropout=0).double()
        self.base = self.ns["spherical_project"](torch.randn(2, 8, dtype=torch.double))
        self.entities = torch.randn(3, 8, dtype=torch.double)

    def forward_history(self, times):
        graphs = [SimpleNamespace(edge_index=torch.tensor([[0, 1], [1, 0]]),
                                  edge_attr=torch.tensor([0, 1])) for _ in times]
        return self.layer(self.base, graphs, times, 10, self.entities)

    def test_wave_keeps_tangent_magnitude_and_masks_inactive_steps(self):
        delta = self.base.new_tensor([4., 3., 2., 1.])
        occ = self.base.new_tensor([1., 0., 1., 1.]).view(1, 4, 1)
        anchor = self.base[:, None, :]
        u = self.ns["tangent_project"](anchor, torch.randn(2, 4, 8, dtype=torch.double)) * occ
        pooled = u.sum(1) / occ.sum()
        layer = self.layer
        logits = layer.period_harm_head(torch.cat((self.base, pooled), -1))
        w = logits[:, :2].softmax(-1)
        semantic = torch.cat((u, anchor.expand_as(u)), -1)
        a, b = layer.periodic_cos_proj(semantic), layer.periodic_sin_proj(semantic)
        raw = sum(w[:, i, None, None] * (a * (2 * math.pi * delta / p).cos()[:, None]
                                        + b * (2 * math.pi * delta / p).sin()[:, None])
                  for i, p in enumerate((3, 4)))
        for sphere, l2 in ((True, False), (False, True), (False, False)):
            layer.spherical_manifold, layer.euclidean_l2_norm = sphere, l2
            z, _, weights, available = layer._harmonic_dynamics(self.base, u, pooled, delta, occ)
            self.assertEqual(available.tolist(), [True, True, False, False, False, False])
            torch.testing.assert_close(weights[:, :2], w)
            self.assertEqual(weights[:, 2:].count_nonzero(), 0)
            expected = raw - anchor * (raw * anchor).sum(-1, keepdim=True) / 8 if sphere else raw
            torch.testing.assert_close(z, expected * occ)

    def test_empty_and_insufficient_history(self):
        for times in ([], [9], [8, 9]):
            state, aux = self.forward_history(times)
            self.assertEqual(aux["period_weights"].count_nonzero(), 0)
            self.assertFalse(aux["period_available_at_target"].any())
            self.assertEqual(aux["evidence_log_kernel"].shape, (2, len(times)))
            if not times:
                torch.testing.assert_close(state, self.base)
                continue
            kernel = aux["expert_time_weights"][..., 2]
            torch.testing.assert_close(kernel, torch.full_like(kernel, 1 / len(times)))
            state[:, 0].sum().backward()
            for p in self.layer.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())
            for head in (self.layer.periodic_cos_proj, self.layer.periodic_sin_proj,
                         self.layer.period_harm_head):
                self.assertEqual(head.weight.grad.count_nonzero(), 0)

    def test_shared_spectrum_irregular_lags_and_gradients(self):
        # Use the actual wave and snapshot states passed through the forward path.
        harmonic = self.layer._harmonic_dynamics
        trace = {}

        def capture(base, u_tan, pooled, delta, occ):
            out = harmonic(base, u_tan, pooled, delta, occ)
            trace.update(z=out[0][:1].detach(), u=u_tan[:1].detach())
            return out

        with patch.object(self.layer, "_harmonic_dynamics", new=capture):
            state, aux = self.forward_history([3, 6, 9])
        delta = self.base.new_tensor([7, 4, 1])
        torch.testing.assert_close(aux["kernel_delta"], delta)
        phase = (2 * math.pi * delta[:, None] / self.layer.periods).cos()
        cosine = aux["period_weights"] @ phase.T
        compat = torch.einsum("rtd,rtd->rt", trace["z"], trace["u"]) / math.sqrt(self.layer.dim)
        expected = (aux["periodic_strength"][:1, None] * (cosine + compat)).softmax(1)
        torch.testing.assert_close(aux["expert_time_weights"][..., 2], expected)
        state[:, 0].sum().backward()
        for head in (self.layer.periodic_cos_proj, self.layer.periodic_sin_proj,
                     self.layer.period_harm_head):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.norm(), 0)

    def test_equal_phase_distinguishes_content_and_backpropagates_through_lag(self):
        # P=3 gives lags 4 and 1 the same phase. Detach the router so only
        # the lag kernel can pass gradients to the two amplitude projections.
        layer = self.ns["GlobalRelationDynamics"](
            1, 8, max_history_len=4, dropout=0, detach_posterior=True
        ).double()
        graphs = [
            SimpleNamespace(edge_index=torch.tensor([[0], [1]]), edge_attr=torch.tensor([0])),
            SimpleNamespace(edge_index=torch.empty(2, 0, dtype=torch.long),
                            edge_attr=torch.empty(0, dtype=torch.long)),
            SimpleNamespace(edge_index=torch.tensor([[2], [0]]), edge_attr=torch.tensor([0])),
        ]
        _, aux = layer(self.base, graphs, [6, 8, 9], 10, self.entities)
        kernel = aux["expert_time_weights"][0, :, 2]
        self.assertEqual(kernel[1].item(), 0)
        self.assertFalse(torch.isclose(kernel[0], kernel[2]))
        aux["evidence_log_kernel"][0, 0].backward()
        for head in (layer.periodic_cos_proj, layer.periodic_sin_proj):
            self.assertTrue(torch.isfinite(head.weight.grad).all())
            self.assertGreater(head.weight.grad.norm(), 0)

    def test_short_window_and_detached_spectrum(self):
        for horizon, periods in ((4, [3]), (8, [3, 4])):
            self.layer = self.ns["GlobalRelationDynamics"](
                1, 8, max_history_len=horizon, dropout=0, detach_period_weights=True
            ).double()
            self.assertEqual(self.layer.periods.tolist(), periods)
            state, aux = self.forward_history([6, 7, 8, 9])
            weights = aux["period_weights"]
            torch.testing.assert_close(weights.sum(-1), weights.new_ones(1))
            state[:, 0].sum().backward()
            self.assertIsNone(self.layer.period_harm_head.weight.grad)
            self.assertGreater(self.layer.periodic_cos_proj.weight.grad.norm(), 0)

    def test_parameter_budget_and_legacy_checkpoint(self):
        heads = {key: p for key, p in self.layer.named_parameters()
                 if key.startswith(("period", "phase_basis"))}
        self.assertEqual(sum(p.numel() for p in heads.values()), (2 * 8 + 1) * (2 * 8 + 6))
        model = torch.nn.Module()
        model.ratk = self.layer
        old = {"model_state_dict": {"ratk.periodic_q_proj.weight": torch.empty(8, 24)}}
        with patch("torch.load", return_value=old), self.assertRaisesRegex(ValueError, "Periodic QKV"):
            Trainer.load_checkpoint(SimpleNamespace(model=model, device="cpu"), "old.pt")
