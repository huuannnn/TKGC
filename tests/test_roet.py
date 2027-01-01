"""Small synthetic checks for the actual Module 3 transport and decoder."""
from types import SimpleNamespace
import unittest

import torch

from profiling.notebook import notebook_model
from roet import EvidencePaths, OrthogonalEvidenceTransport, butterfly, change_frame
from training.losses import PredictionNLL


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_model()

    def setUp(self):
        self.enterContext(torch.random.fork_rng())
        torch.manual_seed(17)
        self.op = OrthogonalEvidenceTransport(32, self.ns["relation_log_map"]).double()
        self.r = self.ns["spherical_project"](torch.randn(6, 32, dtype=torch.double))
        self.motion = self.ns["tangent_project"](self.r, torch.randn_like(self.r))

    def test_frame_extends_transport_at_regular_and_degenerate_points(self):
        x, y = self.r[:3], self.r[3:]
        h = torch.randn_like(x)
        t = self.ns["tangent_project"](x, h)
        torch.testing.assert_close(change_frame(t, x, y), self.ns["spherical_parallel_transport"](x, y, t))
        for dest in (y, x, -x, self.ns["spherical_project"](-x + 1e-7 * t)):
            z = change_frame(h, x, dest)
            torch.testing.assert_close(z.norm(dim=-1), h.norm(dim=-1), atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(change_frame(z, dest, x), h, atol=1e-7, rtol=1e-7)
            torch.testing.assert_close(change_frame(x, x, dest), dest, atol=1e-7, rtol=1e-7)

    def test_butterfly_matches_explicit_givens(self):
        h = torch.eye(32, dtype=torch.double)
        theta = torch.randn(1, 5, 16, dtype=h.dtype).expand(32, -1, -1)
        actual = butterfly(h, theta)
        ref = h
        for bit in range(5):
            i = torch.arange(32)
            low = i[(i & (1 << bit)) == 0]
            high = low + (1 << bit)
            u, v = h[low], h[high]
            c, s = theta[0, bit].cos()[:, None], theta[0, bit].sin()[:, None]
            rotation = (c * u - s * v).T @ u + (s * u + c * v).T @ v
            ref = ref @ rotation
        torch.testing.assert_close(actual, ref)
        torch.testing.assert_close(actual.T @ actual, h)
        self.assertEqual(torch.linalg.matrix_rank(actual - h).item(), 32)
        self.assertEqual(torch.linalg.matrix_rank(actual[:16, 16:]).item(), 16)

    def test_three_edges_factorization_order_and_gradient(self):
        x = torch.randn_like(self.r, requires_grad=True)
        events = torch.randn_like(x, requires_grad=True)
        roles = torch.arange(6)
        paths = EvidencePaths(self.op, self.r, self.motion, True)
        ids = torch.arange(3)
        receivers = torch.full_like(ids, 2)
        left = (roles, events, ids * 0 + 1)
        right = (roles, events, ids * 0 + 4)
        last = (roles, events, receivers)
        explicit = paths(x, ids, receivers, left, right, last)
        terminal = paths(x, ids, receivers, last)
        grouped = paths(terminal.sum(0, keepdim=True), ids[:1], receivers[:1],
                        (roles, events, left[2][:1]), (roles, events, right[2][:1]))
        torch.testing.assert_close(grouped[0], explicit.sum(0))
        torch.testing.assert_close(explicit.norm(dim=-1), x[ids].norm(dim=-1))
        self.assertFalse(torch.allclose(explicit, paths(x, ids, receivers, right, left, last)))
        v = torch.randn_like(grouped)
        params = (x, events, *self.op.parameters())
        ga = torch.autograd.grad((explicit * v).sum(), params)
        gb = torch.autograd.grad((grouped * v).sum(), params)
        for a, b in zip(ga, gb, strict=True):
            torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(ga[0][:3].norm(dim=-1), v.norm().expand(3))

    def test_sparse_prediction_reaches_all_angle_parameters(self):
        model = self.ns["Model"](10, 6, 32, L=2, max_global_len=16, num_same_modes=128).double().eval()
        def graph(rows):
            triples = torch.tensor(rows)
            return SimpleNamespace(edge_index=triples[:, [0, 2]].T, edge_attr=triples[:, 1])
        hist = [graph([(0, 1, 2), (3, 1, 2), (3, 0, 4), (0, 0, 5)]),
                graph([(0, 1, 6), (3, 1, 6), (3, 0, 7), (2, 2, 8)])]
        q = torch.tensor([[0, 0, 4, 3], [0, 0, 5, 3], [3, 1, 2, 3]])
        out = model(hist, q, [1, 2], 3, hist, [1, 2], _return_pair_only=True,
                    _sparse_target_mask_true=True)
        loss, _ = PredictionNLL({"mask_true_answers": True})(*out, q, model.last_auxiliary)
        loss.backward()
        op = model.inductive_composer.roet
        self.assertEqual(sum(p.numel() for p in op.parameters()), 5808)
        for name, p in op.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(p.grad.isfinite().all() and p.grad.norm() > 0, name)

    def test_peer_multiple_anchors_and_targets_match_explicit_paths(self):
        from datasets import history_ops
        comp = self.ns["InductiveRepresentationComposer"](6, 32).double().eval()
        ent = self.ns["spherical_project"](torch.randn(10, 32, dtype=torch.double))
        # s=0 shares anchors 2 and 6 with p=3. The query subject's own
        # target 9 must not contribute to the leave-self-out context.
        triples = torch.tensor([[0, 1, 2], [3, 1, 2], [0, 1, 6], [3, 1, 6],
                                [3, 0, 4], [3, 0, 7], [0, 0, 9]])
        snap = SimpleNamespace(edge_index=triples[:, [0, 2]].T, edge_attr=triples[:, 1])
        ctx, _ = comp._contexts(ent, self.r, ent.new_ones(6, 1),
                                history_ops.collect_window_events([snap], ent.device),
                                torch.tensor([[0, 0]]), edge_motion=self.motion)
        tau = comp.lag_emb.weight[0] + comp.slot_lag_emb.weight[0]
        obj = comp.event_object(ent)
        rel = comp.event_relation(self.r)
        def event(role, target, shared=False):
            pre = obj[target] + rel[role] + tau @ comp.event_time
            return torch.nn.functional.gelu(pre + tau @ comp.event_lso if shared else pre)

        def step(h, rho, c):
            return comp.roet(h[None], c[None], self.motion[[rho]], self.r[[0]], self.r[[rho]])[0]

        subjects = torch.tensor([0, 3])
        features = (comp.peer_kernel_sig(ctx["role_signatures"][subjects])
                    + ent[subjects] @ comp.peer_kernel_ent).softmax(-1)
        similarity = (features[0] * features[1]).sum()
        compat = comp._peer_align_compat(self.r, torch.tensor([1]))[0, 0]
        targets = torch.tensor([4, 7])
        masses = torch.nn.functional.softplus(comp.peer_target_content(event(0, targets))).flatten()
        share = masses / masses.sum()
        explicit = []
        for a in (2, 6):
            c = event(1, a, shared=True)
            anchor = comp.peer_align_anchor(c).sigmoid() / 2
            for i, o in enumerate((4, 7)):
                terminal = step(ent[o], 0, event(0, o))
                v = step(step(terminal, 4, event(4, 3)), 1, c)
                explicit.append(v * anchor.square() * similarity * compat * share[i])
        torch.testing.assert_close(ctx["peer"][0], torch.stack(explicit).sum(0),
                                   atol=1e-11, rtol=1e-11)
        poles = ctx["same_modes"][0]
        for o in (4, 7, 9):
            self.assertTrue((poles == ent[o]).all(-1).any())
