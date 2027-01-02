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

    def test_cached_rank_slots_follow_updated_scores(self):
        comp = self.ns["InductiveRepresentationComposer"]
        ids = torch.tensor([4, 0, 4, 2, 4, 0, 4])
        slots = comp._rank_slots(ids.sort().values, 2)
        self.assertIsNone(comp._rank_slots(ids.sort().values, 4))
        self.assertIsNone(comp._rank_slots(ids[:0], 2))
        for sign, expected in ((1, [5, 1, 3, 6, 4]), (-1, [1, 5, 3, 0, 2])):
            scores = (sign * torch.arange(7.0)).requires_grad_()
            keep = comp._select_rank_slots(ids, scores, slots)
            torch.testing.assert_close(keep, torch.tensor(expected))
            scores[keep].sum().backward()
            torch.testing.assert_close(scores.grad, torch.isin(torch.arange(7), keep).float())

    def test_dense_pole_index_handles_duplicates_empty_rows_and_overflow(self):
        comp = self.ns["InductiveRepresentationComposer"]
        keys = torch.tensor([31, 1, 33, 1, 32, 34, 33])
        padded, inv, columns = comp._dense_pole_index(keys, 5, 10, 2)
        torch.testing.assert_close(padded[inv], keys)
        torch.testing.assert_close(columns, torch.arange(4))
        torch.testing.assert_close(padded, torch.tensor([1, 31, 32, 33, 34, 50, 50]))
        _, _, columns = comp._dense_pole_index(keys, 5, 10, 6)
        torch.testing.assert_close(columns, torch.arange(6))

    def test_warm_static_poles_avoid_dynamic_indexing_and_recompute_scores(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        class TrackDynamic(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func._schema.name in {"aten::nonzero", "aten::_unique2", "aten::unique_consecutive",
                                         "aten::masked_select", "aten::repeat_interleave"}:
                    dynamic.append(str(func))
                if func._schema.name == "aten::index" and any(
                    idx is not None and idx.dtype == torch.bool for idx in args[1]
                ):
                    dynamic.append("bool index")
                return func(*args, **(kwargs or {}))

        comp = self.ns["InductiveRepresentationComposer"](6, 32).double().eval()
        graph = SimpleNamespace(edge_index=torch.tensor([[0, 3, 3, 0, 2], [2, 2, 4, 5, 6]]),
                                edge_attr=torch.tensor([1, 1, 0, 0, 2]))
        pairs = torch.tensor([[0, 0], [3, 1]])
        ent = self.ns["spherical_project"](torch.randn(8, 32, dtype=torch.double))
        def encode(table):
            return comp(table, self.r, self.r.new_zeros(6, 1), [graph], pairs,
                        relation_delta=self.motion, return_encoding=True, _fast_sparse_poles=True).sparse_poles

        cold = encode(ent)
        dynamic = []
        with TrackDynamic():
            warm = encode(ent)
        self.assertEqual(dynamic, [])
        torch.testing.assert_close(cold, warm)
        changed = encode(-ent)
        torch.testing.assert_close(changed[0], cold[0])
        self.assertFalse(torch.equal(changed[3], cold[3]))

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
        fast_r, slow_r, _ = comp.resolve_clock_rates(self.r)
        psi_slots = comp._slot_clock_vectors(1, fast_r, slow_r)
        tau = 2.0 * psi_slots[:, 0]
        obj = comp.event_object(ent)
        rel = comp.event_relation(self.r)
        sub_q = ent @ comp.query_subject
        rel_q = (self.r @ comp.query_relation).tanh()
        obj_q = ent @ comp.triple_obj_proj
        def event(role, target, shared=False):
            pre = (
                obj[target]
                + rel[role]
                + tau[role]
                + (psi_slots[role, 0] @ comp.clock_last_proj)
                + (psi_slots[role, 0] @ comp.clock_surv_proj)
            )
            return torch.nn.functional.gelu(pre + (tau[role] @ comp.clock_lso_proj) if shared else pre)

        def edge_l(u_s, role, target, shared=False):
            c_v = event(role, target, shared=shared)
            sc = ((sub_q[u_s] * rel_q[role]) * obj_q[target]).sum(-1, keepdim=True) / (32.0 ** 0.5)
            return comp._edge_log_conductance(c_v, ent.new_zeros((c_v.ndim == 2 and len(c_v) or 1, 1)).squeeze(0) if c_v.ndim == 1 else ent.new_zeros((len(c_v), 1)), sc)

        def step(h, rho, c):
            return comp.roet(h[None], c[None], self.motion[[rho]], self.r[[0]], self.r[[rho]])[0]

        subjects = torch.tensor([0, 3])
        features = (comp.peer_kernel_sig(ctx["role_signatures"][subjects])
                    + ent[subjects] @ comp.peer_kernel_ent).softmax(-1)
        similarity = (features[0] * features[1]).sum()
        compat_lgt = comp._rel_transition_logit_at(
            self.r, torch.tensor([1]), torch.tensor([0]), torch.tensor([0])
        )
        compat = compat_lgt[0, 0].sigmoid()
        targets = torch.tensor([4, 7])
        target_l = edge_l(torch.tensor([3, 3]), torch.tensor([0, 0]), targets).flatten()
        share = target_l.softmax(0)
        # In this snapshot `s = 0` also has 1-hop Cross edges `(0, 1, 2)` and `(0, 1, 6)` alongside
        # the 3-hop collaborative Peer paths grouped per `(query, peer_target)` (`o in {4, 7}`);
        # verify `ind_path_m1` and `moment_c2` match the exact normalized 1st and 2nd moments!
        explicit_vecs = []
        explicit_weights = []
        peer_vecs_by_o = {4: [], 7: []}
        peer_w_by_o = {4: [], 7: []}
        for a in (2, 6):
            c_0 = event(1, a, shared=True)
            l_01a = edge_l(0, 1, a, shared=True)[0]
            l_31a = edge_l(3, 1, a, shared=True)[0]
            explicit_vecs.append(step(ent[a], 1, c_0))
            explicit_weights.append(l_01a.exp() * compat)
            w_3_anc = torch.stack((l_01a, l_31a)).softmax(0)[1]
            pair_w = l_01a.exp() * w_3_anc
            for i, o in enumerate((4, 7)):
                terminal = step(ent[o], 0, event(0, o))
                v = step(step(terminal, 4, event(4, 3)), 1, c_0)
                w_ao = pair_w * similarity * compat * share[i]
                peer_vecs_by_o[o].append(v)
                peer_w_by_o[o].append(w_ao)
        for o in (4, 7):
            wo = torch.stack(peer_w_by_o[o])
            wo_sum = wo.sum()
            vo = (wo.unsqueeze(-1) * torch.stack(peer_vecs_by_o[o])).sum(0) / wo_sum
            explicit_vecs.append(vo)
            explicit_weights.append(wo_sum)
        w_norm = torch.stack(explicit_weights)
        w_norm = w_norm / w_norm.sum()
        v_stack = torch.stack(explicit_vecs)
        expected_m1 = (w_norm.unsqueeze(-1) * v_stack).sum(0)
        expected_c2 = torch.einsum("n,ni,nj->ij", w_norm, v_stack, v_stack)
        torch.testing.assert_close(ctx["ind_path_m1"][0], expected_m1, atol=1e-11, rtol=1e-11)
        # Only `s = 3` and `s = 0` use role 0; LSO for `(0, 0)` sees `(3, 0, 4)` and `(3, 0, 7)`:
        g_30 = target_l.exp()
        g_30 = g_30 / g_30.sum()
        c0_ref = g_30[0] * torch.outer(ent[4], ent[4]) + g_30[1] * torch.outer(ent[7], ent[7])
        m0_ref = g_30[0] * ent[4] + g_30[1] * ent[7]
        rho_0 = torch.sigmoid(comp.gmd_measure_gate(torch.cat((ctx["pair_proj"][0], expected_m1, m0_ref), dim=-1)))[0]
        torch.testing.assert_close(ctx["moment_m1"][0], (1.0 - rho_0) * m0_ref + rho_0 * expected_m1, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(ctx["moment_c2"][0], (1.0 - rho_0) * c0_ref + rho_0 * expected_c2, atol=1e-11, rtol=1e-11)
        poles = ctx["same_modes"][0]
        for o in (4, 7, 9):
            self.assertTrue((poles == ent[o]).all(-1).any())

    def test_underflowed_peer_mass_has_finite_backward(self):
        # Two anchors, one peer. In fp32 both products of sigmoid(-60)
        # underflow. Dividing gradients by finfo.tiny used to overflow.
        from datasets import history_ops
        comp = self.ns["InductiveRepresentationComposer"](6, 32).eval()
        ent = self.ns["spherical_project"](torch.randn(10, 32)).requires_grad_(True)
        triples = torch.tensor([[0, 1, 2], [3, 1, 2], [0, 1, 6], [3, 1, 6], [3, 0, 4]])
        snap = SimpleNamespace(edge_index=triples[:, [0, 2]].T, edge_attr=triples[:, 1])
        with torch.no_grad():
            comp.edge_conductance.bias.fill_(-60)
        ctx, _ = comp._contexts(ent, self.r.float(), ent.new_ones(6, 1),
                                history_ops.collect_window_events([snap], ent.device),
                                torch.tensor([[0, 0]]), edge_motion=self.motion.float())
        poles = ctx["same_modes"][0]
        hit = (poles == ent[4]).all(-1)
        self.assertEqual(int(hit.sum()), 1)
        vector = ctx["pole_evidence"][0][hit]
        self.assertTrue(torch.isfinite(vector).all())
        (32 * vector.sum()).backward()
        self.assertIsNotNone(comp.edge_conductance.bias.grad)
        for name, param in comp.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_reused_rotations_match_direct_forward_and_backward(self):
        from roet import edge_layout
        events = torch.randn_like(self.r, requires_grad=True)
        table = torch.randn_like(self.r, requires_grad=True)
        roles = torch.arange(6)
        src = torch.tensor([0, 2, 3, 5, 1, 0])
        query = torch.tensor([1, 2, 3, 1, 1, 1])
        edge = torch.tensor([2, 1, 0, 2, 4, 2])
        dest = torch.tensor([0, 0, 1, 1, 0, 1])
        weights = torch.rand(6, 1, dtype=torch.double, requires_grad=True)
        paths = EvidencePaths(self.op, self.r, self.motion, True)
        layout = edge_layout(edge, query, len(roles))
        coeff = paths.prepare(roles, events, layout)
        y = paths.reduce(table, src, coeff, layout[2], weights, dest, 2)
        direct = self.op(table[src], events[edge], self.motion[edge], self.r[query], self.r[edge])
        ref = torch.zeros_like(y).index_add(0, dest, direct * weights)
        torch.testing.assert_close(y, ref)
        params = (events, table, weights, *self.op.parameters())
        grad = torch.randn_like(y)
        torch.testing.assert_close(torch.autograd.grad(y, params, grad),
                                   torch.autograd.grad(ref, params, grad), atol=1e-11, rtol=1e-11)

    def test_way_a_covariant_alignment_odd_rels_and_near_antipodal_stability(self):
        # 1) Float32 near-antipodal (`1e-5` rounding noise around `y = -x`) stays finite with bounded gradient:
        x32 = self.ns["spherical_project"](torch.randn(4, 32, dtype=torch.float32)).requires_grad_(True)
        noise = 1e-5 * torch.randn(4, 32, dtype=torch.float32)
        y32 = self.ns["spherical_project"](-x32.detach() + noise).requires_grad_(True)
        h32 = torch.randn(4, 32, dtype=torch.float32, requires_grad=True)
        z32 = change_frame(h32, x32, y32)
        self.assertTrue(torch.isfinite(z32).all())
        gx, gy, gh = torch.autograd.grad(z32.square().sum(), (x32, y32, h32))
        for g in (gx, gy, gh):
            self.assertTrue(torch.isfinite(g).all() and g.abs().amax().item() < 1e3)

        # 2) Odd `num_rels=5` (`add_inverse=False`) and Way A mass-convex pooling + covariant query alignment:
        from datasets import history_ops
        comp_odd = self.ns["InductiveRepresentationComposer"](5, 32).double().eval()
        ent_o = self.ns["spherical_project"](torch.randn(8, 32, dtype=torch.double)).requires_grad_(True)
        rel_o = self.ns["spherical_project"](torch.randn(5, 32, dtype=torch.double)).requires_grad_(True)
        snap_o = SimpleNamespace(
            edge_index=torch.tensor([[0, 3, 3, 0, 2], [2, 2, 7, 5, 6]]),
            edge_attr=torch.tensor([1, 1, 4, 4, 3]),
        )
        enc_o = comp_odd(
            ent_o, rel_o, torch.zeros(5, 1, dtype=torch.double), [snap_o],
            torch.tensor([[0, 4]]), relation_delta=torch.randn_like(rel_o), return_encoding=True,
        )
        # Unified `pole_evidence` across Cross & Peer receives live ROET & query-alignment gradients even for odd `num_rels=5`:
        loss_o = enc_o.pole_evidence.square().sum() + enc_o.ind_history.square().sum()
        grads_o = torch.autograd.grad(loss_o, (*comp_odd.roet.parameters(), *comp_odd.uni_ev_query.parameters()))
        for g in grads_o:
            self.assertTrue(torch.isfinite(g).all() and g.norm() > 0)

    def test_resultant_attenuation_sublinear_count_and_truncated_tail_gradient(self):
        from datasets import history_ops

        # 1) Float32 near-antipodal `relation_log_map` and `spherical_parallel_transport` stay finite with bounded gradients:
        p32 = self.ns["spherical_project"](torch.randn(4, 32, dtype=torch.float32)).requires_grad_(True)
        s32 = self.ns["spherical_project"](-p32.detach() + 1e-5 * torch.randn(4, 32, dtype=torch.float32)).requires_grad_(True)
        v32 = self.ns["tangent_project"](p32.detach(), torch.randn(4, 32, dtype=torch.float32)).requires_grad_(True)
        lm32, _ = self.ns["relation_log_map"](p32, s32)
        pt32 = self.ns["spherical_parallel_transport"](p32, s32, v32)
        for g in torch.autograd.grad(lm32.square().sum() + pt32.square().sum(), (p32, s32, v32)):
            self.assertTrue(torch.isfinite(g).all() and g.abs().amax().item() < 1e4)

        # 2) Sublinear count exponent `gamma in (0, 1)` prevents FP32 `c^gamma` overflow even at extreme count & bias:
        comp_hi = self.ns["InductiveRepresentationComposer"](4, 32).eval()
        with torch.no_grad():
            comp_hi.count_exponent.bias.fill_(40.0)
        ent_hi = self.ns["spherical_project"](torch.randn(6, 32, dtype=torch.float32)).requires_grad_(True)
        rel_hi = self.ns["spherical_project"](torch.randn(4, 32, dtype=torch.float32)).requires_grad_(True)
        snap_hi = SimpleNamespace(edge_index=torch.tensor([[1], [2]]), edge_attr=torch.tensor([2]))
        ev_hi = history_ops.collect_window_events([snap_hi], ent_hi.device)
        same_hi = (
            torch.tensor([0], dtype=torch.long),
            torch.tensor([3], dtype=torch.long),
            torch.tensor([1e6], dtype=torch.float32),
            torch.tensor([2.0], dtype=torch.float32),
        )
        ctx_hi, _ = comp_hi._contexts(
            ent_hi, rel_hi, ent_hi.new_ones(4, 1), ev_hi,
            torch.tensor([[0, 0]]), causal_prefix=(same_hi, None, None, None),
        )
        self.assertTrue(torch.isfinite(ctx_hi["same_modes_log_prior"][0, 0]).all())
        self.assertTrue(torch.isfinite(ctx_hi["pole_evidence"]).all())

        # 3) Intermediate FP32 peer-mass underflow (`m ~ 1e-22 > tiny`) has finite backward without `1 / m` explosion:
        comp_mid = self.ns["InductiveRepresentationComposer"](6, 32).eval()
        ent_mid = self.ns["spherical_project"](torch.randn(8, 32, dtype=torch.float32)).requires_grad_(True)
        triples_mid = torch.tensor([[0, 1, 2], [3, 1, 2], [0, 1, 5], [3, 1, 5], [3, 0, 4]])
        snap_mid = SimpleNamespace(edge_index=triples_mid[:, [0, 2]].T, edge_attr=triples_mid[:, 1])
        with torch.no_grad():
            comp_mid.edge_conductance.bias.fill_(-25.0)
        ctx_mid, _ = comp_mid._contexts(
            ent_mid, self.r.float(), ent_mid.new_ones(6, 1),
            history_ops.collect_window_events([snap_mid], ent_mid.device),
            torch.tensor([[0, 0]]), edge_motion=self.motion.float(),
        )
        (ctx_mid["pole_evidence"].sum() + ctx_mid["same_modes_log_prior"][0, 0]).backward()
        for name, param in comp_mid.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all(), name)

        # 4) Zero Hard Top-K on `U_q` (`|U_q| = 5 > num_same_modes = 3`): ALL 5 candidates `{4, 5, 6, 7, 8}` stay alive
        # as active vMF poles (`0` dropped candidates!) and every low-ranked candidate receives direct live gradients:
        model_tr = self.ns["Model"](
            12, 6, 32, L=1, max_global_len=2,
            num_same_modes=3, num_inductive_modes=1, num_cross_modes=1, num_peer_modes=1,
        ).double().eval()
        snap_tr = SimpleNamespace(
            edge_index=torch.tensor([[0, 0, 0, 0, 0], [4, 5, 6, 7, 8]]),
            edge_attr=torch.tensor([1, 2, 3, 4, 5]),
        )
        with torch.no_grad():
            e_probe = self.ns["spherical_project"](model_tr.entity_table.weight)
            r_probe = self.ns["spherical_project"](model_tr.relation_embedding())
            fast_p, slow_p = model_tr.ratk.retention_rates(r_probe)
            enc_probe = model_tr.inductive_composer(
                e_probe, r_probe, e_probe.new_zeros(6, 1), [snap_tr],
                torch.tensor([[0, 0]]), relation_delta=torch.zeros_like(r_probe),
                ratk_fast=fast_p, ratk_slow=slow_p, return_encoding=True,
            )
            kept_poles = enc_probe.same_modes[0]
            lowest_cand = int(enc_probe.same_log_priors[0, :5].argmin().item())
            y_lowest = None
            for cand in (4, 5, 6, 7, 8):
                self.assertTrue((kept_poles == e_probe[cand]).all(-1).any().item())
                if torch.allclose(kept_poles[lowest_cand], e_probe[cand]):
                    y_lowest = cand
        self.assertIsNotNone(y_lowest)
        # Ensure `1.5-entmax` assigns non-zero mixture weight to all 5 poles by equalizing pole energy scale for the probe:
        with torch.no_grad():
            model_tr.ent_decoder.mode_val_weight.mul_(0.05)
            model_tr.ent_decoder.mode_energy_out.mul_(0.05)
            model_tr.ent_decoder.uni_pole_ev_energy.fill_(0.05)
            model_tr.inductive_composer.edge_conductance.weight.mul_(0.05)
            model_tr.inductive_composer.rel_transition_logit.weight.mul_(0.05)
            model_tr.inductive_composer.ind_role_fit.mul_(0.05)
            model_tr.inductive_composer.triple_obj_proj.mul_(0.05)
        q_drop = torch.tensor([[0, 0, y_lowest, 2]], dtype=torch.long)
        scores_tr, _ = model_tr([snap_tr], q_drop, [1], 2, [snap_tr], [1])
        scores_sp, _ = model_tr([snap_tr], q_drop, [1], 2, [snap_tr], [1], _return_pair_only=True)
        torch.testing.assert_close(scores_tr[0], model_tr.last_auxiliary["pair_ent_score"][0], atol=1e-12, rtol=1e-12)
        loss_tr = -scores_tr[0, y_lowest]
        g_ev_energy, g_ev_fuse = torch.autograd.grad(
            loss_tr, (model_tr.ent_decoder.uni_pole_ev_energy, model_tr.inductive_composer.uni_ev_fuse)
        )
        self.assertTrue(torch.isfinite(g_ev_energy).all() and g_ev_energy.norm().item() > 0.0)
        self.assertTrue(torch.isfinite(g_ev_fuse).all() and g_ev_fuse.norm().item() > 0.0)
