"""Numerical contracts for the semantic and temporal query channels and prediction-only decoder."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from datasets import history_ops
from training.losses import PredictionNLL
from profiling.notebook import notebook_model


def snapshot(rows):
    edges = torch.tensor(rows, dtype=torch.long).reshape(-1, 3)
    return SimpleNamespace(edge_index=edges[:, [0, 2]].T, edge_attr=edges[:, 1])


class EmbeddingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_model()

    def setUp(self):
        self.enterContext(torch.random.fork_rng())
        torch.manual_seed(29)
        self.comp = self.ns["InductiveRepresentationComposer"](4, 8).double().eval()
        self.ent = self.ns["spherical_project"](torch.randn(10, 8, dtype=torch.double))
        self.rel = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))
        self.snap = snapshot([(0, 0, 1), (0, 0, 1), (2, 0, 1), (2, 0, 3), (1, 2, 5)])
        self.pairs = torch.tensor([[0, 0], [0, 2], [0, 3], [6, 0], [7, 0], [7, 3]])
        self.kernel = self.ent.new_ones(4, 1)

    def contexts(self, graphs=None, kernel=None):
        events = history_ops.collect_window_events(graphs or [self.snap], self.ent.device)
        return self.comp._contexts(self.ent, self.rel, self.kernel if kernel is None else kernel,
                                   events, self.pairs)

    def test_cache_tracks_mutated_edges(self):
        old = self.contexts()[0]["same"]
        self.snap.edge_index[1, 0] = 8
        self.assertFalse(torch.allclose(old, self.contexts()[0]["same"]))
        self.snap.edge_index[1, 0] = 1
        torch.testing.assert_close(old, self.contexts()[0]["same"])
        with torch.inference_mode():
            torch.testing.assert_close(old, self.contexts()[0]["same"])

    def test_pair_activity_once_per_slot_and_semantics_once_per_triple(self):
        m = self.comp
        later = snapshot([(0, 0, 1), (0, 0, 4)])
        k = self.ent.new_tensor([[.3, .7]]).expand(4, 2)
        c, activity = self.contexts([self.snap, later], k)
        expected = .3 * m.lag_emb.weight[1] + .7 * m.lag_emb.weight[0]
        torch.testing.assert_close(activity[0], expected)
        self.assertFalse(activity[1:].any())
        dst = self.ent[[1, 4]]
        tau = torch.stack((
            expected + m.slot_lag_emb.weight[1] + m.slot_lag_emb.weight[0],
            .7 * m.lag_emb.weight[0] + m.slot_lag_emb.weight[0],
        ))
        mass = self.ent.new_tensor([[1.0], [0.7]])
        # (0, 0, 1) shares (0, 1) with (2, 0, 1) active at slot 0 (lag index 1); (0, 0, 4) has no other subject on (0, 4).
        lso = torch.stack((
            .3 * m.lag_emb.weight[1] + m.slot_lag_emb.weight[1],
            torch.zeros_like(m.lag_emb.weight[0]),
        ))
        x = F.gelu(
            m.event_object(dst) + m.event_relation(self.rel[0])
            + (tau @ m.event_time) + (lso @ m.event_lso)
        )
        pair_vec_0 = (self.ent[0] @ m.query_subject) * (self.rel[0] @ m.query_relation).tanh()
        struct_c = (pair_vec_0 * (dst @ m.triple_obj_proj)).sum(dim=-1, keepdim=True) / (8.0 ** 0.5)
        amp = torch.sigmoid(m.same_amp_content(x) + struct_c)
        # Isotropic scalar binding preserves 0-degree spherical alignment with each candidate dst!
        self.assertEqual(amp.shape, (2, 1))
        rec_logits = (x @ m.same_content_recency) + struct_c + mass.log()
        recency = F.softmax(rec_logits, dim=0)
        torch.testing.assert_close(c["same"][0], (dst * amp * recency).sum(0))
        self.assertFalse(c["same"][1:].any())
        # Queries 3..5 (`subjects 6, 7`) have zero Same/Cross/Peer history -> strictly zero unified poles!
        self.assertFalse(c["same_modes"][3:].any())
        # Queries 1..2 (`subject 0`, `rels 2, 3`) have no Same facts, yet inherit Cross candidate poles `{1, 4}` from `(0, 0, {1, 4})`!
        self.assertTrue(c["same_modes"][1:3].norm(dim=-1).gt(0).any())
        self.assertFalse(c["cross"][0].any())
        self.assertFalse(c["cross_aligned"][0].any())

    def test_out_of_phase_cross_and_same_separate_time_from_content(self):
        m = self.comp
        past = snapshot([(0, 2, 4)])
        now = snapshot([(1, 0, 3)])
        k = self.ent.new_tensor([[0, 1], [.5, .5], [1, 0], [.5, .5]])
        c, activity = self.contexts([past, now], k)
        t_lag = m.lag_emb.weight[1]
        tau = t_lag + m.slot_lag_emb.weight[1]
        x = F.gelu(
            m.event_object(self.ent[4]) + m.event_relation(self.rel[2])
            + (tau @ m.event_time)
        )
        msg = m.relation_message(m.relation_sender(self.rel[2])
                                 * m.relation_receiver(self.rel[0]).sigmoid())
        torch.testing.assert_close(c["cross"][0], msg * x)
        gate_cross = torch.sigmoid(m.content(x))
        compat_20 = F.softplus(
            m.cross_pole_compat(m.relation_sender(self.rel[2]) * m.relation_receiver(self.rel[0]).sigmoid())
        )
        amp_cross = torch.sigmoid(m.cross_pole_amp(x))
        roet_4 = m.roet(
            self.ent[4:5], x[None], torch.zeros_like(self.rel[2:3]), self.rel[0:1], self.rel[2:3]
        )[0]
        torch.testing.assert_close(c["cross_aligned"][0], compat_20 * amp_cross * gate_cross * roet_4)
        pair_vec_02 = (self.ent[0] @ m.query_subject) * (self.rel[2] @ m.query_relation).tanh()
        struct_024 = ((pair_vec_02 * (self.ent[4] @ m.triple_obj_proj)).sum() / (8.0 ** 0.5)).unsqueeze(0)
        amp_logit = m.same_amp_content(x) + struct_024
        amp = torch.sigmoid(amp_logit)
        # Competitive group softmax equals 1.0 on a unique historical target in (0, 2)!
        torch.testing.assert_close(c["same"][1], self.ent[4] * amp)
        # Unified pole `same_modes[1, 0]` preserves exact 0-deg spherical alignment (`cosine == 1.0`) with `ent[4]`
        # and Query 0 (`(0, 0)`) ALSO receives `ent[4]` as an unblurred Cross pole from `(0, 2, 4)`!
        self.assertAlmostEqual(
            F.cosine_similarity(c["same_modes"][1, 0].unsqueeze(0), self.ent[4].unsqueeze(0)).item(), 1.0, places=12
        )
        self.assertAlmostEqual(
            F.cosine_similarity(c["same_modes"][0, 0].unsqueeze(0), self.ent[4].unsqueeze(0)).item(), 1.0, places=12
        )
        torch.testing.assert_close(
            c["same_modes"][1, 1:], torch.zeros_like(c["same_modes"][1, 1:]), atol=0, rtol=0
        )
        torch.testing.assert_close(activity[1], t_lag)
        # Query 2 (`(0, 3)`) ALSO receives `ent[4]` as an unblurred Cross pole from `(0, 2, 4)`, while Queries 3..5 (`subjects 6, 7`) have zero unified poles!
        self.assertAlmostEqual(
            F.cosine_similarity(c["same_modes"][2, 0].unsqueeze(0), self.ent[4].unsqueeze(0)).item(), 1.0, places=12
        )
        self.assertFalse(
            activity[0].any() or c["same"][0].any() or c["same_modes"][3:].any()
            or c["cross"][1].any() or c["cross_aligned"][1].any() or c["peer"].any()
        )

    def test_timing_tracks_slots_not_multiplicity_or_object_identity(self):
        single = snapshot([(0, 0, 1)])
        twice = snapshot([(0, 0, 1), (0, 0, 1)])
        k = self.kernel.expand(-1, 2) / 2
        previous = self.contexts([single, snapshot([])], k)
        current = self.contexts([snapshot([]), single], k)
        repeated = self.contexts([single, single], k)
        duplicate = self.contexts([twice, snapshot([])], k)
        torch.testing.assert_close(previous, duplicate)
        for other in (current, repeated):
            self.assertFalse(torch.allclose(previous[0]["same"], other[0]["same"]))
            self.assertFalse(torch.allclose(previous[0]["cross"], other[0]["cross"]))
            self.assertFalse(torch.allclose(previous[0]["cross_aligned"], other[0]["cross_aligned"]))
            self.assertFalse(torch.allclose(previous[1], other[1]))
        other_objects = self.contexts([snapshot([(0, 0, 3), (0, 0, 4)]), snapshot([])], k)
        torch.testing.assert_close(previous[1], other_objects[1])
        self.assertFalse(torch.allclose(previous[0]["same"], other_objects[0]["same"]))

    def test_zero_temporal_projection_recovers_original_same(self):
        m = self.comp
        with torch.no_grad():
            m.event_time.zero_()
            m.event_lso.zero_()
            m.same_content_recency.zero_()
            m.triple_obj_proj.zero_()
        graphs = [self.snap, snapshot([(0, 0, 1), (0, 0, 4)])]
        dst = self.ent[[1, 4]]
        content = F.gelu(m.event_object(dst) + m.event_relation(self.rel[0]))
        # Under uniform kernel 0.5 per slot and zero temporal projections, competitive group softmax with log_mass
        # recovers exact normalized RATK kernel mass `masses / sum(masses)` (`[2/3, 1/3]`), invariant to slot order!
        k = self.ent.new_tensor([[.5, .5]]).expand(4, 2)
        masses = self.ent.new_tensor([[1.0], [0.5]])
        norm_masses = masses / masses.sum()
        original = (dst * m.same_amp_content(content).sigmoid() * norm_masses).sum(0)
        for order in (graphs, graphs[::-1]):
            contexts, _ = self.contexts(order, k)
            torch.testing.assert_close(contexts["same"][0], original)

    def test_same_binds_objects_to_slots_without_changing_pair_activity(self):
        m = self.comp
        graphs = [self.snap, snapshot([(0, 0, 4)])]
        k = self.ent.new_full((4, 2), .5, requires_grad=True)
        c, activity = self.contexts(graphs, k)
        swapped, other_activity = self.contexts(list(reversed(graphs)), k)
        torch.testing.assert_close(activity, other_activity)
        for name in ("same", "same_modes_log_prior", "pole_evidence", "cross", "cross_aligned", "peer", "peer_aligned", "range_aligned"):
            self.assertFalse(torch.allclose(c[name], swapped[name]))
        params = (
            k, m.lag_emb.weight, m.slot_lag_emb.weight,
            m.event_time, m.event_lso,
            m.same_content_recency,
            m.same_amp_content.weight, m.same_amp_content.bias,
        )
        for grad in torch.autograd.grad(c["same"][0].square().sum(), params):
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)
        cross_params = (m.content.weight, m.content.bias)
        for grad in torch.autograd.grad(c["cross_aligned"][1].square().sum(), cross_params):
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_temporal_channel_uses_motion_for_unseen_and_exact_pair_activity(self):
        m = self.comp
        pairs = torch.tensor([[0,0], [2,0], [7,0], [7,3]])
        graphs = [snapshot([(0,0,1)]), snapshot([(2,0,1)])]
        kernel = self.ent.new_tensor([[.3, .7]]).repeat(4,1).requires_grad_()
        delta = torch.zeros_like(self.rel)
        delta[0] = torch.randn_like(delta[0])
        delta.requires_grad_()
        args = self.ent, self.rel, kernel.log(), graphs, pairs
        _, _, hist, time = m(*args, relation_delta=delta)
        pair = (self.ent[pairs[:,0]] @ m.query_subject) * (self.rel[pairs[:,1]] @ m.query_relation).tanh()
        local = torch.zeros_like(time)
        local[0] = .3 * m.lag_emb.weight[1]
        local[1] = .7 * m.lag_emb.weight[0]
        expected = m.motion_gate(pair).sigmoid()*delta[pairs[:,1]] + m.activity_gate(pair).sigmoid()*local
        torch.testing.assert_close(time, expected)
        self.assertTrue(time[2].norm()>0)
        self.assertFalse(time[3].any() or hist[2:].any())
        _, _, _, conditioned_time = m(*args, relation_delta=delta, object_step=torch.randn_like(time))
        torch.testing.assert_close(time, conditioned_time)
        grads = torch.autograd.grad(time.square().sum(), (delta, kernel, m.lag_emb.weight,
                                    *m.motion_gate.parameters(), *m.activity_gate.parameters()))
        for grad in grads:
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_peer_matches_explicit_paths_and_gradients(self):
        # Verify unified Leave-Subject-Out Dual-Sphere Role-Range `(Phi, E*)` matches explicit LSO loop and gradients.
        triples = [(0, 0, 1), (0, 0, 2), (1, 0, 1), (1, 0, 3), (2, 0, 1),
                   (2, 0, 3), (2, 0, 4), (2, 1, 1), (3, 1, 4)]
        t_mat = torch.tensor(triples, dtype=torch.long)
        ent = self.ent.clone().requires_grad_(True)
        phi = self.ns["spherical_project"](torch.randn(10, 8, dtype=torch.double)).requires_grad_(True)
        range_w = torch.linspace(0.2, 1.0, len(triples), dtype=torch.double).unsqueeze(1).requires_grad_(True)
        pairs_u, sr = torch.unique(t_mat[:, :2], dim=0, return_inverse=True)
        groups = pairs_u[:, 0] * 4 + pairs_u[:, 1]
        obj_ids = t_mat[:, 2]
        ro_u, ro = torch.unique(t_mat[:, 1:], dim=0, return_inverse=True)
        objects = ro_u[:, 0] * 10 + ro_u[:, 1]
        q_pairs = torch.tensor([[0, 0], [1, 0], [2, 1], [5, 0], [5, 3]], dtype=torch.long)
        q_keys = q_pairs[:, 0] * 4 + q_pairs[:, 1]
        pos = torch.searchsorted(groups, q_keys).clamp_max(len(groups) - 1)
        same_hit = groups[pos] == q_keys
        qrows = torch.where(same_hit)[0]
        slot = pos
        same = torch.ones_like(qrows, dtype=torch.bool)
        # Re-index slot/same over matched query rows as in `_build_static_query_topo`:
        r_phi, r_ent, _ = self.comp._leave_subject_out_role_range(
            ent, phi, range_w, groups, sr, obj_ids, objects, ro, len(objects), pos[qrows], same, qrows, q_pairs,
        )
        ref_phi, ref_ent = [], []
        for s_q, r_q in q_pairs.tolist():
            idxs = [i for i, (u, r_i, _) in enumerate(triples) if r_i == r_q and u != s_q]
            if not idxs:
                ref_phi.append(torch.zeros_like(ent[0]))
                ref_ent.append(torch.zeros_like(ent[0]))
            else:
                den = sum(range_w[i] for i in idxs)
                num_p = sum((range_w[i] * phi[triples[i][2]] for i in idxs), torch.zeros_like(phi[0])) / den
                num_e = sum((range_w[i] * ent[triples[i][2]] for i in idxs), torch.zeros_like(ent[0])) / den
                ref_phi.append(self.comp._radial_squash(num_p.unsqueeze(0)).squeeze(0))
                ref_ent.append(self.comp._radial_squash(num_e.unsqueeze(0)).squeeze(0))
        exp_phi = torch.stack(ref_phi)
        exp_ent = torch.stack(ref_ent)
        torch.testing.assert_close(r_phi, exp_phi)
        torch.testing.assert_close(r_ent, exp_ent)
        torch.testing.assert_close(
            torch.autograd.grad((r_phi.square().sum() + r_ent.square().sum()), (ent, phi, range_w)),
            torch.autograd.grad((exp_phi.square().sum() + exp_ent.square().sum()), (ent, phi, range_w)),
        )

    def test_cold_subjects_and_absent_history(self):
        self.snap.seen_entities_through = torch.zeros(10, dtype=torch.bool)
        qs, qr, history, time = self.comp(self.ent, self.rel, self.kernel.log(), [self.snap],
                                          self.pairs, relation_delta=torch.zeros_like(self.rel))
        self.assertFalse(time[3:].any())
        base = self.ent[self.pairs[:, 0]]
        torch.testing.assert_close(qr, self.rel[self.pairs[:, 1]], atol=0, rtol=0)
        torch.testing.assert_close(qs, base, atol=0, rtol=0)
        self.assertFalse(history[3:].any())
        self.assertTrue(history[:3].norm(dim=1).gt(0).all())
        _, _, empty, timing = self.comp(self.ent, self.rel, self.kernel[:, :0], [], self.pairs,
                                         relation_delta=torch.zeros_like(self.rel))
        self.assertFalse(timing.any())
        self.assertFalse(empty.any())

    def test_fusion_uses_directed_memberships_and_base_poles(self):
        fusion = self.ns["EntityRelationFusion"](8, True, False, True).double()
        first = snapshot([(0, 0, 1), (1, 2, 0), (0, 0, 1), (0, 1, 2)])
        last = snapshot([(0, 0, 3)])
        delta = self.ns["tangent_project"](self.rel, torch.randn_like(self.rel)).requires_grad_()
        kernel = torch.randn(4, 2, dtype=torch.double).log_softmax(1).requires_grad_()
        actual = fusion(self.ent, self.rel, delta, kernel, [first, last])
        step = torch.zeros_like(self.ent)
        for i, j, t in [(0, 0, 0), (1, 2, 0), (0, 1, 0), (2, 3, 0), (0, 0, 1), (3, 2, 1)]:
            x, pole, v = self.ent[i], self.rel[j], delta[j]
            moved = v - (v @ x) * (pole + x) / (8 + pole @ x)
            gate = ((x @ fusion.entity_gate) * (moved @ fusion.motion_gate)).sigmoid()
            step[i] += kernel[j, t].exp() * gate * moved
        torch.testing.assert_close(actual, self.ns["spherical_retract"](self.ent, step))
        torch.testing.assert_close(actual.norm(dim=1), self.ent.norm(dim=1))
        torch.testing.assert_close(actual[4:], self.ent[4:], rtol=0, atol=0)
        for grad in torch.autograd.grad(actual.sum(), (kernel, delta, *fusion.parameters())):
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
        for graphs in ([], [snapshot([])], [first, last]):
            result = fusion(self.ent, self.rel, torch.zeros_like(delta), kernel[:, :len(graphs)], graphs)
            torch.testing.assert_close(result, self.ent, rtol=0, atol=0)

    def test_global_only_entity_receives_ratk_motion_through_candidate_table(self):
        model = self.ns["Model"](10, 4, 8, L=1, max_global_len=2).eval()
        past = snapshot([(6, 0, 4), (4, 2, 6)])
        recent = snapshot([(0, 0, 1), (1, 2, 0)])
        q = torch.tensor([[0, 0, 6, 3]])
        with patch.object(model.ent_decoder, "forward", wraps=model.ent_decoder.forward) as decode:
            model([recent], q, [2], 3, [past, recent], [1, 2], _capture_qualitative=True)
        aux = model.last_auxiliary
        table = decode.call_args.args[3]
        before = aux["_qual_evolved_ent_state"]
        self.assertFalse(torch.allclose(before[6], table[6]))
        torch.testing.assert_close(before[7], table[7], atol=0, rtol=0)
        # Isolate the candidate path from the query's dynamic relation and history.
        grads = torch.autograd.grad(table[6].sum(), (aux["relation_delta"], aux["evidence_log_kernel"],
                                                     model.ratk.temporal_proj[0]))
        for grad in grads:
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_all_three_contexts_receive_prediction_gradients(self):
        ent, rel = self.ent.requires_grad_(), self.rel.requires_grad_()
        kernel = self.ent.new_tensor([[.3, .7]]).expand(4, 2).log().requires_grad_()
        from datasets import Quadruple, TemporalKnowledgeGraph
        # 4-snapshot TKG with `max_history_len=2` window `[snap_2, snap_3]` so `snap_0` & `snap_1` genuinely exercise causal out-of-window paths (including multi-snapshot multiplicity `c = 2 > 1` for `out_count_rate`, with ZERO `* 0.0` dummy autograd hacks!):
        quads = [
            Quadruple(0, 0, 2, 0), Quadruple(1, 1, 5, 0),
            Quadruple(0, 0, 2, 1), Quadruple(1, 1, 5, 1),
            Quadruple(0, 0, 1, 2), Quadruple(0, 1, 4, 2), Quadruple(0, 1, 3, 2), Quadruple(2, 1, 4, 2), Quadruple(2, 0, 1, 2),
            Quadruple(0, 0, 1, 3), Quadruple(0, 0, 3, 3), Quadruple(2, 0, 3, 3), Quadruple(4, 0, 5, 3),
        ]
        tkg = TemporalKnowledgeGraph(quadruples=quads, num_nodes=10, num_rels=2, add_inverse=True)
        early, late = tkg.get_snapshot(2), tkg.get_snapshot(3)
        evo = self.ns["EvolutionModule"](10, 4, 8).double().eval()
        _, _, _, _ = evo([early, late], ent, rel, [1, 2], 3, 1.0, return_all=False)
        ratk = self.ns["GlobalRelationDynamics"](2, 8).double()
        dyn, aux = ratk(rel, [early, late], entity_state=ent)
        comp_full = self.ns["InductiveRepresentationComposer"](4, 8, max_history_len=2).double().eval()
        (
            h, r, history, temporal,
            same, same_modes, cross, peer_aligned, peer_ent_aligned,
            range_aligned, activity, role_signatures, same_log_priors,
            rel_persist, range_ent_burst,
        ) = comp_full(
            ent, dyn, kernel, [early, late], self.pairs,
            relation_delta=aux["relation_delta"], use_object_memory=True, return_aligned=True,
        )
        sub_role_sig = role_signatures[self.pairs[:, 0]]
        decoder = self.ns["SphericalQueryDecoder"](8).double().eval()
        loss = -decoder(
            h, r, history, ent, temporal=temporal, same=same, same_modes=same_modes,
            same_log_priors=same_log_priors, pole_evidence=comp_full.last_pole_evidence, cross=cross,
            peer=peer_aligned, peer_ent=peer_ent_aligned,
            range_aligned=range_aligned, range_ent_burst=range_ent_burst,
            activity=activity, rel_persist=rel_persist, sr_persist=comp_full.last_sr_persist,
            role_signatures=role_signatures, sub_role_sig=sub_role_sig,
            target_receptivity=comp_full.last_target_receptivity,
        )[:, 4].mean()
        gradients = torch.autograd.grad(loss, (ent, rel, kernel, *comp_full.parameters(), *decoder.parameters()))
        for grad in gradients:
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_peer_aligned_and_range_aligned_exclude_query_subject_and_preserve_direction(self):
        m = self.comp
        # Subject 0 shares anchor (rel 1, obj 5) with peers 2 and 3; peer 2 has target 7 and peer 3 has target 8 on rel 0.
        # First verify single-peer exact 0-degree alignment in Role-Signature space Phi and exact leave-subject-out exclusion:
        snap_hist = snapshot([(0, 1, 5), (2, 1, 5), (2, 0, 7), (0, 0, 1)])
        k = self.ent.new_ones(4, 1)
        events = history_ops.collect_window_events([snap_hist], self.ent.device)
        c, _ = m._contexts(self.ent, self.rel, k, events, torch.tensor([[0, 0], [2, 0]]))
        phi = c["role_signatures"]
        # Every entity role signature lives on S_d (`||Phi_v||_2 = sqrt(d)`), and cold entities match `_base_role_signatures`!
        torch.testing.assert_close(phi.norm(dim=1), self.ent.norm(dim=1))
        base_phi = m._base_role_signatures(self.ent, True)
        torch.testing.assert_close(phi[9], base_phi[9], atol=0, rtol=0)
        # For query (0, 0): peer 2 is the unique peer on (1, 5) and has unique target 7 on rel 0 -> 0-deg cosine with Phi[7]!
        cos_peer = F.cosine_similarity(c["peer_aligned"][0].unsqueeze(0), phi[7].unsqueeze(0)).item()
        self.assertAlmostEqual(cos_peer, 1.0, places=12)
        # Leave-subject-out range_aligned for (0, 0) excludes (0, 0, 1) and sees only (2, 0, 7) -> 0-deg cosine with Phi[7]!
        cos_range_0 = F.cosine_similarity(c["range_aligned"][0].unsqueeze(0), phi[7].unsqueeze(0)).item()
        self.assertAlmostEqual(cos_range_0, 1.0, places=12)
        # Leave-subject-out range_aligned for (2, 0) excludes (2, 0, 7) and sees only (0, 0, 1) -> 0-deg cosine with Phi[1]!
        cos_range_2 = F.cosine_similarity(c["range_aligned"][1].unsqueeze(0), phi[1].unsqueeze(0)).item()
        self.assertAlmostEqual(cos_range_2, 1.0, places=12)

        # Second, verify factorized dual-space spherical kernel peer regression matches explicit `<psi(s), psi(p)>` Nadaraya-Watson formula!
        snap_multi = snapshot([(0, 1, 5), (2, 1, 5), (3, 1, 5), (2, 0, 7), (3, 0, 8), (0, 0, 1)])
        ev_multi = history_ops.collect_window_events([snap_multi], self.ent.device)
        cm, _ = m._contexts(self.ent, self.rel, k, ev_multi, torch.tensor([[0, 0]]))
        phi_m = cm["role_signatures"]
        psi = F.softmax(m.peer_kernel_sig(phi_m) + (self.ent @ m.peer_kernel_ent), dim=-1)
        # Explicit kernel weights between query subject 0 and peers p in {2, 3} on shared anchor (1, 5) with degree 3:
        tau_1 = m.lag_emb.weight[0] + m.slot_lag_emb.weight[0]
        def triple_c(j_id, o_id, shared_partners):
            lso_v = tau_1 if shared_partners else torch.zeros_like(tau_1)
            return F.gelu(
                m.event_object(self.ent[o_id]) + m.event_relation(self.rel[j_id])
                + (tau_1 @ m.event_time) + (lso_v @ m.event_lso)
            )
        c_015 = triple_c(1, 5, True)
        c_215 = triple_c(1, 5, True)
        c_315 = triple_c(1, 5, True)
        w_015 = torch.sigmoid(m.peer_align_anchor(c_015)) / 3.0
        w_215 = torch.sigmoid(m.peer_align_anchor(c_215)) / 3.0
        w_315 = torch.sigmoid(m.peer_align_anchor(c_315)) / 3.0
        k_02 = (psi[0] * psi[2]).sum()
        k_03 = (psi[0] * psi[3]).sum()
        compat_01 = torch.sigmoid((m.peer_align_receiver(self.rel[0]).sigmoid() * m.peer_align_sender(self.rel[1])) @ m.peer_align_msg)
        # Notice `compat_01 * w_015` cancels out cleanly between numerator and denominator of `_peer_aligned_targets`!
        read_expected_sig = (w_215 * k_02 * phi_m[7] + w_315 * k_03 * phi_m[8]) / (w_215 * k_02 + w_315 * k_03)
        expected_peer_sig = m._radial_squash(read_expected_sig.unsqueeze(0)).squeeze(0)
        torch.testing.assert_close(cm["peer_aligned"][0], expected_peer_sig)

        z_zero = torch.zeros_like(self.rel[:1])
        def roet_peer_target(peer_id, target_id, c_anc):
            c_term = triple_c(0, target_id, False)
            c_rev = F.gelu(
                m.event_object(self.ent[peer_id]) + m.event_relation(self.rel[3]) + (tau_1 @ m.event_time)
            )
            term = m.roet.transport(
                self.ent[target_id : target_id + 1],
                m.roet.prepare(c_term[None], z_zero, self.rel[0:1], self.rel[0:1], True, same=True),
            )
            mid = m.roet(term, c_rev[None], z_zero, self.rel[0:1], self.rel[3:4])
            return m.roet(mid, c_anc[None], z_zero, self.rel[0:1], self.rel[1:2])[0]

        t_7 = roet_peer_target(2, 7, c_015)
        t_8 = roet_peer_target(3, 8, c_015)
        read_expected_ent = (w_215 * k_02 * t_7 + w_315 * k_03 * t_8) / (w_215 * k_02 + w_315 * k_03)
        expected_peer_ent = m._radial_squash(read_expected_ent.unsqueeze(0)).squeeze(0)
        torch.testing.assert_close(cm["peer_ent_aligned"][0], expected_peer_ent)

    def test_isotropic_same_and_partner_switch_preserve_direction_and_unseen_identity(self):
        # 1. Isotropic Same mode preserves 0-degree alignment with candidate on S_d
        m = self.comp
        past = snapshot([(0, 0, 2), (0, 0, 3)])
        now = snapshot([(0, 0, 3), (4, 0, 2)])  # candidate 2 dropped from (0,0) AND switched to partner 4!
        k = self.ent.new_tensor([[.4, .6]]).expand(4, 2)
        events = history_ops.collect_window_events([past, now], self.ent.device)
        c, _ = m._contexts(self.ent, self.rel, k, events, torch.tensor([[0, 0], [4, 0]]))
        # For pair (4, 0), entity 2 is the unique historical target: its mode direction has cosine 1.0 with ent[2]!
        mode_4 = c["same_modes"][1, 0]
        cos_4 = F.cosine_similarity(mode_4.unsqueeze(0), self.ent[2].unsqueeze(0)).item()
        self.assertAlmostEqual(cos_4, 1.0, places=12)
        # Partner switch alters (0, 0)'s context compared to when (4, 0, 2) is absent
        events_no_sw = history_ops.collect_window_events([past, snapshot([(0, 0, 3)])], self.ent.device)
        c_no_sw, _ = m._contexts(self.ent, self.rel, k, events_no_sw, torch.tensor([[0, 0]]))
        self.assertFalse(torch.allclose(c["same"][0], c_no_sw["same"][0]))
        self.assertFalse(torch.allclose(c["pole_evidence"][0], c_no_sw["pole_evidence"][0]))
        self.assertFalse(torch.allclose(c["same_modes_log_prior"][0], c_no_sw["same_modes_log_prior"][0]))
        # 2. Identity anchor gate preserves exact initial spherical state for unseen entities
        model = self.ns["Model"](10, 4, 8, L=1, max_global_len=2).eval()
        q = torch.tensor([[0, 0, 3, 3]])
        model([now], q, [2], 3, [past, now], [1, 2], _capture_qualitative=True)
        ent_star = model.last_auxiliary["_qual_ent_state"]
        base_init = self.ns["spherical_project"](model.ent_embedding)
        # Entity 8 never appeared in past or now -> delta^0 == 0 -> exact base_init[8]
        torch.testing.assert_close(ent_star[8], base_init[8], atol=0, rtol=0)

    def test_object_memory_matches_direct_other_subject_writes(self):
        # Verify unified Leave-Subject-Out (LSO) object distribution in Module 3 conditions `relation`
        # via `object_query_gate(pair)` and `tangent_project(dyn[r], range_ent_burst)` when `use_object_memory=True`!
        ratk = self.ns["GlobalRelationDynamics"](2, 8).double()
        comp = self.ns["InductiveRepresentationComposer"](4, 8, max_history_len=2).double().eval()
        rows = [[(0, 0, 1), (0, 0, 1), (2, 0, 3), (1, 2, 0)], [(2, 0, 1), (4, 1, 5)]]
        snaps = list(map(snapshot, rows))
        pairs = torch.tensor([[0, 0], [2, 0], [9, 0], [1, 2], [9, 2], [4, 1]])
        dyn, aux = ratk(self.rel, snaps, entity_state=self.ent)
        _, rel_no_mem, _, _ = comp(
            self.ent, dyn, aux["evidence_log_kernel"], snaps, pairs,
            relation_delta=aux["relation_delta"], use_object_memory=False,
        )
        out_mem = comp(
            self.ent, dyn, aux["evidence_log_kernel"], snaps, pairs,
            relation_delta=aux["relation_delta"], use_object_memory=True, return_aligned=True,
        )
        rel_mem = out_mem[1]
        range_ent_burst = out_mem[14]
        torch.testing.assert_close(rel_no_mem, dyn[pairs[:, 1]])
        pair_proj = (self.ent[pairs[:, 0]] @ comp.query_subject) * (dyn[pairs[:, 1]] @ comp.query_relation).tanh()
        has_rb = range_ent_burst.square().sum(dim=-1, keepdim=True) > 0
        mapped_rb = torch.where(has_rb, comp.object_frame_proj(range_ent_burst), torch.zeros_like(range_ent_burst))
        step = self.ns["tangent_project"](dyn[pairs[:, 1]], mapped_rb)
        torch.testing.assert_close((step * dyn[pairs[:, 1]]).sum(1), step.new_zeros(len(pairs)), atol=1e-12, rtol=1e-12)
        expected_rel = self.ns["spherical_retract"](
            dyn[pairs[:, 1]], comp.object_query_gate(pair_proj).sigmoid() * step
        )
        torch.testing.assert_close(rel_mem, expected_rel)
        # Role 1 has only sender 4, so LSO exclusion for `(4, 1)` leaves zero other-subject support:
        self.assertFalse(step[-1].any())
        torch.testing.assert_close(rel_mem[-1], dyn[1], atol=0, rtol=0)
        # Cold subject `(9, 0)` sees all other subjects' writes on role 0:
        self.assertTrue(step[2].norm() > 0)
        self.assertFalse(torch.allclose(rel_mem[2], dyn[0]))

    def test_cold_subject_prediction_uses_memory_with_one_decoder(self):
        model = self.ns["Model"](10, 4, 8, L=1, max_global_len=2).eval()
        past = snapshot([(0, 0, 1), (2, 0, 3)])
        recent = snapshot([(4, 0, 1)])
        q = torch.tensor([[9, 0, 3, 3], [9, 1, 4, 3]])
        with patch.object(model.ent_decoder, "forward", wraps=model.ent_decoder.forward) as decode:
            model([recent], q, [2], 3, [past, recent], [1, 2],
                  _capture_qualitative=True, _return_pair_only=True)
        decode.assert_called_once()
        aux = model.last_auxiliary
        _, relation, history, _ = decode.call_args.args
        self.assertFalse(history.any())
        base = aux["_qual_rel_state"][:2]
        torch.testing.assert_close(relation.norm(dim=1), base.norm(dim=1))
        self.assertFalse(torch.allclose(relation[0], base[0]))
        torch.testing.assert_close(relation[1], base[1], atol=0, rtol=0)
        loss, _ = PredictionNLL({})(None, None, q, aux)
        params = (*model.inductive_composer.range_amp.parameters(),
                  *model.inductive_composer.object_frame_proj.parameters(),
                  *model.inductive_composer.object_query_gate.parameters(), aux["evidence_log_kernel"])
        for grad in torch.autograd.grad(loss, params):
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_single_decoder_and_filtered_loss_match_dense_reference(self):
        cfg = dict(self.ns["model_config"], embedding_dim=8)
        model = self.ns["Model"].from_config(cfg, dict(history_len=1, max_global_len=2), 10, 4).eval()
        self.assertIsInstance(model.ent_decoder, self.ns["SphericalQueryDecoder"])
        q = torch.tensor([[0, 0, 1, 2], [0, 0, 2, 2], [0, 0, 2, 2], [5, 2, 4, 2]])
        snap_inv = snapshot([(0, 0, 1), (1, 2, 0), (0, 1, 3), (3, 3, 0)])
        with patch.object(model.ent_decoder, "forward", wraps=model.ent_decoder.forward) as decode:
            full, _ = model([snap_inv], q, [1], 2)
            decode.assert_called_once()
            subject, relation, history, entities = decode.call_args.args
            # Clean spherical subject states lie strictly on S_d and match the evolved entity table!
            torch.testing.assert_close(subject, entities[[0, 5]], atol=0, rtol=0)
            torch.testing.assert_close(subject.norm(dim=-1), entities[[0, 5]].norm(dim=-1))
        self.assertEqual(len(subject), 2)
        # Querying the SAME hub subject 0 on two different relations r=0 vs r=1 produces distinct decoded distributions!
        q_multi_rel = torch.tensor([[0, 0, 1, 2], [0, 1, 3, 2]])
        scores_mr, _ = model([snap_inv], q_multi_rel, [1], 2)
        self.assertFalse(torch.allclose(scores_mr[0], scores_mr[1]))
        temporal = decode.call_args.kwargs["temporal"]
        same = decode.call_args.kwargs["same"]
        same_modes = decode.call_args.kwargs["same_modes"]
        same_log_priors = decode.call_args.kwargs["same_log_priors"]
        cross = decode.call_args.kwargs["cross"]
        peer = decode.call_args.kwargs["peer"]
        peer_ent = decode.call_args.kwargs["peer_ent"]
        range_aligned = decode.call_args.kwargs["range_aligned"]
        range_ent_burst = decode.call_args.kwargs["range_ent_burst"]
        activity = decode.call_args.kwargs["activity"]
        rel_persist = decode.call_args.kwargs["rel_persist"]
        role_signatures = decode.call_args.kwargs["role_signatures"]
        sub_role_sig = decode.call_args.kwargs["sub_role_sig"]
        torch.testing.assert_close(sub_role_sig, role_signatures[[0, 5]])
        self.assertTrue(same[0].norm() > 0)
        self.assertFalse(same[1].any())
        self.assertTrue(same_modes[0].norm() > 0)
        self.assertFalse(same_modes[1].any())
        target_receptivity = decode.call_args.kwargs.get("target_receptivity")
        pole_evidence = decode.call_args.kwargs.get("pole_evidence")
        modes, log_w, _, q_ind_sig, q_ind_rec = model.ent_decoder.compose_modes(
            subject, relation, history, temporal=temporal,
            ind_history=decode.call_args.kwargs.get("ind_history"),
            same=same, same_modes=same_modes,
            same_log_priors=same_log_priors, pole_evidence=pole_evidence, cross=cross,
            peer=peer, peer_ent=peer_ent,
            range_aligned=range_aligned, range_ent_burst=range_ent_burst,
            activity=activity, rel_persist=rel_persist,
            sr_persist=decode.call_args.kwargs.get("sr_persist"),
            role_signatures=role_signatures, sub_role_sig=sub_role_sig,
            target_receptivity=target_receptivity, return_rec_query=True,
        )
        point_logits = torch.einsum("qhd,vd->qhv", modes, entities) / 8**.5
        n_same_m = model.ent_decoder.num_same_modes
        n_ind_m = modes.size(1) - n_same_m
        aux_ind_logits = (q_ind_sig @ role_signatures.T) / 8**.5
        if target_receptivity is not None:
            aux_ind_logits = aux_ind_logits + (q_ind_rec @ target_receptivity.T) / 8**.5
        sig_pad = torch.cat((
            point_logits.new_zeros(len(subject), n_same_m, len(entities)),
            aux_ind_logits.unsqueeze(1).expand(len(subject), n_ind_m, len(entities)),
        ), dim=1)
        mode_log_probs = F.log_softmax(point_logits + sig_pad, dim=-1)
        reference = torch.logsumexp(mode_log_probs + log_w.unsqueeze(-1), dim=1)[[0, 0, 0, 1]]
        torch.testing.assert_close(full, reference)
        altered = q.clone()
        altered[:, 2] = 9
        other, _ = model([snap_inv], altered, [1], 2)
        torch.testing.assert_close(other, full, atol=0, rtol=0)
        model([snap_inv], q, [1], 2, _return_pair_only=True)
        aux = model.last_auxiliary
        self.assertFalse({"comp_pair_ent_score", "range_scores", "facet_mixture_weights"} & aux.keys())
        loss, parts = PredictionNLL(self.ns["train_config"])(None, None, q, aux)
        filtered = reference.clone()
        filtered[0, 2] = filtered[1:3, 1] = -torch.inf
        expected = F.cross_entropy(filtered, q[:, 2])
        torch.testing.assert_close(loss, expected)
        self.assertNotIn("range_objective", parts)
        dense, _ = PredictionNLL(self.ns["train_config"])(full, None, q)
        torch.testing.assert_close(dense, expected)
        unfiltered, _ = PredictionNLL({"mask_true_answers": False})(None, None, q, aux)
        torch.testing.assert_close(unfiltered, F.nll_loss(full, q[:, 2]))
        weights = (model.ent_decoder.bilinear_out.weight, model.ent_decoder.same_query_scale.weight,
                   model.inductive_composer.same.value,
                   model.fusion.motion_gate, model.ratk.temporal_proj[0])
        torch.testing.assert_close(torch.autograd.grad(loss, weights), torch.autograd.grad(expected, weights))

    def test_spherical_query_decoder_preserves_batch_independence_and_coordinate_alignment(self):
        dec = self.ns["SphericalQueryDecoder"](8, rank_factor=4, dropout=0.0).double().train()
        ent = self.ns["spherical_project"](torch.randn(12, 8, dtype=torch.double))
        sub = ent[[0, 3, 7]]
        rel = self.ns["spherical_project"](torch.randn(3, 8, dtype=torch.double))
        hist = torch.randn(3, 8, dtype=torch.double)
        temp = torch.randn(3, 8, dtype=torch.double)
        same = torch.stack((ent[5], torch.zeros_like(ent[0]), ent[9]))
        scores_batch, q_batch = dec(sub, rel, hist, ent, temporal=temp, same=same, return_embedding=True)
        scores_single, q_single = dec(sub[:1], rel[:1], hist[:1], ent, temporal=temp[:1], same=same[:1],
                                      return_embedding=True)
        # Zero BatchNorm1d cross-query coupling even in training mode!
        torch.testing.assert_close(q_batch[:1], q_single)
        torch.testing.assert_close(scores_batch[:1], scores_single)
        # Coordinate-aligned Same strictly boosts target 5's logit over same=0 baseline.
        _, q_no_same = dec(sub[:1], rel[:1], hist[:1], ent, temporal=temp[:1], same=torch.zeros_like(same[:1]),
                           return_embedding=True)
        delta_q = (q_single - q_no_same).squeeze(0)
        self.assertGreater((delta_q @ ent[5]).item(), 0.0)
        # Empty query batch returns empty scores cleanly.
        empty_scores = dec(sub[:0], rel[:0], hist[:0], ent, temporal=temp[:0], same=same[:0])
        self.assertEqual(empty_scores.shape, (0, 12))
        # Orthogonal Cross projection eliminates collinearity with Same while preserving inactive Same.
        ortho_fn = self.ns["orthogonal_to_same"]
        cross = torch.stack((2.5 * ent[5] + 0.5 * ent[2], ent[4], ent[9]))
        ortho = ortho_fn(cross, same)
        torch.testing.assert_close((ortho[0] * same[0]).sum(), ent.new_tensor(0.0), atol=1e-12, rtol=0)
        torch.testing.assert_close(ortho[1], cross[1], atol=0, rtol=0)
        torch.testing.assert_close(ortho[2], torch.zeros_like(ortho[2]), atol=1e-12, rtol=0)
        act = torch.randn(3, 8, dtype=torch.double)
        _, q_no_cross_act = dec(sub, rel, hist, ent, temporal=temp, same=same, activity=act,
                                return_embedding=True)
        _, q_cross = dec(sub, rel, hist, ent, temporal=temp, same=same, cross=cross, activity=act,
                         return_embedding=True)
        _, q_zero_cross = dec(sub, rel, hist, ent, temporal=temp, same=same, cross=torch.zeros_like(cross),
                              activity=act, return_embedding=True)
        torch.testing.assert_close(q_zero_cross, q_no_cross_act)
        self.assertFalse(torch.allclose(q_cross[:2], q_no_cross_act[:2]))
        torch.testing.assert_close(q_cross[2], q_no_cross_act[2], atol=1e-12, rtol=0)
        # Dedicated Dual-Space Inductive vMF mode boosts peer/range candidates in Phi space without shifting Same mode vectors!
        phi = self.ns["spherical_project"](torch.randn(12, 8, dtype=torch.double))
        sub_phi = phi[[0, 3, 7]]
        peer_vec = torch.stack((phi[2], phi[4], phi[9]))
        range_vec = torch.stack((phi[6], phi[8], phi[9]))
        same_modes = torch.zeros(3, dec.num_same_modes, 8, dtype=torch.double)
        same_modes[0, 0] = ent[5]
        same_modes[0, 1] = ent[6]
        modes_ind, lw_ind, q_same_ind, q_sig_ind = dec.compose_modes(
            sub, rel, hist, temporal=temp, same=same, same_modes=same_modes, cross=cross,
            peer=peer_vec, range_aligned=range_vec, activity=act,
            role_signatures=phi, sub_role_sig=sub_phi, return_sig_query=True,
        )
        # `q_same_single` (`q_same_ind`) stays completely unpolluted by `peer_vec`, `range_vec`, and `phi`!
        torch.testing.assert_close(q_same_ind, q_cross)
        self.assertEqual(modes_ind.size(1), dec.num_same_modes + 1)
        self.assertEqual(lw_ind.size(1), dec.num_same_modes + 1)
        self.assertEqual(q_sig_ind.shape, (3, 8))
        # Verify hierarchical mixture weights normalize to 1 and every output row is an exact log-probability distribution!
        torch.testing.assert_close(lw_ind.logsumexp(dim=-1), lw_ind.new_zeros(3), atol=1e-12, rtol=0)
        # Dual-space batch independence and exact single-mode collapse when Same has <= 1 distinct target!
        scores_vmf = dec(
            sub, rel, hist, ent, temporal=temp, same=same, same_modes=same_modes,
            cross=cross, peer=peer_vec, range_aligned=range_vec, activity=act,
            role_signatures=phi, sub_role_sig=sub_phi,
        )
        torch.testing.assert_close(scores_vmf.logsumexp(dim=-1), scores_vmf.new_zeros(3), atol=1e-12, rtol=0)
        scores_vmf_row0 = dec(
            sub[:1], rel[:1], hist[:1], ent, temporal=temp[:1], same=same[:1], same_modes=same_modes[:1],
            cross=cross[:1], peer=peer_vec[:1], range_aligned=range_vec[:1], activity=act[:1],
            role_signatures=phi, sub_role_sig=sub_phi[:1],
        )
        torch.testing.assert_close(scores_vmf[:1], scores_vmf_row0)
        scores_single_mode = dec(
            sub, rel, hist, ent, temporal=temp, same=same, same_modes=None,
            cross=cross, peer=peer_vec, range_aligned=range_vec, activity=act,
            role_signatures=phi, sub_role_sig=sub_phi,
        )
        torch.testing.assert_close(scores_vmf[1], scores_single_mode[1])
        self.assertFalse(torch.allclose(scores_vmf[0], scores_single_mode[0]))
        # Verify flat single-pool mixture weights normalize to 1 (`logsumexp == 0`) and boost prioritized poles monotonically!
        priors_a = ent.new_zeros(3, dec.num_same_modes + 1)
        priors_b = priors_a.clone()
        priors_b[0, 1] = 2.0
        priors_b[0, 2] = -2.0
        _, lw_a, _ = dec.compose_modes(
            sub, rel, hist, temporal=temp, same=same, same_modes=same_modes, same_log_priors=priors_a,
            cross=cross, peer=peer_vec, range_aligned=range_vec, activity=act,
            role_signatures=phi, sub_role_sig=sub_phi,
        )
        _, lw_b, _ = dec.compose_modes(
            sub, rel, hist, temporal=temp, same=same, same_modes=same_modes, same_log_priors=priors_b,
            cross=cross, peer=peer_vec, range_aligned=range_vec, activity=act,
            role_signatures=phi, sub_role_sig=sub_phi,
        )
        torch.testing.assert_close(lw_a.logsumexp(dim=-1), lw_a.new_zeros(3), atol=1e-12, rtol=0)
        torch.testing.assert_close(lw_b.logsumexp(dim=-1), lw_b.new_zeros(3), atol=1e-12, rtol=0)
        self.assertGreater((lw_b[0, 0] - lw_b[0, 1]).item(), (lw_a[0, 0] - lw_a[0, 1]).item())
        # Verify exact unblurred poles keep full radius on active targets `0..k-1`, zero norm on excess poles `h >= k`, and relation persistence differentiates persistent vs one-shot turnover histories!
        comp = self.ns["InductiveRepresentationComposer"](num_rels=4, dim=8, max_history_len=4, num_same_modes=12).double().eval()
        ent_s = self.ns["spherical_project"](torch.randn(10, 8, dtype=torch.double))
        rel_s = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))
        # Relation 0 repeats (0, 0, 1) and (0, 0, 2) across t=1,2,3 (persistent, k=2); Relation 1 turns over (3, 1, 4) -> (3, 1, 5) -> (3, 1, 6) (one-shot)!
        g1 = snapshot([(0, 0, 1), (0, 0, 2), (3, 1, 4)])
        g2 = snapshot([(0, 0, 1), (0, 0, 2), (3, 1, 5)])
        g3 = snapshot([(0, 0, 1), (0, 0, 2), (3, 1, 6)])
        log_k = rel_s.new_full((4, 3), float(-torch.tensor(3.0, dtype=torch.double).log()))
        pq = torch.tensor([[0, 0], [3, 1]], dtype=torch.long)
        out_c = comp(
            ent_s, rel_s, log_k, [g1, g2, g3], pq,
            relation_delta=torch.zeros_like(rel_s), return_aligned=True,
        )
        sm_out, rel_pers_out = out_c[5], out_c[13]
        # Query 0 has k=2 targets -> poles 0..1 are exact unblurred candidate directions and excess poles h >= 2 are strictly 0!
        self.assertGreater(sm_out[0, 0].norm().item(), 0.0)
        self.assertGreater(sm_out[0, 1].norm().item(), 0.0)
        for h_i in range(2):
            cos_p1 = F.cosine_similarity(sm_out[0, h_i].unsqueeze(0), ent_s[1].unsqueeze(0)).item()
            cos_p2 = F.cosine_similarity(sm_out[0, h_i].unsqueeze(0), ent_s[2].unsqueeze(0)).item()
            self.assertAlmostEqual(max(cos_p1, cos_p2), 1.0, places=12)
        torch.testing.assert_close(sm_out[0, 2:], torch.zeros_like(sm_out[0, 2:]), atol=0, rtol=0)
        # Persistent relation 0 vs one-shot turnover relation 1 produce distinct non-zero persistence signatures!
        self.assertGreater(rel_pers_out[0].norm().item(), 0.0)
        self.assertGreater(rel_pers_out[1].norm().item(), 0.0)
        self.assertFalse(torch.allclose(rel_pers_out[0], rel_pers_out[1]))

        # Verify unified multi-evidence pole pool fuses `Same` `{1}` and `Cross` `{1, 4, 7}` into exact `3` unique 0-deg poles `{1, 4, 7}`!
        g_cross = snapshot([(0, 0, 1), (0, 2, 1), (0, 2, 4), (0, 3, 7)])
        log_k1 = rel_s.new_zeros((4, 1))
        out_uc = comp(
            ent_s, rel_s, log_k1, [g_cross], torch.tensor([[0, 0]], dtype=torch.long),
            relation_delta=torch.zeros_like(rel_s), return_aligned=True,
        )
        um_out, ulp_out = out_uc[5], out_uc[12][:, 1:]
        act_um = um_out[0].norm(dim=-1) > 1e-6
        self.assertEqual(int(act_um.sum().item()), 3)
        self.assertTrue(torch.isinf(ulp_out[0, 3:]).all())
        matched_ids = set()
        for h_idx in range(3):
            best_c, best_id = max(
                (F.cosine_similarity(um_out[0, h_idx].unsqueeze(0), ent_s[eid].unsqueeze(0)).item(), eid)
                for eid in (1, 4, 7)
            )
            self.assertAlmostEqual(best_c, 1.0, places=12)
            matched_ids.add(best_id)
        self.assertEqual(matched_ids, {1, 4, 7})

    def test_out_of_window_same_activity_and_near_context_triggers(self):
        comp = self.ns["InductiveRepresentationComposer"](num_rels=4, dim=8, max_history_len=2, num_same_modes=4).double().eval()
        # Make targets 3 and 4 start with identical embeddings so only in-window triggers differentiate them:
        raw_e = torch.randn(8, 8, dtype=torch.double)
        raw_e = torch.cat((raw_e[:4], raw_e[3:4], raw_e[5:]), dim=0)
        ent = self.ns["spherical_project"](raw_e)
        rel = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))
        # In-window: subject 0 interacts with 3 on cross relation 2 `(0, 2, 3)` AND subject 5 uses 3 on query relation 0 `(5, 0, 3)`;
        # candidate 4 is completely dormant inside the window. Query `(0, 0)` has NO in-window `(0, 0, *)` facts!
        win_g1 = snapshot([(5, 0, 3)])
        win_g2 = snapshot([(0, 2, 3)])
        events = history_ops.collect_window_events([win_g1, win_g2], ent.device)
        pairs = torch.tensor([[0, 0], [6, 1]], dtype=torch.long)
        # Out-of-window `same_stream` for query 0: candidates 3 and 4 have identical count=3 and gap=5!
        same_stream = (
            torch.tensor([0, 0], dtype=torch.long),
            torch.tensor([3, 4], dtype=torch.long),
            torch.tensor([3, 3], dtype=torch.long),
            torch.tensor([5, 5], dtype=torch.long),
        )
        k_markov = ent.new_tensor([[1e-6, 1.0 - 1e-6]]).expand(4, 2)
        k_flat = ent.new_tensor([[0.5, 0.5]]).expand(4, 2)
        c_m, act_m = comp._contexts(ent, rel, k_markov, events, pairs, causal_prefix=(same_stream, None, None, None))
        c_f, act_f = comp._contexts(ent, rel, k_flat, events, pairs, causal_prefix=(same_stream, None, None, None))
        # 1. `repeat_out_window` query 0 receives strictly non-zero `activity`, whereas `new_tail` query 1 stays exact 0:
        self.assertGreater(act_m[0].norm().item(), 0.0)
        torch.testing.assert_close(act_m[1], torch.zeros_like(act_m[1]), atol=0, rtol=0)
        # 2. Out-of-window priors are not crushed by `K_r(t-K) = 1e-6` (free from `kernel[:, 0]` cliff):
        self.assertFalse(torch.allclose(c_m["same_modes_log_prior"][0, 0], c_m["same_modes_log_prior"][0, 1]))
        # 3. Even if no cross/load difference existed, `same_stream` survival is independent of `kernel[:, 0]`:
        empty_ev = history_ops.collect_window_events([snapshot([(7, 3, 2)]), snapshot([(7, 3, 2)])], ent.device)
        cm0, act0 = comp._contexts(ent, rel, k_markov, empty_ev, pairs, causal_prefix=(same_stream, None, None, None))
        cf0, actf0 = comp._contexts(ent, rel, k_flat, empty_ev, pairs, causal_prefix=(same_stream, None, None, None))
        torch.testing.assert_close(cm0["same_modes"], cf0["same_modes"])
        torch.testing.assert_close(act0, actf0)
        # Without in-window triggers, identical embeddings & `(sc_out, sgap_out)` tie exactly; with triggers, symmetry breaks!
        torch.testing.assert_close(cm0["same_modes_log_prior"][0, 0], cm0["same_modes_log_prior"][0, 1])
        self.assertNotAlmostEqual(
            c_m["same_modes_log_prior"][0, 0].item(), c_m["same_modes_log_prior"][0, 1].item(), places=6
        )

    def test_step1_disjoint_peer_poles_role_fit_and_sr_persist_routing(self):
        comp = self.ns["InductiveRepresentationComposer"](
            num_rels=4, dim=8, max_history_len=3, num_same_modes=6, num_cross_modes=4, num_peer_modes=4
        ).double().eval()
        ent = self.ns["spherical_project"](torch.randn(10, 8, dtype=torch.double))
        rel = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))
        # Subject 0 on rel 0 repeats target 1 (`persist_tr > 0`); Subject 3 on rel 0 turns over 4 -> 5 -> 6 (`turn_tr > 0`, same rel 0!)
        # Also Subject 0 has cross `(0, 2, 4)` -> 4 is in Cross(0, 0); and peer 3 shares `(2, 4)` via `(3, 2, 4)` with targets `{5, 6}` on rel 0,
        # plus 2-hop `(0, 2, 4) -> (4, 1, 8)` -> `{5, 6, 8}` are strictly disjoint Peer/2-Hop poles!
        g1 = snapshot([(0, 0, 1), (3, 0, 4), (0, 2, 4), (3, 2, 4)])
        g2 = snapshot([(0, 0, 1), (3, 0, 5), (4, 1, 8)])
        g3 = snapshot([(0, 0, 1), (3, 0, 6)])
        log_k = rel.new_full((4, 3), float(-torch.tensor(3.0, dtype=torch.double).log()))
        pairs = torch.tensor([[0, 0], [3, 0], [9, 1]], dtype=torch.long)
        out = comp(ent, rel, log_k, [g1, g2, g3], pairs, relation_delta=torch.zeros_like(rel), return_aligned=True)
        um = out[5]
        sr_p = comp.last_sr_persist
        # 1. Pair-specific `sr_persist` differentiates persistent `(0, 0)` from exploratory turnover `(3, 0)` on the SAME relation 0, while cold `(9, 1)` is exact 0:
        self.assertGreater(sr_p[0].norm().item(), 0.0)
        self.assertGreater(sr_p[1].norm().item(), 0.0)
        self.assertFalse(torch.allclose(sr_p[0], sr_p[1]))
        torch.testing.assert_close(sr_p[2], torch.zeros_like(sr_p[2]), atol=0, rtol=0)
        # 2. For query `(0, 0)`: Unified `(S + C + P)` pool fuses Same `{1}`, Cross `{4}`, and Peer/2-Hop `{5, 6, 8}` (`5` distinct 0-deg poles, excluding self `0`!):
        act_u0 = um[0].norm(dim=-1) > 1e-6
        self.assertGreaterEqual(int(act_u0.sum().item()), 4)
        for m_i in range(int(act_u0.sum().item())):
            p_dir = um[0, m_i].unsqueeze(0)
            best_allowed = max(F.cosine_similarity(p_dir, ent[k].unsqueeze(0)).item() for k in (1, 4, 5, 6, 8))
            self.assertAlmostEqual(best_allowed, 1.0, places=12)
            self.assertLess(F.cosine_similarity(p_dir, ent[0].unsqueeze(0)).item(), 0.999999)
        # 3. Cold subject `(9, 1)` has 0 Same/Cross/2-hop discrete poles (`act_u2 == 0`) so 100% mass stays cleanly on Dual-Sphere `ind_base_pt`:
        act_u2 = um[2].norm(dim=-1) > 1e-6
        self.assertEqual(int(act_u2.sum().item()), 0)

    def test_step2_partner_dedup_in_causal_stream(self):
        from datasets import Quadruple, TemporalKnowledgeGraph
        # Subject 0 interacts with partner 1 across 6 relations at t=0, and with distinct partners {2, 3, 4} at t=0:
        quads = [Quadruple(0, r_id, 1, 0) for r_id in range(6)] + [
            Quadruple(0, 0, 2, 0),
            Quadruple(0, 1, 3, 0),
            Quadruple(0, 2, 4, 0),
            Quadruple(5, 0, 6, 1),
            Quadruple(5, 0, 6, 2),
        ]
        tkg = TemporalKnowledgeGraph(quadruples=quads, num_nodes=8, num_rels=6, add_inverse=False)
        idx = history_ops.CausalStreamIndex(tkg)
        # With `max_cross_per_sub=5`, without `(u, o)` dedup partner 1's 6 relations would fill all 5 slots!
        # With max-2 per `(u, o)` dedup, partner 1 uses at most 2 slots and distinct partners {2, 3, 4} are preserved:
        _, cross_out, _, _ = idx.query_causal_prefix(
            torch.tensor([[0, 5]], dtype=torch.long), max_hist_snap=1, win_first_snap=1, max_cross_per_sub=5
        )
        self.assertIsNotNone(cross_out)
        co = set(cross_out[4].tolist())
        self.assertGreaterEqual(len(co), 4)

    def test_dormant_only_role_drift_and_subject_invariant_receptivity(self):
        from datasets import Quadruple, TemporalKnowledgeGraph
        # Entity 6 only acts at t=0 (strictly dormant at t=2 with K=1); Entity 0 acts at BOTH t=0 (rel 1) and t=1 (rel 0, in-window); Entity 7 is cold:
        quads = [
            Quadruple(6, 0, 4, 0),
            Quadruple(0, 1, 5, 0),
            Quadruple(0, 0, 1, 1),
            Quadruple(0, 0, 2, 2),
        ]
        tkg = TemporalKnowledgeGraph(quadruples=quads, num_nodes=8, num_rels=2, add_inverse=True)
        snaps = [tkg.get_snapshot(0), tkg.get_snapshot(1)]
        model = self.ns["Model"](8, 4, 8, L=1, max_global_len=1).double().eval()
        q = torch.tensor([[0, 0, 2, 2]], dtype=torch.long)
        model([snaps[1]], q, [1], 2, [snaps[1]], [1], _capture_qualitative=True)
        aux = model.last_auxiliary
        table_with_cp = aux["_qual_ent_state"]
        before = aux["_qual_evolved_ent_state"]
        # 1) Strictly dormant entity 6 receives RATK role drift on S_d, cold entity 7 is untouched:
        self.assertFalse(torch.allclose(before[6], table_with_cp[6]))
        torch.testing.assert_close(before[7], table_with_cp[7], atol=0, rtol=0)
        torch.testing.assert_close(table_with_cp.norm(dim=1), before.norm(dim=1))
        # 2) In-window entity 0 is 100% protected from stale t=0 role-1 drift (`use_causal_prefix=True` vs `False` gives exact same state for entity 0!):
        ent_no_cp = model.fusion(
            before, aux["base_rel_state"], aux["relation_delta"], aux["evidence_log_kernel"], [snaps[1]], use_causal_prefix=False
        )
        if model.identity_anchor_gate is not None:
            base_e0 = self.ns["spherical_project"](model.ent_embedding)
            ent_no_cp = model.identity_anchor_gate(base_e0, ent_no_cp)
        torch.testing.assert_close(table_with_cp[0], ent_no_cp[0], atol=0, rtol=0)

        # 3) `Same` vs `Inductive` family weight is invariant to `target_receptivity`, and `q_rec` is subject-invariant (zero subject memorization):
        dec = model.ent_decoder
        ent = table_with_cp
        sub = ent[[0, 0]]
        rel = self.ns["spherical_project"](torch.randn(2, 8, dtype=torch.double))
        hist = torch.randn(2, 8, dtype=torch.double)
        temp = torch.randn(2, 8, dtype=torch.double)
        phi = self.ns["spherical_project"](torch.randn(8, 8, dtype=torch.double))
        psi_a = torch.randn(8, 8, dtype=torch.double)
        psi_b = 5.0 * psi_a
        same = ent[[1, 1]]
        same_modes = torch.zeros(2, dec.num_same_modes, 8, dtype=torch.double)
        same_modes[0, 0] = ent[1]
        same_modes[1, 0] = ent[1]
        same_modes[1, 1] = ent[2]
        _, lw_a, _ = dec.compose_modes(
            sub, rel, hist, temporal=temp, same=same, same_modes=same_modes,
            role_signatures=phi, sub_role_sig=phi[[0, 0]], target_receptivity=psi_a,
        )
        _, lw_b, _ = dec.compose_modes(
            sub, rel, hist, temporal=temp, same=same, same_modes=same_modes,
            role_signatures=phi, sub_role_sig=phi[[0, 0]], target_receptivity=psi_b,
        )
        torch.testing.assert_close(lw_a, lw_b, atol=1e-12, rtol=0)
        q_rec_same_rel = dec._inductive_rec_query(rel[[0, 0]], temp[[0, 0]], has_rec_space=True)
        torch.testing.assert_close(q_rec_same_rel[0], q_rec_same_rel[1], atol=0, rtol=0)

    def test_query_guided_hop2_recalls_target_beyond_hub_cap_and_decays_stale_same_poles(self):
        from datasets import Quadruple, TemporalKnowledgeGraph
        # Hub bridge z=1 has 10 fresh edges on unrelated rel 1 at t=1 `(1, 1, 10..19)`, and 1 older edge on queried rel 0 `(1, 0, 25)` at t=0.
        # Subject 0 connects to bridge 1 via `(0, 1, 1)` at t=1. Query at t=2 asks `(0, 0, ?)` with `hop2_cap=4`:
        # Blind `hop2_cap=4` would only keep 4 of the t=1 rel-1 edges and drop target 25, whereas query-guided `(z, r_q)` recovers target 25!
        quads = [Quadruple(1, 0, 25, 0)] + [Quadruple(1, 1, 10 + k, 1) for k in range(10)] + [
            Quadruple(0, 1, 1, 1),
            Quadruple(0, 0, 25, 2),
        ]
        tkg = TemporalKnowledgeGraph(quadruples=quads, num_nodes=30, num_rels=2, add_inverse=False)
        cidx = history_ops.CausalStreamIndex(tkg)
        _, _, hop2_out, _ = cidx.query_causal_prefix(
            torch.tensor([[0, 0]], dtype=torch.long), max_hist_snap=1, win_first_snap=1, hop1_cap=4, hop2_cap=4
        )
        self.assertIsNotNone(hop2_out)
        self.assertIn(25, set(hop2_out[10].tolist()))

        # Verify out-of-window Same poles preserve full bounded vMF concentration (`>= ||E_o*||_2`) and exact 0-deg spherical direction:
        comp = self.ns["InductiveRepresentationComposer"](num_rels=4, dim=8, max_history_len=2, num_same_modes=4).double().eval()
        ent = self.ns["spherical_project"](torch.randn(8, 8, dtype=torch.double))
        rel = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))
        ev = history_ops.collect_window_events([snapshot([(5, 2, 6)]), snapshot([(5, 2, 6)])], ent.device)
        k_unif = ent.new_full((4, 2), 0.5)
        pairs = torch.tensor([[0, 0], [1, 0]], dtype=torch.long)
        same_s = (
            torch.tensor([0, 1], dtype=torch.long),
            torch.tensor([3, 3], dtype=torch.long),
            torch.tensor([4.0, 1.0]),
            torch.tensor([2.0, 40.0]),
        )
        ctx_out, _ = comp._contexts(ent, rel, k_unif, ev, pairs, causal_prefix=(same_s, None, None, None))
        p_fresh = ctx_out["same_modes"][0, 0]
        p_stale = ctx_out["same_modes"][1, 0]
        self.assertAlmostEqual(F.cosine_similarity(p_fresh.unsqueeze(0), ent[3].unsqueeze(0)).item(), 1.0, places=12)
        self.assertAlmostEqual(F.cosine_similarity(p_stale.unsqueeze(0), ent[3].unsqueeze(0)).item(), 1.0, places=12)
        torch.testing.assert_close(p_fresh.norm(), ent[3].norm())
        torch.testing.assert_close(p_stale.norm(), ent[3].norm())
        self.assertGreater(ctx_out["same_modes_log_prior"][0, 0].item(), ctx_out["same_modes_log_prior"][1, 0].item())

        # Verify flat single-pool `compose_modes` preserves exact log-probability normalization (`logsumexp == 0`) under pole priors:
        dec = self.ns["SphericalQueryDecoder"](embedding_dim=8, num_same_modes=4, num_cross_modes=4, num_peer_modes=8).double().eval()
        sm_p = torch.zeros(1, 4, 8, dtype=torch.double)
        sm_p[0, 0] = ent[2]
        sm_p[0, 1] = ent[4]
        ev_p = torch.randn(1, 4, 8, dtype=torch.double)
        lp_p = ent.new_tensor([[0.0, 0.5, -0.5, -torch.inf, -torch.inf]])
        _, lw_flat, _ = dec.compose_modes(
            ent[:1], rel[:1], torch.zeros(1, 8, dtype=torch.double),
            temporal=torch.zeros(1, 8, dtype=torch.double),
            same=ent[2:3], same_modes=sm_p, same_log_priors=lp_p, pole_evidence=ev_p,
        )
        torch.testing.assert_close(lw_flat.logsumexp(dim=-1), lw_flat.new_zeros(1), atol=1e-12, rtol=0)
        self.assertTrue(torch.isneginf(lw_flat[0, 2:4]).all().item())
        self.assertTrue(torch.isfinite(lw_flat[0, -1]).item())

    def test_mixture_tiles_and_masked_fallback_across_boundaries(self):
        from training.losses import _SparseTargetMultiPoleNLLFn
        with torch.random.fork_rng():
            torch.manual_seed(203)
            iq, sq, bank, qa, ca = [torch.randn(n, 3, dtype=torch.double, requires_grad=True)
                                   for n in (3, 5, 11, 3, 11)]
            iw, sw = [torch.randn(n, dtype=torch.double, requires_grad=True) for n in (3, 5)]
            ir, sr = torch.arange(3), torch.tensor([0, 0, 0, 2, 2])
            mix = self.ns["_UnifiedMultiPoleMixtureFn"].apply
            actual = mix(iq, iw, ir, sq, sw, sr, qa, ca, bank, 3, 3)
            comb = torch.cat((bank, ca), dim=1).T
            a = torch.cat((iq, qa), dim=1) @ comb
            b = sq @ bank.T
            li, ls = a.log_softmax(1) + iw[:, None], b.log_softmax(1) + sw[:, None]
            expected = torch.stack([torch.cat((li[k:k+1], ls[sr == k])).logsumexp(0) for k in range(3)])
            torch.testing.assert_close(actual, expected)
            inputs = (iq, sq, bank, qa, ca, iw, sw)
            go = torch.randn_like(actual)
            torch.testing.assert_close(torch.autograd.grad(actual, inputs, go),
                                       torch.autograd.grad(expected, inputs, go))
            ids = torch.tensor([0, 2])
            rows, cols = torch.tensor([0, 1, 1]), torch.tensor([10, 0, 6])
            masked, full = _SparseTargetMultiPoleNLLFn._eval_fallback_lse64(
                ids, rows, cols, 3, iq, iw, a.logsumexp(1, keepdim=True),
                sq, sw, sr, b.logsumexp(1, keepdim=True), qa, ca, bank, comb, bank.T, 2)
            ref = expected[ids].flatten().index_fill(0, rows * 11 + cols, -torch.inf).view(2, 11)
            torch.testing.assert_close(masked, ref.logsumexp(1))
            torch.testing.assert_close(full, expected[ids].logsumexp(1))

    def test_log_mixture_extreme_tail_matches_autograd(self):
        mix = self.ns["_UnifiedMultiPoleMixtureFn"].apply
        q = torch.tensor([[1.], [1.001]], requires_grad=True)
        lw = torch.tensor([-0.4, -1.1], requires_grad=True)
        ent = torch.tensor([[0.], [-200.], [-1000.]], requires_grad=True)
        rows = torch.tensor([0])
        actual = mix(q[:1], lw[:1], rows, q[1:], lw[1:], rows, None, None, ent, 1, 2)
        ref = torch.logsumexp((q @ ent.T).log_softmax(1) + lw[:, None], 0, keepdim=True)
        torch.testing.assert_close(actual, ref)
        inputs = (q, lw, ent)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs),
                                   torch.autograd.grad(ref.sum(), inputs), atol=1e-4, rtol=1e-4)

    def test_unified_multipole_kernel_and_indexed_autograd_exactness(self):
        ent = self.ns["spherical_project"](torch.randn(10, 8, dtype=torch.double))
        rel = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))
        dec = self.ns["SphericalQueryDecoder"](
            embedding_dim=8, rank_factor=4, num_same_modes=4, num_cross_modes=4, num_peer_modes=4, dropout=0.0
        ).double().eval()
        sub = ent[[0, 1, 2]]
        q_rel = rel[[0, 0, 1]]
        hist = torch.randn(3, 8, dtype=torch.double)
        temp = torch.randn(3, 8, dtype=torch.double)
        phi = self.ns["spherical_project"](torch.randn(10, 8, dtype=torch.double))
        psi = torch.randn(10, 8, dtype=torch.double)
        sub_phi = phi[[0, 1, 2]]
        # Row 0 has unified multi-evidence poles `{6, 4}`; Row 1 has Peer pole `{8}`; Row 2 is completely cold (0 discrete poles):
        same = torch.stack((ent[6], torch.zeros_like(ent[0]), torch.zeros_like(ent[0])))
        sm = torch.zeros(3, 4, 8, dtype=torch.double)
        sm[0, 0] = ent[6]
        sm[0, 1] = ent[4]
        sm[1, 0] = ent[8]
        ev_u = torch.zeros(3, 4, 8, dtype=torch.double)
        ev_u[0, :2] = torch.randn(2, 8, dtype=torch.double)
        ev_u[1, 0] = torch.randn(8, dtype=torch.double)

        expected_cols = dec.num_same_modes + 1
        sub_g = sub.clone().requires_grad_(True)
        q_rel_g = q_rel.clone().requires_grad_(True)
        ent_g = ent.clone().requires_grad_(True)
        phi_g = phi.clone().requires_grad_(True)
        psi_g = psi.clone().requires_grad_(True)
        ev_g = ev_u.clone().requires_grad_(True)
        scores_u = dec(
            sub_g, q_rel_g, hist, ent_g, temporal=temp, same=same, same_modes=sm, pole_evidence=ev_g,
            role_signatures=phi_g, sub_role_sig=sub_phi, target_receptivity=psi_g,
        )
        modes_g, lw_g, _, q_sig_g, q_rec_g = dec.compose_modes(
            sub_g, q_rel_g, hist, temporal=temp, same=same, same_modes=sm, pole_evidence=ev_g,
            role_signatures=phi_g, sub_role_sig=sub_phi, target_receptivity=psi_g, return_rec_query=True,
        )
        self.assertEqual(modes_g.size(1), expected_cols)
        torch.testing.assert_close(lw_g.logsumexp(dim=-1), lw_g.new_zeros(3), atol=1e-12, rtol=0)
        n_s = dec.num_same_modes
        n_i = expected_cols - n_s
        pt_log = torch.einsum("qhd,vd->qhv", modes_g, ent_g) / (8.0 ** 0.5)
        aux_log = ((q_sig_g @ phi_g.T) + (q_rec_g @ psi_g.T)) / (8.0 ** 0.5)
        pad_aux = torch.cat((
            pt_log.new_zeros(3, n_s, len(ent_g)),
            aux_log.unsqueeze(1).expand(3, n_i, len(ent_g)),
        ), dim=1)
        ref_u = torch.logsumexp(F.log_softmax(pt_log + pad_aux, dim=-1) + lw_g.unsqueeze(-1), dim=1)
        torch.testing.assert_close(scores_u, ref_u, atol=1e-12, rtol=1e-12)
        w_probe = torch.randn_like(scores_u)
        grads_actual = torch.autograd.grad((scores_u * w_probe).sum(), (sub_g, q_rel_g, ent_g, phi_g, psi_g, ev_g), retain_graph=True)
        grads_ref = torch.autograd.grad((ref_u * w_probe).sum(), (sub_g, q_rel_g, ent_g, phi_g, psi_g, ev_g))
        for ga, gr in zip(grads_actual, grads_ref, strict=True):
            torch.testing.assert_close(ga, gr, atol=1e-11, rtol=1e-11)

        # Verify `_IndexedDotFn` and `_IndexedWeightedPoolFn` pass `torch.autograd.gradcheck` to machine precision:
        dot_fn = self.ns["_IndexedDotFn"]
        pool_fn = self.ns["_IndexedWeightedPoolFn"]
        a_gc = torch.randn(3, 6, dtype=torch.double, requires_grad=True)
        b_gc = torch.randn(5, 6, dtype=torch.double, requires_grad=True)
        uq_gc = torch.tensor([0, 0, 1, 2, 2], dtype=torch.long)
        uo_gc = torch.tensor([1, 3, 2, 0, 4], dtype=torch.long)
        self.assertTrue(torch.autograd.gradcheck(lambda a, b: dot_fn.apply(a, b, uq_gc, uo_gc, 0.5), (a_gc, b_gc)))
        w_gc = torch.randn(5, 1, dtype=torch.double, requires_grad=True)
        t_gc = torch.randn(4, 6, dtype=torch.double, requires_grad=True)
        dst_gc = torch.tensor([0, 0, 1, 2, 1], dtype=torch.long)
        src_gc = torch.tensor([1, 3, 2, 0, 1], dtype=torch.long)
        self.assertTrue(torch.autograd.gradcheck(lambda w, t: pool_fn.apply(w, t, dst_gc, src_gc, 3), (w_gc, t_gc)))

    def test_powerlaw_horizon_phase_and_discontinuous_partner_facets(self):
        from datasets import Quadruple, TemporalKnowledgeGraph
        # 1) Mechanism 1: At extreme ICEWS-scale out-of-window gaps (`gap = 240`, `15x` beyond `K = 16`),
        # `repeat_out_window` retains strong non-vanishing `activity` & `sr_persist` distinct from `new_tail` (`== 0`),
        # while rotating smoothly from `tail_lag` (`gap = 17`) toward `far_lag_emb` (`gap = 240`):
        comp = self.ns["InductiveRepresentationComposer"](num_rels=4, dim=8, max_history_len=16, num_same_modes=4).double().eval()
        ent = self.ns["spherical_project"](torch.randn(10, 8, dtype=torch.double))
        rel = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))
        snaps_16 = [snapshot([(7, 2, 8)]) for _ in range(16)]
        ev_16 = history_ops.collect_window_events(snaps_16, ent.device)
        k_unif = ent.new_full((4, 16), 1.0 / 16.0)
        pairs_3 = torch.tensor([[0, 0], [1, 0], [2, 0]], dtype=torch.long)
        same_long = (
            torch.tensor([0, 1], dtype=torch.long),
            torch.tensor([3, 3], dtype=torch.long),
            torch.tensor([2.0, 2.0]),
            torch.tensor([17.0, 240.0]),
        )
        ctx_l, act_l = comp._contexts(ent, rel, k_unif, ev_16, pairs_3, causal_prefix=(same_long, None, None, None))
        far_norm = comp.far_lag_emb.norm().item()
        self.assertGreater(act_l[0].norm().item(), 0.25 * far_norm)
        self.assertGreater(act_l[1].norm().item(), 0.25 * far_norm)
        torch.testing.assert_close(act_l[2], torch.zeros_like(act_l[2]), atol=0, rtol=0)
        self.assertFalse(torch.allclose(act_l[0], act_l[1]))
        self.assertGreater(ctx_l["sr_persist"][1].norm().item(), 0.0)
        torch.testing.assert_close(ctx_l["sr_persist"][2], torch.zeros_like(ctx_l["sr_persist"][2]), atol=0, rtol=0)

        # 2) Mechanism 2: Discontinuous subjects `0` and `1` are 100% absent from the `L = 2` local window `[t=1, t=2]`,
        # share identical initial point embeddings AND identical historical role `1` at `t=0`, differing ONLY in their `t=0` partner (`4` vs `5`):
        quads = [
            Quadruple(0, 1, 4, 0),
            Quadruple(0, 2, 6, 0),
            Quadruple(1, 1, 5, 0),
            Quadruple(1, 2, 6, 0),
            Quadruple(7, 0, 8, 1),
            Quadruple(7, 0, 9, 2),
            Quadruple(0, 0, 4, 3),
            Quadruple(1, 0, 5, 3),
            Quadruple(0, 2, 6, 3),
        ]
        tkg = TemporalKnowledgeGraph(quadruples=quads, num_nodes=10, num_rels=3, add_inverse=True)
        model = self.ns["Model"](10, 6, 8, L=2, max_global_len=2, dropout=0.0).double().eval()
        with torch.no_grad():
            w_init = model.entity_table.weight.detach().clone()
            w_tie = torch.cat((w_init[:1], w_init[:1], w_init[2:]), dim=0)
            model.load_state_dict({"entity_table.weight": w_tie}, strict=False)
        snaps = [tkg.get_snapshot(1), tkg.get_snapshot(2)]
        q_test = torch.tensor([[0, 0, 4, 3], [1, 0, 5, 3], [0, 2, 6, 3]], dtype=torch.long)
        scores_test, _ = model(snaps, q_test, [1, 2], 3, snaps, [1, 2], _capture_qualitative=True)
        q_subs = model.last_auxiliary["_qual_q_sub_state"]
        # `pairs` sorts as `[(0, 0), (0, 2), (1, 0)]`: all stay strictly on S_d (`norm == sqrt(8)`),
        # under strict `L = 2` local fairness (Rule 2) symmetric `q_subs` does not sneak pre-(t-L) partner snapshots (`q_subs[0] == q_subs[2]`),
        # while Module 3 causal out-of-window Cross ROET differentiates subject `0` (partner `4` at `t=0`) vs subject `1` (partner `5` at `t=0`) AND query relation `0` vs `2`!
        torch.testing.assert_close(q_subs.norm(dim=-1), q_subs.new_full((3,), 8.0 ** 0.5))
        torch.testing.assert_close(q_subs[0], q_subs[1], atol=0, rtol=0)
        torch.testing.assert_close(q_subs[0], q_subs[2], atol=1e-12, rtol=1e-12)
        self.assertFalse(torch.allclose(scores_test[0], scores_test[1]))
        self.assertFalse(torch.allclose(scores_test[0], scores_test[2]))

    def test_evidence_concentration_and_counterfactual_same_masking(self):
        comp = self.ns["InductiveRepresentationComposer"](
            num_rels=4, dim=8, max_history_len=2, num_same_modes=4, counterfactual_same_drop=0.999999
        ).double()
        dec = self.ns["SphericalQueryDecoder"](
            embedding_dim=8, num_same_modes=4, num_inductive_modes=4, dropout=0.0
        ).double()
        snap = snapshot([(0, 0, 2), (0, 1, 3), (4, 1, 3), (4, 0, 5)])
        k_log = self.ent.new_zeros(4, 1)
        r_delta = torch.zeros_like(self.rel)
        pairs = torch.tensor([[0, 0]], dtype=torch.long)

        # 1) Eval mode (`training=False`) is 100% deterministic and retains `Same` poles:
        comp.eval()
        dec.eval()
        out_eval = comp(self.ent, self.rel, k_log, [snap], pairs, relation_delta=r_delta, return_aligned=True)
        same_eval, sm_eval, cross_eval, peer_eval = out_eval[4], out_eval[5], out_eval[6], out_eval[7]
        phi_eval, priors_eval = out_eval[11], out_eval[12]
        psi_eval = comp.last_target_receptivity
        self.assertGreater(same_eval[0].norm().item(), 0.0)
        self.assertGreater(sm_eval[0, 0].norm().item(), 0.0)
        self.assertTrue(torch.isfinite(priors_eval[0, 1]).item())
        # Cold entity `9` stays strictly zero-neutral (`||Psi_9||_2 == 0`), while active entities carry calibrated `kappa_v * Psi_v > 0` and `Phi` stays on `S_d`:
        torch.testing.assert_close(phi_eval.norm(dim=1), self.ent.norm(dim=1))
        self.assertEqual(psi_eval[9].norm().item(), 0.0)
        self.assertGreater(psi_eval[0].norm().item(), 0.0)

        # 2) Train mode (`training=True`) counterfactually masks `Same(s, r)` without touching `Cross`/`Peer` or target labels,
        # routing 100% probability mass (`fam_lw_ind == 0.0`) through the `Inductive` family and keeping all parameters differentiable!
        comp.train()
        dec.train()
        ent_g = self.ent.clone().requires_grad_(True)
        rel_g = self.rel.clone().requires_grad_(True)
        out_cf = comp(ent_g, rel_g, k_log, [snap], pairs, relation_delta=r_delta, return_aligned=True)
        (
            sub_c, rel_c, hist_c, temp_c,
            same_c, sm_c, cross_c, peer_c, peer_ent_c,
            range_c, act_c, phi_c, priors_c, rel_p_c, range_b_c,
        ) = out_cf
        self.assertEqual(same_c[0].norm().item(), 0.0)
        # Counterfactual Same drop masks ONLY direct `Same` target `2`, while keeping `Cross` `{3}` and `Peer` `{5}` poles alive in `sm_c`!
        act_cf = sm_c[0].norm(dim=-1) > 1e-6
        self.assertEqual(int(act_cf.sum().item()), 2)
        for m_i in range(2):
            self.assertLess(F.cosine_similarity(sm_c[0, m_i].unsqueeze(0), ent_g[2].unsqueeze(0)).item(), 0.999999)
        self.assertTrue(torch.isneginf(priors_c[0, 2:]).all().item())
        self.assertGreater(cross_c[0].norm().item(), 0.0)
        self.assertGreater(peer_c[0].norm().item(), 0.0)
        scores_cf = dec(
            sub_c, rel_c, hist_c, ent_g, temporal=temp_c, same=same_c, same_modes=sm_c,
            same_log_priors=priors_c, pole_evidence=comp.last_pole_evidence,
            cross=cross_c, peer=peer_c, peer_ent=peer_ent_c,
            range_aligned=range_c, range_ent_burst=range_b_c, activity=act_c,
            rel_persist=rel_p_c, sr_persist=comp.last_sr_persist,
            role_signatures=phi_c, sub_role_sig=phi_c[pairs[:, 0]],
            target_receptivity=comp.last_target_receptivity,
        )
        torch.testing.assert_close(scores_cf.logsumexp(dim=-1), scores_cf.new_zeros(1), atol=1e-12, rtol=0)
        loss_cf = -scores_cf[0, 5]
        grads_cf = torch.autograd.grad(loss_cf, (ent_g, rel_g, comp.sig_conc_prior.weight, comp.sig_conc_prior.bias))
        for g in grads_cf:
            self.assertTrue(torch.isfinite(g).all().item() and g.norm().item() > 0.0)

    def test_dyadic_cross_revival_and_subject_personalized_inductive_poles(self):
        # 1) Suggestion 1 — Symmetric Dyadic Cross-Revival inside `Same(s, r)`:
        # Make targets 3 and 4 share IDENTICAL embeddings so neither point compatibility nor LSO can distinguish them,
        # and place NO other subject `(p != 0, 0, 3)` on relation 0 (`lso_out == 0` for both 3 and 4!).
        comp = self.ns["InductiveRepresentationComposer"](
            num_rels=4, dim=8, max_history_len=2, num_same_modes=4, num_cross_modes=2, num_peer_modes=2
        ).double().eval()
        raw_e = torch.randn(8, 8, dtype=torch.double)
        raw_e = torch.cat((raw_e[:4], raw_e[3:4], raw_e[5:]), dim=0)
        ent = self.ns["spherical_project"](raw_e)
        rel = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))
        k_unif = ent.new_full((4, 2), 0.5)

        # Out-of-window `Same(0, 0)` has dormant targets 3 and 4 with identical `(count=2, gap=20)`;
        # inside the window ONLY subject 0's own cross-relation interaction `(0, 2, 3)` occurs (plus unrelated `(6, 1, 7)`):
        ev_dyad = history_ops.collect_window_events([snapshot([(6, 1, 7)]), snapshot([(0, 2, 3)])], ent.device)
        ev_idle = history_ops.collect_window_events([snapshot([(6, 1, 7)]), snapshot([(6, 1, 7)])], ent.device)
        pairs_q0 = torch.tensor([[0, 0]], dtype=torch.long)
        same_out = (
            torch.tensor([0, 0], dtype=torch.long),
            torch.tensor([3, 4], dtype=torch.long),
            torch.tensor([2, 2], dtype=torch.long),
            torch.tensor([20, 20], dtype=torch.long),
        )
        c_idle, act_idle = comp._contexts(ent, rel, k_unif, ev_idle, pairs_q0, causal_prefix=(same_out, None, None, None))
        c_dyad, act_dyad = comp._contexts(ent, rel, k_unif, ev_dyad, pairs_q0, causal_prefix=(same_out, None, None, None))
        # Without dyadic trigger, 3 and 4 tie identically; with `(0, 2, 3)`, unified `(S + C + P)` fusion boosts 3 strictly above 4 (top-1 pole == `ent[3]`)!
        torch.testing.assert_close(c_idle["same_modes_log_prior"][0, 0], c_idle["same_modes_log_prior"][0, 1])
        self.assertGreater(c_dyad["same_modes_log_prior"][0, 0].item(), c_dyad["same_modes_log_prior"][0, 1].item())
        self.assertFalse(torch.allclose(c_dyad["pole_evidence"][0, 0], c_dyad["pole_evidence"][0, 1]))

        # Symmetric in-window check: `(0, 0, 3)` and `(0, 0, 4)` at the same lag tie without `(0, 2, 3)`, and `(0, 2, 3)` strictly boosts 3:
        ev_in_tie = history_ops.collect_window_events([snapshot([(0, 0, 3), (0, 0, 4)]), snapshot([(6, 1, 7)])], ent.device)
        ev_in_dy = history_ops.collect_window_events([snapshot([(0, 0, 3), (0, 0, 4)]), snapshot([(0, 2, 3)])], ent.device)
        c_in_tie, _ = comp._contexts(ent, rel, k_unif, ev_in_tie, pairs_q0)
        c_in_dy, _ = comp._contexts(ent, rel, k_unif, ev_in_dy, pairs_q0)
        torch.testing.assert_close(c_in_tie["same_modes_log_prior"][0, 0], c_in_tie["same_modes_log_prior"][0, 1])
        self.assertGreater(c_in_dy["same_modes_log_prior"][0, 0].item(), c_in_dy["same_modes_log_prior"][0, 1].item())

        # 2) Suggestion 2 — Subject-Personalized `(s, r_q, o)` Unified Pole Scoring (`0` extra parameters):
        # Distinct subjects `0` and `1` query the SAME relation `r_q = 0` and share the exact same Cross candidate set `{5, 6, 7}`
        # with identical event masses (`(0, 2, 5..7)` and `(1, 2, 5..7)`). Subject personalization differentiates their unified pole priors,
        # including under `use_same_channel=False` (`C1_without_same`)!
        ent_distinct = self.ns["spherical_project"](torch.randn(8, 8, dtype=torch.double))
        g_shared_cands = snapshot([(0, 2, 5), (0, 2, 6), (0, 2, 7), (1, 2, 5), (1, 2, 6), (1, 2, 7)])
        ev_shared = history_ops.collect_window_events([g_shared_cands], ent_distinct.device)
        k_1 = ent_distinct.new_ones((4, 1))
        pairs_01 = torch.tensor([[0, 0], [1, 0]], dtype=torch.long)
        for use_same in (True, False):
            comp_p = self.ns["InductiveRepresentationComposer"](
                num_rels=4, dim=8, max_history_len=1, num_same_modes=4, num_cross_modes=2, num_peer_modes=2,
                use_same_channel=use_same,
            ).double().eval()
            c_01, _ = comp_p._contexts(ent_distinct, rel, k_1, ev_shared, pairs_01)
            self.assertFalse(torch.allclose(c_01["same_modes_log_prior"][0], c_01["same_modes_log_prior"][1]))

        # 3) Pre-window cumulative frequency continuity (`prewin_triple` + `rolemem`) & out-of-window dyadic revival (`out_dyad`):
        from datasets import Quadruple, TemporalKnowledgeGraph
        # Target 3 occurred across 5 pre-window snapshots (t=0..4) AND once in-window (t=5); Target 4 occurred ONLY once at t=5!
        # With identical embeddings `ent[3] == ent[4]`, pre-window continuity strictly ranks frequent ally 3 above 1-time 4:
        quads_cont = [Quadruple(0, 0, 3, t_i) for t_i in range(5)] + [
            Quadruple(0, 0, 3, 5),
            Quadruple(0, 0, 4, 5),
            Quadruple(6, 1, 7, 6),
        ]
        tkg_c = TemporalKnowledgeGraph(quadruples=quads_cont, num_nodes=8, num_rels=2, add_inverse=False)
        comp_c = self.ns["InductiveRepresentationComposer"](
            num_rels=2, dim=8, max_history_len=2, num_same_modes=4, num_cross_modes=2, num_peer_modes=2
        ).double().eval()
        rel_2 = rel[:2]
        k_log_2 = ent.new_zeros((2, 2))
        win_56 = [tkg_c.get_snapshot(5), tkg_c.get_snapshot(6)]
        out_cont = comp_c(ent, rel_2, k_log_2, win_56, pairs_q0, relation_delta=torch.zeros_like(rel_2), return_aligned=True)
        sm_cont, priors_cont = out_cont[5], out_cont[12]
        self.assertGreater(priors_cont[0, 1].item(), priors_cont[0, 2].item())
        self.assertAlmostEqual(F.cosine_similarity(sm_cont[0, 0].unsqueeze(0), ent[3].unsqueeze(0)).item(), 1.0, places=12)

        # Out-of-window dyadic cross-revival (`out_dyad`): dormant Same(0, 0) targets 3 and 4 at t=0,
        # out-of-window cross `(0, 1, 3)` at t=1 (`< win_first_snap = 2` for window `[t=2, t=3]`):
        quads_ody = [
            Quadruple(0, 0, 3, 0),
            Quadruple(0, 0, 4, 0),
            Quadruple(0, 1, 3, 1),
            Quadruple(6, 1, 7, 2),
            Quadruple(6, 1, 7, 3),
        ]
        tkg_ody = TemporalKnowledgeGraph(quadruples=quads_ody, num_nodes=8, num_rels=2, add_inverse=False)
        win_23 = [tkg_ody.get_snapshot(2), tkg_ody.get_snapshot(3)]
        out_ody = comp_c(ent, rel_2, k_log_2, win_23, pairs_q0, relation_delta=torch.zeros_like(rel_2), return_aligned=True)
        priors_ody = out_ody[12]
        self.assertGreater(priors_ody[0, 1].item(), priors_ody[0, 2].item())

    def test_causal_prefix_search_respects_group_boundaries(self):
        from datasets import Quadruple, TemporalKnowledgeGraph
        quads = [Quadruple(0, 0, 1, 10), Quadruple(0, 0, 1, 10),
                 Quadruple(1, 0, 2, 20), Quadruple(0, 0, 1, 30)]
        graph = TemporalKnowledgeGraph(quadruples=quads, num_nodes=3, num_rels=1, add_inverse=False)
        index = history_ops.CausalStreamIndex(graph)
        ids = torch.tensor([1, 0, 1])
        for limit, counts, last in [(-1, [0, 0, 0], [0, 0, 0]),
                                    (0, [0, 1, 0], [0, 0, 0]),
                                    (1, [1, 1, 1], [1, 0, 1]),
                                    (9, [1, 2, 1], [1, 2, 1])]:
            valid, n, end = index._triple_stats_through(ids, limit)
            self.assertEqual(n.tolist(), counts)
            self.assertEqual(end.tolist(), last)
            self.assertEqual(valid.tolist(), [c > 0 for c in counts])

    def test_strict_out_of_window_role_mem_m3_trajectory_and_reciprocal_hadamard(self):
        from datasets import Quadruple, TemporalKnowledgeGraph

        # 1) (a) Strict out-of-window role memory (`last_sr < win_first_snap`) + factored `_build_role_signatures` exactness:
        # Pair (0, 0) occurs at t=0 AND t=2 (active inside window [t=1, t=2]); pair (1, 1) occurs ONLY at t=0 (strictly dormant);
        # pair (2, 0) occurs at t=0 AND future t=3 (> max_hist_snap=2, so strictly dormant relative to window [t=1, t=2] with zero future leakage!).
        quads_rm = [
            Quadruple(0, 0, 4, 0),
            Quadruple(1, 1, 5, 0),
            Quadruple(2, 0, 6, 0),
            Quadruple(3, 1, 7, 1),
            Quadruple(0, 0, 4, 2),
            Quadruple(2, 0, 6, 3),
        ]
        tkg_rm = TemporalKnowledgeGraph(quadruples=quads_rm, num_nodes=8, num_rels=2, add_inverse=False)
        cidx_rm = history_ops.CausalStreamIndex(tkg_rm)
        rm_out = cidx_rm._build_out_of_window_role_mem(max_hist_snap=2, win_first_snap=1)
        self.assertIsNotNone(rm_out)
        rm_pairs = set(zip(rm_out[0].tolist(), rm_out[1].tolist()))
        self.assertNotIn((0, 0), rm_pairs)
        self.assertIn((1, 1), rm_pairs)
        self.assertIn((2, 0), rm_pairs)

        # Verify factored `_build_role_signatures` matches explicit `[N_rm, d]` `_lag_vector_at_gap` reference + gradients to 1e-12:
        comp = self.ns["InductiveRepresentationComposer"](num_rels=4, dim=8, max_history_len=4).double().eval()
        ent_g = self.ent.clone().requires_grad_(True)
        rel_g = self.rel.clone().requires_grad_(True)
        rm_probe = (
            torch.tensor([1, 2, 1], dtype=torch.long),
            torch.tensor([1, 0, 3], dtype=torch.long),
            torch.tensor([3.0, 1.0, 5.0], dtype=torch.float64),
            torch.tensor([2.0, 6.0, 18.0], dtype=torch.float64),
        )
        empty_i64 = torch.empty(0, dtype=torch.long)
        empty_f64 = torch.empty((0, 1), dtype=torch.float64)
        empty_tau = torch.empty((0, 8), dtype=torch.float64)
        k_probe = ent_g.new_full((4, 4), 0.25)
        phi_f, psi_f = comp._build_role_signatures(
            ent_g, rel_g, empty_i64, empty_i64, empty_i64, empty_f64, empty_tau, empty_f64,
            use_sphere=True, stream_role_mem=rm_probe, kernel=k_probe,
        )
        r_lam = F.softplus(comp.out_decay_rate(comp.event_relation(rel_g)))
        r_gam = torch.sigmoid(comp.out_count_rate(comp.event_relation(rel_g)))
        t_vec_ref = comp._lag_vector_at_gap(rm_probe[1], rm_probe[3], 4, r_lam)
        rm_dec_ref = torch.exp(-r_lam[rm_probe[1]] * torch.log1p(rm_probe[3].unsqueeze(-1) / 4.0))
        rm_mass_ref = (torch.pow(rm_probe[2].unsqueeze(-1), r_gam[rm_probe[1]]) / 4.0) * rm_dec_ref
        log1p_rm_ref = torch.log1p(rm_mass_ref)
        sig_act_ref = torch.tanh(log1p_rm_ref) * F.softplus(comp.sig_role_act_time(t_vec_ref))
        role_sal_ref = F.softplus(rel_g @ comp.sig_role_salience)
        role_poles_ref = comp.role_spectrum_basis.to(rel_g.dtype) + (rel_g @ comp.sig_role_proj)
        w_ref = role_sal_ref[rm_probe[1]] * sig_act_ref
        spec_tot_ref = ent_g.new_zeros(ent_g.shape).index_add(0, rm_probe[0], w_ref * role_poles_ref[rm_probe[1]])
        spec_den_ref = ent_g.new_zeros((len(ent_g), 1)).index_add(0, rm_probe[0], w_ref)
        base_raw_ref = self.ns["spherical_project"](comp.sig_ent_drop(F.gelu(comp.sig_ent_1(ent_g))) @ comp.sig_ent_2)
        for u_act in (1, 2):
            spec_m_u = spec_tot_ref[u_act] / spec_den_ref[u_act]
            fg_u = torch.sigmoid(comp.sig_fuse_gate(torch.cat((base_raw_ref[u_act], spec_m_u), dim=-1)))
            comb_u = (1.0 - fg_u) * base_raw_ref[u_act] + fg_u * spec_m_u
            exp_u = self.ns["spherical_project"](comb_u.unsqueeze(0)).squeeze(0)
            torch.testing.assert_close(phi_f[u_act], exp_u, atol=1e-12, rtol=1e-12)
        grads_rm = torch.autograd.grad(
            (phi_f.square().sum() + psi_f.square().sum()),
            (ent_g, rel_g, comp.lag_emb.weight, comp.far_lag_emb, *comp.sig_role_act_time.parameters(), *comp.rec_act_time.parameters()),
        )
        for g_r in grads_rm:
            self.assertTrue(torch.isfinite(g_r).all().item() and g_r.norm().item() > 0.0)

        # 2) (b) Reciprocal inverse-relation awareness in `_rel_pair_hadamard`:
        with torch.no_grad():
            comp.relation_recip_sender.copy_(torch.eye(8, dtype=torch.double) * 0.75)
        sources_01 = torch.tensor([1, 2], dtype=torch.long)
        had_full = comp._rel_pair_hadamard(self.rel, sources_01)
        had_sp = comp._rel_pair_hadamard(
            self.rel, sources_01, torch.tensor([0, 0], dtype=torch.long), torch.tensor([0, 1], dtype=torch.long)
        )
        torch.testing.assert_close(had_full[0], had_sp, atol=1e-12, rtol=1e-12)
        exp_snd_1 = comp.relation_sender(self.rel[1]) + (self.rel[3] @ comp.relation_recip_sender)
        torch.testing.assert_close(had_full[0, 0], comp.relation_receiver(self.rel[0]).sigmoid() * exp_snd_1, atol=1e-12, rtol=1e-12)

        # 3) (c) Strict `L = 2` local-window fairness in Module 1 (Rule 2 & Rule 8) + Module 3 causal prefix recovery:
        # Discontinuous subjects 0 and 1 share identical initial embeddings, are BOTH absent from `L = 2` local window `[t=3, t=4]`,
        # AND differ ONLY in their out-of-window interactions (`(0, 1, 4)` at `t = 0` vs `(1, 1, 9)` at `t = 1`)!
        quads_m3 = [
            Quadruple(0, 1, 4, 0),
            Quadruple(1, 1, 9, 1),
            Quadruple(0, 0, 5, 2),
            Quadruple(1, 0, 5, 2),
            Quadruple(6, 2, 7, 3),
            Quadruple(6, 2, 8, 4),
            Quadruple(0, 0, 5, 5),
            Quadruple(1, 0, 5, 5),
        ]
        tkg_m3 = TemporalKnowledgeGraph(quadruples=quads_m3, num_nodes=10, num_rels=3, add_inverse=True)
        model_m3 = self.ns["Model"](10, 6, 8, L=2, max_global_len=2, dropout=0.0).double().eval()
        with torch.no_grad():
            w0 = model_m3.entity_table.weight.detach().clone()
            model_m3.load_state_dict({"entity_table.weight": torch.cat((w0[:1], w0[:1], w0[2:]), dim=0)}, strict=False)
        snaps_34 = [tkg_m3.get_snapshot(3), tkg_m3.get_snapshot(4)]
        q_m3 = torch.tensor([[0, 0, 5, 5], [1, 0, 5, 5]], dtype=torch.long)
        sc_m3, _ = model_m3(snaps_34, q_m3, [3, 4], 5, snaps_34, [3, 4], _capture_qualitative=True)
        evo_ent_34 = model_m3.last_auxiliary["_qual_evolved_ent_state"]
        # Strict L = 2 fairness in Module 1: local R-GCN states for dormant 0 and 1 must NOT sneak pre-(t-L) active snapshots!
        torch.testing.assert_close(evo_ent_34[0], evo_ent_34[1], atol=1e-12, rtol=1e-12)
        # Meanwhile Module 3 causal out-of-window Cross ROET transport cleanly differentiates subject 0 (`target 4`) from subject 1 (`target 9`)!
        self.assertFalse(torch.allclose(sc_m3[0], sc_m3[1]))
        roet_grads = torch.autograd.grad(
            sc_m3[0, 4] - sc_m3[1, 9],
            (
                model_m3.inductive_composer.query_subject,
                model_m3.inductive_composer.query_relation,
                model_m3.ent_decoder.uni_pole_ev_energy,
            ),
        )
        for tg in roet_grads:
            self.assertTrue(torch.isfinite(tg).all().item() and tg.norm().item() > 0.0)

    def test_sparse_target_multipole_nll_matches_dense_forward_and_gradients_fp64(self):
        from training.losses import PredictionNLL, TrueAnswerMasker

        with torch.random.fork_rng():
            torch.manual_seed(31415)
            model_sp = self.ns["Model"](14, 6, 8, L=2, max_global_len=3, dropout=0.0).double()
            model_dn = self.ns["Model"](14, 6, 8, L=2, max_global_len=3, dropout=0.0).double()
            model_dn.load_state_dict(model_sp.state_dict(), strict=True)

            g1 = snapshot([(0, 0, 2), (0, 0, 3), (0, 1, 5), (1, 2, 6), (4, 0, 7)])
            g2 = snapshot([(0, 0, 2), (0, 2, 8), (5, 0, 9), (1, 0, 10), (11, 3, 12)])
            # Includes multi-answer pair (0, 0) -> {2, 3, 9} with duplicate quad, single-answer seen pair (1, 0) -> {10},
            # and cold-subject pair (13, 4) -> {7}:
            q_target = torch.tensor(
                [
                    [0, 0, 2, 30],
                    [0, 0, 3, 30],
                    [0, 0, 3, 30],
                    [0, 0, 9, 30],
                    [1, 0, 10, 30],
                    [13, 4, 7, 30],
                ],
                dtype=torch.long,
            )

            for mask_true in (True, False):
                loss_fn = PredictionNLL({"mask_true_answers": mask_true})
                model_sp.zero_grad(set_to_none=True)
                model_dn.zero_grad(set_to_none=True)

                e_sp, r_sp = model_sp(
                    [g1, g2], q_target, [10, 20], 30, [g1, g2], [10, 20],
                    _return_pair_only=True, _sparse_target_mask_true=mask_true, _capture_eta=True,
                )
                self.assertIsNone(e_sp)
                self.assertIn("sparse_per_query_nll", model_sp.last_auxiliary)
                self.assertNotIn("pair_ent_score", model_sp.last_auxiliary)
                loss_sp, parts_sp = loss_fn(e_sp, r_sp, q_target, model_sp.last_auxiliary)
                loss_sp.backward()

                e_dn, r_dn = model_dn(
                    [g1, g2], q_target, [10, 20], 30, [g1, g2], [10, 20],
                    _return_pair_only=True, _capture_eta=True,
                )
                self.assertIsNone(e_dn)
                self.assertIn("pair_ent_score", model_dn.last_auxiliary)
                loss_dn, parts_dn = loss_fn(e_dn, r_dn, q_target, model_dn.last_auxiliary)
                loss_dn.backward()

                torch.testing.assert_close(loss_sp, loss_dn, atol=1e-13, rtol=1e-13)
                torch.testing.assert_close(parts_sp["eval_nll"], parts_dn["eval_nll"], atol=1e-13, rtol=1e-13)
                torch.testing.assert_close(
                    model_sp.last_auxiliary["_eta"], model_dn.last_auxiliary["_eta"], atol=0.0, rtol=0.0
                )
                for (name, p_sp), (_, p_dn) in zip(
                    model_sp.named_parameters(), model_dn.named_parameters(), strict=True
                ):
                    if p_sp.grad is None and p_dn.grad is None:
                        continue
                    self.assertIsNotNone(p_sp.grad, name)
                    self.assertIsNotNone(p_dn.grad, name)
                    torch.testing.assert_close(p_sp.grad, p_dn.grad, atol=1e-12, rtol=1e-12, msg=name)

            # Also test extreme multi-answer saturation fallback (`1 - sum_{a in A_p} P(a | p) <= 1e-11` in FP64):
            dec_sat = self.ns["SphericalQueryDecoder"](
                embedding_dim=8, num_same_modes=4, num_cross_modes=4, num_peer_modes=4, dropout=0.0
            ).double().eval()
            ent_sat = self.ns["spherical_project"](torch.randn(10, 8, dtype=torch.double))
            # Make targets 2 and 3 orthogonal to others and boost pole energy/scale so > 1 - 1e-13 mass sits on {2, 3}:
            with torch.no_grad():
                dec_sat.same_query_scale.bias.fill_(38.0)
                dec_sat.uni_base_ctx.bias.fill_(-45.0)
            sm_sat = torch.zeros(1, 4, 8, dtype=torch.double)
            sm_sat[0, 0] = ent_sat[2]
            sm_sat[0, 1] = ent_sat[3]
            q_sat = torch.tensor([[0, 0, 2, 10], [0, 0, 3, 10]], dtype=torch.long)
            q2p_sat = torch.zeros(2, dtype=torch.long)
            st_meta = TrueAnswerMasker.cached_sparse_target_meta(q_sat, q2p_sat, 1, mask_true_answers=True)

            sub_a = ent_sat[:1].clone().requires_grad_(True)
            rel_a = ent_sat[1:2].clone().requires_grad_(True)
            ent_a = ent_sat.clone().requires_grad_(True)
            sm_a = sm_sat.clone().requires_grad_(True)
            nll_sp_sat = dec_sat(
                sub_a, rel_a, torch.zeros_like(sub_a), ent_a,
                temporal=torch.zeros_like(sub_a), same=ent_sat[2:3], same_modes=sm_a,
                sparse_target_meta=st_meta,
            )
            l_sp_sat = nll_sp_sat.mean()
            g_sp_sat = torch.autograd.grad(l_sp_sat, (sub_a, rel_a, ent_a, sm_a))

            sub_b = ent_sat[:1].clone().requires_grad_(True)
            rel_b = ent_sat[1:2].clone().requires_grad_(True)
            ent_b = ent_sat.clone().requires_grad_(True)
            sm_b = sm_sat.clone().requires_grad_(True)
            sc_dn_sat = dec_sat(
                sub_b, rel_b, torch.zeros_like(sub_b), ent_b,
                temporal=torch.zeros_like(sub_b), same=ent_sat[2:3], same_modes=sm_b,
            )
            l_dn_sat, _ = PredictionNLL({"mask_true_answers": True})(
                None, None, q_sat, {"pair_ent_score": sc_dn_sat, "q_to_pair": q2p_sat}
            )
            g_dn_sat = torch.autograd.grad(l_dn_sat, (sub_b, rel_b, ent_b, sm_b))
            torch.testing.assert_close(l_sp_sat, l_dn_sat, atol=1e-11, rtol=1e-11)
            for ga, gb in zip(g_sp_sat, g_dn_sat, strict=True):
                torch.testing.assert_close(ga, gb, atol=1e-10, rtol=1e-10)

    def test_dyadic_transition_sequence_order_sensitivity_and_octave_lag_gradients(self):
        from datasets import Quadruple, TemporalKnowledgeGraph

        with torch.random.fork_rng():
            torch.manual_seed(2027)
            comp = self.ns["InductiveRepresentationComposer"](
                num_rels=4, dim=8, max_history_len=4, num_same_modes=6, num_cross_modes=4, num_peer_modes=2
            ).double().eval()
            raw_e = torch.randn(8, 8, dtype=torch.double)
            # Tie `ent[3] == ent[4]` identically so point geometry, Phi_o, and Psi_o cannot separate 3 vs 4:
            raw_e = torch.cat((raw_e[:4], raw_e[3:4], raw_e[5:]), dim=0)
            ent = self.ns["spherical_project"](raw_e).requires_grad_(True)
            rel = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double)).requires_grad_(True)
            k_log = torch.zeros((4, 2), dtype=torch.double, requires_grad=True)

            # Out-of-window (`t=0, 1`, window `[t=2, t=3]` with `max_history_len=4` -> test explicit 3-step chronological ordering):
            # Target 3 undergoes `r=1 (t=0) -> r=2 (t=1) -> r=3 (t=3)`, while Target 4 undergoes `r=2 (t=0) -> r=1 (t=1) -> r=3 (t=3)`.
            comp_w2 = self.ns["InductiveRepresentationComposer"](
                num_rels=4, dim=8, max_history_len=2, num_same_modes=6, num_cross_modes=4, num_peer_modes=2
            ).double().eval()
            with torch.no_grad():
                # Zero out `out_decay_rate` (`weight=0, bias=-30`) so `w_decay_cs == 1` identically at `gap=3` and `gap=4`
                # (`u_mass` and `z_sum` become 100% permutation-invariant between `t=0` and `t=1`, isolating pure `h_seq` order sensitivity!):
                comp_w2.out_decay_rate.weight.zero_()
                comp_w2.out_decay_rate.bias.fill_(-30.0)
                comp_w2.out_lag_emb.weight.zero_()

            quads_ord = [
                Quadruple(0, 1, 3, 0),
                Quadruple(0, 2, 4, 0),
                Quadruple(0, 2, 3, 1),
                Quadruple(0, 1, 4, 1),
                Quadruple(5, 0, 6, 2),
                Quadruple(0, 3, 3, 3),
                Quadruple(0, 3, 4, 3),
            ]
            tkg_ord = TemporalKnowledgeGraph(quadruples=quads_ord, num_nodes=8, num_rels=4, add_inverse=False)
            win_23 = [tkg_ord.get_snapshot(2), tkg_ord.get_snapshot(3)]
            pairs_q = torch.tensor([[0, 0]], dtype=torch.long)
            out_ord = comp_w2(
                ent, rel, k_log, win_23, pairs_q, relation_delta=torch.zeros_like(rel), return_aligned=True
            )
            priors_ord = out_ord[12]
            ev_ord = comp_w2.last_pole_evidence
            # Non-commutative 3-step GRU strictly separates `(r1 -> r2 -> r3)` on 3 from `(r2 -> r1 -> r3)` on 4
            # in `ev_ord`, and `SphericalQueryDecoder._score_and_scale_poles` evaluates evidence energy once via `uni_pole_ev_energy`:
            self.assertFalse(torch.allclose(ev_ord[0, 0], ev_ord[0, 1]))
            dec_w2 = self.ns["SphericalQueryDecoder"](
                embedding_dim=8, num_same_modes=6, num_inductive_modes=4, dropout=0.0
            ).double().eval()
            _, pole_w_ord, _ = dec_w2.compose_modes(
                out_ord[0], out_ord[1], out_ord[2], temporal=out_ord[3],
                same=out_ord[4], same_modes=out_ord[5], same_log_priors=priors_ord,
                pole_evidence=ev_ord, cross=out_ord[6], peer=out_ord[7], peer_ent=out_ord[8],
                range_aligned=out_ord[9], range_ent_burst=out_ord[14],
                activity=out_ord[10], rel_persist=out_ord[13], sr_persist=comp_w2.last_sr_persist,
                sub_role_sig=out_ord[11][pairs_q[:, 0]],
            )
            self.assertFalse(torch.allclose(pole_w_ord[0, 0], pole_w_ord[0, 1]))

            # Verify `_out_dyadic_bins` octave quantization and strict non-zero gradients across ALL Direction B parameters:
            bins = comp._out_dyadic_bins(torch.tensor([5, 6, 8, 12, 500], dtype=torch.long), horizon=4)
            self.assertEqual(bins.tolist(), [0, 1, 2, 3, 3])

            quads_g = [
                Quadruple(0, 0, 3, 0),
                Quadruple(0, 1, 4, 0),
                Quadruple(0, 2, 3, 1),
                Quadruple(0, 0, 4, 1),
                Quadruple(0, 1, 3, 2),
                Quadruple(5, 2, 6, 3),
                Quadruple(0, 0, 2, 4),
                Quadruple(0, 2, 4, 5),
            ]
            tkg_g = TemporalKnowledgeGraph(quadruples=quads_g, num_nodes=8, num_rels=4, add_inverse=False)
            win_25 = [tkg_g.get_snapshot(t_i) for t_i in range(2, 6)]
            k_log4 = torch.zeros((4, 4), dtype=torch.double, requires_grad=True)
            out_g = comp(
                ent, rel, k_log4, win_25, pairs_q, relation_delta=torch.zeros_like(rel), return_aligned=True
            )
            loss_g = out_g[12][0, :3].sum() + comp.last_pole_evidence[0, :3].square().sum()
            dir_b_params = (
                comp.out_lag_emb.weight,
                *comp.dyad_step_rel.parameters(),
                comp.dyad_step_inv,
                comp.dyad_step_time,
                *comp.dyad_gru_gate.parameters(),
                *comp.dyad_gru_cand.parameters(),
                *comp.dyad_seq_out.parameters(),
                *comp.dyad_target_rel.parameters(),
                comp.dyad_target_act,
            )
            grads_b = torch.autograd.grad(loss_g, dir_b_params)
            for gb in grads_b:
                self.assertTrue(torch.isfinite(gb).all().item() and gb.norm().item() > 0.0)

    def test_complementary_innovation_survival_routing_and_query_tiled_mixture(self):
        from training import losses

        with torch.random.fork_rng():
            torch.manual_seed(2027)
            dec = self.ns["SphericalQueryDecoder"](
                embedding_dim=8, rank_factor=4, num_same_modes=6, dropout=0.0
            ).double().eval()

            # 1) Phương án 1: Smooth `softmax` + Rényi-2 self-weighted survival routing (`LSE(2*xi) - LSE(xi)`):
            #    - Multiplicity-invariant on uniform noise (`[c]` vs `[c, c, c, c]` yield identical `ind_lw`!)
            #    - Immune to negative tail-drag (`[2.0, -3.0, -3.0, -3.0]` keeps `ind_lw` close to `2.0` instead of averaging down!)
            #    - Keeps 100% of candidate poles alive (`exp(log_alpha) > 0` and non-zero gradient on EVERY pole in `U_q`!)
            l_base = torch.tensor([[1.5], [1.5], [1.5], [1.5]], dtype=torch.double, requires_grad=True)
            pole_e = torch.tensor(
                [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, -3.0, -3.0, -3.0, 3.0, 2.6, -1.0],
                dtype=torch.double, requires_grad=True,
            )
            pole_rows = torch.tensor([0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3], dtype=torch.long)
            ind_lw, pole_lw, log_alpha = dec._route_active_poles(pole_e, pole_rows, l_base)
            # Row 0 (1 pole = 2.0) and Row 1 (4 poles = 2.0) have identical `ind_lw` (`0` `+log M` inflation!):
            torch.testing.assert_close(ind_lw[0], ind_lw[1], atol=1e-12, rtol=1e-12)
            # Row 2 (`[2.0, -3.0, -3.0, -3.0]`) resists negative tail drag (`l_pool > 1.97`, `pi_H > 0.61` vs `1.5` base):
            self.assertLess((ind_lw[2] - ind_lw[0]).abs().item(), 0.02)
            # Every query group sums `alpha` to 1.0 and keeps strictly positive weights & non-zero gradients on all poles:
            alpha_sum = torch.zeros(4, dtype=torch.double).index_add(0, pole_rows, log_alpha.exp())
            torch.testing.assert_close(alpha_sum, torch.ones(4, dtype=torch.double), atol=1e-12, rtol=1e-12)
            self.assertTrue((log_alpha.exp() > 0.0).all().item())
            g_pe, = torch.autograd.grad((ind_lw.sum() + (pole_lw * torch.linspace(0.1, 1.2, 12, dtype=torch.double)).sum()), (pole_e,))
            self.assertTrue(torch.isfinite(g_pe).all().item())
            self.assertTrue((g_pe.abs() > 0.0).all().item())

            # 2) Same-free `ind_history` (`Cross + Peer`) + Phương án 2 (`U_o` entity-shared vMF pole factorization):
            #    Verify dense `same_modes`, 4-tuple `sparse_poles`, and 6-tuple `U_o`-shared `sparse_poles` match
            #    BOTH in forward log-probabilities AND parameter/input gradients to `1e-12` in FP64!
            ent = self.ns["spherical_project"](torch.randn(16, 8, dtype=torch.double))
            rel = self.ns["spherical_project"](torch.randn(4, 8, dtype=torch.double))
            sub = ent[[0, 1]]
            q_rel = rel[[0, 1]]
            ind_h = torch.randn(2, 8, dtype=torch.double)
            hist_a = ind_h + 0.5 * ent[[4, 5]]
            hist_b = ind_h + 3.0 * ent[[6, 7]]
            temp = torch.randn(2, 8, dtype=torch.double)
            same_v = ent[[4, 5]]
            base_a, ctx_a = dec._non_same_base(sub, q_rel, hist_a, temporal=temp, same=same_v)
            ind_base_a, _ = dec._non_same_base(sub, q_rel, ind_h, temporal=temp, same=same_v)
            ind_base_b, _ = dec._non_same_base(sub, q_rel, ind_h, temporal=temp, same=same_v)
            q_ie_a, _ = dec._inductive_ent_query(ind_base_a, sub, q_rel, ind_h, temp, ctx_a, same=same_v)
            q_ie_b, _ = dec._inductive_ent_query(ind_base_b, sub, q_rel, ind_h, temp, ctx_a, same=same_v)
            torch.testing.assert_close(q_ie_a, q_ie_b, atol=1e-12, rtol=1e-12)

            # Include shared entity `4` across both query rows (`[4, 8]` on row 0 and `[4, 5]` on row 1 -> `U_o = 3 < N_s = 4`):
            sp_rows = torch.tensor([0, 0, 1, 1], dtype=torch.long)
            uo_ids = torch.tensor([4, 8, 4, 5], dtype=torch.long)
            u_oids, pole_u_inv = torch.unique(uo_ids, return_inverse=True)
            sp_ev = torch.randn(4, 8, dtype=torch.double)
            sp_pr = torch.tensor([0.7, -0.3, 0.2, 1.1], dtype=torch.double)

            ent_g1 = ent.clone().requires_grad_(True)
            ev_g1 = sp_ev.clone().requires_grad_(True)
            sc_sp6 = dec(
                ent_g1[[0, 1]], q_rel, hist_b, ent_g1, temporal=temp, ind_history=ind_h, same=ent_g1[[4, 5]],
                sparse_poles=(sp_rows, ent_g1[uo_ids], ev_g1, sp_pr, ent_g1[u_oids], pole_u_inv),
            )
            ent_g2 = ent.clone().requires_grad_(True)
            ev_g2 = sp_ev.clone().requires_grad_(True)
            sc_sp4 = dec(
                ent_g2[[0, 1]], q_rel, hist_b, ent_g2, temporal=temp, ind_history=ind_h, same=ent_g2[[4, 5]],
                sparse_poles=(sp_rows, ent_g2[uo_ids], ev_g2, sp_pr),
            )
            ent_g3 = ent.clone().requires_grad_(True)
            ev_g3 = sp_ev.clone().requires_grad_(True)
            sm_dn = torch.zeros(2, 6, 8, dtype=torch.double)
            sm_dn_row0 = torch.cat((ent_g3[4:5], ent_g3[8:9], sm_dn[0, 2:]), dim=0)
            sm_dn_row1 = torch.cat((ent_g3[4:5], ent_g3[5:6], sm_dn[1, 2:]), dim=0)
            sm_dn_g = torch.stack((sm_dn_row0, sm_dn_row1), dim=0)
            ev_dn_g = torch.stack((
                torch.cat((ev_g3[:2], torch.zeros(4, 8, dtype=torch.double)), dim=0),
                torch.cat((ev_g3[2:], torch.zeros(4, 8, dtype=torch.double)), dim=0),
            ), dim=0)
            pr_dn = torch.full((2, 6), -torch.inf, dtype=torch.double)
            pr_dn[0, 0], pr_dn[0, 1], pr_dn[1, 0], pr_dn[1, 1] = sp_pr[0], sp_pr[1], sp_pr[2], sp_pr[3]
            sc_dn = dec(
                ent_g3[[0, 1]], q_rel, hist_b, ent_g3, temporal=temp, ind_history=ind_h, same=ent_g3[[4, 5]],
                same_modes=sm_dn_g, pole_evidence=ev_dn_g, same_log_priors=pr_dn,
            )
            torch.testing.assert_close(sc_sp6, sc_sp4, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(sc_sp6, sc_dn, atol=1e-12, rtol=1e-12)

            probe_go = torch.randn_like(sc_dn)
            p_check = (dec.same_query_scale.weight, dec.pole_ctx_energy.weight, dec.same_value_scale, dec.uni_pole_ev_scale)
            g6 = torch.autograd.grad((sc_sp6 * probe_go).sum(), (ent_g1, ev_g1, *p_check))
            g4 = torch.autograd.grad((sc_sp4 * probe_go).sum(), (ent_g2, ev_g2, *p_check))
            gd = torch.autograd.grad((sc_dn * probe_go).sum(), (ent_g3, ev_g3, *p_check))
            for a, b, c in zip(g6, g4, gd, strict=True):
                torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-11)
                torch.testing.assert_close(a, c, atol=1e-11, rtol=1e-11)

            # 3) Principle B: Query-row tiled `eval_query_tiled_mixture` matches column-sliced `mixture_tiles`
            #    across multi-cut boundaries AND unsorted pole rows to machine precision!
            iq_t = torch.randn(5, 8, dtype=torch.double)
            iw_t = torch.randn(5, dtype=torch.double)
            ir_t = torch.arange(5, dtype=torch.long)
            sq_t = torch.randn(17, 8, dtype=torch.double)
            sw_t = torch.randn(17, dtype=torch.double)
            sr_t = torch.tensor([4, 0, 2, 0, 0, 1, 2, 2, 4, 4, 4, 1, 0, 2, 2, 2, 4], dtype=torch.long)
            bank_i = torch.randn(8, 29, dtype=torch.double)
            bank_s = torch.randn(8, 29, dtype=torch.double)
            out_qt, ni_qt, ns_qt = losses.eval_query_tiled_mixture(
                iq_t, iw_t, ir_t, bank_i, sq_t, sw_t, sr_t, bank_s, 5, 4, torch.float64
            )
            ni_ref = torch.logsumexp(iq_t @ bank_i, dim=1, keepdim=True)
            ns_ref = torch.logsumexp(sq_t @ bank_s, dim=1, keepdim=True)
            ref_parts = [
                tile for _, tile in losses.mixture_tiles(
                    iq_t, iw_t, ir_t, bank_i, ni_ref,
                    sq_t, sw_t, sr_t, bank_s, ns_ref,
                    5, 4 * 29, torch.float64, None,
                )
            ]
            out_ref = torch.cat(ref_parts, dim=1)
            torch.testing.assert_close(ni_qt, ni_ref, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(ns_qt, ns_ref, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(out_qt, out_ref, atol=1e-12, rtol=1e-12)

            # Verify `eval_query_tiled_mixture` contains ZERO `.item()`, `.tolist()`, `.cpu()`, or `.numpy()` host syncs:
            import ast, inspect
            tree_qtm = ast.parse(inspect.getsource(losses.eval_query_tiled_mixture))
            forbidden_syncs = [
                n.func.attr
                for n in ast.walk(tree_qtm)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in ("item", "tolist", "cpu", "numpy")
            ]
            self.assertEqual(forbidden_syncs, [])



