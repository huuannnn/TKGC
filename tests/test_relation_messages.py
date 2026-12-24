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
        x = F.gelu(m.event_object(dst) + m.event_relation(self.rel[0]))
        timing = torch.stack((expected, .7 * m.lag_emb.weight[0]))
        gate = torch.sigmoid(m.content(x) + m.same_time(timing))
        torch.testing.assert_close(c["same"][0], (dst * gate).sum(0))
        self.assertFalse(c["same"][1:].any())
        self.assertFalse(c["cross"][0].any())

    def test_out_of_phase_cross_and_same_separate_time_from_content(self):
        m = self.comp
        past = snapshot([(0, 2, 4)])
        now = snapshot([(1, 0, 3)])
        k = self.ent.new_tensor([[0, 1], [.5, .5], [1, 0], [.5, .5]])
        c, activity = self.contexts([past, now], k)
        x = F.gelu(m.event_object(self.ent[4]) + m.event_relation(self.rel[2]))
        msg = m.relation_message(m.relation_sender(self.rel[2])
                                 * m.relation_receiver(self.rel[0]).sigmoid())
        torch.testing.assert_close(c["cross"][0], msg * x)
        gate = torch.sigmoid(m.content(x) + m.same_time(m.lag_emb.weight[1]))
        torch.testing.assert_close(c["same"][1], self.ent[4] * gate)
        torch.testing.assert_close(activity[1], m.lag_emb.weight[1])
        self.assertFalse(activity[0].any() or c["same"][0].any() or c["cross"][1].any() or c["peer"].any())

    def test_timing_tracks_slots_not_multiplicity_or_object_identity(self):
        single = snapshot([(0, 0, 1)])
        twice = snapshot([(0, 0, 1), (0, 0, 1)])
        k = self.kernel.expand(-1, 2) / 2
        previous = self.contexts([single, snapshot([])], k)
        current = self.contexts([snapshot([]), single], k)
        repeated = self.contexts([single, single], k)
        duplicate = self.contexts([twice, snapshot([])], k)
        torch.testing.assert_close(previous, duplicate)
        for name in ("cross", "peer"):
            torch.testing.assert_close(previous[0][name], current[0][name])
        # Under uniform 0.5 kernel per slot, appearing in both slots doubles RATK lag mass vs one slot.
        torch.testing.assert_close(repeated[0]["cross"], 2.0 * previous[0]["cross"])
        for other in (current, repeated):
            self.assertFalse(torch.allclose(previous[0]["same"], other[0]["same"]))
            self.assertFalse(torch.allclose(previous[1], other[1]))
        other_objects = self.contexts([snapshot([(0, 0, 3), (0, 0, 4)]), snapshot([])], k)
        torch.testing.assert_close(previous[1], other_objects[1])
        self.assertFalse(torch.allclose(previous[0]["same"], other_objects[0]["same"]))

    def test_zero_temporal_projection_recovers_original_same(self):
        m = self.comp
        with torch.no_grad():
            m.same_time.weight.zero_()
            m.same_time.bias.zero_()
        graphs = [self.snap, snapshot([(0, 0, 1), (0, 0, 4)])]
        dst = self.ent[[1, 4]]
        content = F.gelu(m.event_object(dst) + m.event_relation(self.rel[0]))
        original = (dst * m.content(content).sigmoid()).sum(0)
        k = self.ent.new_tensor([[.3, .7]]).expand(4, 2)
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
        for name in ("cross", "peer"):
            torch.testing.assert_close(c[name], swapped[name])
        self.assertFalse(torch.allclose(c["same"][0], swapped["same"][0]))
        params = (k, m.lag_emb.weight, m.content.weight, m.content.bias,
                  m.same_time.weight, m.same_time.bias)
        for grad in torch.autograd.grad(c["same"][0].square().sum(), params):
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
        pair = m.query_subject(self.ent[pairs[:,0]]) * m.query_relation(self.rel[pairs[:,1]]).tanh()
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
        # Each tuple is a unique (s, j, a) with distinct RATK lag mass. Include another relation sharing an anchor.
        triples = [(0, 0, 1), (0, 0, 2), (1, 0, 1), (1, 0, 3), (2, 0, 1),
                   (2, 0, 3), (2, 0, 4), (2, 1, 1), (3, 1, 4)]
        x = torch.randn(len(triples), 8, dtype=torch.double, requires_grad=True)
        mass = torch.linspace(0.2, 1.0, len(triples), dtype=torch.double).unsqueeze(1).requires_grad_()
        pairs, sr = torch.unique(torch.tensor(triples)[:, :2], dim=0, return_inverse=True)
        ro, inv = torch.unique(torch.tensor(triples)[:, 1:], dim=0, return_inverse=True)
        result = self.comp._peer_history(x, mass, sr, inv, len(pairs), len(ro))
        ref = []
        for s, j in pairs.tolist():
            paths = [(mass[i] * self.comp.peer_receiver(x[i]).sigmoid())
                     * (mass[k] * self.comp.peer_sender(x[k]).sigmoid())
                     * (mass[l] * x[l])
                     for i, (u, r, a) in enumerate(triples) if (u, r) == (s, j)
                     for k, (p, t, b) in enumerate(triples) if p != s and (t, b) == (j, a)
                     for l, (q, h, c) in enumerate(triples) if (q, h) == (p, j) and c != a]
            ref.append(sum(paths, torch.zeros_like(x[0])))
        expected = torch.stack(ref)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(torch.autograd.grad(result.square().sum(), (x, mass)),
                                   torch.autograd.grad(expected.square().sum(), (x, mass)))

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
            gate = (fusion.entity_gate(x) * fusion.motion_gate(moved)).sigmoid()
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
                                                     model.ratk.temporal_proj[0].weight))
        for grad in grads:
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_all_three_contexts_receive_prediction_gradients(self):
        ent, rel = self.ent.requires_grad_(), self.rel.requires_grad_()
        kernel = self.kernel.log().requires_grad_()
        ratk = self.ns["GlobalRelationDynamics"](2, 8).double()
        dyn, aux = ratk(rel, [self.snap], entity_state=ent)
        step = ratk.read_object_memory(aux["object_memory"], self.pairs, rel, dyn, True)
        h, r, history, temporal, same, role_proto = self.comp(
            ent, dyn, kernel, [self.snap], self.pairs,
            relation_delta=aux["relation_delta"], object_step=step, return_aligned=True,
        )
        decoder = self.ns["SphericalQueryDecoder"](8).double().eval()
        loss = -decoder(h, r, history, ent, temporal=temporal, same=same, role_proto=role_proto)[:, 4].mean()
        gradients = torch.autograd.grad(loss, (ent, rel, kernel, *self.comp.parameters(), *decoder.parameters()))
        for grad in gradients:
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_object_memory_matches_direct_other_subject_writes(self):
        ratk = self.ns["GlobalRelationDynamics"](2, 8).double()
        # Duplicates count, explicit mirrors do not. Role 1 has just one sender.
        rows = [[(0, 0, 1), (0, 0, 1), (2, 0, 3), (1, 2, 0)], [(2, 0, 1), (4, 1, 5)]]
        pairs = torch.tensor([[0, 0], [2, 0], [9, 0], [1, 2], [9, 2], [4, 1]])
        dyn, aux = ratk(self.rel, list(map(snapshot, rows)), entity_state=self.ent)
        actual = ratk.read_object_memory(aux["object_memory"], pairs, self.rel, dyn, True)
        kernel = aux["evidence_log_kernel"].exp()
        expected = []
        for s, r in pairs.tolist():
            pole = self.rel[r]
            total = torch.zeros_like(pole)
            mass = 0.0
            count = 0
            for t, edges in enumerate(rows):
                for a, j, b in edges:
                    if j >= 2 or j != r % 2:
                        continue
                    head, tail = (a, b) if r < 2 else (b, a)
                    if head == s:
                        continue
                    x, _ = self.ns["relation_log_map"](pole, self.ent[head])
                    y, _ = self.ns["relation_log_map"](pole, self.ent[tail])
                    event = F.softplus(ratk.subject_proj(x) * ratk.object_proj(y))
                    w = kernel[r, t]
                    total = total + w * ratk.object_memory_gate(event).sigmoid() * y
                    mass = mass + float(w.item())
                    count = count + 1
            mean_other = total / mass if count > 0 else torch.zeros_like(pole)
            v = self.ns["tangent_project"](pole, mean_other)
            expected.append(self.ns["spherical_parallel_transport"](pole, dyn[r], v))
        torch.testing.assert_close(actual, torch.stack(expected))
        torch.testing.assert_close((actual * dyn[pairs[:, 1]]).sum(1), actual.new_zeros(len(pairs)))
        self.assertFalse(actual[-1].any())
        self.assertTrue(actual[2].norm() > 0)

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
        params = (*model.ratk.object_memory_gate.parameters(),
                  *model.inductive_composer.object_query_gate.parameters(), aux["evidence_log_kernel"])
        for grad in torch.autograd.grad(loss, params):
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_single_decoder_and_filtered_loss_match_dense_reference(self):
        cfg = dict(self.ns["model_config"], embedding_dim=8)
        model = self.ns["Model"].from_config(cfg, dict(history_len=1, max_global_len=2), 10, 4).eval()
        self.assertIsInstance(model.ent_decoder, self.ns["SphericalQueryDecoder"])
        q = torch.tensor([[0, 0, 1, 2], [0, 0, 2, 2], [0, 0, 2, 2], [5, 2, 4, 2]])
        with patch.object(model.ent_decoder, "forward", wraps=model.ent_decoder.forward) as decode:
            full, _ = model([self.snap], q, [1], 2)
            decode.assert_called_once()
            subject, relation, history, entities = decode.call_args.args
            torch.testing.assert_close(subject, entities[[0, 5]])
        self.assertEqual(len(subject), 2)
        temporal = decode.call_args.kwargs["temporal"]
        same = decode.call_args.kwargs["same"]
        role_proto = decode.call_args.kwargs["role_proto"]
        self.assertTrue(same[0].norm() > 0)
        self.assertFalse(same[1].any())
        self.assertTrue((role_proto.norm(dim=1) > 0).all())
        emb = model.ent_decoder.compose_query(
            subject, relation, history, temporal=temporal, same=same, role_proto=role_proto
        )
        reference = ((emb @ entities.T) / 8**.5).log_softmax(1)[[0, 0, 0, 1]]
        torch.testing.assert_close(full, reference)
        altered = q.clone()
        altered[:, 2] = 9
        other, _ = model([self.snap], altered, [1], 2)
        torch.testing.assert_close(other, full, atol=0, rtol=0)
        model([self.snap], q, [1], 2, _return_pair_only=True)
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
                   model.ent_decoder.proto_query_scale.weight,
                   model.inductive_composer.same.value.weight, model.inductive_composer.role_proto_gate.weight,
                   model.fusion.motion_gate.weight, model.ratk.temporal_proj[0].weight)
        torch.testing.assert_close(torch.autograd.grad(loss, weights), torch.autograd.grad(expected, weights))

    def test_orthogonal_role_prototype_excludes_own_subject_and_lies_in_same_perp(self):
        m = self.comp
        # Subject 0 has (0,0,1); Subject 2 has (2,0,1) and (2,0,3); Subject 1 has (1,2,5).
        # Query pairs: [0,0], [0,2], [0,3], [6,0], [7,0], [7,3]
        k = self.ent.new_tensor([[.4, .6]]).expand(4, 2)
        later = snapshot([(2, 0, 8)])
        events = history_ops.collect_window_events([self.snap, later], self.ent.device)
        c, _ = m._contexts(self.ent, self.rel, k, events, self.pairs)
        proto = c["role_proto"]
        lags = m.lag_emb.weight[:2].flip(0)
        # For pair [0,0], own subject 0's (0,0,1) is excluded; only subject 2's (2,0,1), (2,0,3), (2,0,8) enter!
        objs_s2 = self.ent[[1, 3, 8]]
        content_s2 = F.gelu(m.event_object(objs_s2) + m.event_relation(self.rel[0]))
        timings_s2 = torch.stack((.4 * lags[0], .4 * lags[0], .6 * lags[1]))
        masses_s2 = self.ent.new_tensor([.4, .4, .6]).unsqueeze(1)
        gates_s2 = torch.sigmoid(m.role_proto_gate(content_s2) + m.role_proto_time(timings_s2))
        expected_p0 = (masses_s2 * (objs_s2 * gates_s2)).sum(0) / masses_s2.sum()
        torch.testing.assert_close(proto[0], expected_p0)
        # For pair [1,2], subject 1 is the ONLY subject on role 2 -> leave-subject-out prototype is exact zero!
        c_own_only, _ = m._contexts(self.ent, self.rel, k, events, torch.tensor([[1, 2], [0, 2]]))
        self.assertFalse(c_own_only["role_proto"][0].any())
        self.assertTrue(c_own_only["role_proto"][1].norm() > 0)
        # Verify exact orthogonality <ortho_proto, same> == 0 when same != 0, and identity when same == 0.
        dec = self.ns["SphericalQueryDecoder"](8).double()
        same_sq = m._radial_squash(c["same"], proto)
        proto_sq = m._radial_squash(proto, proto)
        ortho = dec.orthogonal_to_same(proto_sq, same_sq)
        self.assertAlmostEqual((ortho[0] @ same_sq[0]).item(), 0.0, places=12)
        torch.testing.assert_close(ortho[3], proto_sq[3])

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
        # Subject-independent relation residual transmits R_q^obj cleanly even when subject = 0 (cold/uninformed).
        zero_sub = torch.zeros_like(sub[:1])
        zero_ctx = torch.zeros_like(hist[:1])
        with torch.no_grad():
            dec.u_sub.bias.zero_()
        _, q_rel_a = dec(zero_sub, rel[:1], zero_ctx, ent, temporal=zero_ctx, same=zero_ctx, return_embedding=True)
        _, q_rel_b = dec(zero_sub, rel[1:2], zero_ctx, ent, temporal=zero_ctx, same=zero_ctx, return_embedding=True)
        self.assertFalse(torch.allclose(q_rel_a, q_rel_b))
