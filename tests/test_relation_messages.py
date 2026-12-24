"""Numerical contracts for the three historical embeddings and prediction-only decoder."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import history_ops
from losses import PredictionNLL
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
        old = self.contexts()["same"]
        self.snap.edge_index[1, 0] = 8
        self.assertFalse(torch.allclose(old, self.contexts()["same"]))
        self.snap.edge_index[1, 0] = 1
        torch.testing.assert_close(old, self.contexts()["same"])
        with torch.inference_mode():
            torch.testing.assert_close(old, self.contexts()["same"])

    def test_same_persistence_counts_each_snapshot_once(self):
        m = self.comp
        later = snapshot([(0, 0, 1)])
        k = self.ent.new_tensor([[.3, .7]]).expand(4, 2)
        c = self.contexts([self.snap, later], k)
        a = m.lag_emb.weight[:2]
        x = F.gelu(m.event_object(self.ent[1]) + m.event_relation(self.rel[0]) + a)
        expected = self.ent[1] * (m.content(.6 * x[1] + .7 * x[0]) + m.persistence(a.sum(0))).sigmoid()
        torch.testing.assert_close(c["same"][0], expected)
        self.assertFalse(c["same"][1:].any())
        self.assertFalse(c["cross"][0].any())

    def test_out_of_phase_cross_and_same_use_source_kernel(self):
        m = self.comp
        past = snapshot([(0, 2, 4)])
        now = snapshot([(1, 0, 3)])
        k = self.ent.new_tensor([[0, 1], [.5, .5], [1, 0], [.5, .5]])
        c = self.contexts([past, now], k)
        lag = m.lag_emb.weight[1]
        x = F.gelu(m.event_object(self.ent[4]) + m.event_relation(self.rel[2]) + lag)
        msg = m.relation_message(m.relation_sender(self.rel[2])
                                 * m.relation_receiver(self.rel[0]).sigmoid())
        torch.testing.assert_close(c["cross"][0], msg * x)
        torch.testing.assert_close(c["same"][1], (m.content(x) + m.persistence(lag)).sigmoid() * self.ent[4])
        self.assertFalse(c["same"][0].any() or c["cross"][1].any() or c["peer"].any())

    def test_repeated_triples_retain_lag_and_multiplicity(self):
        single = snapshot([(0, 0, 1)])
        twice = snapshot([(0, 0, 1), (0, 0, 1)])
        k = self.kernel.expand(-1, 2) / 2
        previous = self.contexts([single, snapshot([])], k)["same"]
        current = self.contexts([snapshot([]), single], k)["same"]
        repeated = self.contexts([single, single], k)["same"]
        duplicate = self.contexts([twice, snapshot([])], k)["same"]
        for alternative in (previous, current, duplicate):
            self.assertFalse(torch.allclose(repeated[0], alternative[0]))

    def test_peer_matches_explicit_paths_and_gradients(self):
        # Each tuple is a unique (s, j, a). Include another relation sharing an anchor.
        triples = [(0, 0, 1), (0, 0, 2), (1, 0, 1), (1, 0, 3), (2, 0, 1),
                   (2, 0, 3), (2, 0, 4), (2, 1, 1), (3, 1, 4)]
        x = torch.randn(len(triples), 8, dtype=torch.double, requires_grad=True)
        pairs, sr = torch.unique(torch.tensor(triples)[:, :2], dim=0, return_inverse=True)
        ro, inv = torch.unique(torch.tensor(triples)[:, 1:], dim=0, return_inverse=True)
        result = self.comp._peer_history(x, sr, inv, len(pairs), len(ro))
        ref = []
        for s, j in pairs.tolist():
            paths = [self.comp.peer_receiver(x[i]).sigmoid() * self.comp.peer_sender(x[k]).sigmoid() * x[l]
                     for i, (u, r, a) in enumerate(triples) if (u, r) == (s, j)
                     for k, (p, t, b) in enumerate(triples) if p != s and (t, b) == (j, a)
                     for l, (q, h, c) in enumerate(triples) if (q, h) == (p, j) and c != a]
            ref.append(sum(paths, torch.zeros_like(x[0])))
        expected = torch.stack(ref)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(torch.autograd.grad(result.square().sum(), x),
                                   torch.autograd.grad(expected.square().sum(), x))

    def test_cold_subjects_and_absent_history(self):
        self.snap.seen_entities_through = torch.zeros(10, dtype=torch.bool)
        qs, qr, history = self.comp(self.ent, self.rel, self.kernel.log(), [self.snap], self.pairs)
        base = self.ent[self.pairs[:, 0]]
        torch.testing.assert_close(qr, self.rel[self.pairs[:, 1]], atol=0, rtol=0)
        torch.testing.assert_close(qs, base, atol=0, rtol=0)
        self.assertFalse(history[3:].any())
        self.assertTrue(history[:3].norm(dim=1).gt(0).all())
        _, _, empty = self.comp(self.ent, self.rel, self.kernel[:, :0], [], self.pairs)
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
        h, r, history = self.comp(ent, dyn, kernel, [self.snap], self.pairs, object_step=step)
        decoder = self.ns["ConvTransE"](8).double().eval()
        loss = -decoder(h, r, history, ent)[:, 4].mean()
        gradients = torch.autograd.grad(loss, (ent, rel, kernel, *self.comp.parameters()))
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
                    total += kernel[r, t] * ratk.object_memory_gate(event).sigmoid() * y
            v = self.ns["tangent_project"](pole, total)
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
        q = torch.tensor([[0, 0, 1, 2], [0, 0, 2, 2], [0, 0, 2, 2], [5, 2, 4, 2]])
        with patch.object(model.ent_decoder, "forward", wraps=model.ent_decoder.forward) as decode:
            full, _ = model([self.snap], q, [1], 2)
            decode.assert_called_once()
            subject, relation, history, entities = decode.call_args.args
            torch.testing.assert_close(subject, entities[[0, 5]])
        self.assertEqual(len(subject), 2)
        emb = model.ent_decoder.conv_pipeline(torch.stack((subject, relation, history), 1), 2)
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
        weights = (model.ent_decoder.fc.weight, model.inductive_composer.same.value.weight,
                   model.fusion.motion_gate.weight, model.ratk.temporal_proj[0].weight)
        torch.testing.assert_close(torch.autograd.grad(loss, weights), torch.autograd.grad(expected, weights))
