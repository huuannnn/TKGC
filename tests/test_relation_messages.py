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
        old = self.contexts()["role"]
        self.snap.edge_index[0, 4] = 8
        self.assertFalse(torch.allclose(old, self.contexts()["role"]))
        self.snap.edge_index[0, 4] = 1
        torch.testing.assert_close(old, self.contexts()["role"])
        with torch.inference_mode():
            torch.testing.assert_close(old, self.contexts()["role"])

    def test_directed_messages_joint_endpoints_and_distinct_roles(self):
        m = self.comp
        c = self.contexts()
        for row, r in enumerate([0, 2]):
            terms = []
            for k, j in enumerate(self.snap.edge_attr):
                u, v = self.snap.edge_index[:, k]
                z = m.event_relation(self.rel[j]) + m.lag_emb.weight[0]
                x = F.gelu(m.event_subject(self.ent[u]) + z)
                y = F.gelu(m.event_object(self.ent[v]) + z)
                msg = m.relation_message(m.relation_sender(self.rel[j])
                                         * m.relation_receiver(self.rel[r]).sigmoid())
                terms.append(msg * x * y)
            torch.testing.assert_close(c["role"][row], sum(terms))
        self.assertFalse(c["role"][2].any())
        self.assertFalse(torch.allclose(c["local"][0], c["local"][1]))

    def test_out_of_phase_cross_and_same_use_source_kernel(self):
        m = self.comp
        past = snapshot([(0, 2, 4)])
        now = snapshot([(1, 0, 3)])
        k = self.ent.new_tensor([[0, 1], [.5, .5], [1, 0], [.5, .5]])
        c = self.contexts([past, now], k)
        z = m.event_relation(self.rel[2]) + m.lag_emb.weight[1]
        x = F.gelu(F.gelu(m.event_object(self.ent[4]) + z))
        for i, r in enumerate([0, 2]):
            msg = m.relation_message(m.relation_sender(self.rel[2])
                                     * m.relation_receiver(self.rel[r]).sigmoid())
            torch.testing.assert_close(c["local"][i], msg * x)
        self.assertFalse(c["peer"].any())

    def test_repeated_triples_retain_lag_and_multiplicity(self):
        single = snapshot([(0, 0, 1)])
        twice = snapshot([(0, 0, 1), (0, 0, 1)])
        k = self.kernel.expand(-1, 2) / 2
        previous = self.contexts([single, snapshot([])], k)["local"]
        current = self.contexts([snapshot([]), single], k)["local"]
        repeated = self.contexts([single, single], k)["local"]
        duplicate = self.contexts([twice, snapshot([])], k)["local"]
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
            paths = [x[i] * x[k] * x[l] for i, (u, r, a) in enumerate(triples) if (u, r) == (s, j)
                     for k, (p, t, b) in enumerate(triples) if p != s and (t, b) == (j, a)
                     for l, (q, h, c) in enumerate(triples) if (q, h) == (p, j) and c != a]
            ref.append(sum(paths, torch.zeros_like(x[0])))
        expected = torch.stack(ref)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(torch.autograd.grad(result.square().sum(), x),
                                   torch.autograd.grad(expected.square().sum(), x))

    def test_cold_subjects_and_absent_history(self):
        self.snap.seen_entities_through = torch.zeros(10, dtype=torch.bool)
        qs, qr = self.comp(self.ent, self.rel, self.kernel.log(), [self.snap], self.pairs)
        base = self.ent[self.pairs[:, 0]]
        torch.testing.assert_close(qr, self.rel[self.pairs[:, 1]], atol=0, rtol=0)
        torch.testing.assert_close(qs.norm(dim=1), base.norm(dim=1))
        self.assertTrue(((qs * base).sum(-1) > 0).all())
        self.assertFalse(torch.allclose(qs[3], qs[4]))
        torch.testing.assert_close(qs[-1], base[-1], atol=0, rtol=0)
        empty, _ = self.comp(self.ent, self.rel, self.kernel[:, :0], [], self.pairs)
        torch.testing.assert_close(empty, base, atol=0, rtol=0)

    def test_all_three_contexts_receive_prediction_gradients(self):
        ent, rel = self.ent.requires_grad_(), self.rel.requires_grad_()
        kernel = self.kernel.log().requires_grad_()
        h, r = self.comp(ent, rel, kernel, [self.snap], self.pairs)
        decoder = self.ns["ConvTransE"](8).double().eval()
        loss = -decoder(h, r, ent)[:, 4].mean()
        gradients = torch.autograd.grad(loss, (ent, rel, kernel, *self.comp.parameters()))
        for grad in gradients:
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_single_decoder_and_filtered_loss_match_dense_reference(self):
        cfg = dict(self.ns["model_config"], embedding_dim=8)
        model = self.ns["Model"].from_config(cfg, dict(history_len=1, max_global_len=2), 10, 4).eval()
        q = torch.tensor([[0, 0, 1, 2], [0, 0, 2, 2], [0, 0, 2, 2], [5, 2, 4, 2]])
        with patch.object(model.ent_decoder, "forward", wraps=model.ent_decoder.forward) as decode:
            full, _ = model([self.snap], q, [1], 2)
            decode.assert_called_once()
            subject, relation, entities = decode.call_args.args
        self.assertEqual(len(subject), 2)
        emb = model.ent_decoder.conv_pipeline(torch.stack((subject, relation), 1), 2)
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
        weights = (model.ent_decoder.fc.weight, model.inductive_composer.local.value.weight)
        torch.testing.assert_close(torch.autograd.grad(loss, weights), torch.autograd.grad(expected, weights))
