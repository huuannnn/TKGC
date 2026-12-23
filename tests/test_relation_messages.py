"""Relation transfer uses native historical topology and differentiable vector messages."""
from types import SimpleNamespace
import unittest
import torch

from test_range_retrieval import notebook_model


class RelationMessageTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng())
        torch.manual_seed(29)
        ns = notebook_model()
        self.comp = ns['InductiveRepresentationComposer'](4, 8).double().eval()
        self.ent = ns['spherical_project'](torch.randn(8, 8, dtype=torch.double))
        self.rel = self.ent[:4]
        self.snap = SimpleNamespace(edge_attr=torch.tensor([0, 0, 1, 2]),
                                    edge_index=torch.tensor([[0, 0, 1, 4], [1, 1, 2, 5]]))

    def topology(self):
        return self.comp.graph_index.get_window(
            [self.snap], 8, 4, 1, 16, self.ent.device, self.ent.dtype,
            kernel=self.ent.new_ones(4, 1), use_basis=False)

    def test_binary_neighbors_and_cache_invalidation(self):
        adj = self.topology()['relation_neighbors']
        expected = torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0],
                                 [0, 0, 1, 0], [0, 0, 0, 0]], dtype=torch.bool)
        torch.testing.assert_close(adj, expected)
        self.snap.edge_index = torch.tensor([[0, 0, 3, 4], [1, 1, 2, 5]])
        changed = self.topology()
        self.assertFalse(changed['relation_neighbors'][0, 1])
        self.assertEqual(changed['events'][0][2].item(), 3)
        self.snap.edge_index[0, 2] = 1
        torch.testing.assert_close(self.topology()['relation_neighbors'], expected)
        with torch.inference_mode():
            self.snap.edge_index = self.snap.edge_index.clone()
            torch.testing.assert_close(self.topology()['relation_neighbors'], expected)

    def test_directed_messages_and_role_sum(self):
        m = self.comp
        topo = self.topology()
        senders, msg, a = m._relation_messages(self.rel, topo['avail_rel_mask_static'])
        self.assertEqual(senders.tolist(), [0, 1, 2])
        self.assertFalse(a[:, 3].any())
        self.assertTrue((a[3, :3] > 0).all())
        x = self.rel
        for layer in (m.relation_sender, m.relation_receiver, m.relation_message, m.relation_readout):
            self.assertIsNotNone(layer.bias)
            self.assertGreater(layer.in_features, 1)
        for i in range(4):
            for j in range(3):
                ref = m.relation_message(m.relation_sender(x[j]) * m.relation_receiver(x[i]).sigmoid())
                torch.testing.assert_close(msg[i, j], ref)
                torch.testing.assert_close(a[i, j], torch.nn.functional.softplus(m.relation_readout(ref)[0]))
        edge_w = self.ent.new_tensor([.2, .3, .7, .9])
        pairs = torch.tensor([[0, 0], [0, 2], [6, 3]])
        local = m.graph_index.match_queries(topo, pairs, 1, 96, 8, 0, 0, 8, 4, self.ent.dtype,
            kernel=x.new_ones(4, 1), relation_strength=a, use_basis=False, use_role=False)
        gs, go, local_hist = m._historical_context(
            self.ent, x, topo, edge_w, senders, msg, pairs, local)
        def squash(v):
            return v / (1 + v.square().mean()).sqrt()
        for role, nodes, layer in zip((gs, go), self.snap.edge_index, (m.event_subject, m.event_object)):
            def event(k, j, receiver):
                z = m.event_relation(x[j]) + m.lag_emb.weight[0]
                payload = torch.nn.functional.gelu(layer(self.ent[nodes[k]]) + z)
                return edge_w[k] * payload * msg[receiver, j]
            ref = sum(event(k, j, 0) for k, j in enumerate([0, 0, 1]))
            torch.testing.assert_close(role[0], squash(ref))
            torch.testing.assert_close(role[1], squash(event(3, 2, 2)))
            self.assertFalse(role[2].any())
        # Local history is independent of global adjacency and includes duplicate events.
        for i, receiver in enumerate([0, 2]):
            torch.testing.assert_close(local_hist[i], squash(event(0, 0, receiver) + event(1, 0, receiver)))
        self.assertFalse(local_hist[2].any())
        empty = m._relation_messages(self.rel, torch.zeros(4, dtype=torch.bool))
        self.assertFalse(empty[2].any())

    def test_native_cross_gradients_and_no_target_dependency(self):
        m = self.comp
        pairs = torch.tensor([[0, 3], [1, 0]])
        args = (self.ent, self.rel, self.ent.new_zeros(4, 1), [self.snap], pairs)
        sub, rel, _, diag = m(*args)
        self.assertTrue((diag['cross_evidence_mass'] > 0).all())
        torch.testing.assert_close(rel, self.rel[pairs[:, 1]], rtol=0, atol=0)
        self.assertIsNone(torch.autograd.grad(sub.sum(), m.relation_readout.weight,
                                              retain_graph=True, allow_unused=True)[0])
        layers = (m.relation_sender, m.relation_receiver, m.relation_message, m.event_object)
        grads = torch.autograd.grad(sub[:, 0].sum() + rel[:, 1].sum(), [l.weight for l in layers])
        for g in grads:
            self.assertTrue(g.isfinite().all() and g.norm() > 0)
        # A different query in the batch cannot change the first query's inputs.
        single = m(*args[:-1], pairs[:1])
        torch.testing.assert_close(single[0][0], sub[0])
        torch.testing.assert_close(single[1][0], rel[0])

    def test_cold_subjects_keep_their_own_origins_and_zero_context_is_identity(self):
        m = self.comp
        pairs = torch.tensor([[6, 0], [7, 0], [7, 3]])
        self.snap.seen_entities_through = torch.zeros(8, dtype=torch.bool)
        query, relation, bundle, _ = m(self.ent, self.rel, self.ent.new_zeros(4, 1),
                                      [self.snap], pairs, lambda s, r: s + r)
        base = self.ent[pairs[:, 0]]
        torch.testing.assert_close(relation, self.rel[pairs[:, 1]], rtol=0, atol=0)
        torch.testing.assert_close(query.norm(dim=1), base.norm(dim=1))
        self.assertTrue(((base * query).sum(dim=1) > 0).all())
        self.assertFalse(torch.allclose(query[0], query[1]))
        eta = bundle['precomputed_eta_comp']
        self.assertFalse(torch.allclose(eta[0], eta[1]))
        torch.testing.assert_close(query[2], base[2], rtol=0, atol=0)
        _, _, empty, _ = m(self.ent, self.rel, self.ent.new_empty(4, 0), [],
                            pairs[2:], lambda s, r: s + r)
        torch.testing.assert_close(eta[2:], empty['precomputed_eta_comp'])

    def test_out_of_phase_cross_uses_the_source_for_selection_and_scoring(self):
        from unittest.mock import patch
        m = self.comp
        older = SimpleNamespace(edge_attr=torch.tensor([2, 2]),
                                edge_index=torch.tensor([[0, 0], [3, 4]]))
        recent = SimpleNamespace(edge_attr=torch.tensor([0]),
                                 edge_index=torch.tensor([[1], [2]]))
        kernel = self.ent.new_tensor([[0, 1], [.5, .5], [1, 0], [.5, .5]])
        pairs = torch.tensor([[0, 0]])
        with patch.object(m, '_compose_facets', wraps=m._compose_facets) as compose:
            _, _, bundle, diag = m(self.ent, self.rel, kernel.log(), [older, recent],
                                   pairs, lambda s, r: s + r)
        match, _, weight, cross_message = compose.call_args.args[:4]
        self.assertEqual(sorted(match['dst_cf'].tolist()), [3, 4])
        _, msg, strength = m._relation_messages(self.rel, torch.tensor([True, False, True, False]))
        torch.testing.assert_close(weight, strength[0, 2].expand(2))
        torch.testing.assert_close(weight, match['mass_cf'])
        torch.testing.assert_close(cross_message, msg[0, 1].expand(2, -1))
        torch.testing.assert_close(diag['cross_evidence_mass'][0], 2 * strength[0, 2])
        self.assertGreater(bundle['tier_weights'][0, 2].item(), 0.)
        grad, = torch.autograd.grad(weight.sum(), m.relation_readout.weight)
        self.assertGreater(grad.norm().item(), 0.)
