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
        self.comp = ns['InductiveRepresentationComposer'](4, 8, dropout=0.).double().eval()
        self.ent = ns['spherical_project'](torch.randn(8, 8, dtype=torch.double))
        self.rel = self.ent[:4]
        self.dyn = self.ent[4:]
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
        senders, msg, a = m._relation_messages(self.rel, self.dyn, topo['avail_rel_mask_static'])
        self.assertEqual(senders.tolist(), [0, 1, 2])
        self.assertFalse(a[:, 3].any())
        self.assertTrue((a[3, :3] > 0).all())
        x = torch.cat((self.rel, self.dyn), dim=1)
        for layer in (m.relation_sender, m.relation_receiver, m.relation_message, m.relation_readout):
            self.assertIsNotNone(layer.bias)
            self.assertGreater(layer.in_features, 1)
        for i in range(4):
            for j in range(3):
                ref = m.relation_message(m.relation_sender(x[j]) * m.relation_receiver(x[i]).sigmoid())
                torch.testing.assert_close(msg[i, j], ref)
                torch.testing.assert_close(a[i, j], torch.nn.functional.softplus(m.relation_readout(ref)[0]))
        edge_w = self.ent.new_tensor([.2, .3, .7, .9])
        sub, obj = m._propagate_roles(senders, msg, topo['relation_neighbors'], self.ent,
                                      topo['events'], edge_w)
        for role, nodes in zip((sub, obj), self.snap.edge_index):
            ref = sum(edge_w[k] * self.ent[nodes[k]] * msg[0, j] for k, j in enumerate([0, 0, 1]))
            torch.testing.assert_close(role[0], ref)
            torch.testing.assert_close(role[2], edge_w[3] * self.ent[nodes[3]] * msg[2, 2])
            self.assertFalse(role[3].any())
        empty = m._relation_messages(self.rel, self.dyn, torch.zeros(4, dtype=torch.bool))
        self.assertFalse(empty[2].any())

    def test_native_cross_gradients_and_no_target_dependency(self):
        m = self.comp
        pairs = torch.tensor([[0, 3], [1, 0]])
        args = (self.ent, self.rel, self.dyn, self.ent.new_zeros(4, 1), [self.snap], pairs)
        sub, rel, _, diag = m(*args)
        self.assertTrue((diag['cross_evidence_mass'] > 0).all())
        layers = (m.relation_sender, m.relation_receiver, m.relation_message, m.relation_readout)
        grads = torch.autograd.grad(sub[:, 0].sum() + rel[:, 1].sum(), [l.weight for l in layers])
        for g in grads:
            self.assertTrue(g.isfinite().all() and g.norm() > 0)
        # A different query in the batch cannot change the first query's inputs.
        single = m(*args[:-1], pairs[:1])
        torch.testing.assert_close(single[0][0], sub[0])
        torch.testing.assert_close(single[1][0], rel[0])
