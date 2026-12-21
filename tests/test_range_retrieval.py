"""Run from TKGC with python3 -m unittest discover -s tests."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch

from dataset import TKGDataset
from history_ops import RangeScores
from losses import TKGLossComposer
from trainer import Trainer


def notebook_model():
    """Load actual classes without running training, plotting or notebook reloads."""
    cells = json.loads((Path(__file__).resolve().parents[1] / 'main.ipynb').read_text())['cells']
    namespace = {}
    exec("""
import math, weakref, bisect
from collections import OrderedDict
from typing import Any, Optional
import torch
from torch import nn
import torch.nn.functional as F
import history_ops, losses
from history_ops import WindowDiffusionIndex, expand_ranges, group_sort_perm_desc
from losses import TrueAnswerMasker
""", namespace)
    for cell in cells:
        src = ''.join(cell['source'])
        if src.startswith(('class BaseRelationEmbedding', 'def _as_dtype', 'class GlobalRelationDynamics',
                           'class InductiveRepresentationComposer', 'class _ChunkedFlatLogSumExp',
                           'class Model(', 'model_config =')):
            exec(src, namespace)
    return namespace


class RangeTests(unittest.TestCase):
    def setUp(self):
        self.role = dict(u_rel=torch.tensor([0, 0, 0, 1]), u_dst=torch.tensor([1, 2, 3, 4]),
                         avail_rel_mask=torch.tensor([True, True, False]))
        self.query = torch.tensor([[0.], [5.], [-5.], [1.], [1.]], requires_grad=True)
        self.keys = torch.tensor([[-1.], [1.], [0.], [0.]], requires_grad=True)
        self.mass = torch.tensor([100., 1., 2., 1.], requires_grad=True)
        # Mixed relation order, absent relation, self, repeated historical edges.
        pairs = torch.tensor([[4, 1], [0, 0], [5, 0], [1, 2], [1, 0]])
        local = dict(row_s=torch.tensor([4, 4]), dst_s=torch.tensor([2, 2]))
        self.strength = torch.ones(5, requires_grad=True)
        self.scores = RangeScores(pairs, self.role, 6, self.query, self.keys,
                                  self.strength, self.mass, local)

    def test_selection_precedes_truncation(self):
        rows, indices, weights, tail = self.scores.select(1, 0.05)
        self.assertEqual(dict(zip(rows.tolist(), self.role['u_dst'][indices].tolist())), {1:2, 2:1, 4:3})
        self.assertTrue(tail[[0, 3]].isnan().all())
        torch.testing.assert_close(weights, torch.ones_like(weights))
        expected = (self.keys[:, 0][:3] * 5 + self.mass[:3].log()).softmax(0)
        torch.testing.assert_close(tail[1], 1 - expected[1])
        rows, indices, weights, _ = self.scores.select(3, 0.)
        ordered = torch.zeros(3).scatter(0, indices[rows == 1], weights[rows == 1])
        torch.testing.assert_close(ordered, expected)
        self.assertTrue(weights.requires_grad)

    def test_filtered_loss_before_cut_and_missing_targets(self):
        # Object 3 is outside top-1, 2 is another true answer (repeat outside K),
        # 5 is absent from support, and subject 4 has no eligible candidate.
        q, o = torch.tensor([1, 1, 1, 0]), torch.tensor([3, 2, 5, 4])
        novel = torch.tensor([True, False, True, True])
        loss, count = TKGLossComposer._range_nll(self.scores, q, o, novel)
        self.assertEqual(count, 1)
        expected = math.log1p(100 * math.exp(-5) / 2) / q.numel()
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        self.assertEqual(self.keys.grad[1].item(), 0)
        for tensor in (self.query, self.keys, self.strength, self.mass):
            self.assertTrue(tensor.grad.isfinite().all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)
        empty = torch.zeros_like(novel)
        self.assertEqual(TKGLossComposer._range_nll(self.scores, q, o, empty), (None, 0))

    def test_batch_denominator_scales_value_and_gradients(self):
        # Same two eligible answers sharing one pair. Add a repeat in another
        # pair and an unsupported novel answer, leaving the filtered logits intact.
        q = torch.tensor([1, 1, 2, 3])
        o = torch.tensor([2, 3, 1, 5])
        novel = torch.tensor([True, True, False, True])
        short, n_short = TKGLossComposer._range_nll(self.scores, q[:2], o[:2], novel[:2])
        full, n_full = TKGLossComposer._range_nll(self.scores, q, o, novel)
        self.assertEqual((n_short, n_full), (2, 2))
        torch.testing.assert_close(full, short / 2)
        params = (self.query, self.keys, self.strength, self.mass)
        grad_short = torch.autograd.grad(short, params, retain_graph=True)
        grad_full = torch.autograd.grad(full, params)
        for a, b in zip(grad_short, grad_full):
            torch.testing.assert_close(b, a / 2)

    def test_no_negatives(self):
        loss, count = TKGLossComposer._range_nll(
            self.scores, torch.tensor([4]), torch.tensor([3]), torch.tensor([True]))
        self.assertEqual(count, 1)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(self.query.grad.isfinite().all())

    def test_range_uses_signed_log_mass_and_preserves_prior_only_ablation(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](num_rels=2, dim=8).eval()
            # Equal keys isolate the signed mass coefficient.
            head = comp.kernel_potential[-1]
            with torch.no_grad():
                head.weight[3].zero_()
            role = dict(u_rel=torch.zeros(3, dtype=torch.long), u_dst=torch.tensor([1, 2, 3]),
                        avail_rel_mask=torch.tensor([True, False]), rd_inv=torch.arange(3),
                        rd_lag=torch.zeros(3, dtype=torch.long), n_u=3)
            empty = torch.empty(0, dtype=torch.long)
            local = dict(row_s=empty, dst_s=empty)
            ent = torch.ones(4, 8)
            args = (torch.tensor([[0, 0]]), role, local, torch.tensor([1., 0.5, 0.]),
                    role['rd_lag'], ent, ent[:2], ent[:2], ent[:1], ent[:1])
            for value in (-2., 0., 2.):
                with torch.no_grad():
                    head.bias[3] = value
                scores = comp._range_scores(*args)
                gap = scores.logits[0] - scores.logits[1]
                torch.testing.assert_close(gap, torch.tensor(value * math.log(2)))
                self.assertTrue(torch.isneginf(scores.logits[2]))
                grad, = torch.autograd.grad(gap, head.bias)
                torch.testing.assert_close(grad[3], torch.tensor(math.log(2)))
            comp.use_exponential_tilting = False
            prior = comp._range_scores(*args)
            torch.testing.assert_close(prior.logits.exp(), args[3])

    @torch.no_grad()
    def test_binary_incidence_ignores_role_multiplicity(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            dyn = ns['GlobalRelationDynamics'](raw_num_rels=3, dim=8).eval()
            # Relation 0 shares one head each with 1 and 2, even if head 0
            # has multiple tails and a duplicate edge under relation 1.
            snap = SimpleNamespace(edge_index=torch.tensor([[0, 1, 0, 0, 0, 1], [2, 3, 4, 5, 5, 6]]),
                                   edge_attr=torch.tensor([0, 0, 1, 1, 1, 2]))
            counts, adjacency, _, _, distinct = dyn._snapshot_graph(snap, torch.device('cpu'), torch.float32)
            torch.testing.assert_close(adjacency[0, 0], torch.tensor([0., 0.5, 0.5]))
            self.assertEqual(counts.tolist(), [2, 3, 1])
            self.assertEqual(distinct.tolist(), [2, 2, 1])

    @torch.no_grad()
    def test_facet_logits_add_log_weight_within_channel(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, use_peer_bridge=False, use_range_basis=False,
                use_cross_channel=False, uncompressed_facets=True,
            ).eval()
            comp.kernel_potential[-1].weight.zero_()
            history = [SimpleNamespace(edge_index=torch.tensor([[0], [dst]]),
                                       edge_attr=torch.tensor([0])) for dst in (1, 2)]
            ent = ns['spherical_project'](torch.randn(3, 8))
            rel = ns['spherical_project'](torch.randn(2, 8))
            log_kernel = torch.tensor([[0.1, 0.9], [0.5, 0.5]]).log()
            _, _, bundle, _ = comp(ent, rel, rel, log_kernel, history, history, torch.tensor([[0, 0]]))
            self.assertEqual(sorted(bundle['facet_ent_id'][0].tolist()), [1, 2])
            # Equal potentials preserve the 1:9 ratio of the two historical weights.
            probs = bundle['facet_log_alpha'][0].exp()
            expected = log_kernel[0, bundle['facet_ent_id'][0] - 1].exp()
            torch.testing.assert_close(probs, bundle['tier_weights'][0, 1] * expected)

    @torch.no_grad()
    def test_concentration_uses_native_base_eta(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, use_peer_bridge=False, use_range_basis=False,
                use_cross_channel=False,
            ).eval()
            decoder = ns['ConvTransE'](num_entities=3, embedding_dim=8).eval()
            snapshot = SimpleNamespace(edge_index=torch.tensor([[0], [1]]),
                                       edge_attr=torch.tensor([0]))
            ent = ns['spherical_project'](torch.randn(3, 8))
            rel = ns['spherical_project'](torch.randn(2, 8))
            inputs = []
            hook = comp.conc_head.register_forward_pre_hook(
                lambda module, args: inputs.append(args[0]))
            try:
                _, _, bundle, _ = comp(
                    ent, rel, rel, torch.zeros(2, 1), [snapshot], [snapshot],
                    torch.tensor([[0, 0], [2, 0]]), decoder.encode_pair_representations,
                )
            finally:
                hook.remove()
            # Only pair 0 is active, with one Same message at lag zero.
            self.assertEqual(bundle['active_pairs'].tolist(), [0])
            eta = bundle['precomputed_eta_comp'][0]
            alpha = bundle['tier_weights'][0]
            base = eta + comp.scale_emb.weight[4]
            same = comp.lag_emb.weight[0] + comp.scale_emb.weight[0]
            torch.testing.assert_close(inputs[0][0, -8:], alpha[0] * base + alpha[1] * same)

    @torch.no_grad()
    def test_range_keeps_base_eta_while_peer_and_gate_use_projection(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, use_repeat_orthogonal_tilting=True,
                use_repeat_orthogonal_gate_input=True,
            ).eval()
            snapshot = SimpleNamespace(edge_index=torch.tensor([[0, 2], [1, 3]]),
                                       edge_attr=torch.tensor([0, 0]))
            ent = torch.eye(4, 8) * math.sqrt(8)
            rel = ent[:2]
            # Pair (0, 0) previously reached entity 1. Projection removes only its axis.
            eta = torch.tensor([[1., 2., 0., 0., 0., 0., 0., 0.]])
            projected = torch.tensor([[1., 0., 0., 0., 0., 0., 0., 0.]])
            with patch.object(comp, '_range_scores', wraps=comp._range_scores) as score, \
                 patch.object(comp, '_compose_facets', wraps=comp._compose_facets) as compose:
                comp(ent, rel, rel, torch.zeros(2, 1), [snapshot], [snapshot],
                     torch.tensor([[0, 0]]), lambda sub, relation: eta)
            torch.testing.assert_close(score.call_args.args[-1], eta)
            torch.testing.assert_close(compose.call_args.kwargs['eta_perp'], projected)
            torch.testing.assert_close(compose.call_args.kwargs['eta_tilt'], projected / math.sqrt(2))

    def test_range_facets_add_potential_to_log_retrieval_and_keep_posterior_gradient(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, use_peer_bridge=False, role_facets=2,
                kernel_mass_eps=0., uncompressed_facets=True,
            ).train()
            decoder = ns['ConvTransE'](num_entities=6, embedding_dim=8).eval()
            self.assertEqual(comp.kernel_potential[-1].out_features, 4)
            # Hold the gate and concentrations constant to isolate the path
            # from posterior NLL through Range probabilities to both towers.
            with torch.no_grad():
                for head in (comp.scale_gate, comp.conc_head):
                    head[-1].weight.zero_()
                    head[-1].bias.zero_()
            snap = SimpleNamespace(edge_index=torch.tensor([[4, 4, 4], [1, 2, 3]]),
                                   edge_attr=torch.zeros(3, dtype=torch.long))
            ent = ns['spherical_project'](torch.randn(6, 8))
            rel = ns['spherical_project'](torch.randn(2, 8))
            pairs = torch.tensor([[0, 0], [5, 0]])
            args = (ent, rel, rel, torch.zeros(2, 1), [snap], [snap], pairs,
                    decoder.encode_pair_representations)
            potentials = []
            hook = comp.kernel_potential.register_forward_hook(
                lambda mod, inputs, out: potentials.append(out.detach()))
            try:
                with patch.object(comp, '_compose_facets', wraps=comp._compose_facets) as compose:
                    sub, relation, bundle, diag = comp(*args)
            finally:
                hook.remove()
            group = compose.call_args.args[0]['cand_group']
            scores = diag['range_scores']
            ids = bundle['facet_ent_id']
            self.assertEqual(ids.shape, (2, 2))
            rows = bundle['active_pairs'][:, None].expand_as(ids).flatten()
            found, loc = scores.locate(rows, ids.flatten())
            self.assertEqual(len(found), 4)
            phi = ent.new_full((len(pairs), len(ent)), torch.nan)
            phi[group['u_row'], group['u_dst']] = potentials[0][:, 3]
            selected = scores.logits[loc].reshape_as(ids)
            adjustment = phi[rows, ids.flatten()].reshape_as(ids)
            expected = (selected + adjustment).softmax(1)
            self.assertFalse(torch.allclose(expected, selected.softmax(1)))
            torch.testing.assert_close(bundle['facet_log_alpha'].exp(),
                                       expected * bundle['tier_weights'][:, 4:5])
            log_post, _ = decoder.forward_facets(sub, relation, ent, bundle)
            loss = -log_post[rows[0], ids[0, 0]]
            g, weight_grad = torch.autograd.grad(loss, (scores.logits, comp.kernel_potential[0].weight))
            self.assertEqual(torch.count_nonzero(g).item(), 2)
            self.assertTrue(torch.isfinite(weight_grad).all())
            for block in weight_grad.chunk(2, 1):
                self.assertGreater(block.norm().item(), 0)

    @torch.no_grad()
    def test_overlapping_cross_and_range_add_their_gated_probabilities(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, use_peer_bridge=False, kernel_mass_eps=0.,
                uncompressed_facets=True,
            ).eval()
            comp.kernel_potential[-1].weight[3].zero_()  # Constant Range potential.
            # Entity 1 belongs to both channels. Entity 2 is Range-only.
            snap = SimpleNamespace(edge_index=torch.tensor([[3, 3, 0], [1, 2, 1]]),
                                   edge_attr=torch.tensor([0, 0, 1]))
            ent = ns['spherical_project'](torch.randn(4, 8))
            rel = ns['spherical_project'](torch.randn(2, 8))
            with patch.object(comp, '_compose_facets', wraps=comp._compose_facets) as compose:
                _, _, bundle, _ = comp(ent, rel, rel, torch.zeros(2, 1), [snap], [snap],
                                        torch.tensor([[0, 0]]))
            match = compose.call_args.args[0]
            gate = bundle['tier_weights'][0]
            self.assertGreater(gate[2].item(), 0)
            self.assertGreater(gate[4].item(), 0)
            expected = ent.new_zeros(4)
            expected[match['dst_r']] = gate[4] * match['mass_r']
            expected[1] += gate[2]
            ids = bundle['facet_ent_id'][0]
            self.assertEqual(sorted(ids.tolist()), [1, 2])
            torch.testing.assert_close(bundle['facet_log_alpha'][0].exp(), expected[ids])

    def test_three_channel_checkpoint_pads_range_row_and_optimizer_moments(self):
        ns = notebook_model()
        with tempfile.TemporaryDirectory() as folder, torch.random.fork_rng():
            torch.manual_seed(17)
            logger = SimpleNamespace(get_log_dir=lambda: folder, log=lambda *args: None,
                                     log_checkpoint_loaded=lambda path: None,
                                     log_checkpoint_saved=lambda path: None)
            def build(outputs):
                model = torch.nn.Module()
                model.inductive_composer = ns['InductiveRepresentationComposer'](num_rels=2, dim=8)
                model.inductive_composer.kernel_potential[2] = torch.nn.Linear(8, outputs)
                return Trainer(model, logger, {}, dict(ns['train_config'], device='cpu'), {})

            old, new = build(3), build(4)
            old_head = old.model.inductive_composer.kernel_potential[2]
            new_head = new.model.inductive_composer.kernel_potential[2]
            old_head(torch.randn(2, 8)).square().sum().backward()
            old.optimizer.step()
            old.save_checkpoint('legacy.pt')
            new.load_checkpoint(str(Path(folder) / 'chkpt' / 'legacy.pt'))
            for src, dst in zip(old_head.parameters(), new_head.parameters()):
                torch.testing.assert_close(dst[:3], src)
                self.assertEqual(dst[3].count_nonzero().item(), 0)
                for key in ('exp_avg', 'exp_avg_sq'):
                    moment = new.optimizer.state[dst][key]
                    torch.testing.assert_close(moment[:3], old.optimizer.state[src][key])
                    self.assertEqual(moment[3].count_nonzero().item(), 0)
            new_head(torch.randn(2, 8)).square().sum().backward()
            new.optimizer.step()

    def test_notebook_training_and_target_independence(self):
        ns = notebook_model()
        with tempfile.TemporaryDirectory() as folder, torch.random.fork_rng():
            torch.manual_seed(17)
            path = Path(folder) / 'toy'
            path.mkdir()
            (path / 'stat.txt').write_text('9 2 4\n')
            (path / 'train.txt').write_text(
                '0 0 2 0\n1 0 2 1\n1 0 3 1\n1 0 4 1\n0 1 7 1\n'
                '0 0 2 2\n0 0 3 2\n0 0 3 2\n0 0 8 2\n')
            (path / 'test.txt').write_text('0 0 5 3\n')
            ds = TKGDataset(dataset='toy', data_root=folder, max_global_len=1, history_len=1)
            batch = ds.collate_fn([ds[1]])
            self.assertEqual(batch[1][0].retrieval_novel.tolist(), [False,True,True,True]*2)
            cfg = ns['model_config']
            cfg['inductive_kwargs'].update(max_basis_per_rel=1, role_facets=1)
            model = ns['Model'].from_config(cfg, dict(max_global_len=1, history_len=1, num_times=4),
                                            ds.num_nodes, ds.num_rels)
            messages = []
            logger = SimpleNamespace(get_log_dir=lambda: folder, log=lambda tag, msg: messages.append(msg))
            trainer = Trainer(model, logger, cfg,
                              dict(ns['train_config'], device='cpu'), {})
            model.train()
            _, rel, q = trainer._forward_batch(batch, return_pair_only=True, sparse_loss_targets=True)
            aux = trainer._last_auxiliary
            scores = aux['range_scores']
            self.assertEqual(scores.rd_keys[scores.rd_keys < ds.num_nodes].tolist(), [2,3,4])
            loss, components = trainer.loss_composer(None, rel, q, aux)
            self.assertEqual(components['range_novel_count'].item(), 6)
            self.assertEqual(components['range_supported_count'].item(), 2)
            torch.testing.assert_close(loss.detach(), components['predictive'] + components['range_nll'])
            retrieval, _ = TKGLossComposer._range_nll(scores, aux['q_to_pair'], q[:,2], aux['retrieval_novel'])
            weight = model.inductive_composer.kernel_potential[0].weight
            grad, = torch.autograd.grad(retrieval, weight, retain_graph=True)
            for part in grad.chunk(2, 1):
                self.assertGreater(part.norm().item(), 0.)
            loss.backward()
            self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None))
            try:
                model.eval()
                with torch.no_grad():
                    trainer._forward_batch(batch, return_pair_only=True)
                    original = trainer._last_auxiliary
                    self.assertNotIn('range_scores', original)
                    changed = batch[2][0].clone()
                    changed[:, 2] = (changed[:, 2] + 1) % ds.num_nodes
                    replacement = (*batch[:2], [changed], *batch[3:])
                    trainer._forward_batch(replacement, return_pair_only=True)
                    new = trainer._last_auxiliary
                    for name in ('pair_ent_score', 'comp_pair_ent_score', 'range_selected_pairs'):
                        torch.testing.assert_close(original[name], new[name])
            finally:
                model.train()
            trainer._run_epoch([batch], 'toy', train=True)
            self.assertIn('supported novel 2/6', messages[-1])


class FacetRefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_model()
        cls.composer = cls.ns['InductiveRepresentationComposer']

    def test_exponential_map_and_zero_step_gradient(self):
        rotate = self.composer._rotate_facet
        eta = torch.tensor([[2., 0.], [0., 0.], [0., 3.]], dtype=torch.double, requires_grad=True)
        delta = torch.tensor([[8., math.pi/2], [1., 1.], [0., 0.]], dtype=torch.double, requires_grad=True)
        out = rotate(eta, delta)
        torch.testing.assert_close(out, eta.new_tensor([[0., 2.], [0., 0.], [0., 3.]]))
        out.sum().backward()
        torch.testing.assert_close(delta.grad[2], eta.new_tensor([3., 0.]))
        self.assertTrue(torch.isfinite(eta.grad).all() and torch.isfinite(delta.grad).all())

    def test_rotation_matches_five_vector_mlp(self):
        with torch.random.fork_rng():
            torch.manual_seed(19)
            comp = self.composer(num_rels=2, dim=8).double()
            inputs = [torch.randn(3, 8, dtype=torch.double) for _ in range(4)]
            row = torch.tensor([0, 1, 1, 2, 2])
            evidence, offset = torch.randn(2, 5, 8, dtype=torch.double)
            eta = inputs[-1][row] + offset
            start = comp._refine_facets(*inputs, row, evidence, offset)
            torch.testing.assert_close(start, eta, rtol=0, atol=0)
            with torch.no_grad():
                comp.facet_refiner[-1].weight.copy_(torch.eye(8))
            actual = comp._refine_facets(*inputs, row, evidence, offset)
            delta = comp.facet_refiner(torch.cat([x[row] for x in inputs] + [evidence], -1))
            torch.testing.assert_close(actual, comp._rotate_facet(eta, delta))
            torch.testing.assert_close(actual.norm(dim=-1), eta.norm(dim=-1))
            self.assertFalse(torch.allclose(actual, eta))

    def test_sparse_and_dense_after_learning_include_residuals(self):
        with torch.random.fork_rng():
            torch.manual_seed(19)
            comp = self.composer(num_rels=2, dim=8, use_peer_bridge=False, use_range_basis=False,
                                 use_cross_channel=False, max_facets=2).eval()
            dec = self.ns['ConvTransE'](num_entities=8, embedding_dim=8).eval()
            snap = SimpleNamespace(edge_index=torch.tensor([[0,0,0,0,5], [1,2,3,4,6]]),
                                   edge_attr=torch.zeros(5, dtype=torch.long))
            ent = self.ns['spherical_project'](torch.randn(8,8))
            rel = self.ns['spherical_project'](torch.randn(2,8))
            pairs = torch.tensor([[0,0], [5,0], [7,0]])
            args = (ent, rel, rel, torch.zeros(2,1), [snap], [snap], pairs, dec.encode_pair_representations)
            p, o = torch.arange(3), torch.tensor([3,6,2])
            optim = torch.optim.AdamW(comp.facet_refiner.parameters())
            _, _, before, _ = comp(*args)
            h, r, packed, _ = comp(*args, materialize_padded_facets=False)
            score, _, _ = dec.forward_facets_sparse_targets(h, r, ent, p, o, packed)
            (-score.mean()).backward()
            self.assertGreater(comp.facet_refiner[-1].weight.grad.norm().item(), 0)
            optim.step()
            optim.zero_grad()
            for stratified in (True, False):
                comp.use_channel_stratified_truncation = stratified
                h, r, dense, _ = comp(*args)
                _, _, sparse, _ = comp(*args, materialize_padded_facets=False)
                mask = dense['facet_valid']
                ids = dense['facet_ent_id']
                self.assertTrue((mask & (ids < 0)).any() and (~mask).any())
                self.assertEqual(sparse['facet_eta'].numel(), 0)
                torch.testing.assert_close(dense['facet_eta'][mask], sparse['flat_facet_eta'])
                torch.testing.assert_close(dense['facet_log_alpha'][mask], sparse['flat_facet_log_alpha'])
                if stratified:
                    for key in ('facet_log_alpha', 'facet_ent_id', 'facet_kappa', 'precomputed_eta_comp',
                                'facet_dir', 'tier_weights', 'explicit_kappa'):
                        torch.testing.assert_close(dense[key], before[key])
                    for support in (mask & (ids >= 0), mask & (ids < 0)):
                        self.assertFalse(torch.allclose(dense['facet_eta'][support], before['facet_eta'][support]))
                full, _ = dec.forward_facets(h, r, ent, dense)
                score, _, _ = dec.forward_facets_sparse_targets(h, r, ent, p, o, sparse)
                torch.testing.assert_close(full[p, o], score)
                weights = tuple(comp.facet_refiner.parameters())
                for a,b in zip(torch.autograd.grad(full[p,o].sum(), weights), torch.autograd.grad(score.sum(), weights)):
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
                    self.assertGreater(a.norm().item(), 0)

    def test_load_v19_preserves_decoder_optimizer_and_new_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder, torch.random.fork_rng():
            logger = SimpleNamespace(get_log_dir=lambda: folder, log=lambda *args: None,
                                     log_checkpoint_loaded=lambda path: None, log_checkpoint_saved=lambda path: None)
            def build(old=False):
                model = torch.nn.Module()
                model.inductive_composer = self.composer(num_rels=2, dim=8)
                if old:
                    del model.inductive_composer.facet_refiner
                    model.inductive_composer._version = 1
                model.decoder = torch.nn.Linear(8, 2)
                return Trainer(model, logger, {}, dict(self.ns['train_config'], device='cpu'), {})

            old, new = build(True), build()
            old.model.decoder(torch.randn(2,8)).sum().backward()
            old.optimizer.step()
            old.save_checkpoint('v19.pt')
            refiner = new.model.inductive_composer.facet_refiner
            with torch.no_grad():
                refiner[-1].weight.fill_(1.)
            new.load_checkpoint(str(Path(folder)/'chkpt'/'v19.pt'))
            self.assertEqual(refiner[-1].weight.count_nonzero().item(), 0)
            self.assertTrue(all(p not in new.optimizer.state for p in refiner.parameters()))
            for a,b in zip(old.model.decoder.parameters(), new.model.decoder.parameters()):
                torch.testing.assert_close(a,b)
                for key in ('exp_avg','exp_avg_sq'):
                    torch.testing.assert_close(old.optimizer.state[a][key], new.optimizer.state[b][key])
            refiner(torch.randn(2,40)).sum().backward()
            new.optimizer.step()
            new.save_checkpoint('refined.pt')
            restored = build()
            restored.load_checkpoint(str(Path(folder)/'chkpt'/'refined.pt'))
            torch.testing.assert_close(new.model.state_dict(), restored.model.state_dict())
            torch.testing.assert_close(new.optimizer.state_dict(), restored.optimizer.state_dict())
            broken = new.model.state_dict()
            del broken['inductive_composer.facet_refiner.2.weight']
            with self.assertRaises(RuntimeError):
                restored.model.load_state_dict(broken, strict=True)


if __name__ == '__main__':
    unittest.main()
