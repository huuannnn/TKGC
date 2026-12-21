"""Run from TKGC with python3 -m unittest discover -s tests."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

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
        self.scores = RangeScores(pairs, self.role, 6, self.query, self.keys,
                                  torch.ones(5), self.mass, local)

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
        for tensor in (self.query, self.keys, self.mass):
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
        params = (self.query, self.keys, self.mass)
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


if __name__ == '__main__':
    unittest.main()
