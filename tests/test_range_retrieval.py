"""Run from TKGC with python3 -m unittest discover -s tests."""
import ast
import io
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch

from diagnose_retrieval import (
    _gate_context, _gradient_batch, _range, _subject_history, audit_gradients, report_retrieval, summarize_retrieval,
)
from dataset import TKGDataset
from evaluation import HistoricalRegimeEvaluator, build_filter_answers_from_quads
from history_ops import RangeScores, WindowDiffusionIndex
from losses import TKGLossComposer, TrueAnswerMasker
from trainer import Trainer
from profiling.notebook import notebook_model


def p3_reference(comp, rel, subject):
    """Independent row-wise exponential map for nonzero P3 velocities."""
    layer = comp.history_proj
    wr, _, wh, wz, we, wa, _ = layer.weight.split(comp.dim, dim=1)
    result = []
    for r, h in zip(rel, subject, strict=True):
        p = r
        z = (we @ h) * torch.tanh(wa @ r)
        role = (wh @ h) * torch.tanh(wr @ r)
        u = torch.nn.functional.gelu(wz @ (role + z) + layer.bias)
        v = u - (u @ p) * p / comp.dim
        theta = v.norm() / math.sqrt(comp.dim)
        result.append(theta.cos() * p + (theta.sin() / theta) * v)
    return torch.stack(result)


class FunctionalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_model()

    def test_model_operations_are_out_of_place(self):
        root = Path(__file__).resolve().parents[1]
        cells = json.loads((root / 'main.ipynb').read_text())['cells']
        sources = {f'cell {i}': ''.join(c['source']) for i, c in enumerate(cells) if c['cell_type'] == 'code'}
        for name in ('history_ops.py', 'losses.py', 'trainer.py', 'evaluation.py', 'diagnose_retrieval.py',
                     'dataset.py', 'TKG/tkg.py', 'analysis.py', 'ablation.py'):
            sources[name] = (root / name).read_text()
        for name, source in sources.items():
            for node in ast.walk(ast.parse(source)):
                if name.startswith('cell ') and isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                    # Only named dictionary entries and model caches are assigned directly.
                    key = node.slice
                    named = isinstance(key, ast.Constant) and isinstance(key.value, str)
                    cache = isinstance(node.value, ast.Attribute) and node.value.attr.endswith('_cache')
                    self.assertTrue(named or cache, f'{name}:{node.lineno} indexed write')
                if isinstance(node, ast.AugAssign):
                    self.fail(f'{name}:{node.lineno} augmented assignment')
                if not isinstance(node, ast.Call):
                    continue
                where = f'{name}:{node.lineno}'
                if isinstance(node.func, ast.Attribute):
                    method = node.func.attr
                    self.assertNotEqual(method, 'linear', where)
                    self.assertFalse(method.endswith('_') and not method.endswith('__'), where)
                self.assertFalse(any(k.arg in ('out', 'inplace') for k in node.keywords), where)

    def test_history_projection_parameter_and_gradient(self):
        with torch.random.fork_rng():
            torch.manual_seed(7)
            comp = self.ns['InductiveRepresentationComposer'](num_rels=2, dim=8).double()
            layer = comp.history_proj
            self.assertIsInstance(layer, torch.nn.Linear)
            self.assertIsInstance(layer.weight, torch.nn.Parameter)
            self.assertEqual(set(dict(layer.named_parameters())), {'weight', 'bias'})
            self.assertEqual(layer.weight.shape, (8, 56))
            q = torch.randn(5, 8, dtype=torch.double, requires_grad=True)
            k = torch.randn(5, 24, dtype=torch.double, requires_grad=True)
            full = layer(torch.cat((q.new_zeros(5, 24), q, k), dim=1))
            e, a, m = k.chunk(3, dim=1)
            split = layer.transition(q) + layer.entity(e) + layer.time(a) + layer.subject(m)
            torch.testing.assert_close(split, full)
            inputs = (q, k, layer.weight, layer.bias)
            for actual, expected in zip(torch.autograd.grad(split.square().sum(), inputs),
                                        torch.autograd.grad(full.square().sum(), inputs), strict=True):
                torch.testing.assert_close(actual, expected)

    def test_update_conditioned_transition_geometry_and_controls(self):
        with torch.random.fork_rng():
            torch.manual_seed(17)
            project = self.ns['spherical_project']
            x, y = project(torch.randn(2, 5, 8, dtype=torch.double))
            for sphere, l2 in ((True, False), (False, False), (False, True)):
                with self.subTest(sphere=sphere, l2=l2):
                    layer = self.ns['StateTransitionGate'](
                        8, spherical_manifold=sphere, euclidean_l2_norm=l2
                    ).double().eval()
                    if sphere:
                        cosine = (x * y).mean(-1, keepdim=True)
                        angle = cosine.clamp(-1., 1.).acos()
                        delta = (y - cosine * x) * (angle / angle.sin())
                    else:
                        delta = y - x
                    self.assertEqual(set(dict(layer.named_parameters())),
                                     {'update_gate.weight', 'update_gate.bias'})
                    step = delta * layer.update_gate(torch.cat((x, delta), dim=-1)).sigmoid()
                    if sphere:
                        step = step - (step * x).mean(-1, keepdim=True) * x
                    expected = project(x + step) if sphere or l2 else x + step
                    actual = layer(x, y)
                    torch.testing.assert_close(actual, expected)
                    if sphere:
                        self.assertTrue(((actual * x).sum(-1) > 0).all())
                        self.assertTrue((torch.linalg.vector_norm(actual - x, dim=-1)
                                         <= torch.linalg.vector_norm(y - x, dim=-1)).all())
                        torch.testing.assert_close(layer(x, -x), x, rtol=0, atol=0)
                        torch.testing.assert_close(layer.train()(x, x), x, rtol=0, atol=0)
                        with torch.no_grad():
                            layer.update_gate.bias.fill_(-torch.inf)
                            torch.testing.assert_close(layer(x, y), x, rtol=0, atol=0)

    def test_transition_log_gradient_and_coincidence(self):
        layer = self.ns['StateTransitionGate'](4).double()
        project = self.ns['spherical_project']
        x, y = (t.requires_grad_() for t in torch.eye(4, dtype=torch.double)[:2].split(1))
        self.assertTrue(torch.autograd.gradcheck(lambda a, b: layer(project(a), project(b)), (x, y)))
        z = project(x)
        grads = torch.autograd.grad(layer(z, z).sum(), (x, *layer.parameters()))
        self.assertTrue(all(g.isfinite().all() for g in grads))

    def test_rgcn_registered_weights_and_reset(self):
        with torch.random.fork_rng():
            torch.manual_seed(7)
            conv = self.ns['RGCNConv'](4, 6, 3, relation_dim=5).double()
            params = dict(conv.named_parameters())
            conv.reset_parameters()
            self.assertEqual(set(params), {'message_value.weight', 'message_value.bias',
                                           'message_gate.weight', 'message_gate.bias', 'rel_normal_weight'})
            for name, param in conv.named_parameters():
                self.assertIs(params[name], param)
            w = conv.rel_normal_weight
            torch.testing.assert_close(w.T @ w, torch.eye(5, dtype=torch.double))

    def test_rgcn_message_gate_transport_and_gradients(self):
        with torch.random.fork_rng():
            torch.manual_seed(14)
            conv = self.ns['RGCNConv'](4, 4, 3).double()
            conv.capture_transport_trace = True
            project = self.ns['spherical_project']
            raw = torch.randn(5, 4, dtype=torch.double, requires_grad=True)
            x = project(raw)
            r = project(torch.randn(3, 4, dtype=torch.double)).requires_grad_()
            edges = torch.tensor([[0, 0, 1, 2], [1, 2, 2, 3]])
            src, dst = edges
            types = torch.tensor([1, 0, 2, 0])
            out = conv(x, edges, types, r)
            pole = project(r @ conv.rel_normal_weight.T)[types]
            theta = ((pole * x[src]).sum(-1, keepdim=True) / 4).acos()
            log = (x[src] - theta.cos() * pole) * (theta / theta.sin())
            torch.testing.assert_close(conv.last_transport_trace['source_log'], log)
            self.assertFalse(torch.allclose(log[0], log[1]))
            val = conv.message_value(log)
            gate = conv.message_gate(torch.cat((val, x[dst]), dim=-1)).sigmoid()
            z = val * gate
            trace = conv.last_transport_trace
            torch.testing.assert_close(trace['x_src_pre_transport'], z)
            eq = self.ns['tangent_project'](pole, z)
            pt = self.ns['spherical_parallel_transport'](pole, x[dst], eq)
            torch.testing.assert_close(trace['msg_post_transport'], eq)
            torch.testing.assert_close(trace['msg_parallel_transported'], pt)
            torch.testing.assert_close(pt.norm(dim=-1), eq.norm(dim=-1))
            torch.testing.assert_close((pt * x[dst]).sum(-1), x.new_zeros(4))
            expected = torch.stack((x[0]*0, pt[0], (pt[1]+pt[2])/2, pt[3], x[4]*0))
            torch.testing.assert_close(out, expected)
            inputs = (raw, r, *conv.parameters())
            actual = torch.autograd.grad(out.square().sum(), inputs, retain_graph=True)
            ref = torch.autograd.grad(expected.square().sum(), inputs)
            for a, b in zip(actual, ref, strict=True):
                torch.testing.assert_close(a, b)
                self.assertGreater(a.norm().item(), 0)
            torch.testing.assert_close(conv(x, edges[:, :0], types[:0], r), torch.zeros_like(x))

    def test_relation_log_endpoints_and_near_cut(self):
        pole = torch.tensor([[2., 0., 0., 0.]], dtype=torch.double)
        source = self.ns['spherical_project'](torch.tensor(
            [[2., 0., 0., 0.], [-2., 0., 0., 0.], [-2., 1e-8, 0., 0.]],
            dtype=torch.double)).requires_grad_()
        z, cut = self.ns['relation_log_map'](pole, source)
        self.assertEqual(cut.tolist(), [False, True, False])
        torch.testing.assert_close(z[:2], torch.zeros_like(z[:2]))
        self.assertAlmostEqual(z[2, 1].item(), 2 * math.pi - 1e-8)
        self.assertTrue(torch.autograd.grad(z.sum(), source)[0].isfinite().all())

    def test_gradient_clipping_does_not_modify_original_gradient(self):
        model = torch.nn.Linear(2, 1)
        model.weight.grad = torch.tensor([[3., 4.]])
        initial = model.weight.grad
        trainer = SimpleNamespace(model=model, grad_norm=2.)
        Trainer._clip_gradients(trainer)
        self.assertIsNot(model.weight.grad, initial)
        torch.testing.assert_close(initial, torch.tensor([[3., 4.]]))
        torch.testing.assert_close(model.weight.grad, initial * (2. / (5. + 1.e-6)))
        self.assertIsNone(model.bias.grad)

    def test_chunked_partitions_dense_sparse_and_zero_gradients(self):
        kernel = self.ns['_ChunkedFlatLogSumExp']
        with torch.random.fork_rng():
            torch.manual_seed(3)
            eta = torch.randn(7, 4, dtype=torch.double, requires_grad=True)
            cand = torch.randn(9, 4, dtype=torch.double, requires_grad=True)
            for upstream in (torch.randn(7, dtype=torch.double), eta.new_tensor([0, 2, 0, -1, 0, 0, 3]),
                             eta.new_zeros(7)):
                versions = (eta._version, cand._version, upstream._version)
                actual = kernel.apply(eta, cand, 0.5, 2)
                expected = torch.logsumexp(eta @ cand.T * 0.5, dim=1)
                torch.testing.assert_close(actual, expected)
                for a, b in zip(torch.autograd.grad(actual, (eta, cand), upstream),
                                torch.autograd.grad(expected, (eta, cand), upstream), strict=True):
                    torch.testing.assert_close(a, b)
                self.assertEqual(versions, (eta._version, cand._version, upstream._version))

    def test_duplicate_masks_leave_input_and_gradients_intact(self):
        scores = torch.arange(6., requires_grad=True).view(3, 2).T
        version = scores._version
        masked = TrueAnswerMasker.exclude(scores, torch.tensor([0, 0, 1]), torch.tensor([1, 1, 2]))
        self.assertEqual(scores._version, version)
        torch.testing.assert_close(masked, torch.tensor([[0., -torch.inf, 4.], [1., 3., -torch.inf]]))
        grad, = torch.autograd.grad(masked[torch.isfinite(masked)].sum(), scores)
        torch.testing.assert_close(grad, torch.tensor([[1., 0., 1.], [1., 1., 0.]]))

    def test_facet_budget_counts_merged_ids_per_query(self):
        with torch.random.fork_rng():
            torch.manual_seed(17)
            counts = (95, 96, 97)
            # Cross shares four destinations with Same, including on the exact boundary.
            edges = [(i, r, j + 3) for i, n in enumerate(counts)
                     for r, width in ((0, n), (1, 4)) for j in range(width)]
            src, rel_id, dst = torch.tensor(edges).T
            snap = SimpleNamespace(edge_index=torch.stack((src, dst)), edge_attr=rel_id)
            ent = self.ns['spherical_project'](torch.randn(100, 8)).requires_grad_()
            rel = self.ns['spherical_project'](torch.randn(2, 8))
            pairs = torch.tensor([[0, 0], [1, 0], [2, 0]])
            comp = self.ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, max_facets=96, use_peer_bridge=False, use_range_basis=False,
            ).eval()
            args = (ent, rel, torch.zeros(2, 1), [snap], pairs)
            _, _, budget, _ = comp(*args)
            with torch.no_grad(), patch.object(comp, 'uncompressed_facets', True):
                _, _, full, _ = comp(*args)

            def row(bundle, pair):
                i = (bundle['active_pairs'] == pair).nonzero().item()
                valid = bundle['facet_valid'][i]
                return (bundle['facet_ent_id'][i, valid], bundle['facet_log_alpha'][i, valid],
                        bundle['facet_eta'][i, valid], bundle['trunc_tail_mass'][i])

            for pair, n in enumerate(counts):
                ids, log_w, eta, fraction = row(budget, pair)
                all_ids, all_log_w, all_eta, _ = row(full, pair)
                self.assertEqual(len(all_ids), n)
                self.assertLessEqual(len(ids), 96)
                keep = n if n <= 96 else 92
                torch.testing.assert_close(ids[ids >= 0], all_ids[:keep])
                torch.testing.assert_close(log_w[:keep], all_log_w[:keep])
                torch.testing.assert_close(eta[:keep], all_eta[:keep])
                w, all_w = log_w.exp(), all_log_w.exp()
                torch.testing.assert_close(w.sum(), all_w.sum())
                torch.testing.assert_close(w @ eta, all_w @ all_eta)
                torch.testing.assert_close(fraction, all_w[keep:].sum() / all_w.sum())
                self.assertEqual(bool((ids < 0).any()), n > 96)
            loss = (w[ids < 0] @ eta[ids < 0]).sum()
            for grad in torch.autograd.grad(loss, (ent, comp.channel_out.weight)):
                self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    @torch.no_grad()
    def test_packed_facets_match_padding_with_and_without_residuals(self):
        with torch.random.fork_rng():
            torch.manual_seed(2)
            ent = self.ns['spherical_project'](torch.randn(12, 8))
            rel = self.ns['spherical_project'](torch.randn(2, 8))
            snap = SimpleNamespace(edge_index=torch.tensor([[0] * 8 + [1], list(range(2, 10)) + [10]]),
                                   edge_attr=torch.zeros(9, dtype=torch.long))
            pairs = torch.tensor([[0, 0], [1, 0]])
            for stratified, residual in ((True, True), (False, True), (False, False)):
                comp = self.ns['InductiveRepresentationComposer'](
                    num_rels=2, dim=8, max_facets=5, kernel_mass_eps=0.,
                    use_peer_bridge=False, use_range_basis=False, use_cross_channel=False,
                    use_channel_stratified_truncation=stratified, use_residual_tail_facet=residual,
                ).eval()
                _, _, bundle, _ = comp(ent, rel, torch.zeros(2, 1), [snap], pairs)
                valid = bundle['facet_valid']
                rows = bundle['active_pairs'][:, None].expand_as(valid)
                self.assertTrue(bundle['trunc_tail_mass'].gt(0).any())
                self.assertEqual(bool(bundle['tail_has_residual'].any()), residual)
                torch.testing.assert_close(rows[valid], bundle['flat_facet_pair'])
                for key in ('facet_eta', 'facet_log_alpha'):
                    torch.testing.assert_close(bundle[key][valid], bundle['flat_' + key])
                ids = bundle['facet_ent_id']
                explicit = valid & (ids >= 0)
                torch.testing.assert_close(bundle['facet_dir'][explicit], ent[ids[explicit]])
                total = bundle['comp_log_alpha'].exp() + bundle['facet_log_alpha'].exp().sum(dim=1)
                torch.testing.assert_close(total, torch.ones_like(total))


class SnapshotReuseTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = folder.name
        path = Path(self.root) / 'toy'
        path.mkdir()
        (path / 'stat.txt').write_text('9 2 5\n')
        (path / 'train.txt').write_text(
            '0 0 2 10\n1 0 2 20\n1 0 3 20\n1 0 4 20\n0 1 7 20\n'
            '0 0 2 40\n0 0 3 40\n0 0 3 40\n0 0 8 40\n')
        (path / 'valid.txt').write_text('3 1 4 70\n')
        (path / 'test.txt').write_text('0 0 5 90\n')
        self.cfg = dict(dataset='toy', data_root=self.root, history_len=2, max_global_len=3)

    def test_log_geometry_history_and_trace_cleanup(self):
        from relation_geometry import collect_relation_geometry
        ns = notebook_model()
        ds = TKGDataset(**dict(self.cfg, mode='test'))
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        with torch.random.fork_rng(), redirect_stdout(io.StringIO()):
            model = ns['Model'].from_config(ns['model_config'], self.cfg, ds.num_nodes, ds.num_rels)
            trainer = Trainer(model, logger, ns['model_config'], dict(ns['train_config'], device='cpu'), self.cfg)
            model.train()
            conv = model.evolution.evolution_blocks.local_extractor.rgcn.eval()
            old = {'previous': True}
            conv.capture_transport_trace, conv.last_transport_trace = True, old
            data = collect_relation_geometry(trainer, ds.get_loader())
            self.assertTrue(data['coverage']['full'])
            for layer in data['layers']:
                self.assertGreater(layer['messages'], layer['pairs'])
                self.assertEqual(len(layer['radius']), layer['pairs'])
                self.assertEqual(len(layer['span']), layer['multi'])
            with patch('relation_geometry._measure', side_effect=RuntimeError('trace error')):
                with self.assertRaisesRegex(RuntimeError, 'trace error'):
                    collect_relation_geometry(trainer, ds.get_loader())
            self.assertTrue(model.training)
            self.assertFalse(conv.training)
            self.assertTrue(conv.capture_transport_trace)
            self.assertIs(conv.last_transport_trace, old)
            self.assertFalse(conv._forward_hooks)

    def test_p81_train_only_population_includes_empty_steps_and_distinct_past_snapshots(self):
        path = Path(self.root) / 'toy'
        (path / 'train.txt').write_text(
            '0 0 2 10\n1 0 3 10\n'
            '3 0 3 40\n4 0 6 40\n4 0 6 40\n'
            '5 0 2 90\n5 0 2 90\n1 0 3 90\n')
        for inverse in (False, True):
            for window in (1, 2):
                cfg = dict(self.cfg, max_global_len=window, add_inverse=inverse)
                ds, val, test = TKGDataset.build_splits_and_update_config(cfg)
                self.assertFalse(hasattr(val, 'range_train_mean'))
                self.assertFalse(hasattr(test, 'range_train_mean'))
                expected = []
                for i in range(len(ds)):
                    _, snap, quads, _, _, t, _, _ = ds[i]
                    history = [ds.msg_graph.get_quadruples_at(j).tolist() for j in range(i + 1)]
                    seen = {(s, r, o) for step in history for s, r, o, stamp in step if stamp < t}
                    support = {(r, o) for step in history[-window:] for _, r, o, _ in step}
                    labels = [s != o and (s, r, o) not in seen and (r, o) in support
                              for s, r, o, _ in quads.tolist()]
                    self.assertEqual(snap.range_eligible.tolist(), labels)
                    expected.append(sum(labels))
                self.assertEqual(expected, [0, 2 if window == 2 else 0])
                self.assertEqual(ds.range_train_count, sum(expected))
                self.assertEqual(ds.range_train_mean, sum(expected) / 2)

    def test_p81_probe_preserves_state_and_separates_p7_from_counterfactual(self):
        ns = notebook_model()
        ds = TKGDataset(**self.cfg)
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        with torch.random.fork_rng(), redirect_stdout(io.StringIO()):
            torch.manual_seed(17)
            model = ns['Model'].from_config(ns['model_config'], self.cfg, ds.num_nodes, ds.num_rels).eval()
            trainer = Trainer(model, logger, ns['model_config'], dict(ns['train_config'], device='cpu'), self.cfg)
            before = {k: v.clone() for k, v in model.state_dict().items()}
            original = trainer._last_auxiliary = model.last_auxiliary = {}
            rng = torch.get_rng_state()
            report = audit_gradients(trainer, ds.get_loader(), folder=self.root)
            self.assertTrue(report['coverage']['full'])
            self.assertEqual(report['coverage']['supported'], ds.range_train_count)
            self.assertEqual(len(report['batches']), len(ds))
            self.assertEqual(len(report['gradients']), 3 * report['coverage']['range_batches'])
            for step in report['batches']:
                self.assertTrue(math.isfinite(step['total_grad_norm']))
                self.assertEqual(step['p81_scale'], step['supported'] / ds.range_train_mean)
                if step['supported']:
                    expected_scale = step['supported'] / step['queries']
                    self.assertAlmostEqual(step['range_scale'], expected_scale, places=12)
                    # Match the model's precision before exporting the product as a Python float.
                    expected_nll = model.entity_table.weight.new_tensor(step['range_nll'])
                    self.assertEqual(step['range_objective'], (expected_scale * expected_nll).item())
                    self.assertAlmostEqual(step['p81_range_objective'], step['p81_scale'] * step['range_nll'], places=12)
                    self.assertAlmostEqual(step['p81_range_grad_norm'],
                                           (step['p81_scale'] / expected_scale) * step['range_grad_norm'], places=12)
                    self.assertTrue(math.isfinite(step['range_grad_norm']))
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertIs(trainer._last_auxiliary, original)
            self.assertIs(model.last_auxiliary, original)
            self.assertFalse(model.training)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)

    def test_p81_probe_norms_match_actual_backward_before_clipping(self):
        ns = notebook_model()
        ds = TKGDataset(**self.cfg)
        batch = ds.collate_fn([ds[1]])
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        with torch.random.fork_rng():
            torch.manual_seed(17)
            model = ns['Model'].from_config(ns['model_config'], self.cfg, ds.num_nodes, ds.num_rels).double().train()
            trainer = Trainer(model, logger, ns['model_config'], dict(ns['train_config'], device='cpu'), self.cfg)
            kernel = tuple(model.inductive_composer.kernel_potential.parameters())
            torch.manual_seed(31)
            observed, blocks = _gradient_batch(trainer, batch, batch[5][0], kernel)
            torch.manual_seed(31)
            _, rel, q = trainer._forward_batch(batch, return_pair_only=True, sparse_loss_targets=True)
            aux = trainer._last_auxiliary
            total, parts = trainer.loss_composer(None, rel, q, aux)
            p5, n = trainer.loss_composer._range_nll(
                aux['range_scores'], aux['q_to_pair'], q[:, 2], aux['retrieval_novel'])
            self.assertNotEqual(n, ds.range_train_mean)
            (p5 * (n / len(q))).backward(retain_graph=True)

            def norm(params):
                return torch.cat([x.grad.flatten() for x in params if x.grad is not None]).norm().item()

            self.assertAlmostEqual(observed['range_grad_norm'], norm(model.parameters()), places=10)
            self.assertAlmostEqual(next(x['range_norm'] for x in blocks if x['block'] == 'kernel'),
                                   norm(kernel), places=10)
            self.assertEqual(observed['range_objective'], parts['range_objective'].item())
            model.zero_grad(set_to_none=True)
            (p5 * (n / ds.range_train_mean)).backward(retain_graph=True)
            self.assertAlmostEqual(observed['p81_range_grad_norm'], norm(model.parameters()), places=10)
            self.assertAlmostEqual(next(x['p81_range_norm'] for x in blocks if x['block'] == 'kernel'),
                                   norm(kernel), places=10)
            model.zero_grad(set_to_none=True)
            total.backward()
            self.assertAlmostEqual(observed['total_grad_norm'], norm(model.parameters()), places=10)

    def test_p81_support_validation_is_confined_to_audit(self):
        ns = notebook_model()
        ds = TKGDataset(**self.cfg)
        snap = ds[1][1]
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        with torch.random.fork_rng(), redirect_stdout(io.StringIO()):
            model = ns['Model'].from_config(ns['model_config'], self.cfg, ds.num_nodes, ds.num_rels).eval()
            trainer = Trainer(model, logger, ns['model_config'], dict(ns['train_config'], device='cpu'), self.cfg)
            shifted = snap.range_eligible.roll(1)
            self.assertFalse(torch.equal(shifted, snap.range_eligible))
            with patch.object(snap, 'range_eligible', shifted), self.assertRaisesRegex(ValueError, 'support differs'):
                audit_gradients(trainer, ds.get_loader(), folder=None)
            with patch.object(snap, 'range_train_mean', 0.), self.assertRaisesRegex(ValueError, 'Invalid P8.1'):
                audit_gradients(trainer, ds.get_loader(), folder=None)
            self.assertFalse(model.training)
            self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_p81_audit_all_empty_support(self):
        (Path(self.root) / 'toy' / 'train.txt').write_text(
            '0 0 2 10\n1 0 3 10\n0 0 2 20\n1 0 3 20\n0 0 2 40\n1 0 3 40\n')
        ns = notebook_model()
        ds = TKGDataset(**self.cfg)
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        with torch.random.fork_rng(), redirect_stdout(io.StringIO()):
            model = ns['Model'].from_config(ns['model_config'], self.cfg, ds.num_nodes, ds.num_rels)
            trainer = Trainer(model, logger, ns['model_config'], dict(ns['train_config'], device='cpu'), self.cfg)
            report = audit_gradients(trainer, ds.get_loader(), folder=None)
        self.assertEqual(report['gradients'], [])
        self.assertTrue(report['coverage']['full'])
        self.assertTrue(math.isnan(report['coverage']['range_grad_p50']))
        for step in report['batches']:
            self.assertEqual(step['range_objective'], 0.)
            self.assertEqual(step['p81_range_objective'], 0.)
            self.assertTrue(math.isfinite(step['total_grad_norm']))
            for key in ('range_nll', 'range_scale', 'p81_scale', 'range_grad_norm', 'p81_range_grad_norm'):
                self.assertTrue(math.isnan(step[key]))

    def test_single_graph_per_split_and_stable_chronological_views(self):
        for inverse in (False, True):
            cfg = dict(self.cfg, add_inverse=inverse, dilate_len=2)
            with patch.object(TKGDataset, '_make_graph', autospec=True,
                              side_effect=TKGDataset._make_graph) as build:
                train, valid, test = TKGDataset.build_splits_and_update_config(cfg)
            self.assertEqual(build.call_count, 3)
            self.assertEqual(cfg['num_times'], 5)
            for ds, times in ((train, [20, 40]), (valid, [70]), (test, [90])):
                self.assertEqual([ds[i][5] for i in range(len(ds))], times)
                graph = ds.msg_graph
                for i, idx in enumerate(ds.target_indices):
                    local, snap, q, placeholder, lt, t, glob, gt = ds[i]
                    self.assertIsNone(placeholder)
                    self.assertIs(q, ds[i][2])
                    self.assertIs(q, graph.get_quadruples_at(idx))
                    self.assertEqual(q.untyped_storage().data_ptr(), graph.quadruples.untyped_storage().data_ptr())
                    expected = torch.stack((snap.edge_index[0], snap.edge_attr, snap.edge_index[1],
                                            torch.full_like(snap.edge_attr, t)), dim=1)
                    self.assertTrue(torch.equal(q, expected))
                    self.assertEqual((len(local), len(glob)), (len(lt), len(gt)))
                    self.assertTrue(all(stamp < t for stamp in lt + gt))
            self.assertEqual(test[0][4], [10, 40])
            self.assertEqual(test[0][7], [20, 40, 70])

    def test_p71_every_row_supervises_base_with_its_own_target_restored(self):
        # Same object 2, novel object 4 (duplicated), and a separate pair.
        q = torch.tensor([[0, 0, 4, 1], [0, 0, 2, 1], [0, 0, 4, 1], [1, 0, 1, 1]])
        pairs = torch.tensor([0, 0, 0, 1])
        base = torch.tensor([[1., 2., 3., 4., 5.], [4., 3., 2., 1., 0.]],
                            dtype=torch.double, requires_grad=True)
        post = torch.tensor([[0., 1., 9., 1., 1.], [1., 0., 1., 1., 1.]], dtype=torch.double).log_softmax(1)
        aux = dict(q_to_pair=pairs, pair_ent_score=post, comp_pair_ent_score=base,
                   window_repeat_pairs=torch.tensor([[0, 2], [0, 3], [1, 0]]))
        for filtered in (True, False):
            loss_fn = TKGLossComposer(rel_weight=0., base_weight=1., mask_true_answers=filtered, complementary_base_loss=True)
            loss, parts = loss_fn(None, base.new_zeros(4, 2), q, aux)
            domains = ([0, 1, 4], [0, 1, 2] if filtered else [0, 1, 2, 4], [0, 1, 4], [1, 2, 3, 4])
            ref = torch.stack([base[i, ids].logsumexp(0) - base[i, o]
                               for i, o, ids in zip(pairs, q[:, 2], domains, strict=True)]).mean()
            torch.testing.assert_close(parts['base_nll'], ref)
            actual, = torch.autograd.grad(loss, base)
            expected, = torch.autograd.grad(ref, base)
            torch.testing.assert_close(actual, expected)
            self.assertLess(actual[0, 2].item(), 0)
            torch.testing.assert_close(actual[0, 3], base.new_zeros(()))

    def test_b1_only_filters_other_current_answers_in_all_paths(self):
        cfg = notebook_model()['train_config']
        for loss_fn in (TKGLossComposer(), TKGLossComposer.from_config({}), TKGLossComposer.from_config(cfg)):
            self.assertFalse(loss_fn.complementary_base_loss)
            self.assertEqual(loss_fn.base_weight, 0.)
            self.assertEqual(loss_fn.range_weight, 1.)
            self.assertTrue(loss_fn.mask_true_answers)
        loss_fn = TKGLossComposer(base_weight=1.)
        # Historical {1, 2}, current {1, 3}. Keep expired 2 and count duplicate 3 twice.
        q = torch.tensor([[0, 0, 3, 5], [0, 0, 1, 5], [0, 0, 3, 5], [4, 1, 0, 5]])
        pairs = torch.tensor([0, 0, 0, 1])
        p, o = torch.tensor([0, 0, 1]), torch.tensor([1, 3, 0])
        post = torch.tensor([[1., 0., 2., 3., 1.], [0., 1., 1., 2., 4.]], dtype=torch.double).log_softmax(1)
        rel = post.new_zeros((len(q), 2))
        for path in ('dense', 'pair', 'sparse'):
            base = torch.tensor([[1., 2., 3., 4., 5.], [4., 3., 2., 1., 0.]],
                                dtype=torch.double, requires_grad=True)
            aux = dict(q_to_pair=pairs, window_repeat_pairs=torch.tensor([[0, 1], [0, 2]]))
            ent = None
            if path == 'dense':
                ent = post[pairs]
                aux.update(comp_ent_score=base[pairs], entity_scores_are_log_probs=True)
            elif path == 'pair':
                aux.update(comp_pair_ent_score=base, pair_ent_score=post)
            else:
                aux.update(comp_pair_ent_score=base, ans_pair_idx=p, ans_ent_idx=o,
                           ans_post_log_prob=post[p, o], num_unique_pairs=2)
            total, parts = loss_fn(ent, rel, q, aux)
            domains = ([0, 2, 3, 4], [0, 1, 2, 4], [0, 2, 3, 4], [0, 1, 2, 3, 4])
            ref = torch.stack([base[i, ids].logsumexp(0) - base[i, target]
                               for i, target, ids in zip(pairs, q[:, 2], domains, strict=True)]).mean()
            torch.testing.assert_close(parts['base_nll'], ref, rtol=1e-12, atol=1e-12)
            grad, = torch.autograd.grad(total, base)
            expected, = torch.autograd.grad(ref, base)
            torch.testing.assert_close(grad, expected, rtol=1e-12, atol=1e-12)
            self.assertGreater(grad[0, 2].item(), 0.)
            # Changing only the historical mask cannot change B1.
            without, _ = loss_fn(ent, rel, q, dict(aux, window_repeat_pairs=None))
            torch.testing.assert_close(total, without, rtol=0, atol=0)

    def test_missing_base_is_not_reported_as_post(self):
        logits = torch.tensor([[1., 3., 2.]])
        q = torch.tensor([[0, 0, 1, 10]])
        loss, parts = TKGLossComposer()(logits, torch.zeros(1, 1), q)
        self.assertTrue(torch.isfinite(loss))
        for name in ('standalone_base_nll', 'base_nll', 'base_resp_nll', 'base_utilization'):
            self.assertTrue(torch.isnan(parts[name]))

    def test_option_c_default_and_loss_ablations(self):
        from ablation import build_ablation_suite
        cfg = notebook_model()['train_config']
        self.assertNotIn('base_weight', cfg)
        self.assertNotIn('range_weight', cfg)
        self.assertNotIn('comp_ent_ratio', cfg)
        variants = {v.variant_id: v.train_overrides for v in build_ablation_suite('decoder')}
        q = torch.tensor([[0, 0, 1, 1], [1, 0, 1, 1]])
        for variant, base_w, range_w in [
            (None, 0., 1.),
            ('D3_pure_post_loss', 0., 0.),
            ('D3b_with_aux_base_loss', 1., 0.),
            ('D3c_post_base_and_pop_range', 1., 1.),
        ]:
            composer = TKGLossComposer.from_config(dict(cfg, **variants[variant]) if variant else cfg)
            self.assertEqual(composer.base_weight, base_w)
            self.assertEqual(composer.range_weight, range_w)
            post = torch.tensor([[1., 2.], [2., 1.]], requires_grad=True)
            base = torch.tensor([[2., 1.], [1., 2.]], requires_grad=True)
            loss, parts = composer(post, None, q, dict(comp_ent_score=base))
            torch.testing.assert_close(loss, parts['post_objective'] + base_w * parts['base_nll'])
            loss.backward()
            if base_w:
                expected = 0.5 * (base.detach().softmax(1) - torch.tensor([[0., 1.], [0., 1.]]))
                torch.testing.assert_close(base.grad, base_w * expected)
            else:
                self.assertIsNone(base.grad)

    def test_entity_only_default_and_d4_relation_supervision(self):
        from ablation import build_ablation_suite
        d4 = next(v for v in build_ablation_suite("decoder") if v.variant_id == "D4_with_rel_aux_loss")
        ns = notebook_model()
        ds = TKGDataset(**self.cfg)
        batch = ds.collate_fn([ds[1]])
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        for enabled in (False, True):
            with self.subTest(enabled=enabled), torch.random.fork_rng():
                torch.manual_seed(17)
                cfg = dict(ns['model_config'])
                train = dict(ns['train_config'], device='cpu')
                if enabled:
                    cfg.update(d4.model_overrides)
                    train.update(d4.train_overrides)
                model = ns['Model'].from_config(cfg, self.cfg, ds.num_nodes, ds.num_rels)
                trainer = Trainer(model, logger, cfg, train, self.cfg)
                self.assertEqual(any(k.startswith('rel_decoder.') for k in model.state_dict()), enabled)
                _, rel, q = trainer._forward_batch(batch, return_pair_only=True, sparse_loss_targets=True)
                aux = trainer._last_auxiliary
                loss, parts = trainer.loss_composer(None, rel, q, aux)
                self.assertEqual(rel is not None, enabled)
                self.assertEqual('relation_nll' in parts, enabled)
                expected = parts['post_objective'] + parts['range_objective']
                if enabled:
                    expected = expected + 0.2 * parts['relation_nll']
                    with self.assertRaisesRegex(ValueError, 'ConvTransR'):
                        trainer.loss_composer(None, None, q, aux)
                torch.testing.assert_close(loss.detach(), expected)
                loss.backward()
                if enabled:
                    self.assertTrue(any(p.grad is not None and p.grad.norm() > 0
                                        for p in model.rel_decoder.parameters()))
                model.eval()
                with torch.no_grad():
                    ranks = trainer.evaluator.rank_batch(*trainer._forward_batch(batch))
                keys = {'ent_raw', 'ent_filter'}
                if enabled:
                    keys.update({'rel_raw', 'rel_filter'})
                self.assertEqual(set(ranks), keys)

    def test_bias_policy_for_neural_layers_and_role_projections(self):
        ns = notebook_model()
        ds = TKGDataset(**self.cfg)
        with torch.random.fork_rng():
            model = ns['Model'].from_config(ns['model_config'], self.cfg, ds.num_nodes, ds.num_rels)
        roles = model.evolution.roles
        c = model.inductive_composer
        bias_free = {c.global_subject_proj, c.global_subject_gate, c.local_subject_proj,
                     c.local_subject_gate, c.global_object_proj, c.global_object_gate,
                     c.channel_out, roles.sender_role, roles.receiver_role, roles.receiver_inverse,
                     roles.motion, roles.signal, roles.output, *model.ratk.temporal_proj,
                     model.ratk.phase_cos, model.ratk.phase_sin, model.ratk.content_gate,
                     model.ratk.base_lag, model.ratk.dynamic_lag}
        for name, layer in model.named_modules():
            if layer in bias_free:
                self.assertIsNone(layer.bias, name)
                continue
            if isinstance(layer, ns['RGCNConv']):
                self.assertIsInstance(layer.message_value, torch.nn.Linear)
                self.assertEqual(layer.message_value.in_features, layer.in_channels)
                self.assertIsInstance(layer.message_gate, torch.nn.Linear)
            if isinstance(layer, (torch.nn.Linear, torch.nn.Conv1d)):
                self.assertIsNotNone(layer.bias, name)
                self.assertTrue(layer.bias.requires_grad, name)

    def test_entity_dropout_once_before_evolution_and_identity_in_eval(self):
        ns = notebook_model()
        ds = TKGDataset(**self.cfg)
        batch = ds.collate_fn([ds[1]])
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        with torch.random.fork_rng():
            torch.manual_seed(17)
            cfg = dict(ns['model_config'], dropout=0.35)
            model = ns['Model'].from_config(cfg, self.cfg, ds.num_nodes, ds.num_rels)
            trainer = Trainer(model, logger, cfg, dict(ns['train_config'], device='cpu'), self.cfg)
            self.assertEqual(model.entity_dropout.p, cfg['dropout'])
            weight = model.entity_table.weight
            original = weight.detach().clone()
            for training in (True, False):
                model.train(training)
                outputs = []
                handle = model.entity_dropout.register_forward_hook(lambda m, args, out: outputs.append(out))
                try:
                    with (torch.set_grad_enabled(training),
                          patch.object(model.ratk, 'forward', wraps=model.ratk.forward) as global_encoder,
                          patch.object(model.ratk, '_events',
                                       wraps=model.ratk._events) as encoded_events,
                          patch.object(model.inductive_composer, 'forward',
                                       wraps=model.inductive_composer.forward) as composer,
                          patch.object(model.evolution, 'forward', wraps=model.evolution.forward) as local_encoder):
                        trainer._forward_batch(batch, return_pair_only=True, sparse_loss_targets=training)
                finally:
                    handle.remove()
                self.assertEqual(len(outputs), 1)
                shared = outputs[0]
                local_table = composer.call_args.kwargs['ent_norm']
                self.assertIs(global_encoder.call_args.kwargs['entity_state'], local_table)
                self.assertIs(encoded_events.call_args.args[0], local_table)
                self.assertIs(global_encoder.call_args.args[0], local_encoder.call_args.args[2])
                self.assertIs(local_encoder.call_args.args[1], shared)
                torch.testing.assert_close(weight, original, rtol=0, atol=0)
                if training:
                    self.assertTrue((shared == 0).any() and (shared != 0).any())
                    grad, = torch.autograd.grad(shared.sum(), weight)
                    torch.testing.assert_close(grad, (shared != 0).to(weight) / (1 - cfg['dropout']))
                else:
                    self.assertIs(shared, weight)

    @torch.no_grad()
    def test_ratk_factorial_routes_state_delta_and_kernel(self):
        from ablation import build_ablation_suite
        ns = notebook_model()
        ds = TKGDataset(**dict(self.cfg, mode="valid"))
        _, _, q, _, _, t, graphs, times = ds[0]
        with torch.random.fork_rng():
            torch.manual_seed(27)
            def make(overrides):
                cfg = dict(ns["model_config"], **overrides)
                return ns["Model"].from_config(cfg, self.cfg, ds.num_nodes, ds.num_rels).eval()
            reference = make({})
            _, state, _, trace = reference.encode_history(graphs, times, t, graphs, times)
            base = ns["spherical_project"](reference.relation_embedding())
            uniform = torch.full_like(trace["evidence_log_kernel"], -math.log(len(times)))
            self.assertFalse(torch.allclose(base, state))
            self.assertFalse(torch.allclose(trace["evidence_log_kernel"], uniform))
            for spec in build_ablation_suite("dynamics"):
                model = make(spec.model_overrides)
                model.load_state_dict(reference.state_dict(), strict=model.ratk is not None)
                comp = model.inductive_composer
                with patch.object(comp, "forward", wraps=comp.forward) as compose:
                    model(graphs, q, times, t, global_history=graphs, global_history_times=times)
                inputs = compose.call_args.kwargs
                dynamic = model.ratk is not None and model.use_dynamic_rel_state
                adapted = model.ratk is not None and model.use_adaptive_lag_kernel
                torch.testing.assert_close(inputs["rel_norm"], state if dynamic else base)
                self.assertNotIn("relation_delta", inputs)
                torch.testing.assert_close(inputs["log_kernel"],
                                           trace["evidence_log_kernel"] if adapted else uniform)

    def test_ratk_audit_restores_modes_and_reports_empty_windows(self):
        from analysis import RelationDynamicsVisualizer
        ns = notebook_model()
        ds = TKGDataset(**dict(self.cfg, mode="test"))
        model = ns["Model"].from_config(ns["model_config"], self.cfg, ds.num_nodes, ds.num_rels)
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        trainer = Trainer(model, logger, ns["model_config"], dict(ns["train_config"], device="cpu"), self.cfg)
        model.train()
        model.ratk.eval()
        viz = RelationDynamicsVisualizer(trainer, ds)
        with redirect_stdout(io.StringIO()):
            empty = viz.collect_dynamics(ds.get_loader(), max_batches=0)
            full = viz.collect_dynamics(ds.get_loader())
        self.assertTrue(model.training and not model.ratk.training)
        self.assertFalse(empty["coverage"]["full"])
        self.assertTrue(torch.as_tensor(empty["mean_norm"]).isnan().all())
        self.assertTrue(full["coverage"]["full"])
        self.assertEqual(full["mean_norm"].shape, (ds.raw_num_rels, 4))
        self.assertEqual(full["components"], ("Short", "Long", "Burst", "Periodic"))
        with patch.object(model.ratk, "forward", side_effect=RuntimeError("trace failure")):
            with self.assertRaisesRegex(RuntimeError, "trace failure"):
                viz.collect_dynamics(ds.get_loader())
        self.assertTrue(model.training and not model.ratk.training)

    def test_ratk_backpropagates_through_local_and_historical_roles(self):
        ns = notebook_model()
        ds = TKGDataset(**dict(self.cfg, mode='valid'))
        _, _, _, _, _, t, graphs, times = ds[0]
        self.assertEqual(len(graphs), 3)
        with torch.random.fork_rng():
            torch.manual_seed(17)
            model = ns['Model'].from_config(ns['model_config'], self.cfg, ds.num_nodes, ds.num_rels).eval()
            table, rel, _, aux = model.encode_history(graphs, times, t, graphs, times)
            self.assertEqual(aux['evidence_log_kernel'].shape[1], 3)
            gradients = torch.autograd.grad(rel[:, 0].sum(),
                                            (table, *model.evolution.entity_time_gate.parameters(),
                                             *model.evolution.roles.parameters()))
            for grad in gradients:
                self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)
            with torch.no_grad():
                local, _, _, short = model.encode_history(graphs[-2:], times[-2:], t)
            self.assertEqual(short['evidence_log_kernel'].shape[1], 2)
            self.assertFalse(torch.equal(local, table))
            # Repeating the same historical memberships cannot increase their weight.
            with torch.no_grad():
                repeated, *_ = model.encode_history(graphs, times, t, [graphs[0], *graphs[:2]], [5, 10, 20])
            torch.testing.assert_close(repeated, table, atol=0, rtol=0)

    @torch.no_grad()
    def test_single_transition_gate_only_on_last_two_snapshots(self):
        ns = notebook_model()
        path = Path(self.root) / 'toy' / 'train.txt'
        path.write_text(path.read_text().replace('0 0 2 10', '6 0 2 10'))
        ds = TKGDataset(**dict(self.cfg, mode='valid'))
        _, _, q, _, _, target, history, times = ds[0]
        self.assertEqual(len(times), 3)
        for active in (True, False):
            with self.subTest(active=active), torch.random.fork_rng():
                cfg = dict(ns['model_config'], active_only_evolution=active)
                model = ns['Model'].from_config(cfg, self.cfg, ds.num_nodes, ds.num_rels).eval()
                evolution = model.evolution
                self.assertFalse(any(isinstance(m, ns['GatedResidualCell']) for m in evolution.modules()))
                self.assertFalse(any('horizon_ent' in k for k in model.state_dict()))
                candidates, tables = [], []
                local = evolution.evolution_blocks.local_extractor
                gate = evolution.entity_time_gate
                with (local.register_forward_hook(lambda m, args, out: candidates.append(out)),
                      evolution.register_forward_hook(lambda m, args, out: tables.append(out[0])),
                      patch.object(gate, 'forward', wraps=gate.forward) as transition,
                      patch.object(model.ratk, 'forward', wraps=model.ratk.forward) as dynamics,
                      patch.object(evolution, 'forward', wraps=evolution.forward) as evolve):
                    model(history, q, times, target, global_history=history, global_history_times=times)
                self.assertEqual(dynamics.call_args.args[2], list(times))
                self.assertEqual(dynamics.call_args.args[3], target)
                self.assertEqual(evolve.call_args.args[3], list(times[-2:]))
                self.assertEqual(transition.call_count, 2)
                for call, candidate in zip(transition.call_args_list, candidates, strict=True):
                    self.assertIs(call.args[1], candidate)
                table, = tables
                # Changing elapsed times alone preserves the ordered role prefixes.
                shifted = [1, 4, 17]
                with patch.object(model.ratk, 'forward', wraps=model.ratk.forward) as ratk:
                    other, *_ = model.encode_history(history, shifted, 30, history, shifted)
                torch.testing.assert_close(other, table, rtol=0, atol=0)
                self.assertEqual(ratk.call_args.args[2], shifted)
                self.assertEqual(ratk.call_args.args[3], 30)
                torch.testing.assert_close(table.norm(dim=1), table.new_full((len(table),), math.sqrt(table.size(1))))
                if active:
                    # Entity 6 appears exclusively in the oldest global snapshot.
                    nodes = torch.cat([g.edge_index.flatten() for g in history[-2:]]).unique()
                    inactive = ~torch.isin(torch.arange(len(table)), nodes)
                    self.assertTrue(inactive[6] and (history[0].edge_index == 6).any())
                    initial = ns['spherical_project'](model.ent_embedding)
                    self.assertFalse(torch.equal(table[6], initial[6]))
                    unseen = inactive & ~torch.isin(torch.arange(len(table)), history[0].edge_index)
                    self.assertTrue(unseen[5])
                    torch.testing.assert_close(table[unseen], initial[unseen], rtol=0, atol=0)

    def test_role_interactions_sum_independent_sender_and_receiver_messages(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(37)
            roles = ns['RolePropagation'](8, spherical=False, transport=False, euclidean_l2=False).double()
            self.assertIsNot(roles.sender_entity.weight, roles.receiver_entity.weight)
            self.assertIsNot(roles.sender_role.weight, roles.receiver_role.weight)
            previous = torch.randn(5, 8, dtype=torch.double)
            local = torch.randn_like(previous)
            poles = torch.randn(4, 8, dtype=torch.double)
            # Two senders share role 0. Entity 4 receives roles 0 and 1.
            current = torch.tensor([0, 4, 10, 9, 15])
            history = torch.cat((current, torch.tensor([16, 17])))
            actual = roles(previous, local, poles, current, history)
            gelu = torch.nn.functional.gelu

            def send(j, r):
                context = gelu(roles.sender_entity(previous[j]) + roles.sender_role(poles[r]))
                return roles.motion(local[j] - previous[j]) * context

            context = roles.receiver_entity(local[4])
            def receive(r, message, projection):
                return roles.output(roles.signal(message) * gelu(context + projection(poles[r])))

            expected = (local[4]
                        + receive(0, send(0, 0) + send(1, 0), roles.receiver_role)
                        + receive(2, send(2, 2), roles.receiver_inverse)
                        + receive(1, send(2, 1), roles.receiver_role)
                        + receive(3, send(3, 3), roles.receiver_inverse))
            torch.testing.assert_close(actual[4], expected)

    def test_new_tail_role_reads_only_visible_membership_and_preserves_zero_motion(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(23)
            module = ns['EvolutionModule'](6, 4, 8).double().eval()
            project = ns['spherical_project']
            initial = project(torch.randn(6, 8, dtype=torch.double))
            poles = project(torch.randn(4, 8, dtype=torch.double))
            def fact(s, o):
                return SimpleNamespace(edge_index=torch.tensor([[s, o], [o, s]]),
                                       edge_attr=torch.tensor([0, 2]))

            # (0, r, 3) is a new tail. Only (2, r, 3) establishes its object role.
            local = [fact(0, 1), fact(0, 4)]
            bridge = fact(2, 3)
            def evolve(when):
                return module(local, initial, poles, [10, 30], 40, 1.,
                              role_history=[bridge], role_times=[when])[2]
            early, late, absent = evolve(5), evolve(20), evolve(35)
            torch.testing.assert_close(late[0], absent[0], atol=0, rtol=0)
            self.assertFalse(torch.equal(early[0][3], absent[0][3]))
            self.assertFalse(torch.equal(late[1][3], absent[1][3]))
            torch.testing.assert_close(late[1][5], absent[1][5], atol=0, rtol=0)
            roles = module.roles
            current = roles.incidence(local[0], 4, initial.device)
            self.assertEqual(current.tolist(), [0, 6])
            history = torch.cat((current, roles.incidence(bridge, 4, initial.device)))
            end = initial.clone().requires_grad_()
            output = roles(initial, end, poles, current, history)
            torch.testing.assert_close(output, initial, atol=0, rtol=0)
            grad, = torch.autograd.grad(output[3, 0], end)
            self.assertTrue(torch.isfinite(grad).all())
            # Both the subject and object paths reach the cold candidate.
            self.assertTrue((grad[:2].norm(dim=-1) > 0).all())

    def test_local_table_shared_by_range_facets_and_both_decoders(self):
        ns = notebook_model()
        ds = TKGDataset(**self.cfg)
        batch = ds.collate_fn([ds[1]])
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        with torch.random.fork_rng():
            torch.manual_seed(17)
            cfg = dict(ns['model_config'], predict_relations=True)
            model = ns['Model'].from_config(cfg, self.cfg, ds.num_nodes, ds.num_rels).double().train()
            trainer = Trainer(model, logger, cfg, dict(ns['train_config'], device='cpu', rel_weight=0.2), self.cfg)
            comp = model.inductive_composer
            for sparse in (False, True):
                decoder = 'forward_facets_sparse_targets' if sparse else 'forward_facets'
                tables = []
                handle = model.evolution.register_forward_hook(lambda m, args, out: tables.append(out[0]))
                with (handle, patch.object(comp, 'forward', wraps=comp.forward) as composer,
                      patch.object(comp, '_range_scores', wraps=comp._range_scores) as retrieve,
                      patch.object(comp, '_compose_facets', wraps=comp._compose_facets) as compose,
                      patch.object(model.ent_decoder, decoder, wraps=getattr(model.ent_decoder, decoder)) as decode,
                      patch.object(model.rel_decoder, 'forward', wraps=model.rel_decoder.forward) as relation):
                    trainer._forward_batch(batch, return_pair_only=True, sparse_loss_targets=sparse)
                self.assertEqual(len(tables), 1)
                self.assertIs(tables[0], composer.call_args.kwargs['ent_norm'])
                table = decode.call_args.args[2]
                self.assertIs(table, retrieve.call_args.args[5])
                self.assertIs(table, compose.call_args.args[5])
                self.assertIs(table, relation.call_args.args[0])
                self.assertNotIn('entity_state', trainer._last_auxiliary)
                self.assertIs(table, tables[0])
                torch.testing.assert_close(table.norm(dim=1), table.new_full((len(table),), math.sqrt(table.size(1))))
                bundle = decode.call_args.kwargs['facet_bundle']
                if not sparse:
                    ids = bundle['facet_ent_id']
                    valid = bundle['facet_valid'] & (ids >= 0)
                    self.assertTrue(valid.any())
                    torch.testing.assert_close(bundle['facet_dir'][valid], table[ids[valid]])
                eta = bundle['precomputed_eta_comp']
                base = trainer._last_auxiliary['comp_pair_ent_score']
                torch.testing.assert_close(base, eta @ table.T / math.sqrt(table.size(1)))
                # Isolate the candidate-side gradient by fixing the query.
                grad, = torch.autograd.grad((eta.detach() @ table.T).sum(), model.evolution.entity_time_gate.update_gate.weight)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.norm().item(), 0.)

    def test_p91_empty_history_returns_original_table(self):
        ns = notebook_model()
        comp = ns['InductiveRepresentationComposer'](num_rels=2, dim=8).eval()
        ent = ns['spherical_project'](torch.randn(4, 8))
        rel = ent[:2]
        for pairs in (torch.tensor([[0, 1]]), torch.empty(0, 2, dtype=torch.long)):
            _, _, _, diag = comp(ent, rel, torch.empty(2, 0), [], pairs)
            self.assertIs(diag['entity_state'], ent)

    def test_p91_history_uses_both_endpoints_and_preserves_duplicates(self):
        recent = SimpleNamespace(edge_index=torch.tensor([[0], [1]]))
        older = SimpleNamespace(edge_index=torch.tensor([[1], [2]]))
        self.assertEqual(_subject_history([0, 1, 2, 3, 2], [recent], [older, recent]),
                         ['in_L', 'in_L', 'K_only', 'outside_K', 'K_only'])
        self.assertEqual(_subject_history([0], [], []), ['outside_K'])

    def test_unified_post_retains_filtered_nll_even_with_expired_competitors(self):
        (Path(self.root) / 'toy' / 'train.txt').write_text(
            '0 0 8 10\n0 0 2 20\n0 0 3 20\n0 0 5 20\n1 0 3 20\n'
            '0 0 2 40\n0 0 4 40\n0 0 4 40\n1 0 3 40\n')
        ns = notebook_model()
        ds = TKGDataset(**self.cfg)
        batch = ds.collate_fn([ds[1]])
        cfg = ns['model_config']
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        with torch.random.fork_rng():
            torch.manual_seed(17)
            model = ns['Model'].from_config(cfg, self.cfg, ds.num_nodes, ds.num_rels).double()
            trainer = Trainer(model, logger, cfg, dict(ns['train_config'], device='cpu'), self.cfg)
            results = []
            for pair_only, sparse in ((True, False), (False, False), (True, True)):
                torch.manual_seed(29)
                ent, rel, q = trainer._forward_batch(batch, return_pair_only=pair_only,
                                                     sparse_loss_targets=sparse)
                aux = trainer._last_auxiliary
                self.assertNotIn('expired_pair', aux)
                self.assertNotIn('expired_logp', aux)
                trace = {}
                total, metrics = trainer.loss_composer(ent, rel, q, dict(aux, loss_trace=trace))
                torch.testing.assert_close(metrics['post_objective'], metrics['entity_nll'], rtol=0, atol=0)
                torch.testing.assert_close(metrics['post_objective'], metrics['eval_nll'], rtol=0, atol=0)
                torch.testing.assert_close(total.detach(), metrics['post_objective'] + metrics['range_objective'])
                if pair_only and not sparse:
                    scores = aux['pair_ent_score'][aux['q_to_pair']]
                    terms = []
                    for idx_q, (score, (s, r, o, _)) in enumerate(zip(scores, q.tolist())):
                        same_q = (q[:, 0] == s) & (q[:, 1] == r) & (q[:, 2] != o)
                        other_true = set(q[same_q, 2].tolist())
                        ids = [c for c in range(ds.num_nodes) if c not in other_true]
                        terms.append(torch.logsumexp(score[ids], 0) - score[o])
                    torch.testing.assert_close(trace['post'], torch.stack(terms).mean())
                comp = model.inductive_composer
                weights = (model.ent_decoder.eta_proj.weight, comp.query_proj.weight,
                           comp.context_proj.weight, comp.channel_out.weight,
                           comp.reliability_out.weight, comp.reliability_out.bias)
                grad = torch.autograd.grad(total, weights)
                self.assertTrue(all(g.isfinite().all() and g.norm() > 0 for g in grad))
                results.append((total.detach(), metrics['eval_nll'], metrics['range_objective'], grad))
            for result in results[1:]:
                torch.testing.assert_close(result, results[0], rtol=1e-6, atol=1e-8)

    def test_option_c_loss_and_base_diagnostics_agree_across_decoder_paths(self):
        ns = notebook_model()
        # Six distinct Same IDs exceed the five-slot budget even after merging channels.
        path = Path(self.root) / 'toy' / 'train.txt'
        path.write_text(''.join(f'0 0 {o} 10\n' for o in (1, 5, 6, 7, 8)) + path.read_text())
        ds = TKGDataset(**self.cfg)
        batch = ds.collate_fn([ds[1]])
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        cfg = ns['model_config']
        # Force residual facets while keeping repeated and simultaneous novel answers.
        cfg['inductive_kwargs'].update(max_facets=5)
        with torch.random.fork_rng():
            torch.manual_seed(17)
            model = ns['Model'].from_config(cfg, self.cfg, ds.num_nodes, ds.num_rels).double()
            trainer = Trainer(model, logger, cfg, dict(ns['train_config'], device='cpu'), self.cfg)
            results = []
            for pair_only, sparse in ((True, True), (True, False), (False, False)):
                torch.manual_seed(29)
                ent, rel, q = trainer._forward_batch(batch, return_pair_only=pair_only,
                                                     sparse_loss_targets=sparse)
                aux = trainer._last_auxiliary
                self.assertGreater(aux['query_trunc_tail_mass_mean'].item(), 0.)
                self.assertNotIn('ans_same_log_prob', aux)
                self.assertNotIn('same_facet_terms', aux)
                loss, parts = trainer.loss_composer(ent, rel, q, aux)
                self.assertEqual(parts['base_objective'].item(), 0.)
                torch.testing.assert_close(loss.detach(), parts['post_objective'] + parts['range_objective'])
                with_base = TKGLossComposer.from_config(dict(ns['train_config'], base_weight=1.0))
                b_loss, b_parts = with_base(ent, rel, q, aux)
                torch.testing.assert_close(b_loss - loss, parts['base_nll'])
                for key in ('entity_nll', 'eval_nll', 'range_objective', 'range_nll',
                            'standalone_base_nll', 'base_resp_nll', 'base_utilization'):
                    torch.testing.assert_close(parts[key], b_parts[key], rtol=0, atol=0, equal_nan=True)
                grads = torch.autograd.grad(loss, (model.ent_decoder.eta_proj.weight,
                                                   model.inductive_composer.history_proj.weight))
                results.append((parts['base_nll'], parts['eval_nll'], parts['standalone_base_nll'],
                                parts['base_resp_nll'], loss.detach(), grads))
            for result in results[1:]:
                torch.testing.assert_close(result, results[0], rtol=1e-6, atol=1e-8)

    def test_retrieval_audit_uses_one_pass_and_the_exact_filtered_ranks(self):
        (Path(self.root) / 'toy' / 'test.txt').write_text(
            '0 0 2 90\n0 0 3 90\n0 0 3 90\n0 0 5 100\n')
        ds = TKGDataset(mode='test', **self.cfg)
        batches = [ds.collate_fn([ds[i]]) for i in (1, 0)]
        answers = build_filter_answers_from_quads(ds.test_quads, raw_num_rels=ds.raw_num_rels,
                                                  add_inverse=ds.add_inverse)
        ns = notebook_model()
        cfg = ns['model_config']
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        with torch.random.fork_rng():
            torch.manual_seed(17)
            model = ns['Model'].from_config(cfg, self.cfg, ds.num_nodes, ds.num_rels)
            trainer = Trainer(model, logger, cfg, dict(ns['train_config'], device='cpu'), self.cfg)
            model.train()
            model.ent_decoder.eval()
            old = trainer._last_auxiliary = model.last_auxiliary = {}
            rank_batch = trainer.evaluator.rank_batch
            base_ranks = []

            def tagged_ranks(**kwargs):
                aux = trainer._last_auxiliary
                base = aux['comp_pair_ent_score'][aux['q_to_pair']]
                for quad, scores in zip(kwargs['target_quads'].tolist(), base, strict=True):
                    s, r, o, t = quad
                    allowed = [j for j in scores.argsort(descending=True, stable=True).tolist()
                               if j == o or j not in answers[0][s, r, t]]
                    base_ranks.append(allowed.index(o) + 1)
                # Different ranks for duplicate IDs expose a key-based join or a second ranking.
                ranks = rank_batch(**kwargs)
                return dict(ranks, ent_filter=torch.arange(1, len(kwargs['target_quads']) + 1))

            with patch.object(model, 'forward', wraps=model.forward) as forward, \
                 patch.object(trainer.evaluator, 'rank_batch', side_effect=tagged_ranks) as rank, \
                 redirect_stdout(io.StringIO()):
                metrics = trainer.test(batches, *answers, regime_dataset=ds, retrieval_audit=True)
                audit = report_retrieval(metrics, folder=self.root)
                self.assertEqual(forward.call_count, 2)
                self.assertEqual(rank.call_count, 2)
            self.assertTrue((Path(self.root) / 'queries.csv').is_file())
            for key in ('range_metrics', 'by_relation', 'facet_context', 'base_by_history'):
                self.assertTrue((Path(self.root) / (key + '.csv')).is_file())
            eligible = [r for r in audit['queries'] if r['eligible']]
            self.assertTrue(eligible)
            rr = next(r for r in audit['range_metrics'] if r['group'] == 'micro')
            self.assertEqual(rr['eligible'], len(eligible))
            self.assertAlmostEqual(rr['range_mrr'], sum(1 / r['range_rank'] for r in eligible) / len(eligible))
            for k in (1, 3, 10, 24):
                self.assertEqual(rr[f'recall@{k}'], sum(r['range_rank'] <= k for r in eligible) / len(eligible))
            rel = [r for r in audit['by_relation'] if r['group'] == 'micro']
            self.assertEqual({r['direction'] for r in rel}, {'forward', 'inverse'})
            self.assertEqual(sum(r['eligible'] for r in rel), len(eligible))
            self.assertEqual(sum(r['selected'] for r in rel), rr['selected'])
            for context in audit['facet_context']:
                if context['group'] == 'micro' and context['n']:
                    subset = [r for r in audit['queries'] if r['facet'] == (context['subset'] == 'facet_hit')]
                    self.assertEqual(len(subset), context['n'])
                    for key in ('alpha_base', 'base_rank'):
                        ref = sum(r[key] if key == 'alpha_base' else 1 / r[key] for r in subset) / len(subset)
                        self.assertAlmostEqual(context['alpha_base' if key == 'alpha_base' else 'base'], ref)
            report = metrics['regime_report']
            self.assertIs(audit['coverage'], report['coverage'])
            self.assertTrue(audit['coverage']['full'])
            self.assertIn('Full Test Split', audit['text'])
            self.assertEqual([r['base_rank'] for r in audit['queries']], base_ranks)
            self.assertEqual([r['post_rank'] for r in audit['queries']], [r['rank'] for r in report['records']])
            entries = audit['base_by_history']
            micro_history = [x for x in entries if x['group'] == 'micro']
            self.assertEqual(sum(x['n'] for x in micro_history), len(base_ranks))
            self.assertEqual(len(micro_history), 3)
            for row in micro_history:
                group = [q for q in audit['queries'] if q['subject_history'] == row['subject_history']]
                self.assertEqual(len(group), row['n'])
                self.assertEqual(row['small_n'], 0 < len(group) < 50)
                strata = [x for x in entries if x['subject_history'] == row['subject_history']]
                parts = [x for x in strata if x['group'] in HistoricalRegimeEvaluator.REGIME_ORDER and x['n']]
                macro = next(x for x in strata if x['group'] == 'macro')
                self.assertEqual(sum(x['n'] for x in parts), row['n'])
                if parts:
                    self.assertAlmostEqual(macro['base'], sum(x['base'] for x in parts) / len(parts))
                else:
                    self.assertTrue(math.isnan(macro['base']))
                if not group:
                    self.assertTrue(math.isnan(row['base']))
                    continue
                rr = torch.tensor([1 / q['base_rank'] for q in group], dtype=torch.double)
                self.assertAlmostEqual(row['base'], rr.mean().item())
                if len(group) > 1:
                    self.assertAlmostEqual(row['base_se'], rr.std().item() / math.sqrt(len(group)))
                else:
                    self.assertTrue(math.isnan(row['base_se']))
                for k in (1, 3, 10):
                    self.assertEqual(row[f'base_h{k}'], sum(q['base_rank'] <= k for q in group) / len(group))
                self.assertAlmostEqual(row['delta'], row['post'] - row['base'])
            self.assertEqual(audit['paired'][-1]['post'], report['macro_mrr'])
            micro = next(r for r in audit['paired'] if r['group'] == 'micro')
            self.assertEqual(micro['post'], metrics['entity']['filter']['mrr'])
            self.assertEqual(micro['post_se'], metrics['entity']['filter']['mrr_se'])
            self.assertAlmostEqual(micro['delta'], micro['post'] - micro['base'])
            with self.assertRaisesRegex(ValueError, 'out of order'):
                summarize_retrieval(audit['queries'][::-1], report, ds.raw_num_rels)
            with self.assertRaisesRegex(ValueError, 'Incomplete ent_answers'):
                trainer.test(batches, ent_answers={}, regime_dataset=ds, retrieval_audit=True)
            self.assertNotIn('_range_scores', vars(model.inductive_composer))
            self.assertTrue(model.training)
            self.assertFalse(model.ent_decoder.training)
            self.assertIs(trainer._last_auxiliary, old)
            self.assertIs(model.last_auxiliary, old)
            self.assertNotIn('_compose_facets', vars(model.inductive_composer))
            empty = trainer.test([], *answers, regime_dataset=ds, retrieval_audit=True)['retrieval_report']
            self.assertIn('Partial Test Evaluation', empty['text'])
            self.assertEqual(empty['coverage']['batches_skipped'], 2)
            self.assertTrue(all(math.isnan(item['post']) for item in empty['paired']))
            self.assertTrue(all(not item['n'] and math.isnan(item['base']) for item in empty['base_by_history']))
            self.assertTrue(all(math.isnan(item['range_mrr']) for item in empty['range_metrics']))

    def test_cached_forward_loss_and_gradients_match_rebuilt_targets(self):
        ns = notebook_model()
        ds = TKGDataset(**self.cfg)
        batch = ds.collate_fn([ds[1]])
        snap = batch[1][0]
        rebuilt = torch.stack((snap.edge_index[0], snap.edge_attr, snap.edge_index[1],
                               torch.full_like(snap.edge_attr, batch[5][0])), dim=1)
        reference = (*batch[:2], [rebuilt], *batch[3:])
        logger = SimpleNamespace(get_log_dir=lambda: self.root, log=lambda *args: None)
        cfg = ns['model_config']

        def run(trainer, data):
            with torch.random.fork_rng():
                torch.manual_seed(29)
                _, rel, q = trainer._forward_batch(data, return_pair_only=True, sparse_loss_targets=True)
                aux = trainer._last_auxiliary
                loss, parts = trainer.loss_composer(None, rel, q, aux)
                self.assertGreater(parts['range_supported_count'].item(), 0)
                loss.backward()
                grads = {k: p.grad for k, p in trainer.model.named_parameters()}
                return (rel, aux['ans_post_log_prob'], aux['comp_pair_ent_score'],
                        aux['range_scores'].logits, loss, parts, grads)

        with torch.random.fork_rng():
            torch.manual_seed(17)
            def make_trainer():
                model = ns['Model'].from_config(cfg, self.cfg, ds.num_nodes, ds.num_rels)
                return Trainer(model, logger, cfg, dict(ns['train_config'], device='cpu'), self.cfg)

            ref, current = make_trainer(), make_trainer()
            current.model.load_state_dict(ref.model.state_dict(), strict=True)
            evolve = ref.model.evolution.forward
            def keep_states(*args, **kwargs):
                return evolve(*args, **dict(kwargs, return_all=True))

            with patch.object(ref.model.evolution, 'forward', side_effect=keep_states):
                expected = run(ref, reference)
            _, q, unused, *_ = current._prepare_batch(batch)
            self.assertIsNone(unused)
            pairs, inverse = current.model._cached_pair_queries(q)
            masks = TrueAnswerMasker.cached_pair_answer_masks(q, inverse)
            again = ds.collate_fn([ds[1]])
            with patch.object(current.model.evolution, 'forward', wraps=current.model.evolution.forward) as evo:
                actual = run(current, again)
            self.assertIs(evo.call_args.kwargs['return_all'], False)
            self.assertEqual(len(current._quads_device_cache), 1)
            self.assertIs(current._prepare_batch(again)[1], q)
            self.assertIs(current.model._cached_pair_queries(q)[0], pairs)
            self.assertIs(TrueAnswerMasker.cached_pair_answer_masks(q, inverse), masks)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def test_truncation_keeps_probability_and_payload_aligned(self):
        truncate = WindowDiffusionIndex._truncate_by_mass
        groups = torch.tensor([1, 0, 0, 1])
        objects = torch.tensor([7, 3, 4, 8])
        rows, prob, tail, kept = truncate(groups, torch.tensor([1., 3., 1., 0.]), 3, 0., 1, objects)
        self.assertEqual(rows.tolist(), [0, 1])
        self.assertEqual(kept.tolist(), [3, 7])
        torch.testing.assert_close(prob, torch.ones(2))
        torch.testing.assert_close(tail, torch.tensor([0.25, 0., 0.]))
        for n in (0, 4):
            rows, prob, tail, kept = truncate(groups[:n], torch.zeros(n), 3, 0., 1, objects[:n])
            self.assertEqual((len(rows), len(prob), len(kept)), (0, 0, 0))
            torch.testing.assert_close(tail, torch.zeros(3))


class SharedRankingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / 'toy'
        path.mkdir()
        (path / 'stat.txt').write_text('5 2 4\n')
        (path / 'train.txt').write_text('0 0 1 0\n0 0 2 1\n')
        (path / 'test.txt').write_text('0 0 2 2\n0 0 3 2\n0 0 3 2\n0 0 1 3\n')
        self.ds = TKGDataset(dataset='toy', data_root=folder.name, mode='test',
                             add_inverse=False, max_global_len=1, history_len=1)
        self.batches = [self.ds.collate_fn([self.ds[i]]) for i in (1, 0)]
        self.answers = build_filter_answers_from_quads(self.ds.test_quads)
        self.messages = []
        logger = SimpleNamespace(get_log_dir=lambda: folder.name, log=lambda tag, msg: self.messages.append(msg))

        class FixedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scores = torch.nn.Parameter(torch.tensor([0., 1., 2., 3., 2.]))
                self.dropout = torch.nn.Dropout()
                self.times = []

            def forward(self, target_quads, target_time, **kwargs):
                if self.training or torch.is_grad_enabled():
                    raise RuntimeError('Expected no-grad evaluation')
                self.times.append(target_time)
                n = len(target_quads)
                return self.scores.expand(n, -1), self.scores[:2].expand(n, -1)

        self.model = FixedModel()
        self.model.dropout.eval()
        self.trainer = Trainer(self.model, logger, {}, dict(notebook_model()['train_config'], device='cpu'), {})

    def run_reports(self, batches):
        return self.trainer.test(iter(batches), *self.answers, regime_dataset=self.ds)

    def test_one_forward_per_snapshot_same_filtered_ranks_and_query_order(self):
        metrics = self.run_reports(self.batches)
        report = metrics['regime_report']
        self.assertEqual(self.model.times, [3, 2])
        self.assertTrue(self.model.training)
        self.assertFalse(self.model.dropout.training)
        self.assertTrue(report['coverage']['full'])
        self.assertEqual(report['coverage']['evaluated'], 4)
        self.assertEqual(report['coverage']['batches_skipped'], 0)
        # At t=2, answer 3 is filtered for 2. The tie with 4 favors 2.
        self.assertEqual([(x['t'], x['o'], x['rank'], x['regime']) for x in report['records']], [
            (3, 1, 4, 'repeat_out_window'), (2, 2, 1, 'repeat_in_window'),
            (2, 3, 1, 'new_tail'), (2, 3, 1, 'new_tail')])
        self.assertNotEqual(metrics['entity']['raw']['mrr'], metrics['entity']['filter']['mrr'])
        for key, value in metrics['entity']['filter'].items():
            self.assertEqual(report['groups']['all'][key], value)
        self.assertEqual(metrics['entity']['filter']['mrr'], 0.8125)
        self.assertAlmostEqual(metrics['entity']['filter']['mrr_se'], 0.1875)
        self.assertEqual(report['macro_mrr'], 0.75)
        self.assertTrue(math.isnan(report['by_regime']['unseen_pair']['mrr']))
        self.assertTrue(math.isnan(report['by_regime']['repeat_out_window']['mrr_se']))
        self.assertIn('0.812500', next(line for line in self.messages if line.startswith('all ')))
        self.assertIn('0.812500', next(line for line in self.messages if line.startswith('Entity Filter')))
        self.assertEqual(metrics['relation']['filter']['count'], 4)

    def test_partial_and_empty_loaders_report_coverage(self):
        report = self.run_reports(self.batches[:1])['regime_report']
        self.assertFalse(report['coverage']['full'])
        self.assertEqual(report['coverage']['skipped'], 3)
        self.assertEqual(report['coverage']['batches_skipped'], 1)
        self.assertIn('Partial Test Evaluation', HistoricalRegimeEvaluator.format_report(report))
        empty = self.run_reports([])
        self.assertTrue(math.isnan(empty['regime_report']['macro_mrr']))
        self.assertTrue(math.isnan(empty['entity']['filter']['mrr']))
        self.assertEqual(empty['regime_report']['coverage']['evaluated'], 0)

    def test_cached_snapshot_rejects_replaced_or_misaligned_targets(self):
        batch = self.batches[1]
        q = self.trainer._prepare_batch(batch)[1]
        changed = q.flip(0)
        replacement = (*batch[:2], [changed], *batch[3:])
        self.assertIs(self.trainer._prepare_batch(replacement)[1], changed)
        self.assertIs(self.trainer._prepare_batch(batch)[1], q)
        with self.assertRaisesRegex(ValueError, 'Snapshot mismatch'):
            self.run_reports([replacement])
        snapshot = batch[1][0]
        with patch.object(snapshot, 'edge_index', snapshot.edge_index.flip(1)):
            with self.assertRaisesRegex(ValueError, 'Snapshot mismatch'):
                self.run_reports([batch])
        self.assertEqual(self.model.times, [])

    def test_noncausal_and_duplicate_snapshots_fail_and_restore_mode(self):
        batch = self.batches[0]
        with self.assertRaisesRegex(ValueError, 'Non-causal'):
            self.run_reports([(*batch[:-1], [[batch[5][0]]])])
        self.assertEqual(self.model.times, [])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.run_reports([batch, batch])
        self.assertTrue(self.model.training)
        self.assertFalse(self.model.dropout.training)

    def test_standalone_calls_remain_available(self):
        metrics = self.trainer.test(self.batches, *self.answers)
        self.assertNotIn('regime_report', metrics)
        report = self.trainer.test_by_regime(self.batches, self.ds, self.answers[0], log_report=False)
        self.assertEqual(metrics['entity']['filter']['mrr'], report['groups']['all']['mrr'])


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
                                  self.mass, local)

    def test_range_layout_reuses_only_shapes_and_invalidates_changed_pairs(self):
        pairs = torch.tensor([[0, 0], [0, 1]])
        local = dict(row_s=torch.empty(0, dtype=torch.long), dst_s=torch.empty(0, dtype=torch.long))
        layout = {}
        role = dict(self.role, _range_layout=layout)

        def score(query):
            return RangeScores(pairs, role, 6, query, self.keys, self.mass, local)

        first = score(self.query[:2])
        sizes = layout['sizes']
        second = score(self.query[1:3])
        self.assertIs(sizes, layout['sizes'])
        self.assertFalse(torch.equal(first.logits, second.logits))
        pairs[0, 1] = 1
        changed = score(self.query[:2])
        self.assertIsNot(sizes, layout['sizes'])
        self.assertEqual(changed.logits.numel(), 2)

    def test_packed_range_partitions_and_gradients(self):
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            pairs = torch.tensor([[0, 1], [0, 0], [0, 2], [0, 0]], device=device)
            role = {k: v.to(device) for k, v in self.role.items()}
            empty = torch.empty(0, device=device, dtype=torch.long)
            scores = RangeScores(pairs, role, 6, self.query[:4].to(device), self.keys.to(device),
                                 self.mass.to(device), dict(row_s=empty, dst_s=empty))
            # Empty relation, a fully filtered row and high dynamic range.
            v = torch.tensor([300., -300., 299., -torch.inf, -torch.inf, -torch.inf, 2.],
                             device=device, dtype=torch.double, requires_grad=True)
            actual = scores.log_partitions(v)
            expected = torch.stack((v[6], v[:3].logsumexp(0), v[3], v[3]))
            torch.testing.assert_close(actual, expected)
            g, = torch.autograd.grad(actual[:2].sum(), v)
            torch.testing.assert_close(g, torch.autograd.grad(expected[:2].sum(), v)[0])

    def test_selection_precedes_truncation(self):
        rows, indices, weights, tail = self.scores.select(1, 0.05)
        self.assertEqual(dict(zip(rows.tolist(), self.role['u_dst'][indices].tolist())), {1:2, 2:1, 4:3})
        self.assertTrue(tail[[0, 3]].isnan().all())
        torch.testing.assert_close(weights, torch.ones_like(weights))
        expected = (self.keys[:, 0][:3] * 5).softmax(0)
        torch.testing.assert_close(tail[1], 1 - expected[1])
        rows, indices, weights, _ = self.scores.select(3, 0.)
        ordered = torch.zeros(3).scatter(0, indices[rows == 1], weights[rows == 1])
        torch.testing.assert_close(ordered, expected)
        self.assertTrue(weights.requires_grad)

    def test_option_c_population_consistent_range_loss_and_gradients_ignore_p81_metadata(self):
        # 1/1, 3/4 and 0/1 supported rows. Option C normalizes by total snapshot rows N_t.
        batches = [
            ([2], [2], [True], 1),
            ([1, 1, 1, 4], [3, 3, 2, 3], [True, True, False, True], 3),
            ([0], [4], [True], 0),
        ]
        loss = TKGLossComposer()
        terms = []
        for pairs, targets, novel, count in batches:
            q = torch.tensor([[p, 0, o, 1] for p, o in zip(pairs, targets)])
            rel = torch.zeros(len(q), 3)
            aux = dict(range_scores=self.scores, q_to_pair=torch.tensor(pairs),
                       retrieval_novel=torch.tensor(novel), pair_ent_score=torch.zeros(5, 6).log_softmax(-1))
            total, parts = loss(None, rel, q, aux)
            self.assertEqual(parts['range_supported_count'].item(), count)
            trace = {}
            extra = dict(aux, range_train_mean=0., range_eligible=~aux['retrieval_novel'], loss_trace=trace)
            traced, _ = loss(None, rel, q, extra)
            torch.testing.assert_close(traced, total, rtol=0, atol=0)
            if count:
                scale = count / len(q)
                torch.testing.assert_close(parts['range_objective'], parts['range_nll'] * scale)
                torch.testing.assert_close(trace['range_objective'], parts['range_nll'] * scale)
                terms.append(total - parts['predictive'])
            else:
                self.assertIsNone(trace['range_objective'])
                self.assertTrue(parts['range_nll'].isnan())
                self.assertEqual(parts['range_objective'].item(), 0.)
                torch.testing.assert_close(total, parts['predictive'], rtol=0, atol=0)
        logits = self.query @ self.keys[:3].T
        first = (logits[2].logsumexp(0) - logits[2, 1]) * (1 / 1)
        second = (2 * (logits[1, [0, 2]].logsumexp(0) - logits[1, 2]) / 3) * (3 / 4)
        reference = (first + second) / len(batches)
        value = sum(terms) / len(batches)
        torch.testing.assert_close(value, reference)
        params = (self.query, self.keys)
        torch.testing.assert_close(torch.autograd.grad(value, params), torch.autograd.grad(reference, params))

    def test_range_audit_distinguishes_raw_rank_cap_and_prefix_without_rescoring(self):
        self.scores.selection_trace = []
        rows, idx, _, _ = self.scores.select(2, 0.05)
        selected = rows, self.role['u_dst'][idx]
        # Query 1 has logits [-5, 5, 0]. Object 3 is in top-2, lost to the mass cut.
        # Query 2 reverses their order. Relations are packed in a different order.
        features = _range(dict(scores=self.scores, pool=selected), dict(range_selected_pairs=selected),
                          torch.tensor([1, 1, 1, 1, 2, 3, 4]), torch.tensor([2, 3, 1, 3, 1, 5, 2]))
        self.assertEqual(features['range_rank'][:5].tolist(), [1, 2, 3, 2, 1])
        self.assertTrue(features['range_rank'][5:].isnan().all())
        self.assertEqual(features['cap_hit'].tolist(), [True, True, False, True, True, False, False])
        self.assertEqual(features['selected'].tolist(), [True, False, False, False, True, False, False])
        expected = torch.tensor([-5., 5., 0.]).softmax(0)
        torch.testing.assert_close(features['range_entropy'][0], -(expected * expected.log()).sum())
        torch.testing.assert_close(features['retained_mass'][0], expected[1])

    def test_range_audit_ties_keep_native_cap_and_id_order_for_raw_ranks(self):
        role = dict(u_rel=torch.zeros(30, dtype=torch.long), u_dst=torch.arange(1, 31),
                    avail_rel_mask=torch.tensor([True]))
        empty = torch.empty(0, dtype=torch.long)
        scores = RangeScores(torch.tensor([[0, 0]]), role, 31, torch.zeros(1, 1),
                             torch.ones(30, 1), torch.ones(30), dict(row_s=empty, dst_s=empty))
        scores.selection_trace = []
        rows, indices, _, _ = scores.select(24, 0.)
        selected = (rows, role['u_dst'][indices])
        ids = torch.arange(1, 31)
        features = _range(dict(scores=scores, pool=selected), dict(range_selected_pairs=selected),
                          torch.zeros_like(ids), ids)
        torch.testing.assert_close(features['range_rank'], ids.float())
        torch.testing.assert_close(features['cap_hit'], torch.isin(ids, selected[1]))
        self.assertEqual(features['selected'].sum().item(), 24)
        torch.testing.assert_close(features['retained_mass'], torch.full((30,), 24 / 30))

    def test_native_gate_and_concentration_use_sorted_active_pairs_and_exclude_absent_channels(self):
        bundle = dict(active_pairs=torch.tensor([2, 0]),
                      tier_weights=torch.tensor([[.6, 0., 0., 0., .4], [.3, .7, 0., 0., 0.]]),
                      channel_valid=torch.tensor([[False, False, False, True], [True, False, False, False]]),
                      channel_kappa=torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]]))
        features = _gate_context(bundle, torch.tensor([1, 0, 2, 2]), torch.zeros(3, 9))
        torch.testing.assert_close(features['alpha_base'], torch.tensor([1., .3, .6, .6]))
        self.assertTrue(features['kappa_range'][:2].isnan().all())
        self.assertEqual(features['kappa_range'][2:].tolist(), [4., 4.])
        self.assertEqual(features['kappa_same'][1].item(), 5.)
        self.assertTrue(features['kappa_peer'].isnan().all())

    def test_filtered_loss_before_cut_and_missing_targets(self):
        # Object 3 is outside top-1, 2 is another true answer (repeat outside K),
        # 5 is absent from support, and subject 4 has no eligible candidate.
        q, o = torch.tensor([1, 1, 1, 0]), torch.tensor([3, 2, 5, 4])
        novel = torch.tensor([True, False, True, True])
        loss, count = TKGLossComposer._range_nll(self.scores, q, o, novel)
        self.assertEqual(count, 1)
        expected = math.log1p(math.exp(-5))
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        self.assertEqual(self.keys.grad[1].item(), 0)
        for tensor in (self.query, self.keys):
            self.assertTrue(tensor.grad.isfinite().all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)
        self.assertIsNone(self.mass.grad)
        empty = torch.zeros_like(novel)
        self.assertEqual(TKGLossComposer._range_nll(self.scores, q, o, empty), (None, 0))

    def test_p5_ineligible_rows_do_not_dilute_value_or_gradients(self):
        # Same two eligible answers sharing one pair. Add a repeat in another
        # pair and an unsupported novel answer, leaving the filtered logits intact.
        q = torch.tensor([1, 1, 2, 3])
        o = torch.tensor([2, 3, 1, 5])
        novel = torch.tensor([True, True, False, True])
        short, n_short = TKGLossComposer._range_nll(self.scores, q[:2], o[:2], novel[:2])
        full, n_full = TKGLossComposer._range_nll(self.scores, q, o, novel)
        self.assertEqual((n_short, n_full), (2, 2))
        expected = (math.log1p(math.exp(-10)) + math.log1p(math.exp(-5))) / 2
        self.assertAlmostEqual(full.item(), expected, places=6)
        torch.testing.assert_close(full, short)
        params = (self.query, self.keys)
        grad_short = torch.autograd.grad(short, params, retain_graph=True)
        grad_full = torch.autograd.grad(full, params)
        for a, b in zip(grad_short, grad_full):
            torch.testing.assert_close(b, a)

    def test_p5_counts_duplicate_rows_and_rows_without_negatives(self):
        # Pair 1 has two copies of object 3 and a simultaneous repeat of 2.
        # Pair 4 has no negatives. Its zero NLL still contributes to the count.
        q = torch.tensor([1, 1, 1, 4, 3])
        o = torch.tensor([3, 3, 2, 3, 5])
        novel = torch.tensor([True, True, False, True, True])
        loss, count = TKGLossComposer._range_nll(self.scores, q, o, novel)
        self.assertEqual(count, 3)
        self.assertAlmostEqual(loss.item(), 2 * math.log1p(math.exp(-5)) / 3, places=6)
        self.assertEqual(TKGLossComposer._range_nll(self.scores, q[-1:], o[-1:], novel[-1:]), (None, 0))
        self.assertEqual(TKGLossComposer._range_nll(self.scores, q[:0], o[:0], novel[:0]), (None, 0))

    def test_no_negatives(self):
        loss, count = TKGLossComposer._range_nll(
            self.scores, torch.tensor([4]), torch.tensor([3]), torch.tensor([True]))
        self.assertEqual(count, 1)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(self.query.grad.isfinite().all())

    def test_range_is_pure_neural_and_preserves_prior_only_ablation(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](num_rels=2, dim=8).eval()
            role = dict(u_rel=torch.zeros(3, dtype=torch.long), u_dst=torch.tensor([1, 2, 3]),
                        avail_rel_mask=torch.tensor([True, False]), rd_inv=torch.arange(3), n_u=3)
            empty = torch.empty(0, dtype=torch.long)
            local = dict(row_s=empty, dst_s=empty)
            ent = torch.ones(4, 8)
            lag_step = torch.zeros(3, dtype=torch.long)
            args = (torch.tensor([[0, 0]]), role, local, torch.tensor([100., 0.5, 0.]),
                    lag_step, ent, ent[:2], ent[:1], comp.history_proj.role_query(ent[:1], ent[:1]))
            src = torch.tensor([2, 2, 1])
            scores = comp._range_scores(*args, src=src)
            # Identical entities, lags, and subject prototypes yield identical neural logits regardless of mass ratio 100 vs 0.5.
            torch.testing.assert_close(scores.logits[0], scores.logits[1])
            self.assertTrue(torch.isneginf(scores.logits[2]))
            comp.use_exponential_tilting = False
            prior = comp._range_scores(*args, src=src)
            torch.testing.assert_close(prior.logits.exp(), args[3])

    def test_range_subject_prototype_is_event_weighted_and_differentiable(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](num_rels=2, dim=8).eval()
            # Same target under two relations. Subject 4 occurs twice in (0,1).
            src = torch.tensor([4, 6, 5, 4, 7])
            role = dict(u_rel=torch.tensor([0, 0, 1]), u_dst=torch.tensor([1, 2, 1]),
                        avail_rel_mask=torch.tensor([True, True]), n_u=3,
                        rd_inv=torch.tensor([0, 2, 0, 0, 1]))
            empty = torch.empty(0, dtype=torch.long)
            ent = torch.nn.Parameter(torch.eye(8) * math.sqrt(8))
            rel = ns['spherical_project'](torch.randn(2, 8))
            weights = torch.tensor([0.25, 1., 0.75, 0.75, 0.75], requires_grad=True)
            with patch.object(ns['history_ops'], 'RangeScores', wraps=RangeScores) as pack:
                scores = comp._range_scores(
                    torch.tensor([[0, 0], [3, 1]]), role, dict(row_s=empty, dst_s=empty),
                    weights, torch.tensor([1, 1, 0, 0, 0]), ent, rel, ent[[0, 3]],
                    comp.history_proj.role_query(ent[[0, 3]], rel),
                    src=src)
            packed_q, packed_k = pack.call_args.args[3:5]
            self.assertEqual(packed_q.shape, (2, comp.dim))
            self.assertEqual(packed_k.shape, (3, comp.dim))
            with torch.no_grad():
                lag = comp.lag_emb.weight
                # Independent event-by-event reference, before pooling by (r,o).
                wt, ws = comp.history_proj.weight[:, 40:].split(8, dim=1)
                def event(s, t):
                    return ent[s] + ws.T @ ((ws @ ent[s]) * (wt @ lag[t]).tanh())
                prototypes = torch.stack((
                    (0.25 * event(4, 1) + 0.75 * event(5, 0) + 0.75 * event(4, 0)) / 1.75,
                    event(7, 0), event(6, 1),
                ))
                means = torch.stack(((0.25 * lag[1] + 1.5 * lag[0]) / 1.75, lag[0], lag[1]))
                base = ent[[1, 2, 1]]
                z = comp.kernel_potential(prototypes + means)
                tangent = z - (z * base).mean(1, keepdim=True) * base
                key = (base + tangent) / (1 + tangent.square().mean(1, keepdim=True)).sqrt()
                radius = math.sqrt(comp.dim)
                direction = p3_reference(comp, rel, ent[[0, 3]])
                self.assertEqual(comp.range_query.weight.shape, (comp.dim, comp.dim))
                query = direction @ comp.range_query.weight.T + comp.range_query.bias
                torch.testing.assert_close(packed_q, query)
                torch.testing.assert_close(packed_k, key)
                rows = torch.tensor([0, 0, 1])
                expected = (key * query[rows]).sum(1) / radius
                torch.testing.assert_close(scores.logits, expected)
            loss, count = TKGLossComposer._range_nll(
                scores, torch.tensor([0]), torch.tensor([1]), torch.tensor([True]))
            self.assertEqual(count, 1)
            grad_ent, grad_w = torch.autograd.grad(loss, (ent, weights))
            self.assertTrue(torch.isfinite(grad_ent).all() and torch.isfinite(grad_w).all())
            self.assertGreater(grad_ent[4].norm().item(), 0)
            self.assertGreater(grad_ent[5].norm().item(), 0)
            # The subject Jacobian now depends on the lag of each event.
            self.assertFalse(torch.allclose(grad_ent[5], 0.75 * grad_ent[4]))
            self.assertEqual(grad_ent[6].norm().item(), 0)
            self.assertEqual(grad_w[1].item(), 0)
            # Same lag expectation derivative; distinct gradients require subject content.
            self.assertNotEqual(grad_w[2].item(), grad_w[3].item())

    def test_shared_potential_affine_bias_radius_and_tangent_gradient(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(11)
            comp = ns['InductiveRepresentationComposer'](2, 8).double().eval()
            ent = ns['spherical_project'](torch.randn(4, 8, dtype=torch.double))
            zero = torch.zeros_like(ent)
            first, _, last = comp.kernel_potential
            offset = last.weight @ torch.nn.functional.gelu(first.bias) + last.bias
            expected = ns['spherical_retract'](ent, offset.expand_as(ent))
            torch.testing.assert_close(comp._condition_key(ent, zero), expected)
            ctx = torch.randn_like(ent, requires_grad=True)
            out = comp._condition_key(ent, ctx)
            self.assertEqual(out.shape, ent.shape)
            torch.testing.assert_close(out.norm(dim=1), ent.norm(dim=1))
            self.assertTrue(((out * ent).sum(1) > 0).all())
            self.assertTrue(torch.autograd.gradcheck(lambda h: comp._condition_key(ent, h), ctx))
            grads = torch.autograd.grad(out.sum(), (first.bias, last.bias))
            for grad in grads:
                self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_condition_key_projects_once_without_renormalizing(self):
        ns = notebook_model()
        comp = ns['InductiveRepresentationComposer'](2, 8).double()
        entity = ns['spherical_project'](torch.eye(8, dtype=torch.double))
        context = torch.ones_like(entity)
        with patch.dict(ns, {name: unittest.mock.Mock(wraps=ns[name]) for name in
                             ('spherical_project', 'spherical_retract', 'tangent_project')}):
            comp._condition_key(entity, context)
            ns['spherical_retract'].assert_called_once()
            ns['tangent_project'].assert_called_once()
            ns['spherical_project'].assert_not_called()

    def test_role_gradients_use_only_subject_and_relation_without_bias(self):
        ns = notebook_model()
        comp = ns['InductiveRepresentationComposer'](2, 8).double()
        layer = comp.history_proj
        inputs = torch.randn(2, 4, 8, dtype=torch.double, requires_grad=True)
        grad, bias, features = torch.autograd.grad(
            layer.role_query(*inputs).sum(), (layer.weight, layer.bias, inputs), allow_unused=True)
        self.assertIsNone(bias)
        self.assertTrue(features.isfinite().all() and features.norm() > 0)
        self.assertEqual([i for i, g in enumerate(grad.split(8, dim=1)) if g.count_nonzero()], [0, 2])

    def test_same_persistence_incidence_order_duplicates_and_observation_mask(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](2, 8, max_history_len=4).double()
            rel = torch.randn(2, 8, dtype=torch.double)
            # Same ids are non-contiguous. The last row is Cross and overlaps id 2.
            group = dict(n_s=4, rd_inv=torch.tensor([2, 0, 2, 2, 2]),
                         u_row=torch.tensor([0, 1, 0]), local_lags=torch.tensor([1, 0, 1, 2, 0]))
            qr = torch.tensor([1, 0])
            ids, h = comp._same_persistence(group, qr, rel, 3)
            self.assertEqual(ids.tolist(), [0, 2])
            table = comp.lag_emb.weight
            x = rel.new_tensor([[1, 0, 0, 0], [0, 1, 1, 0]])
            obs = rel.new_tensor([1, 1, 1, 0])
            layer = comp.history_proj
            expected = torch.nn.functional.gelu(
                rel[1] @ layer.weight[:, :8].T + layer.bias
                + (obs @ table) @ layer.weight[:, 8:16].T
                + (x @ table) @ layer.weight[:, 40:48].T
            )
            torch.testing.assert_close(h, expected)
            _, longer = comp._same_persistence(group, qr, rel, 4)
            self.assertFalse(torch.allclose(h, longer))
            grad, = torch.autograd.grad(h.sum(), table)
            torch.testing.assert_close(grad[3], torch.zeros_like(grad[3]))
            self.assertTrue((grad[:3].norm(dim=1) > 0).all())

    def test_same_state_drives_facet_and_gate_including_singleton(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                2, 8, use_peer_bridge=False, use_cross_channel=False, use_range_basis=False,
                uncompressed_facets=True,
            ).double().eval()
            ent = ns['spherical_project'](torch.randn(6, 8, dtype=torch.double))
            rel = ent[:2]
            hist = [SimpleNamespace(edge_index=torch.tensor([[0, 3], [o, 4]]),
                                    edge_attr=torch.zeros(2, dtype=torch.long)) for o in (1, 2)]
            log_k = ent.new_tensor([[0.25, 0.75], [0.5, 0.5]]).log()
            pairs = torch.tensor([[0, 0], [3, 0], [5, 0]])
            native = comp._same_persistence
            states, gates = [], []
            def capture(*args):
                ids, h = native(*args)
                states.append(h)
                return ids, h
            hook = comp.context_proj.register_forward_pre_hook(lambda mod, args: gates.append(args[0]))
            try:
                with patch.object(comp, '_same_persistence', new=capture):
                    _, _, bundle, _ = comp(ent, rel, log_k, hist, pairs)
            finally:
                hook.remove()
            h, = states
            gate_in, = gates
            self.assertEqual(h.shape, (3, 8))
            self.assertEqual(sorted(bundle['active_pairs'].tolist()), [0, 1])
            two = bundle['active_pairs'].tolist().index(0)
            single = bundle['active_pairs'].tolist().index(1)
            order = bundle['facet_ent_id'][two].argsort()
            p = bundle['facet_log_alpha'][two, order].exp() / bundle['tier_weights'][two, 1]
            lag = comp.lag_emb.weight
            lag_mean = 0.25 * lag[1] + 0.75 * lag[0]
            torch.testing.assert_close(gate_in[0, 1],
                                       p @ (ent[[1, 2]] + lag[[1, 0]] + h[:2]) + comp.scale_emb.weight[0])
            torch.testing.assert_close(gate_in[1, 1], ent[4] + lag_mean + h[2] + comp.scale_emb.weight[0])
            # Gate cancels out of the conditional score. The singleton must
            # still send a gradient to its state via the gate itself.
            log_odds = bundle['facet_log_alpha'][two, 0] - bundle['facet_log_alpha'][two, 1]
            facet_grad, = torch.autograd.grad(log_odds, h, retain_graph=True)
            # tier_weights is a detached diagnostic. With only Base and Same
            # active the singleton log mixture weight is exactly log P(Same).
            gate_grad, = torch.autograd.grad(bundle['facet_log_alpha'][single, 0], h)
            self.assertTrue((facet_grad[:2].norm(dim=1) > 0).all())
            self.assertGreater(gate_grad[2].norm().item(), 0)
            torch.testing.assert_close(gate_grad[:2], torch.zeros_like(gate_grad[:2]))

    def test_role_context_distinguishes_joint_assignments_with_equal_marginals(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](2, 8).double()
            ent = torch.randn(5, 8, dtype=torch.double, requires_grad=True)
            role = dict(rd_inv=torch.tensor([0, 0, 1, 1, 2]), n_u=3)
            w = ent.new_tensor([1., 1., 1., 1., 0.], requires_grad=True)
            src, lag = torch.tensor([0, 1, 1, 0, 3]), torch.tensor([0, 1, 0, 1, 0])
            mass, proto, mean = comp._role_context(role, w, lag, ent, src)
            torch.testing.assert_close(mass, w.new_tensor([2., 2., 0.]))
            torch.testing.assert_close(mean[0], mean[1])
            self.assertFalse(torch.allclose(proto[0], proto[1]))
            torch.testing.assert_close(proto[2], torch.zeros_like(proto[2]))
            torch.testing.assert_close(mean[2], torch.zeros_like(mean[2]))
            perm = torch.tensor([2, 4, 3, 1, 0])
            changed = dict(role, rd_inv=role['rd_inv'][perm])
            _, perm_proto, perm_mean = comp._role_context(changed, 5 * w[perm], lag[perm], ent, src[perm])
            torch.testing.assert_close(perm_proto, proto)
            torch.testing.assert_close(perm_mean, mean)
            grads = torch.autograd.grad(proto[0].sum(), (comp.lag_emb.weight,
                                        comp.history_proj.weight, ent, w))
            self.assertTrue(all(g.isfinite().all() for g in grads))
            self.assertTrue((grads[0][:2].norm(dim=1) > 0).all())
            self.assertTrue(all(g.norm() > 0 for g in grads[1][:, 40:].split(8, 1)))
            self.assertTrue((grads[2][:2].norm(dim=1) > 0).all())
            self.assertGreater(grads[3][:2].norm().item(), 0)

    def test_range_and_facets_reuse_one_role_context(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](2, 8).eval()
            snap = SimpleNamespace(edge_index=torch.tensor([[0, 3, 4], [1, 2, 2]]),
                                   edge_attr=torch.tensor([0, 0, 0]))
            ent = torch.eye(5, 8) * math.sqrt(8)
            with patch.object(comp, '_role_context', wraps=comp._role_context) as build, \
                 patch.object(comp, '_range_scores', wraps=comp._range_scores) as score, \
                 patch.object(comp, '_compose_facets', wraps=comp._compose_facets) as compose:
                comp(ent, ent[:2], torch.zeros(2, 1), [snap], torch.tensor([[0, 0]]))
            build.assert_called_once()
            self.assertIs(score.call_args.kwargs['role_context'], compose.call_args.kwargs['role_context'])

    @torch.no_grad()
    def test_directed_event_multiplicity_and_inverse_edges(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(23)
            ratk = ns['GlobalRelationDynamics'](raw_num_rels=2, dim=8).double()
            ent, rel = ns['spherical_project'](torch.randn(2, 4, 8, dtype=torch.double))
            def graph(ids, src, dst):
                return SimpleNamespace(edge_index=torch.tensor([src, dst]), edge_attr=torch.tensor(ids))
            one = graph([0], [0], [1])
            both = graph([0, 2], [0, 1], [1, 0])
            twice = graph([0, 0], [0, 0], [1, 1])
            u, active = ratk._events(ent, rel, [one, both, twice])
            self.assertEqual(active[:, 0].tolist(), [True, False, True, False])
            torch.testing.assert_close(u[:, 0], u[:, 1])
            torch.testing.assert_close(u[:, 2].expm1(), 2*u[:, 0].expm1())
            for r, a, b in [(0, 0, 1), (2, 1, 0)]:
                x, _ = ns['relation_log_map'](rel[r], ent[a])
                y, _ = ns['relation_log_map'](rel[r], ent[b])
                event = torch.nn.functional.softplus(ratk.subject_proj(x) * ratk.object_proj(y))
                torch.testing.assert_close(u[r, 0], event.log1p())

    @torch.no_grad()
    def test_equal_same_potentials_ignore_kernel_mass_in_logits(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, use_peer_bridge=False, use_range_basis=False,
                use_cross_channel=False, uncompressed_facets=True,
            ).eval()
            layer = comp.kernel_potential[-1]
            layer.weight = torch.nn.Parameter(torch.zeros_like(layer.weight))
            history = [SimpleNamespace(edge_index=torch.tensor([[0], [dst]]),
                                       edge_attr=torch.tensor([0])) for dst in (1, 2)]
            ent = ns['spherical_project'](torch.randn(3, 8))
            rel = ns['spherical_project'](torch.randn(2, 8))
            log_kernel = torch.tensor([[0.1, 0.9], [0.5, 0.5]]).log()
            ent = ent[[0, 1, 1]]
            _, _, bundle, _ = comp(ent, rel, log_kernel, history, torch.tensor([[0, 0]]))
            self.assertEqual(sorted(bundle['facet_ent_id'][0].tolist()), [1, 2])
            # Equal neural scores give equal probabilities despite the 1:9 mass ratio.
            probs = bundle['facet_log_alpha'][0].exp()
            expected = torch.full_like(probs, 0.5)
            torch.testing.assert_close(probs, bundle['tier_weights'][0, 1] * expected)

    @torch.no_grad()
    def test_multiplicative_fusion_uses_native_base_eta_and_masks_missing_channels(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, use_peer_bridge=False, use_range_basis=False,
                use_cross_channel=False,
            ).eval()
            decoder = ns['ConvTransE'](embedding_dim=8).eval()
            snapshot = SimpleNamespace(edge_index=torch.tensor([[0], [1]]),
                                       edge_attr=torch.tensor([0]))
            ent = ns['spherical_project'](torch.randn(3, 8))
            rel = ns['spherical_project'](torch.randn(2, 8))
            inputs = []
            hook = comp.context_proj.register_forward_pre_hook(
                lambda module, args: inputs.append(args[0]))
            try:
                _, _, bundle, _ = comp(
                    ent, rel, torch.zeros(2, 1), [snapshot],
                    torch.tensor([[0, 0], [2, 0]]), decoder.encode_pair_representations,
                )
            finally:
                hook.remove()
            # Only pair 0 is active, with one Same message at lag zero.
            self.assertEqual(bundle['active_pairs'].tolist(), [0])
            eta = bundle['precomputed_eta_comp'][0]
            alpha = bundle['tier_weights'][0]
            base = eta + comp.scale_emb.weight[4]
            x, = inputs
            self.assertEqual(x.shape, (1, 5, 8))
            torch.testing.assert_close(x[0, 0], base)
            torch.testing.assert_close(x[0, 2:], torch.zeros(3, 8))
            for layer in (comp.query_proj, comp.context_proj, comp.reliability_out):
                self.assertIsNotNone(layer.bias)
                self.assertEqual(layer.in_features, 8)
            q = comp.query_proj(eta)
            z = comp.context_proj(x[0])
            hidden = torch.nn.functional.gelu(q * z)
            params = comp.channel_out(hidden)
            rho = comp.reliability_out(hidden[0] * hidden[1]).sigmoid().squeeze(-1)
            torch.testing.assert_close(alpha[:2], torch.stack((1 - rho, rho)))
            torch.testing.assert_close(alpha[2:], torch.zeros(3))
            torch.testing.assert_close(bundle['channel_kappa'][0], torch.nn.functional.softplus(params[1:, 1]))

    @torch.no_grad()
    def test_range_uses_shared_role_while_peer_and_gate_use_projected_base(self):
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
            with patch.object(comp, '_compose_query', wraps=comp._compose_query) as contexts, \
                 patch.object(comp, '_range_scores', wraps=comp._range_scores) as score, \
                 patch.object(comp, '_compose_facets', wraps=comp._compose_facets) as compose:
                sub, _, bundle, _ = comp(ent, rel, torch.zeros(2, 1), [snapshot],
                                         torch.tensor([[0, 0]]), lambda sub, relation: eta)
            wr, _, wh, _, we, _, _ = comp.history_proj.weight.split(8, dim=1)
            role = (sub @ wh.T) * (rel[:1] @ wr.T).tanh()
            msg = comp.global_object_proj(contexts.call_args.args[3])
            target = role + msg * (comp.global_object_gate(role) * msg).sigmoid()
            expected = eta + target @ we
            projected = expected - expected[:, 1:2] * torch.eye(8)[1:2]
            torch.testing.assert_close(score.call_args.args[-1], role)
            torch.testing.assert_close(bundle['precomputed_eta_comp'], expected)
            torch.testing.assert_close(compose.call_args.kwargs['eta_perp'], projected)
            torch.testing.assert_close(compose.call_args.kwargs['eta_tilt'],
                                       projected / (1 + projected.square().sum(-1, keepdim=True)).sqrt())

    def test_p92_full_base_logits_and_gradients_without_history(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(29)
            comp = ns['InductiveRepresentationComposer'](2, 8).double().eval()
            decoder = ns['ConvTransE'](embedding_dim=8).double().eval()
            ent = ns['spherical_project'](torch.randn(7, 8, dtype=torch.double))
            rel = ns['spherical_project'](torch.randn(2, 8, dtype=torch.double))
            pairs = torch.tensor([[0, 0], [0, 1], [3, 1]])
            sub, relation, bundle, diag = comp(ent, rel, rel.new_empty(2, 0), [], pairs,
                                                decoder.encode_pair_representations)
            self.assertIs(diag['entity_state'], ent)
            post, base = decoder.forward_facets(sub, relation, ent, bundle)
            layer = comp.history_proj
            wr, _, wh, _, we, _, _ = layer.weight.split(8, dim=1)
            # Independent candidate-side formula for all entities, including absent targets.
            role = (sub @ wh.T) * (relation @ wr.T).tanh()
            conv = decoder.encode_pair_representations(sub, relation)
            ref = (conv @ ent.T + role @ (ent @ we.T).T) / math.sqrt(8)
            torch.testing.assert_close(base, ref, rtol=1e-10, atol=1e-12)
            torch.testing.assert_close(post, ref.log_softmax(-1))
            targets = torch.tensor([6, 5, 4])
            params = (layer.weight, decoder.eta_proj.weight)
            actual = torch.autograd.grad(torch.nn.functional.cross_entropy(base, targets), params)
            expected = torch.autograd.grad(torch.nn.functional.cross_entropy(ref, targets), params)
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
            self.assertEqual([i for i, g in enumerate(actual[0].split(8, dim=1)) if g.count_nonzero()],
                             [0, 2, 4])  # W_r, W_h and W_e only
            self.assertGreater(actual[1].norm().item(), 0.)

    def test_range_reuses_role_and_bypasses_base_decoder(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(41)
            comp = ns['InductiveRepresentationComposer'](2, 8, role_facets=4).double().train()
            decoder = ns['ConvTransE'](embedding_dim=8).double().eval()
            ent = ns['spherical_project'](torch.randn(7, 8, dtype=torch.double))
            rel = ns['spherical_project'](torch.randn(2, 8, dtype=torch.double))
            # Subject 0 has no local edges. Only objects 1, 2 and 3 are in Range.
            history = [SimpleNamespace(edge_index=torch.tensor([[4, 4, 5], [1, 2, 3]]),
                                       edge_attr=torch.zeros(3, dtype=torch.long))]
            linear = comp.history_proj
            with patch.object(comp, '_compose_query', wraps=comp._compose_query) as contexts, \
                 patch.object(linear, 'role_query', wraps=linear.role_query) as role, \
                 patch.object(comp, '_range_scores', wraps=comp._range_scores) as retrieve, \
                 patch.object(ns['history_ops'], 'RangeScores', wraps=RangeScores) as pack:
                sub, relation, bundle, diag = comp(ent, rel, rel.new_zeros(2, 1), history,
                                                   torch.tensor([[0, 0]]), decoder.encode_pair_representations)
            role.assert_called_once()
            eta = bundle['precomputed_eta_comp']
            shared = linear.role_query(sub, rel[:1])
            role_input = retrieve.call_args.args[-1]
            torch.testing.assert_close(role_input, shared)
            self.assertEqual(pack.call_args.args[3].shape, eta.shape)
            msg = comp.global_object_proj(contexts.call_args.args[3])
            conditioned = shared + msg * (comp.global_object_gate(shared) * msg).sigmoid()
            torch.testing.assert_close(eta, decoder.encode_pair_representations(sub, relation)
                                       + conditioned @ linear.weight[:, 32:40])
            scores = diag['range_scores']
            self.assertEqual(scores.rd_keys.tolist(), [1, 2, 3])
            loss, count = TKGLossComposer._range_nll(scores, torch.tensor([0]), torch.tensor([2]),
                                                      torch.tensor([True]))
            self.assertEqual(count, 1)
            role_grad, base_grad, *decoder_grads = torch.autograd.grad(
                loss, (role_input, eta, *decoder.parameters()), allow_unused=True, retain_graph=True)
            self.assertIsNone(base_grad)
            self.assertTrue(all(g is None for g in decoder_grads))
            self.assertTrue(role_grad.isfinite().all() and role_grad.norm() > 0)
            # Base consumes that same tensor through the tied entity transpose.
            base_role_grad, = torch.autograd.grad(eta.sum(), role_input)
            ref_grad, = torch.autograd.grad((conditioned @ linear.weight[:, 32:40]).sum(), shared)
            torch.testing.assert_close(base_role_grad, ref_grad)

    def test_range_logits_independent_of_pair_encoder_for_both_poles(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](2, 8).train()
            ent = torch.eye(8) * math.sqrt(8)
            hist = [SimpleNamespace(edge_index=torch.tensor([[0, 5, 6], [1, 3, 4]]),
                                    edge_attr=torch.zeros(3, dtype=torch.long))]
            pairs = torch.tensor([[0, 0], [7, 0]])  # Same pole and dynamics pole
            args = (ent, ent[:2], ent.new_zeros(2, 1), hist, pairs)
            _, _, first, a = comp(*args, lambda h, r: h + r)
            _, _, second, b = comp(*args, lambda h, r: h - r)
            self.assertFalse(torch.equal(first['precomputed_eta_comp'], second['precomputed_eta_comp']))
            logits = a['range_scores'].logits
            self.assertEqual(logits.isfinite().sum().item(), 5)
            torch.testing.assert_close(logits, b['range_scores'].logits, rtol=0, atol=0)
            torch.testing.assert_close(a['range_selected_pairs'], b['range_selected_pairs'])

    def test_transition_geometry_and_exponential_map(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](num_rels=2, dim=8).double().eval()
            ent = torch.eye(8, dtype=torch.double) * math.sqrt(8)
            ent = torch.cat((ent[:4], -ent[3:4], ent[5:]))
            # Changing history, cancelling directions, dormant history, no history.
            local = dict(row_s=torch.tensor([0, 0, 1, 1, 2]), dst_s=torch.tensor([1, 2, 3, 4, 5]),
                         rq_s=torch.zeros(5, dtype=torch.long), te_s=torch.tensor([0, 1, 1, 1, 0]),
                         lag_s=torch.tensor([1, 0, 0, 0, 1]))
            kernel = torch.tensor([[0.25, 0.75]], dtype=torch.double, requires_grad=True)
            geo = comp._same_geometry(local, kernel, ent, 4)
            self.assertEqual(geo['valid'].tolist(), [True, False, True, False])
            pole = (ent[1] + 3 * ent[2]) / math.sqrt(10)
            torch.testing.assert_close(geo['pole'][0], pole)
            lag_tbl = comp.lag_emb.weight
            rel, sub = ent[:4], ent[4:8]
            shared = comp.history_proj.role_query(sub, rel)
            out = comp._range_transition(rel, sub, geo, shared)
            p3 = p3_reference(comp, rel, sub)
            torch.testing.assert_close(out[[1, 3]], p3[[1, 3]])
            torch.testing.assert_close(out.square().sum(1), ent.new_full((4,), 8))
            linear = comp.history_proj
            we, wa, _ = linear.weight[:, 4 * comp.dim:].split(comp.dim, dim=1)
            expected = (0.25 * (we @ ent[1]) * (wa @ lag_tbl[1]).tanh()
                        + 0.75 * (we @ ent[2]) * (wa @ lag_tbl[0]).tanh())
            torch.testing.assert_close(geo['transition_context'][0], expected)
            torch.testing.assert_close(geo['transition_context'][3], torch.zeros_like(expected))
            wr, _, wh, wt, *_ = linear.weight.split(8, dim=1)
            role = (wh @ sub[0]) * (wr @ rel[0]).tanh()
            raw = torch.nn.functional.gelu(wt @ (role + expected) + linear.bias)
            v = raw - (raw @ pole) * pole / 8
            angle = v.norm() / math.sqrt(8)
            torch.testing.assert_close(out[0], pole * angle.cos() + v * angle.sin() / angle)
            grad, = torch.autograd.grad(out[0, 0], kernel)
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)
            torch.testing.assert_close(comp._range_transition(rel, sub, None, shared), p3)
            comp.spherical_manifold = False
            self.assertIs(comp._range_transition(rel, sub, geo, shared), rel)
            self.assertIs(comp._range_transition(rel, sub, None, shared), rel)

    def test_p3_without_same_uses_subject_relation_and_shared_weights(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](2, 8).double().eval()
            ent = torch.eye(8, dtype=torch.double) * math.sqrt(8)
            rel = torch.nn.Parameter(ent[[0, 0, 0]])
            subject = torch.nn.Parameter(ent[[2, 3, 2]])
            out = comp._range_transition(rel, subject, None, comp.history_proj.role_query(subject, rel))
            torch.testing.assert_close(out, p3_reference(comp, rel, subject))
            torch.testing.assert_close(out[0], out[2])
            self.assertFalse(torch.allclose(out[0], out[1]))
            torch.testing.assert_close(out.square().sum(1), ent.new_full((3,), 8))
            weight = comp.history_proj.weight
            gw, gs, gr = torch.autograd.grad(out[0, 4], (weight, subject, rel))
            for g in (gs, gr):
                self.assertTrue(g.isfinite().all() and g[0].norm() > 0)
                torch.testing.assert_close(g[1:], torch.zeros_like(g[1:]))
            self.assertTrue(gw.isfinite().all())
            blocks = gw.split(comp.dim, dim=1)
            self.assertEqual([i for i, block in enumerate(blocks) if block.count_nonzero()], [0, 2, 3, 4, 5])

    def test_mixed_transition_routes_gradients_by_same_validity(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](2, 8).double()
            ent = torch.eye(8, dtype=torch.double) * math.sqrt(8)
            rel, sub = ent[[0, 0]], ent[[2, 2]]
            # Independent context leaves isolate the P3 path from P2's own W_e, W_a.
            z = torch.nn.Parameter(ent[[4, 5]])
            geo = dict(valid=torch.tensor([True, False]), pole=ent[[3, 6]], transition_context=z)
            shared = comp.history_proj.role_query(sub, rel)
            out = comp._range_transition(rel, sub, geo, shared)
            weight = comp.history_proj.weight
            p2_w, p2_z = torch.autograd.grad(out[0, 7], (weight, z), retain_graph=True)
            p3_w, p3_z = torch.autograd.grad(out[1, 7], (weight, z))
            self.assertGreater(p2_z[0].norm().item(), 0)
            self.assertEqual(p2_z[1].count_nonzero().item(), 0)
            self.assertEqual(p2_w[:, 4 * comp.dim:].count_nonzero().item(), 0)
            self.assertEqual(p3_z.count_nonzero().item(), 0)
            self.assertGreater(p3_w[:, 4 * comp.dim:6 * comp.dim].norm().item(), 0)
            torch.testing.assert_close(out[1], comp._range_transition(rel, sub, None, shared)[1])

    def test_transition_distinguishes_swapped_destinations_with_equal_marginals(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](2, 8).double().eval()
            ent = torch.nn.Parameter(torch.eye(8, dtype=torch.double) * math.sqrt(8))
            # Identical entity and lag marginals. Only the pairing of entity and lag differs.
            local = dict(row_s=torch.tensor([0, 0, 1, 1]), dst_s=torch.tensor([1, 2, 2, 1]),
                         rq_s=torch.zeros(4, dtype=torch.long), te_s=torch.tensor([0, 1, 0, 1]),
                         lag_s=torch.tensor([1, 0, 1, 0]))
            kernel = ent.new_tensor([[0.5, 0.5]], requires_grad=True)
            geo = comp._same_geometry(local, kernel, ent, 2)
            for key in ('mean', 'pole'):
                torch.testing.assert_close(geo[key][0], geo[key][1])
            z = geo['transition_context']
            self.assertFalse(torch.allclose(z[0], z[1]))
            rel, sub = (ent[i].expand(2, -1) for i in (3, 5))
            direction = comp._range_transition(rel, sub, geo, comp.history_proj.role_query(sub, rel))
            self.assertFalse(torch.allclose(direction[0], direction[1]))

            # Differentiate the joint context alone to isolate the tied key blocks.
            weight = comp.history_proj.weight
            gw, ga, ge, gk = torch.autograd.grad(z[0].sum(), (weight, comp.lag_emb.weight, ent, kernel))
            self.assertTrue(all(g.isfinite().all() for g in (gw, ga, ge, gk)))
            blocks = gw.split(comp.dim, dim=1)
            self.assertTrue(all(blocks[i].norm() > 0 for i in (4, 5)))
            self.assertTrue(all(blocks[i].count_nonzero() == 0 for i in (0, 1, 2, 3, 6)))
            self.assertTrue((ga[:2].norm(dim=1) > 0).all())
            self.assertTrue((ge[1:3].norm(dim=1) > 0).all())
            self.assertGreater(gk.norm().item(), 0)

    def test_transition_weights_each_event_and_handles_zero_support(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](2, 8).double().eval()
            ent = torch.eye(8, dtype=torch.double) * math.sqrt(8)
            local = dict(row_s=torch.tensor([0, 0, 0, 1]), dst_s=torch.tensor([1, 2, 1, 3]),
                         rq_s=torch.tensor([0, 0, 0, 1]), te_s=torch.tensor([0, 1, 0, 0]),
                         lag_s=torch.tensor([1, 0, 1, 1]))
            kernel = ent.new_tensor([[0.25, 0.75], [0., 1.]])
            geo = comp._same_geometry(local, kernel, ent, 2)
            we, wa, _ = comp.history_proj.weight[:, 4 * comp.dim:].split(comp.dim, dim=1)
            a = comp.lag_emb.weight
            expected = (0.50 * (we @ ent[1]) * (wa @ a[1]).tanh()
                        + 0.75 * (we @ ent[2]) * (wa @ a[0]).tanh()) / 1.25
            torch.testing.assert_close(geo['transition_context'][0], expected)
            torch.testing.assert_close(geo['transition_context'][1], torch.zeros_like(expected))
            perm = torch.tensor([3, 2, 0, 1])
            shuffled = comp._same_geometry({k: v[perm] for k, v in local.items()}, kernel, ent, 2)
            torch.testing.assert_close(shuffled['transition_context'], geo['transition_context'])
            out = comp._range_transition(ent[:2], ent[4:6], geo, comp.history_proj.role_query(ent[4:6], ent[:2]))
            torch.testing.assert_close(out[1], p3_reference(comp, ent[:2], ent[4:6])[1])
            self.assertIsNone(comp._same_geometry({k: v[:0] for k, v in local.items()}, kernel, ent, 2))

    def test_transition_zero_velocity_and_range_loss_path(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, use_peer_bridge=False).train()
            ent = torch.eye(8) * math.sqrt(8)
            rel = ent[:2]
            hist = [SimpleNamespace(edge_index=torch.tensor([[0, 5, 6], [o, 3, 4]]),
                                    edge_attr=torch.zeros(3, dtype=torch.long)) for o in (1, 2)]
            pairs = torch.tensor([[0, 0], [7, 0]])
            transitions = []
            predict = comp._range_transition
            def capture(r, subject, geo, role_query):
                out = predict(r, subject, geo, role_query)
                transitions.append((out, geo, r, subject))
                return out
            log_kernel = torch.zeros(2, 2, requires_grad=True).log_softmax(1)
            with patch.object(comp, '_range_transition', new=capture):
                _, _, _, diag = comp(ent, rel, log_kernel,
                                     hist, pairs)
            (direction, geo, r, subject), = transitions
            torch.testing.assert_close(geo['mean'][0], 0.5 * (ent[1] + ent[2]))
            torch.testing.assert_close(direction[1], p3_reference(comp, r, subject)[1])
            p3_loss, p3_count = TKGLossComposer._range_nll(
                diag['range_scores'], torch.tensor([1]), torch.tensor([3]), torch.tensor([True]))
            self.assertEqual(p3_count, 1)
            p3_grad, = torch.autograd.grad(p3_loss, direction, retain_graph=True)
            self.assertTrue(p3_grad.isfinite().all() and p3_grad[1].norm() > 0)
            torch.testing.assert_close(p3_grad[0], torch.zeros_like(p3_grad[0]))
            loss, count = TKGLossComposer._range_nll(
                diag['range_scores'], torch.tensor([0]), torch.tensor([3]), torch.tensor([True]))
            self.assertEqual(count, 1)
            grad_dir, grad_joint = torch.autograd.grad(loss, (direction, geo['transition_context']))
            for grad in (grad_dir, grad_joint):
                self.assertIsNotNone(grad)
                self.assertTrue(grad.isfinite().all() and grad[0].norm() > 0)
                torch.testing.assert_close(grad[1], torch.zeros_like(grad[1]))
            with torch.no_grad():
                layer = comp.history_proj
                layer.load_state_dict({k: torch.zeros_like(v) for k, v in layer.state_dict().items()})
            zero = predict(rel, ent[:2], {k: v.detach() for k, v in geo.items()},
                           layer.role_query(ent[:2], rel))
            torch.testing.assert_close(zero[0], geo['pole'][0])
            torch.testing.assert_close(zero[1], rel[1])
            p3_bias, = torch.autograd.grad(zero[1, 0], comp.history_proj.bias, retain_graph=True)
            self.assertTrue(p3_bias.isfinite().all() and p3_bias.norm() > 0)
            grad, = torch.autograd.grad(zero[0, 0], comp.history_proj.bias)
            self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

    def test_range_facets_reuse_single_normalized_retrieval_and_keep_posterior_gradient(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, use_peer_bridge=False, role_facets=2,
                kernel_mass_eps=0., uncompressed_facets=True,
            ).train()
            decoder = ns['ConvTransE'](embedding_dim=8).eval()
            self.assertEqual(comp.kernel_potential[-1].out_features, 8)
            self.assertEqual(comp.history_proj.in_features, 7 * 8)
            # Hold the gate and concentrations constant to isolate the direct path
            # from posterior NLL through retained Range probabilities to the history encoder and shared potential.
            with torch.no_grad():
                for layer in (comp.channel_out, comp.reliability_out):
                    layer.weight.zero_()
                    if layer.bias is not None:
                        layer.bias.zero_()
            snap = SimpleNamespace(edge_index=torch.tensor([[4, 4, 4, 4], [1, 1, 2, 3]]),
                                   edge_attr=torch.zeros(4, dtype=torch.long))
            ent = ns['spherical_project'](torch.randn(6, 8))
            rel = ns['spherical_project'](torch.randn(2, 8))
            pairs = torch.tensor([[0, 0], [5, 0]])
            args = (ent, rel, torch.zeros(2, 1), [snap], pairs,
                    decoder.encode_pair_representations)
            potentials = []
            hook = comp.kernel_potential.register_forward_hook(
                lambda mod, inputs, out: potentials.append(out.detach()))
            try:
                sub, relation, bundle, diag = comp(*args)
            finally:
                hook.remove()
            # Range-only candidates do not invoke a second redundant kernel_potential pass.
            self.assertEqual([x.shape for x in potentials], [(3, 8)])
            scores = diag['range_scores']
            ids = bundle['facet_ent_id']
            self.assertEqual(ids.shape, (2, 2))
            rows = bundle['active_pairs'][:, None].expand_as(ids).flatten()
            found, loc = scores.locate(rows, ids.flatten())
            self.assertEqual(len(found), 4)
            expected = scores.logits[loc].reshape_as(ids).softmax(1)
            torch.testing.assert_close(bundle['facet_log_alpha'].exp(),
                                       expected * bundle['tier_weights'][:, 4:5])
            log_post, _ = decoder.forward_facets(sub, relation, diag['entity_state'], bundle)
            loss = -log_post[rows[0], ids[0, 0]]
            g, weight_grad, head_grad = torch.autograd.grad(
                loss, (scores.logits, comp.history_proj.weight, comp.kernel_potential[-1].weight),
                allow_unused=True,
            )
            self.assertEqual(torch.count_nonzero(g).item(), 2)
            self.assertTrue(torch.isfinite(weight_grad).all())
            self.assertGreater(weight_grad[:, :32].norm().item(), 0)
            self.assertGreater(weight_grad[:, 32:].norm().item(), 0)
            self.assertGreater(head_grad.norm().item(), 0)

    def test_cross_budget_is_per_query_and_keeps_all_selected_events(self):
        index = WindowDiffusionIndex()
        src = torch.zeros(4, dtype=torch.long)
        topo = dict(events=(src, torch.ones_like(src), torch.tensor([1, 1, 2, 3]), src),
                    src_order=torch.arange(4), src_sorted=src, lag_step=src, role_topo=None,
                    subject_relation=(torch.tensor([1]), src),
                    srd_key=torch.empty(0, dtype=torch.long))

        def match(pairs):
            return index.match_queries(topo, torch.tensor(pairs), 1, 96, 2, 0, 0, 8, 2,
                                       torch.float32, kernel=torch.ones(2, 1),
                                       relation_strength=torch.ones(2, 2), use_basis=False,
                                       use_role=False, mass_eps=0.)

        single = match([[0, 0]])
        batch = match([[0, 0], [7, 0]])
        self.assertEqual(batch['dst_cf'].unique().numel(), 2)
        self.assertEqual(int((batch['dst_cf'] == 1).sum()), 2)
        torch.testing.assert_close(single['dst_cf'], batch['dst_cf'])
        torch.testing.assert_close(batch['cross_trunc_tail_mass'], torch.tensor([0.25, 0.]))

    def test_peer_selection_matches_dense_neural_energy_and_gradients(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                2, 8, peer_facets=2, kernel_mass_eps=0.).double()
            ent = ns['spherical_project'](torch.randn(8, 8, dtype=torch.double)).requires_grad_()
            proto, lag, query = [torch.randn(n, 8, dtype=torch.double, requires_grad=True)
                                 for n in (4, 4, 3)]
            role = dict(u_dst=torch.tensor([4, 5, 6, 4]))
            # Pair 0 reaches 4 via two subjects. Pair 1 reaches 4 via two relations.
            # Pairs 1 and 2 share a bridge key for 5. No path crosses query boundaries.
            paths = dict(row_b=torch.tensor([0, 0, 0, 1, 1, 1, 1, 2]),
                         dst_b=torch.tensor([4, 4, 5, 4, 4, 5, 6, 5]),
                         rd_idx_b=torch.tensor([0, 0, 1, 0, 3, 1, 2, 1]),
                         peer_source=torch.tensor([2, 3, 2]),
                         prior_b=ent.new_tensor([1, 3, 1, 3, 1, 1, 1, 1]))
            match = dict(paths)
            comp._select_peers(match, role, (None, proto, lag), ent, query)
            expected = []
            for pair in range(3):
                ids = paths['dst_b'][paths['row_b'] == pair].unique()
                contexts = []
                for obj in ids:
                    mask = (paths['row_b'] == pair) & (paths['dst_b'] == obj)
                    rd = paths['rd_idx_b'][mask]
                    src = ent[paths['peer_source'][mask[:3]]] if pair == 0 else proto[rd]
                    w = paths['prior_b'][mask]
                    contexts.append((w / w.sum()) @ (src + lag[rd]))
                keys = comp._condition_key(ent[ids], torch.stack(contexts))
                logits = keys @ query[pair] / math.sqrt(8)
                order = logits.argsort(descending=True)[:2]
                picked = match['row_b'] == pair
                torch.testing.assert_close(match['dst_b'][picked], ids[order])
                expected.append(logits[order].softmax(0))
                torch.testing.assert_close(match['peer_query_trunc_tail_mass'][pair],
                                           1 - logits.softmax(0)[order].sum())
            ref = torch.cat(expected)
            torch.testing.assert_close(match['mass_b'], ref)
            params = (query, ent, proto, lag, comp.kernel_potential[-1].weight)
            observed = torch.autograd.grad(match['mass_b'].square().sum(), params)
            wanted = torch.autograd.grad(ref.square().sum(), params)
            for a, b in zip(observed, wanted, strict=True):
                torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-10)
            with torch.no_grad():
                other = dict(paths)
                comp._select_peers(other, role, (None, proto, lag), ent, query)
                for name in ('row_b', 'dst_b', 'mass_b', 'peer_lag'):
                    torch.testing.assert_close(match[name], other[name])

    def test_peer_budget_applied_after_self_and_same_exclusion(self):
        ns = notebook_model()
        with torch.random.fork_rng(), torch.no_grad():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                2, 8, peer_facets=1, kernel_mass_eps=0., use_range_basis=False).eval()
            # No shared anchor. Only object 3 remains in the relation bridge.
            snap = SimpleNamespace(edge_index=torch.tensor([[0, 2, 2], [1, 0, 3]]),
                                   edge_attr=torch.zeros(3, dtype=torch.long))
            ent = torch.eye(4, 8) * math.sqrt(8)
            with patch.object(comp, '_compose_facets', wraps=comp._compose_facets) as compose:
                comp(ent, ent[:2], torch.zeros(2, 1), [snap], torch.tensor([[0, 0]]))
            match = compose.call_args.args[0]
            self.assertEqual(match['dst_b'].tolist(), [3])
            self.assertEqual(match['mass_b'].tolist(), [1.])

    def test_p6_peer_uses_one_neural_softmax_and_backpropagates(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, use_range_basis=False, use_cross_channel=False,
                peer_facets=4, kernel_mass_eps=0., uncompressed_facets=True,
            ).train()
            decoder = ns['ConvTransE'](embedding_dim=8).eval()
            with torch.no_grad():
                for layer in (comp.channel_out, comp.reliability_out):
                    layer.weight.zero_()
                    if layer.bias is not None:
                        layer.bias.zero_()
            # Query (0, 0) shares anchor object 1 with peer subjects 2 (twice) and 3 (once);
            # peer 2 reaches target 4 twice, peer 3 reaches target 5 once -> unequal 3-hop walk weights!
            snap = SimpleNamespace(
                edge_index=torch.tensor([[0, 2, 2, 3, 2, 2, 3], [1, 1, 1, 1, 4, 4, 5]]),
                edge_attr=torch.zeros(7, dtype=torch.long),
            )
            pairs = torch.tensor([[0, 0]])
            rel = torch.ones(2, 8)
            # Disable dropout for identical peer features despite unequal walk counts.
            comp.eval()
            _, _, tied, _ = comp(torch.ones(6, 8), rel, torch.zeros(2, 1), [snap],
                                 pairs, decoder.encode_pair_representations)
            ids = tied['facet_ent_id'][0].tolist()
            probs = tied['facet_log_alpha'][0].exp()
            torch.testing.assert_close(probs[ids.index(4)], probs[ids.index(5)])

            comp.train()
            ent = torch.eye(6, 8) * math.sqrt(8)
            calls = []
            hook = comp.kernel_potential.register_forward_hook(
                lambda module, args, out: calls.append((args[0], out)))
            gates = []
            gate_hook = comp.context_proj.register_forward_pre_hook(lambda module, args: gates.append(args[0]))
            try:
                sub, relation, bundle, diag = comp(ent, rel, torch.zeros(2, 1), [snap], pairs,
                                                decoder.encode_pair_representations)
            finally:
                hook.remove()
                gate_hook.remove()
            (context, correction), (same_context, _) = calls
            self.assertEqual(same_context.shape, (1, 8))
            evolved = diag['entity_state']
            base = bundle['precomputed_eta_comp']
            self.assertEqual(context.shape, (2, 8))
            torch.testing.assert_close(context, evolved[[2, 3]] + comp.lag_emb.weight[0])
            keys = ns['spherical_retract'](evolved[[4, 5]], correction)
            peer = (keys @ base[0]) / math.sqrt(8)
            ids = bundle['facet_ent_id'][0].tolist()
            actual = bundle['facet_log_alpha'][0, [ids.index(4), ids.index(5)]].exp()
            self.assertFalse(torch.isclose(peer[0], peer[1]))
            torch.testing.assert_close(actual, bundle['tier_weights'][0, 3] * peer.softmax(0))
            peer_context = peer.softmax(0) @ ent[[4, 5]] + comp.lag_emb.weight[0] + comp.scale_emb.weight[2]
            torch.testing.assert_close(gates[0][0, 3], peer_context)
            log_post, _ = decoder.forward_facets(sub, relation, diag['entity_state'], bundle)
            grad, = torch.autograd.grad(-log_post[0, 4], comp.kernel_potential[-1].weight)
            self.assertTrue(grad.isfinite().all())
            self.assertGreater(grad.norm().item(), 0)

    def test_same_context_uses_persistence_and_lag_only(self):
        ns = notebook_model()
        comp = ns['InductiveRepresentationComposer'](2, 8, use_peer_bridge=False,
            use_range_basis=False, use_cross_channel=False).eval()
        hist = [SimpleNamespace(edge_index=torch.tensor([[s], [1]]),
                              edge_attr=torch.tensor([0])) for s in (3, 0)]
        ent = torch.eye(4, 8) * math.sqrt(8)
        rel = ent[:2]
        log_k = torch.tensor([[0.25, 0.75], [0.5, 0.5]]).log()
        with patch.object(comp.kernel_potential, 'forward', wraps=comp.kernel_potential.forward) as potential:
            comp(ent, rel, log_k, hist, torch.tensor([[0, 0]]))
        lag = comp.lag_emb.weight
        layer = comp.history_proj
        expected = torch.nn.functional.gelu(layer.persistence(rel[:1], lag[:2].sum(0), lag[:1]))
        torch.testing.assert_close(potential.call_args.args[0], expected + lag[0])

    def test_p72_gate_uses_neural_probabilities_and_object_specific_lags(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, use_peer_bridge=False, use_range_basis=False,
                kernel_mass_eps=0., uncompressed_facets=True,
            ).eval()
            # Object 1 is repeated in Same but occurs only at lag one in Cross.
            hist = [SimpleNamespace(edge_index=torch.tensor([[0, 0], [1, 1]]), edge_attr=torch.tensor([0, 1])),
                    SimpleNamespace(edge_index=torch.tensor([[0, 0], [1, 2]]), edge_attr=torch.tensor([0, 0]))]
            ent = torch.eye(4, 8) * math.sqrt(8)
            rel = ent[:2]
            log_kernel = torch.tensor([[0.25, 0.75], [0.5, 0.5]]).log()
            with patch.object(comp.context_proj, 'forward', wraps=comp.context_proj.forward) as gate, \
                 patch.object(comp.query_proj, 'forward', wraps=comp.query_proj.forward) as query:
                calls = []
                hook = comp.kernel_potential.register_forward_hook(
                    lambda module, args, out: calls.append((args[0], out)))
                try:
                    _, _, _, diag = comp(ent, rel, log_kernel, hist, torch.tensor([[0, 0]]))
                finally:
                    hook.remove()
            (features, logits), = calls
            self.assertEqual(features.shape, (3, 8))
            expected_cross = comp.relation_message(
                comp.relation_sender(rel[1]) * comp.relation_receiver(rel[0]).sigmoid()
            ) + comp.lag_emb.weight[1]
            torch.testing.assert_close(features[1], expected_cross)
            keys = ns['spherical_retract'](diag['entity_state'][[1, 2]], logits[[0, 2]])
            eta = query.call_args.args[0][0]
            prob = ((keys @ eta) / math.sqrt(8)).softmax(0)
            lag, sc = comp.lag_emb.weight, comp.scale_emb.weight
            expected = (prob[0] * (ent[1] + features[0])
                        + prob[1] * (ent[2] + features[2]) + sc[0])
            ctx = gate.call_args.args[0][0, 1:]
            torch.testing.assert_close(ctx[0], expected)
            torch.testing.assert_close(ctx[1], ent[1] + lag[1] + sc[1])
            torch.testing.assert_close(ctx[2:], torch.zeros_like(ctx[2:]))
            actual, = torch.autograd.grad(ctx[0, 1], logits, retain_graph=True)
            reference, = torch.autograd.grad(expected[1], logits)
            self.assertGreater(actual.norm(), 0.)
            torch.testing.assert_close(actual, reference)

    @torch.no_grad()
    def test_overlapping_cross_and_range_add_their_gated_probabilities(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, use_peer_bridge=False, kernel_mass_eps=0.,
                uncompressed_facets=True,
            ).eval()
            # Entity 1 belongs to both Cross and Range. Entity 2 is Range-only.
            snap = SimpleNamespace(edge_index=torch.tensor([[3, 3, 0], [1, 2, 1]]),
                                   edge_attr=torch.tensor([0, 0, 1]))
            ent = ns['spherical_project'](torch.randn(4, 8))
            rel = ns['spherical_project'](torch.randn(2, 8))
            with patch.object(comp, '_compose_facets', wraps=comp._compose_facets) as compose, \
                 patch.object(comp.context_proj, 'forward', wraps=comp.context_proj.forward) as gate_call:
                _, _, bundle, _ = comp(ent, rel, torch.zeros(2, 1), [snap],
                                        torch.tensor([[0, 0]]))
            match = compose.call_args.args[0]
            ctx = gate_call.call_args.args[0][0, 1:]
            mean_ent = match['mass_r'] @ ent[match['dst_r']]
            torch.testing.assert_close(ctx[3], mean_ent + comp.lag_emb.weight[0] + comp.scale_emb.weight[3])
            torch.testing.assert_close(ctx[1], ent[1] + comp.lag_emb.weight[0] + comp.scale_emb.weight[1])
            gate = bundle['tier_weights'][0]
            # Only Cross and Range participate in the conditional allocation.
            contexts = gate_call.call_args.args[0][0, [0, 2, 4]]
            eta = contexts[0] - comp.scale_emb.weight[4]
            h = torch.nn.functional.gelu(comp.query_proj(eta) * comp.context_proj(contexts))
            pi = comp.channel_out(h[1:])[:, 0].softmax(0)
            rho = comp.reliability_out(h[0] * (pi @ h[1:])).sigmoid().squeeze(-1)
            torch.testing.assert_close(gate[0], 1 - rho)
            torch.testing.assert_close(gate[[2, 4]], rho * pi)
            torch.testing.assert_close(gate[[1, 3]], torch.zeros(2))
            torch.testing.assert_close(gate.sum(), gate.new_tensor(1.))
            expected = ent.new_zeros(4)
            expected = expected.index_copy(0, match['dst_r'], gate[4] * match['mass_r'])
            expected = expected.index_add(0, torch.tensor([1]), gate[2:3])
            ids = bundle['facet_ent_id'][0]
            self.assertEqual(sorted(ids.tolist()), [1, 2])
            torch.testing.assert_close(bundle['facet_log_alpha'][0].exp(), expected[ids])

            # Changing only reliability preserves merged directions and conditional mass.
            comp.reliability_out.bias.add_(1.)
            _, _, changed, _ = comp(ent, rel, torch.zeros(2, 1), [snap], torch.tensor([[0, 0]]))
            self.assertLess(changed['tier_weights'][0, 0], gate[0])
            torch.testing.assert_close(changed['facet_ent_id'], bundle['facet_ent_id'])
            torch.testing.assert_close(changed['facet_eta'], bundle['facet_eta'])
            torch.testing.assert_close(changed['facet_log_alpha'].softmax(1),
                                       bundle['facet_log_alpha'].softmax(1))

    def test_checkpoint_roundtrip_preserves_shared_potential_and_optimizer_moments(self):
        ns = notebook_model()
        with tempfile.TemporaryDirectory() as folder, torch.random.fork_rng():
            torch.manual_seed(17)
            logger = SimpleNamespace(get_log_dir=lambda: folder, log=lambda *args: None,
                                     log_checkpoint_loaded=lambda path: None,
                                     log_checkpoint_saved=lambda path: None)
            def build():
                model = torch.nn.Module()
                model.inductive_composer = ns['InductiveRepresentationComposer'](num_rels=2, dim=8)
                return Trainer(model, logger, {}, dict(ns['train_config'], device='cpu'), {})

            old, new = build(), build()
            old_head = old.model.inductive_composer.kernel_potential[2]
            new_head = new.model.inductive_composer.kernel_potential[2]
            self.assertEqual(old_head.out_features, 8)
            old_head(torch.randn(2, 8)).square().sum().backward()
            old.optimizer.step()
            old.save_checkpoint('pure_neural.pt')
            new.load_checkpoint(str(Path(folder) / 'chkpt' / 'pure_neural.pt'))
            for src, dst in zip(old_head.parameters(), new_head.parameters()):
                torch.testing.assert_close(dst, src)
                for key in ('exp_avg', 'exp_avg_sq'):
                    torch.testing.assert_close(new.optimizer.state[dst][key], old.optimizer.state[src][key])
            new_head(torch.randn(2, 8)).square().sum().backward()
            new.optimizer.step()

    def test_model_rejects_misaligned_or_noncausal_persistence_history(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            model = ns['Model'].from_config(
                ns['model_config'], dict(max_global_len=3, history_len=2, num_times=4), 9, 4,
            ).eval()
            q = torch.tensor([[0, 0, 1, 3]])
            for local, glob, reason in (
                ([1, 3], [0, 1, 2], 'strictly earlier'),
                ([1, 2], [0, 1, 4], 'strictly earlier'),
                ([1, 2], [0, 2, 1], 'strictly increasing'),
                ([1, 2], [0, 1], 'one strictly increasing timestamp'),
            ):
                with self.subTest(local=local, glob=glob), self.assertRaisesRegex(ValueError, reason):
                    model([None] * 2, q, history_times=local, target_time=3,
                          global_history=[None] * 3, global_history_times=glob)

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
            torch.testing.assert_close(loss.detach(), components['predictive'] + components['range_objective'])
            self.assertNotIn('range_train_mean', aux)
            self.assertNotIn('range_eligible', aux)
            torch.testing.assert_close(components['range_objective'], components['range_nll'] * (2 / len(q)))
            no_novel = dict(aux, retrieval_novel=torch.zeros_like(aux['retrieval_novel']))
            skipped, skipped_parts = trainer.loss_composer(None, rel, q, no_novel)
            self.assertEqual(skipped_parts['range_supported_count'].item(), 0)
            self.assertTrue(skipped_parts['range_nll'].isnan())
            torch.testing.assert_close(skipped.detach(), components['predictive'])
            torch.testing.assert_close(skipped_parts['eval_nll'], components['eval_nll'])
            retrieval, _ = TKGLossComposer._range_nll(scores, aux['q_to_pair'], q[:,2], aux['retrieval_novel'])
            weight = model.inductive_composer.history_proj.weight
            grad, = torch.autograd.grad(retrieval, weight, retain_graph=True)
            q_dim = 4 * model.embedding_dim
            for part in (grad[:, :q_dim], grad[:, q_dim:]):
                self.assertGreater(part.norm().item(), 0.)
            loss.backward()
            self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None))
            try:
                model.eval()
                with torch.no_grad():
                    trainer._forward_batch(batch, return_pair_only=True)
                    original = trainer._last_auxiliary
                    self.assertNotIn('range_scores', original)
                    src, rel_id, obj, time = batch[2][0].unbind(dim=1)
                    changed = torch.stack((src, rel_id, (obj + 1) % ds.num_nodes, time), dim=1)
                    replacement = (*batch[:2], [changed], *batch[3:])
                    trainer._forward_batch(replacement, return_pair_only=True)
                    new = trainer._last_auxiliary
                    for name in ('pair_ent_score', 'comp_pair_ent_score', 'range_selected_pairs'):
                        torch.testing.assert_close(original[name], new[name])
            finally:
                model.train()
            trainer._run_epoch([batch], 'toy', train=True)
            self.assertIn('supported novel 2/6', messages[-1])

    def test_shared_range_potential_local_table_and_clean_persistence(self):
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            comp = ns['InductiveRepresentationComposer'](
                num_rels=2, dim=8, role_facets=4, peer_facets=4, cross_facets=4,
                kernel_mass_eps=0., uncompressed_facets=True,
            ).double().train()
            decoder = ns['ConvTransE'](embedding_dim=8).double().eval()
            # Query (0, 0):
            #  - Same repeat target: 1 (0 -> 1 via r=0)
            #  - Cross edge to candidate 2 (0 -> 2 via r=1), and candidate 2 is also a r=0 target (4 -> 2 via r=0)
            #  - 3-hop Peer walk to candidate 3: (0 -> 1 via r=0) <- (5 -> 1 via r=0) => (5 -> 3 via r=0)
            #  - Range-only candidate 4: (6 -> 4 via r=0)
            snap = SimpleNamespace(
                edge_index=torch.tensor([[0, 0, 4, 5, 5, 6], [1, 2, 2, 1, 3, 4]]),
                edge_attr=torch.tensor([0, 1, 0, 0, 0, 0]),
            )
            ent = ns['spherical_project'](torch.randn(7, 8, dtype=torch.double, requires_grad=True))
            rel = ns['spherical_project'](torch.randn(2, 8, dtype=torch.double))
            pairs = torch.tensor([[0, 0], [5, 0]])
            log_k = torch.zeros(2, 1, dtype=torch.double)

            q_sub, q_rel, bundle, diag = comp(
                ent, rel, log_k, [snap], pairs, decoder.encode_pair_representations
            )
            # Query updates preserve the original local candidate table.
            self.assertIs(diag['entity_state'], ent)
            torch.testing.assert_close(q_sub.norm(dim=-1), ent.new_full((2,), math.sqrt(8.0)))

            # 2. Range and decoder both backpropagate through the same directional potential.
            scores = diag['range_scores']
            range_loss, cnt = TKGLossComposer._range_nll(
                scores, torch.tensor([0]), torch.tensor([3]), torch.tensor([True])
            )
            self.assertEqual(cnt, 1)
            grads = torch.autograd.grad(range_loss, (
                comp.range_query.weight, comp.range_query.bias, comp.kernel_potential[0].weight,
                comp.kernel_potential[-1].weight, ent,
            ), retain_graph=True)
            for grad in grads:
                self.assertTrue(grad.isfinite().all() and grad.norm() > 0)

            self.assertEqual(grads[0].shape, (comp.dim, comp.dim))

            # 3. Verify full-sphere Base + Facet mixture decoding consistency (dense == sparse, sum_o P == 1)
            evolved = diag['entity_state']
            dense_post, _ = decoder.forward_facets(q_sub, q_rel, evolved, bundle)
            p_ans = torch.tensor([0, 0, 0, 1, 1])
            o_ans = torch.tensor([1, 2, 3, 2, 4])
            sparse_post, _, _ = decoder.forward_facets_sparse_targets(
                q_sub, q_rel, evolved, p_ans, o_ans, facet_bundle=bundle
            )
            torch.testing.assert_close(sparse_post, dense_post[p_ans, o_ans])
            torch.testing.assert_close(dense_post.exp().sum(dim=-1), ent.new_ones(2))


if __name__ == '__main__':
    unittest.main()
