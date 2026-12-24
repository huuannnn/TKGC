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

from diagnostics.diagnose_retrieval import _gate_context, _range, _subject_history
from datasets.dataset import TKGDataset
from training.evaluation import HistoricalRegimeEvaluator, build_filter_answers_from_quads
from datasets.history_ops import RangeScores, WindowDiffusionIndex
from training.losses import TKGLossComposer, TrueAnswerMasker
from training.trainer import Trainer
from profiling.notebook import notebook_model


class FunctionalModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = notebook_model()

    def test_model_operations_are_out_of_place(self):
        root = Path(__file__).resolve().parents[1]
        cells = json.loads((root / 'main.ipynb').read_text())['cells']
        sources = {f'cell {i}': ''.join(c['source']) for i, c in enumerate(cells) if c['cell_type'] == 'code'}
        for name in (
            'datasets/history_ops.py',
            'training/losses.py',
            'training/trainer.py',
            'training/evaluation.py',
            'diagnostics/diagnose_retrieval.py',
            'datasets/dataset.py',
            'datasets/tkg.py',
            'analysis/profiles.py',
            'analysis/ablation.py',
        ):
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


    def test_duplicate_masks_leave_input_and_gradients_intact(self):
        scores = torch.arange(6., requires_grad=True).view(3, 2).T
        version = scores._version
        masked = TrueAnswerMasker.exclude(scores, torch.tensor([0, 0, 1]), torch.tensor([1, 1, 2]))
        self.assertEqual(scores._version, version)
        torch.testing.assert_close(masked, torch.tensor([[0., -torch.inf, 4.], [1., 3., -torch.inf]]))
        grad, = torch.autograd.grad(masked[torch.isfinite(masked)].sum(), scores)
        torch.testing.assert_close(grad, torch.tensor([[1., 0., 1.], [1., 1., 0.]]))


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
        from analysis.relation_geometry import collect_relation_geometry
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
            with patch('analysis.relation_geometry._measure', side_effect=RuntimeError('trace error')):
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
                self.assertFalse(hasattr(ds, 'range_train_mean'))
                ds._index_training_novelty()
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
        from analysis.ablation import build_ablation_suite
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
        from analysis.ablation import build_ablation_suite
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
                expected = parts['post_objective']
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
        bias_free = {c.query_subject, c.query_relation, c.same.value, c.same.gate,
                     c.peer_sender, c.peer_receiver,
                     model.fusion.entity_gate, model.fusion.motion_gate,
                     c.cross.value, c.cross.gate, c.peer.value, c.peer.gate, roles.sender_role, roles.receiver_role, roles.receiver_inverse,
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
                          patch.object(model.fusion, 'forward', wraps=model.fusion.forward) as fusion,
                          patch.object(model.ent_decoder, 'forward', wraps=model.ent_decoder.forward) as decoder,
                          patch.object(model.inductive_composer, 'forward',
                                       wraps=model.inductive_composer.forward) as composer,
                          patch.object(model.evolution, 'forward', wraps=model.evolution.forward) as local_encoder):
                        trainer._forward_batch(batch, return_pair_only=True, sparse_loss_targets=training)
                finally:
                    handle.remove()
                self.assertEqual(len(outputs), 1)
                shared = outputs[0]
                local_table = fusion.call_args.args[0]
                self.assertIs(composer.call_args.kwargs['ent_norm'], decoder.call_args.args[3])
                self.assertIs(fusion.call_args.args[1], global_encoder.call_args.args[0])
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
        from analysis.ablation import build_ablation_suite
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
                weights = {k: v for k, v in reference.state_dict().items()
                           if not (model.ratk is None and k.startswith('ratk.'))
                           and not (model.fusion is None and k.startswith('fusion.'))}
                model.load_state_dict(weights)
                comp = model.inductive_composer
                with patch.object(comp, "forward", wraps=comp.forward) as compose:
                    model(graphs, q, times, t, global_history=graphs, global_history_times=times)
                inputs = compose.call_args.kwargs
                dynamic = model.ratk is not None and model.use_dynamic_rel_state
                self.assertEqual(model.fusion is not None, dynamic)
                adapted = model.ratk is not None and model.use_adaptive_lag_kernel
                torch.testing.assert_close(inputs["rel_norm"], state if dynamic else base)
                torch.testing.assert_close(inputs["relation_delta"],
                                           trace["relation_delta"] if dynamic else torch.zeros_like(base))
                torch.testing.assert_close(inputs["log_kernel"],
                                           trace["evidence_log_kernel"] if adapted else uniform)

    def test_ratk_audit_restores_modes_and_reports_empty_windows(self):
        from analysis.profiles import RelationDynamicsVisualizer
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


    def test_p91_empty_history_returns_original_table(self):
        ns = notebook_model()
        comp = ns['InductiveRepresentationComposer'](num_rels=2, dim=8).eval()
        ent = ns['spherical_project'](torch.randn(4, 8))
        rel = ent[:2]
        for pairs in (torch.tensor([[0, 1]]), torch.empty(0, 2, dtype=torch.long)):
            subject, relation, history, temporal = comp(
                ent, rel, torch.empty(2, 0), [], pairs, relation_delta=torch.zeros_like(rel))
            torch.testing.assert_close(temporal, torch.zeros_like(subject))
            torch.testing.assert_close(history, torch.zeros_like(subject))
            torch.testing.assert_close(subject, ent[pairs[:, 0]])
            torch.testing.assert_close(relation, rel[pairs[:, 1]])

    def test_p91_history_uses_both_endpoints_and_preserves_duplicates(self):
        recent = SimpleNamespace(edge_index=torch.tensor([[0], [1]]))
        older = SimpleNamespace(edge_index=torch.tensor([[1], [2]]))
        self.assertEqual(_subject_history([0, 1, 2, 3, 2], [recent], [older, recent]),
                         ['in_L', 'in_L', 'K_only', 'outside_K', 'K_only'])
        self.assertEqual(_subject_history([0], [], []), ['outside_K'])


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
                self.assertNotIn('range_objective', parts)
                loss.backward()
                grads = {k: p.grad for k, p in trainer.model.named_parameters()}
                return (rel, aux['pair_ent_score'], loss, parts, grads)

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


    def test_checkpoint_roundtrip_preserves_embedding_gate_and_optimizer_moments(self):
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
            old_head = old.model.inductive_composer.cross.gate
            new_head = new.model.inductive_composer.cross.gate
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


if __name__ == '__main__':
    unittest.main()
