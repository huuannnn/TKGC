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

from datasets.dataset import TKGDataset
from training.evaluation import HistoricalRegimeEvaluator, build_filter_answers_from_quads
from training.losses import TrueAnswerMasker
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
            'datasets/dataset.py',
            'datasets/tkg.py',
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
                                           'message_gate.weight', 'message_gate.bias',
                                           'rel_attn_proj', 'rel_normal_weight'})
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
            wv, wi = conv.message_gate.weight.split((4, 4), dim=1)
            gate_pre = val @ wv.T + x[dst] @ wi.T + conv.message_gate.bias
            gate = gate_pre.sigmoid()
            z = val * gate
            attn_logits = (gate_pre * (pole @ conv.rel_attn_proj)).sum(-1) / 2.0
            w12 = torch.softmax(attn_logits[1:3], dim=0)
            trace = conv.last_transport_trace
            torch.testing.assert_close(trace['x_src_pre_transport'], z)
            eq = self.ns['tangent_project'](pole, z)
            pt = self.ns['spherical_parallel_transport'](pole, x[dst], eq)
            torch.testing.assert_close(trace['msg_post_transport'], eq)
            torch.testing.assert_close(trace['msg_parallel_transported'], pt)
            torch.testing.assert_close(pt.norm(dim=-1), eq.norm(dim=-1))
            torch.testing.assert_close((pt * x[dst]).sum(-1), x.new_zeros(4))
            expected = torch.stack((x[0]*0, pt[0], w12[0]*pt[1]+w12[1]*pt[2], pt[3], x[4]*0))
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

    def test_pair_masked_nll_matches_dense_across_saturated_float32_peaks(self):
        from training.losses import PredictionNLL
        with torch.random.fork_rng():
            torch.manual_seed(42)
            loss_fn = PredictionNLL({'mask_true_answers': True})
            for peak in (15.0, 26.05, 34.321, 60.0):
                logits = torch.randn(3, 512, dtype=torch.float32) * 2.0
                logits[0, :5] = peak + torch.randn(5) * 0.3
                logits[0, 5] = 10.0
                logits[1, :8] = peak + torch.randn(8) * 0.1
                logits[1, 8] = 0.0
                logits[2, 0] = peak

                lf = logits.clone().detach().requires_grad_(True)
                lr = logits.clone().detach().requires_grad_(True)
                sf = torch.log_softmax(lf, dim=-1)
                sr = torch.log_softmax(lr, dim=-1)
                sf.retain_grad()
                sr.retain_grad()

                q_rows = [[0, 0, i, 1] for i in range(6)] + [[1, 0, i, 1] for i in range(9)] + [[2, 0, 0, 1]]
                quads = torch.tensor(q_rows, dtype=torch.long)
                loss_pair, _ = loss_fn(None, None, quads, {
                    'pair_ent_score': sf,
                    'q_to_pair': quads[:, 0],
                    'entity_scores_are_log_probs': True,
                })
                loss_pair.backward()
                loss_dense, _ = loss_fn(sr[quads[:, 0]], None, quads)
                loss_dense.backward()
                torch.testing.assert_close(loss_pair, loss_dense, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(sf.grad, sr.grad, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(lf.grad, lr.grad, atol=1e-5, rtol=1e-5)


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
                _, rel, q = trainer._forward_batch(batch, return_pair_only=True)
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
        mod_param_ids = set()
        for name, layer in model.named_modules():
            if isinstance(layer, ns['RGCNConv']):
                self.assertIsInstance(layer.message_value, torch.nn.Linear)
                self.assertEqual(layer.message_value.in_features, layer.in_channels)
                self.assertIsInstance(layer.message_gate, torch.nn.Linear)
            if isinstance(layer, (torch.nn.Linear, torch.nn.Conv1d)):
                self.assertIsNotNone(layer.bias, name)
                self.assertTrue(layer.bias.requires_grad, name)
                if isinstance(layer, torch.nn.Linear):
                    self.assertGreaterEqual(layer.in_features, model.embedding_dim, name)
            if isinstance(layer, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.LayerNorm, torch.nn.Embedding, torch.nn.BatchNorm1d)):
                for p in layer.parameters(recurse=False):
                    mod_param_ids.add(id(p))
        for pname, p in model.named_parameters():
            if id(p) not in mod_param_ids:
                self.assertNotIn(tuple(p.shape), ((1,), (1, 1)), pname)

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
                        trainer._forward_batch(batch, return_pair_only=True)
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
                # With Persistent Spherical Recurrence enabled, `_get_recurrent_prefix_state` rolls out the 3-snapshot TKG
                # prefix once under `no_grad` (+3 calls) before the 2-snapshot active local window (+2 calls):
                expected_gate_calls = 2 + (len(ds.msg_graph.snapshots) - 1 if getattr(evolution, 'use_persistent_recurrence', False) else 0)
                self.assertEqual(transition.call_count, expected_gate_calls)
                for call, candidate in zip(transition.call_args_list[-2:], candidates[-2:], strict=True):
                    cand_tensor = candidate[0] if isinstance(candidate, tuple) else candidate
                    self.assertIs(call.args[1], cand_tensor)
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
            self.assertIsNot(roles.sender_role, roles.receiver_role)
            previous = torch.randn(5, 8, dtype=torch.double)
            local = torch.randn_like(previous)
            poles = torch.randn(4, 8, dtype=torch.double)
            # Two senders share role 0. Entity 4 receives roles 0 and 1.
            current = torch.tensor([0, 4, 10, 9, 15])
            history = torch.cat((current, torch.tensor([16, 17])))
            actual = roles(previous, local, poles, current, history)
            gelu = torch.nn.functional.gelu
            def send(j, r):
                context = gelu(roles.sender_entity(previous[j]) + (poles[r] @ roles.sender_role))
                return ((local[j] - previous[j]) @ roles.motion) * context

            context = roles.receiver_entity(local[4])
            def receive(r, message, projection):
                return ((message @ roles.signal) * gelu(context + (poles[r] @ projection))) @ roles.output

            expected = (local[4]
                        + 0.5 * (receive(0, 0.5 * (send(0, 0) + send(1, 0)), roles.receiver_role)
                                 + receive(2, send(2, 2), roles.receiver_inverse)
                                 + receive(1, send(2, 1), roles.receiver_role)
                                 + receive(3, send(3, 3), roles.receiver_inverse)))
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
                _, rel, q = trainer._forward_batch(data, return_pair_only=True)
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

    def test_ablation_runner_executes_natively_on_prediction_only_model(self):
        from analysis.ablation import AblationStudyRunner
        ns = notebook_model()
        with torch.random.fork_rng():
            runner = AblationStudyRunner(
                model_cls=ns['Model'],
                dataset_cls=TKGDataset,
                base_model_config=dict(ns['model_config'], embedding_dim=8, channels=4),
                base_train_config=dict(ns['train_config'], device='cpu', max_epochs=1),
                base_dataset_config=dict(self.cfg),
                save_root=str(Path(self.root) / 'ablations'),
                seeds=(17,),
            )
            report = runner.run_suite(preset='channels', train_variants=True, num_bootstrap=200)
        self.assertEqual(len(report['variant_order']), 5)
        for vid in report['variant_order']:
            res = report['variants'][vid]
            self.assertTrue(res['coverage']['full_test_verified'])
            self.assertEqual(res['coverage']['temporal_causality_violations'], 0)
            self.assertTrue(math.isfinite(res['mechanistic_evidence']['mrr']))
        self.assertEqual(report['variants']['C4_no_inductive_composer']['mechanistic_evidence']['history_norm_mean'], 0.0)
        self.assertEqual(report['variants']['C4_no_inductive_composer']['mechanistic_evidence']['temporal_norm_mean'], 0.0)
        for path in report['artifacts'].values():
            self.assertTrue(Path(path).is_file())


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


class ModelContractTests(unittest.TestCase):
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
            torch.testing.assert_close(u[:, 2].expm1(), 2 * u[:, 0].expm1())
            for r, a, b in [(0, 0, 1), (2, 1, 0)]:
                x, _ = ns['relation_log_map'](rel[r], ent[a])
                y, _ = ns['relation_log_map'](rel[r], ent[b])
                event = torch.nn.functional.softplus(ratk.subject_proj(x) * ratk.object_proj(y))
                torch.testing.assert_close(u[r, 0], event.log1p())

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
            self.assertEqual(tuple(old_head.shape), (8, 8))
            (torch.randn(2, 8) @ old_head).square().sum().backward()
            old.optimizer.step()
            old.save_checkpoint('pure_neural.pt')
            new.load_checkpoint(str(Path(folder) / 'chkpt' / 'pure_neural.pt'))
            torch.testing.assert_close(new_head, old_head)
            for key in ('exp_avg', 'exp_avg_sq'):
                torch.testing.assert_close(new.optimizer.state[new_head][key], old.optimizer.state[old_head][key])
            (torch.randn(2, 8) @ new_head).square().sum().backward()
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

    def test_causal_stream_recovers_out_of_window_repeat_and_has_zero_future_leakage(self):
        from datasets.tkg import TemporalKnowledgeGraph
        from training.evaluation import compute_pair_ranks
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(31)
            # Snapshot 0 (t=10): (0, 0, 5) and 2-hop chain (3, 0, 4) -> (4, 1, 6); Snapshots 1..2 (t=20, 30): filler facts;
            # Snapshot 3 (t=40): query (0, 0, 5) is `repeat_out_window` under `max_global_len=2`!
            quads_a = [
                (0, 0, 5, 10), (3, 0, 4, 10), (4, 1, 6, 10),
                (1, 0, 2, 20),
                (2, 1, 1, 30),
                (0, 0, 5, 40), (3, 1, 6, 40), (7, 0, 8, 50),
            ]
            # Modify future facts at t >= 40 completely in `quads_b` — predictions at t=40 MUST be bit-for-bit identical!
            quads_b = [
                (0, 0, 5, 10), (3, 0, 4, 10), (4, 1, 6, 10),
                (1, 0, 2, 20),
                (2, 1, 1, 30),
                (0, 0, 8, 40), (3, 1, 7, 40), (0, 0, 7, 50), (3, 0, 8, 60),
            ]
            tkg_a = TemporalKnowledgeGraph(quads_a, num_nodes=9, num_rels=2, add_inverse=True)
            tkg_b = TemporalKnowledgeGraph(quads_b, num_nodes=9, num_rels=2, add_inverse=True)
            cfg = dict(ns['model_config'], embedding_dim=8, channels=4)
            dcfg = dict(history_len=1, max_global_len=2, time_interval=10.0)
            model = ns['Model'].from_config(cfg, dcfg, 9, 4).eval()

            probe_q = torch.tensor([[0, 0, 5, 40], [3, 1, 6, 40]], dtype=torch.long)
            with torch.no_grad():
                model([tkg_a.get_snapshot(2)], probe_q, [30], 40,
                      [tkg_a.get_snapshot(1), tkg_a.get_snapshot(2)], [20, 30], _return_pair_only=True)
                sc_a = model.last_auxiliary['pair_ent_score'].clone()
                q2p = model.last_auxiliary['q_to_pair'].clone()

                model([tkg_b.get_snapshot(2)], probe_q, [30], 40,
                      [tkg_b.get_snapshot(1), tkg_b.get_snapshot(2)], [20, 30], _return_pair_only=True)
                sc_b = model.last_auxiliary['pair_ent_score'].clone()

            # Zero future leakage (`>= t=40` edits cannot alter scores at `t=40` by a single bit!):
            torch.testing.assert_close(sc_a, sc_b, rtol=0, atol=0)
            # Verify `compute_pair_ranks` matches dense `compute_filtered_ranks` bit-for-bit:
            from training.evaluation import compute_filtered_ranks, compute_raw_ranks
            flt = [{5, 2}, {6}]
            raw_p, flt_p = compute_pair_ranks(sc_a, q2p, probe_q[:, 2], flt, chunk_size=1)
            torch.testing.assert_close(raw_p, compute_raw_ranks(sc_a[q2p], probe_q[:, 2]), rtol=0, atol=0)
            torch.testing.assert_close(flt_p, compute_filtered_ranks(sc_a[q2p], probe_q[:, 2], flt), rtol=0, atol=0)

    def test_paper_proof_suite_and_all_four_ablation_groups_execute_cleanly(self):
        from analysis.ablation import build_ablation_suite, _deep_update
        from analysis.paper_proofs import (
            build_dimension_sweep_specs,
            build_horizon_grid_specs,
            evaluate_trained_checkpoint_proofs,
            format_checkpoint_proof_markdown,
            plot_checkpoint_proof_figures,
        )
        ns = notebook_model()
        specs = build_ablation_suite('paper')
        self.assertEqual(len(specs), 14)
        self.assertEqual(len(build_horizon_grid_specs()), 8)
        self.assertEqual(len(build_dimension_sweep_specs()), 4)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'toy'
            path.mkdir()
            (path / 'stat.txt').write_text('9 2 5\n')
            (path / 'train.txt').write_text(
                '0 0 2 10\n1 0 2 20\n1 0 3 20\n1 0 4 20\n0 1 7 20\n'
                '0 0 2 40\n0 0 3 40\n0 0 4 40\n0 0 8 40\n')
            (path / 'valid.txt').write_text('3 1 4 70\n')
            (path / 'test.txt').write_text('0 0 3 90\n0 0 7 90\n3 0 5 90\n')
            toy_cfg = dict(dataset='toy', data_root=root, history_len=2, max_global_len=3, add_inverse=True)

            base_m_cfg = dict(ns['model_config'], embedding_dim=8, channels=4, num_same_modes=6, num_cross_modes=4, num_peer_modes=4)
            train_ds, _val_ds, test_ds = TKGDataset.build_splits_and_update_config(dict(toy_cfg))
            sample_batch = train_ds.collate_fn([train_ds[0]])

            # Verify all 14 variants (Reference + 13 ablations across Groups A, B, C, D) run forward & backward cleanly!
            for spec in specs:
                m_cfg = _deep_update(base_m_cfg, spec.model_overrides)
                d_cfg = _deep_update(dict(toy_cfg), spec.dataset_overrides)
                with self.subTest(variant=spec.variant_id), torch.random.fork_rng():
                    torch.manual_seed(19)
                    mdl = ns['Model'].from_config(m_cfg, d_cfg, train_ds.num_nodes, train_ds.num_rels)
                    logger = SimpleNamespace(get_log_dir=lambda: root, log=lambda *args: None)
                    tr = Trainer(mdl, logger, m_cfg, dict(ns['train_config'], device='cpu'), d_cfg)
                    ent_sc, rel_sc, tq = tr._forward_batch(sample_batch, return_pair_only=True)
                    loss, _ = tr.loss_composer(ent_score=ent_sc, rel_score=rel_sc, target_quads=tq, auxiliary=tr._last_auxiliary)
                    self.assertTrue(torch.isfinite(loss).item())
                    loss.backward()

            # Verify single-pass checkpoint proof bundle + Markdown ledger + PDF/PNG figure generation:
            logger = SimpleNamespace(get_log_dir=lambda: root, log=lambda *args: None)
            ref_mdl = ns['Model'].from_config(base_m_cfg, dict(toy_cfg), train_ds.num_nodes, train_ds.num_rels).eval()
            ref_tr = Trainer(ref_mdl, logger, base_m_cfg, dict(ns['train_config'], device='cpu'), dict(toy_cfg))
            ent_ans, _ = build_filter_answers_from_quads(
                test_ds.train_quads, test_ds.valid_quads, test_ds.test_quads,
                raw_num_rels=test_ds.raw_num_rels, add_inverse=True,
            )
            out_dir = Path(root) / 'proof_out'
            bundle = evaluate_trained_checkpoint_proofs(
                ref_tr, test_ds.get_loader(batch_size=1), test_ds, ent_answers=ent_ans, out_dir=out_dir,
            )
            md_txt = format_checkpoint_proof_markdown(bundle)
            self.assertIn('Proof 1 & 6', md_txt)
            self.assertIn('Proof 3B', md_txt)
            self.assertIn('Proof 5', md_txt)
            import matplotlib.pyplot as plt_local
            figs = plot_checkpoint_proof_figures(bundle, out_dir=out_dir, show=False)
            for f in figs.values():
                plt_local.close(f)
            self.assertTrue((out_dir / 'fig_P3_asymmetric_horizon_discontinuity.pdf').exists())
            self.assertTrue((out_dir / 'fig_P5_multipole_vs_centroid_proof.pdf').exists())
            self.assertTrue((out_dir / 'checkpoint_proof_summary.json').exists())

    def test_recurrent_cache_invalidates_on_load_state_dict_and_anchor_intervention(self):
        from datasets.dataset import TemporalKnowledgeGraph
        ns = notebook_model()
        quads = [
            (0, 0, 2, 10), (1, 1, 3, 10),
            (2, 0, 4, 20), (3, 1, 5, 20),
            (0, 1, 4, 30), (2, 1, 5, 30),
        ]
        tkg = TemporalKnowledgeGraph(quads, num_nodes=7, num_rels=2, add_inverse=True)
        cfg = dict(ns['model_config'], embedding_dim=8, channels=4, num_same_modes=6, num_cross_modes=4, num_peer_modes=4)
        dcfg = dict(history_len=1, max_global_len=2, time_interval=10.0)
        torch.manual_seed(41)
        mdl_a = ns['Model'].from_config(cfg, dcfg, 7, 4).eval()
        torch.manual_seed(97)
        mdl_b = ns['Model'].from_config(cfg, dcfg, 7, 4).eval()

        # Dormant subject `0` at `t=30` (`start_idx=1` with `L=1` uses `[snap_1]` at `t=20`, where `0` is absent!)
        probe_q = torch.tensor([[0, 1, 4, 30], [2, 1, 5, 30]], dtype=torch.long)
        hg = [tkg.get_snapshot(1)]
        gh = [tkg.get_snapshot(0), tkg.get_snapshot(1)]

        with torch.no_grad():
            sc_a, _ = mdl_a(hg, probe_q, [20], 30, gh, [10, 20])
            sc_b_fresh, _ = mdl_b(hg, probe_q, [20], 30, gh, [10, 20])
            self.assertFalse(torch.allclose(sc_a, sc_b_fresh))

            # Loading `mdl_b`'s state_dict into `mdl_a` MUST invalidate `_recurrent_cache` and match `sc_b_fresh` bit-for-bit!
            mdl_a.load_state_dict(mdl_b.state_dict())
            sc_a_loaded, _ = mdl_a(hg, probe_q, [20], 30, gh, [10, 20])
            torch.testing.assert_close(sc_a_loaded, sc_b_fresh, rtol=1e-6, atol=1e-6)

            # Counterfactual `mdl_a.identity_anchor_gate = None` MUST NOT reuse anchored `_recurrent_cache`:
            mdl_no_anc = ns['Model'].from_config(dict(cfg, use_identity_anchor=False), dcfg, 7, 4).eval()
            mdl_no_anc.load_state_dict(mdl_b.state_dict(), strict=False)
            sc_no_anc_fresh, _ = mdl_no_anc(hg, probe_q, [20], 30, gh, [10, 20])

            saved_gate = mdl_a.identity_anchor_gate
            try:
                mdl_a.identity_anchor_gate = None
                sc_a_no_anc, _ = mdl_a(hg, probe_q, [20], 30, gh, [10, 20])
            finally:
                mdl_a.identity_anchor_gate = saved_gate
            torch.testing.assert_close(sc_a_no_anc, sc_no_anc_fresh, rtol=1e-6, atol=1e-6)

    def test_representation_xray_audit_and_dashboard_execute_cleanly(self):
        from analysis.representation_xray import (
            audit_core_representations,
            format_xray_report,
            plot_xray_dashboard,
        )
        ns = notebook_model()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'toy'
            path.mkdir()
            (path / 'stat.txt').write_text('9 2 5\n')
            (path / 'train.txt').write_text(
                '0 0 2 10\n1 0 2 20\n1 0 3 20\n1 0 4 20\n0 1 7 20\n'
                '0 0 2 40\n0 0 3 40\n0 0 4 40\n2 1 5 40\n'
            )
            (path / 'valid.txt').write_text('3 1 4 70\n')
            (path / 'test.txt').write_text('0 0 3 90\n0 0 7 90\n3 0 5 90\n6 0 2 90\n')
            dcfg = dict(dataset='toy', data_root=root, history_len=2, max_global_len=3, add_inverse=True)
            train_ds, _, test_ds = TKGDataset.build_splits_and_update_config(dcfg)
            mcfg = dict(ns['model_config'], embedding_dim=8, channels=4, num_same_modes=8, num_inductive_modes=4)
            model = ns['Model'].from_config(mcfg, dcfg, train_ds.num_nodes, train_ds.num_rels)
            model.train()
            logger = SimpleNamespace(get_log_dir=lambda: root, log=lambda *args: None)
            trainer = Trainer(model, logger, mcfg, dict(ns['train_config'], device='cpu'), dcfg)
            ent_ans, _ = build_filter_answers_from_quads(
                test_ds.train_quads, test_ds.valid_quads, test_ds.test_quads,
                include_relations=False, raw_num_rels=test_ds.raw_num_rels, add_inverse=True,
            )
            xray_dir = Path(root) / 'xray_out'
            bundle = audit_core_representations(
                trainer, test_ds.get_loader(), test_ds, ent_answers=ent_ans, out_dir=xray_dir
            )
            # Must restore model.training mode cleanly after audit:
            self.assertTrue(model.training)
            self.assertGreater(bundle['total_test_queries'], 0)
            self.assertGreater(bundle['module1_entity_manifold']['effective_rank_Estar'], 1.0)
            self.assertEqual(bundle['module3_dual_sphere']['mean_Psi_norm_cold'], 0.0)
            md_text = format_xray_report(bundle)
            self.assertIn('Pole Recall (Same / Cross / Peer)', md_text)
            pdf_path = plot_xray_dashboard(bundle, out_dir=xray_dir, show=False)
            self.assertTrue(pdf_path.exists())
            self.assertTrue((xray_dir / 'fig_xray_4module_representations.png').exists())
            self.assertTrue((xray_dir / 'xray_regime_funnel_and_logits.csv').exists())


if __name__ == '__main__':
    unittest.main()
