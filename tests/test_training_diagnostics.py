import copy
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

from profiling.notebook import notebook_model
from datasets.dataset import TKGDataset
from training.trainer import Trainer


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        path = self.root / 'toy'
        path.mkdir()
        (path / 'stat.txt').write_text('9 2 6\n')
        (path / 'train.txt').write_text(
            '0 0 2 10\n1 0 3 10\n1 0 4 10\n0 0 3 20\n1 0 3 20\n1 0 2 20\n'
            '0 0 3 30\n0 0 2 30\n0 1 7 30\n1 0 4 30\n2 0 3 30\n0 0 3 40\n')
        (path / 'valid.txt').write_text('0 0 3 50\n1 0 7 50\n1 0 3 50\n3 1 4 60\n')
        (path / 'test.txt').write_text('0 0 5 90\n')
        self.ns = notebook_model()

    def fit(self, enabled):
        torch.manual_seed(17)
        cfg = dict(dataset='toy', data_root=str(self.root), history_len=2, max_global_len=3)
        ds, val, _ = TKGDataset.build_splits_and_update_config(cfg)
        mc = self.ns['model_config']
        model = self.ns['Model'].from_config(mc, cfg, ds.num_nodes, ds.num_rels)
        logger = Mock()
        logger.get_log_dir.return_value = str(self.root / str(enabled))
        trainer = Trainer(model, logger, mc, dict(self.ns['train_config'], device='cpu', max_epochs=3), cfg)
        h = trainer.fit(ds.get_loader(), val.get_loader(), diagnostics=enabled)
        return trainer, h, torch.get_rng_state()

    def test_same_training_with_diagnostics(self):
        with torch.random.fork_rng():
            control, ref, rng = self.fit(False)
            trainer, h, current = self.fit(True)
        self.assertTrue(torch.equal(rng, current))
        for key in ref:
            self.assertEqual(h[key], ref[key])
        self.assertEqual(control.scheduler.state_dict(), trainer.scheduler.state_dict())
        for a, b in [(control.model, trainer.model), (control.optimizer, trainer.optimizer)]:
            torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0, rtol=0)
        for a, b in zip(control.model.parameters(), trainer.model.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)
        with (Path(trainer.save_dir) / 'epoch_diagnostics.csv').open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 3)
        for row, mrr in zip(h['diagnostics'], h['val_mrr'], strict=True):
            self.assertAlmostEqual(row['total'], row['post'], places=5)
            self.assertAlmostEqual(row['post_all_mrr'], mrr)
            self.assertTrue(row['train_full'] and row['val_full'] and row['online_full'])
            self.assertGreater(row['norm_post'], 0.)
            self.assertEqual(row['norm_post_batches'], row['online_batches_expected'])
            self.assertEqual(row['post_all_count'], row['val_expected'])
        trainer.load_checkpoint(str(Path(trainer.chkpt_dir) / 'final.pt'))
        self.assertEqual(len(trainer.diagnostics), 3)

    def test_query_weighted_nll_against_dense_filtered_scores(self):
        with torch.random.fork_rng():
            trainer, h, _ = self.fit(True)
        trainer.model.eval()
        cfg = dict(dataset='toy', data_root=str(self.root), history_len=2, max_global_len=3)
        train, val, _ = TKGDataset.build_splits_and_update_config(cfg)
        with torch.no_grad():
            for split, ds in (("train", train), ("val", val)):
                losses = {"post": []}
                for i in range(len(ds)):
                    batch = ds.collate_fn([ds[i]])
                    _, _, q = trainer._forward_batch(batch, return_pair_only=True)
                    aux = trainer._last_auxiliary
                    for j, (_, _, target, _) in enumerate(q):
                        pair = aux["q_to_pair"][j]
                        others = q[aux["q_to_pair"] == pair, 2]
                        for name, key in (("post", "pair_ent_score"),):
                            scores = aux[key][pair].double().clone()
                            scores[others[others != target]] = -torch.inf
                            losses[name].append(-scores.log_softmax(0)[target])
                for name, values in losses.items():
                    self.assertAlmostEqual(torch.stack(values).mean().item(),
                                           h['diagnostics'][-1][f"{split}_{name}_nll"], places=5)

    def test_invalid_gradient_cannot_update_adam_in_epoch_mode(self):
        with torch.random.fork_rng():
            torch.manual_seed(17)
            cfg = dict(dataset='toy', data_root=str(self.root), history_len=2, max_global_len=16)
            ds, _, _ = TKGDataset.build_splits_and_update_config(cfg)
            mc = self.ns['model_config']
            model = self.ns['Model'].from_config(mc, cfg, ds.num_nodes, ds.num_rels)
            logger = Mock()
            logger.get_log_dir.return_value = str(self.root / 'guard')
            trainer = Trainer(model, logger, mc, dict(self.ns['train_config'], device='cpu'), cfg)
            batch = ds.collate_fn([ds[len(ds)-1]])
            before = [p.detach().clone() for p in model.parameters()]
            handle = model.ent_embedding.register_hook(lambda grad: torch.full_like(grad, float('nan')))
            try:
                with self.assertRaisesRegex(FloatingPointError, 'target_time=.*invalid_gradient_norms'):
                    trainer._step(batch, train=True, _return_tensor=True)
            finally:
                handle.remove()
            self.assertFalse(trainer.optimizer.state)
            for original, param in zip(before, model.parameters(), strict=True):
                torch.testing.assert_close(original, param, rtol=0, atol=0)

    def test_fused_guard_latches_failure_and_preserves_adamw_state(self):
        trainer = Trainer.__new__(Trainer)
        trainer.model = torch.nn.Linear(2, 2)
        trainer.grad_norm = 1.0
        trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), fused=True)
        failures = []

        def update(grad, loss):
            for param in trainer.model.parameters():
                param.grad = torch.full_like(param, grad)
            trainer._guarded_update(torch.tensor(loss), None, failures)

        update(1., 1.)
        before = [p.detach().clone() for p in trainer.model.parameters()]
        state = copy.deepcopy(trainer.optimizer.state_dict())
        update(float('nan'), 1.)
        update(1., 1.)
        self.assertEqual(torch.stack(failures).tolist(), [False, True, True])
        failures.clear()
        update(1., float('inf'))
        self.assertFalse(hasattr(trainer.optimizer, 'found_inf'))
        torch.testing.assert_close(trainer.optimizer.state_dict(), state, rtol=0, atol=0)
        for old, param in zip(before, trainer.model.parameters(), strict=True):
            torch.testing.assert_close(old, param, rtol=0, atol=0)
