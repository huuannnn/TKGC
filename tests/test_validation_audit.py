"""Validation diagnostics tests on causal toy snapshots."""
import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from datasets.dataset import TKGDataset
from diagnostics.diagnose_validation import audit_validation
from profiling.notebook import notebook_model
from training.trainer import Trainer


class ValidationDiagnostics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        path = self.root / "toy"
        path.mkdir()
        (path / "stat.txt").write_text("10 2 5\n")
        (path / "train.txt").write_text(
            "0 0 6 5\n1 0 7 5\n0 0 1 20\n0 0 2 20\n0 0 3 20\n4 1 2 20\n")
        # 1 survives, 2 and 3 disappear, 5 is new (duplicated), 6 reappears.
        (path / "valid.txt").write_text(
            "0 0 1 30\n0 0 5 30\n0 0 5 30\n0 0 6 30\n8 1 9 30\n0 0 5 80\n4 1 7 80\n")
        (path / "test.txt").write_text("4 1 9 100\n")
        cfg = dict(dataset="toy", data_root=tmp.name, history_len=1, max_global_len=2, add_inverse=True)
        self.ds = TKGDataset(mode="valid", **cfg)
        ns = notebook_model()
        with torch.random.fork_rng():
            torch.manual_seed(17)
            model = ns["Model"].from_config(ns["model_config"], cfg, self.ds.num_nodes, self.ds.num_rels)
        logger = SimpleNamespace(get_log_dir=lambda: tmp.name, log=lambda *args: None)
        self.tr = Trainer(model, logger, ns["model_config"], dict(ns["train_config"], device="cpu"), cfg)

    def test_full_validation_matches_trainer_and_preserves_native_state(self):
        loader, tr = self.ds.get_loader(), self.tr
        answers = tr._resolve_val_ent_answers(loader)
        _, native = tr._run_val_epoch(loader, ent_answers=answers)
        tr.model.train()
        tr.model.ent_decoder.eval()
        before = {k: v.clone() for k, v in tr.model.state_dict().items()}
        old = tr._last_auxiliary = tr.model.last_auxiliary = {}
        rng = torch.get_rng_state()
        # Access to test labels would raise. Inverse queries still use the validation filter.
        with patch.object(self.ds, 'test_quads', object()), redirect_stdout(io.StringIO()), \
             patch.object(tr.model, 'forward', wraps=tr.model.forward) as forward:
            result = audit_validation(tr, loader, self.root)
        self.assertEqual(forward.call_count, 2)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertTrue(tr.model.training)
        self.assertFalse(tr.model.ent_decoder.training)
        self.assertIs(tr.model.last_auxiliary, old)
        self.assertIs(tr._last_auxiliary, old)
        torch.testing.assert_close(tr.model.state_dict(), before, atol=0, rtol=0)
        self.assertIn("Full Validation Split", result["validation_text"])
        self.assertNotIn("Full Test Split", result["text"])
        self.assertTrue(result["coverage"]["full"])
        self.assertEqual(result["coverage"]["evaluated"], 14)
        self.assertLess(result["coverage"]["max_abs_log_partition"], 1e-5)
        self.assertAlmostEqual(result["groups"]["all"]["mrr"], native, places=12)
        self.assertEqual(result["groups"]["mixed_new"]["count"], 3)
        self.assertEqual(result["groups"]["mixed_surviving"]["count"], 1)
        self.assertEqual(sum(row["count"] for row in result["by_regime"].values()), 14)
        for row in result["queries"]:
            self.assertLess(row["previous_t"], row["t"])
            if row["t"] == 30 and row["s"] == 8:
                self.assertFalse(row["subject_seen"] or row["object_seen"])
            if row["t"] == 80 and row["s"] == 0:
                self.assertTrue(row["surviving"])
                self.assertEqual(row["previous_t"], 30)
        for key in ("coverage", "queries", "regimes"):
            self.assertTrue((self.root / (key + ".csv")).is_file())

    def test_partial_empty_and_wrong_split(self):
        batch = self.ds.collate_fn([self.ds[0]])
        class Loader(list):
            dataset = self.ds
        with redirect_stdout(io.StringIO()):
            partial = audit_validation(self.tr, Loader([batch]), None)
            empty = audit_validation(self.tr, Loader(), None)
        self.assertIn("Partial Validation Evaluation", partial["text"])
        self.assertEqual(partial["coverage"]["skipped"], 4)
        self.assertEqual(empty["coverage"]["batches_skipped"], 2)
        self.assertTrue(all(math.isnan(row["mrr"]) for row in empty["groups"].values()))
        self.assertTrue(math.isnan(empty["macro_mrr"]))
        with patch.object(self.ds, "mode", "test"), self.assertRaisesRegex(ValueError, "Expected valid"):
            audit_validation(self.tr, Loader(), None)

    def test_invalid_history_and_missing_scores_restore_probes(self):
        batch = self.ds.collate_fn([self.ds[0]])
        class Loader(list):
            dataset = self.ds
        self.tr.model.train()
        with self.assertRaisesRegex(ValueError, "Non-causal"):
            audit_validation(self.tr, Loader([(*batch[:-1], [[5, 30]])]), None)
        original = self.tr._forward_batch
        def broken(*args, **kwargs):
            out = original(*args, **kwargs)
            del self.tr._last_auxiliary["pair_ent_score"]
            return out
        with patch.object(self.tr, "_forward_batch", side_effect=broken), self.assertRaisesRegex(KeyError, "pair_ent_score"):
            audit_validation(self.tr, Loader([batch]), None)
        comp = self.tr.model.inductive_composer
        self.assertTrue(comp.training)
        self.assertFalse(comp._forward_hooks)

    def test_best_checkpoint_saves_strict_peak_while_patience_uses_min_delta(self):
        tr = self.tr
        tr.min_delta = 1e-4
        saved_calls = []
        with patch.object(tr, "save_checkpoint", side_effect=lambda name: saved_calls.append(name)):
            best_p, bad, saved, best_s = tr._update_best_checkpoint(
                0.87000, float("-inf"), 0, maximize=True, best_saved_metric=float("-inf")
            )
            self.assertEqual((best_p, bad, saved, best_s), (0.87000, 0, True, 0.87000))
            # Sub-min_delta gain (+0.00006 < 1e-4) MUST still overwrite best.pt while incrementing patience bad_epochs:
            best_p, bad, saved, best_s = tr._update_best_checkpoint(
                0.87006, best_p, bad, maximize=True, best_saved_metric=best_s
            )
            self.assertEqual((best_p, bad, saved, best_s), (0.87000, 1, True, 0.87006))
            # Lower metric neither saves nor resets bad_epochs:
            best_p, bad, saved, best_s = tr._update_best_checkpoint(
                0.87004, best_p, bad, maximize=True, best_saved_metric=best_s
            )
            self.assertEqual((best_p, bad, saved, best_s), (0.87000, 2, False, 0.87006))
            # Gain exceeding min_delta (+0.00020 > 1e-4) saves best.pt AND resets bad_epochs to 0:
            best_p, bad, saved, best_s = tr._update_best_checkpoint(
                0.87020, best_p, bad, maximize=True, best_saved_metric=best_s
            )
            self.assertEqual((best_p, bad, saved, best_s), (0.87020, 0, True, 0.87020))
        self.assertEqual(saved_calls, ["best.pt", "best.pt", "best.pt"])
