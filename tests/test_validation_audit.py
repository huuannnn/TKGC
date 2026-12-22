"""Stage A diagnostics on causal toy snapshots and controlled native scores."""
import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from dataset import TKGDataset
from diagnose_validation import (
    _comparison_summary, _mixed_hits, _mixed_summary, _previous_reference, _responsibilities, _transitions, audit_validation,
)
from test_range_retrieval import notebook_model
from trainer import Trainer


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
        self.assertLess(result["coverage"]["max_abs_error"], 1e-5)
        by_group = {row["group"]: row for row in result["transitions"]}
        self.assertAlmostEqual(by_group["micro"]["post"], native, places=12)
        self.assertEqual(by_group["mixed"]["queries"], 1)
        self.assertEqual(result["mixed_hits"][0]["queries"], 1)
        self.assertEqual(result["mixed_hits"][1]["post_both"], 1.)
        self.assertEqual(by_group["mixed_new"]["n"], 3)
        self.assertEqual(by_group["mixed_surviving"]["n"], 1)
        self.assertEqual(by_group["reappearing"]["n"], 2)
        # NumPy and Torch reduce the same reciprocal ranks in different orders.
        self.assertAlmostEqual(by_group["macro"]["post"], result["paired"][-1]["post"], places=14)
        self.assertEqual(sum(r["n"] for r in result["entity_status"] if r["group"] == "all"), 14)
        for row in result["queries"]:
            self.assertLess(row["previous_t"], row["t"])
            self.assertAlmostEqual(sum(row["gamma_"+k] for k in ("base", "match", "other", "residual")), 1., places=5)
            if row["t"] == 30 and row["s"] == 8:
                self.assertFalse(row["subject_seen"] or row["object_seen"])
            if row["t"] == 80 and row["s"] == 0:
                self.assertTrue(row["surviving"])
                self.assertEqual(row["previous_t"], 30)
        comparisons = {r["positive"]: r for r in result["comparison_queries"] if r["mixed"]}
        self.assertEqual(comparisons["new"]["pairs"], 4)
        self.assertEqual(comparisons["surviving"]["pairs"], 2)
        for key in ("coverage", "queries", "transitions", "transfer", "entity_status", "competition"):
            self.assertTrue((self.root / (key+".csv")).is_file())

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
        self.assertTrue(all(math.isnan(row["base"]) for row in empty["transitions"]))
        self.assertTrue(all(math.isnan(row["post_win"]) for row in empty["competition"]))
        with patch.object(self.ds, "mode", "test"), self.assertRaisesRegex(ValueError, "Expected valid"):
            audit_validation(self.tr, Loader(), None)

    def test_invalid_history_and_missing_base_restore_probes(self):
        batch = self.ds.collate_fn([self.ds[0]])
        class Loader(list):
            dataset = self.ds
        self.tr.model.train()
        with self.assertRaisesRegex(ValueError, "Non-causal"):
            audit_validation(self.tr, Loader([(*batch[:-1], [[5, 30]])]), None)
        original = self.tr._forward_batch
        def broken(*args, **kwargs):
            out = original(*args, **kwargs)
            del self.tr._last_auxiliary["comp_pair_ent_score"]
            return out
        with patch.object(self.tr, "_forward_batch", side_effect=broken), self.assertRaisesRegex(KeyError, "comp_pair"):
            audit_validation(self.tr, Loader([batch]), None)
        comp = self.tr.model.inductive_composer
        self.assertTrue(comp.training)
        self.assertNotIn("_range_scores", vars(comp))
        self.assertFalse(comp._forward_hooks)

    def test_uniform_ties_and_candidate_level_strict_wins(self):
        harmonic = np.r_[0., np.cumsum(1. / np.arange(1, 7))]
        old = _previous_reference(True, 2, 5, harmonic)
        self.assertAlmostEqual(old["previous_rr"], (1 + 1/2 + 1/3)/3)
        self.assertAlmostEqual(old["previous_h1"], 1/3)
        new = _previous_reference(False, 2, 5, harmonic)
        self.assertAlmostEqual(new["previous_rr"], (1/3 + 1/4 + 1/5)/3)
        self.assertEqual(new["previous_h3"], 1/3)
        rows = [dict(s=0, r=0, o=o, t=7) for o in [1, 4, 4]]
        scores = torch.tensor([[0., 5., 1., 3., 3., 0.]])
        items = _transitions(rows, {(0, 0): {1, 2, 3}}, [0]*3, scores, -scores, harmonic)
        summary = _comparison_summary(items)
        self.assertEqual(summary[0]["base_win"], 1.)
        self.assertEqual(summary[2]["base_win"], .5)
        self.assertEqual(summary[2]["base_tie"], .5)
        self.assertEqual(summary[2]["post_win"], 0.)
        self.assertEqual(summary[2]["pairs"], 2)
        # In the original list, one survivor and the duplicated new ID rank in top 3.
        _mixed_hits(rows, torch.zeros(3, dtype=torch.long), torch.tensor([1, 4, 4]), scores, -scores)
        joint = _mixed_summary(rows)
        self.assertEqual(joint[0]["queries"], 1)
        self.assertEqual(joint[0]["base_both"], 1.)
        self.assertEqual(joint[0]["post_both"], 0.)
        self.assertEqual(joint[0]["delta_both"], -1.)
        self.assertTrue(math.isnan(_mixed_summary([])[0]["base_both"]))

    def test_explicit_transfer_excludes_residual_and_checks_reconstruction(self):
        base = torch.zeros(1, 3)
        bundle = dict(active_pairs=torch.tensor([0]), facet_ent_id=torch.tensor([[1, 2, -1]]),
                      facet_valid=torch.ones(1, 3, dtype=torch.bool), facet_eta=torch.zeros(1, 3, 2),
                      log_z_facet=torch.full((1, 3), math.log(3)), comp_log_alpha=torch.tensor([.1]).log(),
                      facet_log_alpha=torch.tensor([[.2, .3, .4]]).log())
        args = (torch.tensor([0, 0]), torch.tensor([1, 0]), torch.ones(3, 2), bundle)
        post = base.log_softmax(-1)
        features = _responsibilities(base, post, *args)
        np.testing.assert_allclose(features["gamma_other"], [.3, .5], atol=1e-6)
        np.testing.assert_allclose(features["gamma_match"], [.2, 0], atol=1e-6)
        np.testing.assert_allclose(features["gamma_residual"], [.4, .4], atol=1e-6)
        with self.assertRaises(AssertionError):
            _responsibilities(base, post + 1, *args)
