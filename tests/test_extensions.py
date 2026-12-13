"""Focused fixtures for the exploratory experiments."""

import json
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from graphsage_ablation import initial_state_hash
from graphsage_validation import modality_features
from multiseed_ablation import summarize_rows
from modality_sensitivity import FRACTIONS, mask_order, mask_prefix
from preference_evaluation import preference_loss
from cold_start import build_catalog, centroid_scores, cold_cases
from content_data import sha256
from poster_downstream import paired_exports
from resnet_finetune import (batchnorm_hash, build_model, restore_checkpoint, save_checkpoint,
                            tensor_hash, training_mode, verify_export)


class ExtensionTests(unittest.TestCase):
    def test_e7_head_initialization_layer4_scope_and_batchnorm(self):
        frozen = build_model(3, "frozen", weights=None)
        tuned = build_model(3, "layer4", weights=None)
        self.assertEqual(tensor_hash(frozen.state_dict().items()), tensor_hash(tuned.state_dict().items()))
        self.assertEqual({name for name, p in frozen.named_parameters() if p.requires_grad}, {"fc.weight", "fc.bias"})
        self.assertEqual({name for name, p in tuned.named_parameters() if p.requires_grad},
                         {name for name, _ in tuned.named_parameters() if name.startswith(("fc.", "layer4."))})
        signature = batchnorm_hash(tuned)
        training_mode(tuned)
        self.assertTrue(all(not m.training for m in tuned.modules() if isinstance(m, torch.nn.BatchNorm2d)))
        self.assertEqual(signature, batchnorm_hash(tuned))

    def test_e7_resume_restores_optimizer_and_rejects_changed_run(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.Adam(model.parameters())
            model(torch.ones(1, 2)).sum().backward()
            optimizer.step()
            save_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                   "loss_history": [{"epoch": 1}], "signature": "first"})
            other = torch.nn.Linear(2, 1)
            resumed = torch.optim.Adam(other.parameters())
            self.assertEqual(restore_checkpoint(path, "first", other, resumed), [{"epoch": 1}])
            self.assertTrue(torch.equal(model.weight, other.weight))
            self.assertEqual(len(resumed.state), len(optimizer.state))
            with self.assertRaises(ValueError):
                restore_checkpoint(path, "changed", other, resumed)

    def test_e7_export_checks_catalog_ids_and_availability(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.npz"
            catalog = [{"movieId": 10}, {"movieId": 20}]
            data = np.zeros((2, 512), dtype=np.float32)
            np.savez(path, movie_ids=[10, 20], features=data, available=[True, False])
            verify_export(path, catalog, catalog[:1])
            np.savez(path, movie_ids=[10, 10], features=data, available=[True, False])
            with self.assertRaises(ValueError):
                verify_export(path, catalog, catalog[:1])

    def test_e7_downstream_requires_matched_full_export_records(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            status = root / "poster_status.csv"
            status.write_text("partition,movieId,status\ncatalog,10,decoded\ncatalog,20,missing_reference\n")
            catalog = {10: {"has_poster": "1"}, 20: {"has_poster": "0"}}
            for arm in ("frozen", "layer4"):
                target = root / arm
                target.mkdir()
                features = target / "features.npz"
                np.savez(features, movie_ids=[10, 20], features=np.zeros((2, 512), np.float32), available=[True, False])
                config = target / "config.json"
                config.write_text(json.dumps({"smoke": False, "arm": arm, "epochs": 5, "initial_head_sha256": "same",
                                               "inputs": {"manifest": "same"}, "poster_status_sha256": sha256(status)}))
                (target / "validation_metrics.json").write_text(json.dumps({"export_verified": True,
                   "feature_sha256": sha256(features), "config_sha256": sha256(config)}))
            exports, _, _ = paired_exports(root, catalog, "same")
            self.assertEqual(list(exports), ["frozen", "layer4"])
            features = root / "layer4/features.npz"
            np.savez(features, movie_ids=[10, 20], features=np.zeros((2, 512), np.float32), available=[False, True])
            with self.assertRaises(ValueError):
                paired_exports(root, catalog, "same")

    def test_e6_catalog_precedes_future_ratings_and_retains_cold_movies(self):
        rows = {i: {"title": title} for i, title in enumerate(("Warm (1999)", "Cold (2000)", "New (2001)",
                      "Unknown", "Ambiguous (1999) (2000)"), 1)}
        catalog, excluded = build_catalog(rows, {1}, 2001)
        self.assertEqual(catalog, [2])
        self.assertEqual(excluded, {"prefix_interactions": 1, "cutoff_year_or_later": 1, "missing_or_ambiguous_year": 2})
        cases, counts = cold_cases([(1, 2, 4, 3), (2, 2, 5, 3), (1, 3, 5, 3)], {1}, set(catalog))
        self.assertEqual(cases[1]["relevance"]["primary"], {2})
        self.assertEqual(counts, {"eligible_events": 1, "unknown_user": 1, "outside_cold_catalog": 1})

    def test_e6_cosine_centroid_keeps_zeros_for_missing_data(self):
        vectors = {1: np.array([4., 0.]), 2: np.array([0., 0.])}
        flags = {1: True, 2: False}
        catalog = [3, 4]
        candidates = np.array([[1., 0.], [0., 0.]])
        scores, usable = centroid_scores({1, 2}, vectors, flags, catalog, candidates)
        self.assertTrue(usable)
        np.testing.assert_equal(scores, [1, 0])
        empty, usable = centroid_scores({2}, vectors, flags, catalog, candidates)
        self.assertFalse(usable)
        np.testing.assert_equal(empty, [0, 0])

    def test_e5_observed_targets_and_unobserved_pairwise_gradients(self):
        logits = torch.tensor([1., -1., 0., 9.], requires_grad=True)
        loss = preference_loss(logits, torch.tensor([1., 0.]))
        self.assertAlmostEqual(loss.item(), 1.25 * math.log1p(math.exp(-1)), places=6)
        loss.backward()
        self.assertLess(float(logits.grad[0]), 0)
        self.assertGreater(float(logits.grad[1]), 0)
        self.assertGreater(float(logits.grad[2]), 0)
        self.assertEqual(float(logits.grad[3]), 0)

    def test_e5_all_low_batch_has_no_unobserved_loss(self):
        logits = torch.tensor([0., 12.], requires_grad=True)
        loss = preference_loss(logits, torch.tensor([0.]))
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([0.5, 0.]))

    def test_e4_mask_prefixes_are_nested_and_keep_fixed_endpoints(self):
        eligible = set(range(1, 20))
        order = mask_order(eligible, 201)
        self.assertEqual(order, mask_order(reversed(sorted(eligible)), 201))
        self.assertNotEqual(order, mask_order(eligible, 202))
        masks = [set(mask_prefix(order, percent)) for percent in FRACTIONS]
        self.assertEqual([len(mask) for mask in masks], [0, 1, 4, 9, 14, 19])
        self.assertEqual(masks[-1], eligible)
        self.assertTrue(all(left <= right for left, right in zip(masks, masks[1:])))

    def test_e3_random_block_and_initial_weights_follow_seed(self):
        block = modality_features("random", {}, 3, "cpu", seed=101)
        self.assertTrue(torch.equal(block, modality_features("random", {}, 3, "cpu", seed=101)))
        self.assertFalse(torch.equal(block, modality_features("random", {}, 3, "cpu", seed=102)))
        self.assertEqual(initial_state_hash(2, 1284, 101), initial_state_hash(2, 1284, 101))
        self.assertNotEqual(initial_state_hash(2, 1284, 101), initial_state_hash(2, 1284, 102))

    def test_e3_reports_signed_paired_difference_and_sample_sd(self):
        rows = [dict(cohort="primary", metric="recall_at_10", control=a, content=b, content_minus_control=b-a)
                for a, b in ((0.1, 0.3), (0.4, 0.3), (0.5, 0.4))]
        summary = summarize_rows(rows)[0]
        self.assertAlmostEqual(summary["content_minus_control_mean"], 0)
        self.assertAlmostEqual(summary["content_minus_control_sample_sd"], 0.03 ** 0.5)
