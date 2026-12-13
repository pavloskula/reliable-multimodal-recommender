"""Small fixtures for the frozen pipeline's evaluation invariants."""

import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from graphsage_validation import (  # noqa: E402
    check_graph, mean_graph, modality_features, normalized_feature_arrays, open_features, split_edges, stress_plan,
)
from prepare_data import split_ratings  # noqa: E402
from rank_validation import evaluate, evaluation_cases, rank_candidates, training_history  # noqa: E402
from rolling_evaluation import fit_final, split_window  # noqa: E402
from temporal_coverage import scan_windows, select_windows  # noqa: E402


def ranking_case(relevant):
    return {"candidates": set(range(1, 13)), "relevance": {"primary": relevant, "secondary": relevant, "sparse": set()}}


class RankingTests(unittest.TestCase):
    def test_recall_is_macro_averaged_over_supported_users(self):
        cases = {1: ranking_case({1, 10, 11, 12}), 2: ranking_case({11}), 3: ranking_case(set())}
        metrics = evaluate(cases, {user: list(range(1, 11)) for user in cases})
        self.assertEqual(metrics["primary"]["recall_at_10"], 0.25)
        self.assertEqual(metrics["primary"]["users"], 2)
        self.assertEqual(metrics["primary"]["relevant_pairs"], 5)
        self.assertIsNone(metrics["sparse"]["recall_at_10"])

    def test_ndcg_discount_and_ideal_at_ten(self):
        ranks = [1, *range(3, 12)]
        metrics = evaluate({1: ranking_case(set(range(2, 13)))}, {1: ranks})
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, 11))
        self.assertAlmostEqual(metrics["primary"]["ndcg_at_10"], (ideal - 1) / ideal)

    def test_filters_unseen_users_movies_and_training_history(self):
        train = [(1, 10, 0.5, 1), (2, 11, 4, 1), (2, 12, 4, 1), (2, 13, 4, 1)]
        window = [(1, 10, 5, 2), (1, 11, 4, 2), (1, 12, 3.5, 2), (1, 99, 5, 2), (3, 99, 5, 2)]
        cases, coverage = evaluation_cases(window, *training_history(train))
        self.assertEqual(set(cases), {1})
        self.assertEqual(cases[1]["candidates"], {11, 12, 13})
        self.assertEqual(cases[1]["relevance"], {"primary": {11}, "secondary": {11, 12}, "sparse": {11}})
        self.assertEqual({name: row["events"] for name, row in coverage["excluded_events_by_reason"].items()},
                         {"unseen_user": 1, "unseen_movie": 1, "rated_in_train": 1})
        self.assertEqual(rank_candidates(cases[1]["candidates"], {10: 9, 12: 2, 11: 2}), [11, 12, 13])

    def test_rejects_duplicate_or_non_candidate_ranks(self):
        for invalid in ([1] * 10, [*range(1, 10), 90]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                evaluate({1: ranking_case({1})}, {1: invalid})


class SplitAndFeatureTests(unittest.TestCase):
    def test_e2_prefix_and_window_are_separate_and_bound_to_development(self):
        rows = [(1, i, 4, timestamp) for i, timestamp in enumerate((1, 2, 2, 3, 4, 4, 5), 1)]
        prefix, window = split_window(rows, 2, 4)
        self.assertEqual([row[3] for row in prefix], [1, 2, 2])
        self.assertEqual([row[3] for row in window], [3, 4, 4])
        with self.assertRaises(ValueError):
            split_window(rows, 4, 6)

    def test_rolling_window_preserves_ties_at_both_boundaries(self):
        times = [*range(1, 10), 10, 10, 11, 11, *range(12, 19)]
        row = scan_windows([(1, i, 4, timestamp) for i, timestamp in enumerate(times, 1)])[0]
        self.assertEqual((row["cutoff"], row["end"]), (10, 11))
        self.assertEqual((row["train_events"], row["window_events"]), (11, 2))

    def test_rolling_selection_prefers_more_disjoint_qualified_windows(self):
        rows = [dict(window=name, cutoff=start, end=end, primary_users=primary, sparse_users=10, qualifies=valid)
                for name, start, end, primary, valid in (("a", 1, 3, 25, True), ("b", 2, 4, 100, True),
                                                         ("c", 3, 5, 25, True), ("d", 5, 6, 25, True),
                                                         ("e", 6, 7, 100, False))]
        self.assertEqual(select_windows(rows), ["a", "c", "d"])
        rows[1]["primary_users"] = 25
        self.assertEqual(select_windows(rows[:2]), ["a"])

    def test_tied_cutoff_events_stay_in_earlier_partitions(self):
        times = [*range(1, 16), 16, 16, 18, 18, 20]
        rows = [dict(userId=str(i), movieId="1", rating="4", timestamp=str(t)) for i, t in enumerate(times, 1)]
        parts, summary = split_ratings(rows[::-1], {1})
        self.assertEqual((summary["train_cutoff"], summary["validation_cutoff"]), (16, 18))
        self.assertEqual([len(part) for part in parts.values()], [17, 2, 1])
        self.assertEqual([int(row["timestamp"]) for row in parts["validation"]], [18, 18])
        self.assertEqual([row["userId"] for row in parts["train"][-2:]], ["17", "16"])
        self.assertEqual(summary["input_events"], sum(map(len, parts.values())))

    def test_aligns_shuffled_features_by_movie_id(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.npz"
            np.savez(path, movie_ids=np.array([20, 10]), features=np.array([[0, 0], [3, 4]], dtype=np.float32),
                     available=np.array([False, True]))
            catalog = {10: {"has_plot": "1"}, 20: {"has_plot": "0"}}
            export, report = open_features(path, catalog, 2, "has_plot")
            vectors, flags = normalized_feature_arrays({"text": export}, [10, 20], "cpu")["text"]
            torch.testing.assert_close(vectors, torch.tensor([[0.6, 0.8], [0, 0]]))
            self.assertEqual(flags.tolist(), [True, False])
            self.assertEqual((report["available"], report["missing"]), (1, 1))

    def test_rejects_duplicate_ids_and_wrong_availability(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "features.npz"
            catalog = {10: {"has_plot": "1"}, 20: {"has_plot": "0"}}
            for ids, flags in (([10, 10], [True, False]), ([10, 20], [False, True])):
                np.savez(path, movie_ids=np.array(ids), features=np.zeros((2, 2), np.float32), available=np.array(flags))
                with self.subTest(ids=ids, flags=flags), self.assertRaises(ValueError):
                    open_features(path, catalog, 2, "has_plot")


class GraphTests(unittest.TestCase):
    def test_e2_training_returns_last_epoch_with_loss_only(self):
        graph = mean_graph([(1, 10)], {1: 0}, {10: 0, 11: 1}, "cpu")
        model, curve, elapsed, _ = fit_final(torch.eye(2), graph, torch.tensor([[0, 0]]),
                                             torch.tensor([[0, 1]]), 1, 2)
        self.assertEqual([row["epoch"] for row in curve], [1, 2])
        self.assertTrue(all(set(row) == {"epoch", "loss"} and math.isfinite(row["loss"]) for row in curve))
        self.assertEqual(model.movie_input.in_features, 2)
        self.assertGreater(elapsed, 0)

    def test_separates_supervision_and_checks_both_directions(self):
        history = {1: {10, 11, 12}, 2: {13, 14, 15}}
        users, movies = list(history), list(range(10, 16))
        upos = {u: i for i, u in enumerate(users)}
        mpos = {m: i for i, m in enumerate(movies)}
        heldout = (1, 13)
        edges = split_edges(history, movies, [(*heldout, 4, 2)])
        message = set(edges["message_passing"])
        positives = set(edges["supervised_positive"])
        self.assertTrue(message.isdisjoint(positives))
        self.assertEqual(message | positives, set(edges["validation_graph"]))
        self.assertTrue(set(edges["validation_graph"]).isdisjoint(edges["supervised_negative"]))
        graph = mean_graph(edges["message_passing"], upos, mpos, "cpu")
        check_graph(graph, message, users, movies, {heldout} | positives)
        contaminated = mean_graph([*edges["message_passing"], heldout], upos, mpos, "cpu")
        for reverse, forward in ((graph[0], contaminated[1]), (contaminated[0], graph[1])):
            with self.assertRaises(ValueError):
                check_graph((reverse, forward), message, users, movies, {heldout} | positives)

    def test_rejects_missing_or_extra_graph_direction(self):
        graph = mean_graph([(1, 10)], {1: 0}, {10: 0}, "cpu")
        for malformed in ((), graph[:1], (graph[1],), (*graph, graph[0])):
            with self.subTest(directions=len(malformed)), self.assertRaisesRegex(ValueError, "both adjacency directions"):
                check_graph(malformed, {(1, 10)}, [1], [10], set())

    def test_masks_selected_modalities_and_their_flags(self):
        arrays = {"poster": (torch.tensor([[2.], [3.], [0.]]), torch.tensor([True, True, False])),
                  "text": (torch.tensor([[4.], [5.], [6.]]), torch.tensor([True, True, True]))}
        observed = modality_features("multimodal", arrays, 3, "cpu")
        for mask_poster, mask_plot, expected in ((True, False, [0, 5, 0, 1]), (False, True, [3, 0, 1, 0]),
                                                  (True, True, [0, 0, 0, 0])):
            masked = modality_features("multimodal", arrays, 3, "cpu", [1], mask_poster, mask_plot)
            self.assertEqual(masked[1].tolist(), expected)
            torch.testing.assert_close(masked[[0, 2]], observed[[0, 2]])
        torch.testing.assert_close(modality_features("multimodal", arrays, 3, "cpu"), observed)

    def test_stress_mask_samples_candidates_with_both_modalities(self):
        movies = list(range(1, 7))
        arrays = {"poster": (None, torch.tensor([True, True, True, True, False, True])),
                  "text": (None, torch.ones(6, dtype=torch.bool))}
        cases = {1: {"candidates": {1, 2, 3, 4, 5}}}
        indices, report = stress_plan(arrays, cases, movies, seed=44)
        self.assertEqual((report["eligible_movies"], len(indices)), (4, 1))
        self.assertIn(movies[indices[0]], {1, 2, 3, 4})
        self.assertEqual((indices, report), stress_plan(arrays, cases, movies, seed=44))
