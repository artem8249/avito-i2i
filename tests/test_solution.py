import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

from src.avito_ranker.features import batch_personal
from src.avito_ranker.pipeline import (
    FEATURES, GIB, OPEN_CUTOFF, check_space, eligible_targets, evaluate_metrics, g75, load_model, rank_candidates,
)
from src.avito_ranker.retrieval import transitions
from src.avito_ranker.storage import build_edges, scan_edges, scan_snapshots, snapshots, source_partitions
from src.avito_ranker.train import labeled_matrix, prepare_day, train_cutoff, training_arrays
from src.avito_ranker.validation import CONTACT, DAY, GROUP, HOUR, PAIR, QUERY_ITEM, T, eligible, user_bucket


def history(rows):
    return pl.DataFrame(rows, schema=["user_id", "item_id", "event_type", T, *GROUP, "location_id"],
                        orient="row")


class SolutionTests(unittest.TestCase):
    def test_fusion_on_shared_pool(self):
        from src.avito_ranker.pipeline import fuse_ranks
        frame = pl.DataFrame({
            "request_id": ["q"] * 12, "item_id": list(range(12)),
            "rank_y40": list(range(1, 13)), "rank_e2": list(range(12, 0, -1)),
        })
        def points(rank):
            return 1 / (2 + rank) if rank <= 10 else 0
        expected = sorted(range(12), key=lambda i: (-(7 * points(i+1) + 3 * points(12-i)), i))
        out = fuse_ranks(frame).sort("rank")
        self.assertEqual(out["item_id"].to_list(), expected)
        self.assertEqual(out["rank"].to_list(), list(range(1, 13)))

    def test_e2_training_groups(self):
        buyer = (pl.DataFrame({"user_id": range(500)})
                 .filter(user_bucket() < 100)["user_id"][0])
        cutoff = train_cutoff(5)
        events = history([
            (buyer, 1, "view", cutoff - 8 * HOUR, 10, 20, 30),
            (buyer, 2, "view", cutoff - 7 * HOUR, 10, 20, 30),
            (buyer, 3, "favorite", cutoff - 7 * HOUR, 10, 20, 30),
            (buyer, 1, "view", cutoff - 1, 10, 20, 30),
            (buyer, 2, CONTACT, cutoff, 10, 20, 30),
        ])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "history.parquet"
            events.write_parquet(path)
            with patch("src.avito_ranker.pipeline.shutil.disk_usage", return_value=SimpleNamespace(free=8 * GIB)):
                frame = prepare_day(path, 5, folder, "e2").collect()
        self.assertEqual(training_arrays(frame).features.shape, (2, 21))

    def test_full_target_denominators_include_retrieval_misses(self):
        goals = pl.DataFrame({"request_id": ["a", "a", "b"], "item_id": [1, 2, 3]})
        ranks = pl.DataFrame({"request_id": ["a", "a", "c"], "item_id": [2, 9, 3], "rank": [2, 1, 1]})
        result = evaluate_metrics(goals, ranks.lazy(), 3)
        self.assertEqual(result["requests_with_targets"], 2)
        self.assertAlmostEqual(result["ndcg_10"], (1 / math.log2(3)) / (1 + 1 / math.log2(3)) / 2)
        self.assertEqual(result["recall_100"], .25)

    def test_invalid_predictions_rejected_even_without_matching_targets(self):
        goals = pl.DataFrame({"request_id": ["target"], "item_id": [1]})
        cases = (
            ([2, 3], [1, 1], "Duplicate rank"),
            ([2, 3], [0, 1], "non-null integers"),
            ([2, 3], [-1, 1], "non-null integers"),
            ([2, 3], [1, 101], "non-null integers"),
            ([2, 3], [1, None], "non-null integers"),
            ([2, 3], [1.0, 2.0], "non-null integers"),
            ([2, 2], [1, 2], "Duplicate item_id"),
            ([2, 3], [1, 3], "consecutive"),
        )
        for items, ranks, message in cases:
            with self.subTest(items=items, ranks=ranks):
                predictions = pl.DataFrame({"request_id": ["other", "other"], "item_id": items, "rank": ranks})
                with self.assertRaisesRegex(ValueError, message):
                    evaluate_metrics(goals, predictions.lazy(), 2)

    def test_rank_one_hundred_counts_for_recall_only(self):
        goals = pl.DataFrame({"request_id": ["a"], "item_id": [100]})
        predictions = pl.DataFrame({"request_id": ["a"] * 100, "item_id": range(1, 101), "rank": range(1, 101)})
        result = evaluate_metrics(goals, predictions.reverse().lazy(), 1)
        self.assertEqual((result["ndcg_10"], result["recall_100"]), (0.0, 1.0))

    def test_missing_recommendations_and_no_relevant_hits(self):
        goals = pl.DataFrame({"request_id": ["a"], "item_id": [2]})
        predictions = pl.DataFrame({"request_id": ["a"], "item_id": [1], "rank": [1]})
        for candidates in (predictions, predictions.clear()):
            with self.subTest(rows=candidates.height):
                result = evaluate_metrics(goals, candidates.lazy(), 1)
                self.assertEqual((result["ndcg_10"], result["recall_100"]), (0.0, 0.0))

    def test_empty_goals_raise_clear_error(self):
        predictions = pl.DataFrame({"request_id": ["a"], "item_id": [1], "rank": [1]})
        with self.assertRaisesRegex(ValueError, "No valid targets"):
            evaluate_metrics(predictions.select(QUERY_ITEM).clear(), predictions.lazy(), 1)

    def test_model_schema_and_signed_item_tie_break(self):
        model = load_model()
        frame = pl.DataFrame({"request_id": ["a", "a"], "item_id": [32, -4],
                              **{name: [0., 0.] for name in FEATURES}})
        result = rank_candidates(model, frame).sort("rank")
        self.assertEqual(result["item_id"].to_list(), [-4, 32])
        self.assertEqual(result["rank"].to_list(), [1, 2])

    def test_market_anchor_and_prior_contact_exclusions(self):
        queries = pl.DataFrame({"request_id": ["a"], "user_id": [1], "anchor": [1],
                                "microcat_id": [10], "region_id": [20]})
        state = pl.DataFrame({"item_id": [1, 2, 3, 4], "microcat_id": [10, 10, 10, 11],
                              "region_id": [20, 20, 20, 20]}).lazy()
        blocked = pl.DataFrame({"user_id": [1], "item_id": [2]})
        candidates = pl.DataFrame({"request_id": ["a"] * 5, "item_id": [1, 2, 3, 4, 5]})
        self.assertEqual(eligible(candidates.lazy(), queries, state, blocked).collect()["item_id"].to_list(), [3])

    def test_personal_prefix_excludes_anchor_timestamp_cutoff_and_future(self):
        pairs = pl.DataFrame({"request_id": ["a"], "item_id": [3], "user_id": [1], "anchor_us": [0]})
        events = history([(1, 3, "view", time, 10, 20, 30) for time in (-1, 0, 1, HOUR, 2 * HOUR)])
        result = batch_personal(pairs.lazy(), events.lazy(), HOUR).collect()
        self.assertEqual(result["view_count"].item(), 2)
        self.assertAlmostEqual(result["view_age_h"].item(), (HOUR - 1) / HOUR)

    def test_transitions_and_targets_have_disjoint_time_windows(self):
        freeze = -HOUR
        queries = pl.DataFrame({"request_id": ["a"], "user_id": [1], "anchor": [1],
                                "microcat_id": [10], "region_id": [20]})
        state = pl.DataFrame({"item_id": [2, 3, 4, 5], "microcat_id": [10] * 4,
                              "region_id": [20] * 4}).lazy()
        events = history([
            (1, 1, "view", freeze - 2, 10, 20, 30),
            (1, 2, CONTACT, freeze - 1, 10, 20, 30),
            (1, 3, CONTACT, freeze, 10, 20, 30),
            (1, 4, CONTACT, 0, 10, 20, 30),
            (1, 5, CONTACT, DAY, 10, 20, 30),
        ])
        keys = pl.DataFrame({"source_item": [1], "microcat_id": [10], "region_id": [20]})
        graph = transitions(events.lazy(), freeze, keys, 20, 6).collect()
        self.assertEqual(graph["item_id"].to_list(), [2])
        blocked = events.filter(pl.col(T) < 0).filter(pl.col("event_type") == CONTACT).select(PAIR)
        labels = eligible_targets(events.lazy(), queries, 0, state, blocked)
        self.assertEqual(labels["item_id"].to_list(), [4])

    def test_training_dates_and_g75_filter(self):
        buyers = pl.DataFrame({"user_id": range(10000)})
        allowed = g75(buyers.lazy()).with_columns(bucket=user_bucket()).collect()
        self.assertFalse(allowed["bucket"].is_between(450, 700, closed="left").any())
        self.assertEqual(train_cutoff(3) + DAY, OPEN_CUTOFF)
        for day in (1, 2, 14, 16):
            with self.assertRaises(ValueError):
                train_cutoff(day)

    def test_training_pipeline_from_synthetic_parquet(self):
        cutoff = train_cutoff(3)
        buyer = (pl.DataFrame({"user_id": range(1, 30)})
                 .filter(user_bucket() < 400)["user_id"][0])
        events = history([
            (buyer, 1, "view", cutoff - 8 * HOUR, 10, 20, 30),
            (buyer, 2, "view", cutoff - 7 * HOUR, 10, 20, 30),
            (buyer, 3, "favorite", cutoff - 7 * HOUR, 10, 20, 30),
            (buyer, 1, "view", cutoff - 1, 10, 20, 30),
            (buyer, 2, CONTACT, cutoff, 10, 20, 30),
        ])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "history.parquet"
            events.write_parquet(path)
            with patch("src.avito_ranker.pipeline.shutil.disk_usage", return_value=SimpleNamespace(free=8 * GIB)):
                frame = prepare_day(path, 3, folder).collect()
        trained = training_arrays(frame)
        self.assertEqual(trained.features.shape, (2, 21))
        np.testing.assert_array_equal(trained.sizes, [2])
        np.testing.assert_array_equal(trained.labels, [1, 0])

    def test_disk_guard_preserves_reserve(self):
        with patch("src.avito_ranker.pipeline.shutil.disk_usage", return_value=SimpleNamespace(free=4 * GIB - 1)):
            with self.assertRaises(RuntimeError):
                check_space(Path.cwd())

    def test_training_discards_single_class_groups(self):
        queries = pl.DataFrame({"request_id": ["a", "b", "c"], "bucket": [0, 0, 0], "user_id": [1, 1, 2]})
        matrix = pl.DataFrame({"request_id": ["a", "b", "b", "c"], "item_id": [2, 5, 4, 7]})
        goals = pl.DataFrame({"request_id": ["a", "b", "c"], "item_id": [2, 4, 9]}).select(QUERY_ITEM)
        result = labeled_matrix(matrix, queries, goals)
        self.assertEqual(result["request_id"].to_list(), ["b", "b"])
        self.assertEqual(result["target"].to_list(), [1, 0])

    def test_low_disk_graph_and_snapshots_match_partitioned_implementation(self):
        freeze = -HOUR
        events = history([
            (1, 1, "view", freeze - 4, 10, 20, 30),
            (1, 2, CONTACT, freeze - 3, 10, 20, 30),
            (2, 1, "view", freeze - 2, 10, 20, 30),
            (2, 2, CONTACT, freeze - 1, 10, 20, 30),
            (1, 2, "view", freeze, 10, 21, 30),
            (2, 1, "view", 0, 13, 20, 31),
        ])
        keys = pl.DataFrame({"source_item": [1], "microcat_id": [10], "region_id": [20]})
        graph = SimpleNamespace(shards=32, max_views=20, horizon=6, transition_percent=100)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "history.parquet"
            events.write_parquet(source)
            prefix = pl.scan_parquet(source)
            parts = source_partitions(prefix, folder, graph)
            reference = build_edges(parts, folder, prefix, keys, freeze, graph)
            alternative = scan_edges(prefix.filter(pl.col(T) < freeze), keys, freeze, graph)
            self.assertTrue(reference.equals(alternative))
            fixed = snapshots(prefix, folder, source, 0, freeze)
            compact = scan_snapshots(prefix, 0, freeze, need_current=True)
            for expected, actual in zip(fixed, compact, strict=True):
                self.assertTrue(expected.sort("item_id").collect().equals(actual.sort("item_id").collect()))
            _, prior = scan_snapshots(prefix, 0, freeze, need_current=False)
            self.assertTrue(fixed[1].sort("item_id").collect().equals(prior.sort("item_id").collect()))


if __name__ == "__main__":
    unittest.main()
