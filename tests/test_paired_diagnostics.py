"""Unit tests plus an optional integration test on a supplied original archive."""
import itertools
import os
from pathlib import Path
import unittest
from collections import Counter

from analysis import paired_diagnostics as pd


class ResamplingTests(unittest.TestCase):
    def test_exact_distribution_matches_full_enumeration(self):
        groups = [[3, -2, 3], [1, 0]]
        expected = Counter(sum(sample) for sample in itertools.product(
            *[values for values in groups for _ in values]))
        self.assertEqual(pd.repeated_draw_sums(groups), expected)
        self.assertEqual(sum(expected.values()), 3**3 * 2**2)

    def test_benchmark_has_4_to_16_ordered_samples(self):
        distribution = pd.repeated_draw_sums([[0, 1, 2, 3]] * 4)
        self.assertEqual(sum(distribution.values()), 4**16)

    def test_percentiles_with_tied_values(self):
        counts = Counter({-2: 2, 1: 5, 7: 3})
        self.assertEqual(pd.empirical_quantile(counts, 0.2), -2)
        self.assertEqual(pd.empirical_quantile(counts, 0.201), 1)
        self.assertEqual(pd.empirical_quantile(counts, 0.975), 7)

    def test_constant_difference_within_each_stratum(self):
        out = pd.exact_case_interval(
            {"a": 3, "b": 3, "c": -1, "d": -1},
            {"a": "x", "b": "x", "c": "y", "d": "y"}, 4)
        self.assertEqual(out, {"estimate": 25, "lo": 25, "hi": 25})

    def test_missing_case_fails(self):
        with self.assertRaises(ValueError):
            pd.exact_case_interval({"a": 1}, {"a": "x", "b": "x"}, 4)


class ScoringTests(unittest.TestCase):
    def test_alphabetical_tie_break_and_reversed_mapping(self):
        row = {"scores": [1.0, 1.0, 1.0, -1.0], "letter": "A"}
        order = ["PFA", "CFA", "VFA", "DLA"]
        self.assertEqual(pd.decode(row, order), ("A", "PFA"))
        self.assertEqual(pd.decode(row, order, "DCBA"), ("A", "DLA"))

    def test_invalid_saved_letter_fails(self):
        with self.assertRaises(ValueError):
            pd.decode({"scores": [0, 1, 2, 3], "letter": "C"}, list("abcd"))

    def test_fixed_letter_is_exactly_uniform_over_rotations(self):
        book = {"c": {"costs": {"PFA": 10, "CFA": 11, "VFA": 12, "DLA": 13}}}
        group = [{"hidden": ("A", k, None)} for k in book["c"]["costs"]]
        out = pd.order_summary({("m", "c"): group}, book, "hidden")
        self.assertEqual(out["correct"], 1)
        self.assertEqual(out["fixed_letter_blocks"], 1)
        self.assertEqual(out["fixed_policy_blocks"], 0)
        self.assertEqual(out["same_policy_pairs"], 0)
        self.assertEqual(out["same_letter_pairs"], 6)
        self.assertAlmostEqual(out["mean_menu_regret_pct"], 15)
        self.assertAlmostEqual(out["mean_menu_regret_pct"], out["uniform_mean_menu_regret_pct"])


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = pd.run(os.environ.get("BENCHMARK_INPUT", str(Path(__file__).resolve().parents[1] / "experiments")))

    def test_reconstructed_pairings(self):
        all_models = self.out["choice"]["by_model"]["ALL"]
        self.assertEqual([all_models[k]["correct"] for k in pd.ARMS], [46, 49, 59])
        self.assertEqual([all_models[k]["fixed_policy_blocks"] for k in pd.ARMS], [0, 0, 0])
        self.assertEqual([all_models[k]["fixed_letter_blocks"] for k in pd.ARMS], [24, 21, 24])
        self.assertEqual(all_models["label_reversal"], {
            "both_correct": 13, "lost": 33, "gained": 33, "both_wrong": 113,
            "same_policy": 63, "different_policy": 129, "same_letter": 89,
            "different_letter": 103,
        })

    def test_conditional_bootstrap_and_deduplication(self):
        boot = self.out["choice"]["exact_case_bootstrap_pct_or_pp"]
        self.assertEqual(boot["policy_switch"], {"estimate": 67.1875, "lo": 64.0625, "hi": 70.3125})
        replay = self.out["replay"]
        self.assertEqual(replay["all_responses"]["wins"], 120)
        self.assertEqual(replay["unique_raw_within_family_and_class"]["pairs"], 1320)
        self.assertEqual(replay["unique_raw_within_family_and_class"]["wins"], 68)
        self.assertEqual(replay["cases_with_any_win"], 15)

    def test_confirmation_bootstrap_matches_published_values(self):
        result = self.out["confirmation_relative_change_pct"]["myopic"]
        self.assertAlmostEqual(result["estimate"], 2.9344873481863987)
        self.assertAlmostEqual(result["lo"], 0.4666558915523983)
        self.assertAlmostEqual(result["hi"], 5.370402932828485)


if __name__ == "__main__":
    unittest.main()
