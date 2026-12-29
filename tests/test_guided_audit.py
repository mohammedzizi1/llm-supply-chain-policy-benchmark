"""Run with BENCHMARK_INPUT=/path/to/benchmark.zip python -B -m unittest -v."""
import json
import os
import unittest
from pathlib import Path

from analysis.guided_audit import STAGE, audit, classify, reference_costs


class PatternTests(unittest.TestCase):
    def test_literal_match_has_a_narrow_definition(self):
        prompt = f"Stage cost = {STAGE}."
        for expr, expected in [(STAGE.replace("+", " + "), "literal_stage"),
                               ("(" + STAGE + ")", "other_feasible"),
                               (STAGE.replace("+", "+\t"), "other_feasible")]:
            raw = json.dumps({"class": "DLA", "stage": expr, "horizon": 3})
            tag, _ = classify("DLA", "```json\n" + raw + "\n```", prompt)
            self.assertEqual(tag, expected)

    def test_mismatched_prompt_rejected(self):
        raw = json.dumps({"class": "CFA", "objective": STAGE})
        with self.assertRaises(ValueError):
            classify("CFA", raw, "Different task")

    def test_postdecision_variable(self):
        # The presence of x is not sufficient to prove action dependence.
        for expr, tag in [("max(s, 0)", "vfa_without_x"),
                          ("max(x, 0)", "other_feasible"), ("x-x", "other_feasible")]:
            raw = json.dumps({"class": "VFA", "value": expr})
            self.assertEqual(classify("VFA", raw, "")[0], tag)

    def test_no_dynamic_execution(self):
        raw = json.dumps({"class": "CFA", "objective": "1/0"})
        self.assertEqual(classify("CFA", raw, f"Stage cost = {STAGE}.")[0], "other_feasible")


class ControlTests(unittest.TestCase):
    def test_one_period(self):
        # Demand 0, 1, 2. Expected costs for q=0,1,2 are 6, 10/3, 3.
        c = dict(c=1, k=0, h=1, p=6, means=[1], spread=1, cap=[2], inbound=[0],
                 storage=2, mode="lost_sales", s0=0)
        costs = reference_costs(c)
        self.assertEqual(costs["zero"], 6)
        self.assertEqual(costs["optimal"], 3)
        self.assertEqual(costs["CFA"], 3)
        self.assertEqual(costs["VFA"], 3)
        self.assertAlmostEqual(costs[3], 10/3)

    def test_lost_sales_vs_backlog(self):
        c = dict(c=1, k=0, h=1, p=6, means=[1, 1], spread=0, cap=[0, 0],
                 inbound=[0, 0], storage=2, s0=0)
        self.assertEqual(reference_costs(dict(c, mode="lost_sales"))["optimal"], 12)
        self.assertEqual(reference_costs(dict(c, mode="backlog"))["optimal"], 18)


class ArchiveTests(unittest.TestCase):
    def test_frozen_results(self):
        result = audit(os.environ.get("BENCHMARK_INPUT", Path(__file__).resolve().parents[1] / "experiments"))
        expected = Path(__file__).with_name("results.json")
        if expected.is_file():
            self.assertEqual(result, json.loads(expected.read_text(encoding="utf-8")))
        self.assertEqual(result["all"], dict(attempts=288, structural=83,
                                            feasible=68, near=16, win=5))
        counts = result["by_pattern"]
        self.assertEqual(counts["literal_stage"]["near"], 13)
        self.assertEqual(counts["vfa_without_x"]["near"], 1)
        self.assertEqual(counts["other_feasible"]["near"], 2)
        self.assertEqual(counts["other_feasible"]["win"], 5)
        self.assertEqual(result["by_class"]["DLA"]["changed_vs_ablation"], 17)
        self.assertEqual(result["by_class"]["VFA"]["changed_vs_ablation"], 0)
        self.assertEqual(sum(r["near"] and r["win"] for r in result["near_or_win"]), 2)


if __name__ == "__main__":
    unittest.main()
