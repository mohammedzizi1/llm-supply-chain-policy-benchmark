"""Check the prefix-count algorithm against explicit paired demand histories."""

from fractions import Fraction
from functools import cache
from itertools import product
from statistics import mean
import unittest

from analysis import operations
from analysis.paired_diagnostics import Inputs, read_choices
from policybench import Inventory, menu


def enumerate_paths(problem, rule):
    """Record every order on each path, even after two policies would diverge."""
    @cache
    def advance(stock, t, demand):
        q = rule(stock, t)
        next_stock, cost = problem.step(stock, t, q, demand)
        return q, next_stock, cost

    paths = []
    total = Fraction(0)
    for demands in product(*(problem.demands(t) for t in range(len(problem.means)))):
        stock = problem.s0
        orders = []
        for t, demand in enumerate(demands):
            q, stock, cost = advance(stock, t, demand)
            orders.append(q)
            total += cost
        paths.append(tuple(orders))
    return paths, total / len(paths)


def count_differences(left, right):
    """Count paths with any order difference up to and including each period."""
    return [
        sum(a[:end] != b[:end] for a, b in zip(left, right, strict=True))
        for end in range(1, len(left[0]) + 1)
    ]


class OperationsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Recover both choices from model scores independently of label_pairs.csv.
        source = Inputs(operations.SOURCE.parent)
        blocks, book, _, _ = read_choices(source)
        cls.rows = list(operations.pairs())
        cls.reference = {}
        for name, record in book.items():
            fields = dict(record["case"])
            del fields["family"], fields["name"]
            problem = Inventory(**fields)
            simulations = {
                key: enumerate_paths(problem, rule) for key, rule in menu(problem).items()
            }
            minimum = min(cost for _, cost in simulations.values())
            for key, block in blocks.items():
                if key[1] != name:
                    continue
                a, b = block["hidden"][1], block["reversed"][1]
                left, before = simulations[a]
                right, after = simulations[b]
                counts = count_differences(left, right)
                cls.reference[key] = (a, b, counts, 100 * (after - before) / minimum)

    def test_every_matched_choice(self):
        keys = [(r["model"], r["case"], r["rotation"]) for r in self.rows]
        self.assertEqual(len(keys), 192)
        self.assertCountEqual(keys, self.reference.keys())
        for key, row in zip(keys, self.rows, strict=True):
            with self.subTest(key=key):
                a, b, counts, change = self.reference[key]
                self.assertEqual((row["original"], row["reversed"]), (a, b))
                self.assertEqual(len(counts), 6)
                for count, rate in zip(counts, row["divergence"], strict=True):
                    self.assertAlmostEqual(rate, count / 729, places=12)
                self.assertAlmostEqual(row["change_pp"], float(change), places=10)

    def test_aggregate_orders_and_costs(self):
        totals = [sum(period) for period in zip(*(r[2] for r in self.reference.values()))]
        self.assertEqual(totals, [55404, 71199, 74601, 77922, 80694, 84909])
        self.assertEqual(totals[0], 76 * 729)
        changes = [r[3] for r in self.reference.values()]
        summary = operations.summary(self.rows)
        self.assertEqual(summary["first_order_switches"], 76)
        for count, rate in zip(totals, summary["mean_divergence_pct_by_period"], strict=True):
            self.assertAlmostEqual(rate, 100 * count / (192 * 729), places=10)
        self.assertEqual(summary["lower"], sum(x < 0 for x in changes))
        self.assertEqual(summary["higher"], sum(x > 0 for x in changes))
        self.assertEqual(summary["unchanged"], changes.count(0))
        self.assertAlmostEqual(summary["mean_change_pp"], float(mean(changes)), places=10)
        self.assertAlmostEqual(summary["mean_absolute_change_pp"], float(mean(map(abs, changes))), places=10)


class ReferenceTests(unittest.TestCase):
    def test_displayed_minimum_and_independent_choice(self):
        controls = operations.run()["references"]
        self.assertEqual(controls["printed_argmin_correct"], {"shown": 64, "numbers": 64})
        ref = controls["independent_uniform"]
        self.assertEqual((ref["n"], ref["unchanged"]), (256, 64))
        self.assertEqual(ref["first_order_switches"], 110)
        self.assertAlmostEqual(ref["mean_change_pp"], 0.0)
        self.assertEqual(ref["lower"], ref["higher"])


if __name__ == "__main__":
    unittest.main()
