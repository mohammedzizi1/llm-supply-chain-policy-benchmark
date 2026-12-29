"""Run from the repository root with python -m unittest discover -s tests."""

import unittest
from dataclasses import replace
from fractions import Fraction
from itertools import product

from examples.compare import compare, retail_example
from policybench import Inventory, expected_cost, menu


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.one = Inventory(
            s0=0, means=(1,), spread=1, inbound=(0,), cap=(2,),
            storage=2, c=1, k=0, h=3, p=4,
        )

    def test_order_precedes_demand(self):
        # For q = 0, 1, 2, costs average to 4, 10/3, 5 respectively.
        # Choosing after demand would instead give a spurious optimum of 1.
        self.assertEqual(expected_cost(self.one), Fraction(10, 3))
        self.assertEqual(menu(self.one)["CFA"](0, 0), 1)

    def test_charge_shortage_before_dropping_lost_sales(self):
        lost = replace(self.one, means=(1, 1), inbound=(0, 0), cap=(0, 0), spread=0)
        self.assertEqual(expected_cost(lost), 8)
        self.assertEqual(expected_cost(replace(lost, mode="backlog")), 12)

    def test_terminal_credit_and_ties(self):
        problem = replace(
            self.one, means=(1, 1), inbound=(0, 0), cap=(1, 1), spread=0, c=2, p=2,
        )
        rules = menu(problem)
        # Buying a unit or taking the shortage both cost 2.
        self.assertEqual(rules["CFA"](0, 0), 0)
        self.assertEqual(rules["VFA"](0, 0), 1)
        self.assertEqual(rules["VFA"](0, 1), 0)
        self.assertEqual(rules["DLA"](0, 1), 0)

    def test_rolling_horizon(self):
        problem = replace(
            self.one, means=(0, 0, 0, 1), inbound=(0,) * 4, cap=(1, 1, 0, 0),
            spread=0, h=0, p=10,
        )
        # The final demand enters the three-period window only at t=1.
        rule = menu(problem)["DLA"]
        self.assertEqual((rule(0, 0), rule(0, 1)), (0, 1))
        self.assertEqual(expected_cost(problem, rule), 1)

    def test_capacity_and_order_validation(self):
        problem = replace(self.one, inbound=(1,))
        self.assertEqual(list(problem.orders(0, 0)), [0, 1])
        for invalid in (-1, 1.0, 2, True):
            with self.subTest(q=invalid), self.assertRaises(ValueError):
                expected_cost(problem, lambda s, t: invalid)

    def test_repeated_demand_keeps_its_probability(self):
        problem = replace(self.one, means=(0,), cap=(0,))
        self.assertEqual(problem.demands(0), (0, 0, 1))
        self.assertEqual(expected_cost(problem), Fraction(4, 3))

    def test_retail_against_archived_costs(self):
        # selection_costs.json, new-0003. Float conversion only at comparison.
        reference = {
            "optimal": 204.80246913580248, "PFA": 227.19753086419752,
            "CFA": 226.06995884773661, "VFA": 224.2866941015089,
            "DLA": 211.74074074074073,
        }
        costs = compare(retail_example())
        self.assertEqual(costs.keys(), reference.keys())
        for name, cost in costs.items():
            with self.subTest(rule=name):
                self.assertAlmostEqual(float(cost), reference[name], places=10)

    def test_retail_against_all_demand_paths(self):
        # Independently sum forward costs over 3**6 equally likely paths.
        problem = retail_example()
        total = 0
        for shocks in product((-2, 0, 2), repeat=6):
            stock = 9
            for t, shock in enumerate(shocks):
                target = problem.means[t] + 2
                q = min(problem.cap[t], max(0, target - stock))
                net = stock + q - (problem.means[t] + shock)
                stock = max(net, 0)
                total += 3 * q + 10 * (q > 0) + 2 * stock + 15 * max(-net, 0)
        self.assertEqual(expected_cost(problem, menu(problem)["PFA"]), Fraction(total, 729))


if __name__ == "__main__":
    unittest.main()
