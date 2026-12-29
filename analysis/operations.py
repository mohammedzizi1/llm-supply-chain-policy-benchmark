"""Pair menu policies on every common demand path after reversing option labels.

Run from the checkout with python -m analysis.operations. The original menu
code is imported from a fixed, local path. No model code or text is executed.
"""
from collections import Counter, defaultdict
import csv
from functools import cache
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments" / "study" / "generation"
sys.path.insert(0, str(SOURCE))
from controls import Case, rules
sys.path.pop(0)


def divergence(case, left, right):
    """Count histories with different orders by time t, across equal mass paths.

    Until the first disagreement the two stock states are identical. Track
    only their common prefixes. Counts include multiplicities of demands.
    """
    common = Counter({case.s0: 1})
    total = 1
    cdf = []
    for t in range(case.T):
        survivors = Counter()
        for stock, n in common.items():
            q = left(stock, t)
            if q == right(stock, t):
                for demand in case.demand(t):
                    survivors[case.transition(stock, q, t, demand)[0]] += n
        total *= len(case.demand(t))
        cdf.append(1 - sum(survivors.values()) / total)
        common = survivors
    return cdf


def pairs():
    book = json.loads((SOURCE / "selection_costs.json").read_text())
    scenarios = {key: Case(**row["case"]) for key, row in book.items()}
    menu = {key: rules(c) for key, c in scenarios.items()}

    @cache
    def compare(key, left, right):
        return divergence(scenarios[key], menu[key][left], menu[key][right])

    with (SOURCE / "label_pairs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["case"]
            a, b = row["policy_1"], row["policy_2"]
            costs = book[key]["costs"]
            gap = 100 * (costs[b] - costs[a]) / min(costs.values())
            if (a != b) != (gap != 0):
                raise ValueError("Menu expected costs must be distinct")
            cdf = compare(key, a, b)
            if bool(cdf[-1]) != (a != b):
                raise ValueError("Policy and order disagreement are inconsistent")
            yield dict(model=row["model"], case=key, rotation=int(row["rotation"]),
                       original=a, reversed=b, change_pp=gap, divergence=cdf,
                       best=book[key]["best"], tie=bool(int(row["tie_2"])))


def summary(rows):
    changes = np.array([r["change_pp"] for r in rows])
    rates = np.array([r["divergence"] for r in rows])
    return dict(n=len(rows), lower=int((changes < 0).sum()),
                higher=int((changes > 0).sum()), unchanged=int((changes == 0).sum()),
                first_order_switches=int(rates[:, 0].sum()),
                mean_change_pp=float(changes.mean()),
                mean_absolute_change_pp=float(np.abs(changes).mean()),
                mean_divergence_pct_by_period=(100 * rates.mean(axis=0)).tolist())


def bootstrap(rows, seed=47119):
    """Resample whole cases in winner strata. Keep all model × rotation pairs."""
    blocks = defaultdict(list)
    for r in rows:
        blocks[(r["best"], r["case"])].append(
            [r["change_pp"], abs(r["change_pp"]), 100*r["divergence"][0],
             100*r["divergence"][-1]])
    if len(blocks) != 16 or any(len(group) != 12 for group in blocks.values()):
        raise ValueError("Expected 16 complete blocks of 12 pairings")
    rng = np.random.default_rng(seed)
    estimates = np.zeros((20000, 4))
    for winner in sorted({w for w, _ in blocks}):
        v = np.array([np.mean(g, axis=0) for (w, _), g in sorted(blocks.items()) if w == winner])
        if len(v) != 4:
            raise ValueError("Expected four cases per winning policy")
        estimates += v[rng.integers(4, size=(20000, 4))].mean(axis=1)/4
    bounds = np.percentile(estimates, [2.5, 97.5], axis=0).T.tolist()
    return dict(zip(("signed_pp", "absolute_pp", "first_order_pct", "any_order_pct"), bounds))


def reference_checks(book):
    """Enumerate independent uniform choices and read printed costs literally."""
    simulations = []
    for key, item in book.items():
        case = Case(**item["case"])
        policies = rules(case)
        costs = item["costs"]
        for left, a in policies.items():
            for right, b in policies.items():
                simulations.append(dict(
                    change_pp=100 * (costs[right] - costs[left]) / min(costs.values()),
                    divergence=divergence(case, a, b)))
    prompts = json.loads((SOURCE / "prompts.json").read_text())
    correct = Counter()
    for record in prompts:
        if record["arm"] not in ("shown", "numbers"):
            continue
        displayed = re.findall(r"Expected total cost = ([0-9]+[.][0-9]{4})", record["prompt"])
        if len(set(displayed)) != 4 or len(displayed) != 4:
            raise ValueError("Expected four distinct printed costs")
        cheapest = min(range(4), key=lambda i: float(displayed[i]))
        if record["order"][cheapest] != book[record["case"]]["best"]:
            raise ValueError("Rounding changed the identity of the winner")
        correct[record["arm"]] += 1
    if correct != {"shown": 64, "numbers": 64}:
        raise ValueError("Incomplete printed-cost control")
    return {"independent_uniform": summary(simulations), "printed_argmin_correct": dict(correct)}


def run():
    rows = list(pairs())
    book = json.loads((SOURCE / "selection_costs.json").read_text())
    fixed = {k: 100 * np.mean([v["costs"][k]/min(v["costs"].values()) - 1
                               for v in book.values()]) for k in ("PFA","CFA","VFA","DLA")}
    return dict(references=reference_checks(book), overall=summary(rows), paired_95pct=bootstrap(rows),
                excluding_reversed_ties=summary([r for r in rows if not r["tie"]]),
                by_model={m: summary([r for r in rows if r["model"] == m])
                          for m in sorted({r["model"] for r in rows})},
                fixed_rule_regret_pct=fixed)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
