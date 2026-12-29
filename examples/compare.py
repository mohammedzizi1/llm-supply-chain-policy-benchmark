"""Run `python -m examples.compare` or pass a selection_costs.json file."""

import argparse
import json
from math import isclose
from pathlib import Path

from policybench import Inventory, expected_cost, menu


def retail_example() -> Inventory:
    """Six-period lost-sales instance new-0003 from the selection study."""
    return Inventory(
        s0=9, means=(5, 9, 10, 6, 4, 4), spread=2,
        inbound=(0, 0, 0, 0, 0, 0), cap=(5, 4, 6, 7, 8, 9),
        storage=24, c=3, k=10, h=2, p=15,
    )


def compare(problem):
    costs = {name: expected_cost(problem, rule) for name, rule in menu(problem).items()}
    return {"optimal": expected_cost(problem), **costs}


def verify(path):
    """Check all four rules and the optimum against the archived decimal costs."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if not records:
        raise ValueError("empty benchmark")
    for name, record in records.items():
        fields = dict(record["case"])
        del fields["family"], fields["name"]
        costs = compare(Inventory(**fields))
        reference = {"optimal": record["optimal"], **record["costs"]}
        for rule, value in costs.items():
            if not isclose(float(value), reference[rule], rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"{name} {rule} differs from the archive")
        winner = min(record["costs"], key=costs.get)
        if winner != record["best"]:
            raise ValueError(f"{name} winner differs from the archive")
    print(f"Verified {len(records)} cases, {5 * len(records)} costs and {len(records)} winners.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="path to selection_costs.json")
    args = parser.parse_args()
    if args.archive:
        verify(args.archive)
        return

    costs = compare(retail_example())
    print("new-0003   Expected cost   Gap to optimum")
    for name, value in costs.items():
        gap = 100 * (value / costs["optimal"] - 1)
        print(f"{name:<9} {float(value):>14.4f} {float(gap):>15.2f}%")


if __name__ == "__main__":
    main()
