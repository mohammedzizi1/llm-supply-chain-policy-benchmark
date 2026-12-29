"""Build the five figure tables from the archived experiment records."""

import csv
from pathlib import Path

import numpy as np

from analysis import operations
from analysis.paired_diagnostics import ARMS, REPLICATES, Inputs, check, summarize_choice

FIGURES = Path(__file__).resolve().parents[1] / "figures"
MODELS = (
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
)
PROFILES = ("1", "2", "3", "4")


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def choice_records(rows):
    """Rotations on the figure are numbered 1 to 4. Input rows are zero-based."""
    keys = {(r["model"], r["case"], r["rotation"]) for r in rows}
    cases = {r["case"] for r in rows}
    required = {(m, c, i) for m in MODELS for c in cases for i in range(4)}
    check(
        len(cases) == 16 and len(rows) == 192 and keys == required,
        "Expected four matched rotations for each of three models on 16 cases.",
    )
    return [
        {
            "model": r["model"],
            "case": r["case"],
            "rotation": r["rotation"] + 1,
            "cheapest": r["best"],
            "before": r["original"],
            "after": r["reversed"],
            "delta_pp": r["change_pp"],
        }
        for r in rows
    ]


def order_records(rows):
    """Pointwise paired bootstrap. Keep all models and rotations for each case."""
    rng = np.random.default_rng(47119)
    draws = np.zeros((REPLICATES, 6))
    winners = sorted({r["best"] for r in rows})
    check(len(winners) == 4, "Expected four winning rules.")
    for winner in winners:
        cases = sorted({r["case"] for r in rows if r["best"] == winner})
        block = np.array([[r["divergence"] for r in rows if r["case"] == key] for key in cases])
        check(block.shape == (4, 12, 6), "Expected four complete cases per winning rule.")
        sample = rng.integers(4, size=(REPLICATES, 4))
        draws += block.mean(axis=1)[sample].mean(axis=1) * (100 / len(winners))
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    records = []
    for model in (*MODELS, "Pooled"):
        subset = rows if model == "Pooled" else [r for r in rows if r["model"] == model]
        rates = operations.summary(subset)["mean_divergence_pct_by_period"]
        for t, rate in enumerate(rates):
            records.append(
                {
                    "model": model,
                    "period": t + 1,
                    "pct": rate,
                    "lo": lo[t] if model == "Pooled" else "",
                    "hi": hi[t] if model == "Pooled" else "",
                }
            )
    return records


def production_records(source):
    """Pair each generated rule cost with its myopic comparator in the same case."""
    costs = []
    for row in source.rows("transfer/confirmation/paired.csv"):
        ratio = float(row["frozen"]) / float(row["myopic"])
        costs.append(
            {
                "case": row["case"],
                "profile": row["profile"],
                "myopic": row["myopic"],
                "frozen": row["frozen"],
                "case_pct": 100 * (ratio - 1),
            }
        )
    check(len(costs) == len({r["case"] for r in costs}) == 400, "Expected 400 unique cases.")

    # Draw paired rows within each profile, in the original simulation order.
    rng = np.random.default_rng(876501)
    draws = {}
    for profile in PROFILES:
        values = np.array(
            [[float(r["frozen"]), float(r["myopic"])] for r in costs if r["profile"] == profile]
        )
        check(values.shape == (100, 2), "Expected 100 cost pairs per profile.")
        draws[profile] = values[rng.integers(0, 100, size=(REPLICATES, 100))].mean(axis=1)
    draws["all"] = np.mean(list(draws.values()), axis=0)

    archived = {
        r["profile"]: r
        for r in source.rows("transfer/confirmation/summary.csv")
        if r["candidate"] == "frozen" and r["reference"] == "myopic"
    }
    estimates = []
    for key, sample in draws.items():
        same = [r for r in costs if key == "all" or r["profile"] == key]
        frozen = sum(float(r["frozen"]) for r in same)
        myopic = sum(float(r["myopic"]) for r in same)
        change = 100 * (frozen / myopic - 1)
        lower, upper = np.quantile(100 * (sample[:, 0] / sample[:, 1] - 1), [0.025, 0.975])
        wins = sum(float(r["frozen"]) < float(r["myopic"]) - 1e-8 for r in same)
        old = archived[key]
        target = [
            float(old[field])
            for field in (
                "relative_mean_change_pct",
                "relative_ci95_low_pct",
                "relative_ci95_high_pct",
            )
        ]
        check(
            wins == int(old["wins"])
            and int(old["ties"]) == 0
            and np.allclose([change, lower, upper], target, atol=1e-10, rtol=0),
            f"Production result differs from the original for profile {key}.",
        )
        estimates.append(
            {
                "profile": key,
                "n": len(same),
                "wins": wins,
                "estimate": change,
                "lo": lower,
                "hi": upper,
            }
        )
    return costs, estimates


def export(destination):
    """Rebuild all five tables in one checkout without new inference."""
    rows = list(operations.pairs())
    choices = choice_records(rows)
    orders = order_records(rows)
    source = Inputs(operations.ROOT / "experiments")
    try:
        metrics = summarize_choice(source)
        costs, estimates = production_records(source)
    finally:
        source.close()
    matches = sum(r["before"] == r["after"] for r in choices)
    check(
        matches == metrics["by_model"]["ALL"]["label_reversal"]["same_policy"],
        "Matched policy counts disagree with the recorded logits.",
    )
    contrasts = metrics["mean_menu_regret_minus_uniform_pp"]
    tables = {
        "choices": choices,
        "orders": orders,
        "regret": [dict(condition=k, **contrasts[k]) for k in ARMS],
        "production": costs,
        "estimates": estimates,
    }
    destination.mkdir(exist_ok=True, parents=True)
    for name, records in tables.items():
        write_table(destination / f"{name}.csv", records)


if __name__ == "__main__":
    export(FIGURES / "data")
