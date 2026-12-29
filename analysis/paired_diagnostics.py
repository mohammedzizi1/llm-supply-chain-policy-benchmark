"""Secondary analysis of the frozen supply-chain policy benchmark.

Usage: python paired_diagnostics.py <archive.zip or extracted project> > results.json

Only NumPy and the Python standard library are required. Input files are opened
read-only. The script never imports the benchmark or executes model output.
Results are conditional on the cases, models, and prompt templates in the
archive. All sensitivity analyses are exploratory.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ARMS = ("hidden", "shown", "numbers")
RULES = {"PFA", "CFA", "VFA", "DLA"}
LETTERS = "ABCD"
EPS = 1e-8
REPLICATES = 20_000


def check(condition, message):
    if not condition:
        raise ValueError(message)


class Inputs:
    """Read the original ZIP directly, or an extracted project or study folder."""

    def __init__(self, path):
        root = Path(path)
        self.archive = zipfile.ZipFile(root) if root.is_file() else None
        self.root = root
        for prefix in ("study/", ""):
            marker = prefix + "generation/prompts.json"
            if (marker in self.archive.namelist() if self.archive else (root / marker).is_file()):
                self.prefix = prefix
                break
        else:
            self.close()
            raise ValueError("Expected the complete benchmark archive or the extracted project.")

    def close(self):
        if self.archive:
            self.archive.close()

    def text(self, path):
        file = self.prefix + path
        if self.archive:
            return self.archive.read(file).decode("utf-8")
        return (self.root / file).read_text(encoding="utf-8")

    def rows(self, path):
        return list(csv.DictReader(io.StringIO(self.text(path))))

    def data(self, path):
        return json.loads(self.text(path))


def repeated_draw_sums(strata):
    """Exact multiplicities for sums of stratified draws with replacement.

    A stratum of size m contributes m draws from its m integer case totals.
    Count tied totals with multiplicity. Convolution over the individual draws
    avoids explicitly generating all 4**16 outcomes of the balanced experiment.
    """
    sums = Counter({0: 1})
    for stratum in strata:
        values = Counter(stratum)
        for _ in stratum:
            updated = Counter()
            for total, weight in sums.items():
                for value, multiplicity in values.items():
                    updated[total + value] += weight * multiplicity
            sums = updated
    return sums


def empirical_quantile(counts, probability):
    """Left-continuous inverse CDF of a finite, integer-weighted distribution."""
    target = math.ceil(sum(counts.values()) * probability)
    cumulative = 0
    for value, count in sorted(counts.items()):
        cumulative += count
        if cumulative >= target:
            return value
    raise ValueError("Invalid distribution or quantile.")


def exact_case_interval(case_totals, winners, trials_per_case):
    """Percentage or percentage-point contrast, keeping whole cases intact."""
    check(set(case_totals) == set(winners), "Missing or extra cases in contrast.")
    strata = defaultdict(list)
    for case, n in case_totals.items():
        strata[winners[case]].append(n)
    counts = repeated_draw_sums(strata.values())
    denominator = len(case_totals) * trials_per_case
    return {
        "estimate": 100 * sum(case_totals.values()) / denominator,
        "lo": 100 * empirical_quantile(counts, 0.025) / denominator,
        "hi": 100 * empirical_quantile(counts, 0.975) / denominator,
    }


def decode(response, order, letters=LETTERS):
    """Map highest next-token logit to a rule, resolving ties alphabetically."""
    scores = response["scores"]
    check(len(scores) == 4 and all(map(math.isfinite, scores)), "Expected four finite scores.")
    letter = LETTERS[scores.index(max(scores))]
    check(letter == response["letter"], "Stored letter conflicts with logits.")
    return letter, order[letters.index(letter)]


def read_choices(source):
    """Reconstruct decisions from logits, prompts and enumerated menu costs."""
    prompts = source.data("generation/prompts.json")
    reverse_text = {t["i"]: t["prompt"] for t in source.data("generation/reversed_prompts.json")}
    book = source.data("generation/selection_costs.json")
    winners = {case: min(obj["costs"], key=obj["costs"].get) for case, obj in book.items()}
    check(Counter(winners.values()) == {r: 4 for r in RULES}, "Expected four cases per best rule.")
    for case, obj in book.items():
        costs = obj["costs"]
        check(set(costs) == RULES and len(set(costs.values())) == 4 and min(costs.values()) > 0,
              "Each menu must have four unique, positive costs.")
        check(obj["best"] == winners[case], "Menu winner mismatch.")
    models = set()
    blocks = defaultdict(dict)
    for i in range(3):
        normal = source.data(f"generation/run_{i}.json")
        reversed_run = source.data(f"generation/reversed_{i}.json")
        model = normal["meta"]["model"]
        check(model not in models and model == reversed_run["model"], "Model pairing mismatch.")
        models.add(model)
        reverse = {r["i"]: r for r in reversed_run["rows"]}
        check(len(reverse) == len(reversed_run["rows"]) == 64, "Expected 64 reversed prompts.")
        for response in normal["rows"]:
            idx = response["i"]
            task = prompts[idx]
            if task["arm"] not in ARMS:
                continue
            case, arm = task["case"], task["arm"]
            key = (model, case, task["rotation"])
            order = task["order"]
            check(len(order) == 4 and set(order) == RULES, "Invalid menu.")
            check(arm not in blocks[key], "Duplicate case, model, rotation and condition.")
            letter, rule = decode(response, order)
            blocks[key][arm] = (letter, rule, order)
            if arm == "hidden":
                lines = task["prompt"].splitlines()
                positions = [k for k, line in enumerate(lines) if line[:3] in ("A. ", "B. ", "C. ", "D. ")]
                check("".join(lines[k][0] for k in positions) == LETTERS, "Missing option labels.")
                for pos, new_letter in zip(positions, LETTERS[::-1]):
                    lines[pos] = new_letter + lines[pos][1:]
                check("\n".join(lines) == reverse_text[idx], "Text changed beyond label reversal.")
                new_letter, new_rule = decode(reverse[idx], order, LETTERS[::-1])
                blocks[key]["reversed"] = (new_letter, new_rule, order)
    expected = {(m, c, r) for m in models for c in book for r in range(4)}
    check(set(blocks) == expected, "Incomplete case/model/rotation grid.")
    for model, case, r in expected:
        block = blocks[model, case, r]
        check(set(block) == set(ARMS) | {"reversed"}, "Incomplete matched block.")
        order = blocks[model, case, 0]["hidden"][2]
        check(all(row[2] == order[r:] + order[:r] for row in block.values()),
              "Cyclic option order differs across matched prompts.")
    return blocks, book, winners, sorted(models)


def order_summary(groups, book, arm):
    """Each model-case group contributes four choices and six rotation pairs."""
    correct = letter_agreement = policy_agreement = fixed_letter = fixed_policy = 0
    regrets, uniform = [], []
    for (_, case), group in groups.items():
        costs = book[case]["costs"]
        best = min(costs.values())
        choices = [g[arm][1] for g in group]
        letters = [g[arm][0] for g in group]
        fixed_policy += len(set(choices)) == 1
        fixed_letter += len(set(letters)) == 1
        policy_agreement += sum(a == b for a, b in combinations(choices, 2))
        letter_agreement += sum(a == b for a, b in combinations(letters, 2))
        correct += sum(costs[c] == best for c in choices)
        regrets.extend(100 * (costs[c] / best - 1) for c in choices)
        uniform.append(100 * (statistics.mean(costs.values()) / best - 1))
    return dict(
        model_case_blocks=len(groups), choices=len(regrets), correct=correct,
        fixed_policy_blocks=fixed_policy, fixed_letter_blocks=fixed_letter,
        same_policy_pairs=policy_agreement, same_letter_pairs=letter_agreement,
        rotation_pairs=6 * len(groups), mean_menu_regret_pct=statistics.mean(regrets),
        uniform_mean_menu_regret_pct=statistics.mean(uniform),
    )


def switch_summary(groups, winners):
    transitions = Counter()
    for (_, case), group in groups.items():
        best = winners[case]
        for block in group:
            first_letter, first, _ = block["hidden"]
            second_letter, second, _ = block["reversed"]
            transitions["same_policy" if first == second else "different_policy"] += 1
            transitions["same_letter" if first_letter == second_letter else "different_letter"] += 1
            transitions["both_correct" if first == second == best else
                        "lost" if first == best else "gained" if second == best else "both_wrong"] += 1
    return dict(transitions)


def summarize_choice(source):
    blocks, book, winners, models = read_choices(source)
    by_model = {}
    for model in ["ALL"] + models:
        groups = defaultdict(list)
        for (m, c, _), group in blocks.items():
            if model == "ALL" or m == model:
                groups[m, c].append(group)
        by_model[model] = {a: order_summary(groups, book, a) for a in ARMS}
        by_model[model]["label_reversal"] = switch_summary(groups, winners)

    # All twelve decisions per case stay together. For integer outcomes we can
    # evaluate the complete bootstrap distribution without Monte Carlo noise.
    counts = defaultdict(Counter)
    per_case = defaultdict(lambda: defaultdict(list))
    for (_, c, _), block in blocks.items():
        costs = book[c]["costs"]
        minimum = min(costs.values())
        uniform = statistics.mean(costs.values())
        for arm, (letter, rule, _) in block.items():
            counts[arm][c] += rule == winners[c]
            per_case[c][arm].append(100 * (costs[rule] - uniform) / minimum)
        counts["policy_switch"][c] += block["hidden"][1] != block["reversed"][1]
        counts["same_letter"][c] += block["hidden"][0] == block["reversed"][0]
    for arm, base in [("shown", "hidden"), ("numbers", "shown"), ("numbers", "hidden"),
                      ("reversed", "hidden")]:
        counts[f"{arm}_minus_{base}"] = {c: counts[arm][c] - counts[base][c] for c in book}
    exact = {k: exact_case_interval(v, winners, 4 * len(models)) for k, v in counts.items()}

    # Continuous costs use Monte Carlo resampling with the original stratum
    # sizes. This is a difference of mean relative regrets in percentage points.
    rng = np.random.default_rng(101701)
    cases = sorted(book, key=lambda c: (winners[c], c))
    data = np.array([[statistics.mean(per_case[c][arm]) for arm in ARMS] for c in cases])
    indices = np.concatenate([rng.integers(4*i, 4*i+4, size=(REPLICATES, 4))
                              for i in range(4)], axis=1)
    sampled = data[indices].mean(axis=1)
    contrasts = {}
    for j, arm in enumerate(ARMS):
        contrasts[arm] = interval(data[:, j].mean(), sampled[:, j])
    return dict(by_model=by_model, exact_case_bootstrap_pct_or_pp=exact,
                mean_menu_regret_minus_uniform_pp=contrasts)


def interval(value, draws):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(estimate=float(value), lo=float(lo), hi=float(hi))


def summarize_replays(source):
    """Hold the sampled formulas fixed and cluster by family/profile/case."""
    rows = source.rows("transfer/replays.csv")
    frozen = {x["id"]: x for x in source.data("transfer/frozen.json")}
    by_id = defaultdict(dict)
    cases = defaultdict(dict)
    raw_id = {}
    for row in rows:
        candidate, case = row["id"], row["holdout_case"]
        f = frozen[candidate]
        check(f["family"] == row["family"] and f["kind"] == row["kind"], "Source mismatch.")
        check(case not in by_id[candidate] and row["feasible"] == "1", "Duplicate or failed replay.")
        score = float(row["cost"]) - float(row["myopic_cost"])
        win = int(score < -EPS)
        check(int(row["win"]) == win, "Win flag differs from paired costs.")
        by_id[candidate][case] = score
        family = row["family"]
        cases[(family, row["profile"], case)][candidate] = win
        raw_id.setdefault((family, row["kind"], f["raw"]), candidate)
    check(set(by_id) == set(frozen) and len(cases) == 90, "Transfer coverage mismatch.")
    check(all(len(g) == 30 for g in by_id.values()), "Each answer must have 30 matched cases.")
    for candidate, scores in by_id.items():
        f = frozen[candidate]
        first = raw_id[f["family"], f["kind"], f["raw"]]
        check(scores.keys() == by_id[first].keys() and
              all(abs(score - by_id[first][c]) < EPS for c, score in scores.items()),
              "Repeated raw response differs across identical holdout cases.")

    # Each case resample retains every answer evaluated on that case, including
    # repeats. A parallel estimate retains one exact string per family/class.
    keep = set(raw_id.values())
    strata = defaultdict(list)
    family_wins = Counter()
    for (family, profile, _), scores in sorted(cases.items()):
        wins = sum(scores.values())
        family_wins[family] += wins
        distinct = [w for i, w in scores.items() if i in keep]
        strata[family, profile].append([wins, len(scores), sum(distinct), len(distinct), int(wins > 0)])
    rng = np.random.default_rng(7103)
    estimates, draws = np.zeros(5), np.zeros((REPLICATES, 5))
    for values in strata.values():
        array = np.asarray(values)
        check(len(set(array[:, 1])) == len(set(array[:, 3])) == 1,
              "Case coverage differs within a family and profile.")
        n = len(values)
        estimates += array.sum(axis=0)
        draws += array[rng.integers(0, n, size=(REPLICATES, n))].sum(axis=1)

    results = {}
    for name, j in [("all_responses", 0), ("unique_raw_within_family_and_class", 2)]:
        rate = interval(100 * estimates[j] / estimates[j+1], 100 * draws[:, j] / draws[:, j+1])
        results[name] = dict(answers=len(frozen) if j == 0 else len(keep), wins=int(estimates[j]),
                             pairs=int(estimates[j+1]), win_pct=rate)
    results["cases_with_any_win"] = int(estimates[4])
    results["unique_cases"] = len(cases)
    results["wins_by_family"] = dict(family_wins)
    return results


def summarize_confirmation(source):
    """Paired ratio of mean costs and leave-one-profile-out sensitivity."""
    rows = source.rows("transfer/confirmation/paired.csv")
    check(len(rows) == len({r["case"] for r in rows}) == 400, "Expected 400 unique cases.")
    rng = np.random.default_rng(876501)
    profiles, bootstrap = [], []
    for profile in ("1", "2", "3", "4"):
        sample = np.asarray([[float(r[k]) for k in ("frozen", "myopic", "true_dla")]
                             for r in rows if r["profile"] == profile])
        check(sample.shape == (100, 3) and np.isfinite(sample).all() and np.min(sample) > 0,
              "Expected 100 complete paired cost records per profile.")
        profiles.append(sample.mean(axis=0))
        bootstrap.append(sample[rng.integers(0, 100, size=(REPLICATES, 100))].mean(axis=1))
    means, draws = np.mean(profiles, axis=0), np.mean(bootstrap, axis=0)
    result = {}
    for reference, j in (("myopic", 1), ("true_dla", 2)):
        result[reference] = interval(100 * (means[0] / means[j] - 1),
                                     100 * (draws[:, 0] / draws[:, j] - 1))
    omitted = {}
    for i in range(4):
        reduced = np.mean(np.delete(profiles, i, axis=0), axis=0)
        omitted[str(i + 1)] = float(100 * (reduced[0] / reduced[1] - 1))
    result["omit_profile_vs_myopic"] = omitted
    return result


def run(path):
    source = Inputs(path)
    try:
        return {"choice": summarize_choice(source), "replay": summarize_replays(source),
                "confirmation_relative_change_pct": summarize_confirmation(source)}
    finally:
        source.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Complete ZIP or extracted project directory.")
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2, sort_keys=True, allow_nan=False))
