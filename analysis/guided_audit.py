"""Read-only secondary analysis of the archived guided policy trials. Python 3.11+."""
from __future__ import annotations

import argparse
import ast
import csv
import itertools
import json
import math
import re
import zipfile
from functools import cache
from pathlib import Path

FIELDS = {"PFA": "action", "CFA": "objective", "VFA": "value", "DLA": "stage"}
RUNS = {"primary": "PILOT", "followup": "PLAIN"}
STAGE = "c*q+k*(q>0)+h*max(net,0)+p*max(-net,0)"
EPS = 1e-8


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, b, abs_tol=EPS, rel_tol=0)


def reference_costs(c):
    """Rebuild the optimum and prespecified controls without loading archive code.

    Use integer cents and sum costs over equally likely suffixes. A control
    plans its own actions, then faces all three demand branches at each step.
    """
    unit, fixed, hold, penalty = (round(100 * c[key]) for key in ("c", "k", "h", "p"))
    means, spread = c["means"], c["spread"]
    n = len(means)

    def actions(t, s):
        limit = min(c["cap"][t], c["storage"] - c["inbound"][t] - s)
        check(limit >= 0, "negative capacity")
        return range(limit + 1)

    def step(t, s, q, d):
        stock = s + q + c["inbound"][t] - d
        cost = unit*q + fixed*(q > 0) + hold*max(stock, 0) + penalty*max(-stock, 0)
        return cost, stock if c["mode"] == "backlog" else max(stock, 0)

    @cache
    def plan(t, s, depth):
        if depth == 0 or t == n:
            return 0, 0
        options = []
        for q in actions(t, s):
            cost, after = step(t, s, q, means[t])
            options.append((cost + plan(t + 1, after, depth - 1)[0], q))
        return min(options)

    @cache
    def tree(rule, t, s):
        if t == n:
            return 0
        demand = [max(means[t] + shock, 0) for shock in (-spread, 0, spread)]
        choices = actions(t, s)
        arrivals = c["inbound"][t]
        if rule == "zero":
            choices = [0]
        elif rule == "PFA":
            choices = [min(choices.stop - 1, max(0, means[t] + max(demand) - s - arrivals))]
        elif isinstance(rule, int):
            choices = [plan(t, s, rule)[1]]
        elif rule in ("CFA", "VFA"):
            def score(q):
                immediate = sum(step(t, s, q, d)[0] for d in demand)
                gap = s + q + arrivals - means[t]
                future = (n-t-1) * (hold*max(gap, 0) + penalty*max(-gap, 0))
                return immediate + (3 * future if rule == "VFA" else 0)
            choices = [min(choices, key=score)]
        else:
            check(rule == "optimal", "unknown reference rule")
        totals = []
        for q in choices:
            outcomes = [step(t, s, q, d) for d in demand]
            totals.append(sum(cost * 3**(n-t-1) + tree(rule, t+1, after)
                              for cost, after in outcomes))
        return min(totals)

    return {rule: tree(rule, 0, c["s0"]) / (100 * 3**n)
            for rule in ("optimal", "zero", "PFA", "CFA", "VFA", 2, 3, 4)}


def classify(kind, raw, prompt):
    """Label patterns in accepted JSON. No model expression is run."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    spec = json.loads(text)
    check(spec["class"] == kind, "inconsistent requested class")
    expr = spec[FIELDS[kind]]
    check(isinstance(expr, str) and len(expr) <= 400, "bad expression field")
    if kind in ("CFA", "DLA"):
        check(f"Stage cost = {STAGE}." in prompt, "stage cost missing from prompt")
        if expr.replace(" ", "") == STAGE:
            return "literal_stage", spec.get("horizon") if kind == "DLA" else "CFA"
    if kind == "VFA":
        # In the VFA schema x is the only argument affected by the order q.
        names = {node.id for node in ast.walk(ast.parse(expr)) if isinstance(node, ast.Name)}
        if "x" not in names:
            return "vfa_without_x", "CFA"
    if kind == "PFA" and expr.strip() == "0":
        return "zero_action", "zero"
    return "other_feasible", None


def read_run(folder, prefix, cases, references):
    data = folder / "llm_outputs"
    log = (folder / "colab_cell_output.txt").read_text(encoding="utf-8")
    raw = [json.loads(line.removeprefix(prefix + "_RECORDS "))
           for line in log.splitlines() if line.startswith(prefix + "_RECORDS ")]
    rows = json.loads((data / "raw_results.json").read_text(encoding="utf-8"))
    check(raw == [rows], "raw records inconsistent with captured Colab output")
    check(cases == json.loads((data / "cases.json").read_text(encoding="utf-8")),
          "case bank changed")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    check(json.loads(log.split(prefix + "_ENV ", 1)[1]) == manifest, "manifest mismatch")
    check(len(set(manifest["models"])) == 3 and not manifest["failures"], "incomplete run")
    prompts = json.loads((data / "prompts.json").read_text(encoding="utf-8"))
    prompts = {(r["case"], r["class"]): r["prompt"] for r in prompts}
    check(set(prompts) == set(itertools.product(references, FIELDS)), "incomplete prompts")
    with (folder / "audit" / "audit_rows.csv").open("r", encoding="utf-8") as stream:
        details = list(csv.DictReader(stream))
    expected = set(itertools.product(manifest["models"], references, FIELDS))
    out = []
    for r, d in zip(rows, details, strict=True):
        key = r["model"], r["case"], r["class"]
        check(key in expected, f"duplicate or unexpected record {key}")
        expected.remove(key)
        check(key == (d["model"], d["case"], d["class"]), f"audit key mismatch {key}")
        ref = references[r["case"]]
        kind, cost = r["class"], r["cost"]
        feasible = cost is not None
        valid = bool(r["structural_valid"])
        check(not feasible or valid, f"inconsistent feasibility {key}")
        check(close(ref["optimal"], r["optimal"]), f"optimum mismatch {key}")
        check(not feasible or cost >= ref["optimal"] - EPS, f"cost below optimum {key}")
        near = feasible and 100 * (cost - ref["optimal"]) / ref["optimal"] <= 10 + 1e-7
        win = feasible and cost < ref["CFA"] - EPS
        check((valid, feasible, near) == (int(d["structural"]), int(d["executable"]),
                                        int(d["within_10pct"])), f"flag mismatch {key}")
        check((feasible, near) == (r["executable_feasible"], r["within_10pct_optimal"]),
              f"score mismatch {key}")
        tag, rule = "failed", None
        changed = False
        if feasible:
            tag, rule = classify(kind, r["raw"], prompts[r["case"], kind])
            if rule is not None:
                check(close(ref[rule], cost), f"pattern cost mismatch {key}")
            if kind in ("DLA", "VFA"):
                changed = int(d["changes_vs_ablated"]) > 0
            if tag == "vfa_without_x":
                check(not changed and int(d["sensitive_states"]) == 0,
                      f"inconsistent value ablation {key}")
        out.append(dict(model=r["model"], case=r["case"], kind=kind, pattern=tag,
                        structural=valid, feasible=feasible, near=near, win=win,
                        changed=changed))
    check(not expected, "missing guided records")
    return out


def summary(rows):
    return {"attempts": len(rows), **{field: sum(r[field] for r in rows)
            for field in ("structural", "feasible", "near", "win")}}


def classes(rows):
    result = {}
    for kind in FIELDS:
        group = [r for r in rows if r["kind"] == kind]
        result[kind] = summary(group)
        if kind in ("VFA", "DLA"):
            result[kind]["changed_vs_ablation"] = sum(r["changed"] for r in group)
        if kind in ("CFA", "DLA"):
            matches = [r for r in group if r["pattern"] == "literal_stage"]
            result[kind].update(literal_stage=len(matches), near_literal=sum(r["near"] for r in matches))
    return result


def analyze(root):
    guided = root / "guided"
    cases = json.loads((guided / "primary/llm_outputs/cases.json").read_text(encoding="utf-8"))
    refs = {c["name"]: reference_costs(c) for c in cases}
    check(len(refs) == len(cases) == 12, "expected 12 distinct cases")
    arms = {name: read_run(guided / name, prefix, cases, refs) for name, prefix in RUNS.items()}
    check({r["model"] for r in arms["primary"]} == {r["model"] for r in arms["followup"]},
          "checkpoints differ between arms")
    rows = list(itertools.chain.from_iterable(arms.values()))
    controls = {}
    for kind in FIELDS:
        rule = 3 if kind == "DLA" else kind
        controls[kind] = dict(cases=len(refs),
                              near=sum(c[rule] <= 1.1*c["optimal"] + EPS for c in refs.values()),
                              win=sum(c[rule] < c["CFA"] - EPS for c in refs.values()))
    return {
        "all": summary(rows),
        "by_class": classes(rows),
        "by_prompt": {name: classes(group) for name, group in arms.items()},
        "by_pattern": {tag: summary([r for r in rows if r["pattern"] == tag])
                       for tag in sorted({r["pattern"] for r in rows})},
        "hand_coded_controls": controls,
        "near_or_win": [dict(prompt=name, **r) for name, group in arms.items()
                        for r in group if r["near"] or r["win"]],
    }


def audit(path):
    path = Path(path)
    if path.is_dir():
        return analyze(path)
    with zipfile.ZipFile(path) as archive:
        return analyze(zipfile.Path(archive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Original extracted root or ZIP")
    print(json.dumps(audit(parser.parse_args().input), indent=2))
