# Do the same formulas work on fresh cases?

This exploratory check reuses the **68 answers that ran successfully** in the two pilot runs. They contain 30 distinct raw strings. We scored each unchanged answer on the same 30 new cases in its original family. The 2,040 answer–case pairs use only 90 distinct cases. There was no new model inference, repair, tuning or selection on the new costs. Because answers and cases recur, these counts cannot serve as independent observations or estimate a new generation success rate.

## Results

All 2,040 replays produced feasible decisions. The cost threshold is an expected six-period cost at most 10% above the exact optimum. A strict win means lower expected cost than a policy minimizing expected current cost over feasible quantities, using the same case. Ties use a tolerance of 0.00000001 cost units.

| Original class | Frozen answers | Replays | Within 10% | Beat myopic | Tied myopic | Myopic within 10% on matched cases |
|---|---:|---:|---:|---:|---:|---:|
| PFA | 4 | 120 | 0 (0%) | 0 (0%) | 0 | 102 (85.0%) |
| CFA | 34 | 1,020 | 277 (27.2%) | 23 (2.3%) | 270 | 840 (82.4%) |
| VFA | 3 | 90 | 54 (60.0%) | 0 (0%) | 90 | 54 (60.0%) |
| DLA | 27 | 810 | 217 (26.8%) | 97 (12.0%) | 0 | 648 (80.0%) |
| All | 68 | 2,040 | 548 (26.9%) | 120 (5.9%) | 360 | 1,644 (80.6%) |

The myopic policy was within the threshold in 72 of the 90 unique cases, including all 60 cases involving retail or packaging, and 12 of 30 production cases. The table weights those cases according to the number of eligible answers in each family. The original VFA terms were independent of the quantity selected, leaving the built-in myopic choice intact. No successful VFA answer was available for packaging.

## The five answers that originally beat myopic

They won in just three original production cases. Together they won 47 of 150 subsequent paired comparisons (31.3%) and reached the 10% cutoff 30 times (20.0%), compared with 60 times for myopic (40.0%). All five were evaluated against the same 30 new production cases and reduce to three behaviors.

| Formula | Source rows | Wins per 30 | Within 10% per 30 |
|---|---|---:|---:|
| Qwen2.5-0.5B, DLA using starting stock | P032 | 3 | 0 |
| Qwen2.5-1.5B, DLA using end stock | P068 and P080 | 14 | 7 |
| Qwen2.5-1.5B, CFA producing the largest feasible quantity | F066 and F074 | 8 | 8 |

P068 and P080 repeat one expression verbatim. F066 and F074 use different coefficients, but their objectives decrease strictly with the nonnegative order quantity under the four cost profiles, so both always produce at capacity subject to storage. Each figure in this table counts a behavior once on the 30 shared cases. None won most cases. The end-stock DLA did achieve a slightly lower mean cost across these 30 cases (109.73 versus 111.12 for myopic), despite winning fewer than half. These are exploratory findings on this simulator.

## Reproduction and checks

Run from this directory with Python 3.11 or 3.12 using only the standard library.

```sh
python -B replay.py
python -B groups.py
```

To recreate the frozen file from the original pilot directories, add `--source PATH` to the first command, where PATH contains both `primary/` and `followup/`. Source rows count from one, with P for the template prompt and F for the follow-up. `frozen.json` includes the original response text. `benchmark.py` and `verify.py` are copies of the original evaluator and independent cost checker. The replay confirms each original cost and cutoff flag, checks uniqueness and coverage, and reuses cached results for identical class–response–case triples. The independent integer-cent dynamic program agrees with all recomputed optimal, baseline and successful policy costs to within 0.000000000000057. It uses the original expression interpreter to obtain actions.

Cases follow the original six-period generator, with parameter profiles 1 through 4 represented 8, 8, 7 and 7 times per family. The first seed is 451000. The seed increases by 100000 per family and 1000 per case slot, with successive integers for redraws. All full case parameter combinations differ from the original 12 and from each other. The generator rejected 16 draws before scoring because a reachable stock level could leave no room even for mandatory arrivals. This filter restricts the packaging cases and is independent of candidate performance. `holdout.json` lists every retained case and rejected seed.

The detailed pairings are in `replays.csv`. `by_candidate.csv`, `original_wins.csv` and `three_behaviors.csv` show individual and duplicate outcomes. `myopic.csv` and `myopic_summary.csv` count each new case once. `by_*.csv` and `overall.csv` summarize matched replays. A negative relative cost change means lower cost. The mean of case-level percentages weights each case equally. The percentage change in mean costs gives greater weight to cases with higher myopic cost.
