# Fresh check of the repeated four-period lookahead rule

This single-formula check follows an exploratory 1.25% reduction in mean cost over 30 production cases. The Qwen2.5-1.5B answers P068 and P080 have identical text. We froze that formula and used it once on each of 400 new six-period production-backlog cases. Each of the four existing generator profiles contributes 100 cases.

## Main result

The apparent saving did not replicate. Expected costs averaged **108.56** for the frozen rule, **105.47** for myopic, **107.55** for true-cost lookahead and **88.61** for the exact optimal policy. Lower cost is better.

| Reference | Mean paired difference, frozen minus reference | Paired 95% interval | Relative change in means | Wins / ties / losses out of 400 |
|---|---:|---:|---:|---:|
| Myopic | +3.095 | +0.510 to +5.498 | +2.93% | 124 / 0 / 276 |
| True-cost lookahead | +1.006 | +0.804 to +1.214 | +0.93% | 3 / 290 / 107 |

The frozen rule reached the 10% cost threshold on 72/400 cases (18.0%). Myopic reached it on 214/400 (53.5%) and true-cost lookahead reached it on 98/400 (24.5%).

| Profile | Frozen minus myopic | Paired 95% interval | Relative change in means | Frozen wins out of 100 |
|---|---:|---:|---:|---:|
| 1 | +0.970 | −1.341 to +2.968 | +1.81% | 25 |
| 2 | −0.775 | −5.780 to +3.803 | −0.70% | 41 |
| 3 | +30.000 | +26.821 to +33.038 | +26.77% | 5 |
| 4 | −17.815 | −26.243 to −10.218 | −12.30% | 53 |

Performance varied across profiles. True-cost lookahead also reduced mean cost by 12.61% in profile 4 and matched the frozen rule's cost on all 100 profile 3 cases. Profiles vary costs and demand characteristics together. Differences cannot be assigned to a single factor.

## What was compared

The model expression uses a constant product of unit and fixed costs plus holding and shortage charges on net stock. The hand-coded comparator uses the original ordering charge proportional to quantity, the fixed charge only on positive orders, and the same net-stock charges. Both use the same supplied deterministic rolling optimizer with a four-period maximum horizon and mean demand forecasts. Myopic minimizes true expected one-period cost over feasible choices. Evaluation always uses the true stochastic costs. A second integer-cent dynamic program checks each expected cost and optimum, sharing only the chosen actions with the first evaluator. This is a simulation of frozen expressions with no further model calls.

Each new case uses seed 9000000 + 1000 × (profile − 1) + j, with j from 0 through 99. The script checks full parameter uniqueness against all 12 original and 90 earlier transfer cases. The paired bootstrap resamples 100 whole cases with replacement separately within each profile for each of 20,000 replicates, pairing policies on every sampled case. Percentile intervals use seed 876501. The overall estimate weights the four profiles equally. Relative changes compare mean costs. Ties are differences within 0.00000001 cost units. Intervals describe case sampling under this simulator and fixed mix of profiles. They exclude uncertainty from selection of the rule, model decoding and real-world data. Profile comparisons are exploratory, with no multiple-comparison adjustment.

## Reproduce

Run `python -B confirmation.py` here with Python 3.12 and NumPy 2.3.5. Keep the parent folder's `benchmark.py`, `verify.py`, `frozen.json` and `holdout.json`. The script saves all generated parameters in `cases.json`, individual costs in `paired.csv` and comparisons in `summary.csv`. The internal comparison name `true_dla` means lookahead using the true stage-cost expression with deterministic forecasts. It is distinct from the stochastic optimum.
