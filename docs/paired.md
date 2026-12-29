# Paired sensitivity analysis

This secondary analysis reconstructs the forced choices from saved logits and option order, checks that reversal changed only the four option labels, and analyzes transfer using recorded paired costs. It reads the original archive without importing its code, modifying any input or running model-generated text. The analysis requires Python 3.11+ and NumPy. The supplied output was computed with NumPy 2.3.5.

From the repository root, run the following commands.

```sh
python -B -m analysis.paired_diagnostics experiments > regenerated.json
python -B -m unittest -v tests.test_paired_diagnostics
```

## Interpretation

- **Choice blocks.** Each model sees the same menu under four cyclic permutations. A block is one model, one case and one condition. The six unordered pairs of rotations provide descriptive agreement counts. They share predictions. Under any fixed letter, the chosen rule visits each menu option exactly once, producing the same block-average cost as uniform random choice. After relabeling, a repeated letter and a repeated policy are mutually exclusive because reversal fixes no letter.
- **Exact case bootstrap.** For binary rates and paired rate differences we sum counts over all 12 model and rotation combinations within each case. We resample four cases with replacement separately within each winning-policy stratum and keep each case's paired conditions together. Integer convolution counts all 4^16 ordered bootstrap outcomes, including multiplicities. We report inverse-CDF 2.5th and 97.5th percentiles of this finite distribution. Percentage-point differences use paired case totals. Exact enumeration eliminates Monte Carlo error but leaves variability from just four distinct cases per stratum.
- **Cost regret.** For each case, let the minimum of the four expected costs be M, the chosen policy's expected cost C and the mean of the four costs U. Mean menu regret averages 100(C/M − 1) across decisions. The reported contrast averages 100(C − U)/M in percentage points. The 95% percentile intervals use 20,000 paired case resamples, stratified by the cheapest menu rule, with seed 101701.
- **Transfer.** All comparisons hold the 68 generated answers fixed. A win requires an expected cost more than 1e−8 below the one-period baseline, with a difference exactly at the tolerance counted as a tie. The second weighting scheme counts each distinct raw response string once within family and requested class. It retains 44 combinations. Different strings can imply identical decisions. For both rates, we resample whole holdout cases within each family and parameter profile, retaining all answers on a sampled case, with 20,000 draws and seed 7103. The number of cases with any win is an upper bound for a selector limited to the tested formulas in that family. It uses hindsight.
- **Confirmation.** The 400-case analysis computes the percentage change in mean costs, 100(mean candidate / mean reference − 1). It pairs all policies on each case, resampling 100 cases within each of four profiles, 20,000 times with seed 876501. A separate diagnostic removes each profile in turn and weights the other three equally.
- **Scope.** All intervals are descriptive and conditional on the selected model set, prompt formatting, rules, and synthetic design. The simulation intervals also hold the previously generated formulas fixed. These post hoc checks do not establish general LLM capability or resolve the universal scope of the policy taxonomy.
