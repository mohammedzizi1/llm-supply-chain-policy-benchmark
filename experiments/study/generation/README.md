# Generation and comparison on Colab



## Design

The same three public instruction-tuned checkpoints as in the earlier pilot ran on a Google Colab Tesla T4. Each model was loaded by exact public revision using the Transformers library. The code set the seed to 9214, used FP16 weights, left padding and batches of eight. Each task used a fresh user chat without past messages. No generated program was executed. All scenarios use synthetic data. The three models include two sizes from one family. This experiment describes these checkpoints and prompts, with no population claim.

### Proposing a policy from scratch

Each model answered two open prompts on each of the original 12 cases. One asked for a short manager's procedure, the other for pseudocode. Both left all methods unnamed. No solver, example, or answer menu was provided. See the 72 original generations and their lengths in `proposals.csv`. The 256-token cap affected 54 of 72 responses. A matched follow-up raised only that cap to 768, regenerated all 72 answers, and checked whether each retained the original answer as a prefix. The longer outputs are the source of the exploratory mechanism classification. Count each prompt once.

The class criteria in `rubric.md` were written before reading model outputs. Two separately prompted AI reviewers used the same rubric, working with a shuffled file containing only IDs and response text. They had no model, cost or prompt labels. These reviews are judgments by AI systems from the same family. They cannot substitute for independent human validation. Count a mechanism only when both chose that label. Keep disagreements and unclear outputs in the denominator. A recognizable approach can be infeasible or economically poor. Neither the percentages nor missing mechanisms reveal internal neural computations.

### Choosing among supplied policies

The 16 fresh six-period cases constitute a deliberately balanced challenge. `controls.py` uses seed 140142. It screens out cases whose scheduled arrivals could force overflow under a feasible action sequence, then takes the first four qualifying wins per rule from a reproducible pseudorandom sequence. Qualification requires four distinct costs at four decimal places and a runner-up at least 1% more expensive than the winner. Selection stopped at candidate 2347. It used the costs of the four hand-coded policies before model inference. The 16 cases have different parameter distributions from the 90 transfer cases. Their families are uneven within winning classes. Generalizing these percentages beyond this design would be unwarranted.

| Rule | Scoring convention | Action mechanism |
|---|---|---|
| Direct rule | PFA | Replenish to the upper end of this period's demand, clipped to feasibility. |
| Immediate cost | CFA | Minimize the true expected cost for the current period, a myopic proxy for the full objective. |
| Future value | VFA | Minimize immediate expected cost plus a linear continuation estimate of minus 0.8 times unit cost times pre-demand stock. Drop this term in the last period. |
| Lookahead | DLA | Optimize over up to three periods using demand forecasts, implement only the first order and replan. |

A single representative cannot measure an entire class's quality. The mechanism names are analyst labels. Models see none of those names. The internal scoring code supplies lower quantity tie-breaking, uses integer-scaled costs, and evaluates every demand branch. `selection_costs.json` includes both the best among the four policies and the unrestricted stochastic optimum. The **target here is the cheapest of the four**. Policies are not necessarily optimal. `verify.py` rechecks expected cost by a second implementation.

For each of 16 cases the four descriptions were shuffled with seed 30519 and rotated so each candidate occupied each position once. Prompts in the three arms contain descriptions alone (hidden), descriptions plus known expected total costs (shown), or four numeric costs without context (numbers). The last arm checks simple numeric choice. Every option letter is a single token. We saved next-token scores for A through D and took the highest, resolving exact ties by the first in alphabetical order. In all 576 primary selections the unrestricted highest scoring token was also one of these four letters. `comparison.csv` lists tied maxima. No sample was dropped. Chance expectation is 25% under uniform choice. All 192 scores per condition reuse the same 16 problems. Four rotations do not count as four independent scenarios.

`case_bootstrap.csv` reports illustrative paired 95% percentile intervals from 20,000 bootstrap draws. Each draw samples four cases with replacement separately for each winning policy. All orderings, models and conditions stay together within each sampled case. These intervals describe the limited variation among the selected scenarios with each winner equally represented. They omit model and prompt population uncertainty. With only four cases in each stratum, use them descriptively.

### Post hoc checks

Because the smallest model always selected A, a new matched run kept each description in the same position and reversed the option labels to D, C, B, A. It changed exactly four characters in every descriptions-only prompt. The opening request retained its original list of permitted letters. The test separates repeating a letter from following a fixed position in this prompt. Other prompt wording, including the order in the instruction itself, could affect these outcomes.

A second sensitivity check averaged each candidate's unnormalized score across four rotations. This cancels constant additive preferences for a letter. A tie for maximum shares credit equally. This diagnostic is labeled separately in `order_averaged_summary.csv`.

## Reproduction

To reproduce the saved analysis without a GPU, run these commands from this directory. Python 3.12 and NumPy are sufficient. The CSVs are overwritten locally. The scripts verify the printed checksums of the raw records captured from the Colab outputs, including model IDs, public revisions and the prompt bank.

```sh
python -B prepare.py
python -B ingest.py primary_output.txt
python -B review_prep.py
python -B codereview.py
python -B labels.py
python -B sensitivity.py
python -B uncertainty.py
```

The open-answer labels are frozen judgments. Replaying the analysis reads both recorded reviews. To repeat inference, open the combined notebook at the top of this archive and run all cells in a fresh environment. It is an unexecuted replay copy with the two appended experiments. The original six code cells, before the length and label checks, are retained in this directory. `inference.py`, `extended.py` and `reverse.py` contain the source for the notebook stages. The last two and the summary in dashboard.py require earlier notebook variables. The recorded Python, PyTorch and Transformers versions are in each primary run file. Differences in software or numerical precision can affect outputs.
