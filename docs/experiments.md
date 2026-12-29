# Experiment guide

## Which files answer which question?

| Question | Inputs | Implementation | Evidence |
|---|---|---|---|
| Can a model supply a formula for a specified mechanism? | [Template](../experiments/guided/primary/llm_outputs/prompts.json) and [plain](../experiments/guided/followup/llm_outputs/prompts.json) | [Bounded parser and simulator](../experiments/guided/benchmark.py) | [Template outputs](../experiments/guided/primary/llm_outputs/raw_results.json), [plain outputs](../experiments/guided/followup/llm_outputs/raw_results.json), [audit](../analysis/guided.json) |
| Which mechanisms appear without class names? | [Prompt bank](../experiments/study/generation/prompts.json) | [Coding rubric](../experiments/study/generation/rubric.md) | [Long outputs and reviews](../experiments/study/generation/coded_proposals.csv) |
| Can models choose the cheapest policy? | [Cases and reference costs](../experiments/study/generation/selection_costs.json) | [Selection and scoring](../analysis/paired_diagnostics.py) | [Choices](../experiments/study/generation/choices.csv), [estimates](../analysis/results.json) |
| Do different labels change orders? | [Matched pairs](../experiments/study/generation/label_pairs.csv) | [Common demand prefixes](../analysis/operations.py) | [Rates and intervals](../analysis/operations.json), [independent enumeration](../tests/test_operations.py) |
| Does a generated formula transfer? | [Frozen responses](../experiments/study/transfer/frozen.json) | [Replay](../experiments/study/transfer/replay.py) and [400-case test](../experiments/study/transfer/confirmation/confirmation.py) | [Replay costs](../experiments/study/transfer/replays.csv), [confirmation](../experiments/study/transfer/confirmation/summary.csv) |

## Accounting for dependence

There are 518 unique scenario configurations. The guided and open tasks share the same 12 original cases. The menu uses 16 more. The transfer and single-rule checks add 90 and 400. Demand paths integrate a probability distribution exactly. They do not increase the experimental sample size.

- The 288 guided prompts cross three models, 12 cases, four requested mechanisms and two formats. For the separate 72 open prompts the 768-token follow-up extends the 256-token run. Review labels are fixed, with disagreements retained. See [formula audit](guided.md).
- The primary choice experiment has 576 next-token rankings, plus 192 post hoc label reversals. The four cyclic rotations reuse each menu. Each policy wins in four deliberately selected scenarios. [Paired estimation](paired.md) keeps all rotations and models for each case together.
- The 2,040 replays hold formulas fixed. A formula is paired only with cases in its original family. The 400-case experiment tests one selected formula. Confidence intervals condition on the scenario generator, selected rules and fixed prompt designs.

## Order disagreement

For a matched pair the two rules see exactly the same initial conditions and demand history. Before the first unequal quantity the stocks agree. At each period the implementation counts common prefixes that choose the same order, then branches into three equiprobable demands. The complement of the surviving probability is cumulative disagreement. Each pairing contributes 729 histories. The independent test enumerates every history and compares the two complete order vectors.

Define regret as 100 times the excess expected cost divided by the cheapest menu cost. The signed contrast subtracts original regret from reversed regret. Mean absolute change takes the absolute value before averaging. The 95% intervals use 20,000 paired case resamples within winning-rule strata with seed 47119. The [comparison plot](../figures/orders-and-regret.pdf) also gives the cost contrast against uniform choice.

## Replaying and extending

Use the root [reproduction script](../reproduce.py) for saved results. The original scripts under experiments write to their working directories. Run those on a copy. The archive is a frozen historical record and retains its original relative paths and documentation.

For new predictions use the [guided notebook](../experiments/guided/Powell_Colab_Pilot.ipynb) or [open and selection notebook](../experiments/study/Policy_Choice_Colab.ipynb) in a clean runtime. Downloading model weights and running inference are separate from offline validation. The later [revision file](../experiments/study/generation/model_cache_revisions.json) pins model versions. Guided manifests lack revision IDs. Cached identifiers alone cannot guarantee identical inference. Hardware, precision and libraries can also change logits. The same-family model reviews have no complete reproducible inference record. Treat open classifications as exploratory.

To install just the independent evaluator, use `python -m pip install .` with Python 3.10 or newer. To install analysis dependencies in a checkout use Python 3.12 and `python -m pip install -e '.[analysis]'`. Repository scripts and data stay in the checkout. Additional policies must return a feasible integer for every reached state.
