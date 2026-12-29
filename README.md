# Supply chain policy benchmark

[Quick start](#quick-start) · [Experiment guide](docs/experiments.md) · [Python evaluator](policybench/inventory.py) · [Raw predictions](experiments/study/generation/) · [Tests](tests/) · [Reproduction](#reproduce-the-results) · [Figures](figures/README.md) · [Citation](#citation)

How often does changing the letters beside four inventory rules change the order a language model would place?

Three small instruction models chose the cheapest rule **46 times out of 192** under each labeling. Only 13 pairs were correct under both. In total, reversing A–D to D–A changed the selected rule in **129 pairs** and the first order in **76 pairs**. The benchmark follows each choice through six periods of uncertain demand.

[![Policy transitions and changes in expected cost for all 192 paired choices. Reversing the answer labels preserved 63 policies and changed 129.](figures/label-effects.png)](figures/label-effects.pdf)

**Figure 1. Which choices changed when the labels were reversed?** The matrix on the left counts transitions from the original policy (row) to the new policy (column). The outlined diagonal contains the 63 unchanged choices. On the right, each cell is one matched prompt. Blue means lower cost, orange means higher cost, and dots mark an unchanged policy.

[Vector PDF](figures/label-effects.pdf) · [Source data](figures/data/choices.csv) · [Python code](analysis/figures.py) · [All three figures](figures/README.md)

## Quick start

The Python evaluator uses only the standard library. Run from a checkout with Python 3.10 or newer.

```bash
git clone https://github.com/mohammedzizi1/llm-supply-chain-policy-benchmark.git
cd llm-supply-chain-policy-benchmark
python -m examples.compare
```

Case `new-0003` is a retailer with nine units in stock, variable order limits and lost sales. Expected costs integrate all 729 demand histories. The optimal policy uses stochastic dynamic programming.

| Policy | Expected cost | Gap to optimum |
|:--|--:|--:|
| Optimal | 204.8025 | 0.00% |
| Order up to high demand | 227.1975 | 10.93% |
| Myopic | 226.0700 | 10.38% |
| Linear continuation estimate | 224.2867 | 9.51% |
| Three-period lookahead | 211.7407 | 3.39% |

To evaluate another rule, pass a function of stock and the zero-based period. The returned cost is a Python `Fraction`.

```python
from examples.compare import retail_example
from policybench import expected_cost, menu

case = retail_example()
cost = expected_cost(case, menu(case)["DLA"])
print(round(float(cost), 4))  # 211.7407
print(float(expected_cost(case, lambda stock, period: 0)))  # never order
```

## Results

The benchmark separates proposing a rule, supplying a formula to a solver and selecting a rule from a menu. Each task has a different denominator.

| Information in the selection prompt | Cheapest rule chosen | Mean menu regret |
|:--|--:|--:|
| Descriptions | 46/192 (24.0%) | 11.46% |
| Descriptions and costs | 49/192 (25.5%) | 9.67% |
| Costs alone | 59/192 (30.7%) | 7.31% |
| Uniform choice, exact expectation | 25.0% | 9.10% |
| Always choose three-period lookahead | 25.0% | 5.66% |

The 16 cases deliberately give each rule four wins. Any fixed letter visits every rule once over four rotations. Two independent uniform choices would switch policies 75% of the time. A deterministic minimum of the four printed costs identifies the winner in every prompt that shows costs. [Selection analysis](docs/paired.md) · [Order histories](analysis/operations.py)

[![The pooled probability of different orders rises from 39.6% in the first period to 60.7% by the sixth. Regret is lowest when models receive costs alone.](figures/orders-and-regret.png)](figures/orders-and-regret.pdf)

**Figure 2. Order disagreement and menu regret.** Each pair faces identical demand. The gray band shows pointwise 95% bootstrap intervals for the pooled probability of a different order. In the right panel, zero is the expected regret under uniform choice.

### Four policy classes

The labels follow Warren B. Powell’s [framework for stochastic optimization](https://doi.org/10.1016/j.ejor.2018.07.014). They describe visible decision procedures. The menu uses an untuned myopic rule as a simplified CFA proxy. [Powell’s definition](https://warrenpowell.org/policies/) describes parameterized optimization with tuning. No result measures how often a universal taxonomy is true.

| Mechanism | Open proposals, out of 72 | Guided feasible, out of 72 per class | Guided within 10% of optimum | Guided beat myopic |
|:--|--:|--:|--:|--:|
| Policy function approximation (PFA) | 26 (36.1%) | 4 (5.6%) | 0 | 0 |
| Cost function approximation (CFA) | 9 (12.5%) | 34 (47.2%) | 9 | 2 |
| Value function approximation (VFA) | 0 | 3 (4.2%) | 1 | 0 |
| Direct lookahead (DLA) | 0 | 27 (37.5%) | 6 | 3 |

Two AI reviewers from the same model family coded the open answers. Of 72, 33 were unclear, two were other and two disputed. None were classified as hybrid. No human validation is available. In the guided task, 13 of 16 answers within 10% repeated the stage cost printed in the prompt. A further answer added a value term that could not change the decision. [Rubric](experiments/study/generation/rubric.md) · [Guided audit](docs/guided.md)

### Transfer to new cases

The 68 feasible guided responses beat myopic ordering in 120 of 2,040 replays across 90 cases. At least one response won on just 15 cases. A selected four-period formula initially saved 1.25% on 30 production cases. On 400 fresh production cases it **increased mean cost by 2.93%** (paired 95% bootstrap interval +0.47% to +5.37%). [Profile estimates](figures/production-transfer.pdf) · [Paired costs](experiments/study/transfer/confirmation/paired.csv)

[![Production costs for 400 cases. The frozen rule costs less in 124 cases and more in 276. Pooled mean cost increases by 2.93%.](figures/production-transfer.png)](figures/production-transfer.pdf)

**Figure 3. Transfer across production profiles.** Each dot on the left compares one case with its myopic baseline. The right panel compares mean costs within each profile and across all 400 cases. Horizontal bars show paired 95% bootstrap intervals.

## Reproduce the results

Use Python 3.12 for the offline analysis. The checks run locally without a GPU, API key, model download or new inference.

```bash
python -m pip install -r requirements.txt
python -B reproduce.py
python -B -m unittest discover -s tests -v
python -B reproduce.py --full
```

The quick check verifies the original 126 files against the archived ZIP, recomputes 80 exact costs and checks the three analysis outputs. The full run also rebuilds the original simulations in a temporary directory.

### Reproduce the figures

From the repository root with Python 3.12, run

```bash
python -m pip install -r figures/requirements.txt
python -m analysis.figures
```

This command rebuilds five CSV tables from the archived records and renders all three figures in vector PDF, editable SVG and 600 dpi PNG. For the same typography, install Liberation Sans. See the [figure guide](figures/README.md) for the source files, confidence intervals and options for writing to a separate directory.

## Repository layout

| Directory | Start here |
|:--|:--|
| [policybench](policybench/) | Inventory dynamics, policy menu and exact cost evaluator |
| [examples](examples/) | [One retail case](examples/compare.py) or all 16 choice cases |
| [analysis](analysis/) | Paired choices, order divergence, formula audit and plotting code |
| [figures](figures/) | [Publication figures](figures/README.md) and [underlying data](figures/data/) |
| [experiments](experiments/) | Original [guided](experiments/guided/) and [open](experiments/study/generation/) inference, prompts, raw outputs and [transfer](experiments/study/transfer/) code |
| [tests](tests/) | Unit tests and independent path enumeration |
| [archive](archive/) | Unchanged original release and SHA-256 checksum |

**Scope.** These are synthetic, single-item problems and three fixed open-weight checkpoints. Repeated prompts and paths are dependent. The findings do not estimate performance in deployed supply chains. See [design, inference and limitations](docs/experiments.md) before reusing the data.

## Citation

**Mohammed Zizi.** *Supply chain policy benchmark for small language models*. Version 0.2.0. [GitHub repository](https://github.com/mohammedzizi1/llm-supply-chain-policy-benchmark).

Use [CITATION.cff](CITATION.cff) for citation software and include the commit you used when reporting results.

```bibtex
@software{zizi_supply_chain_policy_benchmark,
  author  = {Zizi, Mohammed},
  title   = {Supply chain policy benchmark for small language models},
  version = {0.2.0},
  url     = {https://github.com/mohammedzizi1/llm-supply-chain-policy-benchmark}
}
```

This independent research project has no affiliation with or endorsement from Professor Powell.
