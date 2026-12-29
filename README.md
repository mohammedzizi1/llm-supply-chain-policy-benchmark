# Supply chain policy benchmark

[Quick start](#quick-start) · [Experiment guide](docs/experiments.md) · [Python evaluator](policybench/inventory.py) · [Raw predictions](experiments/study/generation/) · [Tests](tests/) · [Reproduction](#reproduce-the-results)

How often does changing the letters beside four inventory rules change the order a language model would place?

Three small instruction models chose the cheapest rule **46 times out of 192** under each labeling. Only 13 pairs were correct under both. In total, reversing A–D to D–A changed the selected rule in **129 pairs** and the first order in **76 pairs**. The benchmark follows each choice through six periods of uncertain demand.

![For Qwen2.5 0.5B, Qwen2.5 1.5B and SmolLM2 1.7B, 56, 17 and 56 of 64 policies changed. Corresponding first-order switches were 32, 10 and 34.](figures/label-effects.png)

*Each bar compares one prompt with its relabeled copy. Orange marks a higher expected cost and green a lower one. Changes are in percentage points of regret relative to the cheapest available rule. The 64 choices per model reuse 16 cases under four option rotations.* [Figure code](analysis/figures.py) · [Vector figure](figures/label-effects.pdf) · [Paired records](experiments/study/generation/label_pairs.csv)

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

## Reproduce the results

Use Python 3.12 for the offline analysis. The checks run locally without a GPU, API key, model download or new inference.

```bash
python -m pip install -r requirements.txt
python -B reproduce.py
python -B -m unittest discover -s tests -v
python -B reproduce.py --full
```

The quick check verifies the original 126 files against the archived ZIP, recomputes 80 exact costs and checks the three analysis outputs. The full run also rebuilds the original simulations in a temporary directory. To regenerate the figures, install Matplotlib 3.10.8 and run `python -m analysis.figures`.

| Directory | Start here |
|:--|:--|
| [policybench](policybench/) | Inventory dynamics, policy menu and exact cost evaluator |
| [examples](examples/) | [One retail case](examples/compare.py) or all 16 choice cases |
| [analysis](analysis/) | Paired choices, order divergence, formula audit and plotting code |
| [experiments](experiments/) | Original [guided](experiments/guided/) and [open](experiments/study/generation/) inference, prompts, raw outputs and [transfer](experiments/study/transfer/) code |
| [tests](tests/) | Unit tests and independent path enumeration |
| [archive](archive/) | Unchanged original release and SHA-256 checksum |

**Scope.** These are synthetic, single-item problems and three fixed open-weight checkpoints. Repeated prompts and paths are dependent. The findings do not estimate performance in deployed supply chains. See [design, inference and limitations](docs/experiments.md) before reusing the data.

For attribution, use [CITATION.cff](CITATION.cff) and record the Git commit. This independent research project has no affiliation with or endorsement from Professor Powell.
