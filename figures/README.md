# Figures and source data

These three figures use the [archived experiment records](../experiments/). Every figure has an embedded-font PDF, editable SVG and 600 dpi PNG. The PDFs are sized for a 164 mm text width. The plotting and data preparation code runs locally without inference.

## Rebuild from the experiment records

Run the following commands at the repository root with Python 3.12.

```bash
python -m pip install -r figures/requirements.txt
python -m analysis.figures
```

The [data preparation code](../analysis/figure_data.py) rebuilds five tables in [data](data/). The [plotting code](../analysis/figures.py) writes all nine images to this directory. The original records in `experiments/` stay unchanged.

To save a new rendering outside the tracked files, use `python -m analysis.figures --output build/figures`. To redraw from the five supplied tables without recomputing them, use `python -m analysis.figures --from-csv --output build/preview`. To rebuild only the five CSVs, use `python -m analysis.figure_data`.

Install Liberation Sans for the original typography. The renderer can use Arial or DejaVu Sans when Liberation Sans is unavailable. Font and software differences can change text widths or file bytes. The [figure tests](../tests/test_figures.py) check the data numerically and verify the output formats.

## 1. Policy transitions and matched cost changes

[PDF](label-effects.pdf) · [SVG](label-effects.svg) · [PNG](label-effects.png) · [192 matched choices](data/choices.csv)

![Transition matrix for 192 policy selections and a heat map of the corresponding cost changes.](label-effects.png)

Rows of the transition matrix use the original labels, and columns use reversed labels. The heat map groups cases by the cheapest rule. The row numbers within a model are rotations 1 to 4, corresponding to 0 to 3 in the [paired records](../experiments/study/generation/label_pairs.csv). For example, case 34 identifies `new-0034`. The color scale measures 100 times the change in expected cost divided by the cheapest menu cost for that case.

## 2. Order disagreement and regret

[PDF](orders-and-regret.pdf) · [SVG](orders-and-regret.svg) · [PNG](orders-and-regret.png) · [Order probabilities](data/orders.csv) · [Regret contrasts](data/regret.csv)

![Cumulative probability of a different order and mean regret relative to uniform choice.](orders-and-regret.png)

The [order calculation](../analysis/operations.py) compares both policies under common demand histories. Shading gives pointwise 95% percentile intervals for the pooled probability of at least one different order. The right panel shows [regret relative to uniform choice](../analysis/paired_diagnostics.py) in percentage points. Both calculations resample whole cases within winning-rule strata, keeping models and rotations together. Each uses 20,000 draws with seed 47119 for order disagreement and 101701 for regret.

## 3. Transfer across production profiles

[PDF](production-transfer.pdf) · [SVG](production-transfer.svg) · [PNG](production-transfer.png) · [Individual costs](data/production.csv) · [Profile estimates](data/estimates.csv)

![Changes in cost on 400 production cases with intervals for four profiles and the pooled estimate.](production-transfer.png)

The left panel plots the relative change in each case. Vertical offsets separate overlapping points. The right panel uses the relative change in mean costs, calculated as 100 times the ratio of the frozen mean to the myopic mean minus 100. The bootstrap samples 100 case pairs within each profile for 20,000 draws with seed 876501. The code recomputes intervals from the [paired costs](../experiments/study/transfer/confirmation/paired.csv) and checks them against the [original estimates](../experiments/study/transfer/confirmation/summary.csv).
