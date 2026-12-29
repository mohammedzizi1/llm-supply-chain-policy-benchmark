# Supply chain policy experiments · 29 December 2026

Open **Policy_Choice_Results.html** in a browser for the main results and all 72 longer model answers, with the exact prompts and both AI reviews. All figures are based on actual inference or explicitly identified simulations. The data are synthetic. The results apply to these small models, prompt formats and scenarios.

[Reproduce in Colab or Jupyter using the included notebook](Policy_Choice_Colab.ipynb)

## Main finding

With no policy classes specified, two blinded AI reviews agreed on 26 direct rules (36.1%) and nine current-cost approaches (12.5%) out of 72 proposals. Neither found a value function approximation or a direct lookahead proposal. Both labeled 33 responses unclear and two other. They disagreed on two. The class judgments describe proposed mechanisms. For instance, R10, R15 and R42 compare current costs but retain the largest cost. This identifies a search mechanism with a material direction error. The two “other” answers contained flawed or incomplete optimization proposals and cannot establish a new policy class.

Across the 63 proposals that finished before the longer cap, 25 were labeled PFA, nine CFA, 25 unclear, two other and two disputed. The two AI reviewers agreed on 70 of 72 labels overall, with Cohen's kappa 0.956. Shared AI biases may inflate agreement.

The forced-choice test found 46 correct choices in 192 attempts without costs (24.0%). Adding exact expected costs gave 49/192 (25.5%). The numbers-only comparison gave 59/192 (30.7%). All three involve the same 16 carefully balanced problems. Uniform choice has expected accuracy 25%. When only the letters were reversed, 129/192 answers changed policy even though total accuracy stayed the same. The smallest checkpoint chose A 64/64 times before reversal and 56/64 after. Averaging scores across rotations gave the cheapest policy 10/48 total credit with costs hidden, with equal sharing for tied maxima. The models did not reliably compare policies on these tasks.

These simulations do not establish whether every possible decision falls within the four classes. The formal taxonomy, a model's ability to propose methods and its ability to select effective policies are separate questions. The universal claim has no percentage estimate from this design.

## What was run

| Stage | Count | Meaning |
|---|---:|---|
| Original open prompts | 72 | Three models × 12 original cases × two formats without class names |
| Longer matched repeats | 72 | Same prompts with 768 tokens instead of 256, after 54 cutoffs |
| Policy and numeric comparisons | 576 | Three models × 16 new cases × four rotations × three conditions |
| Reversed-label comparison | 192 | Same 192 descriptions-only tasks with D to A in place of A to D |
| **New model evaluations** | **912** | **144 generated texts and 768 single-step letter rankings** |
| Frozen formula transfer | 2,040 | 68 previously feasible answers × 30 new cases per family, on 90 distinct cases |
| Production confirmation | 400 cases | One frozen formula and three references on 400 additional cases |

The model evaluations ran on a free Google Colab Tesla T4. Simulations and checks ran locally. There was no paid inference or model training. The two AI reviews are separate from the three tested checkpoints. Cases recur across prompts, rotations and formulas. There are 518 distinct case configurations across the 12 original, 16 selection, 90 transfer and 400 confirmation cases.

## Reproduction and audit

- **Policy_Choice_Colab.ipynb** is a clean replay notebook. The raw Colab output text is retained in this repository. Raw Colab output text is also preserved in the generation folder.
- **generation/README.md** describes the choice task, the screening and balancing criteria, original and extended generations, the label intervention, scoring and local verification commands. The comparison and class tables are in comparison.csv, label_comparison.csv, by_best_rule.csv and classification.csv. The mechanism review data are in coded_proposals.csv. The reviewers received only the shuffled text and coding instructions.
- **transfer/README.md** explains the 90-case transfer simulation. All 68 previously feasible generated answers remained feasible but beat the one-period policy in just 120/2,040 paired replays. The four requested classes received different amounts of optimizer support in that earlier experiment.
- **transfer/confirmation/README.md** describes the independent 400-case check that followed an apparent 1.25% saving on 30 production cases. The repeated formula increased mean cost by 2.93% in the larger sample.
- **pilot_source/** contains the two original raw output files used to identify the 68 eligible responses. Run the optional source rebuild with `python -B replay.py --source ../pilot_source` from the transfer directory.
- **validate.py** checks original-to-frozen identity, row counts, case uniqueness, core percentages and the report's raw text coverage. **report.py** regenerates the offline report. The captured model outputs are data only. No model-generated program is executed.

## Framework

Warren B. Powell, [The Next Generation of Optimization: A Unified Framework for Dynamic Resource Allocation Problems](https://collaborate.princeton.edu/en/publications/the-next-generation-of-optimization-a-unified-framework-for-dynam/) (2019). See also [Powell's overview of computational stochastic optimization](https://warrenpowell.org/computational-stochastic-optimization/). The operational labels used here are documented in generation/rubric.md. These benchmark choices and thresholds are specific to the experiment.
