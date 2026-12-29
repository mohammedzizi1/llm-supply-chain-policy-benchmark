![Generating and comparing decision policies with language models — Mohammed Zizi, research in progress](research-cover.jpg)

# Generating and comparing decision policies with language models

**An exploratory supply chain benchmark informed by Warren B. Powell’s four-class policy taxonomy**

Mohammed Zizi · Research in progress · December 2026

## Research question

Can instruction-tuned language models propose distinct decision policy mechanisms without explicit guidance and identify the most effective candidate policy for a sequential decision problem?

This independent preliminary study uses small open-weight models, synthetic supply chain problems and exact stochastic cost evaluation. It is shared for scientific discussion.

## Main findings

### 1. Spontaneously proposed policy mechanisms

Three checkpoints received 12 scenarios in two formats without policy class names. Two blinded AI reviewers agreed on 70 of 72 classifications (97.2% agreement). The denominator includes all longer responses.

| Mechanism | Count | Frequency |
|---|---:|---:|
| Policy function approximation (PFA) | 26 | 36.1% |
| Cost function approximation (CFA) | 9 | 12.5% |
| Value function approximation (VFA) | 0 | 0.0% |
| Direct lookahead (DLA) | 0 | 0.0% |
| Hybrid | 0 | 0.0% |
| Other, unclear or disputed | 37 | 51.4% |
| **Total** | **72** | **100.0%** |

These classifications describe proposed mechanisms. They do not establish feasibility or economic effectiveness. In the guided pilot, models sometimes supplied executable CFA and DLA formulas to programmed optimizers. None of the generated VFA terms changed a decision.

### 2. Policy comparison

The choice task used 16 fresh scenarios, balanced winners across the four supplied policies, four rotations of the options and three information conditions. Costs were calculated before inference. Uniform random choice has an expected accuracy of 25%.

| Information available | Correct choices | Accuracy |
|---|---:|---:|
| Policy descriptions | 46 / 192 | 24.0% |
| Descriptions and exact expected costs | 49 / 192 | 25.5% |
| Numerical costs alone | 59 / 192 | 30.7% |

Reversing only the answer labels changed the selected policy in 129 of 192 matched comparisons (67.2%). None of the 48 model–case combinations stayed on the same policy across all four original orderings. The trials share cases and are dependent measurements.

### 3. Transfer of generated formulas

Each of the 68 feasible answers from the original pilot was replayed unchanged on 30 fresh cases of its original family. These 2,040 policy–case pairs use 90 unique new scenarios.

| Requested class | Replays | Beat one-period baseline |
|---|---:|---:|
| PFA | 120 | 0 (0.0%) |
| CFA | 1,020 | 23 (2.3%) |
| VFA | 90 | 0 (0.0%) |
| DLA | 810 | 97 (12.0%) |
| **All** | **2,040** | **120 (5.9%)** |

A frozen Qwen lookahead formula initially reduced mean cost by 1.25% over 30 production cases. In a further 400-case test it increased mean cost by **2.93%** relative to the one-period baseline. The 95% stratified paired bootstrap interval was 0.47% to 5.37% higher cost. Performance varied by demand and cost profile.

## Interpretation

The results are consistent with Powell’s observation that generating policies and reliably comparing them are distinct capabilities. Some guided LLM formulas contribute to CFA and DLA implementations when their optimization routines are supplied. Unguided generation rarely yielded identifiable mechanisms beyond direct rules and current-cost comparisons. Descriptions-only selection accuracy was close to random choice.

These experiments cannot settle the universal coverage claim of the four policy classes. The two proposals classified as “other” contain incomplete or flawed optimization methods and cannot establish a counterexample to the taxonomy. The results also do not establish a limitation shared by all LLMs.

## Experiment scope

- **Models:** Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct. No fine-tuning.
- **Problems:** Retail inventory with lost sales, production with backlog, returnable packaging. All single-item, six-period synthetic cases.
- **Compute:** Free Colab Tesla T4 for inference, CPU for exact evaluation and replay.
- **Counts:** 288 guided generations and 912 later evaluations (144 open generations and 768 single-step rankings), plus 2,040 policy–case replays and the separate 400-case confirmation. Across all stages, there are 518 distinct scenario configurations. Repeated evaluations are dependent.
- **Benchmarks:** Exact finite-horizon dynamic programming and a conventional policy minimizing expected immediate cost. The guided CFA, VFA and DLA experiments supply optimization routines.

## Reproduction and evidence

Optional [result-figure plotting script](plot_cover.py). It uses [classification.csv](classification.csv) and [comparison.csv](comparison.csv).

**[Download the complete reproducibility archive (ZIP)](llm-supply-chain-policy-benchmark.zip)** — contains all 126 original research and analysis files, with their directory structure preserved: scripts, notebooks, scenario definitions, prompts, raw outputs, both reviews, transfer simulations, confirmation data and detailed reports.

The archive is the complete project. The following files are also available directly in this repository for convenient inspection.

| File | Contents |
|---|---|
| [Policy_Choice_Results.html](Policy_Choice_Results.html) | Full offline research report. Download and open locally. |
| [coded_proposals.csv](coded_proposals.csv) | Open proposals and both review judgments |
| [classification.csv](classification.csv) | Class frequencies and feasibility |
| [comparison.csv](comparison.csv) | Policy selection accuracy |
| [label_comparison.csv](label_comparison.csv) | Choice sensitivity to label reversal |
| [transfer_replays.csv](transfer_replays.csv) | All 2,040 frozen-policy replay observations |
| [confirmation_summary.csv](confirmation_summary.csv) | Further 400-case confirmation costs and intervals |
| [guided_primary_raw_results.json](guided_primary_raw_results.json) and [guided_followup_raw_results.json](guided_followup_raw_results.json) | Original guided inference outputs |
| [Powell_Colab_Pilot.ipynb](Powell_Colab_Pilot.ipynb) and [Policy_Choice_Colab.ipynb](Policy_Choice_Colab.ipynb) | Inference notebooks (also in the archive) |
| [SHA256SUMS.txt](SHA256SUMS.txt) | Archive integrity checksum |

### Verify the saved numerical analysis

Download and extract the complete archive. From its extracted root, with Python 3.12 and NumPy 2.3.5:

```bash
python -m pip install -r requirements.txt
python -B reproduce.py
```

This command checks the saved inference outputs, reproduces the reported analysis and reruns the policy simulations without new inference. The two AI reviewers' original classifications are held fixed. Model-generated text is treated as data. The full reproduction was rerun successfully on December 29, 2026.

## Limitations

The findings depend on small checkpoints, synthetic single-item scenarios, narrow expression schemas, one representative policy per class in the choice menu and specific prompts. AI reviewers can share biases. Bootstrap intervals describe variation under the simulator and selected case mix. No claim of universal statistical significance, general LLM incapacity or real-world effectiveness is made.

## Framework reference

Warren B. Powell (2019), [The Next Generation of Optimization: A Unified Framework for Dynamic Resource Allocation Problems](https://collaborate.princeton.edu/en/publications/the-next-generation-of-optimization-a-unified-framework-for-dynam/). See also [Computational Stochastic Optimization](https://warrenpowell.org/computational-stochastic-optimization/).

The work is independent and does not imply Professor Powell's collaboration or endorsement.
