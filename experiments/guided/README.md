# Can small language models generate supply chain policies?

**Google Colab pilot · 28 December 2026 · 3 models · 12 synthetic cases · 2 prompt formats**

Use the raw results and CSV summaries to inspect responses offline.

## What the evidence shows

When given an explicit policy class and access to a programmed optimizer, the models sometimes supplied useful formulas. The strongest evidence came from direct lookahead. In 17 of 27 feasible trials, planning beyond the current period changed at least one decision and lowered expected cost relative to a one-period version of the same formula. Only 3 beat the more demanding baseline that minimizes the true expected cost for one period. No generated value function changed a decision. The small sample and the difference between prompt formats make a general ranking unreliable.

Each entry below uses **36 attempts** per class and format, including failures. The columns measure separate outcomes for the same responses. Read them as success rates conditional on the requested class. They do not describe how often models spontaneously choose each class.

| Requested policy class | Template feasible | Plain feasible | Template within 10% | Plain within 10% |
|---|---:|---:|---:|---:|
| Policy function approximation (PFA) | 0 (0%) | 4 (11.1%) | 0 (0%) | 0 (0%) |
| Cost function approximation (CFA) | 13 (36.1%) | 21 (58.3%) | 0 (0%) | 9 (25.0%) |
| Value function approximation (VFA) | 0 (0%) | 3 (8.3%) | 0 (0%) | 1 (2.8%) |
| Direct lookahead (DLA) | 27 (75.0%) | 0 (0%) | 6 (16.7%) | 0 (0%) |
| **All classes, 144 attempts per format** | **40 (27.8%)** | **28 (19.4%)** | **6 (4.2%)** | **10 (6.9%)** |

**Feasible** means that the response passed the strict JSON and mathematical expression checks, and chose feasible integer quantities in every state reachable under its policy. **Within 10%** means that the policy was feasible and its expected six-period cost was at most 1.10 times the exact optimum. This pilot cutoff was set in the original scorer. It is a research choice, with no claim of commercial acceptability. Failed attempts remain in the denominator and have no assigned cost.

## How much did the generated expression contribute?

- **PFA.** The model supplies a quantity directly. All four feasible outputs ordered zero in every state. No feasible output demonstrated an adaptive direct rule.
- **CFA.** The model supplies an objective. The evaluator averages over the three possible current demands and searches feasible quantities. The follow-up produced nine near-optimal results, eight from SmolLM2. Only two follow-up CFA attempts strictly beat the one-period baseline. These two counts need not overlap completely.
- **VFA.** The evaluator adds the generated continuation value to the true expected current cost and minimizes over quantities. The three feasible formulas depended on starting inventory and costs, ignoring the post-decision stock that varies with the choice. Replacing the value term with zero changed no decision. The one near-optimal score therefore credits the supplied baseline.
- **DLA.** The model supplies a stage score and a horizon of two to four periods. The evaluator plans using demand means and repeats the search each period. In 12 of 27 feasible trials the expression matched the specified true stage cost on every tested action at visited states. All 36 follow-up DLA answers failed the strict format or expression requirements. This is a failure to deliver a runnable answer under those instructions. It does not establish an inability to plan.

**Worked example.** For production_backlog-1, the primary Qwen2.5-1.5B DLA answer used four periods and an imperfect stage score. Actual expected cost was 66.075, compared with 72.874 for the one-period baseline and 64.760 for the exact optimum. The gap to optimum was 2.03%. The benchmark always evaluates actual costs with the specified system dynamics, even when the policy uses a different score internally.

**Baseline.** A hand-coded policy minimizing the true expected immediate cost reached the 10% threshold in 8 of the 12 unique cases (66.7%). Those were all four retail and all four packaging cases. The baseline missed the threshold on all four production cases. The three template DLA and two plain CFA wins over this baseline all occurred in production. These five wins span three distinct cases.

## Experimental design and scope

1. A free Google Colab Tesla T4 ran Qwen/Qwen2.5-0.5B-Instruct, Qwen/Qwen2.5-1.5B-Instruct and HuggingFaceTB/SmolLM2-1.7B-Instruct. Each model received one zero-shot prompt per case, class and format. Inference used greedy decoding, 160 new tokens maximum, seed 9214 and batches of eight. No fine-tuning, answer repair or retries entered the scores.
2. Each case has one item, six periods and three equiprobable demand outcomes per period. Four cases lose unmet retail sales, four carry production backlogs, and four include scheduled packaging returns with lost unmet demand. The last family treats returns as known arrivals. Storage, capacity, ordering costs, fixed charges, holding costs and shortage penalties are explicit. There is no terminal cost. The data are synthetic, with no field validation.
3. The primary prompt includes a JSON template with placeholders. In 23 of 36 original VFA trials the model reproduced a placeholder. This motivated an exploratory matched follow-up. It replaced only the formatting directions with prose describing required JSON fields. Both runs required the same strict JSON and mathematical language. All other task text, model checkpoints by name, decoding settings and scoring rules were held fixed. Follow-up results are exploratory. Observations reuse cases and related models. The per-model Wilson intervals in the automatically generated summary files are descriptive only. No population inference is claimed.
4. A finite-horizon dynamic program computes the optimum over the complete demand tree. The audit uses a separate integer-cent backward induction routine to check the optimum and the costs of feasible policies. It reuses the policy interpreter. Diagnostics compare full policies to reduced versions on visited states. The diagnostic tests were added after the primary run.
5. The tests explicitly assigned a policy class. They measure guided formula generation with different levels of built-in support. They cannot settle whether four classes cover all possible decisions, how an LLM internally reasons, or whether it would choose or compare classes unaided. A useful next test would withhold the class names and solver, score blind classifications including hybrids and abstentions, and evaluate selected policies on held-out cases.

## Files and verification

- `primary/` and `followup/` each contain `class_summary.csv` by model and class, `trial_details.csv` with all 144 trials, and `audit/` with the independent cost checks, diagnostics and baseline. `paired_comparison.csv` links outcomes for matching model–case pairs.
- Each `colab_cell_output.txt` is captured text from the executed notebook output. `llm_outputs/raw_results.json` and `manifest.json` were extracted from those printed records. Cases, prompt files and summaries were regenerated from the same code. These files preserve the model responses without manual corrections.
- `Powell_Colab_Pilot.ipynb` is a replay copy assembled from the original input notebook and the three additional Colab cells, with outputs cleared. Run the cells in sequence in a fresh notebook runtime for new inference. The archive generated halfway through covers the primary run only. The later cells create the follow-up outputs in plain_outputs. The separate hand-coded positive controls are excluded from all model counts.
- Model revisions were null in the runtime manifests. `model_cache_revisions.json` records the one cached revision observed per model before the follow-up. The original code loads models by name. For a closer reproduction, supply the corresponding cache revision to both from_pretrained calls, and match the runtime versions in the manifests. Different software or hardware may affect decoding.

From this extracted folder, verify all saved answers and regenerate the analysis with Python 3.11 or 3.12. No GPU, network access or extra packages are needed for the audit.

```sh
python -B analyze.py
python -B diagnostics.py
```

The scripts check both 144-row grids, rescore raw strings, compare exact costs, and refresh analysis CSV files. Run on a copy to preserve the original archive unchanged.
