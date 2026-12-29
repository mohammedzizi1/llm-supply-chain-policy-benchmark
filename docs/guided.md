# Guided policy audit

This secondary analysis covers 288 archived responses across three checkpoints, 12 inventory cases, four requested policy classes and two prompt formats. Run it from the repository root with Python 3.11 or newer. Only the standard library is required. The input can be the original ZIP or its extracted root containing `guided/`.

```sh
python -B -m analysis.guided_audit experiments > regenerated.json
python -B -m unittest -v tests.test_guided_audit
```

The script checks the raw responses and manifests against the captured Colab logs and verifies each model–case–class grid. It reads the archived feasibility flags, policy costs and action ablations. An independent integer-cent dynamic program recomputes optimal and baseline costs. The audit never runs model text or imports code from the archive.

## Outcomes

- **Near** means feasible with expected cost at most 10% above optimum, with the original tolerance of 0.0000001 percentage points. **Win** means lower cost than minimizing true one-period expected cost by more than 0.00000001 cost units. Failures count in each denominator.
- **Literal stage** means the entire feasible CFA objective or DLA stage expression equals the cost in its prompt after deleting ASCII spaces. This is a textual test. Other expressions may be algebraically equivalent. A match says nothing about the origin of the horizon, which the model also supplies for DLA.
- **VFA without x** means the value expression omits the sole action-dependent argument. The archived ablation also checks decisions with the term set to zero. **Zero action** identifies a literal PFA order of 0. Cost comparisons for these two patterns and all literal stages are independently checked against the corresponding fixed policies.
- **Changed vs ablation** counts policies with at least one action change on a reachable state after replacing the value term with zero or shortening the DLA horizon to one. The latter still uses deterministic mean demand, unlike the myopic baseline.

Thirteen of 16 near-optimal answers reproduce the prompt cost. One further answer adds an action-invariant value term. Two others meet both cost criteria. These descriptive patterns do not establish original reasoning or justify a general ranking of policy classes.

## Hand-coded controls

The original pilot supplies four positive controls, evaluated separately on the 12 cases. PFA orders up to the sum of mean and high demand, accounting for current stock, arrivals and capacity. CFA is the myopic baseline. VFA adds the remaining period count times the holding or shortage cost of post-decision stock relative to the current demand mean. DLA uses the true cost and a rolling three-period horizon with mean demand. All face the full stochastic demand tree during evaluation. Control results are excluded from the model counts.
