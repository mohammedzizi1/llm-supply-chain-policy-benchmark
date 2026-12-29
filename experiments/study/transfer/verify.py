"""Audit a run of the guided Powell pilot. No external libraries or ML services.

Example from project directory:
python verify.py llm_outputs/raw_results.json --benchmark . --output audit_results
Use --partial for deliberately incomplete runs. Only checks models present.
"""
import argparse
import csv
from fractions import Fraction
import json
from math import isclose
from pathlib import Path
import sys


def exact(case, policy=None):
    """Enumerate states forward, then use integer-cent backward induction.
    If a policy is supplied, visit only states reachable with its actions.
    The underlying process is rebuilt directly from case fields.
    """
    unit, fixed, holding, penalty = [round(x*100) for x in (case.c, case.k, case.h, case.p)]
    table = []
    states = {case.s0}
    for t, mean in enumerate(case.means):
        after = set()
        current = {}
        for s in sorted(states):
            max_order = min(case.cap[t], case.storage - case.inbound[t] - s)
            assert max_order >= 0, (s,t,max_order)
            choices = range(max_order + 1) if policy is None else [policy(s, t)]
            by_order = {}
            for q in choices:
                assert q in range(max_order + 1), (case.name, s,t,q)
                branches = []
                for shock in (-case.spread, 0, case.spread):
                    net = s + q + case.inbound[t] - max(0, mean + shock)
                    cost = (unit*q + fixed*int(q > 0) + holding*max(0,net)
                            + penalty*max(0,-net))
                    n = net if case.mode == 'backlog' else max(0,net)
                    after.add(n)
                    branches.append((n, cost))
                by_order[q] = branches
            current[s] = by_order
        table.append(current)
        states = after
    values = {s: 0 for s in states}
    for i, current in enumerate(reversed(table)):
        values = {s: min(sum(cost * (3**i) + values[n] for n,cost in events)
                         for events in choices.values()) for s,choices in current.items()}
    return Fraction(values[case.s0], 100*(3**len(table))), table


def diagnostics(case, kind, spec, expression, trail):
    """Post hoc diagnostics of action sensitivity on visited states. 
    A negative result need not imply a mathematical error in the policy.
    """
    stats = {'reachable_states':0, 'quantity_varies':False, 'sensitive_states':0,
             'changes_vs_ablated':None}
    decisions = set()
    if kind == 'DLA':
        simple = b.make_policy(case,kind,{**spec,'horizon':1},expression)
        stats['changes_vs_ablated'] = 0
    if kind == 'VFA':
        simple = b.make_policy(case,kind,spec,lambda e:0.)
        stats['changes_vs_ablated'] = 0
    for t,level in enumerate(trail):
        for s,choices in level.items():
            stats['reachable_states']+=1
            chosen, = choices.keys()
            decisions.add(chosen)
            all_q=case.actions(s,t)
            if kind == 'PFA':
                continue
            if kind == 'VFA':
                if t==case.T-1:continue
                scores=[expression(dict(b.state(case,s,t),x=s+q+case.inbound[t])) for q in all_q]
            if kind == 'CFA':
                scores=[b.expected(case,s,q,t,expression) for q in all_q]
            if kind == 'DLA':
                scores=[expression(b.stage(case,s,q,t,case.means[t])) for q in all_q]
            if not isclose(max(scores),min(scores),abs_tol=1e-9,rel_tol=1e-12):
                stats['sensitive_states']+=1
            if stats['changes_vs_ablated'] is not None and simple(s,t) != chosen:
                stats['changes_vs_ablated']+=1
    if kind=='PFA':stats['sensitive_states']=None
    stats['quantity_varies']=len(decisions)>1
    return stats


def run(raw, dest, partial=False):
    cases={c.name:c for c in b.cases()}
    oracle={key:exact(c)[0] for key,c in cases.items()}
    for key,c in cases.items():
        assert isclose(float(oracle[key]),b.evaluate(c),abs_tol=1e-9,rel_tol=0)
    records=json.loads(raw.read_text())
    assert records,'No rows found'
    models = sorted({r['model'] for r in records})
    combos = {(model,case,kind) for model in models for case in cases for kind in b.CLASSES}
    seen=set()
    checked=[]
    for record in records:
        key=record['case']
        kind=record['class']
        triple=(record['model'],key,kind)
        assert triple in combos and triple not in seen, triple
        seen.add(triple)
        ca=cases[key];ref=oracle[key]
        rerun=b.score(ca,kind,record['raw'],float(ref))
        for flag in ('structural_valid','executable_feasible','within_10pct_optimal'):
            assert record[flag]==rerun[flag], (triple,flag)
        assert isclose(float(ref),record['optimal'],rel_tol=0,abs_tol=1e-8)
        extra={}
        if rerun['executable_feasible']:
            spec,expr=b.parse(record['raw'],kind)
            policy=b.make_policy(ca,kind,spec,expr)
            actual,trail=exact(ca,policy)
            assert isclose(float(actual),record['cost'],rel_tol=0,abs_tol=1e-8)
            gap = (actual-ref)*100/ref
            assert gap>=0 and int(gap<=10)==record['within_10pct_optimal']
            assert isclose(float(gap),record['gap_pct'],rel_tol=0,abs_tol=1e-8)
            extra=diagnostics(ca,kind,spec,expr,trail)
        checked.append({'model':record['model'],'case':key,'class':kind,
                        'structural':rerun['structural_valid'],'executable':rerun['executable_feasible'],
                        'within_10pct':rerun['within_10pct_optimal'],'gap_pct':rerun['gap_pct'],
                        'optimum_exact':str(ref),**extra})
    if not partial: assert seen==combos, ('Missing outputs',sorted(combos-seen))
    dest.mkdir(exist_ok=True,parents=True)
    fields=list(dict.fromkeys(k for row in checked for k in row))
    with (dest/'audit_rows.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(checked)
    report={'models_present':models,'unique_triples':len(seen),'missing':sorted(combos-seen),
            'max_abs_difference_optimum':max(abs(float(oracle[k])-b.evaluate(c)) for k,c in cases.items()),
            'notes':['Optimum and cost checked by independent integer-cent backward induction.',
            'Scoring flags recomputed from raw strings with original evaluator.',
            'For PFA, quantity_varies indicates distinct chosen actions across visited states.',
            'For CFA, VFA, DLA, sensitive_states count states with nonconstant immediate surrogate, future value, or stage score across feasible quantities, respectively. DLA may still depend on future states when the immediate score does not.',
            'changes_vs_ablated counts visited states where the chosen action differs from the same policy with VFA value=0 or DLA horizon=1, respectively. A zero here does not prove invalidity.',
            'This checks all scenarios for the models present. Check the run manifest for entirely missing models.']}
    (dest/'audit_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('raw',type=Path)
    p.add_argument('--benchmark',type=Path,default=Path('.'))
    p.add_argument('--output',type=Path,default=Path('audit_results'))
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    sys.path.insert(0,str(args.benchmark.resolve()))
    import benchmark as b
    run(args.raw,args.output,args.partial)
