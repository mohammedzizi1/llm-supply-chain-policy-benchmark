"""Descriptive checks after the first pilot. This does not change any trial scores."""
import json,csv,math,statistics,collections
from pathlib import Path
import benchmark as b
from analyze import export
import verify
verify.b=b
root=Path(__file__).resolve().parent
all_trials=[]
for run in ['primary','followup']:
 d=root/run
 if not d.exists():continue
 data=json.loads((d/'llm_outputs/raw_results.json').read_text())
 cases={c.name:c for c in b.cases()}
 with open(d/'audit/audit_rows.csv') as f:ai=list(csv.DictReader(f))
 evidence=[]
 for r,row in zip(data,ai,strict=True):
    case=cases[r['case']]
    k=r['class']
    st=dict(run=run,model=r['model'],case=case.name,family=case.family,policy=k,feasible=r['executable_feasible'],near=r['within_10pct_optimal'])
    if not r['executable_feasible']:
        err=r['error']
        if '<approximate future cost expression in post-decision stock x>' in r['raw'] or '<immediate cost surrogate expression' in r['raw'] or '<stage cost expression' in r['raw'] or '<integer expression that maps state' in r['raw']:st['diagnosis']='verbatim placeholder'
        elif err.startswith('unknown variable'):st['diagnosis']='unsupported variable'
        elif 'infeasible' in err:st['diagnosis']='infeasible choice'
        elif 'line ' in err and 'column ' in err:st['diagnosis']='JSON parse error'
        else:st['diagnosis']='other schema or expression error'
    else:
        spec,expr=b.parse(r['raw'],k)
        st['diagnosis']='feasible'
        policy=b.make_policy(case,k,spec,expr)
        if k in ['DLA','VFA']:
            reduced=b.make_policy(case,k,{**spec,'horizon':1},expr) if k=='DLA' else b.make_policy(case,k,spec,lambda e:0.)
            reduced_cost=b.evaluate(case,reduced)
            st.update(cost=r['cost'],reduced_cost=reduced_cost,changed_decisions=int(row['changes_vs_ablated']),improved=int(r['cost']<reduced_cost-1e-8),worsened=int(r['cost']>reduced_cost+1e-8))
        if k=='DLA':
            _,trail=verify.exact(case,policy)
            st['matches_stage_cost_on_visited_states']=int(all(math.isclose(expr(b.stage(case,s,q,t,case.means[t])),case.transition(s,q,t,case.means[t])[1],rel_tol=1e-10,abs_tol=1e-10) for t,S in enumerate(trail) for s in S for q in case.actions(s,t)))
        if k=='VFA':st['value_varies_by_action']=int(int(row['sensitive_states'])>0)
    evidence.append(st)
 export(d/'audit'/'additional_diagnostics.csv',evidence)
 for k in b.CLASSES:
    g=[t for t in evidence if t['policy']==k]
    print(run,k,collections.Counter(t['diagnosis'] for t in g))
    if k in ('DLA','VFA'):
        print({key:sum(bool(t.get(key)) for t in g) for key in ['changed_decisions','improved','worsened','matches_stage_cost_on_visited_states','near','value_varies_by_action']})
 all_trials.extend(evidence)
if len(all_trials)==288:
 paired=[]
 for k in b.CLASSES:
    maps=[{(r['case'],r['model']):r for r in all_trials if r['policy']==k and r['run']==phase} for phase in ('primary','followup')]
    x,y=maps
    assert x.keys()==y.keys() and len(x)==36
    for field in ('feasible','near'):
        cnt=collections.Counter((x[key][field],y[key][field]) for key in x)
        paired.append(dict(policy=k,metric=field,failed_both=cnt[0,0],original_only=cnt[1,0],plain_only=cnt[0,1],passed_both=cnt[1,1]))
 export(root/'paired_comparison.csv',paired)
