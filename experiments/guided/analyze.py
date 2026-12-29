"""Summarize the completed Colab run and run predeclared checks. Python stdlib only."""
import csv,json,statistics,math
from collections import Counter,defaultdict
from pathlib import Path
import verify,benchmark as b
verify.b=b
def export(file,rows):
    if not rows:return
    with Path(file).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for d in rows for k in d)))
        w.writeheader()
        w.writerows(rows)
def analyze():
    from format_change import plain_prompt
    prompt_fn=plain_prompt if Path.cwd().name=='followup' else b.prompt
    base=Path('llm_outputs')
    manifest=json.loads((base/'manifest.json').read_text())
    records=json.loads((base/'raw_results.json').read_text())
    models=manifest['models']
    assert {r['model'] for r in records}==set(models)
    assert not manifest['failures'] and len(records)==len(models)*48
    assert json.loads((base/'cases.json').read_text())==json.loads(json.dumps([vars(c) for c in b.cases()]))
    assert json.loads((base/'prompts.json').read_text())==[{'case':c.name,'class':k,'prompt':prompt_fn(c,k)} for c in b.cases() for k in b.CLASSES]
    verify.run(base/'raw_results.json',Path('audit'))
    with open('audit/audit_rows.csv') as f:checked=list(csv.DictReader(f))
    assert len(records)==len(checked)
    cases={c.name:c for c in b.cases()}
    basecosts={}
    for name,case in cases.items():
        a=b.make_policy(case,'CFA',{},lambda e:e['base'])
        basecosts[name]=b.evaluate(case,a)
    export('audit/myopic_baseline.csv',[dict(case=k,optimal=b.evaluate(cases[k]),myopic_cost=v,gap_pct=100*(v/b.evaluate(cases[k])-1)) for k,v in basecosts.items()])
    for r,a in zip(records,checked):
        assert all(r[k]==a[k] for k in ('model','case','class'))
        r['differs_from_shorter_horizon_or_zero_value']=int(a['changes_vs_ablated'])>0 if a.get('changes_vs_ablated') else None
        r['varied_quantities']=a.get('quantity_varies')=='True' if a.get('quantity_varies') else None
        r['score_varies_with_action']=int(a['sensitive_states'])>0 if a.get('sensitive_states') else None
        r['myopic_cost']=basecosts[r['case']]
        r['beats_myopic']=bool(r['cost'] is not None and r['cost']<r['myopic_cost']-1e-8)
    out=[]
    for model in ['All three checkpoints']+models:
        for k in b.CLASSES:
            data=[r for r in records if (model not in models or r['model']==model) and r['class']==k]
            st={'model':model,'class':k,'attempts':len(data)}
            for key in ('structural_valid','executable_feasible','within_10pct_optimal','beats_myopic','differs_from_shorter_horizon_or_zero_value','score_varies_with_action','varied_quantities'):
                if key=='differs_from_shorter_horizon_or_zero_value' and k not in ('VFA','DLA'): continue
                if key=='score_varies_with_action' and k=='PFA':continue
                n=sum(bool(r[key]) for r in data)
                st[key+'_count']=n
                st[key+'_percent']=round(n/len(data)*100,4)
            out.append(st)
    export('trial_details.csv',records)
    export('class_summary.csv',out)
    for row in out:print(row['model'],row['class'],row['attempts'], {key.replace('_count',''):v for key,v in row.items() if key.endswith('_count')})
    print('Errors:',Counter(str(r['error'])[:65] for r in records))
if __name__=='__main__':
    import os
    root=Path(__file__).resolve().parent
    for d in ('primary','followup'):
        if (root/d/'llm_outputs'/'raw_results.json').exists():
            print(d)
            os.chdir(root/d)
            analyze()
            os.chdir(root)
