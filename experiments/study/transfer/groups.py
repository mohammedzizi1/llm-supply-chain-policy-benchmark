"""Run after replay.py. Aggregate checks at the case and decision-rule levels."""
import csv,json,statistics
from pathlib import Path
from replay import BASE, export, close, stats, FAMILIES
def load(name):
    with (BASE/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
trials=load('replays.csv')
for r in trials:
    for k in ['feasible','near','win','tie','loss','failure','myopic_near','source_win']:r[k]=int(r[k])
    for k in ['gap_pct','myopic_gap_pct','cost_change_pct_vs_myopic','cost','myopic_cost']:r[k]=float(r[k]) if r[k] else None
baselines=load('myopic.csv')
family_report=[]
for fam in [*FAMILIES,'All']:
    x=[r for r in baselines if fam=='All' or r['family']==fam]
    family_report.append(dict(family=fam,unique_cases=len(x),near_n=sum(int(r['myopic_near']) for r in x),near_pct=round(100*statistics.mean(int(r['myopic_near']) for r in x),6),mean_gap_pct=round(statistics.mean(float(r['myopic_gap_pct']) for r in x),6)))
export('myopic_summary.csv',family_report)
w=[r for r in trials if r['source_win']]
by_id={k:{r['holdout_case']:r for r in w if r['id']==k} for k in set(t['id'] for t in w)}
assert set(by_id)=={'P032','P068','P080','F066','F074'}
spec={r['id']:r for r in json.loads((BASE/'frozen.json').read_text())}
assert spec['P068']['raw']==spec['P080']['raw']
for c in json.loads((BASE/'holdout.json').read_text())['cases']:
    if c['family']=='production_backlog':
        assert all(-c['c']-c['k']+a*c['h']<0 for a in (0.4,0.8))
for l,r in [('P068','P080'),('F066','F074')]:
    assert by_id[l].keys()==by_id[r].keys()
    assert all(close(row['cost'],by_id[r][name]['cost']) for name,row in by_id[l].items())
report=[]
for title,ids in [('DLA starting-stock stage score',['P032']),('DLA end-stock stage score',['P068','P080']),('CFA always at capacity',['F066','F074'])]:
    s=list(by_id[ids[0]].values())
    report.append(dict(behavior=title,original_answer_ids=' '.join(ids),original_win_count=len(ids),**stats(s),
                       n_cases_paired=len(s),mean_cost=round(statistics.mean(t['cost'] for t in s),6),
                       mean_myopic_cost=round(statistics.mean(t['myopic_cost'] for t in s),6),
                       ratio_of_mean_costs_pct_change=round(100*(sum(t['cost'] for t in s)/sum(t['myopic_cost'] for t in s)-1),6)))
export('three_behaviors.csv',report)
print('UNIQUE BASELINE',family_report)
print('BY WINNING FORMULA',report)
