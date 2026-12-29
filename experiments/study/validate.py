from pathlib import Path
import csv,json,html,math
b=Path(__file__).resolve().parent
def get(p):return json.loads((b/p).read_text(encoding='utf8'))
def rows(f):
    with (b/f).open(encoding='utf8') as stream:return list(csv.DictReader(stream))
source={p:get('pilot_source/'+p+'/llm_outputs/raw_results.json') for p in ('primary','followup')}
frozen=get('transfer/frozen.json')
assert len(frozen)==sum(r['executable_feasible'] for a in source.values() for r in a)==68
assert len(set(x['id'] for x in frozen))==68
for r in frozen:
    x=source[r['phase']][int(r['source_row'])-1]
    assert x['model']==r['model'] and x['raw']==r['raw'] and x['case']==r['source_case'] and x['class']==r['kind'] and x['executable_feasible']==1
d=get('generation/open_cases.json')+[r['case'] for r in get('generation/selection_costs.json').values()]+get('transfer/holdout.json')['cases']+get('transfer/confirmation/cases.json')
assert len(set(tuple(r[k] if type(r[k])!=list else tuple(r[k]) for k in d[0] if k!='name') for r in d))==len(d)==518
assert len(rows('transfer/replays.csv'))==2040 and len(rows('transfer/confirmation/paired.csv'))==400
proposals=rows('generation/coded_proposals.csv')
assert len(proposals)==72 and sum(x['prefix_match']=='True' for x in proposals)==72
assert [sum(r['label']==k for r in proposals) for k in ('PFA','CFA','VFA','DLA','HYBRID','OTHER','UNCLEAR','DISAGREE')]==[26,9,0,0,0,2,33,2]
choices=rows('generation/choices.csv')
assert len(choices)==576
assert [sum(int(x['correct']) for x in choices if x['arm']==a) for a in ('hidden','shown','numbers')]==[46,49,59]
labels=rows('generation/label_pairs.csv')
assert len(labels)==192 and sum(int(x['same_policy']) for x in labels)==63
assert sum(int(x['correct_2']) for x in labels)==46
assert len(get('Policy_Choice_Colab.ipynb')['cells'])==10
report=(b/'Policy_Choice_Results.html').read_text()
assert report.count('<details>')==report.count('</details>')==72
assert all(html.escape(x['text']) in report for x in proposals)
assert all(html.escape(get('generation/prompts.json')[int(x['prompt_id'])]['prompt']) in report for x in proposals)
print('Verified model records, all 518 cases, pilot lineage, summary counts and report coverage.')
