"""Read the frozen Colab responses. Requires Python >= 3.11, no extra packages."""
import csv,itertools,json,hashlib,statistics,random,sys
from collections import Counter
from pathlib import Path
base=Path(__file__).resolve().parent
def read(n):return json.loads((base/n).read_text())
def fingerprint(data):return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=True).encode()).hexdigest()
def export(file,rows):
    with (base/file).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def analyze():
    tasks=read('prompts.json')
    rev=read('model_cache_revisions.json')
    K=['PFA','CFA','VFA','DLA']
    cases=read('selection_costs.json')
    assert Counter(c['best'] for c in cases.values())=={k:4 for k in K}
    assert all(len({round(k,4) for k in c['costs'].values()})==4 for c in cases.values())
    opened=[]
    choices=[]
    for num,m in enumerate(rev):
        data=read(f'run_{num}.json')
        meta=data['meta']
        assert meta['prompts_sha256']==fingerprint(tasks)
        assert meta['model']==m and meta['revision']==rev[m][0]
        assert sorted(r['i'] for r in data['rows'])==list(range(216))
        for row in data['rows']:
            t=tasks[row['i']]
            idata=dict(model=m,case=t['case'],arm=t['arm'],prompt_id=row['i'])
            if t['order']==None:
                opened.append(dict(**idata,**row))
            else:
                scores=row['scores']
                i=scores.index(max(scores))
                assert row['letter']=='ABCD'[i]
                key=t['order'][i]
                c=cases[t['case']]
                target=c['best']
                best=c['costs'][target]
                observed=c['costs'][key]
                choices.append(dict(**idata,rotation=t['rotation'],order='/'.join(t['order']),letter=row['letter'],tied_top=int(scores.count(max(scores))>1),unrestricted_top_is_letter=int(row['top_id'] in meta['choice_tokens']),chosen=key,best=target,correct=int(key==target),chosen_cost=observed,best_menu_cost=best,regret_pct=(observed/best-1)*100,oracle_cost=c['optimal'],solver_gap_pct=100*(observed/c['optimal']-1)))
    assert len(choices)==576 and len(opened)==72
    random.Random(40917).shuffle(opened)
    for i,r in enumerate(opened):r['blind_id']=f'B{i+1:02}'
    export('proposals.csv',opened)
    export('choices.csv',choices)
    if not (base/'blind.json').exists():(base/'blind.json').write_text(json.dumps([dict(id=r['blind_id'],answer=r['text']) for r in opened],indent=2))
    assert read('blind.json')==[dict(id=r['blind_id'],answer=r['text']) for r in opened]
    summary=[];groups=[];cond=[]
    arms=['hidden','shown','numbers']
    for m in ['ALL']+list(rev):
        for arm in arms:
            subset=[r for r in choices if (m=='ALL' or m==r['model']) and arm==r['arm']]
            blocks=[]
            for model,case in sorted(set((t['model'],t['case']) for t in subset)):
                g=sorted([r for r in subset if (r['model'],r['case'])==(model,case)],key=lambda r:r['rotation'])
                assert len(g)==4 and all({a['order'].split('/')[i] for a in g}==set(K) for i in range(4))
                block=dict(model=model,case=case,arm=arm,best=g[0]['best'],chosen='/'.join(r['chosen'] for r in g),letters=''.join(r['letter'] for r in g),same_rule=int(len(set(r['chosen'] for r in g))==1),same_letter=int(len(set(r['letter'] for r in g))==1),n_correct=sum(r['correct'] for r in g))
                blocks.append(block)
            if m=='ALL':groups.extend(blocks)
            acc=sum(t['correct'] for t in subset)
            freq=Counter(r['chosen'] for r in subset)
            letters=Counter(r['letter'] for r in subset)
            summary.append(dict(model=m,arm=arm,n=len(subset),correct=acc,accuracy_pct=round(100*acc/len(subset),3),blocks=len(blocks),always_right=sum(b['n_correct']==4 for b in blocks),same_rule=sum(b['same_rule'] for b in blocks),same_letter=sum(b['same_letter'] for b in blocks),mean_regret_pct=round(statistics.mean(r['regret_pct'] for r in subset),4),top_is_letter=sum(r['unrestricted_top_is_letter'] for r in subset),top_ties=sum(r['tied_top'] for r in subset),**{q:letters[q] for q in 'ABCD'},**{q:freq[q] for q in K}))
            for k in K:
                g=[r for r in subset if r['best']==k]
                cond.append(dict(model=m,arm=arm,best=k,attempts=len(g),correct=sum(t['correct'] for t in g),accuracy_pct=100*sum(t['correct'] for t in g)/len(g),**{'chose_'+q:sum(r['chosen']==q for r in g) for q in K}))
    export('comparison.csv',summary)
    export('by_best_rule.csv',cond)
    export('rotations.csv',groups)
    print('Generation length limit reached',Counter(x['arm'] for x in opened if x['limit']))
    print('Selection summary')
    for r in summary:print(*list(r.values())[:10])
    # Case-level sensitivity, pooling models and rotations inside each independent design unit.
    def avg(case,arm):return statistics.mean(r['correct'] for r in choices if r['arm']==arm and r['case']==case)
    pairs=[]
    for cid,c in cases.items():
        a,b,d=(avg(cid,arm) for arm in arms)
        pairs.append(dict(case=cid,family=c['case']['family'],best=c['best'],hidden=a,shown=b,numbers=d,shown_minus_hidden=b-a,numbers_minus_shown=d-b))
    export('case_comparison.csv',pairs)
    for field in ['hidden','shown','numbers','shown_minus_hidden','numbers_minus_shown']:
        x=[r[field] for r in pairs]
        loo=[statistics.mean(x[:i]+x[i+1:]) for i in range(len(x))]
        print(field,round(100*statistics.mean(x),2),'leave-one-case-out',round(100*min(loo),2),round(100*max(loo),2),'positive,zero,negative',sum(a>0 for a in x),sum(a==0 for a in x),sum(a<0 for a in x))
if __name__=='__main__':analyze()
