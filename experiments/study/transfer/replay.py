"""Frozen-answer, same-family transfer check. Python 3.11 or 3.12, standard library only.
Run 'python -B replay.py' in this folder. Use --source ../results to rebuild frozen.json.
"""
import argparse, csv, json, math, random, collections, statistics
from pathlib import Path
from dataclasses import asdict
import benchmark as b
from verify import exact
BASE=Path(__file__).resolve().parent
FAMILIES=('retail_inventory','production_backlog','returnable_packaging')
SEED=451000
N=30
EPS=1e-8
def export(file, rows):
    rows=list(rows)
    with (BASE/file).open('w', encoding='utf8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def close(x,y):return math.isclose(x,y,rel_tol=0,abs_tol=EPS)
def baseline(c):
    return b.make_policy(c,'CFA',{},lambda env:env['base'])
def signature(c):
    return tuple(v for k,v in asdict(c).items() if k!='name')
def generate():
    # Exactly 8,8,7,7 cases per parameter profile in each family.
    seen={signature(c) for c in b.cases()}
    assert len(seen)==12
    rows=[];rejected=[]
    for f,family in enumerate(FAMILIES):
        for j in range(N):
            i=j%4
            for draw in range(1_000):
                seed=SEED+f*100_000+j*1_000+draw
                r=random.Random(seed)
                mode='backlog' if family=='production_backlog' else 'lost_sales'
                means=tuple(r.randint(3,8)+(2 if t in (2,3) and i%2 else 0) for t in range(6))
                spread=1+i%3
                arrivals=tuple(r.randint(0,3) if family=='returnable_packaging' else 0 for t in range(6))
                cap=tuple(r.randint(5,9) if family=='production_backlog' else r.randint(7,11) for t in range(6))
                ca=b.Case(f'{family}-new-{j+1:02d}',family,mode,r.randint(0,8),means,spread,arrivals,cap,24,1+i*.35,2+(i%2)*2,.4+.2*i,5+2*i)
                if signature(ca) in seen:
                    rejected.append({'seed':seed,'reason':'duplicate'});continue
                # Check whether even the largest reachable stock before any period
                # can accept the known arrivals without exceeding storage, for q=0.
                s=ca.s0
                for t in range(ca.T):
                    if s+arrivals[t]>ca.storage:break
                    s=min(ca.storage,s+ca.cap[t]+ca.inbound[t])-min(ca.demand(t))
                    if mode=='lost_sales':s=max(0,s)
                else:
                    seen.add(signature(ca));rows.append((ca,seed,i+1));break
                rejected.append({'seed':seed,'reason':'unavoidable overflow in a reachable state'})
            else: raise RuntimeError('Could not draw a valid case')
    assert len(rows)==3*N and len(seen)==3*N+12
    (BASE/'holdout.json').write_text(json.dumps({'cases':[{'seed':s,'profile':i,**asdict(c)} for c,s,i in rows],'rejected_draws':rejected},indent=2))
    print(len(rows),'fresh; draw rejections',len(rejected),flush=True)
    return rows
def freeze(root):
    records=[]
    for phase in ('primary','followup'):
        raw=json.loads((root/phase/'llm_outputs'/'raw_results.json').read_text())
        assert len(raw)==144 and len({(t['case'],t['model'],t['class']) for t in raw})==144
        for n,r in enumerate(raw,1):
            if r['executable_feasible']:
                records.append(dict(id=phase[0].upper()+str(n).zfill(3),phase=phase,source_row=n,
                                    source_case=r['case'],model=r['model'],family=r['family'],kind=r['class'],
                                    raw=r['raw'],source_cost=r['cost'],source_near=int(r['within_10pct_optimal'])))
    assert len(records)==68
    (BASE/'frozen.json').write_text(json.dumps(records,indent=2))
def cliffs(cost, ref):
    return 'failure' if cost is None else 'win' if cost < ref-EPS else 'tie' if close(cost,ref) else 'loss'
def stats(rows):
    rows=list(rows)
    n=len(rows);ok=[r for r in rows if r['feasible']]
    out={'pairs':n,'n_candidates':len({r['id'] for r in rows}),'n_holdout_cases':len({r['holdout_case'] for r in rows})}
    for name in ('feasible','near','win','tie','loss','failure','myopic_near'):
        k=sum(r[name] for r in rows);out[name+'_n']=k;out[name+'_pct']=round(100*k/n,6)
    assert sum(out[name+'_n'] for name in ('win','tie','loss','failure'))==n
    out['mean_gap_pct_feasible']=round(statistics.mean(r['gap_pct'] for r in ok),6) if ok else None
    out['mean_cost_change_pct_vs_myopic_feasible']=round(statistics.mean(r['cost_change_pct_vs_myopic'] for r in ok),6) if ok else None
    return out
def summarize(rows,fields):
    buckets=collections.defaultdict(list)
    for r in rows:buckets[tuple(r[k] for k in fields)].append(r)
    return [{**dict(zip(fields,g)),**stats(group)} for g,group in sorted(buckets.items())]
def run():
    frozen=json.loads((BASE/'frozen.json').read_text())
    cases={c.name:c for c in b.cases()}
    assert len(frozen)==68 and len(set(r['id'] for r in frozen))==68
    for r in frozen:
        src=cases[r['source_case']];assert src.family==r['family']
        score=b.score(src,r['kind'],r['raw'])
        assert score['executable_feasible'] and close(r['source_cost'],score['cost']) and r['source_near']==score['within_10pct_optimal']
        r['source_myopic']=b.evaluate(src,baseline(src))
        r['source_win']=int(cliffs(r['source_cost'],r['source_myopic'])=='win')
    assert sum(r['source_win'] for r in frozen)==5
    pool=generate()
    bases=[];trials=[];cache={};errmax=0
    def diff(x,y):
        nonlocal errmax
        assert close(x,y)
        errmax=max(errmax,abs(float(x)-float(y)))
    def check(c,p):
        value=b.evaluate(c,p);cost,_=exact(c,p);diff(value,cost);return float(cost)
    for j,(c,seed,profile) in enumerate(pool):
        if not j%15:print('holdout case',j,'of',len(pool),flush=True)
        opt=check(c,None);myopic=check(c,baseline(c));assert myopic>=opt-EPS
        common={'holdout_case':c.name,'seed':seed,'profile':profile,'optimal':opt,'myopic_cost':myopic,
                'myopic_gap_pct':100*(myopic/opt-1),'myopic_near':int(myopic<=opt*1.1+EPS)}
        bases.append(dict(family=c.family,**common))
        for r in frozen:
            if r['family']!=c.family:continue
            key=(c.name,r['kind'],r['raw'])
            if key not in cache:
                y=b.score(c,r['kind'],r['raw'],opt)
                assert y['structural_valid'] and not (y['error'] and 'below exact optimum' in y['error'])
                if y['executable_feasible']:
                    spec,expr=b.parse(r['raw'],r['kind'])
                    cost,_=exact(c,b.make_policy(c,r['kind'],spec,expr))
                    diff(cost,y['cost']);assert float(cost)>=opt-EPS
                    assert y['within_10pct_optimal']==int(float(cost)<=opt*1.1+EPS)
                cache[key]=y
            y=cache[key];cost=y['cost'];test=cliffs(cost,myopic)
            t={k:v for k,v in r.items() if k!='raw'}
            t.update(common)
            t.update(feasible=y['executable_feasible'],near=y['within_10pct_optimal'],cost=cost,gap_pct=y['gap_pct'],
                     cost_change_pct_vs_myopic=100*(cost/myopic-1) if cost is not None else None,
                     win=int(test=='win'),loss=int(test=='loss'),tie=int(test=='tie'),failure=int(test=='failure'),error=y['error'])
            trials.append(t)
    assert len(trials)==68*N and len({(r['id'],r['holdout_case']) for r in trials})==len(trials)
    assert all({t['holdout_case'] for t in trials if t['id']==r['id']}=={c.name for c,s,i in pool if c.family==r['family']} for r in frozen)
    export('myopic.csv',bases);export('replays.csv',trials)
    columns=['id','source_case','model','phase','family','kind','source_cost','source_myopic','source_near','source_win']
    candidates=summarize(trials,columns)
    by_id={r['id']:r['raw'] for r in frozen}
    for r in candidates:r['raw']=by_id[r['id']]
    export('by_candidate.csv',candidates);export('original_wins.csv',[r for r in candidates if r['source_win']])
    for group in (['kind'],['phase','kind'],['family'],['source_win'],['phase','model','kind']):
        export('by_'+'_'.join(group)+'.csv',summarize(trials,group))
    export('overall.csv',[stats(trials)])
    report={'n_frozen':len(frozen),'n_fresh':len(pool),'pairs':len(trials),'n_distinct_family_class_raw':len({(r['family'],r['kind'],r['raw']) for r in frozen}),
            'n_distinct_holdout_class_raw':len(cache),'n_unique_raw':len({r['raw'] for r in frozen}),'max_abs_error_vs_exact_cent_cost':errmax,
            'n_unique_baseline_near':sum(t['myopic_near'] for t in bases),
            'n_distinct_winning_sources':len({r['source_case'] for r in frozen if r['source_win']}),
            'original_win_overlap':len({r['holdout_case'] for r in trials if r['source_win'] and r['win']})}
    (BASE/'checks.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,help='Results directory containing primary/ and followup/ to re-extract frozen answers.')
    args=parser.parse_args()
    if args.source:freeze(args.source)
    run()
