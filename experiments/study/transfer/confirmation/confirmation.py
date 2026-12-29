"""Independent, equally stratified simulation for one frozen production formula."""
import os,sys,json,csv,random,math,statistics
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
import benchmark as b
from verify import exact
SOURCE={r['id']:r for r in json.loads((BASE/'frozen.json').read_text())}
RAW=SOURCE['P068']['raw']
assert SOURCE['P080']['raw']==RAW
assert b.parse(RAW,'DLA')[0]=={'class':'DLA','stage':'c*k+h*max(net,0)+p*max(-net,0)','horizon':4}
def put(file,rows):
    with (HERE/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def signature(d):
    return json.dumps({k:d[k] for k in b.Case.__dataclass_fields__ if k!='name'},sort_keys=True)
def generate():
    existing=json.loads((BASE/'holdout.json').read_text())
    seen=set([signature(asdict(c)) for c in b.cases()]+[signature(r) for r in existing['cases']])
    assert len(seen)==102
    pairs=[]
    for i in range(4):
        for j in range(100):
            seed=9000000+i*1000+j
            rng=random.Random(seed)
            means=tuple(rng.randint(3,8)+(2 if t in (2,3) and i%2 else 0) for t in range(6))
            cap=tuple(rng.randint(5,9) for t in range(6))
            ca=b.Case(f'confirm-{i+1}-{j+1:03d}','production_backlog','backlog',rng.randint(0,8),means,1+i%3,(0,)*6,cap,24,1+i*.35,2+(i%2)*2,.4+.2*i,5+2*i)
            sig=signature(asdict(ca));assert sig not in seen
            seen.add(sig);pairs.append((ca,i+1,seed))
    assert len(seen)==502
    (HERE/'cases.json').write_text(json.dumps([dict(profile=i,seed=s,**asdict(c)) for c,i,s in pairs],indent=2))
    return pairs
def compute(args):
    c,i,s=args
    formula=b.make_policy(c,'DLA',*b.parse(RAW,'DLA'))
    myopic=b.make_policy(c,'CFA',{},lambda e:e['base'])
    true=b.make_policy(c,'DLA',{'class':'DLA','horizon':4,'stage':'base'},lambda e:e['base'])
    row=dict(case=c.name,profile=i,seed=s)
    for k,p in [('frozen',formula),('myopic',myopic),('true_dla',true),('optimum',None)]:
        precise,trail=exact(c,p)
        y=b.evaluate(c,p)
        assert abs(float(precise)-y)<1e-8
        row[k]=float(precise)
    for k in ('frozen','myopic','true_dla'):assert row[k]>=row['optimum']-1e-8
    for k in ('myopic','true_dla'):
        row['difference_vs_'+k]=row['frozen']-row[k]
    return row
def summarize(rows):
    import numpy as np
    keys=['frozen','myopic','true_dla','optimum']
    result=[]
    rng=np.random.default_rng(876501)
    cube=np.array([[r[k] for k in keys] for r in rows]).reshape(4,100,4)
    # Reuse the same case indices for all policies, and retain exactly 100 draws per stratum.
    bs=np.empty((20000,4,4))
    for i in range(4):
        bs[:,i,:]=cube[i][rng.integers(0,100,size=(20000,100))].mean(axis=1)
    for p in range(5):
        sample=cube[p-1] if p else cube.reshape(-1,4)
        dist=bs[:,p-1,:] if p else bs.mean(axis=1)
        for a,k in [(0,1),(0,2),(2,1)]:
            diff=sample[:,a]-sample[:,k]
            ci=np.quantile(dist[:,a]-dist[:,k],[.025,.975])
            pct=100*(dist[:,a]/dist[:,k]-1)
            lo,hi=np.quantile(pct,[.025,.975])
            result.append(dict(profile=p if p else 'all',candidate=keys[a],reference=keys[k],cases=len(sample),
                mean_candidate=sample[:,a].mean(),mean_reference=sample[:,k].mean(),mean_optimum=sample[:,3].mean(),
                mean_difference=diff.mean(),ci95_low=ci[0],ci95_high=ci[1],
                relative_mean_change_pct=100*(sample[:,a].mean()/sample[:,k].mean()-1),
                relative_ci95_low_pct=lo,relative_ci95_high_pct=hi,
                wins=int((diff<-1e-8).sum()),win_pct=100*(diff<-1e-8).mean(),
                ties=int((np.abs(diff)<=1e-8).sum()),losses=int((diff>1e-8).sum()),
                candidate_within_10pct_n=int((sample[:,a]<=1.1*sample[:,3]+1e-8).sum()),
                reference_within_10pct_n=int((sample[:,k]<=1.1*sample[:,3]+1e-8).sum())))
    put('summary.csv',result)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=min(7,os.cpu_count() or 1)) as pool:
        rows=list(pool.map(compute,generate(),chunksize=3))
    put('paired.csv',rows)
    summarize(rows)
    print((HERE/'summary.csv').read_text())
