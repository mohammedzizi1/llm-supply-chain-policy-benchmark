"""Resample the case, keeping all orderings, models and conditions together."""
from analyse import *
import numpy as np
def bootstrap():
    with (base/'case_comparison.csv').open() as f:cases=list(csv.DictReader(f))
    fields=['hidden','shown','numbers','shown_minus_hidden','numbers_minus_shown']
    assert Counter(r['best'] for r in cases)=={'PFA':4,'CFA':4,'VFA':4,'DLA':4}
    rows=sorted(cases,key=lambda r:(r['best'],r['case']))
    scores=np.array([[float(r[k]) for k in fields] for r in rows])
    gen=np.random.default_rng(101701)
    indices=np.concatenate([gen.integers(4*k,4*k+4,size=(20000,4)) for k in range(4)],axis=1)
    samples=scores[indices].mean(axis=1)*100
    means=scores.mean(axis=0)*100
    ci=np.percentile(samples,[2.5,97.5],axis=0)
    out=[dict(metric=k,average=means[i],lower_95=ci[0,i],upper_95=ci[1,i]) for i,k in enumerate(fields)]
    export('case_bootstrap.csv',out)
    for r in out:print(r)
if __name__=='__main__':bootstrap()
