"""Post hoc sensitivity to letter preferences. No new calls and no re-fitting."""
from analyse import *
def sensitivity():
    tasks=read('prompts.json')
    book=read('selection_costs.json')
    rev=read('model_cache_revisions.json')
    K=['PFA','CFA','VFA','DLA']
    # Every candidate appears once in each position. Offsets specific to a letter
    # that are constant over the four rotations cancel in the mean.
    details=[];result=[]
    for idx,m in enumerate(rev):
        rows=read(f'run_{idx}.json')['rows']
        for arm in ('hidden','shown','numbers'):
            for name,obj in book.items():
                block=[(tasks[r['i']],r) for r in rows if tasks[r['i']]['case']==name and tasks[r['i']]['arm']==arm]
                assert len(block)==4
                values={k:statistics.mean(r['scores'][t['order'].index(k)] for t,r in block) for k in K}
                top=[k for k in values if values[k]==max(values.values())]
                details.append(dict(model=m,arm=arm,case=name,best=obj['best'],top='/'.join(top),tie=int(len(top)>1),credit=int(obj['best'] in top)/len(top),**values))
    for model in ['ALL']+list(rev):
        for arm in ('hidden','shown','numbers'):
            sub=[x for x in details if (model=='ALL' or model==x['model']) and arm==x['arm']]
            result.append(dict(model=model,arm=arm,blocks=len(sub),ties=sum(x['tie'] for x in sub),credit=sum(x['credit'] for x in sub),pct=100*statistics.mean(x['credit'] for x in sub)))
    export('order_averaged.csv',details)
    export('order_averaged_summary.csv',result)
    for r in result:print(*r.values())
if __name__=='__main__':sensitivity()
