from analyse import *
def review():
    def readcsv(name):
        with (base/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    ids={x['id'] for x in read('review_data.json')}
    a,b=[{r['id']:r for r in readcsv('coder_'+n+'.csv')} for n in ('a','b')]
    assert set(a)==set(b)==ids and len(a)==72
    classes=['PFA','CFA','VFA','DLA','HYBRID','OTHER','UNCLEAR']
    orig=readcsv('extended_proposals.csv')
    for x in orig:
        k=x['blind_id']
        tag1,tag2=a[k]['label'],b[k]['label']
        assert tag1 in classes and tag2 in classes
        x.update(coder_a=tag1,coder_b=tag2,reason_a=a[k]['reason'],reason_b=b[k]['reason'],label=tag1 if tag1==tag2 else 'DISAGREE')
    export('coded_proposals.csv',orig)
    res=[]
    for m in ['ALL']+list(read('model_cache_revisions.json')):
        for arm in ('all','open','pseudocode'):
            ss=[x for x in orig if (m=='ALL' or x['model']==m) and (arm=='all' or x['arm']==arm)]
            c=Counter(x['label'] for x in ss)
            a1=Counter(x['coder_a'] for x in ss)
            b1=Counter(x['coder_b'] for x in ss)
            n=len(ss)
            pe=sum(a1[k]*b1[k]/n**2 for k in classes)
            po=1-c['DISAGREE']/n
            res.append(dict(model=m,arm=arm,n=n,**{k:c[k] for k in classes+['DISAGREE']},truncated=sum(x['limit']=='True' for x in ss),agreement_pct=100*po,kappa=(po-pe)/(1-pe) if pe<1 else None))
    export('classification.csv',res)
    for r in res:print(*r.values())
    print('cross table',Counter((x['coder_a'],x['coder_b']) for x in orig))
    print('completed only',Counter(x['label'] for x in orig if x['limit']=='False'))
if __name__=='__main__':review()
