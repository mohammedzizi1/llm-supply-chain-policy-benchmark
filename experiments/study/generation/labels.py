"""Verify matched forced-choice scores after reversing the option letters."""
from analyse import *
def recover():
    text=(base/'label_output.txt').read_text()
    assert 'LABEL_CHECK_COMPLETE 192' in text
    parts=text.split('LABEL_OUTPUT ')
    assert len(parts)==4
    tasks=read('prompts.json')
    cases=read('selection_costs.json')
    rev=read('model_cache_revisions.json')
    changed=[]
    for i,t in enumerate(tasks):
        if t['arm']!='hidden':continue
        old=t['prompt']
        lines=old.splitlines()
        assert [line[0] for line in lines if line[:3] in ('A. ','B. ','C. ','D. ')]==list('ABCD')
        new='\n'.join(('DCBA'['ABCD'.index(line[0])]+line[1:]) if line[:3] in ('A. ','B. ','C. ','D. ') else line for line in lines)
        assert len(new)==len(old) and sum(a!=b for a,b in zip(old,new))==4
        changed.append(dict(i=i,prompt=new))
    (base/'reversed_prompts.json').write_text(json.dumps(changed,indent=2))
    pairs=[]
    for i,part in enumerate(parts[1:]):
        data,n=json.JSONDecoder().raw_decode(part)
        assert 'LABEL_END '+fingerprint(data) in part[n:]
        assert data['model']==list(rev)[i] and data['revision']==rev[data['model']][0]
        assert data['prompt_digest']==fingerprint([p['prompt'] for p in changed])
        (base/f'reversed_{i}.json').write_text(json.dumps(data,indent=2))
        standard=read(f'run_{i}.json')
        earlier={r['i']:r for r in standard['rows']}
        assert [r['i'] for r in data['rows']]==[t['i'] for t in changed]
        for r in data['rows']:
            t=tasks[r['i']]
            old=earlier[r['i']]
            a='ABCD'.index(old['letter'])
            b='DCBA'.index(r['letter'])
            assert r['letter']=='ABCD'[r['scores'].index(max(r['scores']))]
            k=t['case'];best=cases[k]['best'];perm=t['order']
            pairs.append(dict(model=data['model'],case=k,prompt_id=r['i'],rotation=t['rotation'],correct_rule=best,letter_1=old['letter'],letter_2=r['letter'],same_letter=int(old['letter']==r['letter']),position_1=a+1,position_2=b+1,same_policy=int(a==b),policy_1=perm[a],policy_2=perm[b],correct_1=int(perm[a]==best),correct_2=int(perm[b]==best),tie_2=int(r['scores'].count(max(r['scores']))>1),top_letter_2=int(r['top_id'] in standard['meta']['choice_tokens'])))
    export('label_pairs.csv',pairs)
    summary=[]
    for m in ['ALL']+list(rev):
        subset=[r for r in pairs if r['model']==m or m=='ALL']
        freq=Counter(t['letter_2'] for t in subset)
        summary.append(dict(model=m,n=len(subset),**{k:sum(t[k] for t in subset) for k in ('same_letter','same_policy','correct_1','correct_2','tie_2','top_letter_2')},**{k:freq[k] for k in 'ABCD'}))
    export('label_comparison.csv',summary)
    for r in summary:print(r)
if __name__=='__main__':recover()
