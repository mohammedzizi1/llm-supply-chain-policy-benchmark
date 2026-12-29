from analyse import *
def prep():
    s=(base/'extended_output.txt').read_text()
    assert 'LENGTH_CHECK_COMPLETE 72' in s
    p=s.split('LONG_OUTPUT ')
    assert len(p)==4
    rev=read('model_cache_revisions.json')
    tasks=read('prompts.json')
    opened=[]
    for i,part in enumerate(p[1:]):
        d,n=json.JSONDecoder().raw_decode(part)
        assert 'LONG_END '+fingerprint(d)+' ' in part[n:]
        m=d['meta']['model']
        assert m==list(rev)[i] and d['meta']['revision']==rev[m][0]
        assert d['meta']['prompts_sha256']==fingerprint(tasks)
        short={r['i']:r for r in read(f'run_{i}.json')['rows'] if 'text' in r}
        assert sorted(short.keys())==sorted(r['i'] for r in d['rows']) and len(short)==24
        for r in d['rows']:
            t=tasks[r['i']]
            orig=short[r['i']]
            opened.append(dict(model=m,case=t['case'],arm=t['arm'],prompt_id=r['i'],short_limit=orig['limit'],prefix_match=r['text'].startswith(orig['text']),**r))
        (base/f'long_{i}.json').write_text(json.dumps(d,indent=2))
    random.Random(71317).shuffle(opened)
    for i,r in enumerate(opened):r['blind_id']=f'R{i+1:02}'
    export('extended_proposals.csv',opened)
    blind=[dict(id=r['blind_id'],answer=r['text']) for r in opened]
    (base/'review_data.json').write_text(json.dumps(blind,indent=2))
    print('Short and extended token limits, prefix matches',*(sum(x[k] for x in opened) for k in ('short_limit','limit','prefix_match')))
    print(Counter((x['model'],x['arm']) for x in opened if x['limit']))
if __name__=='__main__':prep()
