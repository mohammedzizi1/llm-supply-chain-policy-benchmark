from analyse import *
def extract(file):
    s=Path(file).read_text()
    assert 'STUDY_COMPLETE 648' in s
    parts=s.split('RESULTS_V3 ')
    assert len(parts)==4
    for i,a in enumerate(parts[1:]):
        d,n=json.JSONDecoder().raw_decode(a)
        assert 'END_V3 '+fingerprint(d)+' 216' in a[n:]
        (base/f'run_{i}.json').write_text(json.dumps(d,indent=2))
if __name__=='__main__':
    extract(sys.argv[1])
    analyze()
