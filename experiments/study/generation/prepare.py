from designs import *
from pathlib import Path
import json
import verify
from dataclasses import asdict
B=Path(__file__).parent
def save(f,obj):
    (B/f).write_text(json.dumps(obj,indent=2,ensure_ascii=True))
if __name__=='__main__':
    selection=list(balanced())
    scorebook={}
    for c in selection:
        exacts={k:float(verify.exact(c,fn)[0]) for k,fn in rules(c).items()}
        assert all(abs(v-scores(c)[k])<1e-8 for k,v in exacts.items())
        scorebook[c.name]=dict(case=asdict(c),costs=exacts,optimal=float(verify.exact(c)[0]),best=min(exacts,key=exacts.get))
    save('selection_costs.json',scorebook)
    import designs
    designs.balanced=lambda:selection
    tasks=designs.design()
    assert len(tasks)==216
    assert all(all(k not in t['prompt'] for k in ['CFA','PFA','VFA','DLA','Powell']) for t in tasks)
    save('prompts.json',tasks)
    save('open_cases.json',[asdict(c) for c in cases()])
