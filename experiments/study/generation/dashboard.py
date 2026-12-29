# Results calculated from the raw records above
import pandas as pd
from IPython.display import Markdown,display
summary_rows=[]
for run,later,reverse in zip(runs,extended_results,label_results,strict=True):
    m=run['meta']['model']
    assert m==later['meta']['model']==reverse['model']
    original={r['i']:r for r in run['rows']}
    assert len(original)==216 and len(later['rows'])==24 and len(reverse['rows'])==64
    assert all(r['text'].startswith(original[r['i']]['text']) for r in later['rows'])
    row={'Checkpoint':m.split('/')[-1]}
    for arm,title in [('hidden','Descriptions'),('shown','With costs'),('numbers','Costs alone')]:
        subset=[r for r in original.values() if tasks[r['i']]['arm']==arm]
        row[title]=sum(tasks[r['i']]['order']['ABCD'.index(r['letter'])]==selection_book[tasks[r['i']]['case']]['best'] for r in subset)
    row['Reversed labels']=sum(tasks[r['i']]['order']['DCBA'.index(r['letter'])]==selection_book[tasks[r['i']]['case']]['best'] for r in reverse['rows'])
    row['Same rule after reversal']=sum(r['letter']=='DCBA'['ABCD'.index(original[r['i']]['letter'])] for r in reverse['rows'])
    summary_rows.append(row)
frame=pd.DataFrame(summary_rows).set_index('Checkpoint')
display(Markdown('## Comparing four policies'))
display(Markdown('The first four columns count correct choices. The final column measures consistency. Each model faced 16 cases with four rotations. The uniform-choice reference is 25%.'))
frame.loc['All three']=frame.sum()
display(frame.apply(lambda col:[f'{int(n)}/{d} ({100*n/d:.1f}%)' for n,d in zip(col,[64,64,64,192])]))
short_caps=sum(r.get('limit',False) for run in runs for r in run['rows'])
long_caps=sum(r['limit'] for run in extended_results for r in run['rows'])
print('Open proposals reaching the token cap out of 72:',short_caps,'at 256 tokens and',long_caps,'at 768 tokens.')
print('All 72 longer answers preserved their original text. Selection scores use the highest logit among four letter tokens.')