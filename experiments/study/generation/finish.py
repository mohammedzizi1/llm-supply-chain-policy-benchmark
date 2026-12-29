from analyse import *
def notebook():
    book=read('Policy_Choice_Colab.ipynb')
    for name in ('extended','reverse','dashboard'):
        book['cells'].append(dict(cell_type='code',id=name,metadata={'id':name},execution_count=None,outputs=[],source=(base/(name+'.py')).read_text().splitlines(keepends=True)))
    for i,cell in enumerate(book['cells'][1:]):compile(''.join(cell['source']),f'cell{i+1}','exec')
    (base.parent/'Policy_Choice_Colab.ipynb').write_text(json.dumps(book,indent=2))
if __name__=='__main__':notebook()
