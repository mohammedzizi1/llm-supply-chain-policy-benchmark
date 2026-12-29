# Run the original checkpoints from pinned public model revisions on a free runtime.
import os,time,gc,json,hashlib,platform,datetime
from pathlib import Path
for var,val in dict(HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false',USE_TF='0',USE_FLAX='0').items():
    os.environ[var]=val
import torch,transformers
from transformers import AutoTokenizer,AutoModelForCausalLM
if 'tasks' not in globals():
    tasks=json.loads(Path('prompts.json').read_text())
    revisions=json.loads(Path('model_cache_revisions.json').read_text())
torch.manual_seed(9214)
def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=True).encode()).hexdigest()
def infer(model_id):
    print('Starting',model_id,flush=True)
    start=time.time()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    batch=8 if device=='cuda' else 2
    rev=revisions[model_id][0]
    meta=dict(model=model_id,revision=rev,prompts_sha256=fingerprint(tasks),gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,python=platform.python_version(),torch=str(torch.__version__),transformers=transformers.__version__,seed=9214,batch=batch,started=datetime.datetime.now(datetime.timezone.utc).isoformat())
    print('Environment',meta,flush=True)
    tok=AutoTokenizer.from_pretrained(model_id,revision=rev,trust_remote_code=False)
    tok.padding_side='left'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    net=AutoModelForCausalLM.from_pretrained(model_id,revision=rev,torch_dtype=torch.float16 if device=='cuda' else torch.float32,trust_remote_code=False,use_safetensors=True).to(device).eval()
    letters='ABCD'
    abc=[tok.encode(k,add_special_tokens=False) for k in letters]
    assert all(len(x)==1 for x in abc)
    ids=[x[0] for x in abc]
    meta['choice_tokens']=ids
    result=[]
    for free in [True,False]:
        indices=[i for i,t in enumerate(tasks) if (t['order'] is None)==free]
        print('Open generation' if free else 'Choice scoring',len(indices),flush=True)
        for j in range(0,len(indices),batch):
            ix=indices[j:j+batch]
            seq=[tok.apply_chat_template([{'role':'user','content':tasks[i]['prompt']}],tokenize=False,add_generation_prompt=True) for i in ix]
            enc=tok(seq,return_tensors='pt',padding=True,add_special_tokens=False).to(device)
            with torch.inference_mode():
                if free:
                    out=net.generate(**enc,max_new_tokens=256,do_sample=False,pad_token_id=tok.pad_token_id)[:,enc['input_ids'].shape[1]:].cpu()
                    for i,ans in zip(ix,out.tolist()):
                        stop=next((n for n,a in enumerate(ans) if a in (tok.eos_token_id,tok.pad_token_id)),len(ans))
                        result.append(dict(i=i,text=tok.decode(ans,skip_special_tokens=True),tokens=stop,limit=stop>=256))
                else:
                    out=net(**enc,use_cache=False).logits[:,-1,:].float().cpu()
                    for i,raw in zip(ix,out):
                        z=raw[ids]
                        result.append(dict(i=i,letter=letters[int(z.argmax())],scores=z.tolist(),top_id=int(raw.argmax())))
            if j%32==0 or j+batch>=len(indices):print('Processed',min(j+batch,len(indices)),'/',len(indices),flush=True)
    assert sorted(x['i'] for x in result)==list(range(len(tasks)))
    meta['seconds']=round(time.time()-start,2)
    data=dict(meta=meta,rows=result)
    record=json.dumps(data,separators=(',',':'),ensure_ascii=True)
    Path(model_id.split('/')[-1]+'_run.json').write_text(record)
    print('RESULTS_V3',record,flush=True)
    print('END_V3',fingerprint(data),len(result),flush=True)
    del net,tok
    gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    return data
if __name__=='__main__' and '__file__' in globals():
    runs=[infer(m) for m in revisions]
