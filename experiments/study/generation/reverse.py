# Diagnostic for the observed letter concentration. Reverse labels, preserve policy positions.
def reversed_labels(text):
    rev=dict(zip('ABCD','DCBA'))
    lines=text.splitlines()
    assert [x[:1] for x in lines if x[:3] in ('A. ','B. ','C. ','D. ')]==list('ABCD')
    return '\n'.join(rev[x[0]]+x[1:] if x[:3] in ('A. ','B. ','C. ','D. ') else x for x in lines)
def check_labels(model_id):
    rev=revisions[model_id][0]
    print('Label test',model_id,flush=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    batch=8 if device=='cuda' else 2
    torch.manual_seed(9214)
    tok=AutoTokenizer.from_pretrained(model_id,revision=rev,trust_remote_code=False)
    tok.padding_side='left'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    net=AutoModelForCausalLM.from_pretrained(model_id,revision=rev,torch_dtype=torch.float16 if device=='cuda' else torch.float32,trust_remote_code=False,use_safetensors=True).to(device).eval()
    ix=[i for i,t in enumerate(tasks) if t['arm']=='hidden']
    ids=[tok.encode(k,add_special_tokens=False)[0] for k in 'ABCD']
    records=[]
    for j in range(0,len(ix),batch):
        block=ix[j:j+batch]
        seq=[tok.apply_chat_template([{'role':'user','content':reversed_labels(tasks[i]['prompt'])}],tokenize=False,add_generation_prompt=True) for i in block]
        enc=tok(seq,return_tensors='pt',padding=True,add_special_tokens=False).to(device)
        with torch.inference_mode():
            out=net(**enc,use_cache=False).logits[:,-1,:].float().cpu()
        for i,raw in zip(block,out):
            z=raw[ids]
            records.append(dict(i=i,letter='ABCD'[int(z.argmax())],scores=z.tolist(),top_id=int(raw.argmax())))
    assert len(records)==64
    data=dict(model=model_id,revision=rev,rows=records,prompt_digest=fingerprint([reversed_labels(tasks[i]['prompt']) for i in ix]))
    print('LABEL_OUTPUT',json.dumps(data,separators=(',',':')),flush=True)
    print('LABEL_END',fingerprint(data),dict(Counter(x['letter'] for x in records)),flush=True)
    del net,tok
    gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    return data
from collections import Counter
label_results=[check_labels(m) for m in revisions]
print('LABEL_CHECK_COMPLETE',sum(len(d['rows']) for d in label_results))
