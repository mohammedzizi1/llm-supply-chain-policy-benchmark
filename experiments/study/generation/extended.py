# Output-length sensitivity. Keep the original answers. Only the open prompts are regenerated.
def extended_run(model_id):
    start=time.time()
    rev=revisions[model_id][0]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    batch=8 if device=='cuda' else 2
    print('Long answers',model_id,flush=True)
    torch.manual_seed(9214)
    tok=AutoTokenizer.from_pretrained(model_id,revision=rev,trust_remote_code=False)
    tok.padding_side='left'
    if tok.pad_token is None:tok.pad_token=tok.eos_token
    net=AutoModelForCausalLM.from_pretrained(model_id,revision=rev,torch_dtype=torch.float16 if device=='cuda' else torch.float32,trust_remote_code=False,use_safetensors=True).to(device).eval()
    ix=[i for i,t in enumerate(tasks) if t['order'] is None]
    output=[]
    for j in range(0,len(ix),batch):
        ids=ix[j:j+batch]
        seq=[tok.apply_chat_template([{'role':'user','content':tasks[i]['prompt']}],tokenize=False,add_generation_prompt=True) for i in ids]
        enc=tok(seq,return_tensors='pt',padding=True,add_special_tokens=False).to(device)
        with torch.inference_mode():
            out=net.generate(**enc,max_new_tokens=768,do_sample=False,pad_token_id=tok.pad_token_id)[:,enc['input_ids'].shape[1]:].cpu()
        for i,ans in zip(ids,out.tolist()):
            end=next((n for n,a in enumerate(ans) if a in (tok.eos_token_id,tok.pad_token_id)),len(ans))
            output.append(dict(i=i,text=tok.decode(ans,skip_special_tokens=True),tokens=end,limit=end>=768))
        print('Long batch',len(output),'/ 24',flush=True)
    assert len(output)==24
    meta=dict(model=model_id,revision=rev,prompts_sha256=fingerprint(tasks),gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,batch=batch,seed=9214,max_new_tokens=768,seconds=round(time.time()-start,2))
    result=dict(meta=meta,rows=output)
    print('LONG_OUTPUT',json.dumps(result,separators=(',',':'),ensure_ascii=True),flush=True)
    print('LONG_END',fingerprint(result),sum(r['limit'] for r in output),flush=True)
    del net,tok
    gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    return result
extended_results=[extended_run(m) for m in revisions]
print('LENGTH_CHECK_COMPLETE',sum(len(d['rows']) for d in extended_results))
