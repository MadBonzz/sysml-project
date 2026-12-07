"""Paired, free-running GSM8K comparison using real per-method prefix KV caches."""
import argparse
import gc
import hashlib
import itertools
import json
import random
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch
from transformers import AutoTokenizer, DynamicCache
from run import Experiment, add_rows, attend, proj, residual, rr


SYSTEM=("Solve the grade-school math problem. Show a short calculation, then finish "
        "with a line containing #### followed by the final numeric answer. Answer in English.")
NUMBER=r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"


def normalize(value):
    if value is None:return None
    try:return str(Decimal(value.replace(",","")).normalize())
    except InvalidOperation:return None


def grade(text):
    marked=re.findall(r"####\s*\$?\s*("+NUMBER+r")",text)
    numbers=re.findall(NUMBER,text)
    strict=normalize(marked[-1]) if marked else None
    return strict,strict if strict is not None else normalize(numbers[-1]) if numbers else None


def synced():
    torch.cuda.synchronize()
    return time.perf_counter()


def prefix(e,triple,mode,mass=None):
    blocks=[e.s]+[e.examples[i] for i in triple]
    if mode=="no_examples":blocks=[e.s]
    ids=sum(blocks,[])
    x=e.embedding(ids);cos,sin=e.rotation(list(range(len(ids))),x)
    mask=torch.ones(len(ids),len(ids),device="cuda",dtype=torch.bool).tril()
    bounds=[0,*itertools.accumulate(map(len,blocks))]
    spans=[slice(a,b) for a,b in zip(bounds,bounds[1:])]
    banks=e.combine([-1,*triple],spans,cos,sin) if mode in ("pair","oracle") else {}
    recorded=[];past=[]
    for n,layer in enumerate(e.net.layers):
        q,k,v=proj(layer,x)
        kr=rr(k,cos,sin);qr=rr(q,cos,sin)
        past.append((kr,v))
        if not banks:
            p,o=attend(qr,kr,v,mask)
            if mode=="exact" and mass is not None:
                recorded.append([torch.stack([p[0,:,spans[i],spans[j]].sum(-1) for j in range(i+1)],-1)
                                 for i in (2,3)])
        else:
            stop=bounds[2]
            _,head=attend(qr[:,:,:stop],kr[:,:,:stop],v[:,:,:stop],mask[:stop,:stop])
            portions=[head]
            for i in (2,3):
                _,_,partial,ordinary=banks[i]
                part=ordinary[n] if mode=="pair" else (mass[n][i-2].unsqueeze(-1)*partial[n]).sum(-2)
                portions.append(part[None])
            o=torch.cat(portions,2)
        x=residual(layer,x,o)
    return ids,past,recorded


def generate(e,prefix_ids,cache,questions,max_new):
    prompts=[e.tok.encode("<|im_start|>user\n"+q+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                        add_special_tokens=False) for q in questions]
    longest=max(map(len,prompts))
    pad=e.tok.pad_token_id
    batch=len(prompts); common=len(prefix_ids)
    rows=[prefix_ids+[pad]*(longest-len(p))+p for p in prompts]
    masks=[[1]*common+[0]*(longest-len(p))+[1]*len(p) for p in prompts]
    ids=torch.tensor(rows,device="cuda")
    mask=torch.tensor(masks,device="cuda")
    state=None if cache is None else DynamicCache.from_legacy_cache(tuple(
        (k.expand(batch,-1,-1,-1),v.expand(batch,-1,-1,-1)) for k,v in cache))
    t0=synced()
    y=e.lm.generate(input_ids=ids,attention_mask=mask,past_key_values=state,do_sample=False,
                    temperature=None,top_k=None,top_p=None,pad_token_id=pad,max_new_tokens=max_new)
    elapsed=synced()-t0
    eos=e.lm.generation_config.eos_token_id
    stops={eos} if isinstance(eos,int) else set(eos)
    outputs=[]
    for row in y[:,ids.size(1):].tolist():
        cut=next((i for i,value in enumerate(row) if value in stops),len(row))
        outputs.append((row[:cut],cut<len(row)))
    return outputs,elapsed


def select(data,e,seed):
    def read(split):
        with (data/(split+".jsonl")).open(encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    train,test=read("train"),read("test")
    assert (len(train),len(test))==(7473,1319)
    demo_rng=random.Random(seed)
    train_ids=list(range(len(train)));demo_rng.shuffle(train_ids)
    bank=[];used=set()
    for i in train_ids:
        row=train[i]
        answer=re.sub(r"<<[^<>]*>>","",row["answer"])
        if len(e.encode(row["question"]+"\n"+answer,add_special_tokens=False))<=120:
            bank.append((i,row["question"],answer));used.add(row["question"])
            if len(bank)==10:break
    test_ids=random.Random(seed+1).sample([i for i,r in enumerate(test) if r["question"] not in used],120)
    triples=random.Random(seed+2).sample(list(itertools.combinations(range(10),3)),15)
    return bank,test,test_ids,triples


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","model","out"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--seed",type=int,default=4217)
    p.add_argument("--max-new-tokens",type=int,default=192)
    p.add_argument("--groups",type=int,default=15)
    a=p.parse_args();out=a.out;out.mkdir(exist_ok=True,parents=True)
    if (out/"responses.jsonl").exists():raise SystemExit("Choose a fresh output directory")
    torch.set_float32_matmul_precision("highest");torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    bank,test,test_ids,triples=select(a.data,tok,a.seed)
    triple_list=triples[:a.groups]
    e=Experiment(a.model,dict(system=SYSTEM,examples=[(q,s) for _,q,s in bank],probes=[]),"bare")
    config=dict(model="Qwen/Qwen3-0.6B",model_revision=(a.model/"REVISION").read_text().strip(),
        dataset_revision=(a.data/"REVISION").read_text().strip(),seed=a.seed,train_ids=[i for i,_,_ in bank],
        test_ids=test_ids[:8*a.groups],triples=triple_list,max_new_tokens=a.max_new_tokens,
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,mode="greedy, non-thinking, FP32",
        train_sha256=hashlib.sha256((a.data/"train.jsonl").read_bytes()).hexdigest(),
        test_sha256=hashlib.sha256((a.data/"test.jsonl").read_bytes()).hexdigest())
    (out/"design.json").write_text(json.dumps(config,indent=2))
    generation_rng=random.Random(a.seed+3);start=time.perf_counter()
    for n,triple in enumerate(triple_list):
        batch=test_ids[8*n:8*n+8]
        qs=[test[i]["question"] for i in batch]
        prepared={};timings={};offline={}
        def build(label,method,weights=None):
            begin=synced();ids,kv,recorded=prefix(e,triple,method,weights)
            timings[label]=synced()-begin;prepared[label]=(ids,kv)
            return recorded
        build("exact","exact")
        # Independently account for gold attention masses, which are diagnostic input only.
        begin=synced();_,tmp,oracle_mass=prefix(e,triple,"exact",[]);del tmp
        offline["oracle_true_masses_s"]=synced()-begin
        build("no_examples","no_examples")
        for layout in ("bare","anchored"):
            e.layout=layout;e.cache.clear()
            begin=synced();e.prepare([triple]);offline[layout+"_pair_cache_s"]=synced()-begin
            build(layout,"pair")
            if layout=="bare":build("bare_oracle","oracle",oracle_mass)
        del oracle_mass
        e.cache.clear();gc.collect()
        if n==0:
            # Test cached-prefix serving against unmodified native prefill and generation.
            refids,refcache=prepared["exact"]
            baseline,_=generate(e,refids,None,qs,8)
            our,_=generate(e,refids,refcache,qs,8)
            if baseline!=our:raise ValueError("Exact prefix cache differs from native generation")
            print("Validated exact cached path against native generation for eight questions.",flush=True)
        order=list(prepared);generation_rng.shuffle(order)
        for label in order:
            ids,kv=prepared[label]
            completions,elapsed=generate(e,ids,kv,qs,a.max_new_tokens)
            rows=[]
            for i,(tokens,eos) in zip(batch,completions):
                text=e.tok.decode(tokens,skip_special_tokens=True)
                strict,relaxed=grade(text)
                gold=grade(test[i]["answer"])[0]
                assert gold is not None
                rows.append(dict(group=n+1,triple=list(triple),test_id=i,question=test[i]["question"],
                    mode=label,response=text,gold=gold,answer=strict,relaxed_answer=relaxed,
                    correct=strict==gold,relaxed_correct=relaxed==gold,tokens=len(tokens),eos=eos))
            with (out/"responses.jsonl").open("a",encoding="utf-8") as f:
                for row in rows:f.write(json.dumps(row,ensure_ascii=False)+"\n")
            add_rows(out/"timings.csv",[dict(group=n+1,mode=label,batch=len(rows),prefix_tokens=len(ids),
                construct_s=timings[label],generate_s=elapsed,out_tokens=sum(len(t)+int(end) for t,end in completions),
                **offline)])
        del kv,prepared
        print(f"Group {n+1}/{len(triple_list)} completed; {time.perf_counter()-start:.1f}s",flush=True)
    (out/"complete.json").write_text(json.dumps(dict(groups=len(triple_list),elapsed_s=time.perf_counter()-start,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30),indent=2))


if __name__=="__main__":main()
