"""Measure pairwise attention reconstruction in Qwen3 using real weights and FP32.

Single-example contexts are S,x. Cross-example contexts are j,x. Raw Q and K
are re-rotated to their positions in the actual triple before block scoring.
Four independent question continuations share the prefix via a branch mask.
"""
import argparse
import csv
import hashlib
import itertools
import json
import platform
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def rr(x, cos, sin):
    a,b=x.chunk(2,dim=-1)
    return x*cos + torch.cat((-b,a),dim=-1)*sin


def proj(layer,x):
    att=layer.self_attn
    h=layer.input_layernorm(x)
    def heads(v):
        return v.view(*h.shape[:2],-1,att.head_dim)
    return (att.q_norm(heads(att.q_proj(h))).transpose(1,2),
            att.k_norm(heads(att.k_proj(h))).transpose(1,2),
            heads(att.v_proj(h)).transpose(1,2))


def residual(layer,x,out):
    out=out.transpose(1,2).reshape(*x.shape[:2],-1)
    u=x+layer.self_attn.o_proj(out)
    return u+layer.mlp(layer.post_attention_layernorm(u))


def attend(q,k,v,mask):
    repeat=q.size(1)//k.size(1)
    k=k.repeat_interleave(repeat,dim=1)
    v=v.repeat_interleave(repeat,dim=1)
    scores=(q@k.transpose(-1,-2))*q.size(-1)**-.5
    p=scores.masked_fill(~mask,float("-inf")).softmax(-1)
    return p,p@v


def relative(x,y):
    return (x-y).norm()/y.norm().clamp_min(1e-12)


def tv(x,y):
    return (x-y).abs().sum(-1)*.5


def add_rows(file,rows):
    if not rows:return
    new=not file.exists()
    with file.open("a",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        if new:writer.writeheader()
        writer.writerows(rows)


class Experiment:
    def __init__(self,model_path,prompts,layout):
        self.lm=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.float32,
            attn_implementation="eager",local_files_only=True).to("cuda").eval()
        self.net=self.lm.model
        self.tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
        self.config=self.lm.config
        self.layout=layout
        encode=lambda text:self.tok.encode(text,add_special_tokens=False)
        def user(q):return "<|im_start|>user\n"+q+"<|im_end|>\n<|im_start|>assistant\n"
        self.s=encode("<|im_start|>system\n"+prompts["system"]+"<|im_end|>\n")
        self.examples=[encode(user(q)+a+"<|im_end|>\n") for q,a in prompts["examples"]]
        self.probes=[]
        for question,answer in prompts["probes"]:
            prefix=encode(user(question)+"<think>\n\n</think>\n\n")
            continuation=encode(answer)
            assert prefix+continuation==encode(user(question)+"<think>\n\n</think>\n\n"+answer)
            self.probes.append((prefix,continuation))
        self.device="cuda"
        self.cache={}

    def embedding(self,ids):
        return self.net.embed_tokens(torch.tensor([ids],device=self.device))

    def rotation(self,pos,x):
        c,s=self.net.rotary_emb(x,torch.tensor([pos],device=self.device))
        return c[:,None],s[:,None]

    def cache_context(self,blocks,requests):
        ids=sum(blocks,[])
        offset=[0,*itertools.accumulate(map(len,blocks))]
        spans=[slice(i,j) for i,j in zip(offset,offset[1:])]
        x=self.embedding(ids)
        co,si=self.rotation(list(range(len(ids))),x)
        mask=torch.ones(len(ids),len(ids),device=self.device,dtype=torch.bool).tril()
        # Save pre-RoPE projections for a requested query/key block only.
        storage={key:[[],[],[]] for key,_,_ in requests}
        for layer in self.net.layers:
            q,k,v=proj(layer,x)
            for key,qi,ki in requests:
                for buf,arr in zip(storage[key],(q[:,:,spans[qi]],k[:,:,spans[ki]],v[:,:,spans[ki]])):
                    buf.append(arr.squeeze(0).contiguous())
            _,o=attend(rr(q,co,si),rr(k,co,si),v,mask)
            x=residual(layer,x,o)
        for key,arrays in storage.items():
            self.cache[key]=tuple(torch.stack(buf).cpu() for buf in arrays)

    def prepare(self,triples):
        examples=sorted(set(itertools.chain.from_iterable(triples)))
        for j in examples:
            self.cache_context([self.s,self.examples[j]],[((j,-1),1,0),((j,j),1,1)])
        for j,k in sorted({p for triple in triples for p in itertools.combinations(triple,2)}):
            if self.layout=="bare":
                self.cache_context([self.examples[j],self.examples[k]],[((k,j),1,0)])
            else:
                self.cache_context([self.s,self.examples[j],self.examples[k]],[((k,j),2,1)])

    def greedy_targets(self,triples,max_new):
        """Reference greedy trajectories only. Both alternatives see each identical history."""
        requests=[]
        for triple in triples:
            prefix=self.s+sum((self.examples[i] for i in triple),[])
            for j,(prompt,_) in enumerate(self.probes):
                requests.append((triple,j,prefix+prompt))
        result={triple:[None]*len(self.probes) for triple in triples}
        eos=self.lm.generation_config.eos_token_id
        stops={eos} if isinstance(eos,int) else set(eos)
        pad=self.tok.pad_token_id
        for start in range(0,len(requests),12):
            batch=requests[start:start+12];length=max(len(x[2]) for x in batch)
            ids=torch.tensor([[pad]*(length-len(s))+s for _,_,s in batch],device=self.device)
            mask=torch.tensor([[0]*(length-len(s))+[1]*len(s) for _,_,s in batch],device=self.device)
            y=self.lm.generate(input_ids=ids,attention_mask=mask,do_sample=False,max_new_tokens=max_new,
                               temperature=None,top_p=None,top_k=None,pad_token_id=pad)
            for (triple,j,_),tokens in zip(batch,y[:,length:].tolist()):
                end=next((i+1 for i,t in enumerate(tokens) if t in stops),len(tokens))
                result[triple][j]=tokens[:end]
        return result

    def combine(self,ids,spans,co,si):
        banks={}
        for i in (2,3): # S and first example already match the true prefix.
            scores=[];partial=[];local=[]
            a=spans[i]
            for j in range(i+1):
                b=spans[j]
                q,k,v=(m.to(self.device) for m in self.cache[ids[i],ids[j]])
                repeat=q.size(1)//k.size(1)
                q=rr(q,co[:,:,a],si[:,:,a])
                k=rr(k,co[:,:,b],si[:,:,b]).repeat_interleave(repeat,dim=1)
                u=(q@k.transpose(-1,-2))*q.size(-1)**-.5
                if j==i:
                    causal=torch.ones_like(u[0,0],dtype=torch.bool).tril()
                    u=u.masked_fill(~causal,float("-inf"))
                w=u.softmax(-1)
                local.append(w)
                partial.append(w@v.repeat_interleave(repeat,dim=1))
                scores.append(u)
            # These use cached pair contexts, including their own V projections.
            all_p=torch.cat(scores,dim=-1).softmax(-1)
            masses=torch.stack([all_p[:,:,:,b].sum(-1) for b in spans[:i+1]],dim=-1)
            partial=torch.stack(partial,dim=-2)
            banks[i]=(all_p,local,partial,(masses.unsqueeze(-1)*partial).sum(-2))
        return banks

    def trial(self,triple,check,answers):
        blocks=[self.s]+[self.examples[i] for i in triple]
        bounds=[0,*itertools.accumulate(map(len,blocks))]
        spans=[slice(i,j) for i,j in zip(bounds,bounds[1:])]
        prefix=sum(blocks,[]); ids=prefix.copy(); pos=list(range(len(ids)))
        branch=[0]*len(ids); tests=[]
        for n,((prompt,_),ans) in enumerate(zip(self.probes,answers),1):
            target=list(range(len(ids)+len(prompt)-1,len(ids)+len(prompt)+len(ans)-1))
            tests.extend((n,j,idx,ans[j]) for j,idx in enumerate(target))
            tokens=prompt+ans[:-1];ids+=tokens
            pos.extend(range(len(prefix),len(prefix)+len(tokens)));branch.extend([n]*len(tokens))
        branches=torch.tensor(branch,device=self.device)
        mask=(branches[None,:]==0)|(branches[:,None]==branches[None,:])
        mask=mask.tril()
        x=self.embedding(ids).expand(3,-1,-1).contiguous()
        co,si=self.rotation(pos,x)
        banks=self.combine([-1,*triple],spans,co,si)
        metrics=[]; heat=None
        for n,layer in enumerate(self.net.layers):
            q,k,v=proj(layer,x)
            p,o=attend(rr(q,co,si),rr(k,co,si),v,mask)
            for group in (2,3):
                a=spans[group]; pp,within,partials,pair_out=banks[group]
                true=p[0,:,a,:a.stop]
                weights=[true[:,:,b].sum(-1) for b in spans[:group+1]]
                oracle_p=torch.cat([w.unsqueeze(-1)*local[n] for w,local in zip(weights,within)],-1)
                oracle_out=(torch.stack(weights,-1).unsqueeze(-1)*partials[n]).sum(-2)
                for mode,alt_p,alt_o in [(1,pp[n],pair_out[n]),(2,oracle_p,oracle_out)]:
                    o[mode,:,a]=alt_o
                    metrics.append(torch.stack([tv(alt_p,true).mean(),relative(alt_p,true),
                                                relative(alt_o,o[0,:,a])]))
                if check and group==3:
                    if heat is None:heat={}
                    # Head 0 visualizes one real matrix per method.
                    heat[n]=torch.stack([true[0],pp[n,0],oracle_p[0]]).cpu()
            x=residual(layer,x,o)
        positions=[v[2] for v in tests]
        logits=self.lm.lm_head(self.net.norm(x[:,positions]))
        native_err=None
        without=[]
        offset=0
        for (probe,_),ans in zip(self.probes,answers):
            flat=torch.tensor([self.s+probe+ans[:-1]],device=self.device)
            without.append(self.lm(flat,use_cache=False).logits[0,-len(ans):])
            if check:
                flat=torch.tensor([prefix+probe+ans[:-1]],device=self.device)
                native=self.lm(flat,use_cache=False).logits[0,-len(ans):]
                err=float(tv(native.softmax(-1),logits[0,offset:offset+len(ans)].softmax(-1)).max())
                native_err=max(native_err or 0,err)
            offset+=len(ans)
        if check:
            if native_err>0.001:raise ValueError(f"Full-prompt reference mismatch: {native_err}")
        logits=torch.cat([logits,torch.cat(without)[None]],dim=0)
        logs=logits.log_softmax(-1);probs=logs.exp()
        truth_top=probs[0].topk(5,-1).indices
        token_rows=[];tag="".join(chr(65+i) for i in triple)
        for mode in (1,2,3):
            mix=(probs[mode]+probs[0])*.5
            js=((probs[0]*(logs[0]-mix.clamp_min(1e-35).log())).sum(-1)
                +(probs[mode]*(logs[mode]-mix.clamp_min(1e-35).log())).sum(-1))*.5/0.6931471805599453
            top=probs[mode].topk(5,-1).indices
            common=(top[:,:,None]==truth_top[:,None,:]).any(-1).sum(-1)
            idx=torch.arange(len(tests),device=self.device)
            stats=torch.stack([tv(probs[0],probs[mode]),js,common,truth_top[:,0],top[:,0],
                               (probs[0]*(logs[0]-logs[mode])).sum(-1),
                               probs[0,idx,truth_top[:,0]],probs[mode,idx,truth_top[:,0]],
                               probs[0,idx,top[:,0]],probs[mode,idx,top[:,0]]],-1).cpu().tolist()
            for (probe,j,_,target), (d,jensen,overlap,ref,pred,kl,pr,ar,pa,aa) in zip(tests,stats):
                token_rows.append(dict(triple=tag,probe=probe,sql_token=j+1,target=target,
                     mode=["exact","pair","oracle","no_examples"][mode],tv=d,js_bits=max(0,jensen),kl_nats=max(0,kl),
                     top5_overlap=int(overlap),exact_top1=int(ref),approx_top1=int(pred),
                     exact_p_ref=pr,approx_p_ref=ar,exact_p_alt=pa,approx_p_alt=aa))
        values=torch.stack(metrics).view(len(self.net.layers),2,2,3).cpu().tolist()
        layer_rows=[dict(triple=tag,layer=n+1,demo=g+2,mode=("pair","oracle")[m],
                         attention_tv=v[0],relative_frobenius=v[1],relative_output_l2=v[2])
                    for n,row in enumerate(values) for g,group in enumerate(row) for m,v in enumerate(group)]
        return layer_rows,token_rows,native_err,heat


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--limit",type=int,default=120)
    p.add_argument("--layout",choices=["bare","anchored"],default="bare")
    p.add_argument("--trajectory",choices=["reference","greedy"],default="reference")
    p.add_argument("--greedy-tokens",type=int,default=32)
    args=p.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    if any((out/name).exists() for name in ("layers.csv","tokens.csv")):raise SystemExit("Choose a fresh output directory")
    data=Path(__file__).with_name("sql_prompts.json")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    e=Experiment(args.model,json.loads(data.read_text()),args.layout)
    triples=list(itertools.combinations(range(10),3))[:args.limit]
    started=time.perf_counter();e.prepare(triples)
    print("Cache ready",len(e.cache),"blocks",flush=True)
    trajectories=e.greedy_targets(triples,args.greedy_tokens) if args.trajectory=="greedy" else {}
    info=dict(model="Qwen/Qwen3-0.6B",revision=(args.model/"REVISION").read_text().strip(),
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers.__version__,
        cuda=torch.version.cuda,python=platform.python_version(),precision="float32/highest",
        prompt_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),triples=len(triples),layers=len(e.net.layers),
        probes=len(e.probes),layout=args.layout,trajectory=args.trajectory,
        reference_positions_per_triple=sum(len(ans) for _,ans in e.probes),greedy_token_cap=args.greedy_tokens)
    for i,triple in enumerate(triples):
        answers=trajectories.get(triple,[ans for _,ans in e.probes])
        measures,dist,err,heat=e.trial(triple,i==0,answers)
        add_rows(out/"layers.csv",measures);add_rows(out/"tokens.csv",dist)
        if err is not None:
            import numpy as np
            info["native_reference_max_tv"]=err
            np.savez_compressed(out/"example_matrices.npz",**{f"layer_{l+1}":v.numpy() for l,v in heat.items()})
        if i==0 or (i+1)%10==0:print(f"{i+1}/{len(triples)} triples; {time.perf_counter()-started:.1f}s",flush=True)
    info["elapsed_s"]=time.perf_counter()-started
    info["peak_torch_allocated_gib"]=torch.cuda.max_memory_allocated()/2**30
    (out/"run.json").write_text(json.dumps(info,indent=2))


if __name__=="__main__":main()
