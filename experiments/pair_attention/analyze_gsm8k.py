"""Score complete paired generations and summarize acquisition and decode timings."""
import argparse
import base64
import csv
from collections import Counter,defaultdict
from html import escape
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import table,save


LABEL={"exact":"Full attention","bare":"Bare pairs","anchored":"System-anchored pairs",
       "bare_oracle":"Bare pairs + true weights","no_examples":"No demonstrations"}
COLORS=["#454e59","#b56038","#287d86","#628397","#adaeaf"]


def mcnemar(gains,losses):
    n=gains+losses
    return min(1.,2*sum(math.comb(n,i) for i in range(min(gains,losses)+1))/2**n)


def analyze(out):
    cfg=json.loads((out/"design.json").read_text())
    complete=json.loads((out/"complete.json").read_text())
    rows=[json.loads(line) for line in (out/"responses.jsonl").read_text(encoding="utf-8").splitlines()]
    with (out/"timings.csv").open() as f:times=list(csv.DictReader(f))
    arms={m:{r["test_id"]:r for r in rows if r["mode"]==m} for m in LABEL}
    assert len(rows)==600 and all(set(d)==set(cfg["test_ids"]) for d in arms.values())
    assert len(times)==75
    exact=arms["exact"];summary=[];deltas=[];cases=[];bygroup=[];timing=[]
    for m,run in arms.items():
        ds=[];changes=Counter();grp=defaultdict(list)
        for i in cfg["test_ids"]:
            a,b=exact[i],run[i]
            assert a["question"]==b["question"] and a["gold"]==b["gold"] and a["group"]==b["group"]
            d=int(b["correct"])-int(a["correct"]);grp[b["group"]].append(d);ds.append(d)
            changes["text"]+=b["response"]!=a["response"]
            changes["both_parsed"]+=a["answer"] is not None and b["answer"] is not None
            changes["changed_when_both_parsed"]+=a["answer"] is not None and b["answer"] is not None and a["answer"]!=b["answer"]
            changes["parse_status_changed"]+=(a["answer"] is None)!=(b["answer"] is None)
            changes["relaxed_answer_changed"]+=a["relaxed_answer"]!=b["relaxed_answer"]
            if m!="exact" and d:
                cases.append(dict(mode=m,test_id=i,group=b["group"],question=b["question"],gold=b["gold"],
                    exact_answer=a["answer"],method_answer=b["answer"],change="gain" if d==1 else "loss"))
        wins=ds.count(1);losses=ds.count(-1)
        group_delta=np.array([sum(grp[g])/len(grp[g]) for g in sorted(grp)])
        rng=np.random.default_rng(4217)
        boot=100*group_delta[rng.integers(len(group_delta),size=(20000,len(group_delta)))].mean(1)
        for g,delta in sorted(grp.items()):
            bygroup.append(dict(mode=m,group=g,n=len(delta),net_correct=sum(delta)))
        summary.append(dict(mode=m,n=len(run),correct=sum(r["correct"] for r in run.values()),
            relaxed_correct=sum(r["relaxed_correct"] for r in run.values()),
            missing_marker_or_number=sum(r["answer"] is None for r in run.values()),
            reached_token_cap=sum(not r["eos"] for r in run.values()),
            mean_generated_tokens=np.mean([r["tokens"] for r in run.values()]),
            gained=wins,lost=losses,delta_pp=100*np.mean(ds),
            cluster_ci_low_pp=np.quantile(boot,.025),cluster_ci_high_pp=np.quantile(boot,.975),
            exact_paired_p=mcnemar(wins,losses),**changes))
        tt=[r for r in times if r["mode"]==m]
        gen=np.array([float(r["generate_s"]) for r in tt]);pre=np.array([float(r["construct_s"]) for r in tt])
        # Group 1 paid model warmup on its first prefix. Record both sets of timings.
        timing.append(dict(mode=m,batches=len(tt),mean_prefix_ms=1000*pre.mean(),
            median_prefix_ms=1000*np.median(pre),median_prefix_ms_excl_first=1000*np.median(pre[1:]),
            median_batch_generation_s=np.median(gen),mean_batch_generation_s=gen.mean(),
            median_prefix_plus_generation_s=np.median(gen+pre),
            generated_tokens_per_s=sum(int(r["out_tokens"]) for r in tt)/gen.sum()))
    save(out/"accuracy.csv",summary);save(out/"speed.csv",timing);save(out/"per_group.csv",bygroup)
    if cases:save(out/"accuracy_flips.csv",cases)
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
    labels=["Full","Bare","Anchored","Oracle","No demos"]
    for ax,key,title in zip(axes,["correct","text"],["Correct numeric answers","Responses differing from full attention"]):
        vals=[r[key] for r in summary];bars=ax.bar(labels,vals,color=COLORS)
        ax.bar_label(bars);ax.set_ylim(0,130);ax.set_ylabel("Questions out of 120");ax.set_title(title);ax.grid(axis="y",alpha=.2)
    fig.savefig(out/"gsm8k_results.png",dpi=175);plt.close(fig)
    def inline(p):
        return "data:image/png;base64,"+base64.b64encode(p.read_bytes()).decode()
    tab=table(["Method","Correct / 120","Relaxed correct","Gained / lost¹","Strict accuracy Δ","Changed text",
               "Different number²","Missing marker","Hit token cap"],[
        [LABEL[r["mode"]],r["correct"],r["relaxed_correct"],f'{r["gained"]} / {r["lost"]}',f'{r["delta_pp"]:+.1f} pp',
         r["text"],f'{r["changed_when_both_parsed"]}/{r["both_parsed"]}',r["missing_marker_or_number"],r["reached_token_cap"]] for r in summary])
    speed=table(["Method","Median prefix build (ms)","Median generation batch (s)","Generated tokens/s","Mean output tokens/question"],[
        [LABEL[r["mode"]],f'{r["median_prefix_ms"]:.1f}',f'{r["median_batch_generation_s"]:.2f}',
         f'{r["generated_tokens_per_s"]:.1f}',f'{s["mean_generated_tokens"]:.1f}'] for r,s in zip(timing,summary)])
    effects=table(["Method","Paired gain","95% triple-block bootstrap interval","Exact McNemar p"],[
        [LABEL[r["mode"]],f'{r["delta_pp"]:+.1f} pp',f'{r["cluster_ci_low_pp"]:+.1f} to {r["cluster_ci_high_pp"]:+.1f} pp',
         f'{r["exact_paired_p"]:.3f}'] for r in summary if r["mode"]!="exact"])
    examples=[]
    for direction in ("gain","loss"):
        case=next((c for c in cases if c["mode"]=="anchored" and c["change"]==direction
                   and c["exact_answer"] and c["method_answer"]),None)
        if case:
            examples.append([case["test_id"],case["question"],case["gold"],case["exact_answer"],case["method_answer"]])
    case_table=table(["Test index","Question","Gold","Full","Anchored"],examples)
    doc=f"""<!doctype html><meta charset="utf-8"><title>GSM8K with pairwise example attention</title>
    <style>body{{font:16px/1.5 system-ui;max-width:1080px;margin:3em auto;padding:0 20px;color:#203646}}table{{border-collapse:collapse;font-size:14px}}
    th,td{{padding:.4em .58em;border-bottom:1px solid #d0d9dd;text-align:right}}th{{background:#ebf1f3}}td:first-child{{text-align:left}}img{{max-width:100%}}</style>
    <h1>Does pairwise prompt attention preserve GSM8K answers?</h1>
    <p><b>Original implementation.</b> This run cached pair-conditioned Q, K and V, then computed the attention scores
    and applied positional rotations for each actual prompt at request time. Its prefix timings measure that implementation.
    The follow-up verification directly tests offline score matrices and compact block outputs, including the one-entry-per-pair variant.</p>
    <p>Qwen3-0.6B, FP32, local RTX 5060 Laptop GPU. Five decoding conditions answered the same 120 unique official test problems.
    Each condition freely generated its own rationale and numeric answer. There was no teacher forcing and no reference answer went into the model.</p>
    <img src="{inline(out/'gsm8k_results.png')}" alt="Correct answers and text changes across arms">
    <h2>Accuracy and answer agreement</h2>{tab}
    <p>¹ Correctness gains and losses are paired with the three-shot full-attention arm. ² Compared only where both produced a marked numeric answer.
    Primary scoring compares the final marked numeric answer after ####, normalizing decimal representation, commas and a leading currency symbol.
    The relaxed score falls back to the final number anywhere in a response. It can credit an intermediate value in a truncated response. Full-text agreement compares complete decoded responses.</p>
    <h2>Uncertainty and example questions</h2>{effects}
    <p>Intervals resample 15 groups of eight questions sharing a demo triple (20,000 resamples). The paired tests summarize this fixed pilot without multiple-comparison adjustment. Each effect depends on one demonstration bank,
    one model, one prompt and its non-thinking configuration. The examples below are the first fully parseable gained and lost anchored cases, where available.</p>{case_table}
    <h2>Runtime</h2>{speed}
    <p>Timing uses CUDA synchronization. Each group of eight shared one prefix per arm. Prefix build measures constructing the triple KV state; the approximate methods read precomputed pair projections and still form block scores in this prototype.
    Generation covers the question prefill and greedy autoregressive decoding of the batch until all members finish or reach the 192-token cap. The tokens/s numerator counts generated tokens
    including EOS and excludes padding. The oracle's separate true-mass computation and pair-cache preparation are recorded in timings.csv and excluded from the prefix build.
    The fastest batch can reflect shorter completions. These measurements are implementation-specific. Entire experiment: {complete["elapsed_s"]:.1f}s under the run timer.</p>
    <h2>Design</h2><p>Ten training examples were drawn with fixed seeds from examples with at most 120 question-plus-solution tokens after stripping calculator markup.
    Fifteen of their 120 possible canonical triples were sampled without replacement. Each was assigned eight randomly drawn unique test questions; every method saw the same assignment.
    Full uses ordinary causal attention. Bare cross-block contexts use j+x. Anchored cross-block contexts use S+j+x, with S the fixed system prompt.
    Both use S+x for system/self blocks, correct actual RoPE positions, and replace example two and three's attention outputs throughout the prefix.
    The oracle gives bare pairs the full prompt's true per-token, per-head block weights at every layer. The no-demonstrations control retains the system instruction.
    All arms use native cached Qwen decoding after prefix construction. For the first eight questions, the exact cached implementation matched unmodified model generation through eight tokens.
    Outputs, grades, group membership, dataset revision and hashes are included alongside this report. Source: <a href="https://github.com/openai/grade-school-math">OpenAI GSM8K</a>.</p>"""
    (out/"report.html").write_text(doc,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path)
    analyze(p.parse_args().out)
