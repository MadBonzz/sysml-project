"""Pair one follow-up with the historical semantic router by input position and W3 ID."""
import argparse
import json
from pathlib import Path
from statistics import median

from agent_trace import task_latency


def read_run(directory):
    tasks, seeds, shown, hits = {}, set(), {}, {}
    with next(directory.glob("agents-*.jsonl")).open() as f:
        for line in f:
            e = json.loads(line)
            k, t = e["event"], e.get("task_id")
            if k == "experiment":
                settings = e
            elif k == "arrival":
                tasks[t] = dict(i=e["stream_index"], qid=e["reference"]["qid"], measured=e["measured"])
            elif k == "task_end":
                tasks[t].update(status=e["status"], correct=bool((e["outcome"] or {}).get("correct")),
                                latency=task_latency(e) if e["last_reply_ns"] else None)
            elif k == "tool_start" and e["tool"] == "cached_queries" and e["request_id"].endswith("-turn1"):
                tasks[t]["first_lookup"] = True
            elif k == "gold_cache_seed":
                seeds.add(e["source"])
            elif k == "vram_catalog_staged":
                tasks[t]["vram_bytes"] = e["nbytes"]
            elif k in ("catalog_lookup", "dispatch_catalog"):
                shown.setdefault(t,set()).update(x["source"] for x in e["selected"])
                if e.get("lookup_origin") == "staged_vram":
                    tasks[t]["vram_read"] = True
            elif k == "sql_lookup" and e["role"] == "agent_sql" and e["outcome"] == "hit":
                hits.setdefault(t,set()).add(e["source"])
    for t,row in tasks.items():
        row.update(gold_shown=bool(seeds.intersection(shown.get(t,()))),
                   gold_hit=bool(seeds.intersection(hits.get(t,()))))
    rows = sorted(tasks.values(), key=lambda r:r["i"])
    if len(rows)!=1000 or any(r["i"]!=i or "status" not in r for i,r in enumerate(rows)):
        raise ValueError("Expected 1,000 completed task records")
    return settings,rows


def compare(reference, followup):
    base,a = read_run(reference)
    settings,b = read_run(followup)
    job = settings.get("comparison_job")
    if base["assignment_policy"] != "semantic" or (job is not None and str(job) != reference.name):
        raise ValueError("Expected the semantic job recorded by this follow-up")
    for key in ("stream_sha256","databases","assignment_policy","rate","seed","assignment_seed","model"):
        if base[key]!=settings[key]:
            raise ValueError(f"Comparison mismatch: {key}")
    if [(r["qid"],r["measured"]) for r in a]!=[(r["qid"],r["measured"]) for r in b]:
        raise ValueError("Unmatched stream")
    out={}
    for name, group in (("all",range(1000)),("first100",range(100)),("after100",range(100,1000)),
                        ("post_warmup",[i for i,r in enumerate(a) if r["measured"]])):
        matched=[i for i in group if all(d[i]["status"]=="answered" and d[i]["latency"] is not None for d in (a,b))]
        item=dict(n=len(group), paired_answers=len(matched))
        for arm,data,other in (("reference",a,b),("followup",b,a)):
            item[arm]=dict(correct=sum(data[i]["correct"] for i in group),
                           correct_only=sum(data[i]["correct"] and not other[i]["correct"] for i in group),
                           answered_within_60s=sum(data[i]["status"]=="answered" and data[i]["latency"] is not None
                                                   and data[i]["latency"]<=60 for i in group),
                           median_paired_reply_s=median(data[i]["latency"] for i in matched) if matched else None,
                           first_turn_catalog_tasks=sum(bool(data[i].get("first_lookup")) for i in group),
                           vram_staged_tasks=sum("vram_bytes" in data[i] for i in group),
                           vram_consumed_tasks=sum(bool(data[i].get("vram_read")) for i in group),
                           gold_shown_tasks=sum(data[i]["gold_shown"] for i in group),
                           gold_exact_hit_tasks=sum(data[i]["gold_hit"] for i in group))
        out[name]=item
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("followup",type=Path)
    args=p.parse_args()
    print(json.dumps(compare(args.reference,args.followup),indent=2))
