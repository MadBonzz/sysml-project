"""Export task-level results from complete or interrupted December model runs."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, quantiles

from agent_trace import arrivals, task_latency


def export_run(directory, output):
    paths = list(directory.glob("agents-*.jsonl"))
    if not paths:
        return None  # Tokenizer bootstrap only.
    assert len(paths) == 1
    per_task = defaultdict(Counter)
    totals = Counter()
    catalog = set()

    def observe(e):
        kind, tid = e["event"], e.get("task_id")
        if kind == "model_request" and "thinking" not in totals:
            opts = e["options"]
            totals["thinking"] = opts.get("chat_template_kwargs", {}).get("enable_thinking")
            totals["max_tokens"] = opts["max_tokens"]
        elif kind == "model_reply" and e["http_status"] == 200:
            reply = json.loads(e["body"])
            u = reply["usage"]
            per_task[tid]["replies"] += 1
            per_task[tid]["output_tokens"] += u["completion_tokens"]
            totals["prompt"] += u["prompt_tokens"]
            totals["cached"] += u["prompt_tokens_details"]["cached_tokens"]
            if e["turn"] == 1:
                totals["first_prompt"] += u["prompt_tokens"]
                totals["first_cached"] += u["prompt_tokens_details"]["cached_tokens"]
        elif kind == "tool_start":
            per_task[tid]["tool_calls"] += 1
            if e["tool"] == "cached_queries":
                catalog.add(tid)
        elif kind == "sql_lookup" and e["role"] == "agent_sql":
            totals["db_lookups"] += 1
            totals["db_hits"] += e["outcome"] == "hit"
    kinds = ("model_request", "model_reply", "tool_start", "sql_lookup")
    settings, tasks = arrivals(paths, observe, kinds)
    if not tasks:
        return None
    rows = sorted((dict(qid=start["reference"]["qid"], status=end["status"] if end else "unfinished",
                        correct=(end["outcome"] or {}).get("correct") if end else None,
                        latency_s=task_latency(end) if end and end["status"] == "answered" else None,
                        **{key: per_task[tid][key] for key in ("replies", "output_tokens", "tool_calls")})
                   for tid, (start, end) in tasks.items()), key=lambda row: row["qid"])
    with gzip.open(output / (directory.name + ".csv.gz"), "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    answered = [r for r in rows if r["status"] == "answered"]
    times = [r["latency_s"] for r in answered]
    pct = quantiles(times, n=100, method="inclusive")
    return dict(run=directory.name, model=settings["model"], rate=settings["rate"],
                thinking=totals["thinking"], max_tokens=totals["max_tokens"],
                arrivals=len(rows), finished=sum(r["status"] != "unfinished" for r in rows),
                answered=len(answered), correct_final_sql=sum(bool(r["correct"]) for r in answered),
                correct_flags=sum(bool(r["correct"]) for r in rows), median_s=median(times),
                mean_s=mean(times), p90_s=pct[89], p95_s=pct[94], p99_s=pct[98],
                first_prefill_pct=100*totals["first_cached"]/totals["first_prompt"],
                all_prefill_pct=100*totals["cached"]/totals["prompt"],
                db_hits=totals["db_hits"], db_lookups=totals["db_lookups"],
                catalog_tasks=len(catalog), tool_calls=sum(r["tool_calls"] for r in rows),
                output_tokens=sum(r["output_tokens"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    results = [r for p in args.runs if (r := export_run(p, args.output))]
    with (args.output / "runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
