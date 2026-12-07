"""Export each recorded W3 arrival, its terminal SQL outcome and per-turn measurements."""
import argparse
import csv
import gzip
import json
from pathlib import Path

from agent_trace import records, task_latency


def export(directory, destination, metrics):
    shards = sorted(directory.glob("agents-*.jsonl"))
    if not shards:
        return
    tasks = {}
    for e in records(shards, ("arrival", "task_end")):
        tid = e["task_id"]
        if e["event"] == "arrival":
            if tid in tasks:
                raise ValueError(f"Duplicate arrival in {directory}: {tid}")
            tasks[tid] = dict(task_id=tid, qid=e["reference"]["qid"], status="unfinished")
        else:
            row = tasks[tid]
            if "turns" in row:
                raise ValueError(f"Duplicate outcome in {directory}: {tid}")
            row.update({k: e.get(k) for k in
                        ("status", "worker", "turns", "outcome", "arrival_ns", "last_reply_ns", "done_ns")})
    if not tasks:
        return
    with gzip.open(destination / f"{directory.name}.jsonl.gz", "wt", encoding="utf-8") as out:
        for row in tasks.values():
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
    with gzip.open(metrics / f"{directory.name}.csv.gz", "wt", newline="") as out:
        fields = ["qid", "status", "worker", "correct_final_sql", "latency_s", "turns",
                  "prompt_tokens", "output_tokens", "cached_tokens", "db_wall_s", "db_queue_s",
                  "final_sql"]
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for row in tasks.values():
            outcome = row.get("outcome") or {}
            turns = row.get("turns") or []
            answered = row["status"] == "answered"
            public = dict(qid=row["qid"], status=row["status"], worker=row.get("worker"),
                          correct_final_sql=int(answered and bool(outcome.get("correct"))),
                          latency_s=task_latency(row) if answered else None,
                          turns=len(turns) if "turns" in row else None,
                          db_wall_s=outcome.get("db_wall_s"), db_queue_s=outcome.get("db_queue_s"),
                          final_sql=outcome.get("pred_sql") if answered else None)
            for field in ("prompt_tokens", "output_tokens", "cached_tokens"):
                if turns and all(t.get(field) is not None for t in turns):
                    public[field] = sum(t[field] for t in turns)
            writer.writerow(public)
    return dict(run=directory.name, arrivals=len(tasks),
                terminal=sum("turns" in r for r in tasks.values()),
                answered=sum(r["status"] == "answered" for r in tasks.values()),
                correct_final_sql=sum(r["status"] == "answered" and bool((r["outcome"] or {}).get("correct"))
                                      for r in tasks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = args.output / "metrics"
    metrics.mkdir(exist_ok=True)
    rows = [row for path in sorted(args.traces.iterdir()) if (row := export(path, args.output, metrics))]
    with (args.output / "index.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
