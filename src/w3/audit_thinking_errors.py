"""Reproducible 0-GPU error audit over W3 task-outcome JSONL.GZ files."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

DEFAULT_OUTCOMES_DIR = Path("/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k/task-outcomes")
TRACKED_TENANTS = ("tpcds_sf10", "tpch_sf100", "tpch_sf10")
BUCKETS = (
    "correct",
    "no_answer",
    "timeout",
    "no_such_column",
    "no_such_table",
    "syntax",
    "operational",
    "wrong_rows_or_empty",
)
FIXABLE_BUCKETS = ("no_such_column", "no_such_table", "syntax", "operational")


def _unwrap(record: dict) -> dict:
    outcome = record.get("outcome")
    if isinstance(outcome, dict):
        merged = dict(record)
        merged.update(outcome)
        return merged
    return record


def classify_record(record: dict) -> str:
    """Classify one task-outcome record into a mutually exclusive bucket."""
    rec = _unwrap(record)
    if rec.get("correct_final_sql") or rec.get("correct"):
        return "correct"
    sql = (rec.get("pred_sql") or rec.get("final_sql") or "").strip()
    status = str(rec.get("status") or "")
    if not sql or (status.startswith(("llm_error", "exception", "cancelled", "max_turns")) and not sql):
        return "no_answer"
    pred_error = str(rec.get("pred_error") or "").strip()
    if pred_error:
        err = pred_error.lower()
        if "timeout" in err or "interrupt" in err:
            return "timeout"
        if "no_such_column" in err or ("column" in err and ("not found" in err or "does not have" in err)):
            return "no_such_column"
        if "no_such_table" in err or ("table" in err and ("does not exist" in err or "not found" in err)):
            return "no_such_table"
        if "syntax" in err or "parser" in err:
            return "syntax"
        return "operational"
    return "wrong_rows_or_empty"


def audit_file(path: Path) -> dict:
    """Aggregate error buckets and per-tenant fixable counts for one .jsonl.gz file."""
    counts = Counter()
    fixable_by_tenant = Counter({t: 0 for t in TRACKED_TENANTS})
    total = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            record = _unwrap(json.loads(line))
            total += 1
            bucket = classify_record(record)
            counts[bucket] += 1
            if bucket in FIXABLE_BUCKETS:
                tenant = str(record.get("tenant") or record.get("db") or "unknown")
                fixable_by_tenant[tenant] += 1
    stem = path.name[:-9] if path.name.endswith(".jsonl.gz") else path.stem
    fixable = sum(counts[b] for b in FIXABLE_BUCKETS)
    return {
        "run": stem,
        "path": str(path),
        "total": total,
        "accuracy_pct": round(100.0 * counts["correct"] / total, 2) if total else 0.0,
        **{b: counts[b] for b in BUCKETS},
        "fixable_sql_errors": fixable,
        "fixable_by_tenant": dict(sorted(fixable_by_tenant.items())),
    }


def resolve_files(outcomes_dir: Path, runs_arg: str | None) -> list[Path]:
    if runs_arg:
        files = []
        for raw in runs_arg.split(","):
            stem = raw.strip()
            if not stem:
                continue
            name = stem if stem.endswith(".jsonl.gz") else f"{stem}.jsonl.gz"
            path = outcomes_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"Outcome file not found: {path}")
            files.append(path)
        return files
    return sorted(outcomes_dir.glob("*.jsonl.gz"))


def format_markdown(summaries: list[dict]) -> str:
    headers = [
        "Run",
        "Total",
        "Correct",
        "Acc%",
        "NoAns",
        "Timeout",
        "NoCol",
        "NoTbl",
        "Syntax",
        "Oper",
        "Fixable",
        "WrongRows",
        "Fixable (tpcds_sf10 / tpch_sf100 / tpch_sf10)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 2) + ["---"]) + " |",
    ]
    for s in summaries:
        bt = s["fixable_by_tenant"]
        tenant_str = " / ".join(str(bt.get(t, 0)) for t in TRACKED_TENANTS)
        row = [
            s["run"],
            str(s["total"]),
            str(s["correct"]),
            f"{s['accuracy_pct']:.2f}",
            str(s["no_answer"]),
            str(s["timeout"]),
            str(s["no_such_column"]),
            str(s["no_such_table"]),
            str(s["syntax"]),
            str(s["operational"]),
            str(s["fixable_sql_errors"]),
            str(s["wrong_rows_or_empty"]),
            tenant_str,
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcomes-dir", type=Path, default=DEFAULT_OUTCOMES_DIR)
    parser.add_argument("--runs", default=None, help="Optional comma-separated run stems")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    files = resolve_files(args.outcomes_dir, args.runs)
    if not files:
        raise SystemExit(f"No .jsonl.gz files found in {args.outcomes_dir}")

    summaries = [audit_file(path) for path in files]
    md = format_markdown(summaries)
    print(md, end="")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "run", "total", "correct", "accuracy_pct", *BUCKETS[1:], "fixable_sql_errors",
            *(f"fixable_{t}" for t in TRACKED_TENANTS),
        ]
        with args.out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for s in summaries:
                row = {k: s[k] for k in fieldnames if k in s}
                for t in TRACKED_TENANTS:
                    row[f"fixable_{t}"] = s["fixable_by_tenant"].get(t, 0)
                writer.writerow(row)


if __name__ == "__main__":
    main()
