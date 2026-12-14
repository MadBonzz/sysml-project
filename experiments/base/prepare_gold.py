"""Materialize the first W3 references on CPU, before either timed GPU run."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile


from inputs import database, database_stamp as database_stamp, snapshots, stream_hash, tasks


def prepare(stream, db_root, n, tools, out):
    records = tasks(stream, n)
    digest, stamps = stream_hash(stream), snapshots(records, db_root)
    entries, by_sql = {}, {}
    for r in records:
        db = str(database(db_root, r).resolve(strict=True))
        key = (db, r["gold_sql"])
        if key not in by_sql:
            columns, rows, _, err, detail = tools.run_query(db, key[1], timeout=300, max_rows=1000)
            if err or len(rows) > 1000:
                raise ValueError(f"{r['qid']} reference execution failed: {err} {detail}")
            by_sql[key] = columns, rows
        columns, rows = by_sql[key]
        if tools.canon(rows) != r["gold_rows"]:
            raise ValueError(f"{r['qid']} reference differs from the W3 gold rows on {db}")
        entries[r["qid"]] = dict(columns=columns, rows=rows)
    payload = dict(stream_sha256=digest, databases=stamps, entries=entries)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=out.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(payload, f, default=str, allow_nan=False)
            f.close()
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"Verified {n} task references from {len(by_sql)} distinct database/SQL pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("stream", "db-root", "agent-dir", "out"):
        parser.add_argument("--"+arg, required=True, type=Path)
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()
    sys.path.insert(0, str(args.agent_dir.resolve()))
    import tools_duckdb
    prepare(args.stream, args.db_root, args.n, tools_duckdb, args.out)
