"""Shared benchmark snapshot and workload checks."""
import hashlib
from itertools import islice
import json
from pathlib import Path


def tasks(stream, count):
    with Path(stream).open("rb") as source:
        rows = [json.loads(line) for line in islice((line for line in source if line.strip()), count)]
    if len(rows) != count or len({row["qid"] for row in rows}) != count:
        raise ValueError(f"Expected {count} different task IDs in {stream}")
    return rows


def database(root, row):
    return root / row["bench"] / f"{row['tenant']}.duckdb" if root else Path(row["db_path"])


def database_stamp(path):
    info = Path(path).stat()
    return [info.st_size, info.st_mtime_ns]


def snapshots(rows, root=None):
    paths = {database(root, row).resolve(strict=True) for row in rows}
    return {str(path): database_stamp(path) for path in sorted(paths)}


def stream_hash(stream):
    with Path(stream).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def gold_entries(file, rows, digest, root=None):
    bank = json.loads(Path(file).read_bytes())
    entries = bank["entries"]
    if (bank["stream_sha256"] != digest or set(entries) != {row["qid"] for row in rows}
            or bank["databases"] != snapshots(rows, root)):
        raise ValueError("Gold reference file does not match this stream prefix and database snapshot")
    return entries
