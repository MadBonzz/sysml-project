"""Stream the agent events used by W3's replay reports."""
import json


def records(paths, kinds):
    markers = tuple(f'"event":"{kind}"'.encode() for kind in kinds) if kinds else ()
    for path in paths:
        with path.open("rb") as stream:
            for line in stream:
                if not markers or line.endswith(b"\n") and any(marker in line[:200] for marker in markers):
                    yield json.loads(line)


def arrivals(paths, observe=None, kinds=()):
    """Return the run settings and one arrival/terminal pair per task in arrival order."""
    settings, tasks = {}, {}
    for event in records(paths, ("experiment", "arrival", "task_end", *kinds) if kinds is not None else None):
        kind, tid = event["event"], event.get("task_id")
        if kind == "experiment":
            settings = event
        elif kind == "arrival":
            if tid in tasks:
                raise ValueError(f"Duplicate arrival: {tid}")
            tasks[tid] = event, None
        elif kind == "task_end":
            start, end = tasks[tid]
            if end is not None:
                raise ValueError(f"Duplicate outcome: {tid}")
            tasks[tid] = start, event
        elif observe:
            observe(event)
    return settings, tasks


def task_latency(event):
    return (event["last_reply_ns"] - event["arrival_ns"]) / 1e9
