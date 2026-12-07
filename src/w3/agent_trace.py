"""Stream the agent events used by W3's replay reports."""
import json


def records(paths, kinds):
    markers = tuple(f'"event":"{kind}"'.encode() for kind in kinds)
    for path in paths:
        with path.open("rb") as stream:
            for line in stream:
                if line.endswith(b"\n") and any(marker in line[:200] for marker in markers):
                    yield json.loads(line)


def task_latency(event):
    return (event["last_reply_ns"] - event["arrival_ns"]) / 1e9
