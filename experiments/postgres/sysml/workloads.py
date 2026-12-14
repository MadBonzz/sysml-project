"""Trace sources; no cache hints or future events are exposed to a policy."""

import json
import math
import random
import re
from .common import ROOT

BENCH = ROOT.parents[1] / "vendor/benchbase"
PROC = BENCH / "src/main/java/com/oltpbenchmark/benchmarks/chbenchmark/queries"


def ch_query(number):
    src = (PROC / f"Q{number}.java").read_text(encoding="utf8")
    body = re.search(r"new SQLStmt\s*\((.*?)\);", src, re.S)
    if not body:
        raise ValueError(f"unrecognized BenchBase Q{number} template")
    literals = re.findall(r'"(?:\\.|[^"\\])*"', body.group(1))
    if not literals or re.sub(r'"(?:\\.|[^"\\])*"|\s|\+', "", body.group(1)):
        raise ValueError(f"BenchBase Q{number} requires a dialect adapter")
    return "".join(map(json.loads, literals))


def generate(
    n,
    seed,
    clients,
    write,
    skew,
    repetition,
    locality,
    pattern,
    mix,
    rate,
    variation=0,
    write_column="mixed",
):
    if clients < 1 or n < 1 or not 0 <= write <= 1 or rate <= 0 or skew < 0:
        raise ValueError("invalid workload parameters")
    rng = random.Random(seed)
    write_count = round(n * write)
    boundaries = list(range(0, n, 40)) if pattern == "burst" else []
    reserved = set(rng.sample(boundaries, min(write_count, len(boundaries))))
    writes = reserved | set(
        rng.sample(
            [i for i in range(n) if i not in reserved], write_count - len(reserved)
        )
    )
    domain = {"low": 10000, "medium": 1000, "high": 50}[repetition]
    keys = list(range(1, domain + 1))
    weights = [1 / (k**skew) for k in keys]
    import itertools, bisect

    cum = list(itertools.accumulate(weights))
    sqls = {i: ch_query(i) for i in (1, 6, 14)}
    analytical = {"cheap": 0.02, "mixed": 0.20, "expensive": 0.75, "disagreement": 0.08}[mix]
    at = previous = 0.0
    for i in range(n):
        at += rng.expovariate(rate)
        k = keys[bisect.bisect_left(cum, rng.random() * cum[-1])]
        if pattern == "shift" and i >= n // 2:
            k = 1 + (k - 1 + domain // 2) % domain
        burst = pattern == "burst" and i % 40 < clients
        if burst:
            k = 1 + (i // 40) % domain
        # Burst timestamps can round down. Send the trace in schedule order.
        previous = max(previous, math.floor(at * 10) / 10 if burst else at)
        base = {
            "id": str(i),
            "client": i % clients,
            "at": previous,
            "database": "chbenchmark",
            "scope": "shared",
            "source": "controlled-ch",
        }
        if i in writes:
            k = k if locality == "hot" else rng.randint(1, 100000)
            # The draw is part of the seeded schedule even for a fixed column.
            column = {
                "referenced": "s_quantity",
                "unreferenced": "s_ytd",
                "mixed": rng.choice(["s_quantity", "s_ytd"]),
            }[write_column]
            if write_column == "mixed" and not burst and rng.random() < 0.20:
                label = "controlled-orderline-update"
                sql = "UPDATE order_line SET ol_amount=ol_amount+0.01 WHERE ol_w_id=1 AND ol_d_id=1 AND ol_o_id=$1"
                params = [1 + (k - 1) % 3000]
            else:
                label = "controlled-stock-update"
                sql = f"UPDATE stock SET {column}={column}+1 WHERE s_w_id=1 AND s_i_id=$1"
                params = [k]
        else:
            p = rng.random()
            if mix == "disagreement" and p < analytical:
                sql = (
                    "SELECT sum(ol_amount) AS total FROM order_line WHERE ol_i_id >= $1"
                )
                params = [rng.randint(1, 100000)]
                label = "controlled-expensive-long-tail"
            elif mix == "disagreement":
                sql = "SELECT i_price FROM item WHERE i_id=$1"
                params = [1 + k % 5]
                label = "controlled-cheap-hot"
            elif p < analytical:
                q = rng.choice([1, 6, 14])
                sql = sqls[q]
                params = []
                label = f"BenchBase-Q{q}"
            elif p < analytical + (1 - analytical) * 0.12:
                sql = "SELECT sum(s_quantity) AS units FROM stock WHERE s_i_id >= $1"
                params = [k]
                label = "controlled-range"
            elif p < analytical + (1 - analytical) * 0.22:
                sql = "SELECT i_price,s_quantity FROM item JOIN stock ON i_id=s_i_id WHERE i_id=$1 AND s_w_id=1"
                params = [k]
                label = "controlled-join"
            else:
                sql = "SELECT s_quantity FROM stock WHERE s_i_id=$1"
                params = [k]
                label = "controlled-point"
            if rng.random() < variation:
                sql = sql.replace("SELECT ", "select\n  ", 1)
        yield {**base, "params": params, "kind": "write" if i in writes else "read",
               "template": label, "sql": sql}
