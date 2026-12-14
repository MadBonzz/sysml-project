"""Post-run specialization, routing, SQL reuse and token acceptance by assignment window."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np


def events(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def ratio(a, b):
    return a / b if b else None


def percentiles(values):
    return (float(x) for x in np.percentile(values, (50, 95))) if values else (None, None)


def cosine_groups(groups, vectors):
    sums, sizes, within, between = [], [], [0.0, 0], [0.0, 0]
    matrix = [[None] * 4 for _ in groups]
    for worker, group in enumerate(groups):
        n = len(group)
        total = vectors[group].sum(axis=0)
        # Sum over distinct pairs of normalized vectors; diagonal self-matches are excluded.
        if n > 1:
            pair_sum = (float(total @ total) - float(np.square(vectors[group]).sum())) / 2
            within[0] += pair_sum
            within[1] += n * (n - 1) // 2
            matrix[worker][worker] = pair_sum / (n * (n - 1) // 2)
        for j, (other, size) in enumerate(zip(sums, sizes)):
            pair_sum = float(total @ other)
            matrix[worker][j] = matrix[j][worker] = ratio(pair_sum, n * size)
            between[0] += pair_sum
            between[1] += n * size
        sums.append(total)
        sizes.append(n)
    return dict(
        sizes=sizes,
        mean_cosine_by_worker_pair=matrix,
        within=ratio(*within),
        across=ratio(*between),
        within_pairs=within[1],
        across_pairs=between[1],
    )


def analyze(directory, width):
    routes, refs, profile_init, completions = {}, {}, {}, {}
    raw = defaultdict(Counter)
    last_catalog = {}
    model_turns, external, engine_map = {}, {}, {}
    size = 64
    policy = "semantic"  # Earlier traces predate the random baseline.
    baseline_embeddings = {}
    for path in sorted(directory.glob("*.jsonl")):
        if path.name.startswith(("engine-", "results-")):
            continue
        for e in events(path):
            kind, task = e["event"], e.get("task_id")
            if kind == "experiment":
                policy = e.get("assignment_policy", "semantic")
            elif kind == "dispatch_embedding":
                baseline_embeddings[task] = e["embedding"]
            elif kind == "router_config":
                size = e["history_size"]
            elif kind == "profiles_initialized":
                profile_init[e["at_route"]] = e["profile_routes"]
            elif kind == "assignment":
                if e["route"] in routes:
                    raise ValueError("Multiple router sessions in one directory")
                routes[e["route"]] = e
            elif kind == "arrival":
                refs[task] = e["reference"]
            elif kind == "task_end":
                completions[task] = e
            elif kind == "tool_start":
                raw[task]["tool." + e["tool"]] += 1
            elif kind in ("dispatch_catalog", "catalog_lookup"):
                last_catalog[task] = {item["source"] for item in e["selected"]}
                if kind == "dispatch_catalog":
                    raw[task].update(dispatch_lookups=1, dispatch_examples=len(e["selected"]),
                                     dispatch_retrieval_ns=e["retrieval_ns"])
                else:
                    raw[task].update(catalog_calls=1, catalog_candidates=e["candidate_count"],
                                     catalog_shown=len(e["selected"]), catalog_chars=e["response_chars"],
                                     catalog_ns=e["retrieval_ns"])
            elif kind == "sql_lookup":
                raw[task][e["role"] + "." + e["outcome"]] += 1
                if task in last_catalog and e["role"] == "agent_sql" and e["outcome"] in ("hit", "coalesced"):
                    raw[task]["reuse_after_catalog"] += 1
                    raw[task]["reuse_shown_in_last_catalog"] += e["source"] in last_catalog[task]
            elif kind == "model_request":
                model_turns[e["request_id"]] = task
                raw[task]["model_requests"] += 1
            elif kind == "model_reply" and e["http_status"] == 200:
                body = json.loads(e["body"])
                external[body["id"]] = task
                usage = body.get("usage") or {}
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                if cached is not None and usage.get("prompt_tokens") is not None:
                    raw[task].update(kv_cached=cached, kv_prompt=usage["prompt_tokens"], kv_reported_turns=1)
    if not routes or sorted(routes) != list(range(1, len(routes) + 1)):
        raise ValueError("Missing routing decisions")
    engines = list(directory.glob("engine-*.jsonl"))
    linked_replies = set()
    for path in engines:
        for e in events(path):
            if e["event"] == "engine_request":
                req = e["request_id"]
                task = external.get(req) or model_turns.get(req.removeprefix("chatcmpl-"))
                if task:
                    engine_map[e["engine_id"]] = task
                    linked_replies.add(req)
    unmatched = 0
    proposal_workers = set()
    for path in engines:
        for e in events(path):
            if e["event"] == "suffix_proposal":
                proposal_workers.add(e["worker"])
            if e["event"] == "suffix_verified":
                task = engine_map.get(e["engine_id"])
                if task is None:
                    unmatched += 1
                else:
                    raw[task].update(
                        verified_steps=1, drafts=e["drafted"] - e["invalid"], accepted=e["accepted"]
                    )
    vectors, vector_indices = [], {}
    for i in sorted(routes):
        e = routes[i]
        vector = e.get("embedding", baseline_embeddings.get(e["task_id"]))
        if vector is not None:
            vector_indices[i] = len(vectors)
            vectors.append(vector)
    matrix = np.asarray(vectors, dtype=np.float64) if vectors else np.empty((0, 0))
    windows = []
    for start in range(1, len(routes) + 1, width):
        end = min(start + width - 1, len(routes))
        groups = [[] for _ in range(4)]
        counts = [Counter() for _ in groups]
        latency, random_dispatch, templates = [], [], [Counter() for _ in groups]
        for index in range(start, end + 1):
            e = routes[index]
            task, w = e["task_id"], e["worker"]
            if index in vector_indices:
                groups[w].append(vector_indices[index])
            counts[w].update(raw[task])
            counts[w]["assigned"] += 1
            if e.get("ranked"):
                counts[w]["top_choice"] += int(e["ranked"][0] == w)
            if task in completions:
                counts[w]["terminal"] += 1
                counts[w]["correct"] += bool((completions[task].get("outcome") or {}).get("correct"))
            templates[w][refs.get(task, {}).get("template_id", "unknown")] += 1
            if "router_ms" in e:
                latency.append(e["router_ms"])
            if "dispatch_ns" in e:
                random_dispatch.append(e["dispatch_ns"] / 1e6)
        e = routes[end]
        profile_similarity = None
        if policy == "semantic":
            profiles = [list(x) for x in profile_init.get(end, e["profile_routes_before"])]
            if e["profile_appended"]:
                w = e["worker"]
                profiles[w] = (profiles[w] + [end])[-size:]
            profile_similarity = cosine_groups([[vector_indices[i] for i in group] for group in profiles], matrix)
        workers = []
        for c, t in zip(counts, templates):
            eligible = sum(c["agent_sql." + k] for k in ("hit", "coalesced", "miss"))
            workers.append(
                dict(
                    raw=dict(c),
                    templates=dict(t),
                    eligible_sql_hit_rate=ratio(c["agent_sql.hit"], eligible),
                    coalescing_rate=ratio(c["agent_sql.coalesced"], eligible),
                    catalog_mean_chars=ratio(c["catalog_chars"], c["catalog_calls"]),
                    catalog_mean_retrieval_ms=ratio(c["catalog_ns"] / 1e6, c["catalog_calls"]),
                    reuse_shown_fraction=ratio(c["reuse_shown_in_last_catalog"], c["reuse_after_catalog"]),
                    kv_prompt_hit_fraction=ratio(c["kv_cached"], c["kv_prompt"]),
                    suffix_acceptance=ratio(c["accepted"], c["drafts"]),
                )
            )
        rt50, rt95 = percentiles(latency)
        rd50, rd95 = percentiles(random_dispatch)
        windows.append(dict(first=start, last=end, workers=workers, routed_questions=cosine_groups(groups, matrix),
                            routing_profiles_at_end=profile_similarity, router_ms_p50=rt50, router_ms_p95=rt95,
                            random_dispatch_ms_p50=rd50, random_dispatch_ms_p95=rd95))
    return dict(
        window_size=width,
        assignment_count=len(routes), assignment_policy=policy, embeddings_logged=len(vectors),
        unmatched_verification_events=unmatched,
        model_replies=len(external),
        model_replies_without_engine_id=len(external.keys() - linked_replies),
        engine_requests_joined=len(engine_map),
        workers_with_proposals=sorted(proposal_workers),
        windows=windows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.window < 1:
        p.error("--window must be positive")
    report = json.dumps(analyze(args.directory, args.window), indent=2)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
