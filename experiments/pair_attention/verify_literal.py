"""Independently replay GSM8K by loading and stitching the saved raw attention matrices."""
import argparse
import json
import random
import statistics
from pathlib import Path

import torch

from cached_blocks import block_keys, cache_from_outputs, merged_outputs, native_cache, stitched_outputs
from gsm8k import synced
from run import add_rows, attend, proj, residual, rr, tv
from verify_cached_gsm8k import grade_run, jsonl, prepare_replay, read_csv, replay_groups


def audit_matrices(exp, triple, entries, group, method, out):
    """Validation outside all serving timers. The exact attention is only a reference."""
    blocks = [exp.s, *(exp.examples[i] for i in triple)]
    ids = sum(blocks, [])
    x = exp.embedding(ids)
    cos, sin = exp.rotation(range(len(ids)), x)
    mask = torch.ones(len(ids), len(ids), device=x.device, dtype=torch.bool).tril()
    stitched = [torch.cat([logits for logits, _ in b], -1).softmax(-1) for b in entries]
    outputs = stitched_outputs(entries)
    summaries = []
    for b in entries:
        summaries.append([(logits.softmax(-1) @ v.repeat_interleave(logits.size(1)//v.size(1), 1),
                           logits.logsumexp(-1)) for logits, v in b])
    compact = merged_outputs(summaries)
    records = []
    first = len(blocks[0]) + len(blocks[1])
    for index, layer in enumerate(exp.net.layers):
        q, k, v = proj(layer, x)
        probs, dense_out = attend(rr(q,cos,sin), rr(k,cos,sin), v, mask)
        start = first
        for pos in (2, 3):
            end = start + len(blocks[pos])
            true_probs = probs[0, :, start:end, :end]
            true_out = dense_out[0, :, start:end]
            actual = outputs[index, :, start-first:end-first]
            summary = compact[index, :, start-first:end-first]
            records.append(dict(group=group, method=method, segment=pos, layer=index+1,
                attention_mean_tv=tv(stitched[pos-2][index], true_probs).mean().item(),
                output_relative_l2=((actual-true_out).norm()/true_out.norm()).item(),
                merge_identity_relative_l2=((summary-actual).norm()/actual.norm()).item()))
            start = end
        x = residual(layer, x, dense_out)
    add_rows(out / "attention_by_layer.csv", records)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "data", "previous", "summary-run", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    a = parser.parse_args()
    config = json.loads((a.previous / "design.json").read_text())
    assert config == json.loads((a.summary_run / "design.json").read_text())
    exp, test, old = prepare_replay(a, config)
    compressed = {(r["method"], r["test_id"]): r for r in jsonl(a.summary_run / "responses.jsonl")}
    triples = config["triples"]
    singles = {i: native_cache(exp, exp.s + exp.examples[i]) for i in {t[0] for t in triples}}
    rng = random.Random(config["seed"])
    for layout, bank, group, triple, tasks, suffix in replay_groups(exp, config, test, a.out, "scores"):
        first = singles[triple[0]]
        ids = exp.s + exp.examples[triple[0]] + suffix
        strategies = ["adjacent", "actual"]
        rng.shuffle(strategies)
        for strategy in strategies:
            name = layout + "_" + strategy
            entries, transfer = bank.load(block_keys(exp, triple, strategy))
            # These matrices are loaded from the offline bank. No QK products are formed here.
            def build():
                return cache_from_outputs(exp, first, suffix, stitched_outputs(entries))
            build()
            for rep in range(4):
                start = synced()
                state = build()
                elapsed = synced() - start
                add_rows(a.out / "timings.csv", [dict(method=name, group=group, repetition=rep,
                    online_prefix_ms=1000*elapsed, host_to_gpu_s=transfer)])
                if rep < 3:
                    del state
            grade_run(exp, ids, state, tasks, name, group, config["max_new_tokens"], old, a.out)
            del state
            audit_matrices(exp, triple, entries, group, name, a.out)
            del entries
        print(f"{layout}: scored {group}/{len(triples)}", flush=True)
    data = jsonl(a.out / "responses.jsonl")
    times = read_csv(a.out, "timings.csv")
    methods = sorted({row["method"] for row in data})
    assert len(methods) == 4 and len(data) == 4 * len(config["test_ids"])
    stats = {}
    for method in methods:
        rows = [r for r in data if r["method"] == method]
        assert sorted(r["test_id"] for r in rows) == sorted(config["test_ids"])
        stats[method] = dict(total=len(rows), correct=sum(r["correct"] for r in rows),
            relaxed_correct=sum(r["relaxed_correct"] for r in rows),
            old_text_matches=sum(r["same_previous_text"] for r in rows),
            old_answer_matches=sum(r["same_previous_answer"] for r in rows),
            compressed_text_matches=sum(r["response"] == compressed[method,r["test_id"]]["response"] for r in rows),
            compressed_answer_matches=sum(r["answer"] == compressed[method,r["test_id"]]["answer"] for r in rows),
            wins_vs_exact=sum(r["correct"] and not compressed["exact",r["test_id"]]["correct"] for r in rows),
            losses_vs_exact=sum(not r["correct"] and compressed["exact",r["test_id"]]["correct"] for r in rows),
            median_online_prefix_ms=statistics.median(float(r["online_prefix_ms"]) for r in times if r["method"] == method))
    (a.out / "summary.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
