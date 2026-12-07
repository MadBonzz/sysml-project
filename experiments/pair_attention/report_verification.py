"""Build the per-question audit and human-readable result from completed GPU runs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from verify_cached_gsm8k import jsonl, read_csv


LABELS = {"bare_adjacent":"Bare, one entry per pair", "bare_actual":"Bare, actual gap",
          "anchored_adjacent":"System-anchored, one entry per pair",
          "anchored_actual":"System-anchored, actual gap"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "compact", "literal"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    raw = json.loads((a.literal/"summary.json").read_text())
    compact = json.loads((a.compact/"summary.json").read_text())
    recorded = {(r["method"],r["test_id"]):r for r in jsonl(a.literal/"responses.jsonl")}
    small = {(r["method"],r["test_id"]):r for r in jsonl(a.compact/"responses.jsonl")}
    historic = {(r["mode"],r["test_id"]):r for r in jsonl(a.previous/"responses.jsonl")}
    matrix = read_csv(a.literal,"attention_by_layer.csv")
    offline = read_csv(a.literal,"offline.csv")
    assert len(matrix) == len(raw) * 15 * 2 * 28
    assert len(recorded) == 480 and len(small) == 720
    evidence = []
    for (method,i), row in recorded.items():
        old = historic[method.split("_")[0],i]
        reference = small["exact",i]
        other = small[method,i]
        evidence.append(dict(method=method,test_id=i,question=old["question"],gold=row["gold"],
            old=old["answer"],full=reference["answer"],literal=row["answer"],compact=other["answer"],
            literal_correct=row["correct"],old_correct=old["correct"],exact_correct=reference["correct"],
            literal_matches_old_text=row["response"]==old["response"],
            literal_matches_compact_text=row["response"]==other["response"]))
    audit = a.literal/"per_question_audit.csv"
    with audit.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(evidence[0]))
        writer.writeheader()
        writer.writerows(evidence)
    lines = ["# GSM8K verification with cached pair attention matrices", "",
        "All arms used the original 120 test questions, the same training examples, Qwen3-0.6B in FP32, "
        "greedy decoding in non-thinking mode, and a 192-token generation cap. The strict grade compares "
        "the marked final number with the GSM8K gold number. Each arm generated its complete responses independently.",
        "", "| Pair context and position policy | Previous correct | Literal matrix correct | Compact cache correct | "
        "Literal responses identical to old | Literal numeric answers identical to old | "
        "Literal responses identical to compact | Wins / losses against full |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    methods = compact["methods"]
    for name, label in LABELS.items():
        r = raw[name]
        lines.append(f"| {label} | {methods[name]['previous_correct']} | {r['correct']} | {methods[name]['correct']} | "
                     f"{r['old_text_matches']}/120 | {r['old_answer_matches']}/120 | {r['compressed_text_matches']}/120 | "
                     f"{r['wins_vs_exact']} / {r['losses_vs_exact']} |")
    lines.extend(["", f"Full attention scored {methods['exact']['correct']}/120. "
        f"Concatenating independently prepared system-conditioned segment caches scored {methods['singleton']['correct']}/120.",
        "", "## What was stored", "",
        "The literal arm stored one unnormalized score matrix and the matching value vectors per pair and layer offline. "
        "At request time it concatenated the appropriate matrices, applied a single softmax across the full row, and multiplied "
        "by the matching values. The compact arm stored each pair's locally weighted value vector and log-sum-exp instead. "
        "It combined those with a weighted sum. Both arms used a cached exact system-plus-first-example prefix. "
        "The remaining example tokens still require their per-layer residual, feed-forward and KV computations.",
        "", "The one-entry strategy uses the spacing from the pair prefill. Actual-gap entries use the displacement "
        "of the two segments in the assembled prompt. This requires more precomputed entries. All entries were built "
        "before the questions were served using only training demonstrations and token lengths. The offline banks were "
        "written to local scratch. Only the active entries for a triple were staged in GPU memory for the online timing.",
        "", "## Numerical verification", "",
        "| Pair context | Worst layer relative K / V error against original at actual gap | "
        "Largest first-token distribution TV across 120 questions | First-token choices matching original |",
        "|---|---:|---:|---:|"])
    for name, d in compact["diagnostics"].items():
        lines.append(f"| {name} | {d['max_key_relative_l2']:.3g} / {d['max_value_relative_l2']:.3g} | "
                     f"{d['max_first_token_tv']:.3g} | {d['first_token_argmax_matches']}/120 |")
    lines.extend(["", "Across both position policies and both layouts, the largest relative L2 difference "
        f"between literal and compact attention outputs for the same offline scores was "
        f"{max(float(r['merge_identity_relative_l2']) for r in matrix):.3g} "
        "(15 triples, two reconstructed segments and 28 layers).",
        "", "## Request-time measurement", "",
        "| Method | Hot prefix assembly, median ms | Assembly plus host-to-GPU transfer, median ms | Offline pair bank, GiB |",
        "|---|---:|---:|---:|",
        f"| Full attention with cached system and first example | {methods['exact']['median_online_prefix_ms']:.1f} | — | — |"])
    literal_times = read_csv(a.literal, "timings.csv")
    compact_times = read_csv(a.compact, "prefix_timings.csv")
    host_load = {(r["method"],r["group"]):float(r["host_to_gpu_s"])
                 for r in read_csv(a.compact, "load.csv")}
    compact_offline = read_csv(a.compact, "offline.csv")
    for name,label in LABELS.items():
        o = next(r for r in offline if r["layout"]+"_"+r["positions"] == name)
        c = next(r for r in compact_offline if r["layout"]+"_"+r["positions"] == name)
        literal_total = median(float(r["online_prefix_ms"])+1000*float(r["host_to_gpu_s"])
                               for r in literal_times if r["method"] == name)
        compact_total = median(float(r["online_prefix_ms"])+1000*host_load[name,r["group"]]
                               for r in compact_times if r["method"] == name)
        lines.append(f"| {label}, literal | {raw[name]['median_online_prefix_ms']:.1f} | {literal_total:.1f} | {int(o['bytes'])/2**30:.2f} |")
        lines.append(f"| {label}, compact | {methods[name]['median_online_prefix_ms']:.1f} | {compact_total:.1f} | {int(c['bytes'])/2**30:.2f} |")
    lines.extend(["", "Timings cover prefix KV assembly after staging and before reading a question. "
        "The transfer column adds the separately measured same-group host-to-GPU staging time and excludes disk reads. "
        "The full-attention and compact-cache builds were timed in interleaved order with four repetitions "
        "per group on the same local GPU. The literal scores were timed in a separate pass. The original "
        "82 and 133 ms used a different baseline that rebuilt the system and first example. The raw timing "
        "files give separate measurements for cache preparation, data transfer, and generation.",
        "", "The per-question audit includes all numeric answers. The two responses.jsonl files contain complete model text. "
        "The attention_by_layer.csv file contains attention and output errors against a fresh dense causal prefill."])
    (a.literal/"VERIFICATION.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
