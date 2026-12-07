"""Replay the saved GSM8K design with actual GPU-resident pair-result lookups."""
import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import tempfile
from pathlib import Path

import torch
from transformers import DynamicCache

from cached_blocks import BlockBank, assembled_cache, block_keys, independent_cache, native_cache
from gsm8k import SYSTEM, generate, grade, prefix, synced
from run import Experiment, add_rows


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def prepare_replay(args, config):
    assert (args.model / "REVISION").read_text().strip() == config["model_revision"]
    train, test = (jsonl(args.data / f"{split}.jsonl") for split in ("train", "test"))
    examples = [(train[i]["question"], re.sub(r"<<[^<>]*>>", "", train[i]["answer"]))
                for i in config["train_ids"]]
    old = {(row["mode"], row["test_id"]): row for row in jsonl(args.previous / "responses.jsonl")}
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("Use a fresh output directory")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    exp = Experiment(args.model, dict(system=SYSTEM, examples=examples, probes=[]), "bare")
    (args.out / "design.json").write_text(json.dumps(config, indent=2))
    return exp, test, old


def replay_groups(exp, config, test, out, representation):
    triples = config["triples"]
    prefill_column = ("context_prefills" if representation == "scores" else "union_pair_or_single_prefills")
    for layout in ("bare", "anchored"):
        exp.layout = layout
        with tempfile.TemporaryDirectory(dir=out) as scratch:
            bank = BlockBank(scratch, representation)
            start = synced()
            contexts = bank.build(exp, triples)
            offline = synced() - start
            for strategy in ("adjacent", "actual"):
                keys = {key for triple in triples for block in block_keys(exp, triple, strategy) for key in block}
                add_rows(out / "offline.csv", [dict(layout=layout, positions=strategy, entries=len(keys),
                    bytes=sum(bank.entries[key][1] for key in keys), union_build_s=offline,
                    **{prefill_column: contexts})])
            print(f"{layout}: built {representation} pair results in {offline:.1f}s", flush=True)
            for group, triple in enumerate(triples, 1):
                ids = config["test_ids"][(group - 1) * 8:group * 8]
                tasks = [(i, test[i]["question"], grade(test[i]["answer"])[0]) for i in ids]
                suffix = exp.examples[triple[1]] + exp.examples[triple[2]]
                yield layout, bank, group, triple, tasks, suffix


def next_token(exp, past, question):
    ids = exp.tok.encode("<|im_start|>user\n" + question
                         + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                         add_special_tokens=False)
    state = DynamicCache.from_legacy_cache(tuple(past))
    out = exp.lm(input_ids=torch.tensor([ids], device="cuda"), past_key_values=state)
    return out.logits[0, -1].softmax(-1)


def validate(exp, triple, layout, new_state, questions, out, group):
    exp.prepare([triple])
    _, old_state, _ = prefix(exp, triple, "pair")
    exp.cache.clear()
    layers = []
    for idx, (old_layer, new_layer) in enumerate(zip(old_state, new_state)):
        row = dict(layout=layout, group=group, layer=idx + 1)
        for name, old, new in zip(("key", "value"), old_layer, new_layer):
            row[name + "_relative_l2"] = ((old - new).norm() / old.norm()).item()
            row[name + "_max_abs"] = (old - new).abs().max().item()
        layers.append(row)
    add_rows(out / "kv_equivalence.csv", layers)
    checks = []
    for index, question in questions:
        old = next_token(exp, old_state, question)
        new = next_token(exp, new_state, question)
        checks.append(dict(group=group, layout=layout, test_id=index,
                           tv=0.5 * (old - new).abs().sum().item(),
                           old_top=old.argmax().item(), new_top=new.argmax().item()))
    add_rows(out / "next_token_equivalence.csv", checks)


def bench(builders, rng, out, group, layout):
    # All comparisons have an identical hot S+first-segment cache. Both the exact
    # and approximate arms materialize a complete prefix KV for native generation.
    for builder in builders.values():
        builder()
    synced()
    times = []
    for repetition in range(4):
        names = list(builders)
        rng.shuffle(names)
        for name in names:
            start = synced()
            kv = builders[name]()
            elapsed = synced() - start
            times.append(dict(layout=layout, group=group, method=name,
                              repetition=repetition, online_prefix_ms=1000 * elapsed))
            del kv
    add_rows(out / "prefix_timings.csv", times)


def grade_run(exp, prefix_ids, state, tasks, name, group, max_tokens, old, out):
    responses, duration = generate(exp, prefix_ids, state, [q for _, q, _ in tasks], max_tokens)
    with (out / "responses.jsonl").open("a", encoding="utf-8") as stream:
        for (test_id, _, gold), (tokens, eos) in zip(tasks, responses):
            text = exp.tok.decode(tokens, skip_special_tokens=True)
            answer, relaxed = grade(text)
            previous_name = name.split("_")[0]
            prior = old.get((previous_name, test_id))
            row = dict(group=group, method=name, test_id=test_id, gold=gold, answer=answer,
                       relaxed_answer=relaxed, correct=answer == gold, relaxed_correct=relaxed == gold,
                       generated_tokens=len(tokens), eos=eos, response=text,
                       same_previous_text=(text == prior["response"]) if prior else None,
                       same_previous_answer=(answer == prior["answer"]) if prior else None)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    add_rows(out / "decode_timings.csv", [dict(method=name, group=group, batch=len(tasks),
                                              generation_s=duration,
                                              output_tokens=sum(len(t) + eos for t, eos in responses))])


def read_csv(out, filename):
    with (out / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summarize(out, config, old):
    rows = jsonl(out / "responses.jsonl")
    methods = sorted({r["method"] for r in rows})
    assert len(methods) == 6 and len(rows) == 6 * len(config["test_ids"])
    exact = {r["test_id"]: r for r in rows if r["method"] == "exact"}
    timings = read_csv(out, "prefix_timings.csv")
    layers = read_csv(out, "kv_equivalence.csv")
    checks = read_csv(out, "next_token_equivalence.csv")
    summary = {}
    for name in methods:
        subset = [r for r in rows if r["method"] == name]
        assert sorted(r["test_id"] for r in subset) == sorted(config["test_ids"])
        measured = [r for r in timings if r["method"] == name]
        summary[name] = dict(
            n=len(subset), correct=sum(r["correct"] for r in subset),
            relaxed_correct=sum(r["relaxed_correct"] for r in subset),
            previous_correct=(sum(old[name.split("_")[0], r["test_id"]]["correct"]
                                  for r in subset) if subset[0]["same_previous_text"] is not None else None),
            previous_text_matches=sum(r["same_previous_text"] is True for r in subset)
                if subset[0]["same_previous_text"] is not None else None,
            previous_answer_matches=sum(r["same_previous_answer"] is True for r in subset)
                if subset[0]["same_previous_answer"] is not None else None,
            wins_vs_exact=sum(r["correct"] and not exact[r["test_id"]]["correct"] for r in subset),
            losses_vs_exact=sum(not r["correct"] and exact[r["test_id"]]["correct"] for r in subset),
            median_online_prefix_ms=statistics.median(float(r["online_prefix_ms"]) for r in measured))
    diagnostics = {}
    for layout in ("bare", "anchored"):
        l = [r for r in layers if r["layout"] == layout]
        c = [r for r in checks if r["layout"] == layout]
        diagnostics[layout] = dict(layer_comparisons=len(l), questions=len(c),
            max_key_relative_l2=max(float(r["key_relative_l2"]) for r in l),
            max_value_relative_l2=max(float(r["value_relative_l2"]) for r in l),
            max_first_token_tv=max(float(r["tv"]) for r in c),
            first_token_argmax_matches=sum(r["old_top"] == r["new_top"] for r in c))
    (out / "summary.json").write_text(json.dumps(dict(methods=summary, diagnostics=diagnostics), indent=2))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "data", "previous", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    config = json.loads((a.previous / "design.json").read_text())
    for split in ("train", "test"):
        assert hashlib.sha256((a.data / (split + ".jsonl")).read_bytes()).hexdigest() == config[split + "_sha256"]
    exp, test, old = prepare_replay(a, config)
    triples = config["triples"]
    rng = random.Random(config["seed"])
    singles = {i: native_cache(exp, exp.s + ids) for i, ids in enumerate(exp.examples)}
    for layout, bank, group, triple, tasks, suffix in replay_groups(exp, config, test, a.out, "summary"):
        first = singles[triple[0]]
        prefix_ids = exp.s + exp.examples[triple[0]] + suffix
        builders = {"exact": lambda: native_cache(exp, suffix, first)}
        if layout == "bare":
            builders["singleton"] = lambda: independent_cache(exp, triple, singles)
        for strategy in ("adjacent", "actual"):
            keys = block_keys(exp, triple, strategy)
            start = synced()
            entries, transfer = bank.load(keys)
            load_s = synced() - start
            name = layout + "_" + strategy
            builders[name] = lambda entries=entries: assembled_cache(exp, first, suffix, entries)
            add_rows(a.out / "load.csv", [dict(method=name, group=group, disk_and_transfer_s=load_s,
                host_to_gpu_s=transfer, hot_pair_bytes=sum(bank.entries[k][1] for g in keys for k in g))])
        bench(builders, rng, a.out, group, layout)
        order = list(builders)
        rng.shuffle(order)
        for name in order:
            if name == "exact" and layout == "anchored":
                continue
            state = builders[name]()
            if name.endswith("_actual"):
                validate(exp, triple, layout, state, [(i, q) for i, q, _ in tasks], a.out, group)
            grade_run(exp, prefix_ids, state, tasks, name, group, config["max_new_tokens"], old, a.out)
            del state
        del entries, builders
        print(f"{layout}: finished {group}/{len(triples)} groups", flush=True)
    summarize(a.out, config, old)


if __name__ == "__main__":
    main()
