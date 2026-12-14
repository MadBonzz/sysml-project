"""List, score or run W3 experiments with the common agent and serving stack."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import tomllib

SOURCE = Path(__file__).resolve().parent
EXPERIMENTS = SOURCE.parent
SHARED = Path("/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k")


def profiles():
    config = tomllib.loads((SOURCE / "profiles.toml").read_text(encoding="utf-8"))
    config["profiles"] = {}
    for file in sorted(EXPERIMENTS.glob("*/profiles.toml")):
        if file.parent == SOURCE:
            continue
        additions = tomllib.loads(file.read_text(encoding="utf-8"))["profiles"]
        duplicate = config["profiles"].keys() & additions.keys()
        if duplicate:
            raise ValueError(f"Duplicate profiles in {file}: {duplicate}")
        config["profiles"].update(additions)
    resolved = {}
    def resolve(name, ancestors):
        if name in ancestors:
            raise ValueError(f"Profile inheritance cycle at {name}")
        row = config["profiles"][name]
        unknown = row.keys() - config["defaults"].keys() - {"extends", "run"}
        if unknown:
            raise ValueError(f"Unknown settings in {name}: {unknown}")
        base = resolve(row["extends"], ancestors | {name}) if "extends" in row else config["defaults"]
        return {**base, **row, "run": row.get("run")}
    for name in config["profiles"]:
        resolved[name] = resolve(name, set())
    return resolved


def score(profile):
    run = profile["run"]
    if not run:
        return {"published_run": None}
    file = EXPERIMENTS / "results/metrics" / f"{run}.csv.gz"
    if not file.exists():
        file = EXPERIMENTS / "mixed/results" / file.name
    if not file.exists():
        summaries = json.loads((EXPERIMENTS / "aditya/full_experiment_summary.json").read_bytes())
        item = next((r for r in summaries if r["dir"] == run), None)
        if item is None:
            raise FileNotFoundError(f"No archived measurement for {run}")
        return dict(published_run=run, source="published summary", planned=item["total"],
                    answered=item["answered"], correct=item["correct"],
                    accuracy_pct=100*item["correct"]/item["total"], median_s=item["med_s"],
                    **{k:item[k] for k in ("mean_s", "p90_s", "p95_s", "p99_s")})
    with gzip.open(file, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    times = [float(r["latency_s"]) for r in rows if r["status"] == "answered"]
    correct = sum(int(r["correct_final_sql"]) for r in rows)
    n = 3000 if profile["repeat"] else 1000
    percentiles = statistics.quantiles(times, n=100, method="inclusive")
    return dict(published_run=run, planned=n, arrivals=len(rows), answered=len(times),
                correct=correct, accuracy_pct=round(100*correct/len(rows), 2),
                mean_s=round(statistics.mean(times), 2), median_s=round(statistics.median(times), 2),
                p90_s=round(percentiles[89], 2), p95_s=round(percentiles[94], 2),
                p99_s=round(percentiles[98], 2))


def materialize(path, temp):
    if path.suffix != ".gz":
        return path
    out = temp / path.stem
    with gzip.open(path, "rb") as source, out.open("wb") as dest:
        shutil.copyfileobj(source, dest)
    return out


def environment(name, p, temp):
    env = os.environ.copy()
    if not env.get("SCRATCH"):
        raise ValueError("Set SCRATCH to the prepared Perlmutter scratch directory")
    scratch = Path(env["SCRATCH"])
    base = scratch / "w3-router"
    cpu = Path(env.get("W3_ROUTER_HOME", base / "cpu-router"))
    gpu = Path(env.get("W3_RUNTIME_ENV", scratch / "envs/dbkv-env"))
    briefs = Path(env.get("W3_DATA", "/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3"))
    db = Path(env.get("W3_DB_ROOT", SHARED))
    published = EXPERIMENTS / "fewshot"
    expanded = EXPERIMENTS / "workloads/workloads"
    if p["delivery"] not in ("dispatch", "system_prefix", "tool", "vram"):
        raise ValueError(f"Unsupported catalog delivery: {p['delivery']}")
    if p["catalog_policy"] not in ("relevant", "recent"):
        raise ValueError(f"Unsupported catalog policy: {p['catalog_policy']}")
    if p["auto_verify_mode"] not in ("exec", "explain"):
        raise ValueError(f"Unsupported auto_verify_mode: {p['auto_verify_mode']}")
    factor = p["repeat"]
    if name.startswith("paired-"):
        env.setdefault("W3_N", "100")
        env.setdefault("W3_STREAM", str(EXPERIMENTS / "mixed/paired100/stream.jsonl"))
        env.setdefault("W3_FEWSHOT_PLAN", str(EXPERIMENTS / "mixed/paired100/plan.json"))
    n = int(env.get("W3_N") or (3000 if factor else 1000))
    default_stream = expanded / f"w3_repeat{factor}.jsonl.gz"
    if not factor:
        default_stream = briefs / "streams/w3_mix_s0.jsonl"
        if not default_stream.is_file():
            default_stream = published / "published/pilot-original.jsonl.gz"
    stream = materialize(Path(env.get("W3_STREAM", default_stream)), temp)
    model_key = {"Qwen/Qwen3-14B": "W3_14B_MODEL_PATH",
                 "ibm-granite/granite-4.2-8b": "W3_GRANITE_MODEL_PATH"}.get(p["model"])
    model = env.get("W3_MODEL_PATH") or (env.get(model_key) if model_key else None)
    if not model:
        if model_key:
            raise ValueError(f"Set {model_key} to the local {p['model']} snapshot")
        model = (base / "agent-model.path").read_text().strip()
    for key in ("W3_FEWSHOT_ORDER", "W3_DEMO_POLICY", "W3_COMPARISON_JOB", "W3_BUILD_LAYOUTS",
                "W3_POOL", "W3_PUBLIC_LAYOUTS", "W3_DEMO_IPC", "W3_DYNAMIC_POLICY",
                "W3_CATALOG_MIN_SCORE", "W3_FILTER_GUARD", "W3_AUTO_VERIFY",
                "W3_AUTO_VERIFY_MODE", "W3_HIDE_CATALOG_TOOL"):
        env.pop(key, None)
    settings = dict(PROFILE=name, PROFILE_CONFIG=json.dumps(p, sort_keys=True), CODE=SOURCE, ROUTER_HOME=cpu, RUNTIME_ENV=gpu, VARIANT="custom",
                    N=n, RATE=p["rate"], SEED=0, ASSIGNMENT_SEED=0, ASSIGNMENT=p["assignment"],
                    DATA=briefs, DB_ROOT=db, STREAM=stream, MODEL_PATH=model, SERVED_MODEL=p["model"],
                    THINKING=int(p["thinking"]), MAX_TOKENS=p["tokens"], GRANITE_PROMPT=int(p["granite_prompt"]),
                    DRAIN_S=p["drain"], ENCODER_SCOPE=p["encoder"], SQL_POLICY=p["sql_policy"],
                    SQL_SCOPE="task" if p["pool"] else "private", AGENT_SQL_TIMEOUT_S=p["sql_timeout"],
                    AWARENESS="live", RESULTS="full", CATALOG_POLICY=p["catalog_policy"],
                    CATALOG_MIN_SCORE=p["catalog_min_score"], FILTER_GUARD=int(p["filter_guard"]),
                    AUTO_VERIFY=int(p["auto_verify"]), AUTO_VERIFY_MODE=p["auto_verify_mode"],
                    HIDE_CATALOG_TOOL=int(p["hide_catalog_tool"]), CATALOG_K=10,
                    CATALOG_CHARS=32768, HISTORY_SIZE=64, BATCH=16, CATALOG_DELIVERY=p["delivery"],
                    CATALOG_PREFORMAT=int(p["preformat"]), GOLD_SEED_COUNT=p["gold"])
    required = [Path(model)/"config.json", cpu/"env/bin/python", gpu/"bin/vllm", cpu/"versions.txt",
                base/"agent/run_w.py", base/"agent/tools_duckdb.py", stream]
    if p["encoder"] != "all":
        required += [cpu/"model/onnx/model.onnx", cpu/"model/REVISION", cpu/"model/tokenizer.json"]
    if p["encoder"] != "minilm":
        q4 = Path(env.get("W3_Q4_DIR", SHARED/"runs-20261206-q4/qwen-q4"))
        settings["Q4_DIR"] = q4
        required += [q4/"onnx/model.onnx", q4/"tokenizer.json"]
    if p["gold"]:
        gold = Path(env.get("W3_GOLD_FILE", base/"gold-first100.json"))
        required.append(gold)
        settings["GOLD_FILE"] = gold
    if p["shots"]:
        plan = published/"published/fewshot-order-v1/pilot-truncated.json"
        if factor:
            plan = expanded/f"plan{factor}.json.gz"
        if p["encoder"] == "all":
            plan = EXPERIMENTS/"embeddings/q4/results/pilot-q4.json"
        plan = materialize(Path(env.get("W3_FEWSHOT_PLAN", plan)), temp)
        bank = Path(env.get("W3_FEWSHOT_BANK", published/"fewshot_examples.jsonl"))
        required += [bank, plan]
        settings.update(FEWSHOT_ORDER=p["order"], FEWSHOT_K=p["shots"], FEWSHOT_CONTENT="truncated",
                        FEWSHOT_BANK=bank, FEWSHOT_PLAN=plan)
    if p["policy"]:
        settings.update(DEMO_POLICY=p["policy"], BUILD_LAYOUTS=1)
    if p["pool"]:
        settings["POOL"] = p["pool"]
        q_layout = Path(env.get("W3_QWEN_PUBLIC_LAYOUTS", (EXPERIMENTS/"mixed/layouts/qformat.json" if p["pool"] == "mixed" else base/"pd22-pilot/pd22/qformat.json")))
        settings["QWEN_PUBLIC_LAYOUTS"] = q_layout
        required += [q_layout]
        if p["pool"] == "mixed":
            if name == "mixed-legacy":
                raise ValueError("Historical mixed profile is for scoring only. Use mixed for new runs.")
            if p["policy"] != "substitute" or p["shots"] != 3 or p["order"] != "canonical":
                raise ValueError("Mixed runs require frequency admission and canonical 3-shot substitution")
            settings["BUILD_LAYOUTS"] = 0
            if name in ("mixed-balance", "mixed-gain", "mixed-dynamic-balance", "mixed-dynamic-gain"):
                variant = name.removeprefix("mixed-")
                if variant.startswith("dynamic-"):
                    settings["DYNAMIC_POLICY"] = variant.removeprefix("dynamic-")
                    if variant == "dynamic-gain":
                        variant = "gain"
                classifier = EXPERIMENTS / "mixed/paired200" / f"{variant}_classifier.json"
                settings["TIER_CLASSIFIER"] = classifier
                required.append(classifier)
            if not env.get("W3_GRANITE_MODEL_PATH"):
                raise ValueError("Set W3_GRANITE_MODEL_PATH for the two Granite workers")
            g_layout = Path(env.get("W3_GRANITE_PUBLIC_LAYOUTS", EXPERIMENTS/"mixed/layouts/gformat.json"))
            settings["GRANITE_PUBLIC_LAYOUTS"] = g_layout
            required += [Path(env["W3_GRANITE_MODEL_PATH"])/"config.json", g_layout]
    from inputs import gold_entries, stream_hash, tasks
    records = tasks(stream, n)
    for bench, tenant in sorted({(r["bench"], r["tenant"]) for r in records}):
        required += [db/bench/f"{tenant}.duckdb", briefs/f"brief_{bench}_compact.txt"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError("Missing evaluation inputs:\n" + "\n".join(missing))
    if p["gold"]:
        gold_entries(gold, records[:p["gold"]], stream_hash(stream), db)
    if p["shots"]:
        from fewshot import FewShot
        demos = FewShot(bank, plan, p["order"], p["shots"])
        needed = set()
        for record in records:
            _, selection = demos.select(record)
            needed.add("|".join([record["bench"], *selection["combination"]]))
        if p["pool"] == "mixed":
            for layout in (q_layout, g_layout):
                manifest = json.loads(layout.read_bytes())
                if manifest["block_tokens"] != 16 or not needed.issubset(manifest["layouts"]):
                    raise ValueError(f"Missing mixed-model prefix layouts in {layout}")
    env.update({f"W3_{key}": str(value) for key, value in settings.items()})
    return env


def main():
    catalog = profiles()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "show", "score", "check", "run"])
    parser.add_argument("profile", nargs="?", choices=catalog)
    args = parser.parse_args()
    if args.action == "list":
        for name, cfg in catalog.items():
            print(f"{name:24} {cfg['model']:28} {cfg['run'] or '(no measured run)'}")
        return
    if not args.profile:
        parser.error("select a profile from the list")
    cfg = catalog[args.profile]
    if args.action in {"show", "score"}:
        print(json.dumps(cfg if args.action == "show" else score(cfg), indent=2))
        return
    if args.action == "run" and not os.getenv("SLURM_JOB_ID"):
        parser.error("run needs a four-GPU allocation; check validates the inputs on a login node")
    with tempfile.TemporaryDirectory(prefix="w3-inputs-") as directory:
        try:
            env = environment(args.profile, cfg, Path(directory))
        except (ValueError, OSError) as exc:
            parser.exit(1, f"{exc}\n")
        if args.action == "check":
            print(f"{args.profile}: {env['W3_N']} tasks and required input files verified")
        else:
            subprocess.run(["bash", str(SOURCE/"run_node.sbatch")], env=env, check=True)


if __name__ == "__main__":
    main()
