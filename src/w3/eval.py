"""List, score or run W3 experiments with the common agent and serving stack."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import tomllib

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
ARTIFACTS = ROOT / "artifacts"
CONFIG = ROOT / "experiments/w3/profiles.toml"
SHARED = Path("/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k")


def profiles():
    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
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
    file = ARTIFACTS / "w3-task-outcomes/metrics" / f"{run}.csv.gz"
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
    published = ARTIFACTS / "w3-repeat-and-fewshot"
    expanded = ARTIFACTS / "w3-december-repeat/workloads"
    if p["delivery"] not in ("dispatch", "system_prefix", "tool", "vram"):
        raise ValueError(f"Unsupported catalog delivery: {p['delivery']}")
    if p["catalog_policy"] not in ("relevant", "recent"):
        raise ValueError(f"Unsupported catalog policy: {p['catalog_policy']}")
    if p["auto_verify_mode"] not in ("exec", "explain"):
        raise ValueError(f"Unsupported auto_verify_mode: {p['auto_verify_mode']}")
    factor = p["repeat"]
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
                "W3_POOL", "W3_PUBLIC_LAYOUTS", "W3_DEMO_IPC",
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
            plan = ARTIFACTS/"w3-all-q4/results/pilot-q4.json"
        plan = materialize(Path(env.get("W3_FEWSHOT_PLAN", plan)), temp)
        bank = Path(env.get("W3_FEWSHOT_BANK", published/"fewshot_examples.jsonl"))
        required += [bank, plan]
        settings.update(FEWSHOT_ORDER=p["order"], FEWSHOT_K=p["shots"], FEWSHOT_CONTENT="truncated",
                        FEWSHOT_BANK=bank, FEWSHOT_PLAN=plan)
    if p["policy"]:
        settings.update(DEMO_POLICY=p["policy"], BUILD_LAYOUTS=1)
    if p["pool"]:
        settings["POOL"] = p["pool"]
        q_layout = Path(env.get("W3_QWEN_PUBLIC_LAYOUTS", base/"pd22-pilot"/p["pool"]/"qformat.json"))
        settings["QWEN_PUBLIC_LAYOUTS"] = q_layout
        required += [q_layout]
        if p["pool"] == "mixed":
            if not env.get("W3_GRANITE_MODEL_PATH"):
                raise ValueError("Set W3_GRANITE_MODEL_PATH for the two Granite workers")
            g_layout = Path(env.get("W3_GRANITE_PUBLIC_LAYOUTS", base/"pd22-pilot/mixed/gformat.json"))
            settings["GRANITE_PUBLIC_LAYOUTS"] = g_layout
            required += [Path(env["W3_GRANITE_MODEL_PATH"])/"config.json", g_layout]
    with stream.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in itertools.islice(source, n)]
    if len(records) != n or len({r["qid"] for r in records}) != n:
        raise ValueError(f"Expected {n} different task IDs in {stream}")
    for bench, tenant in sorted({(r["bench"], r["tenant"]) for r in records}):
        required += [db/bench/f"{tenant}.duckdb", briefs/f"brief_{bench}_compact.txt"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError("Missing evaluation inputs:\n" + "\n".join(missing))
    if p["gold"]:
        from prepare_gold import database_stamp
        seeded = records[:p["gold"]]
        paths = {(db / r["bench"] / f"{r['tenant']}.duckdb").resolve() for r in seeded}
        reference = json.loads(gold.read_bytes())
        if (reference["stream_sha256"] != hashlib.sha256(stream.read_bytes()).hexdigest()
                or set(reference["entries"]) != {r["qid"] for r in seeded}
                or reference["databases"] != {str(path): database_stamp(path) for path in paths}):
            raise ValueError("Regenerate the gold references for this stream and database directory")
    if p["shots"]:
        from fewshot import FewShot
        demos = FewShot(bank, plan, p["order"], p["shots"])
        for record in records:
            demos.select(record)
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
