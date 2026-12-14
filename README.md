# Agent-aware SQL serving

Cornell CS 5470 · Team 19 · Aryan Patel, Aditya Chandak, Uday Tyagi and Shourya Jain

When an agent asks a database a sequence of questions, where should the system reuse work? We measured three places where time goes — SQL execution, prompt processing and token generation. We then studied when a slower model earns enough additional correct answers to justify its queue.

**Start with the [experiment history](experiments/README.md)** for the sequence of decisions, the [results table](experiments/results/summary.csv) for comparisons, or the [detailed analysis](experiments/agent_summary.md) for matched questions, cache counters and limitations.

## What we measured

These are selected replays of the same 1,000 W3 tasks at 60 arrivals/minute. Correctness means execution agreement with reference rows. Latency runs from arrival to the final model reply among tasks producing SQL. Grading happens afterwards. Counts include missing answers in the denominator.

| Configuration | Correct / 1,000 | Median | p95 |
|---|---:|---:|---:|
| Random assignment, Qwen3-8B | 124 | 26.1 s | 197.0 s |
| Semantic routing | 130 | 16.6 s | 204.1 s |
| Semantic routing and CPU preformatting | 103 | 9.3 s | 74.8 s |
| Qwen3-8B, reasoning and three examples | 346 | 37.3 s | 95.7 s |
| Same model with EXPLAIN and schema repair | 357 | 50.8 s | 171.8 s |
| Qwen3-14B on 80 GB GPUs | 414 | 33.5 s | 103.9 s |
| Two Qwen and two Granite workers, throughput balancing | 425 | 368.0 s | 912.6 s |
| Same pool, dynamic accuracy gain | 403 | 309.5 s | 1,055.8 s |

The mixed pool with throughput balancing solved 11 more tasks than four 14B workers and took about 11 times as long at the median. Hardware, cache scope and model choice differ. The early runs also had a drain deadline. These single replays show a tradeoff, and comparisons across rows cannot isolate every mechanism.

## Repository structure

All experiment code and recorded measurements live under [experiments/](experiments/). The root contains the project entry point documentation, PostgreSQL package metadata, lockfile and Compose configuration.

| Directory | Contents |
|---|---|
| [base](experiments/base/) | Shared W3 runner, default settings, worker launcher, router, SQL catalog, tracing and analysis |
| [postgres](experiments/postgres/) | Original PostgreSQL and Redis study, CLI, CH workload, policies and logs |
| [routing](experiments/routing/) and [cache](experiments/cache/) | Random versus semantic assignment, retrieval, gold seeding, formatting, cache eligibility and timeouts |
| [fewshot](experiments/fewshot/) | Teachers, ranking plans, prefix admission and substitution, historical runtimes |
| [models](experiments/models/), [workloads](experiments/workloads/) and [embeddings](experiments/embeddings/) | Reasoning, arrival rates, repeat factors, model sizes and CPU encoders |
| [aditya](experiments/aditya/) | Aditya’s placement experiments, SQL error audit, verification and repair |
| [mixed](experiments/mixed/) | Split serving, paired calibration, learned routers, model-specific layouts and final results |
| [results](experiments/results/) | Cross-experiment index, per-question exports and earlier reports |

## Run an evaluation

Run commands from the repository root. Inspecting archived scores requires only Python 3.11 or later.

```sh
python experiments/base/eval.py list
python experiments/base/eval.py show mixed-dynamic-balance
python experiments/base/eval.py score qwen8
python experiments/base/eval.py score qwen8-explain-repair
python experiments/base/eval.py score mixed-dynamic-gain
```

`show` resolves inherited settings. `score` reads stored results and allocates no GPUs. Aditya’s scores come from his published summary. Other scored profiles use per-question CSVs. A missing published run means no score has been attached to that configuration.

### Perlmutter setup

Use a checkout visible from compute nodes. The [setup guide](experiments/base/REPRODUCE.md) covers building databases, obtaining the pinned DuckDB agent, preparing verified gold results, and replaying older code. The team’s three immutable DuckDB files can be reused across runs.

```bash
module load cray-python/3.11.7
export W3_MODEL_REVISION=b968826d9c46dd6066d109eabc6255188de91218
bash experiments/base/setup_eval.sh --model
export W3_DB_ROOT=/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k
export W3_DATA=/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3
export VLLM_USE_FLASHINFER_SAMPLER=0
```

The setup stages MiniLM, Qwen3-8B, vLLM 0.33.0, Arctic Inference and the agent under `$SCRATCH`. For another system, supply the two schema briefs in `W3_DATA` and the snapshots under `W3_DB_ROOT/tpch/{tpch_sf10,tpch_sf100}.duckdb` and `W3_DB_ROOT/tpcds/tpcds_sf10.duckdb`. The runner can use the [bundled pilot](experiments/fewshot/published/pilot-original.jsonl.gz). Leave `W3_STREAM` unset to let profiles pick their own workload.

### Launch one profile

Use your own account and adjust the constraint for 14B. Run `check` on a login node first. The command below requests a GPU allocation only if validation succeeds.

```bash
profile=qwen8
export GPU_ACCOUNT=m4999_g
python3.11 experiments/base/eval.py check "$profile" &&
salloc -A "$GPU_ACCOUNT" -q interactive -C 'gpu&hbm40g' -N1 -n1 -c128 \
  --gpus-per-node=4 -t 04:00:00 \
  srun -N1 -n1 -c128 --gpus-per-node=4 --cpu-bind=none \
  python3.11 experiments/base/eval.py run "$profile"
```

The allocation ends when its command exits. New runs wait for outstanding tasks, subject to Slurm wall time. For Granite, 14B, split serving and Q4, follow the corresponding directory instructions first. For a historical comparison with the original deadlines and software use the [published replay guide](experiments/fewshot/published/).

### Export and extend

```bash
python3.11 experiments/base/export_task_outcomes.py "$SCRATCH/w3-router/traces" ./output/outcomes
```

Each run writes to `$SCRATCH/w3-router/traces/<job>-<profile>…`. Keep trace directories distinct. To add an arm, add a unique profile in the relevant experiment’s `profiles.toml`. Set `extends` to the parent profile and list only changed settings. Run `show` and `check` before allocating GPUs. Published run IDs do not propagate to child profiles.

For the earlier CH study use [the PostgreSQL setup](experiments/postgres/README.md). Its Python and Docker dependencies are separate from the GPU runtime.
