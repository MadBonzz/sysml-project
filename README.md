# Agent-aware SQL serving

This Cornell SysML project measures how a four-GPU SQL-agent service can reuse database results, demonstration prefixes and decoding history across a stream of analytical questions. An open-loop client sends W3 questions to a CPU router. Each assigned agent issues model and DuckDB tool calls until it returns SQL or exhausts its turn budget. An execution grader compares the result to the reference rows.

**What worked best depended on the objective.** On the original 1,000 questions, semantic routing and CPU preformatting reduced median arrival-to-final-reply time from **26.1 s to 9.3 s**, while correct answers fell from 124 to 103. Three-shot Qwen3-14B with thinking delivered **414 correct in 33.5 s median**, answering all 1,000. Granite three-shot with thinking delivered 433 correct before its allocation expired, with 829 answered and a 2,192 s median among those answers. [Full results and comparison caveats](agent_summary.md)

## Research questions and measured results

| Research question | Observation on the measured workloads |
|---|---|
| Can semantically similar requests benefit from worker-local state? | Random → semantic routing raised DB hits from 13.82% to 15.55% and cut median latency from 26.1 s to 16.6 s. The p95 rose from 197.0 s to 204.1 s. |
| Which SQL results should the broker reuse, and when should it prepare them? | Preformatting catalog entries brought the median to 9.3 s and p95 to 74.8 s. Seeding the first 100 tasks with verified SQL instead yielded 195 correct, versus 130 for ordinary semantic routing. |
| Can examples improve accuracy while retaining useful prompt prefixes? | The three-example control got 248 correct with 76.7% first-turn prefix reuse. Frequency admission plus near-equivalent substitution reached 83.7% reuse and cut median latency from 122.5 s to 95.5 s, with 229 correct. |
| How do model, workload repetition and serving topology change that tradeoff? | Across 3,000-task streams with 2×, 4× and 8× repetition, Qwen3-8B medians were 22.6, 22.1 and 23.2 s. On the original pilot, mixed Qwen/Granite routing and two-prefill/two-decode serving both took about 295 s median. |
| Does better embedding retrieval improve the live agent? | Using Qwen Q4 throughout routing, SQL retrieval and example selection returned 335 correct in 41.7 s median. The MiniLM reasoning control returned 346 in 37.3 s. |

The [campaign inventory](artifacts/w3-task-outcomes/index.csv) covers 33 runs and 42,337 recorded arrivals. [Question-level data](artifacts/w3-task-outcomes/metrics/) includes generated SQL, grades and timings. Medians above cover answered questions and exclude grading. Accuracy uses the full submitted workload. Each arm is one replay. Historical deadlines, model sizes, GPU memory and completion rates matter when comparing rows. [Printable report](artifacts/w3-consolidated/agent_summary.pdf)

## Run an evaluation

### Score the published W3 results

From the repository root, Python 3.11+ can inspect the configuration and independently score the archived tasks on a laptop. These commands use the standard library.

```sh
python src/w3/eval.py list
python src/w3/eval.py show preformat
python src/w3/eval.py score semantic
python src/w3/eval.py score q4-all
```

### Run W3 on Perlmutter

From a checkout visible to compute nodes, stage the CPU encoder, pinned DuckDB agent and vLLM environment on a login node. The example uses the team's read-only TPC-H SF10, TPC-H SF100 and TPC-DS SF10 snapshots. Use your own NERSC GPU account. For another installation, set `W3_DB_ROOT` to your snapshots and `W3_DATA` to the directory containing the two schema briefs. See the [workload and database setup](src/w3/REPRODUCE.md#prepare-the-workload-and-databases-once-on-cpu).

```sh
module load cray-python/3.11.7  # if Python 3.11 is not already available
bash src/w3/setup_eval.sh --model
export W3_DB_ROOT=/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k
export W3_DATA=/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3

python3.11 src/w3/eval.py check preformat
salloc -A m4999_g -q interactive -C 'gpu&hbm40g' -N1 -n1 -c128 \
  --gpus-per-node=4 -t 02:00:00 \
  srun -N1 -n1 -c128 --gpus-per-node=4 --cpu-bind=none \
  python3.11 src/w3/eval.py run preformat
```

For a 1,000-task profile, the runner uses the full seed-0 stream when available and falls back to the [bundled first 1,000 records](artifacts/w3-repeat-and-fewshot/published/pilot-original.jsonl.gz) otherwise. Set `W3_STREAM` to select an input explicitly. The expanded profiles use the bundled 3,000-task streams by default.

New evaluations let all scheduled tasks finish. Older five-shot and baseline runs used a three-minute drain deadline; their archived latency distributions exclude canceled tasks.

To add an experiment, add one table to [profiles.toml](experiments/w3/profiles.toml). For example, a new arrival rate for the preformatted-cache arm needs only these settings:

```toml
[profiles.preformat_45]
extends = "preformat"
rate = 45
```

Then use `python src/w3/eval.py show preformat_45` to inspect the inherited settings. A new profile gets its own trace directory and acquires a published run ID only when you explicitly add one.

Use the same profile name for `show`, `check`, `run` and `score`. **`score` reads published results. `run` executes a new workload** and records its settings, model calls, SQL, grades, GPU metrics and engine traces under `$SCRATCH/w3-router/traces/`. The allocation releases when the command exits. To reduce a fresh trace on CPU:

```sh
python3.11 src/w3/export_december_runs.py ./my-results "$SCRATCH/w3-router/traces/<new-run-directory>"
```

**Additional inputs by profile**

| Profiles | Preparation |
|---|---|
| `gold100` | Prepare the first 100 verified entries using the exact stream and database copies you will run against. See [gold-reference preparation](src/w3/REPRODUCE.md#prepare-gold-references). |
| `five-*`, `three-canonical`, `admission`, `substitution`, reasoning three-shot | The teacher bank and ranking plans are in Git. The shared launcher generates admission layouts with the live model tokenizer before timed arrivals. |
| `qwen14*`, `granite-*` | Set `W3_14B_MODEL_PATH` or `W3_GRANITE_MODEL_PATH` to the matching local checkpoint. Request four 80 GB A100s for 14B (`gpu&hbm80g`). Granite's measured runs used 40 GB GPUs and some reached a four-hour limit. |
| `qwen8-r2/r4/r8`, `qwen14-r2/r4/r8` | The runner decompresses the selected checked-in 3,000-task stream and matching example plan. All variants reuse the same three databases. The 14B 8× profile has no published measurement. |
| `q4-routing`, `q4-all` | The CPU model defaults to the team Q4 directory. Set `W3_Q4_DIR` for another location. The all-Q4 profile uses the published Q4 rankings for demonstrations. [Model hashes and inputs](artifacts/w3-all-q4/README.md) |
| `mixed`, `split` | Restore the public prefix layout files from the serving archive. Set `W3_QWEN_PUBLIC_LAYOUTS`; mixed also needs `W3_GRANITE_PUBLIC_LAYOUTS` and `W3_GRANITE_MODEL_PATH`. Split needs the matching NIXL package in the vLLM environment. [Serving archive](artifacts/w3-december-repeat/README.md) |

Use `W3_RUNTIME_ENV` for a previously prepared vLLM environment and `W3_ROUTER_HOME` for the CPU environment and encoder metadata.

### Replay a published W3 run

Use the [published-run launcher and runtime archives](artifacts/w3-repeat-and-fewshot/published/README.md) for the early runs. The [December campaign guides](src/w3/REPRODUCE.md#december-campaign-replay-guides) cover the later model, workload, serving and all-Q4 runs. These replays use the archived settings, model snapshots and launch code. The [historical analysis guide](src/w3/REPRODUCE.md#rebuild-the-historical-w3-analyses) also records where to retrieve the original analysis and plotting scripts.

## How the components work together

| Component | Implementation and role |
|---|---|
| Semantic router | A CPU encoder embeds the incoming question. After warmup, the router scores the mean cosine similarity to each worker's recent questions. It prefers the closest worker whose projected share of active tasks is at most 30%. When every worker exceeds that share, it picks the least loaded. One task retains its worker across turns. [Router](src/w3/router.py) |
| SQL result cache and live catalog | An exact result hit can satisfy an execution directly. A separate catalog tool exposes up to ten related SQL statements to the agent, ranked by 80% question cosine and 20% keyword overlap. Preformatting serializes individual entries on insertion or update so later lookups can reuse the representation. [Broker](src/w3/sql_context.py) |
| Admission, SQL identity and freshness | The plain policy admits a restricted set of deterministic SELECTs with exact-text keys. The broader policy checks read-only DuckDB query structure, resolves CTEs, and keys on a parsed representation. The W3 databases are immutable. Earlier PostgreSQL experiments study invalidation under writes. [Plain policy](src/w3/plain_select.py) · [PostgreSQL study](docs/postgres.md) |
| Few-shot selection and prefix cache | The agent selects examples from 20 verified teachers. Canonical order improves opportunities to share a prefix. Admission counts demand for a combination; substitution can use a resident set sharing two of three examples if its average score drops by at most 0.02. [Demonstrations](src/w3/fewshot.py) · [Prefix policy](src/w3/w3trace/admission.py) |
| Suffix decoding | Worker-local token histories propose continuations. The target model verifies the proposals. Engine logs distinguish proposals, accepted tokens and ordinary generation. [Engine instrumentation](src/w3/w3trace/engine.py) |
| Serving and evaluation | The open-loop generator schedules Poisson arrivals, keeps per-task state, executes tools through a CPU pool and grades against expected result rows. The mixed and split pilots add a gateway, task-private SQL catalogs and isolated user prefixes. [Agent driver](src/w3/run_agents.py) · [Serving topology](src/w3/split_pool/) |

## Repository map

- [src/w3/](src/w3/) contains shared setup, encoders, serving, broker, workload and analysis code. [experiments/w3/profiles.toml](experiments/w3/profiles.toml) defines the common settings once. Each named experiment lists its parent, changed settings and the published run ID.
- [artifacts/](artifacts/) contains evidence, reports, workload manifests and frozen launch sources. The [results guide](artifacts/w3-task-outcomes/README.md) locates the larger raw archives on team storage.
- [docs/postgres.md](docs/postgres.md) documents how to run the earlier RQ2/RQ3 PostgreSQL/Redis cache-policy experiments with the `sysml` CLI. Their [results, logs and replay audit](artifacts/low-concurrency-20261104/) are bundled.
