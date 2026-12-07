# W3 historical reproduction guide

For a new evaluation, follow the [common setup and profile commands](../../README.md#run-an-evaluation). The commands below document the original deployments.

For historical runs, restore the corresponding [published runtime and per-arm settings](../../artifacts/w3-repeat-and-fewshot/published/README.md) before submission. This matters for the original plain-SELECT cache, the five-shot drain deadline, and the later admission and timeout arms. See [all eleven results](../../agent_summary.md).

Each arm uses the same 1,000 W3 mixed-stream questions at 60 Poisson arrivals/minute. Each GPU job needs one Perlmutter node with four A100 40 GB GPUs. Random and semantic both use private SQL caches, live catalog retrieval, prefix caching and suffix decoding. Gold seed and CPU preformat each change the semantic arm separately.

| Launcher variant | Published job | Change | Report |
|---|---:|---|---|
| `baseline` | 62253158 | Uniform random assignment | [Baseline PDF](../../artifacts/w3-router-20261129-1k60/baseline.pdf) |
| `routing` | 62253159 | CPU semantic routing with load balancing | [Full routing study and 17 figures](../../artifacts/w3-router-20261129-1k60/W3%20semantic%20routing%20report.pdf) |
| `gold100` | 62262467 | Gold SQL and results published for the first 100 arrivals | [Gold-seeding PDF](../../artifacts/gold-62262467/report.pdf) |
| `cpuformat` | 62262862 | Serialize individual cache entries on CPU at insertion or update | [CPU-preformatting PDF](../../artifacts/preformat-62262862/report.pdf) |

The [complete report](../../artifacts/w3-consolidated/W3%20SQL%20agent%20experiments.pdf) includes the common-cohort comparison and the original detailed studies. The stopped VRAM-staging pilot is discussed there. Use `cpuformat` for the completed comparison.

## Install on a Perlmutter login node

The W3 driver defaults to 90 seconds for model-issued `execute_sql` calls. Set
`W3_AGENT_SQL_TIMEOUT_S=60` to reproduce the earlier 60-second agent budget.
Grading keeps the frozen agent's 60-second budget. The experiment header records
both budgets, and each SQL lookup records its applicable timeout.

From the root of this checkout, deploy the code to your own scratch. The upstream frozen agent is fetched by Git revision. The setup needs network access for GitHub, Python packages and Hugging Face model files; compute jobs use the staged files offline.

```bash
export W3_CODE="$SCRATCH/w3-router/cpu-router"
export CPU_ACCOUNT=m4999 GPU_ACCOUNT=m4999_g  # replace with your NERSC allocations
mkdir -p "$W3_CODE"
rsync -a --exclude='__pycache__' src/w3/ "$W3_CODE/"
cd "$W3_CODE"
bash setup.sh
bash setup_agents.sh --model
env/bin/python test_router.py --model-dir model
W3_AGENT_DIR="$SCRATCH/w3-router/agent" "$SCRATCH/envs/dbkv-env/bin/python" test_agent_trace.py
```

The model download saves its resolved Qwen3-8B snapshot path in `$SCRATCH/w3-router/agent-model.path`. Reuse that checkpoint for all arms. To select a specific snapshot, set `W3_MODEL_REVISION` before running setup, or export `W3_MODEL_PATH` to an existing snapshot. MiniLM and the two frozen agent files have revision pins in the setup scripts.

## Prepare the workload and databases once on CPU

For exact team-stream replay, use the original seed-0 stream and both schema briefs:

```bash
export W3_DATA=/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3
export W3_STREAM="$W3_DATA/streams/w3_mix_s0.jsonl"
export W3_DB_ROOT=/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k
sha256sum "$W3_STREAM"
```

The published whole-stream SHA-256 is `88898f95cd68dc5506b979056e0a88d23bd8ab61f014375b8a5f08fb08f75490`. The driver reads its first 1,000 positions and resolves database paths under `W3_DB_ROOT` using benchmark and tenant. Leave the stream bytes intact. Provide `tpch/tpch_sf10.duckdb`, `tpch/tpch_sf100.duckdb` and `tpcds/tpcds_sf10.duckdb` under that root. Reuse the same immutable files for all four runs.

If these databases are missing, the upstream CPU generation jobs build them. In a new checkout, use the following from a login node, replacing the allocation names with your NERSC accounts:

```bash
export CPU_ACCOUNT=m4999 GPU_ACCOUNT=m4999_g
cd "$SCRATCH/w3-router/dbkv"
git checkout --detach b66e34a024f0e0a383273d7f6b3f92f054c08974
for job in tpch_gen tpch_sf100 tpcds_gen; do
    sbatch -A "$CPU_ACCOUNT" "slurm/$job.sbatch"
done
```

Wait for all CPU jobs to finish successfully before starting the GPU experiments. If team CFS is unavailable, follow the [pinned upstream W3 build and brief-generation instructions](https://github.com/KilroyHere/dbkv/blob/b66e34a024f0e0a383273d7f6b3f92f054c08974/docs/REPRODUCE.md#2-data). Point `W3_DATA` and `W3_STREAM` to those files. Record their checksum. Rebuilding produces a fresh workload artifact; compare it with the archived checksum before claiming an exact input replication.

The maintained profile runner can use the [bundled 1,000-record pilot](../../artifacts/w3-repeat-and-fewshot/published/pilot-original.jsonl.gz) with local snapshots and both schema briefs. The original historical launcher checks the full-stream checksum above.

### Prepare gold references

Export the same `W3_DB_ROOT` and `W3_STREAM` for preparation, preflight and the live run. If you are using the bundled pilot, decompress it to a stable path on shared scratch first.

```bash
export CPU_ACCOUNT=m4999  # replace with your NERSC CPU allocation
export W3_CODE="$PWD/src/w3"
export W3_STREAM="$SCRATCH/w3-router/pilot-original.jsonl"
gzip -dc artifacts/w3-repeat-and-fewshot/published/pilot-original.jsonl.gz > "$W3_STREAM"
sbatch -A "$CPU_ACCOUNT" src/w3/prepare_gold.sbatch
```

For the full upstream stream, set `W3_STREAM="$W3_DATA/streams/w3_mix_s0.jsonl"` and submit the same job. Once it succeeds, run `python3.11 src/w3/eval.py check gold100` before allocating GPUs. The check verifies the stream hash, the first 100 task IDs and the database stamps.

## Submit the four arms

Use the same exported data paths in this shell. Submit from the deployed directory so Slurm can resolve paths consistently. Each submission gets a fresh process and private caches. Gold preparation is a CPU job that verifies the reference rows on your database instances.

```bash
cd "$W3_CODE"
W3_VARIANT=baseline bash run_node.sbatch --check-only
W3_VARIANT=routing bash run_node.sbatch --check-only
gold_prep=$(sbatch --parsable -A "$CPU_ACCOUNT" prepare_gold.sbatch)
random_job=$(W3_VARIANT=baseline sbatch --parsable -A "$GPU_ACCOUNT" run_node.sbatch)
semantic_job=$(W3_VARIANT=routing sbatch --parsable -A "$GPU_ACCOUNT" run_node.sbatch)
export W3_COMPARISON_JOB="${semantic_job%%;*}"
gold_job=$(W3_VARIANT=gold100 sbatch --parsable -A "$GPU_ACCOUNT" \
    --dependency="afterok:$W3_COMPARISON_JOB:${gold_prep%%;*}" --kill-on-invalid-dep=yes run_node.sbatch)
format_job=$(W3_VARIANT=cpuformat sbatch --parsable -A "$GPU_ACCOUNT" \
    --dependency="afterok:$W3_COMPARISON_JOB" --kill-on-invalid-dep=yes run_node.sbatch)
printf '%s\n' "random=$random_job semantic=$semantic_job gold=$gold_job preformat=$format_job"
```

Follow-ups check the reference stream, database stamps, model path, agent files, router, encoder and briefs before starting model servers. Keep the semantic trace and inputs available. For a manual preflight after its dependencies finish, run `W3_VARIANT=gold100 bash run_node.sbatch --check-only` or use `cpuformat`. Jobs write to `$SCRATCH/w3-router/traces/JOB_ID`. Verify `sacct -X -j JOB_ID` shows completion, all 1,000 tasks ended, and the eight engine shards each have a matching `.flushed` marker. Ending these batch jobs releases their nodes.

## Analyze a new replay

From the repository root, use [export_december_runs.py](export_december_runs.py)
to reduce fresh trace directories to run and per-question CSVs. For paired
comparisons on the pilot stream, use [compare_followup.py](compare_followup.py)
with a reference and a follow-up trace directory.

```bash
t="$SCRATCH/w3-router/traces"
reference="$t/<semantic-trace-directory>"
followup="$t/<gold100-trace-directory>"
python src/w3/export_december_runs.py ./my-results "$reference" "$followup"
python src/w3/compare_followup.py "$reference" "$followup"
```

Queueing and tool completion can vary even with the same input order and seed.
For paired latency use matched question IDs. For accuracy use all measured
arrivals. The primary gold-seeding comparison uses positions 101–1,000.

## Rebuild the historical W3 analyses

The original plotters, reducers, report builders, workload generators and
one-off pilot deployment scripts are pinned to the last revision that carried
them. To reproduce those analyses, export the W3 source and the matching W3
evidence into a separate directory from a checkout with that revision.

```bash
historical=$(mktemp -d)
git archive e56142ab34412cf0215b8e873bd404d9d2382d11 src/w3 \
    artifacts/gold-62262467 artifacts/preformat-62262862 \
    artifacts/w3-router-20261129-1k60 artifacts/w3-consolidated |
    tar -x -C "$historical"
cd "$historical"
```

Read `src/w3/REPRODUCE.md` in the exported directory for the original commands. The report builders use the bundled evidence. Raw replay
traces, databases and model weights remain on team storage. For the original
December launches, the [December launch archive](../../artifacts/w3-task-outcomes/README.md)
includes the deployment sources and the benchmark settings.

### Original auxiliary W3 scripts

The early few-shot staging and comparison scripts, teacher collection, offline
admission replay, native suffix probe, and Q4 and Granite layout builders are
available at the revision below. Export them into an isolated directory with
their published inputs.

```bash
historical=$(mktemp -d)
git archive 409c26db1637f319114c2dbc0b82d3adec98b8b5 src/w3 \
    artifacts/w3-repeat-and-fewshot artifacts/w3-task-outcomes/december-launch-sources.tar.gz |
    tar -x -C "$historical"
```

For live replays use the [published-run launcher](../../artifacts/w3-repeat-and-fewshot/published/README.md)
or the December guides below. The auxiliary launch scripts include the original
scratch layout and need those paths mapped to the replay account.

## December campaign replay guides

Use the [December model archive guide](../../artifacts/w3-december-models/README.md) for Qwen and Granite thinking, model-size and load experiments. The [expanded-workload guide](../../artifacts/w3-december-repeat/README.md) covers 2×, 4× and 8× streams and the split-serving experiments. The [all-Q4 guide](../../artifacts/w3-all-q4/README.md) gives the launch command and embedding hashes for the final replay. The [cross-run data dictionary](../../artifacts/w3-task-outcomes/README.md) describes the common outcome export.
