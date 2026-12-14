# W3 model experiments, December 4–5, 2026

Use the [root launch instructions](../../README.md#launch-one-profile) and [profile list](profiles.toml). Set `W3_GRANITE_MODEL_PATH` for Granite or `W3_14B_MODEL_PATH` for Qwen3-14B. Use `gpu&hbm80g` for 14B. The default is four independent workers. Set no workload overrides for the original 1,000 tasks.

| Profile | Correct / 1,000 | Median seconds |
|---|---:|---:|
| reasoning-preformat | 226 | 328.7 |
| qwen8 | 346 | 37.3 |
| qwen8-40 | 370 | 24.8 |
| granite-reasoning-three | 433 | 2,192.4 |
| qwen14 | 414 | 33.5 |

Three-shot Qwen often answered directly. Granite’s three-shot job timed out with only 863 terminal records and 829 final answers, so its latency omits unfinished tasks. Reasoning also raised the per-reply allowance from 1,024 to 8,192. The [full campaign analysis](../agent_summary.md) covers zero-shot and non-thinking controls.

The [campaign-wide question metrics](../results/metrics/) include these twelve arms, with an explicit row for each unfinished arrival.

[The experiment summary](../agent_summary.md) identifies the model, cache policy and status of each replay. [runs.csv](results/runs.csv) gives one row per workload. The twelve compressed question CSVs in the team archive under `results/` each contain all 1,000 arrivals, keyed by the original W3 question ID. Match on `qid` to compare the same questions. The two arms under job 62674754 used the same allocation and have separate trace directories. Job 62692534 also created a tokenizer setup directory before the three-shot workload.

The accuracy numerator `correct_final_sql` requires both an answered status and a correct grade. `correct_flags` counts all positive grader flags. Latency covers arrival to final reply for answered tasks, in seconds. Blank latency means no observed final SQL. For partial runs, per-task reply and token counts include work logged before termination. Prefix hit rates are token weighted. Divide `db_hits` by `db_lookups` only when the denominator is positive. The [14B audit metrics](qsub14-metrics.json) include accepted suffix tokens and all eight flush markers.

## Inputs and launchers

The team archive `runtime-and-driver-logs.tar.zst` preserves the Perlmutter launch scripts, per-arm source, model paths, token layouts, Slurm driver output and historical reduction files. The team archive `workload-inputs.tar.zst` contains the selected demonstration bank, held-out teacher records, repeat-factor streams and the exact top-three selection plan. The databases and the 1,000-task stream are shared across these runs.

| Runtime directory | Workload |
|---|---|
| `granite-phiyfJ4T` | First Granite prompt trial, interrupted |
| `granite-final-4bx10V6Z` | Revised Granite non-thinking zero- and three-shot runs |
| `qwen40-2gOrILjc` | Qwen non-thinking, 40/min, broader cache and 90 s SQL timeout |
| `qwen-substitution40-ApqPRO4h` | Qwen non-thinking, 40/min, original substitution configuration |
| `reasoning-p2P1gI7Z` | Qwen and Granite 8B thinking runs. Arms are `qroute`, `qformat`, `qsub40`, `qsub60`, `gformat`, and `gsub` |
| `qwen14-think-three` | Qwen 14B, 80 GB GPUs, reasoning, 90 s agent SQL timeout |

For a replay, start with the [Perlmutter environment setup](../base/REPRODUCE.md). Extract the runtime and workload archives under your W3 scratch root. The frozen scripts record the original owner's paths. Map these to the corresponding model snapshots, runtime, reference traces and immutable databases in your account. The pilot-reference check compares database paths and modification times with the recorded reference, so a relocated installation needs a corresponding reference mapping. With that environment prepared, the 14B entry point is `bash qwen14-think-three/submit.sh qsub14`. For 8B reasoning use `bash reasoning-p2P1gI7Z/submit.sh qsub60` (or the matching arm). For independent Granite three-shot use `submit-gsub-retry.sh gsub` from that directory. The interactive jobs request four hours and release their allocation when the launcher exits.

## Shared Perlmutter files

The project directory is `/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k`. Its root contains the original and shared-path pilot JSONL files, schema briefs, SHA-256 manifest and three DuckDB snapshots. The subdirectory `runs-20261205/` contains the runtime and workload archives, compact results and **all thirteen raw trace directories**, compressed individually. Each raw archive preserves paths beneath `traces/`, including model replies, SQL and tool results, router decisions, engine events and GPU samples where produced. Contents of interrupted runs end at their last flushed record.

From the shared subdirectory, run `sha256sum -c SHA256SUMS` to verify the fifteen archives. The [same manifest](SHA256SUMS) is versioned here. To regenerate the compact exports, extract the trace archives into one directory and run the following from your repo checkout using Python 3.11.

```sh
python experiments/base/export_december_runs.py output /path/to/extracted/traces/626* /path/to/extracted/traces/627*
```
