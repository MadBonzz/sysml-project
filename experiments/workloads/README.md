# W3 expanded streams, encoder and GPU serving pilots

Use [the runner](../../README.md#launch-one-profile) with `qwen8-r2`, `qwen8-r4` or `qwen8-r8`. Leave `W3_STREAM`, `W3_N` and `W3_FEWSHOT_PLAN` unset to load the paired files. For 14B use the corresponding `qwen14-r*` arm, a local `W3_14B_MODEL_PATH` and four 80 GB GPUs.

| Repeats | Distinct instances | Qwen 8B correct / median | Qwen 14B correct / median |
|---|---:|---:|---:|
| 2× | 1,500 | 1,425 / 22.6 s | 1,561 / 23.1 s |
| 4× | 750 | 1,386 / 22.1 s | 1,109 / 1,063.0 s, failed |
| 8× | 375 | 1,366 / 23.2 s | Cancelled before arrivals |

All streams use 138 template families, 3,000 tasks and 60 arrivals/minute. Changing the factor changes the instance mix, too. The 14B 4× result has 1,501 exceptions. Its latency describes only the surviving SQL answers.

The [versioned workloads](workloads/) contain gzip copies of the exact three 3,000-task streams and their demonstration plans. Decompress a file with `gzip -dc` to reproduce the original bytes. Use the shared-path stream copies below when reading from the team databases.

The team archive is `/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k/runs-20261206`. From this directory, run `sha256sum -c SHA256SUMS` to verify the release. [Run results and interpretation](../agent_summary.md)

* `workloads/w3_repeat{2,4,8}.jsonl` preserve the exact inputs used on Perlmutter. Use their `-shared.jsonl` counterparts to read the databases directly from the common workspace. Only the database path field changes. `workloads/plan{2,4,8}.json` contain the example-selection plans. The [stream inventory](streams.json) records the original hashes and family counts. The three DuckDB snapshots and their checksum manifest are one directory above the archive.
* `traces/` contains ten individually compressed run directories, including two unsuccessful startups. Extract with `tar --zstd -xf ARCHIVE`. The canceled 14B repeat-8 allocation produced no run directory. The [Slurm accounting export](results/slurm.psv) includes it.
* `runtime.tar.zst` contains the expanded, Q4 and split-pool launch directories. `transport-and-encoder.tar.zst` contains the NIXL wheels and CPU encoder benchmark logs and scripts. Use the existing [environment setup](../base/REPRODUCE.md) and earlier team runtime archive for the base model and environment paths.
* [runs.csv](results/runs.csv) covers all eight runs with task records. Each compressed per-question CSV is keyed by question ID within its stream. Run `python experiments/base/export_december_runs.py OUTPUT traces/6273* traces/6274*` against the extracted directories to regenerate the table and task exports. The mixed pilot records Qwen as the client-facing model in the CSV. Its per-request backend identities are in `pool.jsonl`. The split pilot's token counters reflect the client-facing reply, and its physical stage measurements are in `pool.jsonl` and `physical-metrics.jsonl`.
