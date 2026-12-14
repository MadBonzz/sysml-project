# Live SQL Cache Placement & Auto-Verify Study (`aditya-eval`)

This directory records two evaluation tracks on the 1,000-task W3 mixed stream (`w3_mix_s0.jsonl`, seed `0`, 60 Poisson arrivals/min) using four A100-40GB GPUs (`gpu&hbm40g`) on Perlmutter with `Qwen/Qwen3-8B`, vLLM 0.33, Arctic suffix decoding (`num_speculative_tokens = 24`), and read-only DuckDB snapshots (`tpch_sf10`, `tpch_sf100`, `tpcds_sf10`) staged on `$SCRATCH/w3-data`.

Each row below is a single full-stream replay. Accuracy counts all 1,000 scheduled arrivals; latency is arrival-to-last-model-reply over answered tasks (excluding grading time). All 8 full 1,000-task jobs completed (`exit 0:0`) using **3.41 GPU node-hours** total (plus `0.424` GPU node-hours for 60-task smoke `62776878` and `0.004` CPU node-hours for DB staging `62775795`).

---

## 1. 0-GPU Thinking Error Audit

Before running GPU repairs, [experiments/aditya/audit_thinking_errors.py](../aditya/audit_thinking_errors.py) classified task outcomes across archived W3 `.jsonl.gz` logs into mutually exclusive buckets ([thinking_error_audit.md](thinking_error_audit.md), [thinking_error_audit.csv](thinking_error_audit.csv), [thinking_error_audit.json](thinking_error_audit.json)).

| Run | Model / Mode | Correct | Fixable SQL Errors | Breakdown (`NoCol` / `Oper` / `Syntax` / `NoTbl`) | Timeout | Wrong/Empty Rows | Fixable on `tpcds_sf10` |
|---|---|---:|---:|---|---:|---:|---:|
| `62683660` | Qwen3-8B thinking 3-shot (60/min) | 346 (34.6%) | **216 (21.6%)** | **183** / 21 / 8 / 4 | 62 | 375 | **195 (90.3%)** |
| `62682403` | Qwen3-8B thinking 3-shot (40/min) | 370 (37.0%) | **238 (23.8%)** | **190** / 32 / 12 / 4 | 29 | 363 | **211 (88.7%)** |
| `62717505` | Qwen3-14B thinking 3-shot (60/min) | 414 (41.4%) | **180 (18.0%)** | **132** / 32 / 16 / 0 | 38 | 368 | **150 (83.3%)** |
| `62678917` (ctrl) | Qwen3-8B thinking 0-shot (2,202 tool calls) | 226 (22.6%) | **73 (7.3%)** | 47 / 17 / 4 / 5 | 97 | 604 | 67 (91.8%) |

Skipping DuckDB tool calls in 3-shot thinking mode roughly tripled non-timeout SQL errors relative to 0-shot thinking (`73` → `216`–`238` on 8B), with **83.3%–90.3%** concentrated on the 24-table `tpcds_sf10` schema and dominated by `no_such_column`.

---

## 2. Live SQL Cache Retrieval & Prompt Placement (6 Runs)

All six non-thinking `Qwen/Qwen3-8B` arms used semantic worker routing and CPU preformatting (`preformat = true`). The first four arms (`62780909`–`62780914`) kept the `cached_queries` tool exposed; the two `-notool` follow-ups (`62794876`, `62794875`) set `hide_catalog_tool = true` to remove tool-calling inertia and isolate prompt placement.

| Profile (Slurm Job) | Policy & Delivery | Answered / 1k | Correct / 1k | Acc on Answered | Context Errors | Median (s) | Mean (s) | p90 (s) | p95 (s) | p99 (s) | Turn-1 KV Hit | All-Turn KV Hit | Avg Turn-1 Tokens | Mean Turns | `cached_queries` Calls (Mean Wait) | DB Cache Hit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `live-recent-tool` (`62780909`) | `recent + tool` | 962 | 111 (11.1%) | 11.54% | 25 | 22.89 | 69.40 | 198.46 | 267.26 | 495.42 | 96.89% | 89.96% | 4,294 | 8.49 | 1,490 (4.66 s) | 10.99% (136) |
| `live-relevant-tool` (`62780912`) | `relevant + tool` | 973 | 134 (13.4%) | 13.77% | 12 | **8.46** | 21.71 | 38.15 | 73.08 | 311.98 | **97.02%** | 92.65% | 4,292 | 8.15 | 1,228 (0.02 s) | 16.29% (186) |
| `live-relevant-sysprefix` (`62780913`) | `relevant + system_prefix` (tool kept) | 820 | 98 (9.8%) | 11.95% | 167 | 9.59 | **20.57** | **35.29** | **60.68** | **224.46** | 8.95% | 82.58% | 6,172 | 6.83 | 2,731 (0.00 s) | 6.59% (38) |
| `live-relevant-dispatch-guard` (`62780914`) | `relevant + dispatch + guard` (tool kept) | 860 | 127 (12.7%) | **14.77%** | 127 | 9.63 | 25.12 | 45.40 | 108.23 | 330.26 | 78.08% | 91.04% | 5,315 | 8.95 | 2,475 (0.16 s) | 14.11% (124) |
| `live-relevant-sysprefix-notool` (`62794876`) | `relevant + system_prefix` (**no tool**) | **981** | 120 (12.0%) | 12.23% | **0** | 52.80 | 137.74 | 419.77 | 597.70 | 726.21 | **6.29%** | **45.49%** | 6,162 | **6.76** | **0** | 16.89% (293) |
| `live-relevant-dispatch-guard-notool` (`62794875`) | `relevant + dispatch + guard` (**no tool**) | 980 | **138 (13.8%)** | 14.08% | 9 | 10.21 | 40.07 | 111.02 | 207.53 | 447.14 | 72.08% | **93.41%** | 5,596 | 8.12 | **0** | **28.41% (493)** |

*Caveat:* `62780913`'s low apparent p95 (`60.68 s`) reflects survival censoring because 167 longer multi-turn tasks terminated early with `llm_error:context`.

### Key Takeaways

1. **Semantic retrieval beats recency (`62780912` vs `62780909`):** Switching from latest-$N$ recency to semantic top-$k$ lifted accuracy from `111` to `134` correct (`+20.7%` relative; `61` unique solves vs `38` for recency), cut median latency **2.71×** (`22.89 s → 8.46 s`; `12.72 s → 3.62 s` across the 73 tasks solved by both) and p95 **3.66×** (`267.26 s → 73.08 s`), raised DB cache hits (`10.99% → 16.29%`), and collapsed `cached_queries` queuing wait (`4.66 s → 0.02 s`).
2. **Tool-calling inertia confound (`62780913` & `62780914`):** Leaving `cached_queries` in the tool list alongside Turn-1 prompt injection caused Qwen3-8B to re-invoke `cached_queries` **2× more often** (`2,731` and `2,475` calls vs `1,228`), exhausting the 32K context window on `167` and `127` tasks.
3. **Confound-free placement (`62794876` vs `62794875`, `hide_catalog_tool = true`):**
   - **Before `[System + Schema Brief]` (`62794876`):** Prepending dynamic catalog entries breaks vLLM's left-to-right prefix tree, collapsing Turn-1 KV hits to **6.29%** (all-turn **45.49%**) and inflating latency to **52.80 s** median / **597.70 s** p95 (`120` correct, `16.89%` DB hit).
   - **After `[System + Schema Brief]` + `min_score=0.45` + `sqlglot` `filter_guard` (`62794875`):** Preserving the static prefix recovers **72.08% Turn-1 KV / 93.41% all-turn KV reuse**, cuts median latency **5.2×** (`10.21 s`), cuts context errors **93%** (`127 → 9` vs tool-kept `62780914`), and achieves a record **28.41% DB cache hit rate (493 hits)** and **138/1,000 correct** (highest 0-shot non-thinking accuracy in the series). In `62780914`, `min_score = 0.45` suppressed `16,306` low-score candidates and `filter_guard` emitted `2,836` predicate-literal warnings.

---

## 3. 1-Turn SQL Auto-Verify & Schema-Grounded EXPLAIN Repair

Evaluates automatic 1-turn verification of the first terminal SQL candidate in `Qwen/Qwen3-8B` 3-shot thinking mode (`8,192` max tokens), comparing full query execution (`62780915`) against `<10 ms` `EXPLAIN` plus exact `DESCRIBE` schemas for referenced tables (`62795708`, mean `5.15` tables shown).

| Metric | Baseline `qwen8` (`62683660`) | Exec Auto-Verify (`62780915`) | `EXPLAIN` + Schema Repair (`62795708`) |
|---|---:|---:|---:|
| Answered / 1,000 | 999 | 1,000 | **1,000** |
| Correct / 1,000 | 346 (34.6%) | 341 (−5; 50↑ / 55↓) | **357 (+11; 52↑ / 41↓)** |
| Mean Verify Time / Timeouts | — | 3,120 ms / **146 timeouts** | **7.89 ms (395× faster) / 0 timeouts** |
| Repairs → Valid SQL → Exact Match | — | 222 → 104 → 8 | **227 → 115 (50.7%) → 13** |
| Median / p95 Latency | **37.28 s / 95.74 s** | 51.47 s / 193.67 s | 50.77 s / **171.83 s** (−21.8 s vs exec) |
| Turn-1 KV Prefix Hit | 83.51% | 83.37% | 82.66% |

Replacing execution with `EXPLAIN` + `DESCRIBE` schemas eliminated all `146` verification timeouts, accelerated verification **395×** (`3,120 ms → 7.89 ms`), cut p95 by `21.8 s`, and lifted accuracy from `341 → 357` (`+11` over `346` baseline). However, `p95` remains higher than baseline (`171.83 s` vs `95.74 s`) because `227` extra 8,192-token thinking turns add **+23% GPU decode load**, and `102` of `115` syntactically valid repairs still returned wrong rows—indicating that `EXPLAIN` is most effective as a fast escalation signal to a stronger model rather than an in-place 8B retry.

---

## 4. Reproducing & Inspecting Results

Raw Perlmutter trace directories are stored under `/pscratch/sd/a/ac3354/w3-router/traces/` (`62780909`, `62780912`–`62780915`, `62794875`, `62794876`, `62795708`). Collated summary metrics are recorded in [full_experiment_summary.json](full_experiment_summary.json).

```sh
# 0-GPU error audit over archived task outcomes (Perlmutter)
python3.11 experiments/aditya/audit_thinking_errors.py \
  --out-json experiments/aditya/thinking_error_audit.json \
  --out-md   experiments/aditya/thinking_error_audit.md \
  --out-csv  experiments/aditya/thinking_error_audit.csv

# Validate inputs and resolved profile settings locally or on a login node
python3.11 experiments/base/eval.py show live-relevant-dispatch-guard-notool
python3.11 experiments/base/eval.py check live-recent-tool
python3.11 experiments/base/eval.py check live-relevant-tool
python3.11 experiments/base/eval.py check live-relevant-sysprefix-notool
python3.11 experiments/base/eval.py check live-relevant-dispatch-guard-notool
python3.11 experiments/base/eval.py check qwen8-autoverify
python3.11 experiments/base/eval.py check qwen8-explain-repair

# Run a single profile inside a 4× A100-40GB allocation
salloc -A m4999_g -q interactive -C 'gpu&hbm40g' -N1 -n1 -c128 \
  --gpus-per-node=4 -t 01:15:00 \
  srun -N1 -n1 -c128 --gpus-per-node=4 --cpu-bind=none \
  python3.11 experiments/base/eval.py run live-relevant-dispatch-guard-notool
```


## Running the matrix from the reorganized repository

Use [the common setup](../../README.md#perlmutter-setup) first. From the root run `sbatch experiments/aditya/run_aditya_matrix.sbatch` for the original four placement arms. Set `W3_PROFILES` to a space-separated list of names from [profiles.toml](profiles.toml) to select other arms. The original agent-path checks contributed in this PR remain in [agent_trace_audit.py](agent_trace_audit.py). Run it in the agent environment with W3_AGENT_DIR set to the staged DuckDB agent directory.
