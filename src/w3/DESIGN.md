# W3 design notes and historical deployment

## Proposed experiment on verified few-shot traces

Build a fixed bank of 20 question–SQL demonstrations from a disjoint calibration workload. Have a stronger model solve them using the deployed agent's tools. Execute its SQL and verify the answers against calibration references. Preserve the observable tool calls, bounded tool outputs and final SQL. Embed the example questions and retrieve five by cosine similarity. Use a frozen order for the selected examples and place them before the current question, after the stable instructions and schema context.

Replay the stream offline to compare worker-local set recurrence and shared leading tokens under random and semantic assignment. Compare similarity order with canonical order for the same five examples. Choose any prewarmed combinations using calibration data and include their setup cost and cache occupancy. In live runs compare zero-shot, question–SQL demonstrations, and tool-trace demonstrations. Toggle suffix decoding on identical trace prompts to measure its incremental effect. Report paired execution accuracy, incorrect copying, prefill time and cached prompt tokens, generated tokens, suffix acceptance, GPU time per correct answer, and cold versus warm performance. Teacher generation is a separate one-time cost. Prompt traces are available to the request-local suffix tree; explicit cross-request teacher-history seeding would be a separate intervention.

## Pending experiment on suffix decoding and incorrect SQL copies

Recorded December 2, 2026. Test whether withholding a suffix draft at the point where a retrieved query needs an edit changes the token Qwen emits and improves execution accuracy.

In gold job 62262467, 48 later tasks submitted an incorrect copy of displayed gold SQL. The first differing token fell in the second half of the final reply in 37 cases. Qwen accepted a draft at that token in 40 cases. A retrospective minimum draft probability of 0.65 would have withheld 28 of those 40 tokens and 36% of accepted draft tokens in 33 correct copies. A cap after generated reply token 96 would have withheld 30 of 40 and 68%, respectively.

Replay identical final-turn prompts, retrieved SQL and preceding tokens with greedy decoding. Reconstruct the same worker history for suffix-enabled arms. Compare suffix off, current settings, minimum draft probability 0.65, and a 96-token cap that truncates drafts crossing the boundary. At the first divergence, record the ordinary next token, the proposed token, and the emitted token in each arm. Then replay complete replies and compare paired execution accuracy, regressions on correct answers, draft acceptance and latency. Use the 48 cases for diagnosis and held-out W3 streams to evaluate the cutoff.

Also log the number of distinct prior requests supporting each continuation. This enables a separate minimum-support experiment and tests whether support falls later in a reply. The existing probability and match-length fields do not identify that count.

Start with the [four-arm reproduction guide](REPRODUCE.md) for a fresh checkout, new job IDs and links to the final reports. The sections below also describe the historical deployment and optional experiments.

The driver supports a uniform random baseline and a semantic router. Both send each natural-language task to one of four persistent vLLM replicas. Each replica owns one GPU and can continuously batch turns from multiple active tasks. The driver keeps each task's messages separate, sends all its turns to the same replica, and releases the assignment on the final model reply or on error. A restart starts fresh caches and, in the semantic arm, fresh routing profiles. Structured traces remain on disk.

The router embeds the original English question with all-MiniLM-L6-v2, attention-mask mean pooling and L2 normalization. It uses up to 256 wordpieces. Benchmark labels, reference SQL, answers and agent instructions stay out of the embedding. On Linux its inference thread pool uses the full available CPU set. A single resident model immediately processes waiting requests together, up to 16 per batch by default. There is no intentional batching delay. Batch queue and inference times are logged so a later run can compare batch sizes or justify another model process.

## Routing rule

1. During warm-up, dispatch to a least-loaded agent. Break ties by the number assigned so far and then seeded randomness. Collect distinct question texts and their embeddings in a common buffer. Each task starts immediately.
2. At 32 distinct questions, cluster the embeddings into four topics using spherical k-means with 12 seeded k-means++ initializations. Select the partition with the highest sum of within-cluster cosine similarities, requiring each group to have at least two examples and each pair of centers to have cosine similarity below 0.97. If none qualify, keep up to 64 recent distinct questions and retry on new distinct text. Both buffer sizes scale with `--warmup-questions`. These checks filter trivial groups. The underlying workload determines whether the groups have practical value.
3. Assign one topic to each agent. Of the 24 possible mappings, pick one that maximizes how many warm-up questions already landed on the matching agent. Each profile starts with up to eight central examples from its topic. Only embeddings are used for this initialization. SQL results and decoder state stay on the worker that produced them.
4. Score each subsequent question by mean cosine similarity to each profile. Visit agents in rank order. For a candidate with `a` active tasks and `N` active across the node, accept it when `(a + 1) / (N + 1) <= 0.30`. The first match gets the entire task. When every candidate would exceed 30%, pick the least-loaded agent and break ties by similarity. For example, with one task on each agent, the fifth must put one agent at 40%.
5. A first-choice assignment updates the chosen profile immediately. A capacity spill uses the selected worker's real resources and leaves its routing profile intact. Each profile keeps up to 64 embeddings. Completions release capacity. The seed defaults to 0.

MiniLM encodes the incoming question once at assignment. The router retains each profile's member embeddings and a float64 running sum. After initialization, scoring takes four dot products divided by the respective profile sizes. This gives the mean member cosine because the individual vectors have unit norm. The sum is updated when a vector enters or leaves the window. Set `W3_HISTORY_SIZE` to vary the window. It changes what history the agent remembers and the membership logging volume. It leaves the number of dot products per decision at four.

## Perlmutter

The installed copy lives at `$SCRATCH/w3-router/cpu-router`. To start the router inside an existing compute-node allocation:

```bash
cd "$SCRATCH/w3-router/cpu-router"
env/bin/python router.py --model-dir model
```

From the driver on the same node:

```bash
curl -s http://127.0.0.1:9100/assign -H 'Content-Type: application/json' \
  -d '{"task_id":"q1","question":"Which stores had the highest sales last month?"}'
curl -s http://127.0.0.1:9100/finish -H 'Content-Type: application/json' -d '{"task_id":"q1"}'
curl -s http://127.0.0.1:9100/status
```

`/assign` returns the selected zero-based worker ID, phase, scores, ranked IDs, before/after active counts, reason and routing time in milliseconds. `/status` includes the cluster sizes and the number of original assignments that match the learned mapping. A retry with the same active ID and question returns the original decision. Repeating `/finish` is safe. The driver can also call `Router.assign` and `Router.finish` directly.

For another Perlmutter account, copy these files to `$SCRATCH/w3-router/cpu-router`, run `bash setup.sh` there, then run `env/bin/python test_router.py --model-dir model` to verify the encoder, capacity rule and HTTP interface.

## W3 cold-start check

This replays the first 64 questions in file order, releasing each assignment immediately. It only reads question text. To reproduce from the installed directory:

```bash
env/bin/python test_router.py --model-dir model \
  --w3-stream /global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3/streams/w3_mix_s0.jsonl
```

On the mixed seed-0 prefix, initialization finished at arrival 32. In worker order, the cluster sizes were 16, 9, 4 and 3. Of the next 32 questions, the router sent 10, 7, 10 and 5 to the four workers. The sequential replay checks initialization and routing. Tool-cache hits, suffix acceptance and serving latency require a live experiment.

## Agent execution

### Two follow-ups to semantic run 62253159

Both variants use the original semantic router comparison, 1,000 W3 mixed-stream arrivals, seed 0 and 60 arrivals/minute. Each starts four fresh private workers on a fresh four-A100 40 GB node. The launcher checks the historical stream checksum, database paths/sizes/mtimes, Qwen checkpoint, schema briefs, encoder code, routing code and frozen agent code against the saved job. Deploy the updated driver, SQL catalog, launcher, `prepare_gold.py`, `prepare_gold.sbatch`, `check_pilot_reference.py` and `compare_followup.py` to the existing CPU-router checkout. Keep its existing encoder model, environment and original trace directories.

| W3_VARIANT | First prompt | Completed analytical SQL stored |
|---|---|---|
| `cpuformat` | Original prompt and on-demand tool. The driver serializes each analytical catalog entry in CPU RAM when created and when its status changes. Every lookup ranks the current entries using the actual search terms. | Ordinary model-generated SQL |
| `gold100` | Original on-demand catalog tool | Gold SQL and its output for input positions 1–100, ordinary inserts from position 101 |

For the gold variant, run `sbatch prepare_gold.sbatch` from the deployed checkout before allocating a GPU node. This CPU-only preparation executes the first 100 reference queries on the original database instances (deduplicating exact repeats), checks their canonical rows against the original stream, and saves columns and actual ordered rows. Each gold entry becomes visible only after its originating task has finished answering and grading, in its assigned worker's cache. Admission follows original input position even when completions arrive out of order. Previously seeded entries remain eligible for ordinary eviction. During seeding, metadata caching and sharing of identical in-flight model queries continue. The grader independently executes the model's prediction. Catalog prompts retain their original SQL, column and row-count format. An exact SQL tool hit serves the cached output with the usual tool preview.

On the login node run `W3_VARIANT=cpuformat bash run_node.sbatch --check-only` and, after CPU reference preparation, `W3_VARIANT=gold100 bash run_node.sbatch --check-only`. To run either variant, use the same allocation command as the pilot, setting its variant explicitly:

```bash
W3_VARIANT=cpuformat salloc -A m4999_g -q interactive -C 'gpu&hbm40g' -N 1 -n 1 -c 128 --gpus-per-node=4 -t 02:00:00 srun -N 1 -n 1 -c 128 --gpus-per-node=4 --cpu-bind=none bash "$PWD/run_node.sbatch"
W3_VARIANT=gold100 salloc -A m4999_g -q interactive -C 'gpu&hbm40g' -N 1 -n 1 -c 128 --gpus-per-node=4 -t 02:00:00 srun -N 1 -n 1 -c 128 --gpus-per-node=4 --cpu-bind=none bash "$PWD/run_node.sbatch"
```

Compare each new job separately with `python compare_followup.py "$SCRATCH/w3-router/traces/62253159" "$SCRATCH/w3-router/traces/NEW_JOB_ID"`. For CPU preformatting, compare catalog lookup time and post-warmup paired final-reply latency. Check first-turn catalog calls, deadline success and accuracy alongside those timings. For gold seeding, compare correctness on **questions 101–1,000** and report how many later tasks saw a gold source or hit one exactly. The full 900-task cohort is the primary comparison. Exposure is a consequence of routing and query choice, so accuracy among exposed tasks alone does not estimate the effect.

`run_node.sbatch` starts four Qwen3-8B servers on four A100-40GB GPUs, one CPU MiniLM process and the W3 driver on a single node. Each server keeps its own KV prefix cache and Arctic suffix history (maximum draft length 24). The instrumented vLLM 0.33.0 launcher uses its synchronous scheduler so verification records contain the actual scheduled draft IDs. Independent requests still run concurrently.

### Random baseline and routed comparison

Use the same stream, rate, seeds and cache scope for both jobs. Each starts with empty SQL, prefix and suffix caches. The default comparison uses private SQL caches, live query awareness and top-ten retrieval in both arms. Submit each arm separately from the installed experiment directory:

```bash
W3_ASSIGNMENT=random sbatch run_node.sbatch
W3_ASSIGNMENT=semantic sbatch run_node.sbatch
```

The random arm uses one independent uniform draw from four workers per stream position, from a separate Python random generator with `W3_ASSIGNMENT_SEED=0` by default. Arrivals use their own NumPy generator with `W3_SEED=0`. The same stream position therefore has the same random destination on a repeat, regardless of task completion order. Active counts are recorded for analysis. Each task's destination is fixed before its question is embedded. The CPU service in this arm exposes only embeddings and health, and the driver uses the embedding for SQL retrieval and for the offline comparison of worker workloads.

The semantic arm runs the cold-start clustering, similarity ranking and load cap. It reuses the same MiniLM embedding for SQL retrieval. The launcher's existing default is `semantic`. `W3_SQL_SCOPE=shared` is a separate cache experiment; switching it in just one arm would also change what the agent can retrieve.

The driver retains Aryan's DuckDB agent loop, schema briefs, 15-turn budget, 1,024-token turn limit and stored canonical-row grading. The live-aware prompt tells agents to inspect `cached_queries`, check the filters, values and grouping, rerun a fitting statement verbatim, and recheck before expensive work. Each eligible analytical cache entry retains the verbatim SQL, the originating task ID and a reference to that task's question embedding. Completed entries expose columns and row counts. Running entries identify a statement that the caller can join. Schema queries can hit the cache but stay out of the analytical catalog.

### Retrieving SQL for the prompt

The default is on-demand tool delivery. In the `vram` follow-up, the driver stages the retrieved UTF-8 catalog in a CUDA allocation on the assigned GPU before turn one. The first unfiltered catalog call copies it into the tool response and frees the allocation. A filtered first call discards it and searches with the supplied terms. Later calls retrieve fresh entries. Task cleanup frees any unused snapshot. This path uses the existing HTTP tool interface and therefore still transfers tool text through host RAM. The earlier first-prompt implementation is available explicitly with `W3_CATALOG_DELIVERY=dispatch`. In that mode, after reserving a worker, the driver reuses the question embedding to retrieve that worker's database-specific SQL examples and includes the snapshot in the first user message. The model can request a refreshed catalog or search with different terms later. Set `W3_CATALOG_DELIVERY=tool` to reproduce the earlier on-demand behavior. With awareness disabled the driver skips both delivery paths.

The `dispatch_catalog` event records candidate and selected source IDs, scores, size and retrieval time. The first `model_request` records the actual prompt. `tool_start` for `cached_queries` counts only model-initiated calls, so it can be used to measure redundant first-turn lookups.

The driver requests the router's existing vector for the task. On a catalog lookup it takes a snapshot of visible analytical statements from other tasks on the same database and in the chosen cache scope, including running statements in live mode. It computes one cosine per distinct originating task represented in that snapshot. Statements are ranked by 80% source-question cosine and 20% word overlap with their raw SQL. Overlap is the fraction of distinct search words present in the SQL, including identifiers and literal values. By default these words come from the question. The agent can pass a short list of `terms` such as `["net_profit", "1999"]` to focus on a particular tool step. Tied scores favor running entries and then recency within each status.

By default the tool returns up to ten entire statements within 32,768 characters of serialized tool output. If a statement exceeds the remaining budget the tool tries the next one. A cache eviction or failure removes the statement from the candidate set automatically. To compare relevance against the previous running-first recency ordering at the same prompt budget, run matched cells with `W3_CATALOG_POLICY=relevant` and `W3_CATALOG_POLICY=recent`. Both accept `W3_CATALOG_K` and `W3_CATALOG_CHARS`. The earlier four-entry setting used `W3_CATALOG_K=4 W3_CATALOG_CHARS=4096`. The offline replay accepts the corresponding `--catalog-k` and `--catalog-chars` options. SQL lookup and in-flight coalescing continue to require the exact database, SQL and fetch limit.

Each `catalog_lookup` logs the visible execution IDs, terms, selected IDs and score components, budget skips, returned character count and retrieval time. Join those IDs to the source SQL and task. The router records `profile_score_ns` separately from MiniLM and end-to-end time. To replay retrieval offline on consecutive W3 tasks, export the code using the [historical analysis guide](REPRODUCE.md#rebuild-the-historical-w3-analyses), then run `benchmark_retrieval.py STREAM --n 1000 --model-dir model --out report.json` in an environment containing the router and sqlglot dependencies. The replay uses prior eligible reference SQL as a proxy for generated SQL. It measures retrieval availability and recall, independent of live model behavior.

On the first 1,000 seed-0 mixed W3 tasks, the SQL admission policy accepted 676 reference statements counting repeats. With sequential arrivals and a private catalog, an exact earlier reference statement was available on 293 tasks. Relevance returned it within four entries on 274 of those tasks, and recency returned it on 66. With a shared catalog the counts were 328 and 30 out of 372. These counts measure retrieval opportunity. The live trace report separately counts actual reuses whose source appeared in the agent's most recent catalog response. Full setup and measurements are in the [CPU replay report](../../artifacts/w3-router-cpu-check/retrieval-1000.json).

On the same replay, top ten with the 32,768-character budget surfaced the exact reference SQL in 293 of 293 private opportunities and 363 of 372 shared opportunities. Every lookup with ten or more eligible statements returned the ten highest-ranked statements (796 private lookups and 949 shared). Median tool output was 6,843 characters for private caches and 6,969 for shared. With the previous 4,096-character budget, only 28 of those private lookups and 33 of those shared lookups fit ten statements. See the [top-ten replay](../../artifacts/w3-router-cpu-check/retrieval-top10-32768.json) and the [fixed-budget comparison](../../artifacts/w3-router-cpu-check/retrieval-top10-4096.json).

The SQL cache uses DuckDB’s parsed statement, database path and fetch limit on immutable W3 snapshots. The key omits source positions so formatting variants can share completed and in-flight work. Each lookup logs whether it reused a differently spelled statement, and the catalog displays the original SQL. Each private cache holds up to 256 entries, serves eligible completed hits, and lets concurrent callers wait for a single execution. The shared SQL cache holds 1,024 entries for the same total capacity. Failed executions are released and remain in the trace. The current policy (`duckdb_snapshot_v2` in `sql_lookup`) walks DuckDB’s parsed query, including CTEs, set operations, aggregates and windows. It checks benchmark table references, DuckDB function stability and built-in macro bodies. External or session-dependent inputs, sampling and unordered limits bypass reuse. The published pilot used the earlier plain-SELECT policy; its `sql_context.py` is available at commit `efba576c76eaf156cc630e9fe1e9f974ed4af8cc`. The driver supports `W3_AWARENESS=off|cached|live` and `W3_SQL_SCOPE=private|shared`. The shared option changes the SQL cache and catalog only. Engine KV and suffix state remain local to each GPU.

On Perlmutter, the installed router code lives under `$SCRATCH/w3-router/cpu-router`. For a full run, stage the model with `bash setup_agents.sh --model` and provide the three read-only DuckDB files under `$SCRATCH/dbkv/{tpch,tpcds}` (or set `W3_DB_ROOT`). Then submit `sbatch run_node.sbatch` from the installed directory. The default is the first 1,000 seed-0 mixed W3 tasks at 60 Poisson arrivals per minute, including the first 60 seconds of warm-up, then the driver waits for every submitted task to finish. The launcher checks prerequisites before starting the servers. `W3_N`, `W3_RATE` and `W3_BATCH` control count, rate and encoder batch size.

## Trace contents

Each job has its own directory under `$SCRATCH/w3-router/traces/$SLURM_JOB_ID`. Standalone router starts print their trace path and accept `--trace-dir`. Each JSONL event carries wall-clock and monotonic nanoseconds and a per-file sequence number. Use the run directory, task ID, assignment number, worker ID, turn request ID and SQL execution ID for joins. Wall time aligns GPU telemetry. Monotonic timestamps measure elapsed time on this single-node setup.

In the random arm, `agents-*.jsonl` contains the assignment, stream position, load before/after, local dispatch timing, release and a separate `dispatch_embedding` event with the vector and embedding round-trip time. `encoder-*.jsonl` contains MiniLM batch timings. Both arms record the assignment policy and seed, plus `client_prepare_ns` from arrival until the task can make its first model request. The offline report computes the same per-worker workload similarities and reuse metrics for both arms. Semantic routing profiles and router latency are reported only for the semantic arm.

| Files and events | What can be reconstructed |
| --- | --- |
| `router-*.jsonl` | Every assignment, active retry, conflicting retry and release. The raw question and normalized embedding appear once per assignment. `profile_routes_before` lists the exact assignment numbers scored for each worker. The trace includes all scores, rank, cap, reason, load before/after, profile update, embedding interval and total router time. Initialization records the warm-up sample, cluster mapping and selected examples. Live `embedding_batch` events contain task IDs, enqueue/start/end times, token IDs, lengths and truncation flags. |
| `agents-*.jsonl` | Ordered stream position, scheduled and actual arrival, reference labels/SQL/rows for offline evaluation, route timing seen by the caller, each turn's request settings and added messages, complete model reply including tool-call IDs/arguments and reported token usage, every tool invocation and exact text returned, exceptions, last reply, final SQL, correctness and task end. Append `messages_added` in turn order within each task to reconstruct the complete prompt. Reference fields are evaluator-only. |
| SQL events and `results-*.jsonl` | Every execution's SQL, worker, turn, tool, source ID, schema/types, result chunks with row offsets, timing, errors and completeness. Every cache lookup records hit, miss, bypass or coalesced wait. Hits and waiters point to the originating execution's rows. Catalog tool replies preserve what was actually visible. Evictions identify the source removed. Grading and internal schema lookups are labeled separately. |
| `engine-w*-*.jsonl` | External turn-to-engine request mapping, native suffix history start/stop/eviction, prompt token IDs, per-step suffix pattern, proposed IDs, match length, score and probabilities, scheduled IDs, sampled output and actual drafted/invalid/accepted counts from vLLM verification. Decode-step batches, running/waiting requests, KV occupancy, prefix queries/hits/reset, preemptions and aggregate suffix counters are also recorded. The native tree does not identify a historical donor request for each match. |
| `gpu-samples.csv`, `workers.tsv`, server logs and run metadata | One-second GPU utilization, memory usage, power and clocks by GPU UUID, worker-to-GPU mapping, model snapshot, package versions, engine configuration, agent source hashes, stream checksum, database paths/sizes/timestamps, warm-up, drain and rate. |

JSON encoding and disk writes use a bounded background queue per writer. If storage falls behind, producers wait to preserve events. Full result capture is the default: successful generated SQL and grading SQL are drained once and saved in chunks, while the agent sees Aryan's original bounded tool preview. Draining and writing large results can add latency. Use `W3_RESULTS=returned` to capture only the rows the original harness fetches and keep an identical capture setting across timing comparisons. Interrupted queries have an error and an incomplete marker. Cache hits refer to the original snapshot. Before normal job teardown the launcher waits for the engine trace writers to drain. A killed job can leave a partial trace.

## Offline analysis

```bash
env/bin/python analyze_trace.py "$SCRATCH/w3-router/traces/JOB_ID" --window 100 --out windows.json
```

Windows follow assignment order. For each window, the report gives average cosine similarity within and across workers, a four-by-four pairwise similarity matrix, and the same measurements for the routing profiles at the window boundary. Actual assignments include load spills. The profiles contain the examples used for future scoring. This lets the two evolve differently. Reports also include per-worker template distributions, tool counts, raw SQL lookup outcomes, eligible analytical cache-hit and coalescing rates, prefix-token hits, suffix acceptance and router p50/p95. A missing denominator produces JSON `null`. The suffix denominator is drafted tokens minus grammar-invalid tokens. Acceptance events are credited to the owning task's assignment window. Inspect unmatched verification events and successful model replies without an engine mapping before interpreting rates.
