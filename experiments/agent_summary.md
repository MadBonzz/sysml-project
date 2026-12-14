# Agent-aware SQL serving on Perlmutter

This is the experiment record for the Cornell team’s four-worker W3 pilot. In the original eleven-arm series, CPU preformatting with semantic routing produced the lowest median time to final SQL (9.3 s). In the original non-thinking Qwen3-8B series, three canonical demonstrations with ordinary prefix-cache management produced the highest execution accuracy (248/1,000), at a median of 122.5 s. Protecting frequent prefixes and substituting similar resident examples raised first-turn prefix reuse and shortened latency relative to the three-example control, with 19 fewer correct answers. Each reported arm represents one workload replay.

## Workload and measurement

The original eleven completed arms replayed the first 1,000 questions from Aryan’s seed-0 mixed W3 stream at 60 Poisson arrivals/minute. An instance is one parameterized SQL query on one database. A template is the family that generates such instances. Multiple questions can express the same instance. The database files are immutable TPC-H SF10, TPC-H SF100, and TPC-DS SF10 snapshots. The separate 3,000-task repeat-factor variants and the 20 held-out teachers are workload assets. The expanded-workload section reports 3,000-task measurements. The model-routing study also uses 200 separate calibration questions.

In the original series, each of four A100-40GB GPUs ran an independent Qwen3-8B vLLM worker capable of serving several tasks concurrently. An assignment pins the whole conversation to one worker. Workers have private prefix KV, suffix histories, SQL result caches and catalogs. The live agent has a 32,768-token context, a 1,024-token per-reply allowance and up to 15 assistant replies. Tools include schema inspection, table samples, SQL execution and retrieval of earlier SQL. A shared 32-worker CPU pool services tools and grading. Grading compares query results to the reference, so a different SQL spelling can earn full credit.

Latency runs from recorded arrival to final reply for tasks producing SQL. Accuracy counts all 1,000 submissions, including unanswered tasks as incorrect. A task’s grading time falls outside its latency, though grading competes with other tasks for CPU resources. The original four arms and the five-shot arms used a 180-second drain deadline. Unfinished tasks are absent from latency percentiles. The original three-shot arms used no benchmark drain deadline. Later Granite jobs still faced a four-hour Slurm wall-time limit.

## Results across runs

All latency columns are seconds. DB hit is completed result-cache hits divided by SQL lookups. Concurrent requests coalesced behind an in-flight execution have their own outcome. The linked CSV also includes first-turn and all-turn prefill hits, suffix acceptance, accepted tokens per 100 reported output tokens, catalog use and trace flush counts.

| Method | Slurm job | Final SQL | Correct / submitted | Median | Mean | p90 | p95 | p99 | DB hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random assignment | 62253158 | 946 | 12.4% | 26.1 | 55.9 | 130.6 | 197.0 | 367.3 | 13.82% |
| Semantic routing | 62253159 | 963 | 13.0% | 16.6 | 47.7 | 135.2 | 204.1 | 354.8 | 15.55% |
| Semantic + gold seed (first 100) | 62262467 | 932 | 19.5% | 15.7 | 34.7 | 66.5 | 145.7 | 312.2 | 15.52% |
| Semantic + CPU-preformatted cache | 62262862 | 969 | 10.3% | 9.3 | 23.2 | 40.3 | 74.8 | 281.7 | 18.23% |
| 5-shot similarity order | 62469189 | 649 | 19.4% | 87.1 | 146.5 | 355.8 | 444.6 | 660.2 | 1.03% |
| 5-shot canonical order | 62469189 | 716 | 20.9% | 86.4 | 157.0 | 411.8 | 511.8 | 651.3 | 2.66% |
| 3-shot canonical control | 62475218 | 982 | 24.8% | 122.5 | 222.3 | 603.0 | 717.8 | 935.2 | 1.67% |
| 3-shot frequency admission | 62477400 | 983 | 22.6% | 146.6 | 230.4 | 594.3 | 701.2 | 894.6 | 1.45% |
| 3-shot admission + substitution | 62477400 | 984 | 22.9% | 95.5 | 171.9 | 460.9 | 570.8 | 795.5 | 1.84% |
| 3-shot substitution + broad SQL cache and parsed keys (60 s) | 62554329 | 984 | 23.4% | 107.2 | 167.5 | 412.0 | 536.6 | 812.7 | 4.54% |
| 3-shot substitution + broad SQL cache and parsed keys (90 s) | 62560805 | 982 | 21.7% | 101.1 | 174.8 | 489.4 | 619.6 | 839.2 | 4.80% |

[Full precision metrics and cache counters](results/reports/all-methods.csv) · [Matched-task latency, TTFT and TPOT](fewshot/specialization/matched-latency.md)

## Cache and decoding counters

The following counters distinguish GPU prefix hits, verified suffix proposals and use of the CPU catalog. Prefix percentages weight tokens. Suffix acceptance uses valid proposed tokens as its denominator. Catalog use counts tasks with at least one catalog call. A catalog call may return relevant SQL even when no completed result-cache hit occurs.

| Method | First-turn prefix hit | All-turn prefix hit | Suffix acceptance | Tasks calling catalog |
|---|---:|---:|---:|---:|
| Random assignment | 97.0% | 90.0% | 60.2% | 95.0% |
| Semantic routing | 97.0% | 89.7% | 62.8% | 94.9% |
| Semantic + gold seed (first 100) | 97.0% | 90.6% | 63.5% | 94.3% |
| Semantic + CPU-preformatted cache | 97.0% | 92.3% | 63.5% | 94.5% |
| 5-shot similarity order | 51.1% | 62.3% | 60.6% | 90.0% |
| 5-shot canonical order | 57.3% | 65.9% | 58.9% | 88.9% |
| 3-shot canonical control | 76.7% | 74.7% | 63.0% | 89.2% |
| 3-shot frequency admission | 78.3% | 77.1% | 62.5% | 89.3% |
| 3-shot admission + substitution | 83.7% | 80.7% | 62.8% | 89.7% |
| 3-shot substitution + broad SQL cache and parsed keys (60 s) | 83.0% | 76.4% | 63.9% | 89.2% |
| 3-shot substitution + broad SQL cache and parsed keys (90 s) | 81.9% | 79.0% | 63.7% | 89.3% |

## 1. Random assignment and semantic routing

The random baseline already has private SQL reuse, context-aware retrieval, vLLM prefix caching and suffix decoding. This comparison tests the worker assignment decision. CPU MiniLM embeds each arriving question once. After a cold start, each worker’s profile tracks a rolling history of up to 64 examples. Because embeddings are normalized, dotting the incoming vector with the mean vector gives the mean of its cosine similarities to the history. Routing scores all four profiles and checks projected load with a 1.2× uniform-share target. The initial clustering uses distinct questions to give empty workers meaningful profiles.

Among the 918 questions answered in both runs, median latency fell from 24.84 to 16.31 s. The matched p95 rose from 194.83 to 200.72 s. Specialization improved typical response time while expensive SQL and waiting still dominated the tail. Correct answers rose from 124 to 130. The original figure book also uses post-warm-up cohorts for some plots. Use the cohort printed on the plot when comparing it with the all-arrival table above.

[Routing figure book](routing/results/comparative-figures.pdf) · [Combined original reports](results/reports/W3%20SQL%20agent%20experiments.pdf)

## 2. Gold seeding and preformatting

**Gold seeding.** For the first 100 arrivals, the broker publishes verified reference SQL and results to the private catalog after the task. Subsequent admissions use model-generated results. Suffix histories continue to use model output. Positions 101–1,000 are therefore the primary test of whether access to better *past* answers helps. Correctness over those 900 rose from 116 to 179. Paired outcomes included 113 gains and 50 losses. Gold occupied 36.13% of eligible candidate slots and 49.01% of displayed slots in the exposure analysis. Selection depends on the task and available history, so the observed association between individual gold exposures and correctness does not isolate the effect of any one retrieved row.

**VRAM staging pilot.** The prototype staged a complete catalog response at assignment. All first 196 tasks received one. None of the first 322 catalog calls consumed it because the calls supplied extra search terms that triggered live retrieval. The run stopped early and has no full-workload score.

**CPU preformatting.** Each worker formats a catalog entry when it is published or updated. The tool can then rank current entries using the question and optional search terms and assemble the envelope from preformatted entries. The top-ten search combines semantic and lexical scores with weights 0.8 and 0.2. In the formatting replay, the measured operation fell from 73.8 to 1.05 microseconds. The live matched median fell from 16.38 to 9.25 s. The much larger end-to-end gain includes changes in waiting, tool traffic and concurrent execution order. Accuracy fell from 130 to 103 correct in the live comparison. A single replay cannot attribute those 27 changes solely to serialization.

[Gold exposure and paired analysis](cache/gold/report.pdf) · [Preformatting timings and attribution](cache/preformat/report.pdf)

## 3. Held-out demonstrations and prompt order

The teacher bank contains 20 validated demonstrations drawn across the three databases (10 DS SF10, five H SF10 and five H SF100). Holdout identity is database tenant plus gold SQL. See the audit for overlap checks. The Codex CLI teachers used gpt-6.2-sol at high reasoning effort with the SQL agent tools and each accepted answer was executed and verified. Prompt construction keeps the example question, recorded assistant messages, tool calls and final SQL. Long demonstration tool outputs are replaced by a truncation marker. The live system instructions, tool definitions and current schema appear once. Teacher traces served as demonstrations in these runs. No arm independently tested seeding the suffix tree with teacher tokens.

Five examples were retrieved from 20 by question similarity. Similarity order places the highest-ranked first. Canonical order sorts the same selected IDs by a fixed ordering to increase exact prefix reuse. The historical drain deadline canceled unfinished work three minutes after the last scheduled arrival. It canceled 342 tasks in similarity order and 274 in canonical order. Canonical order raised first-turn prefix hits from about 51% to 57% and correct answers from 194 to 209 by that deadline.

In the five-shot specialization analysis, 282 distinct unordered sets appeared out of 15,504 possible. Of the observed sets, 110 appeared once. The ten most common accounted for 189 assignments. The four workers received 216, 245, 286 and 253 assignments. At the first 100-task window the within-worker and across-worker mean cosines were about 0.392 and 0.369. In the last window they were 0.411 and 0.321. The widening separation varied between windows. Replaying a longer stream could change both membership and queue length.

With three canonical examples, 748 tasks produced final SQL and 223 were correct by the five-shot deadline. Median latency on that answered subset was 61.93 s. With the same run allowed to finish, 982 produced SQL and 248 were correct. Only 25 of the additional 234 answers were correct. Deadline survivors are a selected subset, so extrapolating early answered accuracy to all arrivals overestimates accuracy here.

[Teacher and workload audit](fewshot/audit.json) · [Three vs. five deadline comparison](fewshot/62475218-comparison.md) · [Specialization and load plots](fewshot/specialization/specialization.pdf)

## 4. Frequency admission and resident-set substitution

The three-shot control uses ordinary vLLM prefix caching. Frequency admission tracks naturally requested demonstration sets per worker on CPU and protects selected prefixes within a budget of 20% of KV blocks. Prefix blocks can be shared between combinations. A challenger needs greater observed frequency to displace protected content. Ordinary caching continues in the remaining space.

Substitution additionally considers a resident alternative when the natural set cannot supply the protected hit. An alternative must share two of three example IDs, be compatible with the schema, and lose at most 0.02 in mean question-to-example similarity. Only the natural set earns demand credit. A rephrasing replay measured a median mean-score gap of 0.02222 for single-example swaps, providing a workload-specific scale for the threshold.

First-turn prefix hit rates were 76.68%, 78.27% and 83.71% for control, admission and substitution. The verified protected hits were 337/337 and 523/523 for the two policies. Substitution changed 171 assignments. The three arms answered respectively 27, 24 and 16 of those 171 questions correctly. Assignment and execution histories also differed between runs. Higher prefix reuse reduced uncached prefill, but did not preserve all of the accuracy of the control.

In the substitution run, mean final-reply time was 171.92 s. Per answered task, mean waiting for tool execution to start was about 76.25 s, tool execution 32.19 s, token generation 27.58 s and vLLM queuing 17.56 s. The catalog tool itself executed in about 1.1 ms/call but waited about 14.79 s/call to start. SQL execution accounted for much more CPU work. Prompt caching alone cannot remove those waits.

[Admission and substitution outcomes](fewshot/62477400-policy-comparison.json) · [Latency decomposition](fewshot/62477400-substitution-latency-breakdown.csv) · [Tool breakdown](fewshot/62477400-substitution-tools.csv)

## 5. Broader SQL eligibility, parsed keys and execution timeouts

Few-shot prompts changed how agents used SQL. Exact SQL repeated on the same worker and database in roughly 38–40% of calls, yet 431 of 737 repeats bypassed the cache in the substitution run. The original plain-SELECT rule excluded common table expressions introduced with WITH. Failed executions also left no result to reuse. These mechanisms explain why repeated SQL could coexist with a low hit rate.

The combined arm tests two changes together. The broker checks DuckDB’s parsed read-only query, including CTE bindings, set operations, windows and function stability. It admits eligible computations over the immutable W3 snapshot. Its key retains the database identity, parsed SQL and fetch limit while ignoring source positions. Sampling, external or session-dependent inputs and unsafe unordered limits bypass reuse. A completed hit and a caller joining an in-flight execution are counted separately.

Relative to ordinary substitution, bypasses fell from 1,240 to 77. Completed hits rose from 36/1,961 to 72/1,587, coalesced calls from 56 to 61, and physical executions fell from 1,869 to 1,454. Correct answers rose from 229 to 234. The p95 fell by 34 s, while the median rose by 12 s. The combined run cannot separate eligibility and key normalization effects.

The final arm increased the agent SQL timeout from 60 to 90 s while retaining a 60 s grading timeout. Agent executions timing out fell from 413/1,454 to 288/1,375. SF100 accounted for 404 and 285 timeouts respectively. Twenty eventually successful executions above 60 s entered the cache. Three of those entries later yielded six completed hits and two coalesced calls. Aggregate agent DB work rose from 7.85 to 8.58 hours. Completed cache hits were 72 vs. 71, and the mean and tail latency increased. The longer timeout rescued some reusable results, but the pilot did not show enough subsequent reuse to repay the extra work.

[Combined cached-SQL experiment](fewshot/62554329-combined-cache-results.json) · [60 vs. 90 seconds](fewshot/62560805-timeout90-results.json)

## 6. December model, reasoning and load experiments

The team replayed the same 1,000 W3 questions in twelve additional arms. Nine finished the workload. The initial Granite pilot was interrupted for a prompt revision, and two Granite reasoning runs reached Slurm's four-hour wall-time limit. A thirteenth trace directory records the independent Granite tokenizer bootstrap. It contains no benchmark tasks. Each three-shot arm used canonical ordering with frequency-based prefix admission and substitution. The table uses 60 tasks/min unless labeled 40/min.

The first five rows used thinking disabled with 1,024 output tokens per reply. The remaining seven enabled thinking with 8,192 tokens per reply. The 8B models used four 40 GB A100s and Qwen3-14B used four 80 GB A100s. Accuracy here counts a correct grade only when the agent produced final SQL. Latency covers answered tasks from arrival to final reply and excludes grading.

| Model and arm | Job | Finished / answered | Correct SQL / 1,000 | Median (s) |
|---|---:|---:|---:|---:|
| Granite 8B, initial prompt, interrupted | 62672731 | 443 / 116 | 58 | 100.3 |
| Qwen 8B, 3-shot, 40/min, broader cache | 62672784 | 1000 / 977 | 218 | 51.0 |
| Granite 8B, revised prompt, 0-shot | 62674754 | 1000 / 758 | 155 | 814.4 |
| Granite 8B, revised prompt, 3-shot | 62674754 | 1000 / 845 | 321 | 657.8 |
| Qwen 8B, 3-shot, 40/min, original cache | 62675726 | 1000 / 983 | 228 | 38.7 |
| Qwen 8B, semantic routing | 62677205 | 1000 / 998 | 243 | 382.8 |
| Qwen 8B, preformatted SQL catalog | 62678917 | 1000 / 1000 | 226 | 328.7 |
| Granite 8B, 0-shot, timeout | 62681833 | 960 / 685 | 356 | 3,092.6 |
| Qwen 8B, 3-shot, 40/min | 62682403 | 1000 / 1000 | 370 | 24.8 |
| Qwen 8B, 3-shot, 60/min | 62683660 | 1000 / 999 | 346 | 37.3 |
| Granite 8B, 3-shot, timeout | 62692534 | 863 / 829 | 433 | 2,192.4 |
| Qwen 14B, 3-shot, 80 GB GPUs | 62717505 | 1000 / 1000 | 414 | 33.5 |

**Qwen and the effect of demonstrations.** At 60/min with thinking enabled, three-shot Qwen3-8B produced 346 correct answers versus 226 for the zero-shot preformatted catalog. Median latency fell from 328.7 to 37.3 seconds, and tool calls fell from 2,202 to 149. At 40/min, the ordinary-cache three-shot comparison went from 228 to 370 correct and from 38.7 to 24.8 seconds median with thinking and the larger output allowance. These two settings changed together. The separate 40/min broader-cache control used a 90-second agent SQL timeout and returned 218 correct.

**Qwen3-14B.** All 1,000 answers arrived in one reply each. Tools were available and the agent made zero calls. It produced 414 correct SQL answers versus 346 for Qwen3-8B at 60/min. Median latency improved from 37.3 to 33.5 seconds, while p95 increased from 95.7 to 103.9 seconds. First-turn prefix reuse reached 89.33%, and 36.25% of valid suffix proposals were accepted. Every protected prefix hit in the audit (601/601), and 169 tasks received a substitute combination. DB result-cache hit rate is undefined with zero lookups. The GPU memory tier, model, and broker settings differed between these runs.

**Granite.** The revised final-answer prompt produced 155 correct final SQL answers in the non-thinking zero-shot run and 321 in the three-shot run. With thinking enabled, those counts rose to 356 and 433 by the allocation cutoff. The three-shot reasoning run took 36.5 minutes median among its 829 answered tasks, with 137 tasks unfinished. Granite delivered 19 more correct answers than Qwen3-14B by cutoff, at about 65 times the observed median latency. Completion order makes these partial latency distributions particularly sensitive to censoring.

**Counting corrections.** The final zero-shot Granite reasoning trace contains 960 terminal task records, compared with 959 outcome lines in the live console count. Four terminal records flagged correct had no final SQL. The non-thinking revised three-shot trace contains 322 correct flags and 321 correct final SQL answers. Both counts are preserved in the exports.

[December metrics and location of the per-question archive](models/README.md)

## Expanded workloads and serving pilots, December 5–6

Each expanded stream contains 3,000 arrivals at 60 tasks/min across 138 SQL families. Repeat factors 2, 4 and 8 use 1,500, 750 and 375 distinct parameterized instances. The database snapshots are identical across runs. The three 1,000-task pilots below replay the original workload. All eight measured arms enabled thinking with an 8,192-token reply allowance.

| Model and workload | Slurm job | Answered / submitted | Correct SQL | Median / p95 (s) |
|---|---:|---:|---:|---:|
| Qwen3-8B, 2× | 62734030 | 2,999 / 3,000 | 1,425 (47.5%) | 22.6 / 72.6 |
| Qwen3-8B, 4× | 62736782 | 3,000 / 3,000 | 1,386 (46.2%) | 22.1 / 75.5 |
| Qwen3-8B, 8× | 62740019 | 3,000 / 3,000 | 1,366 (45.5%) | 23.2 / 78.0 |
| Qwen3-14B, 2× | 62733724 | 3,000 / 3,000 | 1,561 (52.0%) | 23.1 / 80.9 |
| Qwen3-14B, 4×, failed | 62736056 | 1,499 / 3,000 | 1,109 (37.0%) | 1,063.0 / 1,732.6 |
| Qwen3-8B, Q4 question encoder | 62741900 | 999 / 1,000 | 320 (32.0%) | 40.7 / 118.2 |
| Two Qwen and two Granite workers | 62743865 | 987 / 1,000 | 377 (37.7%) | 294.1 / 762.8 |
| Qwen, two prefill and two decode GPUs | 62743935 | 1,000 / 1,000 | 358 (35.8%) | 296.0 / 681.4 |

Accuracy uses all submitted tasks. Latency covers answered tasks from arrival to final model reply. Qwen3-8B's median stayed within 1.1 seconds across the three repeat factors. First-turn prefix hit rates were 85.3%, 85.6% and 84.9%. Higher repetition did not improve either metric in these streams. The set of instances also changes. On the same 2× stream, the 14B arm returned 136 more correct answers than the 8B arm. The 14B 4× arm recorded 1,501 exceptions. Its latency is conditional on the surviving answers. The 14B 8× allocation was canceled after 52 seconds before any task trace. Two initial 2× attempts also ended before the workload.

The CPU encoder comparison found the same instance among the top five for 342 of 528 eligible pilot questions with MiniLM, 482 with Qwen INT8 and 489 with Qwen Q4. Median singleton encoding took 5.8, 98.5 and 173.6 ms respectively in the recorded CPU tests. In the live Q4 pilot Qwen3-8B delivered 320 correct answers at 40.7 s median, compared with 346 at 37.3 s in the earlier MiniLM run. Improving offline retrieval did not translate into higher end-to-end accuracy in this replay. [Offline encoder results](embeddings/comparison/)

The complexity gate sent 957 questions to Qwen (371 correct) and 43 to Granite (6 correct, 13 without final SQL). On those same 43 questions the split Qwen run got 3 correct. The split run's median stage times across 1,134 handoffs, including four startup probes, were 15.2 s for prefill and 207.4 s for decode. Both intervals include waiting. Both pilots used task-private SQL catalogs and disabled cross-task suffix reuse and demonstration substitution. Prior four-replica runs therefore differ in cache policy as well as topology.

[Run metrics and per-question exports](workloads/results/) include mean, median, p90, p95, p99, prefix reuse, SQL cache hits, tool calls and generated tokens. The [archive guide](workloads/README.md) locates the raw traces, launch inputs and team-accessible streams.

## Final embedding comparison on the original 1,000 questions

All three runs served Qwen3-8B with thinking enabled and three canonical demonstrations at 60 tasks/min. Job 62741900 changed the assignment vector alone. Job 62757962 reused the same 1,024-dimensional Qwen Q4 question vector for routing and SQL-catalog scoring, and ranked the 20 demonstrations with Qwen Q4. It prepared rankings for 776 distinct incoming question texts and initialized 171 benchmark-specific demonstration prefixes on each worker. The 8,192-token reply limit, frequency admission and substitution policy remained enabled.

| Embedding scope | Job | Correct / submitted | Median / p95 (s) | First-turn prefix hit |
|---|---:|---:|---:|---:|
| MiniLM throughout | 62683660 | 346 / 1,000 | 37.3 / 95.7 | 83.51% |
| Qwen Q4 for routing | 62741900 | 320 / 1,000 | 40.7 / 118.2 | 84.20% |
| Qwen Q4 throughout | 62757962 | 335 / 1,000 | 41.7 / 137.3 | 86.53% |

All 1,000 tasks in the final run returned SQL. Mean arrival-to-final-reply time was 52.9 s, p90 was 104.8 s and p99 was 197.7 s. Agents made 83 tool calls, 33 tasks consulted the SQL catalog, and none of the 18 executed SQL lookups hit the result cache. Extending Q4 to both retrieval paths recovered 15 correct answers relative to routing alone. MiniLM delivered 11 more correct answers than the all-Q4 run and finished sooner at every reported latency percentile. These are single replays, and the two retrieval paths changed together. [Final task results, selection plan and replay](embeddings/q4/README.md)

## Aditya’s placement and repair experiments

The [eight-arm study](aditya/) compared catalog contents, position and tool availability. With the tool exposed, semantic retrieval cut median latency from 22.89 to 8.46 seconds compared with recency. In the two arms without that tool, injecting variable SQL before the shared schema gave 6.29% first-turn prefix reuse. After-schema delivery with a relevance threshold and predicate guard reached 72.08%. Position and filtering changed together.

The [error audit](aditya/thinking_error_audit.md) found 216 potentially repairable errors in the Qwen8 reasoning control. Execution verification yielded 341 correct and 146 verification timeouts. EXPLAIN plus schema feedback reached 357 correct with zero verification timeouts. Its p95 still rose from 95.74 to 171.83 seconds versus the unverified control. Detecting an invalid column is cheaper than generating a corrected query.

## Learned routing and final Perlmutter runs

The [paired training study](mixed/paired200/) held out 200 parameterized questions across 82 template families. Qwen solved 79 and Granite 104. Only 41 questions had a single successful model. A router rewarded for predicting Qwen failure can score highly on the 88 tasks neither solved. The incremental objective instead estimates which model can add a correct answer.

Two static pilots were stopped. Both lacked suffix decoding and prefix protection. The [corrected configurations](mixed/) used 24-token request-local suffix decoding, a 20% prefix budget, a 0.02 substitution threshold, and dynamically estimated worker throughput. All 1,000 tasks reached a terminal status in each job.

| Job | Correct | Final SQL | Median | Mean | p90 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 63143244, balance both and neither | 425 | 995 | 368.01 | 399.76 | 695.97 | 912.62 | 1,322.65 |
| 63143243, dynamic gain | 403 | 988 | 309.53 | 388.68 | 727.98 | 1,055.78 | 1,880.96 |

The throughput policy directed 124 questions to Granite versus 152 for dynamic gain. It solved 22 more tasks and had a shorter tail, despite a slower median. Neither matched the 37.28-second median of four Qwen3-8B workers. The mixed workers isolate SQL state per task and restrict suffix reuse, so this comparison changes more than the number of Qwen workers. See [all runs](results/summary.csv) and [the paired and mixed task records](mixed/results/).

## Reproduction and data locations

The [cross-run inventory](results/index.csv) covers 42,337 recorded arrivals from 33 runs. Each run has a [per-question metrics and final-SQL file](results/metrics/). The [data dictionary](results/README.md) explains how to retrieve generated SQL, turn records and grading outcomes on team storage. Launches that ended before receiving a benchmark question are accounted for separately in their Slurm manifests.

Download [the raw trace release](https://github.com/MadBonzz/sysml-project/releases/tag/w3-perlmutter-results-2026-12-04) for call-level, token-level and GPU analysis. Each zstd-compressed tar archive contains one run directory’s contents. Its name matches the run column of the metrics CSV. The [archive manifest](results/reports/raw-assets.json) lists the filename, byte length and SHA-256 in that order. The release includes the interrupted staging pilot as a separate archive.

* The team copy on Perlmutter is `/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k`. Use `pilot-shared.jsonl` for the 1,000 questions with shared database paths. `pilot-original.jsonl` preserves the first 1,000 original records byte-for-byte. `SHA256SUMS` covers the published files. The three databases are under `tpch/` and `tpcds/`. The snapshots can be reused across arms without rebuilding.
* Aryan’s original W3 bank, full streams and schemas are under `/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3/`. The reference full stream is `streams/w3_mix_s0.jsonl`, SHA-256 `88898f95cd68dc5506b979056e0a88d23bd8ab61f014375b8a5f08fb08f75490`. Historical launch checks use the full stream and select the first 1,000. The extracted pilot and path-rewritten pilot have different file hashes.
* Recorded runs reside under `/pscratch/sd/s/sj945/w3-router/traces/<run>`. The CSV’s run column distinguishes arms sharing a Slurm ID. Scratch is subject to retention policies. Source snapshots and launch provenance are in the published runtime bundle. The editable agent, router, broker and reducers live in [the experiment directory](base/).
* [Setup and original arm commands](base/REPRODUCE.md) cover the environment, reference checks, DB placement and report regeneration. For later arms use the frozen per-run settings described in [the published input and runtime inventory](fewshot/published/). Start with four fresh workers and identical data, model, rate and timeout settings when comparing arms. Do not substitute the latest broker for the historical plain-SELECT control.
* [Alternative workloads](fewshot/summary.json) use 1,500 instances repeated twice and 375 instances repeated eight times. They change workload repeatability without requiring new physical databases. The expanded-workload section uses the later 138-family streams.

## Interpretation

These runs address different objectives. For low median latency the strongest original arm was semantic routing with the preformatted live catalog. Within the original eleven arms, the three-example canonical control produced the most correct answers. The December follow-ups compare larger models, thinking mode and longer outputs. For understanding the tradeoff, compare shared-deadline completions, latency on matched question IDs, SQL work and prefix hits together. Question-level pairing controls workload identity, but concurrency changes completion order and therefore which cache entries are visible. Multiple replay seeds or repeated schedules would be needed to estimate run-to-run variance. A suffix proposal frequency or position cutoff remains an untested idea.
