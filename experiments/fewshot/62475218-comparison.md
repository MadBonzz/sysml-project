# Five versus three canonical examples

Both runs used the same 1,000 tasks, arrival schedule (60/min), 20-example bank, canonical order, semantic router, CPU-preformatted private SQL cache, suffix decoding and ordinary vLLM prefix caching. The comparison window ends 1,201.37 seconds after the first scheduled arrival. The historical five-shot run canceled remaining work at that point. The three-shot run continued until every task had a terminal record. No five-shot uncapped measurement exists.

## Answer quality and completion

| Metric | Five, common window | Three, common window | Three, full run |
|---|---:|---:|---:|
| Tasks offered | 1000 | 1000 | 1000 |
| SQL answers | 716 | 748 | 982 |
| Correct SQL answers | 209 | 223 | 248 |
| Correct / 1,000 | 20.9% | 22.3% | 24.8% |
| Correct / answered | 29.19% | 29.81% | 25.25% |
| Other terminal outcomes by observation time | 10 | 14 | 18 |
| Outstanding at observation time | 274 | 238 | 0 |
| Ultimately canceled by drain cutoff | 274 | 0 | 0 |

At the common deadline, 164 tasks were correct in both runs, 59 only with three, and 45 only with five. Three examples delivered 14 additional correct results. Among the 636 questions both answered by then, five got 203 correct and three got 206 correct. Between the cutoff and completion, the three-example run produced 234 additional SQL answers, including 25 additional correct results.

## Latency among answered tasks

| Metric, seconds | Five, common window | Three, common window | Three, full run |
|---|---:|---:|---:|
| Mean | 157.04 | 119.83 | 222.26 |
| Median | 86.36 | 61.93 | 122.52 |
| p95 | 511.80 | 392.16 | 717.80 |
| p99 | 651.26 | 582.32 | 935.17 |

## Matched questions

Entries are five → three. End-to-end stops at the final model SQL reply, before grading. TTFT includes scheduler wait and time from scheduling to first token, averaged across model calls within a question. TPOT pools generation time over post-first-token intervals within a question. Percentiles are across questions.

| Cohort | Matched | Metric | Mean | Median | p95 | p99 |
|---|---:|---|---:|---:|---:|---:|
| Both answered by common deadline | 636 | Final SQL reply (s) | 149.60 → 101.37 | 76.98 → 47.81 | 510.17 → 366.54 | 652.03 → 573.76 |
| Both answered by common deadline | 636 | TTFT (s/call) | 19.63 → 1.54 | 8.47 → 0.23 | 78.24 → 8.55 | 103.10 → 14.12 |
| Both answered by common deadline | 636 | TPOT (ms/token) | 40.50 → 17.56 | 32.56 → 12.19 | 94.98 → 51.57 | 121.62 → 68.40 |
| Both eventually answered as observed | 707 | Final SQL reply (s) | 155.20 → 144.33 | 85.44 → 60.01 | 509.63 → 573.43 | 651.52 → 776.77 |
| Both eventually answered as observed | 707 | TTFT (s/call) | 21.00 → 1.97 | 10.84 → 0.25 | 79.34 → 11.37 | 103.62 → 17.23 |
| Both eventually answered as observed | 707 | TPOT (ms/token) | 40.95 → 18.27 | 33.20 → 12.37 | 96.14 → 55.16 | 120.15 → 72.05 |

## Retrieval and prefix cache

| Metric | Five, common window | Three, common window | Three, full run |
|---|---:|---:|---:|
| Distinct unordered combinations | 282 | 172 | 172 |
| Single-use combinations | 110 | 59 | 59 |
| Mean first-turn prompt tokens | 11878.6 | 8869.8 | 8869.8 |
| First-turn cached tokens per request | 6809.3 | 6801.7 | 6801.7 |
| First-turn uncached tokens per request | 5069.3 | 2068.1 | 2068.1 |
| First-turn token hit rate | 57.32% | 76.68% | 76.68% |
| Follow-up token hit rate | 67.50% | 78.47% | 74.44% |
| Successful follow-up replies | 4151 | 4539 | 5338 |

The token hit rate increased mainly because the prompts had fewer uncached tokens. The full three-shot response-time distribution includes slow tasks that the historical cutoff would have omitted. A five-shot uncapped run is needed to compare eventual accuracy on all 1,000 tasks. Results are from one run per configuration.

## Three-shot completion cohorts

The deadline partitions the same run by grading completion. Response latency is measured from arrival to final SQL and excludes grading.

| Metric | Answer graded by the common deadline | Answer graded afterward |
|---|---:|---:|
| SQL answers | 748 | 234 |
| Correct | 223 | 25 |
| Correct among answers | 29.8% | 10.7% |
| Median arrival position | 382 | 814 |
| Median model turns | 5 | 8 |
| Tasks with an agent SQL timeout | 60 (8.0%) | 54 (23.1%) |
| Median arrival-to-final SQL (s) | 61.93 | 546.93 |
| p95 arrival-to-final SQL (s) | 392.16 | 908.31 |

There were 173 unfinished tasks ten minutes after the first scheduled arrival and 333 at minute 15. Of the late cohort, 44 had already produced SQL by the deadline and were still awaiting grading. For the 101 database/gold-SQL instances represented in both cohorts, early answers were 26/200 correct and late answers were 20/140 correct. These pooled groups have different instance weights. Shared instances represented 26.7% of early answers and 59.8% of late answers.
