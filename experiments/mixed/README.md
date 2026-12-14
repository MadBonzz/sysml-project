# Routing across models

Each node runs two Qwen3-8B workers (0–1) and two Granite 4.2-8B workers (2–3). The CPU router sees a normalized MiniLM question vector and current worker state. All turns of a task stay on the same worker. Gold labels are used only for supervised training on separate instances and for grading.

## Serving pilots

The original keyword estimator counted ranking, comparison, temporal, nested and relational cues plus a length feature. A score of two sent a task to Granite. Job 62743865 sent 43 of 1,000 to Granite and got 377 correct overall. Its median was 294.1 s. Use `score mixed-legacy` to inspect this historical pilot. New `mixed` runs keep the keyword gate but enable the current cache settings.

The `split` profile instead assigns two Qwen GPUs to prefill and two to decode. It got 358 correct at 296.0 s median. Install the matching NIXL runtime and set `W3_QWEN_PUBLIC_LAYOUTS` to the split pilot’s qformat.json from the [serving archive](../workloads/). A startup probe verifies KV transfer. Both original serving pilots used task-private SQL state without suffix decoding or protected demonstrations.

## Calibration and learning

[Batch one](paired100/) and [the expanded calibration](paired200/) used new instances outside the evaluation streams. Shared template families still occur. The 200 questions yielded 71 joint successes, 88 joint failures, 8 Qwen-only successes and 33 Granite-only successes. Perfect selection on these labels would solve 112/200. Standalone Qwen solved 79 and Granite 104.

The initial classifier learned Qwen success. With a whole template family held out, 200-question cross-validation selected 94 correct answers. The smaller training folds averaged 97. Predicting the difference in correctness selected 104, or 100 with a latency penalty. These offline comparisons reuse independently measured answers and cannot reproduce live queueing.

Use [the root setup](../../README.md#perlmutter-setup), with `W3_GRANITE_MODEL_PATH` pointing to the local Granite snapshot. For the first batch use `paired-qwen` and `paired-granite` in separate allocations. For batch two set `W3_STREAM` and `W3_FEWSHOT_PLAN` to the absolute paths of [batch2/stream.jsonl](paired200/batch2/stream.jsonl) and [batch2/plan.json](paired200/batch2/plan.json), and `W3_N=100`. Clear those overrides before the 1,000-task pilot. The second Qwen run had one disconnect. The archived retry was incorrect and is included in the fitted dataset.

The fitted models are bundled. To regenerate them with NumPy, run from the repository root. These commands replace the derived calibration files.

```sh
python experiments/mixed/train_tier.py experiments/mixed/paired100
python experiments/mixed/paired100/compare.py
python experiments/mixed/paired200/evaluate.py
python experiments/mixed/paired200/gain.py
python experiments/mixed/paired200/balance.py
```

## From fixed decisions to live congestion

The first balancing rule sent predicted joint failures to the worker with the fewest active requests. At the last arrival the four queues contained 102, 102, 102 and 103 tasks. Granite took much longer to empty its queues. The static gain policy instead used a fixed latency penalty, leaving queues of 9, 30, 242 and 242. Jobs 63140384 and 63140383 stopped after 855 and 568 terminal records respectively. They lacked suffix decoding, frequency admission and substitution. Their partial scores cannot serve as full-run controls.

Both new policies measure completions per busy second with 180-second exponential decay and 60 seconds of prior exposure. Initial seconds per completion are 7.5 for Qwen and 52 for Granite. Worker choice uses projected time `(active + 1) / rate`. The old 30% count cap does not override it.

- **Dynamic balance** retains predicted exclusive wins on their model and chooses across all four workers for predicted ties. The two-stage classifier predicted 356 both, 555 neither, 89 Granite-only and zero Qwen-only. These are model predictions. No evaluation answers enter the route.
- **Dynamic gain** estimates Qwen correctness minus Granite correctness. It adjusts the fixed threshold by the difference between the best Granite and Qwen backlogs in seconds, divided by 3,600. This exchange rate represents one correct answer per hour of aggregate latency.

## Live results at 60 tasks/min

| Metric | Dynamic balance | Dynamic gain |
|---|---:|---:|
| Slurm job | 63143244 | 63143243 |
| Completed / submitted | 1,000 / 1,000 | 1,000 / 1,000 |
| Qwen / Granite assignments | 876 / 124 | 848 / 152 |
| SQL answers / missing | 995 / 5 | 988 / 12 |
| Correct | 425 (42.5%) | 403 (40.3%) |
| Median / mean seconds | 368.01 / 399.76 | 309.53 / 388.68 |
| p90 / p95 / p99 seconds | 695.97 / 912.62 / 1,322.65 | 727.98 / 1,055.78 / 1,880.96 |
| Demonstration substitutions | 156 | 178 |
| Allocation elapsed | 55m 54s | 60m 26s |

Balancing solved 22 more questions and had the lower p95 and p99. Gain had the lower median. The assignment policy changes queueing, so these are complete-system comparisons. The four-Qwen reasoning run was much faster at 37.28 seconds median with 346 correct.

## Reproduce the final comparison

Use the [standard four-GPU launch](../../README.md#launch-one-profile) once per profile. Run the following checks first. Use a prepared checkpoint matching the [model layouts](layouts/). The original Granite snapshot was `a7042144125ce5ae64f89610e8289647fc000b9a`.

```bash
unset W3_N W3_STREAM W3_FEWSHOT_PLAN W3_TIER_CLASSIFIER
export W3_GRANITE_MODEL_PATH="$SCRATCH/huggingface/hub/models--ibm-granite--granite-4.2-8b/snapshots/a7042144125ce5ae64f89610e8289647fc000b9a"
python3.11 experiments/base/eval.py check mixed-dynamic-balance
python3.11 experiments/base/eval.py check mixed-dynamic-gain
```

Both arms use thinking, 8,192 tokens per reply, three canonical examples, CPU preformatting, task-private SQL state, request-local suffix proposals up to 24 tokens, 20% KV protection and a 0.02 mean-similarity substitution limit. Only approved demonstration blocks are shared. The worker checks run before benchmark arrivals. The [profiles](profiles.toml) also retain static policy variants. The current static variants enable the corrected optimizations and have no published full score.

[Per-question records](results/) include compressed SQL/timing CSVs, terminal outcomes and routing events. Join routing rows to the outcome JSONL by task_id within a run. [Slurm accounting](results/slurm.psv) includes two startup attempts. [Source snapshots](snapshots/) preserve the original directory layout for provenance and require the recorded scratch paths. Use the maintained runner for new experiments.
