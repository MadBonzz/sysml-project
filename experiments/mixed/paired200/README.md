# Qwen and Granite routing on 200 paired W3 questions

The first 100 questions come from [batch one](../paired100/). The second 100 in batch2 use new parameter instances across 64 SQL families. The combined dataset covers 82 families, with 100 TPC-DS SF10 questions and 50 each from TPC-H SF10 and SF100. Template families can recur across batches.

Both models ran with thinking enabled, 8,192 tokens per reply, up to 15 replies, three canonical demonstrations and 60 arrivals per minute. The second batch used Perlmutter allocations 63096664 (Qwen) and 63096663 (Granite). Qwen disconnected on paired200-039. The isolated retry produced incorrect SQL. The merged data uses that retry and its own latency. See batch2/qwen-original.json for the initial attempt. Both Qwen steps completed before the allocation was cancelled.

| Correct SQL | First 100 | Second 100 | Combined |
|---|---:|---:|---:|
| Qwen | 42 | 37 | 79 |
| Granite | 48 | 56 | 104 |

Both solved 71, only Qwen solved 8, only Granite solved 33 and neither solved 88. The training label selects Qwen whenever it succeeds and Granite otherwise. Label accuracy therefore rewards picking Granite even when both fail.

## Reproduction

From the repository root in PowerShell with NumPy installed, run

    $env:OPENBLAS_NUM_THREADS = '1'
    python experiments/mixed/paired200/evaluate.py

This rebuilds the merged data, classifier.json, summary.json, heldout_predictions.json and comparison.json. Set W3_TIER_CLASSIFIER to the absolute path of classifier.json to opt into the fitted model in the mixed router.

The router evaluation selects from measured per-question outcomes offline. It does not reproduce live mixed traffic or its queue and cache effects.

| Evaluation | Smaller training set | Expanded training set |
|---|---:|---:|
| Correct SQL on batch 2, shared families allowed | 50/100 | 50/100 |
| Correct SQL on all 200, test family excluded | 48.5% | 47.0% |

The first row uses the original frozen classifier versus a new fit excluding each tested question. The second uses identical held-out families at both sizes. The smaller model draws 100 training instances outside the test family per fold, averaged over 30 seeds. The larger uses all remaining instances. The saved deployment model uses all 200 after validation.

## Incremental benefit experiment

Run `python experiments/mixed/paired200/gain.py` after evaluate.py. The ridge model predicts Qwen correctness minus Granite correctness. Both kinds of tie have target zero. Set W3_TIER_CLASSIFIER to the absolute path of gain_only_classifier.json for accuracy alone or gain_classifier.json for the latency penalty. The latter charges one correct answer per 3,600 extra seconds using the training fold's difference of answered medians. This exchange rate is an experimental choice. The score is uncalibrated.

See gain_results.json for family holdout, instance holdout and training on batch 1 to predict batch 2. The matched policy ranks held-out predictions at the original Granite count and is an offline diagnostic. Latencies select recorded standalone times, excluding missing replies. Comparing the original and gain_3600 policies on 186 commonly answered family-holdout questions gives medians of 198.1 and 91.7 seconds. SQL accuracy uses all 200, rising from 94 to 100 correct. Training on batch 1 alone gave 50 versus 49 correct on batch 2. The [subsequent live runs](../README.md) measured queueing in a shared pool.
