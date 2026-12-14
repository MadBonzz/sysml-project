# Paired W3 calibration

The 100 held-out instances use 67 W3 template families. Selection excludes matching normalized question text, SQL and template parameters against the original W3 mix, earlier 2× and 8× streams, expanded 2×, 4× and 8× streams and teachers. Template families overlap by design. Use stream.jsonl for exact replay.

Runs used 7710052 with the paired profiles, four 40 GB A100s per model, thinking enabled (8,192 tokens per reply), canonical three-shot prompts, semantic routing, CPU preformatting, plain SQL admission, suffix decoding, no substitution, 60 arrivals per minute and no drain cutoff. Granite used the revised final SQL instruction. Set W3_N=100, W3_STREAM and W3_FEWSHOT_PLAN to the absolute paths of stream.jsonl and plan.json respectively, and VLLM_USE_FLASHINFER_SAMPLER=0. Use the W3 eval runner with paired-qwen and paired-granite. Raw runs are under $SCRATCH/w3-router/traces/63095321-paired-qwen-truncated-canonical and 63095330-paired-granite-truncated-canonical on sj945. collect.py reads these from the sibling traces directory on scratch.

From the repository root with Python and NumPy:

    python experiments/mixed/train_tier.py experiments/mixed/paired100
    python experiments/mixed/paired100/compare.py

The linear ridge classifier predicts Qwen success at threshold 0.5 using the normalized MiniLM vector. Set W3_TIER_CLASSIFIER to the absolute path of classifier.json to enable it in the mixed router. Leave it unset for the keyword rule. The fitted model uses all 100 rows. heldout_predictions.json excludes the entire query family during each prediction. Offline selections reuse standalone answers and timings, so their latency fields cannot predict mixed queueing.

Qwen solved 42 and Granite 48. Both solved 36, Qwen alone 6, Granite alone 12 and neither 46. The classifier matched 70 routing labels but selected only 8 of 18 exclusive wins correctly. The resulting 44 correct compares with 42 using the keyword gate and 54 given perfect knowledge of these outcomes. Accuracy counts all tasks. Latency covers answered tasks.
