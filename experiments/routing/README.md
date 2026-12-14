# Semantic assignment

Use `random` and `semantic` with the [common runner](../../README.md#launch-one-profile). Both original runs used four Qwen3-8B workers, private SQL state, live catalog retrieval, prefix caching and suffix decoding. The original scheduling deadline is preserved in the [historical replays](../fewshot/published/).

The CPU embeds each question once. During warmup it balances load while collecting distinct questions. Spherical clustering seeds four profiles, normally after 32 samples. A running vector sum per worker makes the mean cosine score a single dot product divided by its history length. Each profile retains up to 64 examples. The router ranks workers by similarity, targets at most 30% of active tasks per worker and falls back to the least loaded eligible choice when needed. A task keeps its assignment across turns.

| Profile | Correct / 1,000 | Median | p95 | SQL hit rate |
|---|---:|---:|---:|---:|
| random | 124 | 26.1 s | 197.0 s | 13.82% |
| semantic | 130 | 16.6 s | 204.1 s | 15.55% |

The median fell while the tail remained long. This motivated examining SQL execution and catalog formatting separately. See the [comparison report](results/), [CPU retrieval measurements](cpu/) and [cache study](../cache/).
