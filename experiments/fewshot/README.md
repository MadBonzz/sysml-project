# Demonstrations and prefix reuse

Use [the runner](../../README.md#launch-one-profile) with [these profiles](profiles.toml). The [bank](fewshot_examples.jsonl) contains 20 execution-verified teachers, ten TPC-DS and five from each TPC-H scale. The [audit](audit.json) checks holdout identity. Prompts keep the worked SQL and tool sequence, mark omitted tool outputs as truncated, and include one live schema and instruction block.

| Profile | Selection | Correct / 1,000 | Median |
|---|---|---:|---:|
| five-similarity | Top five, similarity order | 194 | 87.1 s |
| five-canonical | Same selection, fixed ID order | 209 | 86.4 s |
| three-canonical | Top three, fixed ID order | 248 | 122.5 s |
| admission | Protect popular three-shot prefixes | 226 | 146.6 s |
| substitution | Permit a close resident triple | 229 | 95.5 s |

Five-shot jobs had a 180-second drain cap. At the same cutoff the three-shot control had 748 answers, 223 correct and 61.93 s median. Only 25 of the 234 later answers were correct. See the [deadline comparison](62475218-comparison.md).

Frequency counts accrue to the requested set. The worker protects up to 20% of GPU KV blocks. An eligible alternative must share two examples and the same schema, and lose at most 0.02 in mean similarity. First-turn prefix reuse rose from 76.7% to 78.3% to 83.7% across the three-shot arms. The higher hit rate did not preserve accuracy. [Specialization plots](specialization/specialization.pdf) · [Policy measurements](62477400-policy-comparison.json) · [Exact replay bundles](published/).
