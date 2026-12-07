# GSM8K verification with cached pair attention matrices

All arms used the original 120 test questions, the same training examples, Qwen3-0.6B in FP32, greedy decoding in non-thinking mode, and a 192-token generation cap. The strict grade compares the marked final number with the GSM8K gold number. Each arm generated its complete responses independently.

| Pair context and position policy | Previous correct | Literal matrix correct | Compact cache correct | Literal responses identical to old | Literal numeric answers identical to old | Literal responses identical to compact | Wins / losses against full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bare, one entry per pair | 30 | 36 | 36 | 59/120 | 84/120 | 120/120 | 13 / 17 |
| Bare, actual gap | 30 | 30 | 30 | 120/120 | 120/120 | 120/120 | 11 / 21 |
| System-anchored, one entry per pair | 40 | 40 | 40 | 63/120 | 93/120 | 120/120 | 11 / 11 |
| System-anchored, actual gap | 40 | 40 | 40 | 120/120 | 120/120 | 120/120 | 13 / 13 |

Full attention scored 40/120. Concatenating independently prepared system-conditioned segment caches scored 41/120.

## What was stored

The literal arm stored one unnormalized score matrix and the matching value vectors per pair and layer offline. At request time it concatenated the appropriate matrices, applied a single softmax across the full row, and multiplied by the matching values. The compact arm stored each pair's locally weighted value vector and log-sum-exp instead. It combined those with a weighted sum. Both arms used a cached exact system-plus-first-example prefix. The remaining example tokens still require their per-layer residual, feed-forward and KV computations.

The one-entry strategy uses the spacing from the pair prefill. Actual-gap entries use the displacement of the two segments in the assembled prompt. This requires more precomputed entries. All entries were built before the questions were served using only training demonstrations and token lengths. The offline banks were written to local scratch. Only the active entries for a triple were staged in GPU memory for the online timing.

## Numerical verification

| Pair context | Worst layer relative K / V error against original at actual gap | Largest first-token distribution TV across 120 questions | First-token choices matching original |
|---|---:|---:|---:|
| bare | 4.49e-05 / 0.000112 | 1.67e-05 | 120/120 |
| anchored | 7.06e-06 / 2.07e-05 | 1.83e-05 | 120/120 |

Across both position policies and both layouts, the largest relative L2 difference between literal and compact attention outputs for the same offline scores was 3.1e-07 (15 triples, two reconstructed segments and 28 layers).

## Request-time measurement

| Method | Hot prefix assembly, median ms | Assembly plus host-to-GPU transfer, median ms | Offline pair bank, GiB |
|---|---:|---:|---:|
| Full attention with cached system and first example | 55.6 | — | — |
| Bare, one entry per pair, literal | 45.2 | 73.3 | 1.25 |
| Bare, one entry per pair, compact | 41.0 | 68.7 | 1.02 |
| Bare, actual gap, literal | 45.7 | 75.3 | 1.76 |
| Bare, actual gap, compact | 41.1 | 65.2 | 1.68 |
| System-anchored, one entry per pair, literal | 45.0 | 72.1 | 1.25 |
| System-anchored, one entry per pair, compact | 41.4 | 66.1 | 1.02 |
| System-anchored, actual gap, literal | 45.0 | 73.0 | 1.76 |
| System-anchored, actual gap, compact | 41.8 | 69.1 | 1.68 |

Timings cover prefix KV assembly after staging and before reading a question. The transfer column adds the separately measured same-group host-to-GPU staging time and excludes disk reads. The full-attention and compact-cache builds were timed in interleaved order with four repetitions per group on the same local GPU. The literal scores were timed in a separate pass. The original 82 and 133 ms used a different baseline that rebuilt the system and first example. The raw timing files give separate measurements for cache preparation, data transfer, and generation.

The per-question audit includes all numeric answers. The two responses.jsonl files contain complete model text. The attention_by_layer.csv file contains attention and output errors against a fresh dense causal prefill.
