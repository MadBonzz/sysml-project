# CPU embedding selection

Run `qwen8`, `q4-routing` and `q4-all` using [the same launcher](../../README.md#launch-one-profile). The Q4 profiles require `W3_Q4_DIR` with the exported ONNX model and tokenizer. The default team path is under `runs-20261206-q4/qwen-q4`. [Model hashes and replay commands](q4/) and [CPU comparisons](comparison/) distinguish the offline encoder measurements from GPU service performance.

| CPU encoder scope | Correct / 1,000 | Median | First-turn prefix reuse |
|---|---:|---:|---:|
| MiniLM throughout | 346 | 37.3 s | 83.51% |
| Qwen Q4 for worker selection | 320 | 40.7 s | 84.20% |
| Qwen Q4 for selection, catalog and demonstrations | 335 | 41.7 s | 86.53% |

The 0.6B Q4 model here is a CPU embedding encoder. All SQL replies came from four Qwen3-8B GPUs. The higher prefix hit rate did not translate to lower latency.
