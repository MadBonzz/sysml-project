# Can cached pairs approximate a longer prompt?

This experiment uses a frozen Qwen3-0.6B decoder. For a prompt containing segments A, B and C, the method builds the parts of C's attention to A and B from separate pair prefills. A system-anchored variant includes the same system message in each pair prefill. The prototype saves per-layer, pre-RoPE Q/K projections and V vectors, repositions them for the assembled prompt, and applies one softmax across all visible blocks per query token and head. It still computes block products when assembling a prefix. The oracle replaces the estimated weight assigned to each block with its weight in a full prefill, retaining the pair's within-block distribution and values.

## Relation to previous work

Reusing KV caches across changes in the surrounding context is well established. The narrower question here is whether separate pair-conditioned attention contributions can approximate a joint prefill of three or more segments throughout the layers of a frozen decoder. I found no exact match for this procedure in the public papers reviewed through December 2, 2026. This is a literature-search result with uncertain coverage.

| Work | Cached quantity or operation | Relationship to the experiment |
|---|---|---|
| Prompt Cache, MLSys 2024 | Computes reusable states for declared prompt modules and assigns positions using a schema. | Establishes modular reuse across prompt constructions. [Paper](https://arxiv.org/abs/2311.04934) |
| FlashInfer recursive attention and Hydragen | For a fixed query, combines attention outputs over disjoint sets of keys using each set's log-sum-exp. | The merge is exact when the inputs come from the intended attention operation. Our approximation starts when a later-layer query or key comes from a different prefix. [FlashInfer equations](https://docs.flashinfer.ai/tutorials/recursive_attention.html) · [Hydragen](https://arxiv.org/abs/2402.05099) |
| CacheBlend and Cache-Craft | Reuse chunk KV caches and rerun selected token computations to restore context from earlier chunks. | Established training-free approaches to the same missing cross-chunk attention. [CacheBlend](https://arxiv.org/abs/2405.16444) · [Cache-Craft](https://arxiv.org/abs/2502.15734) |
| CatLLM, 2026 | Derives how adding segment A changes the first-layer attention output of B. Uses an interaction statistic to choose contexts to concatenate and prefill together offline. | Closest mathematical precedent. A selected pair becomes a joint cache unit. Our approach retains overlapping pairs and combines their contributions to a third segment at each layer. [Sections 2.1–2.2](https://www.mdpi.com/2075-1680/15/5/303) |
| FusionRAG, 2026 | Prefills a chunk with likely neighbors and retains one enriched cache for it. Uses query-guided token recomputation online. | Closest precedent for moving cross-chunk conditioning offline. Its preprocessing folds the chosen neighbors into a single state. [Section 3.1](https://arxiv.org/html/2601.12904v1#S3.SS1) |
| KVComm, NeurIPS 2025 | Uses previous examples of how a prefix changes a cache. Weights their observed offsets to correct a cache under a new prefix. | Closest training-free precedent for numerical composition of cached context effects. Its combination operates on KV differences. Our combination operates on attention blocks. [Paper and layerwise diagnostics](https://arxiv.org/html/2510.12872v1) |
| KV Packet, C²KV and CacheRepair, 2026 preprints | Learn soft-token adapters around immutable caches, train an extractor to produce composable compressed caches, or learn a residual to repair an assembled cache. | Establish that learning to compose or repair separately constructed caches is an active line of work. The pair experiment uses the original model weights and an explicit merge. [KV Packet](https://arxiv.org/abs/2604.13226) · [C²KV](https://arxiv.org/abs/2607.17715) · [CacheRepair](https://arxiv.org/abs/2609.35139) |

The verification run includes a control that prefills each segment with the system prompt alone, repositions and concatenates those KVs, and decodes the same test questions. All arms see the same examples. Pair preprocessing grows quadratically with bank size if all pairs are covered, and displacement-specific variants can require multiple entries per pair.

## Reproduction

The recorded runs used Python 3.11.13, PyTorch 2.8.0+cu128, Transformers 4.51.3, NumPy and Matplotlib on an NVIDIA RTX 5060 Laptop GPU. Use a CUDA-enabled PyTorch installation. The scripts read local files. Store Qwen's tokenizer, configuration and weights in one directory and the official GSM8K main train and test JSONL files in another. Put a plain text file named `REVISION` containing the corresponding commit hash in each directory.

- Qwen snapshot `c1899de289a04d12100db370d81485cdf75e47ca`. [Model files](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
- GSM8K snapshot `3101c7d5072418e28b9008a6636bde82a006892c`. Use `grade_school_math/data/train.jsonl` and `test.jsonl`. [Dataset files](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data)

Run the commands below from the repository root in PowerShell, with the GPU Python environment activated. Choose a new output directory for each reproduction. Substitute your model and dataset paths if needed.

```powershell
$model = '.venv/qwen3-06b'
$data = '.venv/gsm8k'
$sql = 'artifacts/pair-attention-reproduction'
$math = 'artifacts/gsm8k-pair-attention-reproduction'
foreach ($layout in 'bare', 'anchored') {
    foreach ($trajectory in 'reference', 'greedy') {
        python experiments/pair_attention/run.py --model $model --layout $layout --trajectory $trajectory --out "$sql/$layout-$trajectory"
    }
}
python experiments/pair_attention/analyze.py $sql
python experiments/pair_attention/gsm8k.py --model $model --data $data --out $math
python experiments/pair_attention/analyze_gsm8k.py $math
```

SQL uses the 120 ordered-by-ID triples of a ten-segment bank and four fixed questions. Reference trajectories use authored answers. Greedy trajectories use the full-attention model's own continuations for a matched-history comparison. The summary CSVs retain the aggregate results, and the PDF visualizes one head at each of the 28 layers. GSM8K instead generates freely for each method, using 120 held-out questions and 15 triples of training examples. The report includes numeric accuracy, paired gains and losses, strict and relaxed answer extraction, and timings. Raw responses are in `responses.jsonl`. Batch timings and separately measured cache preparation costs are in `timings.csv`.

## Verification with actual precomputed pair results

The initial GSM8K and SQL scripts above stored projections and scored pairs online at the relative positions in each requested triple. The following commands run two independent implementations with actual offline pair results. Use the completed GSM8K output as `$math`. The first run stores a locally weighted value vector and log-sum-exp per query token, head and layer. The second stores literal, unnormalized score matrices and their matching values. At serving time it joins the retrieved score blocks and applies a single softmax to each full row. Both implementations generate their own responses from scratch.

```powershell
$compact = 'artifacts/gsm8k-pair-lookup-reproduction'
$literal = 'artifacts/gsm8k-literal-pair-reproduction'
python experiments/pair_attention/verify_cached_gsm8k.py --model $model --data $data --previous $math --out $compact
python experiments/pair_attention/verify_literal.py --model $model --data $data --previous $math --summary-run $compact --out $literal
python experiments/pair_attention/report_verification.py --previous $math --compact $compact --literal $literal
```

Both runs use two position policies. The fixed policy stores each used directed pair once at adjacent spacing. The gap-aware policy precomputes results for each displacement in the 15 demonstration triples using only the demonstration text and lengths. Self attention uses the segment under the shared system instruction and the causal mask. The bare cross-segment cache is computed under the two segments alone. The anchored version also includes the system instruction during pair prefill. Each method includes a single system block in its assembled attention row.

The offline banks occupy temporary disk space. The online timer starts with the active blocks and the exact system-plus-first-segment KV already on the GPU. The benchmark performs a warmup and four synchronized repetitions per triple. Generation, transfer and offline preparation are timed separately. The literal runner also computes a dense reference outside those timers to audit all 28 layers. The scripts record generated text, grades, layer errors, and timings, then release the temporary banks. The final verification report and the per-question audit are in the literal run's output directory.
