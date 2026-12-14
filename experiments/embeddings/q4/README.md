# All-Qwen Q4 embedding replay

Job `62757962` served the first 1,000 questions of W3's seed-0 mixed stream at 60 tasks/min on four A100-40GB GPUs. Each replica ran Qwen3-8B with thinking enabled. The CPU used Qwen3-Embedding-0.6B Q4 for GPU assignment, semantic SQL-catalog scoring and demonstration selection. Ranking the top three of 20 teachers used the Q4 question embeddings. The frequency admission and substitution policies operated on the resulting canonical prefixes.

[Run metrics](results/runs.csv) and the [1,000 task records](results/62757962-truncated-canonical-substitute.csv.gz) cover the complete run. [Slurm accounting](results/slurm.psv) includes the preceding router-only allocation canceled before the benchmark. The [selection plan](results/pilot-q4.json) records all teacher scores for 776 distinct question texts. The [prefix layouts](results/token-layouts.json) identify the 171 eligible combinations with their benchmark schema and digest. [The campaign summary](../../agent_summary.md) compares the three encoder configurations.

## Replaying the published job

Use the [W3 runtime setup](../../base/REPRODUCE.md) and the [December dependencies](../../models/README.md). The [frozen runtime](runtime.tar.zst) contains the exact run scripts. Extract it under `$SCRATCH/w3-router`. For a fresh checkout, connect `q4-all-1k/qsub60/env`, `model` and `versions.txt` to the corresponding CPU-router environment, historical MiniLM reference metadata and version manifest. The historical reference check reads MiniLM's revision file. Qwen Q4 performs all three embedding operations. Set `q4-all-1k/qwen.path` to the local Qwen3-8B snapshot and map database and trace paths as described in the base setup.

The team archive is `/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k/runs-20261206-q4`. Copy or link its `qwen-q4` directory to `$SCRATCH/w3-router/encoder-comparison/qwen-q4`. It contains the exact ONNX weights and tokenizer. The archive also contains the full raw trace in `62757962.tar.zst`. From the shared archive directory, run `sha256sum -c SHA256SUMS` to verify all inputs and outputs against the [published manifest](SHA256SUMS).

From the prepared runtime root on Perlmutter, launch one interactive allocation:

```sh
cd "$SCRATCH/w3-router/q4-all-1k"
export VLLM_ENGINE_READY_TIMEOUT_S=2400
salloc -A m4999_g -q interactive -C 'gpu&hbm40g' -N1 -n1 -c128 \
  --gpus-per-node=4 -t 02:00:00 \
  srun -N1 -n1 -c128 --gpus-per-node=4 --cpu-bind=none bash ./one.sh qsub60
```

The entry point regenerates teacher rankings, initializes the token layouts on the four live workers and checks their reasoning responses before opening the arrival stream. The allocation exits with the experiment. The [historical source export](../../base/REPRODUCE.md#original-auxiliary-w3-scripts) includes `deploy_full_q4.py`, which records how the final lane was derived from the prior router-only runtime.
