# Replaying a published arm

The [replay launcher](../../base/replay_published.sh) restores the recorded code, chooses the original settings for the supplied run ID, and starts four workers. Run setup from the [installation guide](../../base/REPRODUCE.md) first, setting `W3_MODEL_REVISION=b968826d9c46dd6066d109eabc6255188de91218` before downloading Qwen. Run the launcher **from the checkout** so it can find the bundled inputs. For example, on Perlmutter:

```bash
launcher="$PWD/experiments/base/replay_published.sh"
# Within a fresh four-GPU allocation, establish your own semantic reference.
bash "$launcher" 62253159
# In a subsequent allocation, substitute your semantic job ID here.
read -r -p "Completed semantic job ID: " W3_COMPARISON_JOB
export W3_COMPARISON_JOB
bash "$launcher" 62560805-truncated-canonical-substitute
```

For a CPU-only check of snapshot extraction and model/agent identity, add `--prepare-only` after the run ID. For gold seeding, run the CPU gold-reference preparation from the guide using the same `W3_DB_ROOT` first. The helper redirects the hard-coded reference job ID used by three early launchers to your reference. The captured launchers themselves remain archived. [Recorded settings for each run](recorded-settings.json) give the model, database stamps, drain policy and other values actually logged.

The archives named for each trace directory contain exactly the Python modules, launcher, package version lists and worker map captured there. Job 62262239 is the interrupted VRAM staging pilot. The full Slurm ID plus arm suffix matches the run column in the [metrics table](../../results/reports/all-methods.csv). The [historical source guide](../../base/REPRODUCE.md#original-auxiliary-w3-scripts) restores the original few-shot staging scripts and their scratch layout.

1. Follow the [environment setup](../../base/REPRODUCE.md). Keep the stream at its full reference checksum and set `W3_DB_ROOT=/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k`. The shared files have the original sizes and modification times. Run the reference semantic arm in your own scratch for the follow-up comparison checks.
2. Deploy a separate copy of the editable `experiments/base` directory per historical version. Extract the corresponding runtime archive into a **fresh temporary directory**, overlay its top-level Python modules and `w3trace/` onto the deployed copy, and copy `launch.sbatch` to `run_node.sbatch`. Use the archived `agent/` modules under `$SCRATCH/w3-router/agent`. Reinstall the trace plugin from the deployed copy in the serving environment as in `setup_agents.sh`. Set `W3_CODE` to the deployed copy. Use the matching historical launcher for older timeout and drain defaults.
3. For the four original methods, use the named variants in the reproduction guide. For few-shot and later arms set `W3_VARIANT=cpuformat`, `W3_COMPARISON_JOB` to your semantic job, `W3_FEWSHOT_BANK` to the sibling `fewshot_examples.jsonl`, `W3_FEWSHOT_PLAN` to `fewshot-order-v1/pilot-truncated.json`, and `W3_FEWSHOT_CONTENT=truncated`. Select the bank before launching each fresh set of four servers.
4. Five-shot uses `W3_FEWSHOT_K=5` and `W3_FEWSHOT_ORDER=similarity` or `canonical`. Three-shot uses `W3_FEWSHOT_K=3` and `W3_FEWSHOT_ORDER=canonical`. For the ordinary three-shot control leave `W3_DEMO_POLICY` unset. For admission and substitution set it to `admission` or `substitute`, set `W3_DEMO_LAYOUTS` to `fewshot-k3-fOiyZijm/token-layouts.json`, and set `W3_DEMO_IPC` to a fresh private node-local directory accessible to all four serving processes (create it before launch).
5. For broad cache eligibility and parsed keys use the runtime from 62554329 or 62560805 with substitution enabled. For the last run set `W3_AGENT_SQL_TIMEOUT_S=90`. For the historical 60-second counterpart use 62554329. The `combined-*/` and `timeout90-*/` scripts in the historical source export capture the exact launch differences and reducers. Launch in a one-node four-GPU allocation as in the reproduction guide. Inspect each arm's eight flush markers and task count before comparing metrics.

`pilot-original.jsonl.gz` contains the original pilot records. Its **decompressed** hash is listed in `shared-SHA256SUMS.txt`. For standalone analysis the team folder also contains a copy rewritten to use the shared databases. Use the full upstream stream when the historical launcher validates its checksum.
