#!/usr/bin/env bash
# Run inside a four-GPU allocation after setup.sh and setup_agents.sh --model.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bank=$(cd "$here/../fewshot" && pwd)
snapshots=$bank/published
run=${1:?Pass the trace directory ID from all-methods.csv}
base=${SCRATCH:?}/w3-router
export W3_ASSIGNMENT=semantic W3_SEED=0 W3_ASSIGNMENT_SEED=0 W3_RATE=60 W3_N=1000
export W3_CATALOG_K=10 W3_CATALOG_CHARS=32768 W3_AWARENESS=live W3_SQL_SCOPE=private
export W3_CATALOG_POLICY=relevant W3_RESULTS=full W3_HISTORY_SIZE=64 W3_BATCH=16
export W3_AGENT_SQL_TIMEOUT_S=60 W3_VARIANT=cpuformat
unset W3_FEWSHOT_ORDER W3_FEWSHOT_K W3_DEMO_POLICY W3_DEMO_IPC
case "$run" in
    62253158) export W3_VARIANT=baseline W3_ASSIGNMENT=random ;;
    62253159) export W3_VARIANT=routing ;;
    62262467) export W3_VARIANT=gold100 ;;
    62262239) export W3_VARIANT=vram ;;
    62262862) ;;
    62469189-truncated-similarity) export W3_FEWSHOT_K=5 W3_FEWSHOT_ORDER=similarity ;;
    62469189-truncated-canonical) export W3_FEWSHOT_K=5 W3_FEWSHOT_ORDER=canonical ;;
    62475218-truncated-canonical) export W3_FEWSHOT_K=3 W3_FEWSHOT_ORDER=canonical ;;
    62477400-truncated-canonical-admission) export W3_DEMO_POLICY=admission ;;
    62477400-truncated-canonical-substitute|62554329-truncated-canonical-substitute)
        export W3_DEMO_POLICY=substitute ;;
    62560805-truncated-canonical-substitute) export W3_DEMO_POLICY=substitute W3_AGENT_SQL_TIMEOUT_S=90 ;;
    *) echo "Unknown published run: $run" >&2; exit 2 ;;
esac
if [[ ${W3_VARIANT} != baseline && ${W3_VARIANT} != routing ]]; then
    : "${W3_COMPARISON_JOB:?Set this to your completed semantic reference job}"
fi
export W3_DB_ROOT=${W3_DB_ROOT:-/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k}
export W3_DATA=${W3_DATA:-/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3}
export W3_STREAM=${W3_STREAM:-$W3_DATA/streams/w3_mix_s0.jsonl}
export W3_MODEL_PATH=${W3_MODEL_PATH:-$(cat "$base/agent-model.path")}
mkdir -p "$base/replays"
W3_CODE=$(mktemp -d "$base/replays/$run.XXXXXXXX")
export W3_CODE
tar -xzf "$snapshots/$run-runtime.tgz" -C "$W3_CODE"
# Three early launchers froze the author's Slurm ID. The per-account reference
# passed above must reach the same input validator when replayed elsewhere.
sed 's/export W3_COMPARISON_JOB=62253159$/export W3_COMPARISON_JOB=${W3_COMPARISON_JOB:?}/' \
    "$W3_CODE/launch.sbatch" > "$W3_CODE/run_node.sbatch"
for file in run_w.py tools_duckdb.py; do cmp "$W3_CODE/agent/$file" "$base/agent/$file"; done
if [[ $(basename "$(realpath "$W3_MODEL_PATH")") != "$(basename "$(cat "$W3_CODE/model-path.txt")")" ]]; then
    echo "Checkpoint differs from the snapshot used in $run" >&2; exit 1
fi
cp "$here"/{check_pilot_reference,inputs}.py "$W3_CODE/"
for file in model env versions.txt; do ln -s "$base/cpu-router/$file" "$W3_CODE/$file"; done
# The installed plugin entry points import w3trace from this run's source directory.
export PYTHONPATH="$W3_CODE${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n ${W3_DEMO_POLICY:-} ]]; then
    export W3_FEWSHOT_K=3 W3_FEWSHOT_ORDER=canonical
    export W3_DEMO_LAYOUTS="$snapshots/fewshot-k3-fOiyZijm/token-layouts.json"
    W3_DEMO_IPC=$(mktemp -d "${TMPDIR:-/tmp}/w3-demo.XXXXXXXX")
    export W3_DEMO_IPC
fi
if [[ -n ${W3_FEWSHOT_K:-} ]]; then
    export W3_FEWSHOT_CONTENT=truncated W3_FEWSHOT_BANK="$bank/fewshot_examples.jsonl"
    export W3_FEWSHOT_PLAN="$snapshots/fewshot-order-v1/pilot-truncated.json"
fi
if [[ ${2:-} == --prepare-only ]]; then
    echo "Prepared $W3_CODE for $run"
    exit 0
fi
: "${SLURM_JOB_ID:?Run in a four-GPU allocation or use --prepare-only}"
exec bash "$W3_CODE/run_node.sbatch"
