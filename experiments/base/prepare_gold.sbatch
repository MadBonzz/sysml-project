#!/usr/bin/env bash
#SBATCH --job-name=w3-gold-references
#SBATCH --account=m4999
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
set -euo pipefail
base=$SCRATCH/w3-router
w3=${W3_DATA:-/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3}
"$SCRATCH/envs/dbkv-env/bin/python" "${W3_CODE:-$base/cpu-router}/prepare_gold.py" \
    --agent-dir "$base/agent" --db-root "${W3_DB_ROOT:-$SCRATCH/dbkv}" \
    --stream "${W3_STREAM:-$w3/streams/w3_mix_s0.jsonl}" --n 100 \
    --out "${W3_GOLD_FILE:-$base/gold-first100.json}"
