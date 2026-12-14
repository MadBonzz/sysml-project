#!/usr/bin/env bash
#SBATCH --job-name=w3-aditya-matrix
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=03:30:00
set -euo pipefail

repo_root="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$repo_root"

if ! command -v python3.11 >/dev/null 2>&1; then
    module load cray-python/3.11.7
fi

if [[ -z ${W3_DB_ROOT:-} ]]; then
    if [[ -s "$SCRATCH/w3-data/tpch/tpch_sf10.duckdb" && \
          -s "$SCRATCH/w3-data/tpch/tpch_sf100.duckdb" && \
          -s "$SCRATCH/w3-data/tpcds/tpcds_sf10.duckdb" ]]; then
        export W3_DB_ROOT="$SCRATCH/w3-data"
    else
        export W3_DB_ROOT="/global/cfs/cdirs/m4999/team19/shared/w3-router-pilot-1k"
    fi
fi

profiles_str="${W3_PROFILES:-live-recent-tool live-relevant-tool live-relevant-sysprefix live-relevant-dispatch-guard}"
read -r -a profiles <<< "$profiles_str"

echo "[$(date -Iseconds)] Starting W3 matrix job=${SLURM_JOB_ID:-local} W3_DB_ROOT=$W3_DB_ROOT profiles=${profiles[*]}"
for idx in "${!profiles[@]}"; do
    profile="${profiles[$idx]}"
    echo "[$(date -Iseconds)] === Arm $((idx + 1))/${#profiles[@]}: $profile ==="
    python3.11 experiments/base/eval.py run "$profile"
    echo "[$(date -Iseconds)] === Finished arm: $profile ==="
    if (( idx + 1 < ${#profiles[@]} )); then
        sleep 5
    fi
done
echo "[$(date -Iseconds)] Completed W3 matrix."
