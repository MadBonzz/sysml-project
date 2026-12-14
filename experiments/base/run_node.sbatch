#!/usr/bin/env bash
#SBATCH --job-name=w3-routed-trace
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=01:15:00
set -euo pipefail
base=$SCRATCH/w3-router
case "${W3_VARIANT:-custom}" in
    baseline|routing|cpuformat|vram|gold100)
        export W3_ASSIGNMENT=semantic W3_ASSIGNMENT_SEED=0 W3_SEED=0 W3_N=1000 W3_RATE=60
        export W3_SQL_SCOPE=private W3_AWARENESS=live W3_CATALOG_POLICY=relevant
        export W3_CATALOG_K=10 W3_CATALOG_CHARS=32768 W3_RESULTS=full W3_HISTORY_SIZE=64 W3_BATCH=16
        export W3_CATALOG_PREFORMAT=0
        if [[ $W3_VARIANT == baseline || $W3_VARIANT == routing ]]; then
            unset W3_COMPARISON_JOB
            export W3_CATALOG_DELIVERY=tool W3_GOLD_SEED_COUNT=0
            if [[ $W3_VARIANT == baseline ]]; then export W3_ASSIGNMENT=random; fi
        elif [[ $W3_VARIANT == cpuformat ]]; then
            export W3_CATALOG_DELIVERY=tool W3_GOLD_SEED_COUNT=0 W3_CATALOG_PREFORMAT=1
        elif [[ $W3_VARIANT == vram ]]; then
            export W3_CATALOG_DELIVERY=vram W3_GOLD_SEED_COUNT=0
        else
            export W3_CATALOG_DELIVERY=tool W3_GOLD_SEED_COUNT=100
            export W3_GOLD_FILE=${W3_GOLD_FILE:-$base/gold-first100.json}
            [[ -s $W3_GOLD_FILE ]] || { echo "Run prepare_gold.sbatch before allocating this GPU node" >&2; exit 1; }
        fi
        case "$W3_VARIANT" in
            cpuformat|vram|gold100) export W3_COMPARISON_JOB=${W3_COMPARISON_JOB:-62253159} ;;
        esac ;;
    custom) ;;
    *) echo "Unknown W3_VARIANT" >&2; exit 2 ;;
esac
assignment=${W3_ASSIGNMENT:-semantic}
assignment_seed=${W3_ASSIGNMENT_SEED:-0}
case "$assignment" in
    semantic) cpu_args=(--history-size "${W3_HISTORY_SIZE:-64}" --seed "$assignment_seed"); cpu_log=router.log ;;
    random) cpu_args=(--embedding-only); cpu_log=encoder.log ;;
    *) echo "W3_ASSIGNMENT must be semantic or random"; exit 2 ;;
esac
code=${W3_CODE:-$base/cpu-router}
cpu=${W3_ROUTER_HOME:-$code}
served=${W3_SERVED_MODEL:-Qwen/Qwen3-8B}
data=${W3_DB_ROOT:-$SCRATCH/dbkv}
w3=${W3_DATA:-/global/cfs/cdirs/m4999/team19/ap2568/dbkv-data/w3}
stream=${W3_STREAM:-$w3/streams/w3_mix_s0.jsonl}
if [[ ${W3_POOL:-} == mixed ]]; then
    [[ ${W3_DEMO_POLICY:-} == substitute && ${W3_BUILD_LAYOUTS:-0} == 0 &&
       -s ${W3_QWEN_PUBLIC_LAYOUTS:?} && -s ${W3_GRANITE_PUBLIC_LAYOUTS:?} ]] ||
        { echo 'Mixed serving requires substitution and both model layouts' >&2; exit 2; }
fi
model=${W3_MODEL_PATH:-$(cat "$base/agent-model.path")}
if [[ ${W3_VARIANT:-custom} =~ ^(cpuformat|vram|gold100)$ ]]; then
    "${W3_RUNTIME_ENV:-$SCRATCH/envs/dbkv-env}/bin/python" "$code/check_pilot_reference.py" "$base" "$code" "$data" "$w3" "$stream" "$model"
fi
for f in "$model/config.json" "$stream" "$w3/brief_tpch_compact.txt" "$w3/brief_tpcds_compact.txt" \
    "$data/tpch/tpch_sf10.duckdb" "$data/tpch/tpch_sf100.duckdb" "$data/tpcds/tpcds_sf10.duckdb"; do
    [[ -s $f ]] || { echo "Missing $f"; exit 1; }
done
if [[ ${1:-} == --check-only ]]; then exit 0; fi
out=$base/traces/${SLURM_JOB_ID:?}${W3_PROFILE:+-$W3_PROFILE}
if [[ -n ${W3_FEWSHOT_ORDER:-} ]]; then
    case "$W3_FEWSHOT_ORDER" in similarity|canonical) ;; *) exit 2 ;; esac
    case "${W3_FEWSHOT_CONTENT:?}" in full|truncated|compact) ;; *) exit 2 ;; esac
    out="$out-$W3_FEWSHOT_CONTENT-$W3_FEWSHOT_ORDER"
fi
if [[ -n ${W3_DEMO_POLICY:-} ]]; then
    case "$W3_DEMO_POLICY" in admission|substitute) ;; *) exit 2 ;; esac
    [[ ${W3_FEWSHOT_K:-5} == 3 && ${W3_FEWSHOT_ORDER:-} == canonical && ( ${W3_POOL:-} == mixed || -s ${W3_DEMO_LAYOUTS:-} || ${W3_BUILD_LAYOUTS:-0} == 1 ) ]]
    out="$out-$W3_DEMO_POLICY"
fi
mkdir -p "$(dirname "$out")"
mkdir "$out"
if [[ -n ${W3_PROFILE_CONFIG:-} ]]; then printf '%s\n' "$W3_PROFILE_CONFIG" > "$out/profile.json"; fi
if [[ -n ${W3_DEMO_POLICY:-} ]]; then
    if [[ ${W3_POOL:-} == mixed ]]; then
        cp "$W3_QWEN_PUBLIC_LAYOUTS" "$out/qwen-layouts.json"
        cp "$W3_GRANITE_PUBLIC_LAYOUTS" "$out/granite-layouts.json"
        export W3_QWEN_PUBLIC_LAYOUTS="$out/qwen-layouts.json" W3_GRANITE_PUBLIC_LAYOUTS="$out/granite-layouts.json"
        export W3_DEMO_IPC=$(mktemp -d "${TMPDIR:-/tmp}/w3-demo.XXXXXXXX")
    elif [[ ${W3_BUILD_LAYOUTS:-0} == 1 ]]; then
        echo '{"block_tokens":16,"layouts":{}}' > "$out/token-layouts.json"
        export W3_DEMO_IPC=$(mktemp -d "${TMPDIR:-/tmp}/w3-demo.XXXXXXXX")
    else
        cp "$W3_DEMO_LAYOUTS" "$out/token-layouts.json"
    fi
    if [[ ${W3_POOL:-} != mixed ]]; then export W3_DEMO_LAYOUTS="$out/token-layouts.json"; fi
fi
export W3_TRACE_DIR="$out" HF_HOME=$SCRATCH/huggingface HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT=$SCRATCH/cache/vllm TRITON_CACHE_DIR=$SCRATCH/cache/triton
export FLASHINFER_WORKSPACE_BASE=$SCRATCH/cache TORCHINDUCTOR_CACHE_DIR=$SCRATCH/cache/inductor
export VLLM_PLUGINS=w3_agent_trace,w3_agent_stats
export VLLM_USE_V2_MODEL_RUNNER=0
export VIRTUAL_ENV="${W3_RUNTIME_ENV:-$SCRATCH/envs/dbkv-env}"
export PATH="$VIRTUAL_ENV/bin:$PATH"
# Triton builds a Python extension when each engine first uses the GPU.
python_headers=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
if [[ ! -r "$python_headers/Python.h" ]]; then
    python_headers=/opt/cray/pe/python/3.11.7/include/python3.11
fi
[[ -r "$python_headers/Python.h" ]] || { echo "Missing Python headers in $python_headers" >&2; exit 1; }
export CPATH="$python_headers${CPATH:+:$CPATH}"
python -m pip freeze > "$out/agent-versions.txt"
cp "$cpu/versions.txt" "$out/router-versions.txt"
cp "$code"/{router,encoder,run_agents,sql_context,inputs,prepare_gold}.py "$out/"
if [[ -n ${W3_FEWSHOT_ORDER:-} ]]; then
    cp "$code/fewshot.py" "$W3_FEWSHOT_PLAN" "$W3_FEWSHOT_BANK" "$out/"
    export W3_FEWSHOT_PLAN="$out/$(basename "$W3_FEWSHOT_PLAN")"
    export W3_FEWSHOT_BANK="$out/$(basename "$W3_FEWSHOT_BANK")"
fi
cp "$code"/{plain_select,granite_final_prompt}.py "$out/"
if [[ -n ${W3_POOL:-} ]]; then
    cp "$code"/../mixed/split_pool/{check_pool,complexity,isolation,proxy}.py "$out/"
    if [[ -n ${W3_TIER_CLASSIFIER:-} ]]; then
        cp "$W3_TIER_CLASSIFIER" "$out/tier_classifier.json"
        export W3_TIER_CLASSIFIER="$out/tier_classifier.json"
    fi
fi
cp -r "$code/w3trace" "$out/"
mkdir "$out/agent"
cp "$base/agent"/{run_w,tools_duckdb}.py "$out/agent/"
export PYTHONPATH="$out${PYTHONPATH:+:$PYTHONPATH}"
cp "$0" "$out/launch.sbatch"
printf '%s\n' "$model" > "$out/model-path.txt"
nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv > "$out/gpus.csv"
mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[[ ${#gpus[@]} == 4 ]]
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
    if [[ ${W3_BUILD_LAYOUTS:-0} == 1 || ${W3_POOL:-} == mixed ]]; then
        rm -f -- "${W3_DEMO_IPC:?}"/w{0,1,2,3}.sock
        rmdir "$W3_DEMO_IPC" 2>/dev/null || true
    fi
}
trap cleanup EXIT
setsid nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm \
    --format=csv,nounits --loop=1 > "$out/gpu-samples.csv" 2> "$out/gpu-sampler.log" &
pids+=("$!")
if [[ ${W3_ENCODER_SCOPE:-minilm} != minilm ]]; then
    cpu_args+=(--q4-dir "${W3_Q4_DIR:?}")
fi
setsid "$cpu/env/bin/python" "$out/router.py" --model-dir "$cpu/model" --trace-dir "$out" \
    --embedding-batch "${W3_BATCH:-16}" "${cpu_args[@]}" > "$out/$cpu_log" 2>&1 &
pids+=("$!")
urls=() physical_urls=()
for i in 0 1 2 3; do
    port=$((9120+i))
    physical_urls+=("http://127.0.0.1:$port")
    weights=$model backend=$served built_in_reasoning=${W3_THINKING:-0}
    worker_env=("CUDA_VISIBLE_DEVICES=${gpus[i]}" "W3_WORKER=$i")
    options=()
    if [[ -n ${W3_POOL:-} ]]; then
        backend=Qwen/Qwen3-8B built_in_reasoning=1
        layout=${W3_QWEN_PUBLIC_LAYOUTS:-${D:-.}/qformat.json}
        if [[ $W3_POOL == mixed && $i -ge 2 ]]; then
            weights=${W3_GRANITE_MODEL_PATH:-$(cat "$D/model.path")}
            backend=ibm-granite/granite-4.2-8b
            layout=${W3_GRANITE_PUBLIC_LAYOUTS:-${D:-.}/gformat.json}
        elif [[ $W3_POOL == pd22 ]]; then
            role=kv_producer; [[ $i -lt 2 ]] || role=kv_consumer
            options+=(--kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$role\",\"engine_id\":\"w3-$SLURM_JOB_ID-$i\",\"kv_load_failure_policy\":\"fail\"}")
        fi
        if [[ $W3_POOL == mixed ]]; then
            worker_env+=("W3_DEMO_LAYOUTS=$layout")
            options+=(--speculative-config '{"method":"suffix","num_speculative_tokens":24,"suffix_decoding_max_cached_requests":0}')
        fi
        worker_env+=("W3_PUBLIC_LAYOUTS=$layout" "VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1"
                     "VLLM_NIXL_SIDE_CHANNEL_PORT=$((5650+i))")
        urls+=("http://127.0.0.1:9110/$i")
        printf '%s\t%s\t%s\t%s\n' "$i" "${gpus[i]}" "$port" "$backend" >> "$out/workers.tsv"
    else
        options+=(--speculative-config '{"method":"suffix","num_speculative_tokens":24}')
        urls+=("http://127.0.0.1:$port")
        printf '%s\t%s\t%s\n' "$i" "${gpus[i]}" "$port" >> "$out/workers.tsv"
    fi
    tool_parser=hermes reasoning_parser=qwen3
    if [[ $backend == ibm-granite/* ]]; then
        tool_parser=qwen3_coder reasoning_parser=granite_thinking_parser
    fi
    if [[ $built_in_reasoning == 1 ]]; then options+=(--reasoning-parser "$reasoning_parser"); fi
    env "${worker_env[@]}" setsid "$VIRTUAL_ENV/bin/python" "$VIRTUAL_ENV/bin/vllm" serve "$weights" \
        --served-model-name "$backend" --port "$port" --host 127.0.0.1 --tensor-parallel-size 1 \
        --max-model-len 32768 --gpu-memory-utilization 0.90 --seed 0 --enable-prefix-caching \
        --enable-per-request-metrics --enable-prompt-tokens-details --enable-auto-tool-choice \
        --tool-call-parser "$tool_parser" --no-async-scheduling "${options[@]}" > "$out/server-$i.log" 2>&1 &
    pids+=("$!")
done
if [[ -n ${W3_POOL:-} ]]; then
    setsid python "$out/proxy.py" > "$out/proxy.log" 2>&1 &
    pids+=("$!")
fi
deadline=$((SECONDS+1500))
for endpoint in http://127.0.0.1:9100/status "${physical_urls[@]/%//health}"; do
    until curl -fsS --max-time 2 "$endpoint" >/dev/null 2>&1; do
        for pid in "${pids[@]}"; do kill -0 "$pid" || { echo "Startup failed; see $out"; exit 1; }; done
        (( SECONDS < deadline )) || { echo "Startup timed out"; exit 1; }
        sleep 3
    done
done
if [[ ${W3_CATALOG_DELIVERY:-tool} == vram ]]; then
    # CUDA ordinals in the driver must match the UUID ordering of the four vLLM endpoints.
    export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${gpus[*]}")"
fi
if [[ ${W3_BUILD_LAYOUTS:-0} == 1 ]]; then python "$code/build_layouts.py"; fi
if [[ -n ${W3_POOL:-} ]]; then python "$out/check_pool.py"; fi
python "$out/run_agents.py" --model "$served" --agent-dir "$out/agent" --stream "$stream" --brief-dir "$w3" \
    --db-root "$data" --trace-dir "$out" --urls "${urls[@]}" --n "${W3_N:-1000}" --rate "${W3_RATE:-60}" \
    --assignment "$assignment" --assignment-seed "$assignment_seed" --seed "${W3_SEED:-0}" \
    --scope "${W3_SQL_SCOPE:-private}" --awareness "${W3_AWARENESS:-live}" --results "${W3_RESULTS:-full}" \
    --catalog-policy "${W3_CATALOG_POLICY:-relevant}"
# Before Slurm tears down the engine processes, drain their off-thread token writers.
touch "$out/finish.flush"
shopt -s nullglob
for i in 0 1 2 3; do
    shards=("$out"/engine-w"$i"-*.jsonl)
    (( ${#shards[@]} )) || { echo "Missing engine trace for worker $i"; exit 1; }
    for shard in "${shards[@]}"; do
        deadline=$((SECONDS+90))
        until [[ -f ${shard%.jsonl}.flushed ]]; do
            (( SECONDS < deadline )) || { echo "Trace did not drain: $shard"; exit 1; }
            sleep 1
        done
    done
done
