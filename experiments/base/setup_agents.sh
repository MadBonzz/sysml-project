#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$SCRATCH/w3-router
repo=$base/dbkv
envdir=$SCRATCH/envs/dbkv-env
export HF_HOME=$SCRATCH/huggingface PIP_CACHE_DIR=$SCRATCH/cache/pip
mkdir -p "$base" "$base/agent" "$SCRATCH/envs"
if [[ ! -d "$repo/.git" ]]; then
    git clone https://github.com/KilroyHere/dbkv.git "$repo"
fi
agent=defc2fa98b60b9da750791ed86fccd55de9974ba
for f in run_w.py tools_duckdb.py; do
    git -C "$repo" show "$agent:harness/agent_duckdb/$f" > "$base/agent/$f.tmp"
    mv "$base/agent/$f.tmp" "$base/agent/$f"
done
if [[ ! -x "$envdir/bin/python" ]]; then
    if ! command -v python3.11 >/dev/null; then module load cray-python/3.11.7; fi
    python3.11 -m venv "$envdir"
fi
py=$envdir/bin/python
"$py" -m pip install vllm==0.33.0 duckdb==2.0.0 sqlglot==30.29.0 aiohttp wheel
if ! "$py" -c "from importlib.metadata import version; from arctic_inference.suffix_decoding import SuffixDecodingCache; assert version('arctic-inference')=='0.1.1'" 2>/dev/null; then
    build=$base/arctic-build-deps
    "$py" -m pip install --target "$build" nanobind==2.9.2 grpcio-tools
    headers=$("$py" -c "import sysconfig; print(sysconfig.get_path('include'))")
    if [[ ! -f "$headers/Python.h" ]]; then headers=/opt/cray/pe/python/3.11.7/include/python3.11; fi
    PATH="$envdir/bin:$PATH" PYTHONPATH="$build" CMAKE_BUILD_PARALLEL_LEVEL=4 \
        CMAKE_ARGS="-DPython_EXECUTABLE=$py -DPython_INCLUDE_DIR=$headers" \
        CC=/opt/cray/pe/gcc-native/13/bin/gcc CXX=/opt/cray/pe/gcc-native/13/bin/g++ \
        "$py" -m pip install --no-deps --no-build-isolation arctic-inference==0.1.1
fi
"$py" -m pip install --no-build-isolation --no-deps "$here"
if [[ ${1:-} == --model ]]; then
    "$py" -c "import os; from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-8B', revision=os.getenv('W3_MODEL_REVISION'), allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model']))" > "$base/agent-model.path.tmp"
    mv "$base/agent-model.path.tmp" "$base/agent-model.path"
fi
