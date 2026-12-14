#!/usr/bin/env bash
# From a Perlmutter login node. Stores the CPU runtime and model on personal scratch.
set -euo pipefail
base=${SCRATCH:?}/w3-router/cpu-router
mkdir -p "$base/model/onnx" "$base/pip-cache"
if [[ ! -x "$base/env/bin/python" ]]; then
    if ! command -v python3.11 >/dev/null; then module load cray-python/3.11.7; fi
    python3.11 -m venv "$base/env"
fi
"$base/env/bin/python" -m pip install --cache-dir "$base/pip-cache" numpy==2.4.6 onnxruntime==1.32.0 tokenizers==0.23.3
revision=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
url=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/$revision
for file in tokenizer.json onnx/model.onnx; do
    if [[ ! -s "$base/model/$file" ]]; then
        curl --fail --location --retry 3 --output "$base/model/$file.partial" "$url/$file"
        mv "$base/model/$file.partial" "$base/model/$file"
    fi
done
"$base/env/bin/python" -m pip freeze > "$base/versions.txt"
echo "$revision" > "$base/model/REVISION"
