#!/usr/bin/env bash
# Install the Linux serving environment and the two isolated benchmark environments.
set -euo pipefail
cd "$(dirname "$0")/.."

environment() {
    if [[ ! -x "$1/bin/python" ]]; then
        uv venv --python 3.11 "$1"
    fi
}

benchmark() {
    local dir=".benchmarks/$1"
    if [[ ! -e "$dir" ]]; then
        git clone --no-checkout "$2" "$dir"
        git -C "$dir" checkout --detach "$3"
    fi
    if [[ "$(git -C "$dir" rev-parse HEAD)" != "$3" ]]; then
        echo "Expected $dir at $3. Existing checkout left untouched." >&2
        exit 1
    fi
}

environment .gpu
uv pip install --python .gpu/bin/python -r configs/discoveryworld/requirements-vllm.txt \
    "transformers>=4.57" accelerate safetensors huggingface_hub numpy scipy pandas pyyaml matplotlib tqdm tabulate

mkdir -p .benchmarks
benchmark boxing-gym https://github.com/kanishkg/boxing-gym b43e38cb03d09c13efa9cf4d9bae740d51157bfd
benchmark discoveryworld https://github.com/allenai/discoveryworld fd591323920be0d3786ef350955de1945aa571e5
environment .gpu-boxing
# PyTensor 2.20 relies on NumPy 1.x.
sed 's/^numpy==.*/numpy==1.26.4/' .benchmarks/boxing-gym/requirements.txt > .gpu-boxing/requirements.txt
uv pip install --python .gpu-boxing/bin/python -r .gpu-boxing/requirements.txt
environment .gpu-discovery
uv pip install --python .gpu-discovery/bin/python -r configs/discoveryworld/requirements.txt
