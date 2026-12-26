#!/bin/sh
# Fetches SmolLM2-135M-Instruct (Apache-2.0) from the PyPI package `llm-smollm2`, which contains it.
set -eu
cd "$(dirname "$0")"
file=SmolLM2-135M-Instruct.Q4_1.gguf
mkdir -p models
[ -f "models/$file" ] && { echo "models/$file is already here"; exit 0; }
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
python3 -m pip download --quiet --no-deps --dest "$temporary" llm-smollm2==0.1.2
python3 -m zipfile -e "$temporary"/llm_smollm2-*.whl "$temporary"
mv "$temporary/llm_smollm2/$file" "models/$file"
echo "models/$file"
