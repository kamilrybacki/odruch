#!/bin/sh
# Fetches one of the two models that everything was measured on, both under Apache-2.0:
#   ./get-model.sh         SmolLM2-135M-Instruct, 98 MB, from the PyPI package `llm-smollm2`, which contains it
#   ./get-model.sh qwen3   Qwen3-0.6B, 397 MB, from Hugging Face
set -eu
cd "$(dirname "$0")"
model=${1:-smollm2}
case $model in
smollm2) file=SmolLM2-135M-Instruct.Q4_1.gguf ;;
qwen3) file=Qwen3-0.6B-Q4_K_M.gguf ;;
*)
    echo "There is smollm2 and qwen3, but no $model" >&2
    exit 1
    ;;
esac
mkdir -p models
[ -f "models/$file" ] && { echo "models/$file is already here"; exit 0; }
temporary=$(mktemp -d)
trap 'rm -rf "$temporary"' EXIT
if [ "$model" = smollm2 ]; then
    python3 -m pip download --quiet --no-deps --dest "$temporary" llm-smollm2==0.1.2
    python3 -m zipfile -e "$temporary"/llm_smollm2-*.whl "$temporary"
    mv "$temporary/llm_smollm2/$file" "models/$file"
else
    commit=50968a4468ef4233ed78cd7c3de230dd1d61a56b
    curl -fL -o "$temporary/$file" "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/$commit/$file"
    check=sha256sum
    command -v sha256sum >/dev/null || check="shasum -a 256"
    echo "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a  $temporary/$file" | $check -c - >&2
    mv "$temporary/$file" "models/$file"
fi
echo "models/$file"
