#!/usr/bin/env bash
# One-time environment setup on Deucalion login node (internet access for pip + HF download).
# Usage: bash scripts/hpc/bootstrap_deucalion.sh
set -euo pipefail

export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
source "$(dirname "$0")/deucalion_env.sh"
mkdir -p "$WM/cache" "$WM/hf" "$WM/data_v2" "$WM/runs_v2" "$WM/logs" "$WM/tmp"

if [ ! -d "$WM/venv" ]; then
  python3 -m venv "$WM/venv"
fi
# shellcheck disable=SC1091
source "$WM/venv/bin/activate"

pip install --upgrade pip wheel
# Install PyTorch with CUDA 12.4 wheels explicitly, then physwm + dev deps
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -e "$REPO_DIR[dev]"

echo "=== Pre-caching Qwen/Qwen3-VL-2B-Instruct into $HF_HOME ==="
python -c "
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
AutoProcessor.from_pretrained('Qwen/Qwen3-VL-2B-Instruct')
Qwen3VLForConditionalGeneration.from_pretrained('Qwen/Qwen3-VL-2B-Instruct', dtype='auto')
print('Model cached successfully in', '$HF_HOME')
"

echo "=== Bootstrap complete: WM=$WM ==="
