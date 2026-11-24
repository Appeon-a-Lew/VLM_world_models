#!/usr/bin/env bash
# One-time environment setup on Deucalion (run from an interactive node or login node).
# Usage: PROJECT_BASE=<your_id> bash scripts/hpc/bootstrap_deucalion.sh
set -euo pipefail

source "$(dirname "$0")/deucalion_env.sh"
mkdir -p "$WM/cache" "$WM/hf" "$WM/data_v2" "$WM/runs_v2" "$WM/logs"

if [ ! -d "$WM/venv" ]; then
  python3 -m venv "$WM/venv"
fi
# shellcheck disable=SC1091
source "$WM/venv/bin/activate"

pip install --upgrade pip wheel
pip install -e "$REPO_DIR[dev]"

echo "=== Verifying Qwen3-VL-2B-Instruct download ==="
python -c "
from transformers import AutoProcessor
AutoProcessor.from_pretrained('Qwen/Qwen3-VL-2B-Instruct')
print('Processor cached successfully in', '$HF_HOME')
"

echo "=== Running unit test suite ==="
cd "$REPO_DIR"
pytest -q tests

echo "=== Bootstrap complete: WM=$WM ==="
