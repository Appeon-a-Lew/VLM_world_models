#!/usr/bin/env bash
#SBATCH --job-name=physwm-v3-shortcut
#SBATCH --account=eehpc-dev-2026d11-444g
#SBATCH --partition=normal-a100-80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=logs/v3_shortcut_%x_%j.out
#
# Physically identifiable shortcut-reversal benchmark (PhysWM v3):
#   SUITE=geom (warm=tall/unstable, cool=short/stable; 3D aspect ratio IS observable in I_0)
#   SUITE=mass (2-object aimed collisions where mass ratio governs momentum transfer)
# Evaluates on BOTH matched shortcut_<suite>_id AND shortcut_<suite>_reversed!
set -euo pipefail

source "${REPO_DIR:-$HOME/adl4cv-worlmodels}/scripts/hpc/deucalion_env.sh"
cd "$REPO_DIR"
mkdir -p logs

SUITE="${SUITE:-geom}"       # geom | mass
TRACK="${TRACK:-action}"     # action | multiframe
STYLE="${STYLE:-direct}"     # direct | rollout
SEED="${SEED:-0}"
SFT_STEPS="${SFT_STEPS:-1200}"
DATA="${DATA:-$WM/data_v3}"
OUT="${OUT:-$WM/runs_v3/shortcut_${SUITE}_${TRACK}_${STYLE}_s${SEED}}"

if [ "$TRACK" = "multiframe" ]; then
  FRAME_ARGS=(--frames 0,1,2 --no-action)
else
  FRAME_ARGS=(--frames 0)
fi

echo "=== PhysWM v3 Shortcut: SUITE=$SUITE TRACK=$TRACK STYLE=$STYLE SEED=$SEED -> $OUT ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -m physwm.vlm.sft --config configs/sft_qwen3vl2b.yaml --data "$DATA" \
  --train-split "shortcut_${SUITE}_train" --tasks A,B --style "$STYLE" --no-pe \
  --max-steps "$SFT_STEPS" --seed "$SEED" "${FRAME_ARGS[@]}" --out "$OUT"

EVAL_BS="${EVAL_BS:-48}"
python -m physwm.vlm.infer --data "$DATA" \
  --splits "shortcut_${SUITE}_id" "shortcut_${SUITE}_reversed" \
  --tasks A B --lora "$OUT/adapter" --style "$STYLE" --no-pe --batch-size "$EVAL_BS" \
  "${FRAME_ARGS[@]}" --out "$OUT/pred_shortcut.jsonl"

python -m physwm.eval.report --data "$DATA" \
  --splits "shortcut_${SUITE}_id" "shortcut_${SUITE}_reversed" \
  --pred "sc_${SUITE}_${TRACK}_${STYLE}=$OUT/pred_shortcut.jsonl" --out "$OUT/report"

echo "=== Completed PhysWM v3 Shortcut: SUITE=$SUITE TRACK=$TRACK STYLE=$STYLE ==="
