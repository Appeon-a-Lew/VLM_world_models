#!/usr/bin/env bash
#SBATCH --job-name=physwm-shortcut
#SBATCH --account=eehpc-dev-2026d11-444g
#SBATCH --partition=normal-a100-80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=logs/shortcut_%x_%j.out
#
# Shortcut-reversed causal physics experiment (Proposal Question iii):
# Train on $WM/data_v2/shortcut_train (warm colors heavy, cool colors light) and
# evaluate on both shortcut_reversed (cool heavy, warm light) and val_id (random).
#
# Usage:
#   STYLE=direct  TRACK=action     sbatch scripts/hpc/run_shortcut_deucalion.slurm
#   STYLE=rollout TRACK=action     sbatch scripts/hpc/run_shortcut_deucalion.slurm
#   STYLE=rollout TRACK=multiframe sbatch scripts/hpc/run_shortcut_deucalion.slurm
set -euo pipefail

source "${REPO_DIR:-$HOME/adl4cv-worlmodels}/scripts/hpc/deucalion_env.sh"
cd "$REPO_DIR"
mkdir -p logs

STYLE="${STYLE:-rollout}"
TRACK="${TRACK:-action}"
SEED="${SEED:-0}"
DATA="${DATA:-$WM/data_v2}"
OUT="${OUT:-$WM/runs_v2/shortcut_${TRACK}_${STYLE}_s${SEED}}"

if [ "$TRACK" = "multiframe" ]; then
  FRAME_ARGS=(--frames 0,1,2 --no-action)
else
  FRAME_ARGS=(--frames 0)
fi

echo "=== Shortcut Experiment: STYLE=$STYLE TRACK=$TRACK SEED=$SEED -> $OUT ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -m physwm.vlm.sft --config configs/sft_qwen3vl2b.yaml --data "$DATA" \
  --train-split shortcut_train --tasks A,B --style "$STYLE" --no-pe --seed "$SEED" \
  "${FRAME_ARGS[@]}" --out "$OUT"

EVAL_BS="${EVAL_BS:-48}"
python -m physwm.vlm.infer --data "$DATA" --splits val_id shortcut_reversed \
  --tasks A B --lora "$OUT/adapter" --style "$STYLE" --no-pe --batch-size "$EVAL_BS" \
  "${FRAME_ARGS[@]}" --out "$OUT/pred_shortcut.jsonl"

python -m physwm.eval.report --data "$DATA" --splits val_id shortcut_reversed \
  --pred "sc_${TRACK}_${STYLE}=$OUT/pred_shortcut.jsonl" --out "$OUT/report"

echo "=== Completed Shortcut Experiment: STYLE=$STYLE TRACK=$TRACK SEED=$SEED ==="
