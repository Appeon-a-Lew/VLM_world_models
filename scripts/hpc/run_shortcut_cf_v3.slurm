#!/usr/bin/env bash
#SBATCH --job-name=v3-sc-geom-cf
#SBATCH --account=eehpc-dev-2026d11-444g
#SBATCH --partition=dev-a100-40,dev-a100-80,normal-a100-40,normal-a100-80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/v3_sc_geom_cf_%j.out
#
# Decisive RQ2 test: Does matched counterfactual recolor training cure the -14.3 pp / -8.3 pp
# geometric-stability appearance shortcut on shortcut_geom (at exact 4k episode & 1200 step budget)?
set -euo pipefail

source "${REPO_DIR:-$HOME/adl4cv-worlmodels}/scripts/hpc/deucalion_env.sh"
cd "$REPO_DIR"
mkdir -p logs

DATA="${DATA:-$WM/data_v3}"
SEED="${SEED:-0}"
SFT_STEPS="${SFT_STEPS:-1200}"
EVAL_BS="${EVAL_BS:-48}"

# 1. Generate 667 matched counterfactual families (4,002 episodes, exact match to 4,000 shortcut_geom_train)
if [ ! -f "$DATA/shortcut_geom_cf/train/index.jsonl" ]; then
  python -m physwm.sim.counterfactual --config configs/sim_v3_shortcut_geom_train.yaml \
    --split train --seed-start 9950001 --n 667 --out "$DATA/shortcut_geom_cf" --workers 16
fi

# 2. Train Action-Text Causal (family-batched, 1200 matched steps, Direct style)
OUT_ACT="$WM/runs_v3/shortcut_geom_action_causal_s${SEED}"
python -m physwm.vlm.sft --config configs/sft_qwen3vl2b.yaml --data "$DATA/shortcut_geom_cf" \
  --train-split train --tasks A,B,CF --style direct --family-batch --no-pe \
  --max-steps "$SFT_STEPS" --seed "$SEED" --frames 0 --out "$OUT_ACT"
python -m physwm.vlm.infer --data "$DATA" \
  --splits shortcut_geom_id shortcut_geom_reversed \
  --tasks A B --lora "$OUT_ACT/adapter" --style direct --no-pe --batch-size "$EVAL_BS" \
  --frames 0 --out "$OUT_ACT/pred_shortcut.jsonl"
python -m physwm.eval.report --data "$DATA" \
  --splits shortcut_geom_id shortcut_geom_reversed \
  --pred "sc_geom_act_causal=$OUT_ACT/pred_shortcut.jsonl" --out "$OUT_ACT/report"

# 3. Train Multi-Frame Causal (family-batched, 1200 matched steps, Direct style)
OUT_MF="$WM/runs_v3/shortcut_geom_multiframe_causal_s${SEED}"
python -m physwm.vlm.sft --config configs/sft_qwen3vl2b.yaml --data "$DATA/shortcut_geom_cf" \
  --train-split train --tasks A,B --style direct --family-batch --no-pe \
  --max-steps "$SFT_STEPS" --seed "$SEED" --frames 0,1,2 --no-action --out "$OUT_MF"
python -m physwm.vlm.infer --data "$DATA" \
  --splits shortcut_geom_id shortcut_geom_reversed \
  --tasks A B --lora "$OUT_MF/adapter" --style direct --no-pe --batch-size "$EVAL_BS" \
  --frames 0,1,2 --no-action --out "$OUT_MF/pred_shortcut.jsonl"
python -m physwm.eval.report --data "$DATA" \
  --splits shortcut_geom_id shortcut_geom_reversed \
  --pred "sc_geom_mf_causal=$OUT_MF/pred_shortcut.jsonl" --out "$OUT_MF/report"

echo "=== Completed shortcut_geom causal recolor test ==="
