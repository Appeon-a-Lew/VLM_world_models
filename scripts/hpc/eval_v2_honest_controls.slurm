#!/usr/bin/env bash
#SBATCH --job-name=v2-honest-ctrl
#SBATCH --account=eehpc-dev-2026d11-444g
#SBATCH --partition=dev-a100-40,dev-a100-80,normal-a100-40,normal-a100-80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=00:45:00
#SBATCH --output=logs/v2_honest_ctrl_%j.out
#
# Fast (~10 min) honest diagnostic controls on EXISTING PhysWM v2 data & checkpoints:
#   1. Classical kinematics baselines (static, const_velocity, const_velocity_02, const_accel_02) on data_v2
#   2. IDM Mean-of-8 & Median-of-8 controls on existing action_idm_s0 candidates
#   3. Physion AUROC / Balanced Accuracy + paired McNemar tests
set -euo pipefail

source "${REPO_DIR:-$HOME/adl4cv-worlmodels}/scripts/hpc/deucalion_env.sh"
cd "$REPO_DIR"
mkdir -p logs

OUT="$WM/runs_v2/honest_controls"
mkdir -p "$OUT/physion" "$OUT/physbench" "$OUT/baselines" "$OUT/idm"

echo "=== 1. Kinematics baselines on data_v2 ==="
python -m physwm.eval.baselines --data "$WM/data_v2" \
  --splits val_id val_ood_forces val_ood_objects val_ood_config val_ood_tilt \
  --out "$OUT/baselines"
python -m physwm.eval.report --data "$WM/data_v2" \
  --splits val_id val_ood_forces val_ood_objects val_ood_config val_ood_tilt \
  --pred static="$OUT/baselines/static.jsonl" \
         const_vel_01="$OUT/baselines/const_velocity.jsonl" \
         const_vel_02="$OUT/baselines/const_velocity_02.jsonl" \
         const_acc_02="$OUT/baselines/const_accel_02.jsonl" \
  --out "$OUT/baselines/report"

echo "=== 2. IDM Mean-of-8 & Median-of-8 controls on existing v2 action_idm_s0 candidates ==="
if [ -f "$WM/runs_v2/action_idm_s0/cand_ood.jsonl" ]; then
  python -m physwm.vlm.idm aggregate --data "$WM/data_v2" \
    --splits val_id val_ood_forces val_ood_objects val_ood_config val_ood_tilt \
    --candidates "$WM/runs_v2/action_idm_s0/cand_ood.jsonl" --mode mean --out "$OUT/idm/mean8_ood.jsonl"
  python -m physwm.vlm.idm aggregate --data "$WM/data_v2" \
    --splits val_id val_ood_forces val_ood_objects val_ood_config val_ood_tilt \
    --candidates "$WM/runs_v2/action_idm_s0/cand_ood.jsonl" --mode median --out "$OUT/idm/median8_ood.jsonl"
  python -m physwm.eval.report --data "$WM/data_v2" \
    --splits val_id val_ood_forces val_ood_objects val_ood_config val_ood_tilt \
    --pred greedy_rollout="$WM/runs_v2/action_rollout_s0/pred_ood.jsonl" \
           idm_best8="$WM/runs_v2/action_idm_s0/pred_ood.jsonl" \
           mean8="$OUT/idm/mean8_ood.jsonl" \
           median8="$OUT/idm/median8_ood.jsonl" \
    --out "$OUT/idm/report"
fi

echo "=== 3. Physion AUROC diagnostic controls ==="
PH_MAN="$WM/real_videos/physion/manifest.jsonl"
PB_MAN="$WM/real_videos/physbench/manifest_real.jsonl"

python -m physwm.eval.real_video --benchmark physion --manifest "$PH_MAN" \
  --batch-size 32 --out "$OUT/physion/zeroshot_base.json"

for run in action_direct_s0 action_causal_s0 action_cf_grpo_s0 \
           multiframe_direct_s0 multiframe_causal_s0 multiframe_causal_mixed_s0 multiframe_cf_grpo_s0; do
  lora="$WM/runs_v2/${run}/adapter"
  if [ -d "$lora" ]; then
    python -m physwm.eval.real_video --benchmark physion --manifest "$PH_MAN" \
      --lora "$lora" --batch-size 32 --out "$OUT/physion/${run}.json"
  fi
done

echo "=== 4. Paired McNemar tests on existing v2 PhysBench & Physion ==="
for pair in \
  "multiframe_causal_s0 multiframe_cf_grpo_s0" \
  "action_causal_s0 action_cf_grpo_s0" \
  "multiframe_causal_mixed_s0 multiframe_cf_grpo_mixed_s0" \
  "zeroshot_base multiframe_cf_grpo_s0" \
  "zeroshot_base action_causal_s0"; do
  set -- $pair
  A="$1"; B="$2"
  if [ -f "$WM/runs_v2/physbench_eval/${A}.json" ] && [ -f "$WM/runs_v2/physbench_eval/${B}.json" ]; then
    echo "--- PhysBench: $A vs $B ---"
    python -m physwm.eval.compare_real \
      --a "${A}=$WM/runs_v2/physbench_eval/${A}.json" \
      --b "${B}=$WM/runs_v2/physbench_eval/${B}.json"
  fi
  if [ -f "$WM/runs_v2/physion_eval/${A}.json" ] && [ -f "$WM/runs_v2/physion_eval/${B}.json" ]; then
    echo "--- Physion: $A vs $B ---"
    python -m physwm.eval.compare_real \
      --a "${A}=$WM/runs_v2/physion_eval/${A}.json" \
      --b "${B}=$WM/runs_v2/physion_eval/${B}.json"
  fi
done

echo "=== Completed v2 honest diagnostic controls ==="
