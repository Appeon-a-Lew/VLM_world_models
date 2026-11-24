#!/usr/bin/env bash
#SBATCH --job-name=physwm-gen-v2
#SBATCH --account=eehpc-dev-2026d11-444g
#SBATCH --partition=dev-a100-80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/gen_v2_%j.out
#
# Generate the PhysWM v2 MuJoCo benchmark using hardware-accelerated EGL on a Deucalion GPU node.
#
# Quick 2-minute debug dataset:
#   DEBUG=1 sbatch --time=00:25:00 scripts/hpc/gen_v2_data.slurm
# Full production dataset:
#   sbatch -p normal-a100-40 --time=03:00:00 scripts/hpc/gen_v2_data.slurm
set -euo pipefail

source "${REPO_DIR:-$HOME/adl4cv-worlmodels}/scripts/hpc/deucalion_env.sh"
cd "$REPO_DIR"
mkdir -p "$WM/data_v2" logs

DATA="${DATA:-$WM/data_v2}"
WORKERS="${WORKERS:-16}"
DEBUG="${DEBUG:-0}"

if [ "$DEBUG" = "1" ]; then
  DATA="${DATA}_debug"
  N_TRAIN=300; N_CF_TRAIN=50; N_VAL=60; N_CF_VAL=20; N_SHORTCUT=150
else
  N_TRAIN=10000; N_CF_TRAIN=1667; N_VAL=500; N_CF_VAL=100; N_SHORTCUT=6000
fi

echo "=== Generating PhysWM v2 dataset (DEBUG=$DEBUG, workers=$WORKERS) -> $DATA ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 1. Core multi-interaction training & ID validation (push + stack + drop)
python -m physwm.sim.generate --config configs/sim_v2_train.yaml --split train    --seed-start 0       --n "$N_TRAIN" --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v2_train.yaml --split val_id   --seed-start 1000000 --n "$N_VAL"   --out "$DATA" --workers "$WORKERS"

# 2. OOD evaluation splits (forces, shapes, config/camera, held-out tilt!)
python -m physwm.sim.generate --config configs/sim_v2_ood_forces.yaml  --split val_ood_forces  --seed-start 2000000 --n "$N_VAL" --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v2_ood_objects.yaml --split val_ood_objects --seed-start 3000000 --n "$N_VAL" --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v2_ood_config.yaml  --split val_ood_config  --seed-start 4000000 --n "$N_VAL" --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v2_ood_tilt.yaml    --split val_ood_tilt    --seed-start 5000000 --n "$N_VAL" --out "$DATA" --workers "$WORKERS"

# 3. Shortcut-reversed color-density splits (Proposal Question iii)
python -m physwm.sim.generate --config configs/sim_v2_shortcut_train.yaml    --split shortcut_train    --seed-start 6000000 --n "$N_SHORTCUT" --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v2_shortcut_reversed.yaml --split shortcut_reversed --seed-start 7000000 --n "$N_VAL"      --out "$DATA" --workers "$WORKERS"

# 4. Matched counterfactual families (train + val)
python -m physwm.sim.counterfactual --config configs/sim_v2_train.yaml --split train --seed-start 9901001 --n "$N_CF_TRAIN" --out "$DATA/cf" --workers "$WORKERS"
python -m physwm.sim.counterfactual --config configs/sim_v2_train.yaml --split val   --seed-start 9901000 --n "$N_CF_VAL"   --out "$DATA/cf" --workers "$WORKERS"

# 5. Trivial physics baselines (static & const_velocity)
python -m physwm.eval.baselines --data "$DATA" \
  --splits val_id val_ood_forces val_ood_objects val_ood_config val_ood_tilt shortcut_reversed \
  --out "$DATA/baselines"

echo "=== Dataset generation complete: $DATA ==="
