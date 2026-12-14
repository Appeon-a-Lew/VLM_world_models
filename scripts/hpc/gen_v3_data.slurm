#!/usr/bin/env bash
#SBATCH --job-name=physwm-gen-v3
#SBATCH --account=eehpc-dev-2026d11-444g
#SBATCH --partition=normal-a100-80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=03:30:00
#SBATCH --output=logs/gen_v3_%j.out
#
# Generate the leak-free, range-matched PhysWM v3 MuJoCo benchmark on Deucalion.
# Guarantees:
#   - ALL training sets (train, train_iid_matched, cf/train, cf_mixed/train) stay strictly
#     inside speed [0.25, 2.00] m/s.
#   - val_ood_forces tests [0.08, 0.20] and [2.40, 3.20] m/s (ZERO overlap with training).
#   - train_iid_matched matches the EXACT marginal speed/elevation/scenario distribution of cf_mixed.
#   - Automated leakage + seed-overlap audit runs at the end and fails on any violation.
set -euo pipefail

source "${REPO_DIR:-$HOME/adl4cv-worlmodels}/scripts/hpc/deucalion_env.sh"
cd "$REPO_DIR"
mkdir -p logs

DATA="${DATA:-$WM/data_v3}"
WORKERS="${WORKERS:-16}"
DEBUG="${DEBUG:-0}"

if [ "$DEBUG" = "1" ]; then
  DATA="${DATA}_debug"
  N_TRAIN=300; N_CF_TRAIN=40; N_DROPS=60; N_VAL=60; N_CF_VAL=20; N_SHORTCUT=200
else
  N_TRAIN=10000; N_CF_TRAIN=1334; N_DROPS=2000; N_VAL=500; N_CF_VAL=100; N_SHORTCUT=4000
fi
mkdir -p "$DATA"

echo "=== Pre-flight MuJoCo + v3 unit tests ==="
pytest -q tests/test_sim.py tests/test_counterfactual.py tests/test_v3_honest.py

echo "=== Generating PhysWM v3 dataset (DEBUG=$DEBUG, workers=$WORKERS) -> $DATA ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 1. Narrow standard train ([0.50, 1.00] m/s), DECISIVE IID-Matched control ([0.25, 2.00] m/s), and ID val
python -m physwm.sim.generate --config configs/sim_v3_train.yaml             --split train             --seed-start 0       --n "$N_TRAIN" --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v3_train_iid_matched.yaml --split train_iid_matched --seed-start 500000  --n "$N_TRAIN" --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v3_train.yaml             --split val_id            --seed-start 1000000 --n "$N_VAL"   --out "$DATA" --workers "$WORKERS"

# 2. Disjoint OOD evaluation splits (true OOD forces, unseen shapes, unseen config/cam, high-contact torque)
python -m physwm.sim.generate --config configs/sim_v3_ood_forces.yaml  --split val_ood_forces  --seed-start 2000000 --n "$N_VAL" --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v3_ood_objects.yaml --split val_ood_objects --seed-start 3000000 --n "$N_VAL" --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v3_ood_config.yaml  --split val_ood_config  --seed-start 4000000 --n "$N_VAL" --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v3_ood_torque.yaml  --split val_ood_torque  --seed-start 5000000 --n "$N_VAL" --out "$DATA" --workers "$WORKERS"

# 3. Matched counterfactual families (base [0.50, 1.00] -> half [0.25, 0.50], double [1.00, 2.00]) + drops -> cf_mixed
python -m physwm.sim.counterfactual --config configs/sim_v3_cf_base.yaml --split train --seed-start 9901001 --n "$N_CF_TRAIN" --out "$DATA/cf" --workers "$WORKERS"
python -m physwm.sim.counterfactual --config configs/sim_v3_cf_base.yaml --split val   --seed-start 9901000 --n "$N_CF_VAL"   --out "$DATA/cf" --workers "$WORKERS"
python -m physwm.sim.generate       --config configs/sim_v3_drops.yaml   --split train --seed-start 8000000 --n "$N_DROPS"    --out "$DATA/drops" --workers "$WORKERS"

python -m physwm.sim.build_mixed build \
  --cf-root "$DATA/cf" --cf-split train --n-families "$N_CF_TRAIN" \
  --drop-root "$DATA/drops" --drop-split train --n-drops "$N_DROPS" \
  --out "$DATA/cf_mixed" --out-split train --min-speed 0.249 --max-speed 2.001

# 4. Identifiable shortcut benchmarks (both geometric-stability AND 2-object collision-mass, with matched _id AND _reversed)
python -m physwm.sim.generate --config configs/sim_v3_shortcut_geom_train.yaml    --split shortcut_geom_train    --seed-start 6000000 --n "$N_SHORTCUT" --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v3_shortcut_geom_id.yaml       --split shortcut_geom_id       --seed-start 6500000 --n "$N_VAL"      --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v3_shortcut_geom_reversed.yaml --split shortcut_geom_reversed --seed-start 7000000 --n "$N_VAL"      --out "$DATA" --workers "$WORKERS"

python -m physwm.sim.generate --config configs/sim_v3_shortcut_mass_train.yaml    --split shortcut_mass_train    --seed-start 6200000 --n "$N_SHORTCUT" --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v3_shortcut_mass_id.yaml       --split shortcut_mass_id       --seed-start 6700000 --n "$N_VAL"      --out "$DATA" --workers "$WORKERS"
python -m physwm.sim.generate --config configs/sim_v3_shortcut_mass_reversed.yaml --split shortcut_mass_reversed --seed-start 7200000 --n "$N_VAL"      --out "$DATA" --workers "$WORKERS"

# 5. Classical kinematics baselines (static, const_velocity, const_velocity_02, const_accel_02)
python -m physwm.eval.baselines --data "$DATA" \
  --splits val_id val_ood_forces val_ood_objects val_ood_config val_ood_torque \
           shortcut_geom_id shortcut_geom_reversed shortcut_mass_id shortcut_mass_reversed \
  --out "$DATA/baselines"

python -m physwm.eval.report --data "$DATA" \
  --splits val_id val_ood_forces val_ood_objects val_ood_config val_ood_torque \
  --pred static="$DATA/baselines/static.jsonl" \
         const_vel_01="$DATA/baselines/const_velocity.jsonl" \
         const_vel_02="$DATA/baselines/const_velocity_02.jsonl" \
         const_acc_02="$DATA/baselines/const_accel_02.jsonl" \
  --out "$DATA/baselines/report"

# 6. Automated zero-leakage & marginal-parity audit (exits non-zero if any violation!)
python -m physwm.sim.build_mixed audit --data "$DATA" --out "$DATA/audit_v3.json"

echo "=== PhysWM v3 dataset generation + audit PASSED: $DATA ==="
