#!/usr/bin/env bash
# Launch the controlled, leak-free PhysWM v3 sweep on Deucalion A100-80GB.
# Usage (on Deucalion login node):
#   bash scripts/hpc/launch_v3_sweep.sh [SEED] [PARTITION] [DEP_JOB_ID]
set -euo pipefail

SEED="${1:-0}"
PART_FAST="${2:-dev-a100-40,dev-a100-80,normal-a100-40,normal-a100-80}"
DEP="${3:-}"
PART_LONG="normal-a100-40,normal-a100-80"
ACC="eehpc-dev-2026d11-444g"
REPO="${REPO_DIR:-$HOME/adl4cv-worlmodels}"
cd "$REPO"
mkdir -p logs

DEP_ARGS=()
if [ -n "$DEP" ]; then
  DEP_ARGS=(--dependency="afterok:${DEP}")
fi

submit_fast() {
  local name="$1"; shift
  sbatch --parsable --job-name="$name" --account="$ACC" --partition="$PART_FAST" \
    --nodes=1 --ntasks=1 --cpus-per-task=16 --gpus=1 --time=03:55:00 \
    --output="logs/${name}_%j.out" "$@"
}

submit_long() {
  local name="$1"; shift
  sbatch --parsable --job-name="$name" --account="$ACC" --partition="$PART_LONG" \
    --nodes=1 --ntasks=1 --cpus-per-task=16 --gpus=1 --time=08:00:00 \
    --output="logs/${name}_%j.out" "$@"
}

# --- Multi-Frame Track (primary: Direct style, matched steps=2500, zero leakage) ---
J_MF_NAR=$(submit_fast "v3-mf-nar-s${SEED}" "${DEP_ARGS[@]}" --export=ALL,ARM=iid_narrow,TRACK=multiframe,STYLE=direct,SEED="$SEED" scripts/hpc/run_arm_v3.slurm)
J_MF_IID=$(submit_fast "v3-mf-iid-s${SEED}" "${DEP_ARGS[@]}" --export=ALL,ARM=iid_matched,TRACK=multiframe,STYLE=direct,SEED="$SEED" scripts/hpc/run_arm_v3.slurm)
J_MF_CF=$(submit_fast  "v3-mf-cf-s${SEED}"  "${DEP_ARGS[@]}" --export=ALL,ARM=causal_mixed,TRACK=multiframe,STYLE=direct,SEED="$SEED" scripts/hpc/run_arm_v3.slurm)
J_MF_IID_PE=$(submit_fast "v3-mf-iid-pe-s${SEED}" "${DEP_ARGS[@]}" --export=ALL,ARM=iid_matched,TRACK=multiframe,STYLE=direct,USE_PE=1,SEED="$SEED",EVAL_REAL=0 scripts/hpc/run_arm_v3.slurm)
J_MF_CF_PE=$(submit_fast  "v3-mf-cf-pe-s${SEED}"  "${DEP_ARGS[@]}" --export=ALL,ARM=causal_mixed,TRACK=multiframe,STYLE=direct,USE_PE=1,SEED="$SEED",EVAL_REAL=0 scripts/hpc/run_arm_v3.slurm)

# --- Action-Text Track (same Direct style, matched steps=2500, zero leakage) ---
J_ACT_IID=$(submit_fast "v3-act-iid-s${SEED}" "${DEP_ARGS[@]}" --export=ALL,ARM=iid_matched,TRACK=action,STYLE=direct,SEED="$SEED" scripts/hpc/run_arm_v3.slurm)
J_ACT_CF=$(submit_fast  "v3-act-cf-s${SEED}"  "${DEP_ARGS[@]}" --export=ALL,ARM=causal_mixed,TRACK=action,STYLE=direct,SEED="$SEED" scripts/hpc/run_arm_v3.slurm)
J_ACT_PCB=$(submit_long "v3-act-pcb-s${SEED}" "${DEP_ARGS[@]}" --export=ALL,ARM=pcb,TRACK=action,STYLE=direct,SEED="$SEED",EVAL_REAL=0 scripts/hpc/run_arm_v3.slurm)
J_ACT_IDM=$(submit_long "v3-act-idm-s${SEED}" --dependency="afterok:${J_ACT_IID}" --export=ALL,ARM=idm,TRACK=action,STYLE=direct,SEED="$SEED",EVAL_REAL=0 scripts/hpc/run_arm_v3.slurm)
# Style ablation (Rollout on exact same iid_matched data)
J_ACT_ROL=$(submit_fast "v3-act-rol-s${SEED}" "${DEP_ARGS[@]}" --export=ALL,ARM=iid_matched,TRACK=action,STYLE=rollout,SEED="$SEED",EVAL_REAL=0 scripts/hpc/run_arm_v3.slurm)

echo "PhysWM v3 sweep submitted (SEED=$SEED, fast=$PART_FAST, long=$PART_LONG):"
echo "  MF:  narrow=$J_MF_NAR iid_matched=$J_MF_IID causal_mixed=$J_MF_CF iid_pe=$J_MF_IID_PE cf_pe=$J_MF_CF_PE"
echo "  ACT: iid_matched=$J_ACT_IID causal_mixed=$J_ACT_CF pcb=$J_ACT_PCB idm=$J_ACT_IDM rollout=$J_ACT_ROL"
squeue -u "$USER"
