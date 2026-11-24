#!/usr/bin/env bash
# Launch the full PhysWM v2 production sweep on Deucalion A100-80GB.
# Usage (on Deucalion login node):
#   bash scripts/hpc/launch_v2_sweep.sh [SEED] [PARTITION] [TRACK_FILTER]
#   TRACK_FILTER: action | multiframe | all (default: all)
set -euo pipefail

SEED="${1:-0}"
PART="${2:-normal-a100-80}"
FILTER="${3:-all}"
ACC="eehpc-dev-2026d11-444g"
REPO="${REPO_DIR:-$HOME/adl4cv-worlmodels}"
cd "$REPO"
mkdir -p logs

submit() {
  local name="$1"; shift
  sbatch --parsable --job-name="$name" --account="$ACC" --partition="$PART" \
    --nodes=1 --ntasks=1 --cpus-per-task=16 --gpus=1 --time=08:00:00 \
    --output="logs/${name}_%j.out" "$@"
}

if [ "$FILTER" = "action" ] || [ "$FILTER" = "all" ]; then
  J_ZS=$(submit   "v2-act-zs-s${SEED}"     --export=ALL,ARM=zeroshot,TRACK=action,SEED="$SEED",DEBUG=0 scripts/hpc/run_arm_deucalion.slurm)
  J_DIR=$(submit  "v2-act-dir-s${SEED}"    --export=ALL,ARM=direct,TRACK=action,SEED="$SEED",DEBUG=0   scripts/hpc/run_arm_deucalion.slurm)
  J_ROL=$(submit  "v2-act-rol-s${SEED}"    --export=ALL,ARM=rollout,TRACK=action,SEED="$SEED",DEBUG=0  scripts/hpc/run_arm_deucalion.slurm)
  J_CF=$(submit   "v2-act-cf-s${SEED}"     --export=ALL,ARM=causal,TRACK=action,SEED="$SEED",DEBUG=0   scripts/hpc/run_arm_deucalion.slurm)
  J_PCB=$(submit  "v2-act-pcb-s${SEED}"    --export=ALL,ARM=pcb,TRACK=action,SEED="$SEED",DEBUG=0      scripts/hpc/run_arm_deucalion.slurm)
  J_IDM=$(submit  "v2-act-idm-s${SEED}"    --dependency="afterok:${J_ROL}" --export=ALL,ARM=idm,TRACK=action,SEED="$SEED",DEBUG=0     scripts/hpc/run_arm_deucalion.slurm)
  J_GRPO=$(submit "v2-act-grpo-s${SEED}"   --dependency="afterok:${J_ROL}" --export=ALL,ARM=grpo,TRACK=action,SEED="$SEED",DEBUG=0    scripts/hpc/run_arm_deucalion.slurm)
  J_CFGR=$(submit "v2-act-cfgrpo-s${SEED}" --dependency="afterok:${J_CF}"  --export=ALL,ARM=cf_grpo,TRACK=action,SEED="$SEED",DEBUG=0 scripts/hpc/run_arm_deucalion.slurm)
  echo "Action track (SEED=$SEED, $PART): zs=$J_ZS direct=$J_DIR rollout=$J_ROL causal=$J_CF pcb=$J_PCB idm=$J_IDM grpo=$J_GRPO cf_grpo=$J_CFGR"
fi

if [ "$FILTER" = "multiframe" ] || [ "$FILTER" = "all" ]; then
  J_MF_DIR=$(submit  "v2-mf-dir-s${SEED}"    --export=ALL,ARM=direct,TRACK=multiframe,SEED="$SEED",DEBUG=0  scripts/hpc/run_arm_deucalion.slurm)
  J_MF_ROL=$(submit  "v2-mf-rol-s${SEED}"    --export=ALL,ARM=rollout,TRACK=multiframe,SEED="$SEED",DEBUG=0 scripts/hpc/run_arm_deucalion.slurm)
  J_MF_CF=$(submit   "v2-mf-cf-s${SEED}"     --export=ALL,ARM=causal,TRACK=multiframe,SEED="$SEED",DEBUG=0  scripts/hpc/run_arm_deucalion.slurm)
  J_MF_GRPO=$(submit "v2-mf-grpo-s${SEED}"   --dependency="afterok:${J_MF_ROL}" --export=ALL,ARM=grpo,TRACK=multiframe,SEED="$SEED",DEBUG=0    scripts/hpc/run_arm_deucalion.slurm)
  J_MF_CFGR=$(submit "v2-mf-cfgrpo-s${SEED}" --dependency="afterok:${J_MF_CF}"  --export=ALL,ARM=cf_grpo,TRACK=multiframe,SEED="$SEED",DEBUG=0 scripts/hpc/run_arm_deucalion.slurm)
  echo "Multiframe track (SEED=$SEED, $PART): direct=$J_MF_DIR rollout=$J_MF_ROL causal=$J_MF_CF grpo=$J_MF_GRPO cf_grpo=$J_MF_CFGR"
fi

squeue -u "$USER"
