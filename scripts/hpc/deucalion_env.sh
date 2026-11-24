#!/usr/bin/env bash
# Deucalion (EuroHPC) environment configuration for project EHPC-DEV-2026D11-444.
# Usage: source scripts/hpc/deucalion_env.sh

export PROJECT_DIR="${PROJECT_DIR:-/projects/EEHPC-DEV-2026D11-444}"
export SLURM_ACCOUNT="${SLURM_ACCOUNT:-eehpc-dev-2026d11-444g}"
export SLURM_ACCOUNT_GPU="${SLURM_ACCOUNT_GPU:-$SLURM_ACCOUNT}"
export GPU_PARTITION="${GPU_PARTITION:-dev-a100-80}"      # dev-a100-80 / dev-a100-40 / normal-a100-80 / normal-a100-40

export REPO_DIR="${REPO_DIR:-$HOME/adl4cv-worlmodels}"
export WM="${WM:-$PROJECT_DIR/$USER/physwm}"
export HF_HOME="${HF_HOME:-$WM/hf}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$WM/cache/pip}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$WM/cache/xdg}"
export TMPDIR="${TMPDIR:-$WM/tmp}"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$TMPDIR" "$XDG_CACHE_HOME/torch/kernels" 2>/dev/null || true

if command -v module >/dev/null 2>&1; then
  module load Python/3.11.5-GCCcore-13.2.0 2>/dev/null || true
  module load CUDA/12.4.0 2>/dev/null || true
fi

if [ -f "$WM/venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$WM/venv/bin/activate"
fi
