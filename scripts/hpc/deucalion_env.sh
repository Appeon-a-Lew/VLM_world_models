#!/usr/bin/env bash
# Deucalion (EuroHPC) environment configuration — edit PROJECT_BASE once.
# Usage: source scripts/hpc/deucalion_env.sh

export PROJECT_BASE="${PROJECT_BASE:-F202500000HPCVLAB}"   # <-- replace with your Deucalion project ID (without -g/-x suffix)
export SLURM_ACCOUNT_GPU="${SLURM_ACCOUNT_GPU:-${PROJECT_BASE}g}"
export SLURM_ACCOUNT_CPU="${SLURM_ACCOUNT_CPU:-${PROJECT_BASE}x}"
export GPU_PARTITION="${GPU_PARTITION:-dev-a100-40}"      # use normal-a100-40 or normal-a100-80 for full runs
export CPU_PARTITION="${CPU_PARTITION:-normal-x86}"

export REPO_DIR="${REPO_DIR:-$HOME/adl4cv-worlmodels}"
export WM="${WM:-/projects/${PROJECT_BASE}/$USER/physwm}"
export HF_HOME="${HF_HOME:-$WM/hf}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$WM/cache/pip}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$WM/cache/xdg}"
export MUJOCO_GL=egl
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

# Optional: load system modules if available on Deucalion
if command -v module >/dev/null 2>&1; then
  module load Python/3.11.5-GCCcore-13.2.0 2>/dev/null || module load Python 2>/dev/null || true
  module load CUDA/12.4.0 2>/dev/null || module load CUDA 2>/dev/null || true
fi

if [ -f "$WM/venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$WM/venv/bin/activate"
fi
