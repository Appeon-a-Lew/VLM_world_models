#!/usr/bin/env bash
#SBATCH --job-name=physwm-arm
#SBATCH --account=eehpc-dev-2026d11-444g
#SBATCH --partition=dev-a100-80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/arm_%x_%j.out
#
# Single-GPU A100 training + OOD & counterfactual evaluation for any PhysWM v2 arm.
#
# Quick single-GPU debug smoke (dev-a100-40, ~10 min):
#   DEBUG=1 ARM=rollout TRACK=action sbatch --time=00:40:00 scripts/hpc/run_arm_deucalion.slurm
#
# Full production run (normal-a100-40 or normal-a100-80):
#   ARM=causal TRACK=action SEED=0 sbatch -p normal-a100-40 --time=08:00:00 scripts/hpc/run_arm_deucalion.slurm
#
# Arms: direct | rollout | causal | idm | pcb | grpo
# Tracks: action (t=0 + action text) | multiframe (t=0,0.1,0.2 visual only, --no-action)
set -euo pipefail

source "${REPO_DIR:-$HOME/adl4cv-worlmodels}/scripts/hpc/deucalion_env.sh"
cd "$REPO_DIR"
mkdir -p logs

ARM="${ARM:-rollout}"
TRACK="${TRACK:-action}"
SEED="${SEED:-0}"
DEBUG="${DEBUG:-0}"
USE_PE="${USE_PE:-0}"
CONFIG="${CONFIG:-configs/sft_qwen3vl2b.yaml}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-VL-2B-Instruct}"
RUN_PREFIX="${RUN_PREFIX:-}"
EVAL_REAL="${EVAL_REAL:-0}"
REAL_BS="${REAL_BS:-24}"
PE_SUFFIX=""
PE_ARGS=(--no-pe)
if [ "$USE_PE" = "1" ]; then
  PE_SUFFIX="_pe"
  PE_ARGS=()
fi
if [ "$DEBUG" = "1" ]; then
  DATA="${DATA:-$WM/data_v2_debug}"
  RUNS_ROOT="$WM/runs_v2_debug"
  OUT="${OUT:-$RUNS_ROOT/${RUN_PREFIX}${TRACK}_${ARM}${PE_SUFFIX}_s${SEED}}"
else
  DATA="${DATA:-$WM/data_v2}"
  RUNS_ROOT="$WM/runs_v2"
  OUT="${OUT:-$RUNS_ROOT/${RUN_PREFIX}${TRACK}_${ARM}${PE_SUFFIX}_s${SEED}}"
fi

if [ "$TRACK" = "multiframe" ]; then
  FRAME_ARGS=(--frames 0,1,2 --no-action)
else
  FRAME_ARGS=(--frames 0)
fi

if [ "$DEBUG" = "1" ]; then
  SFT_LIMIT=(--limit 200 --max-steps 40)
  EVAL_LIMIT=(--limit 25)
  GRPO_STEPS="${GRPO_STEPS:-8}"
  GRPO_G="${GRPO_G:-6}"
else
  SFT_LIMIT=()
  EVAL_LIMIT=()
  GRPO_STEPS="${GRPO_STEPS:-150}"
  GRPO_G="${GRPO_G:-6}"
fi

EVAL_SPLITS=(val_id val_ood_forces val_ood_objects val_ood_config val_ood_tilt)

echo "=== Running ARM=$ARM TRACK=$TRACK SEED=$SEED DEBUG=$DEBUG -> $OUT ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

case "$ARM" in
  zeroshot)
    mkdir -p "$OUT"
    STYLE=direct
    ;;

  direct)
    python -m physwm.vlm.sft --config "$CONFIG" --model "$MODEL_ID" --data "$DATA" \
      --train-split train --tasks A,B --style direct "${PE_ARGS[@]}" --seed "$SEED" \
      "${FRAME_ARGS[@]}" "${SFT_LIMIT[@]}" --out "$OUT"
    STYLE=direct
    ;;

  rollout)
    python -m physwm.vlm.sft --config "$CONFIG" --model "$MODEL_ID" --data "$DATA" \
      --train-split train --tasks A,B --style rollout "${PE_ARGS[@]}" --seed "$SEED" \
      "${FRAME_ARGS[@]}" "${SFT_LIMIT[@]}" --out "$OUT"
    STYLE=rollout
    ;;

  causal)
    # Matched counterfactual families (matched episode budget):
    # action track adds paired CF task; multiframe track uses pure visual A,B across matched families
    CF_TASKS="A,B,CF"
    if [ "$TRACK" = "multiframe" ]; then
      CF_TASKS="A,B"
    fi
    python -m physwm.vlm.sft --config "$CONFIG" --model "$MODEL_ID" --data "$DATA/cf" \
      --train-split train --tasks "$CF_TASKS" --style rollout "${PE_ARGS[@]}" --seed "$SEED" \
      "${FRAME_ARGS[@]}" "${SFT_LIMIT[@]}" --out "$OUT"
    STYLE=rollout
    ;;

  causal_mixed)
    # Matched 10k episode budget: 8k counterfactual families + 2k drop episodes (full scenario coverage)
    CF_TASKS="A,B,CF"
    if [ "$TRACK" = "multiframe" ]; then
      CF_TASKS="A,B"
    fi
    python -m physwm.vlm.sft --config "$CONFIG" --model "$MODEL_ID" --data "$DATA/cf_mixed" \
      --train-split train --tasks "$CF_TASKS" --style rollout "${PE_ARGS[@]}" --seed "$SEED" \
      "${FRAME_ARGS[@]}" "${SFT_LIMIT[@]}" --out "$OUT"
    STYLE=rollout
    ;;

  cf_grpo_mixed)
    # Counterfactual GRPO on full-coverage matched dataset (CF families + drop)
    INIT_LORA="${INIT_LORA:-$RUNS_ROOT/${TRACK}_causal_mixed_s${SEED}/adapter}"
    python -m physwm.vlm.grpo --config configs/sft_qwen3vl2b.yaml --data "$DATA/cf_mixed" \
      --train-split train --init-lora "$INIT_LORA" --kl-ref "${KL_REF:-base}" \
      --cf-mode --group-size "$GRPO_G" --style rollout --max-steps "$GRPO_STEPS" --seed "$SEED" \
      "${FRAME_ARGS[@]}" --out "$OUT"
    STYLE=rollout
    ;;

  pcb)
    # Stage 1: standalone Physics Context Builder (Task C)
    PCB_CTX_OUT="${OUT}_ctx_builder"
    python -m physwm.vlm.sft --config configs/sft_qwen3vl2b.yaml --data "$DATA" \
      --train-split train --tasks C --style rollout --no-pe --seed "$SEED" \
      "${FRAME_ARGS[@]}" "${SFT_LIMIT[@]}" --out "$PCB_CTX_OUT"
    # Stage 2: reasoner trained with physical context in prompt
    python -m physwm.vlm.sft --config configs/sft_qwen3vl2b.yaml --data "$DATA" \
      --train-split train --tasks A,B --style rollout --oracle-context --no-pe --seed "$SEED" \
      "${FRAME_ARGS[@]}" "${SFT_LIMIT[@]}" --out "$OUT"
    # Infer predicted contexts on all eval splits
    python -m physwm.vlm.infer --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
      --tasks C --lora "$PCB_CTX_OUT/adapter" --style rollout --no-pe \
      "${FRAME_ARGS[@]}" "${EVAL_LIMIT[@]}" --out "$OUT/pred_ctx.jsonl"
    python -m physwm.vlm.infer --data "$DATA/cf" --splits val \
      --tasks C --lora "$PCB_CTX_OUT/adapter" --style rollout --no-pe \
      "${FRAME_ARGS[@]}" --out "$OUT/pred_ctx_cf.jsonl"
    STYLE=rollout
    ;;

  idm)
    # Train standalone continuous IDM verifier and rerank K=8 samples from rollout arm
    ROLLOUT_LORA="${ROLLOUT_LORA:-$RUNS_ROOT/${TRACK}_rollout_s${SEED}/adapter}"
    python -m physwm.vlm.idm train --config configs/sft_qwen3vl2b.yaml --data "$DATA" \
      --train-split train --seed "$SEED" "${SFT_LIMIT[@]}" --out "$OUT/verifier"
    python -m physwm.vlm.infer --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
      --tasks B --lora "$ROLLOUT_LORA" --style rollout --no-pe \
      --num-samples 8 --temperature 0.7 "${FRAME_ARGS[@]}" "${EVAL_LIMIT[@]}" \
      --out "$OUT/cand_ood.jsonl"
    python -m physwm.vlm.idm rerank --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
      --candidates "$OUT/cand_ood.jsonl" --lora "$OUT/verifier/adapter" --out "$OUT/pred_ood.jsonl"
    python -m physwm.vlm.infer --data "$DATA/cf" --splits val \
      --tasks B --lora "$ROLLOUT_LORA" --style rollout --no-pe \
      --num-samples 8 --temperature 0.7 "${FRAME_ARGS[@]}" \
      --out "$OUT/cand_cf.jsonl"
    python -m physwm.vlm.idm rerank --data "$DATA/cf" --splits val \
      --candidates "$OUT/cand_cf.jsonl" --lora "$OUT/verifier/adapter" --out "$OUT/pred_cf.jsonl"
    STYLE=rollout
    ;;

  grpo)
    INIT_LORA="${INIT_LORA:-$RUNS_ROOT/${TRACK}_rollout_s${SEED}/adapter}"
    python -m physwm.vlm.grpo --config configs/sft_qwen3vl2b.yaml --data "$DATA" \
      --train-split train --init-lora "$INIT_LORA" --kl-ref "${KL_REF:-base}" \
      --group-size "$GRPO_G" --style rollout --max-steps "$GRPO_STEPS" --seed "$SEED" \
      "${FRAME_ARGS[@]}" --out "$OUT"
    STYLE=rollout
    ;;

  cf_grpo)
    # Novel Counterfactual GRPO: paired causal effect + visual/camera invariance rewards
    INIT_LORA="${INIT_LORA:-$RUNS_ROOT/${TRACK}_causal_s${SEED}/adapter}"
    python -m physwm.vlm.grpo --config configs/sft_qwen3vl2b.yaml --data "$DATA/cf" \
      --train-split train --init-lora "$INIT_LORA" --kl-ref "${KL_REF:-base}" \
      --cf-mode --group-size "$GRPO_G" --style rollout --max-steps "$GRPO_STEPS" --seed "$SEED" \
      "${FRAME_ARGS[@]}" --out "$OUT"
    STYLE=rollout
    ;;

  *)
    echo "Unknown ARM=$ARM" >&2; exit 2
    ;;
esac

if [ "$ARM" != "idm" ]; then
  EXTRA_EVAL=()
  EXTRA_CF=()
  LORA_ARGS=(--lora "$OUT/adapter")
  if [ "$ARM" = "zeroshot" ]; then
    LORA_ARGS=()
  elif [ "$ARM" = "pcb" ]; then
    EXTRA_EVAL=(--context-file "$OUT/pred_ctx.jsonl")
    EXTRA_CF=(--context-file "$OUT/pred_ctx_cf.jsonl")
  fi
  EVAL_BS="${EVAL_BS:-48}"
  python -m physwm.vlm.infer --model "$MODEL_ID" --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
    --tasks A B "${LORA_ARGS[@]}" --style "$STYLE" "${PE_ARGS[@]}" --batch-size "$EVAL_BS" \
    "${FRAME_ARGS[@]}" "${EXTRA_EVAL[@]}" "${EVAL_LIMIT[@]}" --out "$OUT/pred_ood.jsonl"
  python -m physwm.vlm.infer --model "$MODEL_ID" --data "$DATA/cf" --splits val \
    --tasks B "${LORA_ARGS[@]}" --style "$STYLE" "${PE_ARGS[@]}" --batch-size "$EVAL_BS" \
    "${FRAME_ARGS[@]}" "${EXTRA_CF[@]}" --out "$OUT/pred_cf.jsonl"
fi

if [ "$DEBUG" != "1" ]; then
  python -m physwm.eval.report --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
    --pred "${ARM}=$OUT/pred_ood.jsonl" --out "$OUT/report"
fi
python -m physwm.eval.counterfactual --data "$DATA/cf" --splits val \
  --pred "${ARM}=$OUT/pred_cf.jsonl" --static --out "$OUT/cf_report"

if [ "$EVAL_REAL" = "1" ] && [ "$DEBUG" != "1" ]; then
  RUN_NAME="$(basename "$OUT")"
  mkdir -p "$RUNS_ROOT/physion_eval" "$RUNS_ROOT/physbench_eval"
  python -m physwm.eval.real_video --benchmark physion \
    --manifest "$WM/real_videos/physion/manifest.jsonl" \
    --model "$MODEL_ID" "${LORA_ARGS[@]}" --batch-size "$REAL_BS" \
    --out "$RUNS_ROOT/physion_eval/${RUN_NAME}.json"
  python -m physwm.eval.real_video --benchmark physbench \
    --manifest "$WM/real_videos/physbench/manifest_real.jsonl" \
    --model "$MODEL_ID" "${LORA_ARGS[@]}" --batch-size "$REAL_BS" \
    --out "$RUNS_ROOT/physbench_eval/${RUN_NAME}.json"
fi

echo "=== Completed ARM=$ARM TRACK=$TRACK SEED=$SEED ==="
