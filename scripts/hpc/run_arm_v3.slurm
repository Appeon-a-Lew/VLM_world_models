#!/usr/bin/env bash
#SBATCH --job-name=physwm-v3-arm
#SBATCH --account=eehpc-dev-2026d11-444g
#SBATCH --partition=normal-a100-80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --output=logs/v3_%x_%j.out
#
# Controlled, leak-free PhysWM v3 training + evaluation arm on Deucalion.
# Key methodological guarantees over v2:
#   1. Zero force-range leakage ($WM/data_v3: train <= 2.0 m/s, OOD forces < 0.20 / > 2.40 m/s).
#   2. Matched optimizer steps (--max-steps 2500) pinned across ALL SFT arms.
#   3. Unified --style direct across IID-Narrow, IID-Matched, Causal-Mixed, PCB, IDM, CF-GRPO
#      (with Rollout evaluated separately as an unconfounded representation ablation).
#   4. --family-batch groups matched counterfactual families into the same mini-batch.
#   5. IDM automatically evaluates Mean-of-8 and Median-of-8 controls on the exact same K=8 pool.
#   6. Real-video eval records Physion AUROC/bal_acc alongside accuracy.
set -euo pipefail

source "${REPO_DIR:-$HOME/adl4cv-worlmodels}/scripts/hpc/deucalion_env.sh"
cd "$REPO_DIR"
mkdir -p logs

ARM="${ARM:-iid_matched}"
TRACK="${TRACK:-multiframe}"
STYLE="${STYLE:-direct}"
SEED="${SEED:-0}"
DEBUG="${DEBUG:-0}"
USE_PE="${USE_PE:-0}"
CONFIG="${CONFIG:-configs/sft_qwen3vl2b.yaml}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-VL-2B-Instruct}"
EVAL_REAL="${EVAL_REAL:-1}"
EVAL_BS="${EVAL_BS:-48}"
REAL_BS="${REAL_BS:-24}"

PE_SUFFIX=""
PE_ARGS=(--no-pe)
if [ "$USE_PE" = "1" ]; then
  PE_SUFFIX="_pe"
  PE_ARGS=()
fi

if [ "$DEBUG" = "1" ]; then
  DATA="${DATA:-$WM/data_v3_debug}"
  RUNS_ROOT="$WM/runs_v3_debug"
  SFT_STEPS="${SFT_STEPS:-40}"
  SFT_LIMIT=(--limit 200 --max-steps "$SFT_STEPS")
  EVAL_LIMIT=(--limit 25)
  GRPO_STEPS="${GRPO_STEPS:-8}"
  GRPO_G="${GRPO_G:-6}"
else
  DATA="${DATA:-$WM/data_v3}"
  RUNS_ROOT="$WM/runs_v3"
  SFT_STEPS="${SFT_STEPS:-2500}"
  SFT_LIMIT=(--max-steps "$SFT_STEPS")
  EVAL_LIMIT=()
  GRPO_STEPS="${GRPO_STEPS:-150}"
  GRPO_G="${GRPO_G:-6}"
fi

OUT="${OUT:-$RUNS_ROOT/${TRACK}_${ARM}_${STYLE}${PE_SUFFIX}_s${SEED}}"

if [ "$TRACK" = "multiframe" ]; then
  FRAME_ARGS=(--frames 0,1,2 --no-action)
else
  FRAME_ARGS=(--frames 0)
fi

EVAL_SPLITS=(val_id val_ood_forces val_ood_objects val_ood_config val_ood_torque)

echo "=== PhysWM v3: ARM=$ARM TRACK=$TRACK STYLE=$STYLE PE=$USE_PE SEED=$SEED STEPS=$SFT_STEPS -> $OUT ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

case "$ARM" in
  zeroshot)
    mkdir -p "$OUT"
    ;;

  iid_narrow)
    # Standard narrow-speed baseline ([0.50, 1.00] m/s)
    python -m physwm.vlm.sft --config "$CONFIG" --model "$MODEL_ID" --data "$DATA" \
      --train-split train --tasks A,B --style "$STYLE" "${PE_ARGS[@]}" --seed "$SEED" \
      "${FRAME_ARGS[@]}" "${SFT_LIMIT[@]}" --out "$OUT"
    ;;

  iid_matched)
    # DECISIVE CONTROL: 10k independent scenes matching exact cf_mixed marginal speed/elev/scenario
    python -m physwm.vlm.sft --config "$CONFIG" --model "$MODEL_ID" --data "$DATA" \
      --train-split train_iid_matched --tasks A,B --style "$STYLE" "${PE_ARGS[@]}" --seed "$SEED" \
      "${FRAME_ARGS[@]}" "${SFT_LIMIT[@]}" --out "$OUT"
    ;;

  causal_mixed)
    # Matched counterfactual families + drops (same 10k episodes, same marginals, same steps, family-batched)
    CF_TASKS="A,B,CF"
    if [ "$TRACK" = "multiframe" ]; then
      CF_TASKS="A,B"
    fi
    python -m physwm.vlm.sft --config "$CONFIG" --model "$MODEL_ID" --data "$DATA/cf_mixed" \
      --train-split train --tasks "$CF_TASKS" --style "$STYLE" --family-batch "${PE_ARGS[@]}" --seed "$SEED" \
      "${FRAME_ARGS[@]}" "${SFT_LIMIT[@]}" --out "$OUT"
    ;;

  pcb)
    # 2-stage modular PCB on matched marginals (plus oracle-context upper bound eval!)
    PCB_CTX_OUT="${OUT}_ctx_builder"
    python -m physwm.vlm.sft --config "$CONFIG" --model "$MODEL_ID" --data "$DATA" \
      --train-split train_iid_matched --tasks C --style "$STYLE" --no-pe --seed "$SEED" \
      "${FRAME_ARGS[@]}" "${SFT_LIMIT[@]}" --out "$PCB_CTX_OUT"
    python -m physwm.vlm.sft --config "$CONFIG" --model "$MODEL_ID" --data "$DATA" \
      --train-split train_iid_matched --tasks A,B --style "$STYLE" --oracle-context --no-pe --seed "$SEED" \
      "${FRAME_ARGS[@]}" "${SFT_LIMIT[@]}" --out "$OUT"
    python -m physwm.vlm.infer --model "$MODEL_ID" --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
      --tasks C --lora "$PCB_CTX_OUT/adapter" --style "$STYLE" --no-pe --batch-size "$EVAL_BS" \
      "${FRAME_ARGS[@]}" "${EVAL_LIMIT[@]}" --out "$OUT/pred_ctx.jsonl"
    python -m physwm.vlm.infer --model "$MODEL_ID" --data "$DATA/cf" --splits val \
      --tasks C --lora "$PCB_CTX_OUT/adapter" --style "$STYLE" --no-pe --batch-size "$EVAL_BS" \
      "${FRAME_ARGS[@]}" --out "$OUT/pred_ctx_cf.jsonl"
    ;;

  idm)
    # Standalone IDM verifier + Best-of-8 vs Mean-of-8 vs Median-of-8 on the EXACT same candidates
    mkdir -p "$OUT"
    printf '{"arm": "idm", "track": "%s", "style": "%s", "seed": %s}\n' "$TRACK" "$STYLE" "$SEED" > "$OUT/config.json"
    BASE_LORA="${BASE_LORA:-$RUNS_ROOT/${TRACK}_iid_matched_${STYLE}_s${SEED}/adapter}"
    python -m physwm.vlm.idm train --config "$CONFIG" --data "$DATA" \
      --train-split train_iid_matched --seed "$SEED" "${SFT_LIMIT[@]}" --out "$OUT/verifier"
    python -m physwm.vlm.infer --model "$MODEL_ID" --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
      --tasks B --lora "$BASE_LORA" --style "$STYLE" --no-pe --batch-size 16 \
      --num-samples 8 --temperature 0.7 "${FRAME_ARGS[@]}" "${EVAL_LIMIT[@]}" \
      --out "$OUT/cand_ood.jsonl"
    python -m physwm.vlm.idm rerank --model "$MODEL_ID" --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
      --candidates "$OUT/cand_ood.jsonl" --lora "$OUT/verifier/adapter" --out "$OUT/pred_ood.jsonl"
    python -m physwm.vlm.idm aggregate --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
      --candidates "$OUT/cand_ood.jsonl" --mode mean --out "$OUT/pred_ood_mean8.jsonl"
    python -m physwm.vlm.idm aggregate --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
      --candidates "$OUT/cand_ood.jsonl" --mode median --out "$OUT/pred_ood_median8.jsonl"
    python -m physwm.vlm.infer --model "$MODEL_ID" --data "$DATA/cf" --splits val \
      --tasks B --lora "$BASE_LORA" --style "$STYLE" --no-pe --batch-size 16 \
      --num-samples 8 --temperature 0.7 "${FRAME_ARGS[@]}" \
      --out "$OUT/cand_cf.jsonl"
    python -m physwm.vlm.idm rerank --model "$MODEL_ID" --data "$DATA/cf" --splits val \
      --candidates "$OUT/cand_cf.jsonl" --lora "$OUT/verifier/adapter" --out "$OUT/pred_cf.jsonl"
    python -m physwm.vlm.idm aggregate --data "$DATA/cf" --splits val \
      --candidates "$OUT/cand_cf.jsonl" --mode mean --out "$OUT/pred_cf_mean8.jsonl"
    ;;

  grpo)
    INIT_LORA="${INIT_LORA:-$RUNS_ROOT/${TRACK}_iid_matched_${STYLE}_s${SEED}/adapter}"
    python -m physwm.vlm.grpo --config "$CONFIG" --data "$DATA" \
      --train-split train_iid_matched --init-lora "$INIT_LORA" \
      --group-size "$GRPO_G" --style "$STYLE" \
      --max-steps "$GRPO_STEPS" --seed "$SEED" "${FRAME_ARGS[@]}" --out "$OUT"
    ;;

  cf_grpo)
    INIT_LORA="${INIT_LORA:-$RUNS_ROOT/${TRACK}_causal_mixed_${STYLE}_s${SEED}/adapter}"
    python -m physwm.vlm.grpo --config "$CONFIG" --data "$DATA/cf_mixed" \
      --train-split train --init-lora "$INIT_LORA" \
      --cf-mode --group-size "$GRPO_G" --style "$STYLE" \
      --max-steps "$GRPO_STEPS" --seed "$SEED" "${FRAME_ARGS[@]}" --out "$OUT"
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
  python -m physwm.vlm.infer --model "$MODEL_ID" --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
    --tasks A B "${LORA_ARGS[@]}" --style "$STYLE" "${PE_ARGS[@]}" --batch-size "$EVAL_BS" \
    "${FRAME_ARGS[@]}" "${EXTRA_EVAL[@]}" "${EVAL_LIMIT[@]}" --out "$OUT/pred_ood.jsonl"
  python -m physwm.vlm.infer --model "$MODEL_ID" --data "$DATA/cf" --splits val \
    --tasks B "${LORA_ARGS[@]}" --style "$STYLE" "${PE_ARGS[@]}" --batch-size "$EVAL_BS" \
    "${FRAME_ARGS[@]}" "${EXTRA_CF[@]}" --out "$OUT/pred_cf.jsonl"
  if [ "$ARM" = "pcb" ]; then
    # Oracle-context upper bound for PCB
    python -m physwm.vlm.infer --model "$MODEL_ID" --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
      --tasks B "${LORA_ARGS[@]}" --style "$STYLE" --oracle-context "${PE_ARGS[@]}" --batch-size "$EVAL_BS" \
      "${FRAME_ARGS[@]}" "${EVAL_LIMIT[@]}" --out "$OUT/pred_ood_oracle.jsonl"
  fi
fi

if [ "$DEBUG" != "1" ]; then
  if [ "$ARM" = "idm" ]; then
    python -m physwm.eval.report --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
      --pred "idm=$OUT/pred_ood.jsonl" "mean8=$OUT/pred_ood_mean8.jsonl" "median8=$OUT/pred_ood_median8.jsonl" \
      --out "$OUT/report"
    python -m physwm.eval.counterfactual --data "$DATA/cf" --splits val \
      --pred "idm=$OUT/pred_cf.jsonl" "mean8=$OUT/pred_cf_mean8.jsonl" --static --out "$OUT/cf_report"
  else
    EXTRA_REP=()
    if [ "$ARM" = "pcb" ] && [ -f "$OUT/pred_ood_oracle.jsonl" ]; then
      EXTRA_REP=("pcb_oracle=$OUT/pred_ood_oracle.jsonl")
    fi
    python -m physwm.eval.report --data "$DATA" --splits "${EVAL_SPLITS[@]}" \
      --pred "${ARM}=$OUT/pred_ood.jsonl" "${EXTRA_REP[@]}" --out "$OUT/report"
    python -m physwm.eval.counterfactual --data "$DATA/cf" --splits val \
      --pred "${ARM}=$OUT/pred_cf.jsonl" --static --out "$OUT/cf_report"
  fi
fi

if [ "$EVAL_REAL" = "1" ] && [ "$DEBUG" != "1" ] && [ "$ARM" != "idm" ]; then
  RUN_NAME="$(basename "$OUT")"
  mkdir -p "$RUNS_ROOT/physion_eval" "$RUNS_ROOT/physbench_eval"
  if [ -f "$WM/real_videos/physion/manifest.jsonl" ]; then
    python -m physwm.eval.real_video --benchmark physion \
      --manifest "$WM/real_videos/physion/manifest.jsonl" \
      --model "$MODEL_ID" "${LORA_ARGS[@]}" --batch-size "$REAL_BS" \
      --out "$RUNS_ROOT/physion_eval/${RUN_NAME}.json"
  fi
  if [ -f "$WM/real_videos/physbench/manifest_real.jsonl" ]; then
    python -m physwm.eval.real_video --benchmark physbench \
      --manifest "$WM/real_videos/physbench/manifest_real.jsonl" \
      --model "$MODEL_ID" "${LORA_ARGS[@]}" --batch-size "$REAL_BS" \
      --out "$RUNS_ROOT/physbench_eval/${RUN_NAME}.json"
  fi
fi

echo "=== Completed PhysWM v3 ARM=$ARM TRACK=$TRACK STYLE=$STYLE PE=$USE_PE SEED=$SEED ==="
