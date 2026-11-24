#!/usr/bin/env bash
#SBATCH --job-name=physwm-physion
#SBATCH --account=eehpc-dev-2026d11-444g
#SBATCH --partition=normal-a100-80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/physion_%j.out
#
# Zero-shot transfer evaluation on all 1,200 Stanford Physion clips across
# Base Qwen3-VL-2B and every available trained PhysWM v2 adapter.
set -euo pipefail

source "${REPO_DIR:-$HOME/adl4cv-worlmodels}/scripts/hpc/deucalion_env.sh"
cd "$REPO_DIR"
mkdir -p logs

PHYSION_DIR="$WM/real_videos/physion"
MANIFEST="$PHYSION_DIR/manifest.jsonl"
OUT_DIR="$WM/runs_v2/physion_eval"
mkdir -p "$OUT_DIR"

if [ ! -f "$MANIFEST" ]; then
  echo "=== Extracting Physion early frames -> $MANIFEST ==="
  python scripts/prep_physion.py \
    --physion-root "$PHYSION_DIR/Physion" \
    --out-dir "$PHYSION_DIR" \
    --size 384 --workers 12
fi

run_eval() {
  local name="$1"
  local lora="$2"
  local out="$OUT_DIR/${name}.json"
  if [ -f "$out" ]; then
    echo "--- Skipping $name (already exists: $out) ---"
    return
  fi
  echo "=== Evaluating Physion: $name (lora=${lora:-NONE}) ==="
  if [ -n "$lora" ]; then
    python -m physwm.eval.real_video --benchmark physion --manifest "$MANIFEST" \
      --lora "$lora" --batch-size 32 --out "$out"
  else
    python -m physwm.eval.real_video --benchmark physion --manifest "$MANIFEST" \
      --batch-size 32 --out "$out"
  fi
}

run_eval "zeroshot_base" ""

for run in action_direct_s0 action_rollout_s0 action_causal_s0 action_causal_mixed_s0 \
           action_pcb_s0 action_grpo_s0 action_cf_grpo_s0 action_cf_grpo_mixed_s0 \
           multiframe_direct_s0 multiframe_rollout_s0 multiframe_causal_s0 \
           multiframe_causal_mixed_s0 multiframe_grpo_s0 multiframe_cf_grpo_s0 \
           multiframe_cf_grpo_mixed_s0; do
  adapter="$WM/runs_v2/${run}/adapter"
  if [ -d "$adapter" ]; then
    run_eval "$run" "$adapter"
  else
    echo "--- Adapter not ready yet: $adapter ---"
  fi
done

echo "=== Physion Summary ==="
python - << 'PY'
import json
from pathlib import Path
out = Path("/projects/EEHPC-DEV-2026D11-444/ismail.toy/physwm/runs_v2/physion_eval")
print(f"| {'Model':24s} | {'Overall Acc':>11s} | {'F1':>6s} | {'Parse':>6s} | {'Support':>7s} | {'Collide':>7s} | {'Drop':>7s} | {'Domino':>7s} |")
print(f"|{'-'*26}|{'-'*13}|{'-'*8}|{'-'*8}|{'-'*9}|{'-'*9}|{'-'*9}|{'-'*9}|")
for fp in sorted(out.glob("*.json")):
    d = json.loads(fp.read_text())["summary"]
    ov = d["overall"]
    sc = d["by_scenario"]
    print(f"| {fp.stem:24s} | {ov['acc']*100:10.1f}% | {ov['f1']:6.3f} | {ov['parse_rate']*100:5.1f}% | "
          f"{sc.get('Support',{}).get('acc',0)*100:6.1f}% | {sc.get('Collide',{}).get('acc',0)*100:6.1f}% | "
          f"{sc.get('Drop',{}).get('acc',0)*100:6.1f}% | {sc.get('Dominoes',{}).get('acc',0)*100:6.1f}% |")
PY
