#!/usr/bin/env bash
#SBATCH --job-name=physwm-physbench
#SBATCH --account=eehpc-dev-2026d11-444g
#SBATCH --partition=normal-a100-80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/physbench_%j.out
#
# Zero-shot REAL-WORLD video transfer evaluation on PhysBench (web + real-world camera
# footage) across Base Qwen3-VL-2B and every available trained PhysWM v2 adapter.
set -euo pipefail

source "${REPO_DIR:-$HOME/adl4cv-worlmodels}/scripts/hpc/deucalion_env.sh"
cd "$REPO_DIR"
mkdir -p logs

PB_DIR="$WM/real_videos/physbench"
MANIFEST="$PB_DIR/manifest_real.jsonl"
OUT_DIR="$WM/runs_v2/physbench_eval"
mkdir -p "$OUT_DIR"

if [ ! -d "$PB_DIR/video" ] && [ -f "$PB_DIR/video.zip" ]; then
  echo "=== Unzipping PhysBench video.zip ==="
  python -m zipfile -e "$PB_DIR/video.zip" "$PB_DIR/video"
fi

if [ ! -f "$MANIFEST" ]; then
  echo "=== Extracting PhysBench real-world video frames -> $MANIFEST ==="
  python scripts/prep_physbench.py \
    --labels-json "$PB_DIR/labels_real.json" \
    --video-dir "$PB_DIR/video" \
    --out-dir "$PB_DIR" \
    --max-clips 600 --n-frames 4 --size 384 --workers 12
fi

run_eval() {
  local name="$1"
  local lora="$2"
  local out="$OUT_DIR/${name}.json"
  if [ -f "$out" ]; then
    echo "--- Skipping $name (already exists: $out) ---"
    return
  fi
  echo "=== Evaluating PhysBench Real-World: $name (lora=${lora:-NONE}) ==="
  if [ -n "$lora" ]; then
    python -m physwm.eval.real_video --benchmark physbench --manifest "$MANIFEST" \
      --lora "$lora" --batch-size 32 --out "$out"
  else
    python -m physwm.eval.real_video --benchmark physbench --manifest "$MANIFEST" \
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
  fi
done

echo "=== PhysBench Real-World Summary ==="
python - << 'PY'
import json
from pathlib import Path
out = Path("/projects/EEHPC-DEV-2026D11-444/ismail.toy/physwm/runs_v2/physbench_eval")
print(f"| {'Model':26s} | {'Overall Acc':>11s} | {'Parse':>6s} | {'Dynamics':>8s} | {'Relat.':>8s} | {'Property':>8s} | {'Scene':>8s} |")
print(f"|{'-'*28}|{'-'*13}|{'-'*8}|{'-'*10}|{'-'*10}|{'-'*10}|{'-'*10}|")
for fp in sorted(out.glob("*.json")):
    d = json.loads(fp.read_text())["summary"]
    ov = d["overall"]
    sc = d["by_scenario"]
    print(f"| {fp.stem:26s} | {ov['acc']*100:10.1f}% | {ov['parse_rate']*100:5.1f}% | "
          f"{sc.get('dynamics',{}).get('acc',0)*100:7.1f}% | {sc.get('relationships',{}).get('acc',0)*100:7.1f}% | "
          f"{sc.get('property',{}).get('acc',0)*100:7.1f}% | {sc.get('scene',{}).get('acc',0)*100:7.1f}% |")
PY
