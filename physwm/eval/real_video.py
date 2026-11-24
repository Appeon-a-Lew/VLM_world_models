"""Zero-shot real-video transfer evaluation (Physion & Something-Something v2).

Directly answers Course Open Question 2 ("Does it transfer to real videos?") by comparing
base Qwen3-VL-2B against simulator-trained models (Naive SFT, Rollout, Causal, GRPO) on:

  1. ``physion``: Binary physical outcome prediction from early video frames
     (Support, Collide, Drop, Roll, Dominoes).
     Manifest JSONL schema:
       {"id": str, "frames": [path0, path1, ...], "scenario": str,
        "question": str, "label": bool}

  2. ``ssv2``: Qualitative physical outcome prediction on real tabletop action clips
     (push / tilt / drop / fall off table).
     Manifest JSONL schema:
       {"id": str, "frames": [path0, ...], "action": str,
        "direction": "left|right|away|toward|down|none", "falls": bool}

Usage:
    python -m physwm.eval.real_video --benchmark physion --manifest $WM/physion/val.jsonl \
        --lora $WM/runs/grpo/adapter --out $WM/eval/physion_grpo.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from physwm.vlm.prompts import build_messages

DIRECTIONS = ("left", "right", "away", "toward", "down", "none")


def parse_yes_no(text: str) -> bool | None:
    s = text.strip().lower()
    m = re.search(r'"answer"\s*:\s*"?(yes|no|true|false)"?', s)
    tok = m.group(1) if m else None
    if tok is None:
        m2 = re.search(r"\b(yes|no|true|false)\b", s)
        tok = m2.group(1) if m2 else None
    if tok in ("yes", "true"):
        return True
    if tok in ("no", "false"):
        return False
    return None


def parse_ssv2_answer(text: str) -> tuple[str | None, bool | None]:
    cleaned = re.sub(r"```(?:json)?", "", text)
    direction, falls = None, None
    lo, hi = cleaned.find("{"), cleaned.rfind("}")
    if lo != -1 and hi > lo:
        try:
            d = json.loads(cleaned[lo:hi + 1])
            if isinstance(d, dict):
                cand_dir = str(d.get("direction", "")).strip().lower()
                if cand_dir in DIRECTIONS:
                    direction = cand_dir
                if isinstance(d.get("falls"), bool):
                    falls = d["falls"]
                elif isinstance(d.get("falls"), str):
                    falls = parse_yes_no(d["falls"])
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    if direction is None:
        m = re.search(r'"direction"\s*:\s*"(left|right|away|toward|down|none)"', cleaned.lower())
        if m:
            direction = m.group(1)
    if falls is None:
        m = re.search(r'"falls"\s*:\s*(true|false|"yes"|"no")', cleaned.lower())
        if m:
            falls = parse_yes_no(m.group(1))
    return direction, falls


def parse_mcq(text: str) -> str | None:
    s = text.strip()
    m = re.search(r'"answer"\s*:\s*"?([A-Da-d])"?', s)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-D])\b", s)
    if m2:
        return m2.group(1).upper()
    return None


def physion_prompt(question: str) -> str:
    return (
        "These frames show the beginning of a physical scene. Predict what happens next.\n"
        f"Question: {question}\n"
        'Answer only with JSON: {"answer": "yes"|"no"}.'
    )


def physbench_prompt(question: str) -> str:
    q = question.replace("<video>", "").strip()
    return (
        "These frames are sampled uniformly from a real-world video. "
        "Answer the physics multiple-choice question.\n"
        f"{q}\n"
        'Answer only with JSON: {"answer": "A"|"B"|"C"|"D"}.'
    )


def ssv2_prompt(action: str) -> str:
    return (
        f"Action performed on the scene: {action}.\n"
        "Predict the primary direction the target object moves (viewer frame: "
        "left, right, away, toward, down, or none) and whether the object falls over or falls off.\n"
        'Answer only with JSON: {"direction": "left|right|away|toward|down|none", "falls": true|false}.'
    )


def score_physion(records: list[dict]) -> dict:
    by_scen: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_scen[r.get("scenario", "all")].append(r)

    def _agg(rows):
        parsed = [r for r in rows if r["pred"] is not None]
        acc = float(np.mean([r["pred"] == r["label"] for r in parsed])) if parsed else float("nan")
        tp = sum(1 for r in parsed if r["label"] and r["pred"])
        fp = sum(1 for r in parsed if (not r["label"]) and r["pred"])
        fn = sum(1 for r in parsed if r["label"] and (not r["pred"]))
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else float("nan")
        return {
            "n": len(rows),
            "parse_rate": len(parsed) / len(rows) if rows else 0.0,
            "acc": acc,
            "f1": f1,
        }

    return {
        "overall": _agg(records),
        "by_scenario": {k: _agg(v) for k, v in sorted(by_scen.items())},
    }


def score_ssv2(records: list[dict]) -> dict:
    dir_rows = [r for r in records if r["pred_direction"] is not None]
    fall_rows = [r for r in records if r["pred_falls"] is not None]
    return {
        "n": len(records),
        "direction_parse_rate": len(dir_rows) / len(records) if records else 0.0,
        "direction_acc": float(np.mean([r["pred_direction"] == r["direction"] for r in dir_rows])) if dir_rows else float("nan"),
        "falls_parse_rate": len(fall_rows) / len(records) if records else 0.0,
        "falls_acc": float(np.mean([r["pred_falls"] == r["falls"] for r in fall_rows])) if fall_rows else float("nan"),
    }


def score_physbench(records: list[dict]) -> dict:
    by_scen: dict[str, list[dict]] = defaultdict(list)
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_scen[r.get("scenario", "all")].append(r)
        by_src[r.get("source", "unknown")].append(r)

    def _agg(rows):
        parsed = [r for r in rows if r["pred"] is not None]
        acc = float(np.mean([r["pred"] == r["answer"] for r in parsed])) if parsed else float("nan")
        return {
            "n": len(rows),
            "parse_rate": len(parsed) / len(rows) if rows else 0.0,
            "acc": acc,
        }

    return {
        "overall": _agg(records),
        "by_scenario": {k: _agg(v) for k, v in sorted(by_scen.items())},
        "by_source": {k: _agg(v) for k, v in sorted(by_src.items())},
    }


def main():
    ap = argparse.ArgumentParser(description="Zero-shot real-video transfer evaluation")
    ap.add_argument("--benchmark", required=True, choices=["physion", "ssv2", "physbench"])
    ap.add_argument("--manifest", required=True, help="JSONL clip manifest")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from physwm.vlm.infer import generate, load_model

    items = [json.loads(line) for line in Path(args.manifest).read_text().splitlines() if line.strip()]
    if args.limit:
        items = items[: args.limit]
    model, processor = load_model(args.model, args.lora)
    results = []

    for i in tqdm(range(0, len(items), args.batch_size), desc=args.benchmark):
        chunk = items[i:i + args.batch_size]
        msgs = []
        for item in chunk:
            imgs = [Image.open(p).convert("RGB") for p in item["frames"]]
            if args.benchmark == "physion":
                text = physion_prompt(item["question"])
            elif args.benchmark == "physbench":
                text = physbench_prompt(item["question"])
            else:
                text = ssv2_prompt(item["action"])
            msgs.append(build_messages(text, imgs))
        outs = generate(model, processor, msgs, max_new_tokens=64)
        for item, samples in zip(chunk, outs):
            raw = samples[0]
            if args.benchmark == "physion":
                results.append({
                    "id": item["id"], "scenario": item.get("scenario", "all"),
                    "label": bool(item["label"]), "pred": parse_yes_no(raw), "raw": raw,
                })
            elif args.benchmark == "physbench":
                results.append({
                    "id": item["id"], "scenario": item.get("scenario", "all"),
                    "sub_type": item.get("sub_type", ""),
                    "source": item.get("source", "unknown"),
                    "answer": str(item["answer"]).strip().upper(),
                    "pred": parse_mcq(raw), "raw": raw,
                })
            else:
                d_pred, f_pred = parse_ssv2_answer(raw)
                results.append({
                    "id": item["id"], "action": item["action"],
                    "direction": item["direction"], "falls": bool(item["falls"]),
                    "pred_direction": d_pred, "pred_falls": f_pred, "raw": raw,
                })

    if args.benchmark == "physion":
        summary = score_physion(results)
    elif args.benchmark == "physbench":
        summary = score_physbench(results)
    else:
        summary = score_ssv2(results)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "benchmark": args.benchmark, "model": args.model, "lora": args.lora,
        "summary": summary, "records": results,
    }, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
