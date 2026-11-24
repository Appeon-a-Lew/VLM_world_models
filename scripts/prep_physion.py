"""Prepare the official Stanford Physion (Bear et al., NeurIPS 2021) test set
for zero-shot physical-world transfer evaluation via ``physwm.eval.real_video``.

Reads ``Physion/labels.csv`` and ``Physion/<Scenario>/mp4s-redyellow/*.mp4``,
extracts 4 early-observation frames (t = 0.0, 0.5, 1.0, 1.5 s -> frames
0, 15, 30, 45 at 30 fps, matching the standard Physion 1.5 s OCP window),
saves PNGs, and emits ``manifest.jsonl``.

Usage:
    python scripts/prep_physion.py \
        --physion-root "$WM/real_videos/physion/Physion" \
        --out-dir "$WM/real_videos/physion"
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from PIL import Image

QUESTION = "Will the red object contact the yellow object?"
FRAME_INDICES = (0, 15, 30, 45)  # 0.0, 0.5, 1.0, 1.5 s at 30 fps


def _extract_one(task: tuple[str, str, str, bool, str, tuple[int, ...], int]) -> dict | None:
    mp4_path, stem, scenario, label, frames_dir, indices, size = task
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        return None
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_paths: list[str] = []
    out_root = Path(frames_dir) / scenario
    out_root.mkdir(parents=True, exist_ok=True)
    for idx in indices:
        fidx = min(idx, max(nframes - 1, 0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.release()
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        if size > 0 and (img.width != size or img.height != size):
            img = img.resize((size, size), Image.BILINEAR)
        fp = out_root / f"{stem}_f{idx:03d}.png"
        img.save(fp)
        out_paths.append(str(fp))
    cap.release()
    return {
        "id": stem,
        "scenario": scenario,
        "frames": out_paths,
        "question": QUESTION,
        "label": bool(label),
    }


def main():
    ap = argparse.ArgumentParser(description="Prepare Physion manifest & early frames")
    ap.add_argument("--physion-root", required=True, help="Path to unzipped Physion/ directory")
    ap.add_argument("--out-dir", required=True, help="Output directory for frames/ and manifest.jsonl")
    ap.add_argument("--size", type=int, default=384, help="Resize frames to NxN (0 = keep 512x512)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root = Path(args.physion_root)
    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    rows = list(csv.reader((root / "labels.csv").open()))
    labels = {r[0].strip(): r[1].strip().lower() == "true" for r in rows[1:] if len(r) >= 2}

    tasks = []
    for sc_dir in sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")):
        ry_dir = sc_dir / "mp4s-redyellow"
        if not ry_dir.exists():
            continue
        for mp4 in sorted(ry_dir.glob("*.mp4")):
            stem = mp4.stem.replace("-redyellow", "")
            if stem in labels:
                tasks.append((str(mp4), stem, sc_dir.name, labels[stem],
                              str(frames_dir), FRAME_INDICES, args.size))

    records = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for rec in ex.map(_extract_one, tasks, chunksize=8):
            if rec is not None:
                records.append(rec)

    manifest = out_dir / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    print(f"Prepared {len(records)}/{len(tasks)} Physion clips -> {manifest}")


if __name__ == "__main__":
    main()
