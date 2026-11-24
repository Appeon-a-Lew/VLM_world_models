"""Prepare real-world video physics MCQ subset from PhysBench (USC-GVL/PhysBench +
lmms-lab-eval/PhysBench ground-truth labels) for zero-shot sim-to-real evaluation.

Filters to pure-video questions (single .mp4, text A/B/C/D options) from real-world
and web camera footage (excluding synthetic simulations), extracts 4 uniformly spaced
frames per clip, and emits ``manifest_real.jsonl`` compatible with
``physwm.eval.real_video --benchmark physbench``.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _extract_one(task: tuple[dict, str, str, int, int]) -> dict | None:
    item, video_path, frames_dir, n_frames, size = task
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None
    indices = np.linspace(0, max(total - 1, 0), n_frames).round().astype(int).tolist()
    out_paths = []
    out_root = Path(frames_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = f"pb_{item['idx']}"
    for k, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.release()
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        if size > 0:
            img.thumbnail((size, size), Image.BILINEAR)
        fp = out_root / f"{stem}_f{k}.png"
        img.save(fp)
        out_paths.append(str(fp))
    cap.release()
    return {
        "id": stem,
        "frames": out_paths,
        "scenario": item["task_type"],
        "sub_type": item.get("sub_type", ""),
        "source": item["source"],
        "question": item["question"],
        "answer": item["answer"],
    }


def main():
    ap = argparse.ArgumentParser(description="Prepare PhysBench real-world video manifest")
    ap.add_argument("--labels-json", required=True, help="JSON list of labeled rows (with idx, question, answer, file_name, task_type, sub_type, source)")
    ap.add_argument("--video-dir", required=True, help="Directory containing unzipped .mp4 files")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-clips", type=int, default=600)
    ap.add_argument("--n-frames", type=int, default=4)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rows = json.loads(Path(args.labels_json).read_text())
    vdir = Path(args.video_dir)
    # Build lookup of mp4 paths (handles optional nested subdir inside video.zip)
    mp4_map = {p.name: str(p) for p in vdir.rglob("*.mp4")}
    print(f"Indexed {len(mp4_map)} mp4 files under {vdir}")

    # Prioritize genuine real-world lab footage first, then web dynamics/mechanics/motion
    real_rows = [r for r in rows if r.get("source") == "real-world"]
    web_rows = [r for r in rows if r.get("source") == "web"]
    ordered = real_rows + web_rows

    frames_dir = str(Path(args.out_dir) / "frames_real")
    tasks = []
    for r in ordered:
        fnames = r.get("file_name") or []
        if len(fnames) != 1 or not str(fnames[0]).lower().endswith(".mp4"):
            continue
        vp = mp4_map.get(Path(fnames[0]).name)
        if vp is None:
            continue
        tasks.append((r, vp, frames_dir, args.n_frames, args.size))
        if len(tasks) >= args.max_clips:
            break

    records = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for rec in ex.map(_extract_one, tasks, chunksize=8):
            if rec is not None:
                records.append(rec)

    manifest = Path(args.out_dir) / "manifest_real.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    print(f"Prepared {len(records)}/{len(tasks)} real-world PhysBench clips -> {manifest}")


if __name__ == "__main__":
    main()
