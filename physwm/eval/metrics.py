"""Metrics for grounded 3D centre prediction.

Prediction records (one JSON object per line in predictions.jsonl):
    {"episode_id": str, "task": "A" | "B" | "N",
     "objects": {"<object id>": [x, y, z] | null},   # camera frame (OpenCV), metres
     "parsed": bool, "raw": str (optional)}

Task A = current-state grounding (t = 0, perception ceiling).
Task B = future-state prediction (t = 1 s after the push).
Task N = the first stored frame after the last input frame (the next-frame sub-goal). With the
legacy single-image input (``frames = (0,)``) and the 0.1 s frame grid that is
t = frame_times[1] = 0.1 s; with three input frames (0, 1, 2) it is t = 0.3 s.

A missing or unparsable object prediction is scored with MISSING_PENALTY metres.
Always report missing rate: this finite penalty can be lower than a very bad numeric answer.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from physwm import geometry as G
from physwm.schema import Episode

TASK_TIME = {"A": 0.0, "B": 1.0}
NEXT_FRAME_TASK = "N"
MISSING_PENALTY = 1.0  # m
MOVED_THRESH = 0.01  # m, GT displacement that counts as "moved"


def task_time(ep: Episode, task: str, frames: tuple[int, ...] = (0,)) -> float:
    """Time of a prediction task: A/B from :data:`TASK_TIME`, N = the first stored frame after
    the last input frame.

    ``frames`` are the input frame indices (frame-major image order). Task N with
    ``frames = (0,)`` reproduces the historical t = 0.1 s; with ``(0, 1, 2)`` it is the
    first stored frame after 0.2 s (0.3 s on the standard grid). An empty ``frames`` falls
    back to ``(0,)``. Raises ``ValueError`` when the inputs already cover every stored frame.
    """
    if task in TASK_TIME:
        return TASK_TIME[task]
    if task == NEXT_FRAME_TASK:
        frames = tuple(frames) if frames else (0,)
        t_last = float(ep.frame_times[frames[-1]])
        for t in ep.frame_times:
            if float(t) > t_last + 1e-9:
                return float(t)
        raise ValueError("task N undefined: inputs cover all stored frames")
    raise ValueError(f"unknown task {task!r}")


def gt_centers_cam(ep: Episode, t: float) -> np.ndarray:
    pos = np.array([s.pos for s in ep.state_at(t)])
    return G.world_to_cam(pos, ep.camera.cam2world)


def gt_extents(ep: Episode) -> np.ndarray:
    """Full body-axis box sizes, (n_objects, 3) metres (unrotated by construction)."""
    return 2.0 * np.asarray([o.half_extents for o in ep.objects], dtype=float)


def load_predictions(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def per_object_rows(pred: dict, ep: Episode) -> list[dict]:
    """One row per object with its error and grouping flags.

    Task N is resolved at the first frame after the record's ``frames`` (legacy records
    without the field default to ``(0,)``, i.e. t = 0.1 s).
    """
    t = task_time(ep, pred["task"], tuple(pred.get("frames", (0,)) or (0,)))
    gt = gt_centers_cam(ep, t)
    gt0 = gt_centers_cam(ep, 0.0)
    st_t = ep.state_at(t)
    pred_toppled = pred.get("toppled") or {}
    pred_on_table = pred.get("on_table") or {}
    rows = []
    for i in range(len(ep.objects)):
        p = pred.get("objects", {}).get(str(i))
        try:
            xyz = np.asarray(p, dtype=float)
            valid = xyz.shape == (3,) and bool(np.all(np.isfinite(xyz)))
        except (TypeError, ValueError):
            valid = False
        err = float(np.linalg.norm(xyz - gt[i])) if valid else MISSING_PENALTY
        ptp = pred_toppled.get(str(i))
        pot = pred_on_table.get(str(i))
        rows.append({
            "err": err,
            "err_static": float(np.linalg.norm(gt0[i] - gt[i])),
            "missing": not valid,
            "target": i == ep.action.target,
            "moved": float(np.linalg.norm(gt[i] - gt0[i])) > MOVED_THRESH,
            "gt_toppled": bool(st_t[i].toppled),
            "pred_toppled": ptp if isinstance(ptp, bool) else None,
            "gt_on_table": bool(st_t[i].on_table),
            "pred_on_table": pot if isinstance(pot, bool) else None,
            "scenario": ep.scenario,
        })
    return rows


def validate_coverage(preds: list[dict], episodes: dict[str, Episode], tasks: tuple[str, ...]) -> None:
    """Fail instead of silently scoring a truncated, duplicated or empty cohort."""
    expected = {(eid, task) for eid in episodes for task in tasks}
    seen = set()
    for pred in preds:
        if pred["episode_id"] not in episodes:
            continue  # a prediction file may contain additional, unrequested splits
        key = (pred["episode_id"], pred["task"])
        if key in seen:
            raise ValueError(f"duplicate prediction: {key}")
        if key not in expected:
            raise ValueError(f"unexpected prediction task: {key}")
        seen.add(key)
    if seen != expected:
        raise ValueError(f"incomplete prediction coverage: {len(expected - seen)} episode/task records missing")


def _binary_metrics(rows: list[dict], gt_key: str, pred_key: str) -> tuple[float, float]:
    """Accuracy and positive-class F1 over rows with non-None boolean predictions."""
    scored = [(r[gt_key], r[pred_key]) for r in rows if r[pred_key] is not None]
    if not scored:
        return float("nan"), float("nan")
    acc = float(np.mean([g == p for g, p in scored]))
    tp = sum(1 for g, p in scored if g and p)
    fp = sum(1 for g, p in scored if (not g) and p)
    fn = sum(1 for g, p in scored if g and (not p))
    denom = 2 * tp + fp + fn
    f1 = float(2 * tp / denom) if denom > 0 else float("nan")
    return acc, f1


def summarize(preds: list[dict], episodes: dict[str, Episode]) -> list[dict]:
    """Aggregate per (split, task). Returns a list of result dicts."""
    groups: dict[tuple, list] = defaultdict(list)
    parsed: dict[tuple, list] = defaultdict(list)
    for p in preds:
        ep = episodes.get(p["episode_id"])
        if ep is None:
            continue
        key = (ep.split, p["task"])
        groups[key] += per_object_rows(p, ep)
        parsed[key].append(bool(p.get("parsed", True)))

    out = []
    for (split, task), rows in sorted(groups.items()):
        def agg(sel):
            sub = [r for r in rows if sel(r)]
            if not sub:
                return dict(n=0, mean=np.nan, median=np.nan, skill=np.nan)
            e = np.array([r["err"] for r in sub])
            s = np.array([r["err_static"] for r in sub])
            skill = 1 - e.mean() / s.mean() if s.mean() > 0 else np.nan
            return dict(n=len(sub), mean=float(e.mean()), median=float(np.median(e)), skill=float(skill))

        tp_acc, tp_f1 = _binary_metrics(rows, "gt_toppled", "pred_toppled")
        ot_acc, ot_f1 = _binary_metrics(rows, "gt_on_table", "pred_on_table")
        res = {"split": split, "task": task, "episodes": len(parsed[(split, task)]),
               "parse_rate": float(np.mean(parsed[(split, task)])),
               "missing_rate": float(np.mean([r["missing"] for r in rows])),
               "topple_acc": tp_acc, "topple_f1": tp_f1,
               "on_table_acc": ot_acc, "on_table_f1": ot_f1}
        for name, sel in (
            ("all", lambda r: True),
            ("target", lambda r: r["target"]),
            ("moved", lambda r: r["moved"]),
            ("unmoved", lambda r: not r["moved"]),
        ):
            for k, v in agg(sel).items():
                res[f"{name}_{k}"] = v
        out.append(res)
    return out
