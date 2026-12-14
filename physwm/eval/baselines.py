"""Trivial baselines for Task B (t = 1 s), written in the shared predictions.jsonl format.

- static:          every object stays where it is at t = 0.
- const_velocity:  extrapolate the motion observed between t = 0 and t = 0.1 s (needs a second
                   frame after the push, i.e. privileged motion information the single-image
                   models do not get -- reported as "where applicable").

    python -m physwm.eval.baselines --data $WM/data --splits id_test ood_objects --out $WM/runs/baselines
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from physwm import geometry as G
from physwm.eval.metrics import gt_centers_cam
from physwm.schema import Episode, load_split

CV_DT = 0.1


def static(ep: Episode, ep_dir: Path) -> np.ndarray:
    return gt_centers_cam(ep, 0.0)


def const_velocity(ep: Episode, ep_dir: Path) -> np.ndarray:
    tr = np.load(ep_dir / ep.files["traj"])
    k = int(np.argmin(np.abs(tr["t"] - CV_DT)))
    p0, p1 = tr["pos"][0], tr["pos"][k]
    pred = p0 + (p1 - p0) / tr["t"][k] * 1.0
    return G.world_to_cam(pred, ep.camera.cam2world)


def const_velocity_02(ep: Episode, ep_dir: Path) -> np.ndarray:
    """Linear extrapolation from t=0 -> 0.2 s (matches Multi-Frame's observation window)."""
    tr = np.load(ep_dir / ep.files["traj"])
    k = int(np.argmin(np.abs(tr["t"] - 0.2)))
    p0, p2 = tr["pos"][0], tr["pos"][k]
    pred = p0 + (p2 - p0) / tr["t"][k] * 1.0
    return G.world_to_cam(pred, ep.camera.cam2world)


def const_accel_02(ep: Episode, ep_dir: Path) -> np.ndarray:
    """Stopping-clamped quadratic kinematics from t=0.0, 0.1, 0.2 s (Multi-Frame's exact 3 frames).

    Uses finite-difference velocity and acceleration at t=0.2 s. If horizontal acceleration
    opposes horizontal velocity (sliding friction), integrates only up to the stopping time
    so objects decelerate to rest rather than reversing backward; vertical z is clamped at
    the resting table surface (half-height) when on the table.
    """
    tr = np.load(ep_dir / ep.files["traj"])
    t = tr["t"]
    k1 = int(np.argmin(np.abs(t - 0.1)))
    k2 = int(np.argmin(np.abs(t - 0.2)))
    p0, p1, p2 = tr["pos"][0], tr["pos"][k1], tr["pos"][k2]
    dt1 = float(t[k1] - t[0])
    dt2 = float(t[k2] - t[k1])
    v1 = (p1 - p0) / max(dt1, 1e-6)
    v2 = (p2 - p1) / max(dt2, 1e-6)
    acc = (v2 - v1) / max(0.5 * (dt1 + dt2), 1e-6)
    v_at_t2 = v2 + 0.5 * acc * dt2
    rem = max(0.0, 1.0 - float(t[k2]))

    pred = np.empty_like(p2)
    tx, ty = ep.table_half_size[:2]
    for i, obj in enumerate(ep.objects):
        # Horizontal (xy): stop at zero velocity when decelerating
        v_xy = v_at_t2[i, :2]
        a_xy = acc[i, :2]
        a_norm2 = float(np.dot(a_xy, a_xy))
        if a_norm2 > 1e-8 and float(np.dot(v_xy, a_xy)) < 0.0:
            t_stop = min(rem, -float(np.dot(v_xy, a_xy)) / a_norm2)
            xy = p2[i, :2] + v_xy * t_stop + 0.5 * a_xy * (t_stop ** 2)
        else:
            xy = p2[i, :2] + v_xy * rem
        # Vertical (z): free-fall/quadratic, clamped to table top if still within table bounds
        z = float(p2[i, 2] + v_at_t2[i, 2] * rem + 0.5 * acc[i, 2] * (rem ** 2))
        on_tbl_xy = abs(xy[0]) < tx and abs(xy[1]) < ty
        if on_tbl_xy:
            z = max(z, float(obj.half_extents[2]))
        else:
            z = max(z, -0.75)  # floor height
        pred[i] = [xy[0], xy[1], z]
    return G.world_to_cam(pred, ep.camera.cam2world)


BASELINES = {
    "static": static,
    "const_velocity": const_velocity,
    "const_velocity_02": const_velocity_02,
    "const_accel_02": const_accel_02,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {name: open(out / f"{name}.jsonl", "w") for name in BASELINES}
    for split in args.splits:
        for ep_dir, ep in load_split(args.data, split):
            for name, fn in BASELINES.items():
                c = fn(ep, ep_dir)
                rec = {"episode_id": ep.episode_id, "task": "B", "parsed": True,
                       "objects": {str(i): c[i].tolist() for i in range(len(ep.objects))}}
                files[name].write(json.dumps(rec) + "\n")
    for f in files.values():
        f.close()
    print("wrote", ", ".join(str(out / f"{n}.jsonl") for n in BASELINES))


if __name__ == "__main__":
    main()
