"""Reproducibly build matched-budget ``cf_mixed`` splits and audit v3 datasets for leakage.

Usage:
    # Build cf_mixed/train (e.g., 1334 families = 8004 CF episodes + 2000 drop episodes)
    python -m physwm.sim.build_mixed build \
        --cf-root "$DATA/cf" --cf-split train --n-families 1334 \
        --drop-root "$DATA/drops" --drop-split train --n-drops 2000 \
        --out "$DATA/cf_mixed" --max-speed 2.001 --min-speed 0.249

    # Audit a v3 data root for force-range leakage, seed overlap, and marginal balance
    python -m physwm.sim.build_mixed audit --data "$DATA"
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from physwm.schema import load_split


def _symlink_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    rel = os.path.relpath(src.resolve(), dst.parent.resolve())
    dst.symlink_to(rel, target_is_directory=True)


def build_cf_mixed(
    cf_root: Path,
    cf_split: str,
    n_families: int,
    drop_root: Path,
    drop_split: str,
    n_drops: int,
    out_root: Path,
    out_split: str = "train",
    min_speed: float | None = None,
    max_speed: float | None = None,
) -> dict:
    cf_items = load_split(cf_root, cf_split)
    by_family: dict[str, list[tuple[Path, object]]] = {}
    for d, ep in cf_items:
        meta = json.loads((d / "counterfactual.json").read_text())
        by_family.setdefault(meta["family_id"], []).append((d, ep))
    fids = sorted(by_family)
    if len(fids) < n_families:
        raise ValueError(f"requested {n_families} families, only {len(fids)} available in {cf_root}/{cf_split}")
    chosen_fids = fids[:n_families]

    drop_items = load_split(drop_root, drop_split)
    if len(drop_items) < n_drops:
        raise ValueError(f"requested {n_drops} drops, only {len(drop_items)} available in {drop_root}/{drop_split}")
    chosen_drops = sorted(drop_items, key=lambda x: x[1].episode_id)[:n_drops]

    split_dir = out_root / out_split
    split_dir.mkdir(parents=True, exist_ok=True)
    ep_ids: list[str] = []
    speeds: list[float] = []
    scenarios: Counter = Counter()

    def _add(d: Path, ep) -> None:
        if ep.split != out_split:
            raise ValueError(f"{ep.episode_id} has split={ep.split!r}, expected {out_split!r}")
        if ep.action.type != "drop":
            sp = float(ep.action.speed)
            speeds.append(sp)
            if min_speed is not None and sp < min_speed:
                raise ValueError(f"speed leakage: {ep.episode_id} has speed={sp:.4f} < min_speed={min_speed}")
            if max_speed is not None and sp > max_speed:
                raise ValueError(f"speed leakage: {ep.episode_id} has speed={sp:.4f} > max_speed={max_speed}")
        scenarios[ep.scenario] += 1
        _symlink_or_copy(d, split_dir / ep.episode_id)
        ep_ids.append(ep.episode_id)

    for fid in chosen_fids:
        for d, ep in sorted(by_family[fid], key=lambda x: x[1].episode_id):
            _add(d, ep)
    for d, ep in chosen_drops:
        _add(d, ep)

    if len(ep_ids) != len(set(ep_ids)):
        raise ValueError("duplicate episode_id detected when building cf_mixed")

    (split_dir / "index.jsonl").write_text(
        "".join(json.dumps({"episode_id": eid}) + "\n" for eid in sorted(ep_ids))
    )
    summary = {
        "n_episodes": len(ep_ids),
        "n_families": n_families,
        "n_drops": n_drops,
        "scenarios": dict(sorted(scenarios.items())),
        "speed_min": float(min(speeds)) if speeds else None,
        "speed_max": float(max(speeds)) if speeds else None,
        "cf_source": str((cf_root / cf_split).resolve()),
        "drop_source": str((drop_root / drop_split).resolve()),
    }
    (split_dir / "mixed_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def audit_dataset(data_root: Path) -> dict:
    """Verify zero force-range leakage, zero seed overlap, and marginal consistency."""
    def _stats(root: Path, split: str) -> dict | None:
        if not (root / split).exists():
            return None
        items = load_split(root, split)
        speeds = [float(ep.action.speed) for _, ep in items if ep.action.type != "drop"]
        elevs = [float(ep.camera.elevation_deg) for _, ep in items]
        scens = Counter(ep.scenario for _, ep in items)
        seeds = {int(ep.seed) for _, ep in items}
        return {
            "n": len(items),
            "n_unique_seeds": len(seeds),
            "seeds": seeds,
            "scenarios": dict(sorted(scens.items())),
            "speed_min": float(min(speeds)) if speeds else None,
            "speed_max": float(max(speeds)) if speeds else None,
            "speed_mean": float(np.mean(speeds)) if speeds else None,
            "speed_lt_05": float(np.mean([s < 0.5 for s in speeds])) if speeds else None,
            "speed_gt_10": float(np.mean([s > 1.0 for s in speeds])) if speeds else None,
            "elev_min": float(min(elevs)),
            "elev_max": float(max(elevs)),
            "elev_mean": float(np.mean(elevs)),
        }

    report: dict[str, dict] = {}
    splits = [
        ("train", data_root, "train"),
        ("train_iid_matched", data_root, "train_iid_matched"),
        ("cf_train", data_root / "cf", "train"),
        ("cf_mixed", data_root / "cf_mixed", "train"),
        ("val_id", data_root, "val_id"),
        ("val_ood_forces", data_root, "val_ood_forces"),
        ("val_ood_objects", data_root, "val_ood_objects"),
        ("val_ood_config", data_root, "val_ood_config"),
        ("val_ood_torque", data_root, "val_ood_torque"),
        ("cf_val", data_root / "cf", "val"),
    ]
    raw_seeds: dict[str, set[int]] = {}
    for label, root, sp in splits:
        st = _stats(root, sp)
        if st is not None:
            raw_seeds[label] = st.pop("seeds")
            report[label] = st

    errors: list[str] = []
    # Check disjoint force ranges between ALL training sets and val_ood_forces
    if "val_ood_forces" in report:
        ood_items = load_split(data_root, "val_ood_forces")
        ood_speeds = [float(ep.action.speed) for _, ep in ood_items if ep.action.type != "drop"]
        weak_max = max((s for s in ood_speeds if s < 1.0), default=None)
        strong_min = min((s for s in ood_speeds if s >= 1.0), default=None)
        for tr_name in ("train", "train_iid_matched", "cf_train", "cf_mixed"):
            if tr_name not in report:
                continue
            tr_min, tr_max = report[tr_name]["speed_min"], report[tr_name]["speed_max"]
            if weak_max is not None and tr_min is not None and tr_min <= weak_max:
                errors.append(f"WEAK FORCE LEAKAGE: {tr_name} speed_min={tr_min:.3f} <= ood_weak_max={weak_max:.3f}")
            if strong_min is not None and tr_max is not None and tr_max >= strong_min:
                errors.append(f"STRONG FORCE LEAKAGE: {tr_name} speed_max={tr_max:.3f} >= ood_strong_min={strong_min:.3f}")

    # Check zero seed overlap between train and val splits
    train_keys = [k for k in ("train", "train_iid_matched", "cf_train", "cf_mixed") if k in raw_seeds]
    val_keys = [k for k in ("val_id", "val_ood_forces", "val_ood_objects", "val_ood_config", "val_ood_torque", "cf_val") if k in raw_seeds]
    for tk in train_keys:
        for vk in val_keys:
            overlap = raw_seeds[tk] & raw_seeds[vk]
            if overlap:
                errors.append(f"SEED OVERLAP between {tk} and {vk}: {len(overlap)} seeds")

    result = {"splits": report, "errors": errors, "ok": len(errors) == 0}
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--cf-root", required=True)
    b.add_argument("--cf-split", default="train")
    b.add_argument("--n-families", type=int, required=True)
    b.add_argument("--drop-root", required=True)
    b.add_argument("--drop-split", default="train")
    b.add_argument("--n-drops", type=int, required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--out-split", default="train")
    b.add_argument("--min-speed", type=float, default=None)
    b.add_argument("--max-speed", type=float, default=None)

    a = sub.add_parser("audit")
    a.add_argument("--data", required=True)
    a.add_argument("--out", default=None)

    args = ap.parse_args()
    if args.cmd == "build":
        summary = build_cf_mixed(
            Path(args.cf_root), args.cf_split, args.n_families,
            Path(args.drop_root), args.drop_split, args.n_drops,
            Path(args.out), args.out_split, args.min_speed, args.max_speed,
        )
        print(json.dumps(summary, indent=2))
    else:
        res = audit_dataset(Path(args.data))
        txt = json.dumps(res, indent=2)
        if args.out:
            Path(args.out).write_text(txt + "\n")
        print(txt)
        if not res["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
