"""Unit tests for PhysWM v3 leak-free configs, range-matched IID controls, kinematics baselines,
family batching, IDM Mean-of-K aggregation, Physion AUROC, and McNemar tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from physwm import geometry as G
from physwm.eval.baselines import BASELINES, const_accel_02, const_velocity_02
from physwm.eval.compare_real import exact_mcnemar_p, paired_real_comparison
from physwm.eval.real_video import _roc_auc, score_physion
from physwm.schema import Action, Camera, Episode, ObjectSpec, ObjectState
from physwm.sim.build_mixed import audit_dataset, build_cf_mixed
from physwm.sim.scene import load_config, sample_objects
from physwm.vlm.idm import aggregate_candidates
from physwm.vlm.sft import FamilyGroupedSampler


def _mock_ep(eid="train_0000001", split="train", speed=0.8, elev=45.0, scenario="push", seed=1) -> Episode:
    el = np.radians(elev)
    az = np.radians(-90.0)
    dist = 1.1
    eye = dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    T = G.look_at(eye, np.zeros(3))
    K = G.intrinsics_from_fovy(50.0, 448, 448)
    cam = Camera(448, 448, K.tolist(), T.tolist(), 50.0, -90.0, elev, dist)
    objs = [
        ObjectSpec(0, "red box", "box", "red", [0.85, 0.12, 0.12, 1.0],
                   [0.04, 0.04, 0.06], 0.3, 600.0, 0.45),
        ObjectSpec(1, "blue cylinder", "cylinder", "blue", [0.15, 0.3, 0.85, 1.0],
                   [0.03, 0.03, 0.05], 0.2, 500.0, 0.45),
    ]
    act = (Action("drop", 0, "down", [0.0, 0.0, -1.0], 0.0, 0.0, "Drop the red box.", drop_height_m=0.2)
           if scenario == "drop"
           else Action("push", 0, "right", [1.0, 0.0, 0.0], 0.3 * speed, speed,
                       f"Push the red box to the right with an impulse of {0.3 * speed:.3f} N·s."))
    s0 = [ObjectState([0.0, 0.0, 0.06], [1, 0, 0, 0], False, True),
          ObjectState([0.2, 0.0, 0.05], [1, 0, 0, 0], False, True)]
    s1 = [ObjectState([0.25 * speed, 0.0, 0.06], [1, 0, 0, 0], False, True),
          ObjectState([0.2, 0.0, 0.05], [1, 0, 0, 0], False, True)]
    return Episode(
        episode_id=eid, split=split, config="v3_train", seed=seed,
        table_half_size=[0.5, 0.35], objects=objs, camera=cam, action=act,
        times=[0.0, 0.1, 0.2, 0.25, 0.5, 1.0],
        states=[s0, s0, s0, s0, s0, s1],
        files={"traj": "traj.npz"}, views=[cam], frame_times=[0.0, 0.1, 0.2, 1.0], scenario=scenario,
    )


def test_v3_configs_disjoint_force_ranges_and_matched_marginals():
    tr = load_config("configs/sim_v3_train.yaml")
    cf = load_config("configs/sim_v3_cf_base.yaml")
    iid = load_config("configs/sim_v3_train_iid_matched.yaml")
    ood = load_config("configs/sim_v3_ood_forces.yaml")

    # CF half/double envelope strictly inside [0.25, 2.00]
    cf_lo, cf_hi = cf["push"]["speed"]
    assert 0.5 * cf_lo >= 0.25 - 1e-9
    assert 2.0 * cf_hi <= 2.00 + 1e-9

    # IID-Matched speed range matches CF envelope exactly
    iid_min = min(lo for lo, _ in iid["push"]["speed_choices"])
    iid_max = max(hi for _, hi in iid["push"]["speed_choices"])
    assert np.isclose(iid_min, 0.5 * cf_lo)
    assert np.isclose(iid_max, 2.0 * cf_hi)

    # OOD forces strictly disjoint from [0.25, 2.00] on BOTH ends
    weak_lo, weak_hi = ood["push"]["speed_choices"][0]
    strong_lo, strong_hi = ood["push"]["speed_choices"][1]
    assert weak_hi < iid_min
    assert strong_lo > iid_max

    # CF push:stack ratio equals 45:35 so 80% CF + 20% drop == 45/35/20
    assert np.isclose(0.8 * cf["scenario_probs"]["push"], tr["scenario_probs"]["push"])
    assert np.isclose(0.8 * cf["scenario_probs"]["stack"], tr["scenario_probs"]["stack"])
    # Replacing scenario_probs must NOT inherit keys from base config!
    assert "drop" not in cf["scenario_probs"]
    assert "drop" not in ood["scenario_probs"]
    tq = load_config("configs/sim_v3_ood_torque.yaml")
    assert set(tq["scenario_probs"]) == {"tilt"}
    dr = load_config("configs/sim_v3_drops.yaml")
    assert set(dr["scenario_probs"]) == {"drop"}


def test_v3_geometric_shortcut_color_aspect_sampling():
    tr = load_config("configs/sim_v3_shortcut_geom_train.yaml")
    rv = load_config("configs/sim_v3_shortcut_geom_reversed.yaml")
    rng = np.random.default_rng(7)
    warm = {"red", "orange", "yellow", "pink", "brown", "purple"}
    tr_warm, tr_cool, rv_warm, rv_cool = [], [], [], []
    for _ in range(40):
        for o in sample_objects(rng, tr, scenario="push"):
            asp = o.half_extents[2] / o.half_extents[0]
            (tr_warm if o.color in warm else tr_cool).append(asp)
        for o in sample_objects(rng, rv, scenario="push"):
            asp = o.half_extents[2] / o.half_extents[0]
            (rv_warm if o.color in warm else rv_cool).append(asp)
    assert min(tr_warm) > max(tr_cool)
    assert max(rv_warm) < min(rv_cool)


def test_build_mixed_and_leakage_audit(tmp_path: Path):
    # Build synthetic cf/train, drops/train, and val_ood_forces
    cf_root = tmp_path / "cf"
    for variant, sp in (("original", 0.7), ("reverse", 0.7), ("half", 0.35),
                        ("double", 1.4), ("recolor", 0.7), ("elevation", 0.7)):
        eid = f"train_9901001_{variant}"
        d = cf_root / "train" / eid
        d.mkdir(parents=True)
        _mock_ep(eid=eid, split="train", speed=sp, seed=9901001).save(d / "meta.json")
        (d / "counterfactual.json").write_text(json.dumps({"family_id": "family_9901001", "variant": variant}))
    (cf_root / "train" / "index.jsonl").write_text(
        "".join(json.dumps({"episode_id": f"train_9901001_{v}"}) + "\n"
                for v in ("original", "reverse", "half", "double", "recolor", "elevation"))
    )

    drop_root = tmp_path / "drops"
    d = drop_root / "train" / "train_8000000"
    d.mkdir(parents=True)
    _mock_ep(eid="train_8000000", split="train", speed=0.0, scenario="drop", seed=8000000).save(d / "meta.json")
    (drop_root / "train" / "index.jsonl").write_text(json.dumps({"episode_id": "train_8000000"}) + "\n")

    summary = build_cf_mixed(cf_root, "train", 1, drop_root, "train", 1, tmp_path / "cf_mixed",
                             min_speed=0.25, max_speed=2.0)
    assert summary["n_episodes"] == 7
    assert summary["speed_min"] == pytest.approx(0.35)
    assert summary["speed_max"] == pytest.approx(1.4)

    # Disjoint val_ood_forces passes audit
    ood_dir = tmp_path / "val_ood_forces"
    for eid, sp, sd in (("val_ood_forces_2000000", 0.15, 2000000), ("val_ood_forces_2000001", 2.6, 2000001)):
        ed = ood_dir / eid
        ed.mkdir(parents=True)
        _mock_ep(eid=eid, split="val_ood_forces", speed=sp, seed=sd).save(ed / "meta.json")
    res = audit_dataset(tmp_path)
    assert res["ok"], res["errors"]

    # Inject a leaked strong speed (2.7 m/s >= ood_strong_min 2.6) in train -> audit MUST fail
    tr_dir = tmp_path / "train" / "train_0000001"
    tr_dir.mkdir(parents=True)
    _mock_ep(eid="train_0000001", split="train", speed=2.7, seed=1).save(tr_dir / "meta.json")
    res_bad = audit_dataset(tmp_path)
    assert not res_bad["ok"]
    assert any("STRONG FORCE LEAKAGE" in e for e in res_bad["errors"])

    # Also test weak force leakage (0.12 m/s <= ood_weak_max 0.15)
    tr_dir2 = tmp_path / "train" / "train_0000002"
    tr_dir2.mkdir(parents=True)
    _mock_ep(eid="train_0000002", split="train", speed=0.12, seed=2).save(tr_dir2 / "meta.json")
    res_bad2 = audit_dataset(tmp_path)
    assert not res_bad2["ok"]
    assert any("WEAK FORCE LEAKAGE" in e for e in res_bad2["errors"])


def test_kinematics_baselines_stopping_friction(tmp_path: Path):
    ep = _mock_ep()
    # Constant deceleration along +x: v0 = 1.0 m/s, a = -4.0 m/s^2 -> stops at t=0.25 s, x_stop = 0.125 m
    t = np.linspace(0.0, 1.0, 51)
    x = np.where(t <= 0.25, 1.0 * t - 2.0 * t ** 2, 0.125)
    pos = np.zeros((len(t), 2, 3))
    pos[:, 0, 0] = x
    pos[:, 0, 2] = 0.06
    pos[:, 1, 0] = 0.2
    pos[:, 1, 2] = 0.05
    np.savez_compressed(tmp_path / "traj.npz", t=t, pos=pos, quat=np.zeros((len(t), 2, 4)))
    assert "const_velocity_02" in BASELINES and "const_accel_02" in BASELINES
    cv_w = G.cam_to_world(const_velocity_02(ep, tmp_path), ep.camera.cam2world)
    ca_w = G.cam_to_world(const_accel_02(ep, tmp_path), ep.camera.cam2world)
    # Linear extrapolation overshoots badly (0.60 m), whereas friction-clamped const_accel stops right at 0.125 m!
    assert abs(cv_w[0, 0] - 0.60) < 1e-3
    assert abs(ca_w[0, 0] - 0.125) < 1e-3


def test_family_grouped_sampler(tmp_path: Path):
    samples = []
    for fid in ("fam_1", "fam_2"):
        for v in ("original", "reverse", "double"):
            d = tmp_path / f"{fid}_{v}"
            d.mkdir()
            (d / "counterfactual.json").write_text(json.dumps({"family_id": fid, "variant": v}))
            samples.append((d, _mock_ep(eid=f"{fid}_{v}"), "B"))
    order = list(FamilyGroupedSampler(samples, seed=0))
    assert len(order) == 6
    fams = [json.loads((samples[i][0] / "counterfactual.json").read_text())["family_id"] for i in order]
    # All 3 members of each family appear contiguously
    assert len(set(fams[:3])) == 1 and len(set(fams[3:])) == 1 and fams[0] != fams[3]


def test_idm_mean_and_median_aggregation():
    ep = _mock_ep()
    cands = [
        {"parsed": True, "objects": {"0": [0.0, 0.0, 1.0], "1": [0.2, 0.0, 1.0]},
         "extents": {"0": [0.08, 0.08, 0.12], "1": [0.06, 0.06, 0.10]},
         "on_table": {"0": True, "1": True}, "toppled": {"0": True, "1": False}},
        {"parsed": True, "objects": {"0": [0.2, 0.0, 1.0], "1": [0.2, 0.0, 1.0]},
         "extents": {"0": [0.08, 0.08, 0.12], "1": [0.06, 0.06, 0.10]},
         "on_table": {"0": True, "1": True}, "toppled": {"0": True, "1": False}},
        {"parsed": True, "objects": {"0": [1.0, 0.0, 1.0], "1": [0.2, 0.0, 1.0]},
         "extents": {"0": [0.08, 0.08, 0.12], "1": [0.06, 0.06, 0.10]},
         "on_table": {"0": False, "1": True}, "toppled": {"0": False, "1": False}},
    ]
    m_mean = aggregate_candidates(ep, cands, mode="mean")
    m_med = aggregate_candidates(ep, cands, mode="median")
    assert m_mean["objects"]["0"][0] == pytest.approx(0.4)
    assert m_med["objects"]["0"][0] == pytest.approx(0.2)
    assert m_mean["toppled"]["0"] is True and m_mean["on_table"]["0"] is True


def test_physion_auroc_and_mcnemar():
    assert _roc_auc([True, True, False, False], [2.0, 1.0, -1.0, -2.0]) == pytest.approx(1.0)
    assert _roc_auc([True, False, True, False], [0.0, 0.0, 0.0, 0.0]) == pytest.approx(0.5)
    ps = score_physion([
        {"scenario": "Support", "label": True, "pred": False, "yes_margin": 0.5},
        {"scenario": "Support", "label": False, "pred": False, "yes_margin": -0.5},
    ])
    # Greedy accuracy is 0.5 (always-no bias), but AUROC is 1.0!
    assert ps["overall"]["acc"] == pytest.approx(0.5)
    assert ps["overall"]["auroc"] == pytest.approx(1.0)

    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(10, 0) < 0.002
    rec_a = [{"id": str(i), "answer": "A", "pred": "A" if i < 10 else "B"} for i in range(20)]
    rec_b = [{"id": str(i), "answer": "A", "pred": "A" if i < 11 else "B"} for i in range(20)]
    comp = paired_real_comparison(rec_a, rec_b, benchmark="physbench", n_boot=500)
    assert comp["b_only_correct"] == 1 and comp["a_only_correct"] == 0
    assert comp["mcnemar_p"] == pytest.approx(1.0)
