"""Unit tests for PhysWM v2 upright geometry, rollout/direct/PCB/CF parsing, GRPO reward,
toppling metrics, real-video parsers, and stack/drop/shortcut sampling (no MuJoCo required)."""

from __future__ import annotations

import json
import numpy as np

from physwm import geometry as G
from physwm.eval.metrics import summarize
from physwm.eval.real_video import parse_ssv2_answer, parse_yes_no, score_physion, score_ssv2
from physwm.schema import Action, Camera, Episode, ObjectSpec, ObjectState
from physwm.sim.scene import load_config, sample_objects
from physwm.vlm.context import action_context
from physwm.vlm.grpo import compute_physics_reward
from physwm.vlm.parse import parse_direct, parse_pcb_context, parse_rollout
from physwm.vlm.prompts import (CTX_TASK, cf_prompt_text, prompt_text, target_text)


def _mock_episode(scenario="push", elev_deg=45.0, toppled_t1=True, on_table_t1=True) -> Episode:
    el = np.radians(elev_deg)
    az = np.radians(-90.0)
    dist = 1.1
    eye = dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    T = G.look_at(eye, np.zeros(3))
    K = G.intrinsics_from_fovy(50.0, 448, 448)
    cam = Camera(448, 448, K.tolist(), T.tolist(), 50.0, -90.0, elev_deg, dist)
    objs = [
        ObjectSpec(0, "red box", "box", "red", [0.85, 0.12, 0.12, 1.0],
                   [0.04, 0.04, 0.06], 0.3, 600.0, 0.45),
        ObjectSpec(1, "blue cylinder", "cylinder", "blue", [0.15, 0.3, 0.85, 1.0],
                   [0.03, 0.03, 0.05], 0.2, 500.0, 0.45),
    ]
    if scenario == "drop":
        action = Action("drop", 0, "down", [0.0, 0.0, -1.0], 0.0, 0.0,
                        "Drop the red box from 0.20 m above the blue cylinder.", drop_height_m=0.20)
    else:
        action = Action("push", 0, "right", [1.0, 0.0, 0.0], 0.3, 1.0,
                        "Push the red box to the right with an impulse of 0.3 N·s.")
    s0 = [
        ObjectState([0.0, 0.0, 0.06], [1, 0, 0, 0], False, True),
        ObjectState([0.15, 0.0, 0.05], [1, 0, 0, 0], False, True),
    ]
    s25 = [
        ObjectState([0.12, 0.0, 0.06], [1, 0, 0, 0], False, True),
        ObjectState([0.15, 0.0, 0.05], [1, 0, 0, 0], False, True),
    ]
    s50 = [
        ObjectState([0.20, 0.0, 0.06], [1, 0, 0, 0], toppled_t1, on_table_t1),
        ObjectState([0.18, 0.0, 0.05], [1, 0, 0, 0], False, True),
    ]
    s100 = [
        ObjectState([0.25, 0.0, 0.04 if toppled_t1 else 0.06], [0.7, 0.7, 0, 0], toppled_t1, on_table_t1),
        ObjectState([0.20, 0.0, 0.05], [1, 0, 0, 0], False, True),
    ]
    return Episode(
        episode_id="val_id_0000001", split="val_id", config="v2_train", seed=1,
        table_half_size=[0.5, 0.35], objects=objs, camera=cam, action=action,
        times=[0.0, 0.1, 0.2, 0.25, 0.5, 1.0],
        states=[s0, s0, s0, s25, s50, s100],
        views=[cam], frame_times=[0.0, 0.1, 0.2, 1.0], scenario=scenario,
    )


def test_upright_frame_invariance_and_roundtrip():
    ep_low = _mock_episode(elev_deg=20.0)
    ep_high = _mock_episode(elev_deg=70.0)
    R_low = G.ego_rotation(ep_low.camera.cam2world)
    R_high = G.ego_rotation(ep_high.camera.cam2world)
    np.testing.assert_allclose(R_low.T @ R_low, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R_low), 1.0)
    # Same azimuth, different elevation -> identical upright rotation!
    np.testing.assert_allclose(R_low, R_high, atol=1e-12)

    dp_world = np.array([[0.25, 0.10, -0.30]])
    dp_ego = G.world_delta_to_ego(dp_world, ep_low.camera.cam2world)
    np.testing.assert_allclose(G.ego_delta_to_world(dp_ego, ep_low.camera.cam2world), dp_world, atol=1e-12)
    # Horizontal motion along world +x (= camera right at az=-90) maps to ego +x with dz=0
    dp_horiz = G.world_delta_to_ego(np.array([0.4, 0.0, 0.0]), ep_high.camera.cam2world)
    np.testing.assert_allclose(dp_horiz, [0.4, 0.0, 0.0], atol=1e-12)
    # Cam <-> ego roundtrip
    dp_cam = G.ego_delta_to_cam(dp_ego, ep_high.camera.cam2world)
    np.testing.assert_allclose(G.cam_delta_to_ego(dp_cam, ep_high.camera.cam2world), dp_ego, atol=1e-12)


def test_rollout_and_direct_roundtrip():
    ep = _mock_episode(toppled_t1=True, on_table_t1=False)
    for style in ("rollout", "direct"):
        p = prompt_text(ep, "B", style=style)
        t = target_text(ep, "B", style=style)
        assert "red box" in p
        parsed = parse_rollout(t, ep) if style == "rollout" else parse_direct(t, ep)
        assert parsed["parsed"]
        gt1 = G.world_to_cam([s.pos for s in ep.state_at(1.0)], ep.camera.cam2world)
        for i in range(len(ep.objects)):
            np.testing.assert_allclose(parsed["objects"][str(i)], gt1[i], atol=3e-3)
        assert parsed["toppled"]["0"] is True
        assert parsed["on_table"]["0"] is False


def test_pcb_context_and_drop_support():
    ep_drop = _mock_episode(scenario="drop")
    ctx = action_context(ep_drop)
    assert ctx["direction"] == "down" and ctx["edge_distance_m"] is None
    t_c = target_text(ep_drop, CTX_TASK, style="rollout")
    parsed_c = parse_pcb_context(t_c)
    assert parsed_c is not None and "support" in parsed_c and "action_context" in parsed_c
    # Paired CF prompt builds cleanly
    p_cf = cf_prompt_text(_mock_episode(), _mock_episode(elev_deg=70.0), "elevation", style="rollout")
    assert "Counterfactual intervention (elevation)" in p_cf


def test_grpo_physics_reward_ordering():
    ep = _mock_episode(toppled_t1=True, on_table_t1=True)
    gt_txt = target_text(ep, "B", style="rollout")
    r_gt, info_gt = compute_physics_reward(gt_txt, ep, style="rollout")
    assert info_gt["parsed"] == 1.0
    assert info_gt["topple_acc"] == 1.0
    assert info_gt["target_err"] < 0.01

    # Perturbed prediction with wrong topple flag and shifted delta gets strictly lower reward
    bad = json.loads(gt_txt)
    bad["steps"]["1"][0]["delta"] = [-0.5, 0.0, 0.0]
    bad["steps"]["1"][0]["toppled"] = False
    r_bad, _ = compute_physics_reward(json.dumps(bad), ep, style="rollout")
    r_garbage, _ = compute_physics_reward("not json", ep, style="rollout")
    assert r_gt > r_bad > r_garbage

    # Counterfactual GRPO anchor: invariance penalty when variant prediction drifts from original
    gt_pos_w = np.asarray(ep.state_at(1.0)[0].pos, dtype=float)
    anchor_inv = {"orig_pred_world": gt_pos_w, "gt_delta_world": np.zeros(3)}
    r_cf_good, info_cf_good = compute_physics_reward(gt_txt, ep, style="rollout", cf_anchor=anchor_inv)
    r_cf_bad, info_cf_bad = compute_physics_reward(json.dumps(bad), ep, style="rollout", cf_anchor=anchor_inv)
    assert info_cf_good["cf_err"] < 0.01
    assert info_cf_bad["cf_err"] > 0.3
    assert r_cf_good > r_cf_bad


def test_toppling_metrics_and_real_video():
    ep = _mock_episode(toppled_t1=True, on_table_t1=False)
    t = target_text(ep, "B", style="rollout")
    parsed = parse_rollout(t, ep)
    pred = {"episode_id": ep.episode_id, "task": "B", "parsed": True,
            "objects": parsed["objects"], "toppled": parsed["toppled"], "on_table": parsed["on_table"]}
    rows = summarize([pred], {ep.episode_id: ep})
    assert len(rows) == 1
    assert rows[0]["topple_acc"] == 1.0
    assert rows[0]["topple_f1"] == 1.0
    assert rows[0]["on_table_acc"] == 1.0

    # Real-video parsers & scorers
    assert parse_yes_no('{"answer": "yes"}') is True
    assert parse_yes_no('No, it stays upright.') is False
    assert parse_ssv2_answer('{"direction": "left", "falls": true}') == ("left", True)
    ps = score_physion([{"scenario": "support", "label": True, "pred": True},
                        {"scenario": "support", "label": False, "pred": False}])
    assert ps["overall"]["acc"] == 1.0
    ss = score_ssv2([{"direction": "left", "falls": True, "pred_direction": "left", "pred_falls": True}])
    assert ss["direction_acc"] == 1.0 and ss["falls_acc"] == 1.0


def test_v2_scene_sampling_stack_drop_and_shortcut():
    cfg = load_config("configs/sim_v2_train.yaml")
    rng = np.random.default_rng(42)
    stack_objs = sample_objects(rng, cfg, scenario="stack")
    assert len(stack_objs) >= 2
    # Stacked block 1 sits on top of block 0
    assert stack_objs[1].pos[2] > stack_objs[0].pos[2] + stack_objs[0].half_extents[2]

    drop_objs = sample_objects(rng, cfg, scenario="drop")
    assert sum(o.is_dropped for o in drop_objs) == 1
    dropped = next(o for o in drop_objs if o.is_dropped)
    assert dropped.pos[2] > dropped.half_extents[2] + 0.10

    cfg_tr = load_config("configs/sim_v2_shortcut_train.yaml")
    cfg_rv = load_config("configs/sim_v2_shortcut_reversed.yaml")
    # Verify shortcut color-density maps are inverted
    assert cfg_tr["objects"]["color_density_map"]["red"][0] > cfg_tr["objects"]["color_density_map"]["blue"][1]
    assert cfg_rv["objects"]["color_density_map"]["red"][1] < cfg_rv["objects"]["color_density_map"]["blue"][0]
