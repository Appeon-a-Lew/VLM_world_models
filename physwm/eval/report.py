"""Unified PhysWM v2 evaluation report across ID, OOD, scenario, force-bucket, and counterfactual splits.

    python -m physwm.eval.report --data $WM/data_v2 \
        --splits val_id val_ood_forces val_ood_objects val_ood_config val_ood_tilt \
        --pred direct=$R/direct/pred.jsonl rollout=$R/rollout/pred.jsonl grpo=$R/grpo/pred.jsonl \
        --cf-split val_cf --out $R/report
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from physwm.eval.boxmetrics import summarize_boxes
from physwm.eval.counterfactual import analyze as analyze_cf, load_families, static_predictions
from physwm.eval.metrics import (load_predictions, per_object_rows, summarize)
from physwm.schema import Episode, load_split


def _fmt(v, spec="{:.3f}"):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return spec.format(v)


def _scenario_breakdown(preds: list[dict], episodes: dict[str, Episode]) -> dict[str, dict]:
    by_scen: dict[str, list[dict]] = defaultdict(list)
    for p in preds:
        if p.get("task") != "B":
            continue
        ep = episodes.get(p["episode_id"])
        if ep is None:
            continue
        by_scen[ep.scenario].extend(per_object_rows(p, ep))
    out = {}
    for scen, rows in sorted(by_scen.items()):
        t_rows = [r for r in rows if r["target"]]
        e = np.mean([r["err"] for r in t_rows]) if t_rows else float("nan")
        s = np.mean([r["err_static"] for r in t_rows]) if t_rows else float("nan")
        tp = [r["gt_toppled"] == r["pred_toppled"] for r in rows if r["pred_toppled"] is not None]
        ot = [r["gt_on_table"] == r["pred_on_table"] for r in rows if r["pred_on_table"] is not None]
        out[scen] = {
            "n_episodes": len(t_rows),
            "target_l2_m": float(e),
            "target_skill": float(1.0 - e / s) if s > 0 else float("nan"),
            "topple_acc": float(np.mean(tp)) if tp else float("nan"),
            "on_table_acc": float(np.mean(ot)) if ot else float("nan"),
        }
    return out


def _force_bucket_breakdown(preds: list[dict], episodes: dict[str, Episode]) -> dict[str, dict]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for p in preds:
        if p.get("task") != "B":
            continue
        ep = episodes.get(p["episode_id"])
        if ep is None or ep.action.type == "drop":
            continue
        b = "weak (<0.25)" if ep.action.speed < 0.25 else ("strong (>2.0)" if ep.action.speed > 2.0 else "in-range")
        buckets[b].extend(r for r in per_object_rows(p, ep) if r["target"])
    out = {}
    for b, rows in sorted(buckets.items()):
        e = float(np.mean([r["err"] for r in rows]))
        s = float(np.mean([r["err_static"] for r in rows]))
        out[b] = {"n": len(rows), "target_l2_m": e, "skill": float(1.0 - e / s) if s > 0 else float("nan")}
    return out


def main():
    ap = argparse.ArgumentParser(description="Unified PhysWM v2 report")
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--pred", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--cf-split", default=None, help="optional matched counterfactual split name")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    episodes = {ep.episode_id: ep for sp in args.splits for _, ep in load_split(args.data, sp)}
    methods = {}
    for item in args.pred:
        name, path = item.split("=", 1)
        preds = [p for p in load_predictions(path) if p.get("task") in ("A", "B", "N")]
        rows = summarize(preds, episodes)
        boxes = {(b["split"], b["task"]): b for b in summarize_boxes(preds, episodes)}
        for r in rows:
            b = boxes.get((r["split"], r["task"]))
            if b:
                r["iou"] = b["iou"]
                r["ext_l2"] = b["ext_l2"]
        methods[name] = {
            "summary": rows,
            "by_scenario": _scenario_breakdown(preds, episodes),
            "by_force_bucket": _force_bucket_breakdown(preds, episodes),
        }

    cf_results = None
    if args.cf_split:
        cf_items = load_split(args.data, args.cf_split)
        families = load_families(cf_items)
        cf_results = {"static": analyze_cf(families, static_predictions(families))}
        for item in args.pred:
            name, path = item.split("=", 1)
            cf_results[name] = analyze_cf(families, load_predictions(path))

    lines = ["# PhysWM v2 Evaluation Report", "", "## Task B Overview (Metres, Lower Error / Higher Skill Better)", "",
             "| Method | Split | Target L2 (m) | Skill | All L2 (m) | IoU | Topple Acc | Topple F1 | On-Table Acc | Missing |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, data in methods.items():
        for r in data["summary"]:
            if r["task"] != "B":
                continue
            lines.append(
                f"| {name} | {r['split']} | {_fmt(r['target_mean'])} | {_fmt(r['target_skill'], '{:+.2%}')} "
                f"| {_fmt(r['all_mean'])} | {_fmt(r.get('iou'))} | {_fmt(r['topple_acc'], '{:.1%}')} "
                f"| {_fmt(r['topple_f1'], '{:.2f}')} | {_fmt(r['on_table_acc'], '{:.1%}')} "
                f"| {_fmt(r['missing_rate'], '{:.1%}')} |"
            )

    lines += ["", "## By Physical Scenario (Task B)", "",
              "| Method | Scenario | Episodes | Target L2 (m) | Skill | Topple Acc | On-Table Acc |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name, data in methods.items():
        for scen, s in data["by_scenario"].items():
            lines.append(
                f"| {name} | {scen} | {s['n_episodes']} | {_fmt(s['target_l2_m'])} "
                f"| {_fmt(s['target_skill'], '{:+.2%}')} | {_fmt(s['topple_acc'], '{:.1%}')} "
                f"| {_fmt(s['on_table_acc'], '{:.1%}')} |"
            )

    if cf_results:
        lines += ["", "## Matched Counterfactuals (World-Frame Effect Error, m)", "",
                  "| Method | Reverse | Half | Double | Action Mean | Recolor (Inv) | Elevation (Inv) |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for name, res in cf_results.items():
            v = res["variants"]
            rev = v["reverse"]["target"]["effect_l2_m"]["mean"]
            hlf = v["half"]["target"]["effect_l2_m"]["mean"]
            dbl = v["double"]["target"]["effect_l2_m"]["mean"]
            rec = v["recolor"]["target"]["effect_l2_m"]["mean"]
            elv = v["elevation"]["target"]["effect_l2_m"]["mean"]
            act_mean = float(np.mean([rev, hlf, dbl]))
            lines.append(
                f"| {name} | {_fmt(rev)} | {_fmt(hlf)} | {_fmt(dbl)} | {_fmt(act_mean)} "
                f"| {_fmt(rec)} | {_fmt(elv)} |"
            )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(md)
    (out_dir / "report.json").write_text(json.dumps({"methods": methods, "counterfactual": cf_results}, indent=2))
    print(md)


if __name__ == "__main__":
    main()
