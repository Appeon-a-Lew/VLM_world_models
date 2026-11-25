"""Generate publication-ready CVPR figures, LaTeX tables, and unified RESULTS_V2.md
directly from PhysWM v2 evaluation JSONs (zero hand-transcribed numbers).

Usage (on Deucalion where matplotlib is available, or locally after syncing JSONs):
    python scripts/make_paper_artifacts.py \
        --runs-root "$WM/runs_v2" \
        --out-dir "$REPO_DIR/research/paper_artifacts"
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def load_all_runs(runs_root: Path) -> dict:
    """Collect OOD report.json, cf_report/counterfactual.json, Physion, and PhysBench."""
    ood: dict[str, dict] = {}
    cf: dict[str, dict] = {}
    for d in sorted(runs_root.iterdir()):
        if not d.is_dir():
            continue
        rep = _load_json(d / "report" / "report.json")
        if rep and rep.get("methods"):
            # Each arm's report.json has a single method entry; index by directory name
            mdata = next(iter(rep["methods"].values()))
            ood[d.name] = mdata
        cfj = _load_json(d / "cf_report" / "counterfactual.json")
        if cfj and cfj.get("methods"):
            for mname, mres in cfj["methods"].items():
                if mname != "static":
                    cf[d.name] = mres
                    break
            if "static" in cfj["methods"] and "static" not in cf:
                cf["static"] = cfj["methods"]["static"]

    physion = {}
    pdir = runs_root / "physion_eval"
    if pdir.exists():
        for fp in sorted(pdir.glob("*.json")):
            physion[fp.stem] = json.loads(fp.read_text())["summary"]

    physbench = {}
    bdir = runs_root / "physbench_eval"
    if bdir.exists():
        for fp in sorted(bdir.glob("*.json")):
            physbench[fp.stem] = json.loads(fp.read_text())["summary"]

    return {"ood": ood, "cf": cf, "physion": physion, "physbench": physbench}


def split_row(mdata: dict, split: str, task: str = "B") -> dict | None:
    for r in mdata.get("summary", []):
        if r.get("split") == split and r.get("task") == task:
            return r
    return None


def cf_val(cf_res: dict | None, variant: str, field: str = "effect_l2_m") -> float:
    if not cf_res:
        return float("nan")
    try:
        return float(cf_res["variants"][variant]["target"][field]["mean"])
    except Exception:
        return float("nan")


def multiseed_agg(ood: dict, prefix: str, split: str, metric: str) -> tuple[float, float, int]:
    vals = []
    for s in (0, 1, 2):
        k = f"{prefix}_s{s}"
        if k in ood:
            r = split_row(ood[k], split)
            if r and r.get(metric) is not None and not math.isnan(r[metric]):
                vals.append(float(r[metric]))
    if not vals:
        return float("nan"), float("nan"), 0
    return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), len(vals)


def make_figures(data: dict, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 220,
    })
    fig_dir.mkdir(parents=True, exist_ok=True)
    ood, cf, physion, physbench = data["ood"], data["cf"], data["physion"], data["physbench"]

    # --- Figure 1: OOD Skill Ladder (Action Track vs Multi-Frame Track) ---
    splits = ["val_id", "val_ood_objects", "val_ood_forces", "val_ood_config", "val_ood_tilt"]
    split_labels = ["ID", "OOD\nObjects", "OOD\nForces", "OOD\nConfig", "Unseen\nTilt"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    panels = [
        (axes[0], "(a) Action-Text Track (t=0 + text)", [
            ("action_direct_s0", "Direct (Naive SFT)", "#4c78a8", "o"),
            ("action_rollout_s0", "Rollout (Upright)", "#72b7b2", "s"),
            ("action_pcb_s0", "PCB (2-Stage Context)", "#f58518", "^"),
            ("action_idm_s0", "IDM (Best-of-8 Verifier)", "#b279a2", "D"),
            ("action_causal_mixed_s0", "Causal-Mixed (CF+Drop)", "#e45756", "*"),
            ("action_cf_grpo_mixed_s0", "CF-GRPO-Mixed (RL)", "#2ca02c", "P"),
        ]),
        (axes[1], "(b) Multi-Frame Visual Track (t=0,0.1,0.2s, no text)", [
            ("multiframe_direct_s0", "MF Direct", "#4c78a8", "o"),
            ("multiframe_rollout_s0", "MF Rollout", "#72b7b2", "s"),
            ("multiframe_causal_mixed_s0", "MF Causal-Mixed", "#e45756", "*"),
            ("multiframe_grpo_s0", "MF GRPO (Topple-F1 RL)", "#f58518", "^"),
            ("multiframe_cf_grpo_mixed_s0", "MF CF-GRPO-Mixed", "#2ca02c", "P"),
        ]),
    ]
    x = np.arange(len(splits))
    for ax, title, series in panels:
        ax.axhline(0, color="#888888", lw=0.8, ls="--")
        for key, label, color, marker in series:
            if key not in ood:
                continue
            ys = [split_row(ood[key], sp)["target_skill"] * 100.0 for sp in splits]
            ax.plot(x, ys, marker=marker, markersize=6.5 if marker != "*" else 8.5,
                    lw=1.9, label=label, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(split_labels)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, loc="lower left")
    axes[0].set_ylabel("Target 3D Skill vs. Static (%) ↑")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_ood_skill_ladder.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_ood_skill_ladder.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Matched Counterfactual Interventions & Invariance ---
    cf_models = [
        ("static", "Static", "#bbbbbb"),
        ("action_direct_s0", "Act Direct", "#4c78a8"),
        ("action_pcb_s0", "Act PCB", "#f58518"),
        ("action_causal_s0", "Act Causal", "#e45756"),
        ("action_causal_mixed_s0", "Act Causal-Mix", "#c43c3b"),
        ("multiframe_direct_s0", "MF Direct", "#72b7b2"),
        ("multiframe_causal_s0", "MF Causal", "#2ca02c"),
        ("multiframe_causal_mixed_s0", "MF Causal-Mix", "#1b7837"),
    ]
    cf_models = [m for m in cf_models if m[0] in cf]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.3, 1.0]})
    act_vars = ["reverse", "half", "double"]
    x1 = np.arange(len(act_vars))
    w = 0.8 / max(1, len(cf_models))
    for i, (key, label, col) in enumerate(cf_models):
        vals = [cf_val(cf[key], v) for v in act_vars]
        ax1.bar(x1 + (i - len(cf_models) / 2 + 0.5) * w, vals, width=w, label=label, color=col)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["Reverse\n(−1× push)", "Half\n(0.5× push)", "Double\n(2× push)"])
    ax1.set_ylabel("World Effect Error (m) ↓")
    ax1.set_title("(a) Interventional Effect Error", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    inv_models = [m for m in cf_models if m[0] != "static"]
    for extra in [("action_grpo_s0", "Act GRPO", "#b279a2"), ("multiframe_grpo_s0", "MF GRPO", "#9467bd")]:
        if extra[0] in cf:
            inv_models.append(extra)
    inv_vars = ["recolor", "elevation"]
    x2 = np.arange(len(inv_vars))
    w2 = 0.8 / max(1, len(inv_models))
    for i, (key, label, col) in enumerate(inv_models):
        vals = [cf_val(cf[key], v) * 100.0 for v in inv_vars]
        ax2.bar(x2 + (i - len(inv_models) / 2 + 0.5) * w2, vals, width=w2, label=label, color=col)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Recolor\n(appearance)", "Elevation\n(viewpoint)"])
    ax2.set_ylabel("Invariance Drift (cm) ↓")
    ax2.set_title("(b) Visual & Viewpoint Invariance", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    # Unified deduplicated legend across both panels (includes Act GRPO & MF GRPO from ax2)
    seen = {}
    for ax in (ax1, ax2):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen[l] = h
    fig.legend(list(seen.values()), list(seen.keys()), loc="upper center", ncol=5,
               frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fig_dir / "fig2_counterfactual_effects.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_counterfactual_effects.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Unseen Tilt Topple F1 + Shortcut-Reversed ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6))
    tilt_models = [
        ("action_direct_s0", "Act\nDirect", "#4c78a8"),
        ("action_pcb_s0", "Act\nPCB", "#f58518"),
        ("action_idm_s0", "Act\nIDM", "#b279a2"),
        ("multiframe_rollout_s0", "MF\nRollout", "#72b7b2"),
        ("multiframe_direct_s0", "MF\nDirect", "#1f77b4"),
        ("multiframe_grpo_s0", "MF\nGRPO", "#2ca02c"),
    ]
    tilt_models = [m for m in tilt_models if m[0] in ood]
    xt = np.arange(len(tilt_models))
    f1s = [split_row(ood[k], "val_ood_tilt")["topple_f1"] for k, _, _ in tilt_models]
    bars = ax1.bar(xt, f1s, color=[c for _, _, c in tilt_models], width=0.6)
    for b, v in zip(bars, f1s):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(xt)
    ax1.set_xticklabels([lbl for _, lbl, _ in tilt_models])
    ax1.set_ylim(0, 0.80)
    ax1.set_ylabel("Unseen Table-Tilt Topple F1 ↑")
    ax1.set_title("(a) Zero-Shot Action Generalization (Unseen Tilt)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    sc_models = [
        ("shortcut_action_rollout_s0", "Act Rollout"),
        ("shortcut_action_direct_s0", "Act Direct"),
        ("shortcut_multiframe_rollout_s0", "MF Rollout\n(0.2s motion)"),
    ]
    sc_models = [m for m in sc_models if m[0] in ood]
    xs = np.arange(len(sc_models))
    id_sk = [split_row(ood[k], "val_id")["target_skill"] * 100.0 for k, _ in sc_models]
    rv_sk = [split_row(ood[k], "shortcut_reversed")["target_skill"] * 100.0 for k, _ in sc_models]
    ax2.bar(xs - 0.18, id_sk, width=0.35, label="Random Color–Mass (val_id)", color="#4c78a8")
    ax2.bar(xs + 0.18, rv_sk, width=0.35, label="Shortcut-Reversed", color="#e45756")
    for i, (v1, v2) in enumerate(zip(id_sk, rv_sk)):
        ax2.text(i - 0.18, v1 + 0.8, f"{v1:.1f}%", ha="center", fontsize=8)
        ax2.text(i + 0.18, v2 + 0.8, f"{v2:.1f}%", ha="center", fontsize=8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl in sc_models])
    ax2.set_ylim(0, 54)
    ax2.set_ylabel("Target 3D Skill vs. Static (%) ↑")
    ax2.set_title("(b) Color–Mass Shortcut Reversal (Proposal Q3)", fontweight="bold")
    ax2.legend(frameon=False, loc="upper left")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_tilt_and_shortcut.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_tilt_and_shortcut.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Zero-Shot External Transfer (Stanford Physion + Real-World PhysBench) ---
    tr_order = [
        ("zeroshot_base", "Base\n2B", "#666666"),
        ("action_direct_s0", "Act\nDirect", "#4c78a8"),
        ("action_rollout_s0", "Act\nRollout", "#72b7b2"),
        ("action_pcb_s0", "Act\nPCB", "#f58518"),
        ("action_causal_s0", "Act\nCausal", "#e45756"),
        ("action_causal_mixed_s0", "Act\nC-Mix", "#c43c3b"),
        ("multiframe_direct_s0", "MF\nDirect", "#1f77b4"),
        ("multiframe_causal_s0", "MF\nCausal", "#2ca02c"),
    ]
    for extra in [("action_cf_grpo_s0", "Act\nCF-RL", "#9467bd"), ("multiframe_grpo_s0", "MF\nGRPO", "#8c564b")]:
        if extra[0] in physion and extra[0] in physbench:
            tr_order.append(extra)
    tr_order = [m for m in tr_order if m[0] in physion]
    if tr_order:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6))
        x = np.arange(len(tr_order))
        p_acc = [physion[k]["overall"]["acc"] * 100.0 for k, _, _ in tr_order]
        bars1 = ax1.bar(x, p_acc, color=[c for _, _, c in tr_order], width=0.65)
        ax1.axhline(50.0, color="#999999", ls=":", lw=1.0, label="Chance (50%)")
        if "zeroshot_base" in physion:
            ax1.axhline(physion["zeroshot_base"]["overall"]["acc"] * 100.0, color="#333333", ls="--", lw=0.9)
        for b, v in zip(bars1, p_acc):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=7.8)
        ax1.set_xticks(x)
        ax1.set_xticklabels([l for _, l, _ in tr_order])
        ax1.set_ylim(45, 58)
        ax1.set_ylabel("Accuracy (%) ↑")
        ax1.set_title("(a) Stanford Physion (1,200 3D Clips)", fontweight="bold")
        ax1.grid(axis="y", alpha=0.25)

        b_order = [m for m in tr_order if m[0] in physbench]
        xb = np.arange(len(b_order))
        b_acc = [physbench[k]["overall"]["acc"] * 100.0 for k, _, _ in b_order]
        bars2 = ax2.bar(xb, b_acc, color=[c for _, _, c in b_order], width=0.65)
        ax2.axhline(25.0, color="#999999", ls=":", lw=1.0, label="Chance (25%)")
        if "zeroshot_base" in physbench:
            ax2.axhline(physbench["zeroshot_base"]["overall"]["acc"] * 100.0, color="#333333", ls="--", lw=0.9)
        for b, v in zip(bars2, b_acc):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", fontsize=7.8)
        ax2.set_xticks(xb)
        ax2.set_xticklabels([l for _, l, _ in b_order])
        ax2.set_ylim(30, 58)
        ax2.set_ylabel("4-Way MCQ Accuracy (%) ↑")
        ax2.set_title("(b) PhysBench Real-World Videos (273 Clips)", fontweight="bold")
        ax2.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_external_transfer.pdf", bbox_inches="tight")
        fig.savefig(fig_dir / "fig4_external_transfer.png", bbox_inches="tight")
        plt.close(fig)


def write_summary_md(data: dict, out_path: Path) -> None:
    ood, cf, physion, physbench = data["ood"], data["cf"], data["physion"], data["physbench"]
    splits = ["val_id", "val_ood_objects", "val_ood_forces", "val_ood_config", "val_ood_tilt"]

    lines = ["# PhysWM v2 Complete Experimental Summary", ""]
    lines += ["## 1. All Completed Runs — OOD Skill (%) & Topple F1", "",
              "| Run | ID Skill (L2) | Objects Skill | Forces Skill (F1) | Config Skill | Tilt Skill (F1) |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in sorted(ood):
        if name.startswith("shortcut_"):
            continue
        r_id = split_row(ood[name], "val_id")
        r_ob = split_row(ood[name], "val_ood_objects")
        r_fo = split_row(ood[name], "val_ood_forces")
        r_co = split_row(ood[name], "val_ood_config")
        r_ti = split_row(ood[name], "val_ood_tilt")
        if not r_id:
            continue
        def _sk(r): return f"{r['target_skill']*100:+.1f}%" if r else "—"
        def _f1(r): return f"{r['topple_f1']:.2f}" if r and not math.isnan(r["topple_f1"]) else "—"
        lines.append(
            f"| {name} | {_sk(r_id)} ({r_id['target_mean']:.3f}m) | {_sk(r_ob)} "
            f"| {_sk(r_fo)} ({_f1(r_fo)}) | {_sk(r_co)} | {_sk(r_ti)} ({_f1(r_ti)}) |"
        )

    lines += ["", "## 2. Multi-Seed Aggregation (Mean ± SD across Seeds 0, 1, 2)", "",
              "| Arm | N | ID Skill | Objects Skill | Forces Skill | Config Skill | Tilt Skill |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for prefix in ["action_direct", "action_causal_mixed", "multiframe_direct", "multiframe_causal_mixed"]:
        cells = []
        n_found = 0
        for sp in splits:
            m, sd, n = multiseed_agg(ood, prefix, sp, "target_skill")
            n_found = max(n_found, n)
            cells.append(f"{m*100:+.1f} ± {sd*100:.1f}%" if n > 1 else (f"{m*100:+.1f}%" if n == 1 else "—"))
        if n_found:
            lines.append(f"| {prefix} | {n_found} | " + " | ".join(cells) + " |")

    lines += ["", "## 3. Matched Counterfactuals (World Effect Error, m)", "",
              "| Run | Reverse | Half | Double | Recolor (cm) | Elevation (cm) |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in ["static"] + sorted(k for k in cf if k != "static"):
        if name not in cf:
            continue
        lines.append(
            f"| {name} | {cf_val(cf[name],'reverse'):.3f} | {cf_val(cf[name],'half'):.3f} "
            f"| {cf_val(cf[name],'double'):.3f} | {cf_val(cf[name],'recolor')*100:.2f} "
            f"| {cf_val(cf[name],'elevation')*100:.2f} |"
        )

    lines += ["", "## 4. Shortcut-Reversed Experiment", "",
              "| Run | val_id Skill (F1) | shortcut_reversed Skill (F1) | Drop (pp) |",
              "|---|---:|---:|---:|"]
    for name in sorted(k for k in ood if k.startswith("shortcut_")):
        r_id = split_row(ood[name], "val_id")
        r_rv = split_row(ood[name], "shortcut_reversed")
        if r_id and r_rv:
            drop = (r_rv["target_skill"] - r_id["target_skill"]) * 100.0
            lines.append(
                f"| {name} | {r_id['target_skill']*100:+.1f}% ({r_id['topple_f1']:.2f}) "
                f"| {r_rv['target_skill']*100:+.1f}% ({r_rv['topple_f1']:.2f}) | {drop:+.1f} pp |"
            )

    if physion:
        lines += ["", "## 5. Zero-Shot External Transfer (Stanford Physion & Real-World PhysBench)", "",
                  "| Model | Physion Acc (F1) | Physion Support | Physion Collide | PhysBench Real Acc | PhysBench Dyn | PhysBench Rel |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        all_m = sorted(set(physion) | set(physbench))
        for m in all_m:
            p = physion.get(m)
            b = physbench.get(m)
            p_str = f"{p['overall']['acc']*100:.1f}% ({p['overall']['f1']:.2f})" if p else "—"
            p_sup = f"{p['by_scenario'].get('Support',{}).get('acc',0)*100:.1f}%" if p else "—"
            p_col = f"{p['by_scenario'].get('Collide',{}).get('acc',0)*100:.1f}%" if p else "—"
            b_str = f"{b['overall']['acc']*100:.1f}%" if b else "—"
            b_dyn = f"{b['by_scenario'].get('dynamics',{}).get('acc',0)*100:.1f}%" if b else "—"
            b_rel = f"{b['by_scenario'].get('relationships',{}).get('acc',0)*100:.1f}%" if b else "—"
            lines.append(f"| {m} | {p_str} | {p_sup} | {p_col} | {b_str} | {b_dyn} | {b_rel} |")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Generate CVPR figures and summary tables from PhysWM v2 runs")
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_all_runs(Path(args.runs_root))
    (out_dir / "all_results.json").write_text(json.dumps(data, indent=2))
    write_summary_md(data, out_dir / "RESULTS_V2.md")
    if not args.no_figures:
        make_figures(data, out_dir / "figures")
    print(f"Wrote {out_dir / 'RESULTS_V2.md'} and figures to {out_dir / 'figures'}")


if __name__ == "__main__":
    main()
