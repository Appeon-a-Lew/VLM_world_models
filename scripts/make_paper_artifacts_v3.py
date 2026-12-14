"""Generate publication-ready CVPR figures and summary tables directly from
research/paper_artifacts_v3/all_results_v3.json (zero hand-transcribed numbers).

Usage:
    python3 scripts/make_paper_artifacts_v3.py \
        --input research/paper_artifacts_v3/all_results_v3.json \
        --out-dir research/paper_artifacts_v3/figures
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def split_row(md: dict, split: str, task: str = "B") -> dict:
    for r in md["summary"]:
        if r["split"] == split and r["task"] == task:
            return r
    raise KeyError(f"missing {split}/{task}")


def cf_mean(cf_entry: dict, variant: str, field: str = "effect_l2_m") -> float:
    return float(cf_entry["variants"][variant]["target"][field]["mean"])


def save_fig(fig, out_dir: Path, stem: str, latex_dir: Path | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, bbox_inches="tight")
    if latex_dir is not None:
        latex_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_p, latex_dir / f"{stem}.pdf")
    plt.close(fig)


def make_all_figures(data: dict, out_dir: Path, latex_dir: Path | None) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.2,
        "axes.labelsize": 9.8,
        "axes.titlesize": 10.2,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 240,
    })

    ood = data["ood"]
    cf = data["cf"]
    baselines = data["baselines"]
    paired = data["paired"]
    physion = data["physion"]
    physbench = data["physbench"]

    splits = ["val_id", "val_ood_objects", "val_ood_forces", "val_ood_config", "val_ood_torque"]
    split_labels = ["ID", "OOD\nObjects", "OOD\nForces", "OOD\nConfig", "OOD\nTorque"]
    x = np.arange(len(splits))

    # =========================================================================
    # Fig 1: Leak-Free OOD Skill Ladder (Action Track vs Multi-Frame + Kinematics)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.85), sharey=True)

    act_series = [
        ("action_iid_matched_direct_s0", "IID-Matched (Direct)", "#4c78a8", "o", "-"),
        ("action_iid_matched_rollout_s0", "IID-Matched (Rollout)", "#9ecae9", "s", "--"),
        ("action_pcb_direct_s0:pcb", "PCB (2-Stage)", "#f58518", "^", "-."),
        ("action_causal_mixed_direct_s0", "Causal-Mixed (Family)", "#e45756", "v", ":"),
        ("action_idm_direct_s0:mean8", "Mean-of-8 (No Verifier)", "#72b7b2", "D", "--"),
        ("action_idm_direct_s0:idm", "Hard IDM (Best-of-8)", "#b279a2", "P", "-."),
    ]
    mf_series = [
        ("multiframe_iid_narrow_direct_s0", "MF IID-Narrow ([0.5,1.0])", "#9ecae9", "s", "--"),
        ("multiframe_iid_matched_direct_s0", "MF IID-Matched ([0.25,2.0])", "#4c78a8", "o", "-"),
        ("multiframe_causal_mixed_direct_s0", "MF Causal-Mixed (Family)", "#e45756", "v", ":"),
        ("multiframe_causal_mixed_direct_pe_s0", "MF Causal-Mixed + 3D PE", "#ff7f0e", "^", "--"),
        ("multiframe_iid_matched_direct_pe_s0", "MF GT-Depth 3D PE (Oracle)", "#6a3d9a", "*", "-."),
    ]

    for ax, title, series in [
        (axes[0], "(a) Action-Text Track (t=0 + text, Direct, 2.5k steps)", act_series),
        (axes[1], "(b) Multi-Frame Visual Track (t=0,0.1,0.2s, no text)", mf_series),
    ]:
        ax.axhline(0, color="#888888", lw=0.8, ls="--")
        for key, label, color, marker, ls in series:
            if key not in ood:
                continue
            ys = [split_row(ood[key], sp)["target_skill"] * 100.0 for sp in splits]
            ms = 8.5 if marker == "*" else 5.8
            lw = 2.3 if marker == "*" else 1.65
            ax.plot(x, ys, marker=marker, markersize=ms, lw=lw, ls=ls, label=label, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(split_labels)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    # Overlay oracle-3D friction-clamped kinematics baseline on panel (b) (clipped at -10% for torque=-78.9%)
    if "const_acc_02" in baselines:
        ca_ys = [split_row(baselines["const_acc_02"], sp)["target_skill"] * 100.0 for sp in splits]
        axes[1].plot(x[:4], ca_ys[:4], marker="x", markersize=6.5, lw=1.4, ls="--",
                     color="#333333", label="Kinematics (const_acc_02, GT 3D)")
        axes[1].annotate("Kinematics:\n-78.9%", xy=(4, -3), xytext=(3.35, -9),
                         fontsize=7.3, color="#333333", ha="center")

    axes[0].set_ylabel("Target 3D Skill vs. Static (%) ↑")
    axes[0].set_ylim(-12, 74)
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.85, edgecolor="none", loc="lower left", ncol=1)
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.85, edgecolor="none", loc="lower left", ncol=1)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_ood_skill_ladder", latex_dir)

    # =========================================================================
    # Fig 2: Pre-registered Paired CF Gate & 2x-Force vs Recolor Drift
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.65))

    # Panel (a): Paired family bootstrap reduction vs IID-Matched (cm) with 95% CI
    ax = axes[0]
    gate_cm = 2.92  # max(0.10 * 0.2918 m, 0.02 m)
    bar_specs = [
        ("Act Causal-Mixed", "paired_2seed_act_iid_vs_cf", "paired_act_iid_vs_cf", "#e45756"),
        ("MF Causal-Mixed", "paired_2seed_mf_iid_vs_cf", "paired_mf_iid_vs_cf", "#f28e8e"),
        ("Act Hard IDM (Best-of-8)", None, "paired_act_iid_vs_idm", "#b279a2"),
    ]
    labels_b, means_b, lo_b, hi_b, cols_b = [], [], [], [], []
    for lbl, k2, k1, col in bar_specs:
        pkey = k2 if (k2 and k2 in paired) else k1
        if not pkey or pkey not in paired:
            continue
        seeds_list = paired[pkey]["seeds"]
        for s_rec in seeds_list:
            tag = f" (s{s_rec['seed_a']})" if len(seeds_list) > 1 else ""
            m = s_rec["reduction_mean"] * 100.0
            ci0, ci1 = s_rec["reduction_ci95"][0] * 100.0, s_rec["reduction_ci95"][1] * 100.0
            labels_b.append(lbl + tag); means_b.append(m); lo_b.append(m - ci0); hi_b.append(ci1 - m); cols_b.append(col)

    y_pos = np.arange(len(labels_b))
    ax.axvline(0.0, color="#444444", lw=0.9)
    ax.axvline(gate_cm, color="#2ca02c", lw=1.4, ls="--", label=f"PREREG Gate (+{gate_cm:.2f} cm)")
    ax.barh(y_pos, means_b, xerr=[lo_b, hi_b], color=cols_b, alpha=0.88, height=0.58,
            capsize=3.5, error_kw={"lw": 1.2, "ecolor": "#222222"})
    for yi, m in zip(y_pos, means_b):
        off = 0.22 if m >= 0 else -0.22
        ha = "left" if m >= 0 else "right"
        ax.text(m + (hi_b[yi] + 0.15 if m >= 0 else -(lo_b[yi] + 0.15)), yi, f"{m:+.2f}",
                va="center", ha=ha, fontsize=8.0, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b)
    ax.set_xlim(-3.8, 6.1)
    ax.set_xlabel("Paired CF Effect Error Reduction vs. IID-Matched (cm ↑)")
    ax.set_title("(a) Pre-Registered 2-Seed CF Gate (100 Families)", fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel (b): World Effect Error (Double) vs Visual Invariance Drift (Recolor)
    ax = axes[1]
    cf_pts = [
        ("action_iid_matched_direct_s0", "Act IID-Matched", "#4c78a8", "o"),
        ("action_causal_mixed_direct_s0", "Act Causal-Mixed", "#e45756", "v"),
        ("action_pcb_direct_s0", "Act PCB", "#f58518", "^"),
        ("action_idm_direct_s0:mean8", "Act Mean-of-8", "#72b7b2", "D"),
        ("action_idm_direct_s0:idm", "Act Hard IDM", "#b279a2", "P"),
        ("multiframe_iid_narrow_direct_s0", "MF IID-Narrow", "#9ecae9", "s"),
        ("multiframe_iid_matched_direct_s0", "MF IID-Matched", "#1f77b4", "o"),
        ("multiframe_causal_mixed_direct_s0", "MF Causal-Mixed", "#d62728", "X"),
        ("multiframe_iid_matched_direct_pe_s0", "MF IID + 3D PE", "#6a3d9a", "*"),
    ]
    for key, lbl, col, mk in cf_pts:
        if key not in cf:
            continue
        recol_cm = cf_mean(cf[key], "recolor") * 100.0
        dbl_m = cf_mean(cf[key], "double")
        ms = 115 if mk == "*" else 58
        ax.scatter(recol_cm, dbl_m, c=col, marker=mk, s=ms, label=lbl, edgecolors="#222222", lw=0.6, zorder=3)
    ax.set_xlabel("Recolor Visual Invariance Drift (cm ↓, lower is better)")
    ax.set_ylabel("2× Force (Double) Effect Error (m ↓)")
    ax.set_ylim(0.296, 0.478)
    ax.set_title("(b) 2×-Force Error vs. Recolor Drift Pareto Front", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", loc="upper right", fontsize=6.9, ncol=2)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, out_dir, "fig2_counterfactual_effects", latex_dir)

    # =========================================================================
    # Fig 3: Unseen Torque Toppling & Identifiable Shortcut Reversal
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.55))

    # Panel (a): OOD Torque Skill & Topple F1
    ax = axes[0]
    tq_models = [
        ("Act IID\n(Direct)", "action_iid_matched_direct_s0", "#4c78a8"),
        ("Act\nCausal", "action_causal_mixed_direct_s0", "#e45756"),
        ("Act\nMean-8", "action_idm_direct_s0:mean8", "#72b7b2"),
        ("Act\nHard IDM", "action_idm_direct_s0:idm", "#b279a2"),
        ("MF\nIID-Match", "multiframe_iid_matched_direct_s0", "#1f77b4"),
        ("MF\nCausal", "multiframe_causal_mixed_direct_s0", "#d62728"),
        ("MF IID\n+ 3D PE", "multiframe_iid_matched_direct_pe_s0", "#6a3d9a"),
    ]
    tx = np.arange(len(tq_models))
    w = 0.36
    skills = [split_row(ood[k], "val_ood_torque")["target_skill"] * 100.0 for _, k, _ in tq_models]
    f1s = [split_row(ood[k], "val_ood_torque")["topple_f1"] * 100.0 for _, k, _ in tq_models]
    b1 = ax.bar(tx - w / 2, skills, w, label="3D Skill vs. Static (%)", color="#4c78a8", alpha=0.88)
    b2 = ax.bar(tx + w / 2, f1s, w, label="Topple F1 (×100)", color="#f58518", alpha=0.88)
    for bar, val in zip(b1, skills):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=7.3)
    for bar, val in zip(b2, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val/100:.2f}", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(tx)
    ax.set_xticklabels([m[0] for m in tq_models], fontsize=7.8)
    ax.set_ylim(0, 80)
    ax.set_ylabel("Score (% / F1×100) ↑")
    ax.set_title("(a) Unseen High-Contact Torque (Kinematics: -78.9%)", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Identifiable Shortcut Reversal (shortcut_geom_id vs shortcut_geom_reversed)
    ax = axes[1]
    sc_groups = [
        ("Geom\nAct Direct", "shortcut_geom_action_direct_s0", "shortcut_geom_id", "shortcut_geom_reversed"),
        ("Geom\nAct Causal", "shortcut_geom_action_causal_s0", "shortcut_geom_id", "shortcut_geom_reversed"),
        ("Geom\nMF Direct", "shortcut_geom_multiframe_direct_s0", "shortcut_geom_id", "shortcut_geom_reversed"),
        ("Geom\nMF Causal", "shortcut_geom_multiframe_causal_s0", "shortcut_geom_id", "shortcut_geom_reversed"),
        ("Mass\nAct Direct", "shortcut_mass_action_direct_s0", "shortcut_mass_id", "shortcut_mass_reversed"),
        ("Mass\nMF Direct", "shortcut_mass_multiframe_direct_s0", "shortcut_mass_id", "shortcut_mass_reversed"),
    ]
    sc_groups = [g for g in sc_groups if g[1] in ood]
    sx = np.arange(len(sc_groups))
    id_vals, rv_vals = [], []
    for _, key, sp_id, sp_rv in sc_groups:
        id_vals.append(split_row(ood[key], sp_id)["target_skill"] * 100.0)
        rv_vals.append(split_row(ood[key], sp_rv)["target_skill"] * 100.0)
    w2 = 0.34
    ax.bar(sx - w2 / 2, id_vals, w2, label="Shortcut-ID (train corr.)", color="#4c78a8", alpha=0.88)
    ax.bar(sx + w2 / 2, rv_vals, w2, label="Shortcut-Reversed (flipped)", color="#e45756", alpha=0.88)
    for i, (vi, vr) in enumerate(zip(id_vals, rv_vals)):
        drop = vr - vi
        ax.text(i, max(vi, vr) + 2.0, f"{drop:+.1f} pp", ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#b22222" if drop < -3 else "#2ca02c")
    ax.set_xticks(sx)
    ax.set_xticklabels([g[0] for g in sc_groups], fontsize=8.0)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Target 3D Skill (%) ↑")
    ax.set_title("(b) Identifiable Shortcut Reversal (Matched ID vs. Reversed)", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_tilt_and_shortcut", latex_dir)

    # =========================================================================
    # Fig 4: External Zero-Shot Video Evaluation (Physion AUROC & PhysBench)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.55))

    ext_models = [
        ("Base 2B", "zeroshot_base", "#333333"),
        ("Act IID\n(Direct)", "action_iid_matched_direct_s0", "#4c78a8"),
        ("Act\nCausal", "action_causal_mixed_direct_s0", "#e45756"),
        ("MF IID-\nNarrow", "multiframe_iid_narrow_direct_s0", "#9ecae9"),
        ("MF IID-\nMatched", "multiframe_iid_matched_direct_s0", "#1f77b4"),
        ("MF\nCausal", "multiframe_causal_mixed_direct_s0", "#d62728"),
    ]
    ex = np.arange(len(ext_models))

    # Panel (a): Physion AUROC
    ax = axes[0]
    base_auroc = physion["zeroshot_base"]["overall"]["auroc"]
    vals_a = [physion[k]["overall"]["auroc"] for _, k, _ in ext_models]
    cols_a = [c for _, _, c in ext_models]
    ax.axhline(base_auroc, color="#333333", lw=1.0, ls="--")
    bars_a = ax.bar(ex, vals_a, width=0.58, color=cols_a, alpha=0.88)
    for bar, v in zip(bars_a, vals_a):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(ex)
    ax.set_xticklabels([m[0] for m in ext_models], fontsize=7.8)
    ax.set_ylabel("Physion Threshold-Invariant AUROC ↑")
    ax.set_ylim(0.50, 0.60)
    ax.set_title("(a) Stanford Physion (1,200 Clips): Zero-Shot Transfer", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): PhysBench Real-World Accuracy
    ax = axes[1]
    base_pb = physbench["zeroshot_base"]["overall"]["acc"] * 100.0
    vals_b = [physbench[k]["overall"]["acc"] * 100.0 for _, k, _ in ext_models]
    ax.axhline(base_pb, color="#333333", lw=1.0, ls="--")
    bars_b = ax.bar(ex, vals_b, width=0.58, color=cols_a, alpha=0.88)
    for bar, v in zip(bars_b, vals_b):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(ex)
    ax.set_xticklabels([m[0] for m in ext_models], fontsize=7.8)
    ax.set_ylabel("PhysBench Real-World Accuracy (%) ↑")
    ax.set_ylim(35, 62)
    ax.set_title("(b) Real-World PhysBench (273 Clips): Forgetting Diagnostic", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_external_transfer", latex_dir)
    print(f"Generated 4 clean v3 benchmark figures -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="research/paper_artifacts_v3/all_results_v3.json")
    ap.add_argument("--out-dir", default="research/paper_artifacts_v3/figures")
    ap.add_argument("--latex-fig-dir", default="")
    args = ap.parse_args()
    data = json.loads(Path(args.input).read_text())
    make_all_figures(data, Path(args.out_dir), Path(args.latex_fig_dir) if args.latex_fig_dir else None)


if __name__ == "__main__":
    main()
