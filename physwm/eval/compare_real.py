"""Paired statistical comparison (exact McNemar test + paired bootstrap 95% CI)
for external video transfer evaluations (Physion / PhysBench).

Usage:
    python -m physwm.eval.compare_real --a base=physbench_eval/zeroshot_base.json \
        --b cf_grpo=physbench_eval/multiframe_cf_grpo_s0.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def exact_mcnemar_p(b_only: int, a_only: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (log-space safe for any n)."""
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    log2_n = n * math.log(0.5)
    lg_n1 = math.lgamma(n + 1)
    p_tail = sum(
        math.exp(lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log2_n)
        for i in range(k + 1)
    )
    return float(min(1.0, 2.0 * p_tail))


def paired_real_comparison(
    records_a: list[dict],
    records_b: list[dict],
    benchmark: str,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict:
    key_gt = "label" if benchmark == "physion" else "answer"
    map_a = {r["id"]: r for r in records_a}
    map_b = {r["id"]: r for r in records_b}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        raise ValueError("no overlapping clip IDs between prediction files")
    ca = np.array([map_a[i]["pred"] == map_a[i][key_gt] for i in common], dtype=float)
    cb = np.array([map_b[i]["pred"] == map_b[i][key_gt] for i in common], dtype=float)
    diff = cb - ca
    b_only = int(np.sum((cb == 1) & (ca == 0)))
    a_only = int(np.sum((ca == 1) & (cb == 0)))
    rng = np.random.default_rng(seed)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    ci = np.quantile(boots, [0.025, 0.975]).tolist()
    return {
        "n_clips": len(common),
        "acc_a": float(ca.mean()),
        "acc_b": float(cb.mean()),
        "delta_b_minus_a": float(diff.mean()),
        "delta_ci95": [float(ci[0]), float(ci[1])],
        "b_only_correct": b_only,
        "a_only_correct": a_only,
        "mcnemar_p": exact_mcnemar_p(b_only, a_only),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True, metavar="NAME=PATH")
    ap.add_argument("--b", required=True, metavar="NAME=PATH")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    name_a, path_a = args.a.split("=", 1)
    name_b, path_b = args.b.split("=", 1)
    da = json.loads(Path(path_a).read_text())
    db = json.loads(Path(path_b).read_text())
    if da["benchmark"] != db["benchmark"]:
        raise ValueError(f"benchmark mismatch: {da['benchmark']} vs {db['benchmark']}")
    res = {
        "benchmark": da["benchmark"],
        "a": name_a,
        "b": name_b,
        **paired_real_comparison(da["records"], db["records"], da["benchmark"], args.n_boot, args.seed),
    }
    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
