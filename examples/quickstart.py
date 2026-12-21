#!/usr/bin/env python3
"""End-to-end quickstart for interaudit: generates examples/toy_ablation_demo.csv and runs
the 5-step ablation ladder, augmented kernel test, multi-feature conditional scan, and Power Atlas.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from interaudit import (
    build_augmented_null,
    min_detectable_r,
    orthonormal_basis,
    quadratic_kernel_test,
    run_ablation_ladder,
    scan_pairs_with_pruning,
)


def make_toy_dataset(out_csv: Path, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 360
    lineages = np.array(["Skin", "Bowel", "Lung", "Breast", "Blood", "CNS"])
    lin = rng.choice(lineages, size=n, p=[0.18, 0.17, 0.22, 0.18, 0.15, 0.10])
    sex = rng.choice(["Male", "Female"], size=n)
    tmb = np.exp(rng.normal(2.2, 0.9, size=n))
    msi = np.where(tmb > np.quantile(tmb, 0.92), rng.uniform(22, 45, size=n), rng.uniform(0.5, 6.0, size=n))

    # Driver vs passenger mutation contrast (M2)
    braf_drv = (rng.random(n) < np.where(lin == "Skin", 0.55, np.where(lin == "Bowel", 0.20, 0.04))).astype(int)
    braf_all = np.maximum(braf_drv, (rng.random(n) < 0.04 * (tmb > np.median(tmb))).astype(int))
    egfr_expr = rng.normal(0.0, 1.0, size=n) + np.where(lin == "Bowel", 0.9, np.where(lin == "Skin", -0.8, 0.0))

    # Response 1: Genuine BRAF x EGFR resistance interaction (survives L0 -> L4)
    sd_het = np.where(braf_drv > 0, 1.8, 0.5)
    y_true = (
        0.85
        - 0.40 * braf_drv
        + 0.05 * egfr_expr
        + 0.25 * (braf_drv * egfr_expr)
        + 0.05 * (lin == "Bowel")
        + rng.normal(0.0, 0.18 * sd_het)
    )

    # Response 2: Pure M4 heteroscedastic outlier artifact (L0 extreme -> collapses at L4!)
    map3k8_expr = rng.normal(0.0, 1.0, size=n)
    # Two extreme high-leverage outlier lines inside the high-variance BRAF-mutant stratum
    braf_idx = np.flatnonzero(braf_drv == 1)
    outliers = braf_idx[:2]
    map3k8_expr[outliers] = [4.6, 4.9]
    y_m4 = 0.85 - 0.35 * braf_drv + rng.normal(0.0, 0.22 * sd_het)
    y_m4[outliers] += 0.95

    df = pd.DataFrame({
        "model_id": [f"TOY_{i:04d}" for i in range(n)],
        "lineage": lin,
        "sex": sex,
        "TMB": np.round(tmb, 3),
        "MSI": np.round(msi, 2),
        "BRAF_all_nonsyn": braf_all,
        "BRAF_driver": braf_drv,
        "EGFR_expr": np.round(egfr_expr, 4),
        "MAP3K8_expr": np.round(map3k8_expr, 4),
        "AUC_true_inter": np.round(y_true, 4),
        "AUC_m4_artifact": np.round(y_m4, 4),
    })
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def print_checklist(title: str, rep) -> None:
    print(f"\n=== Six-Point Reporting Checklist: {title} ===")
    print(f"  1. Counts & variance ratio : n={rep.n}, nA={rep.nA}, sigma2_mut/wt={rep.var_ratio_mut_wt:.2f}x")
    print(f"  2. Driver/TMB/Sex (L2)     : L0_p={rep.L0_p:.2e} -> L2_p={rep.L2_p:.2e} | flags='{rep.flags}'")
    print(f"  3. Nonlinear mains (L3)    : L3_t={rep.L3_t:+.2f} (p={rep.L3_p:.2e})")
    print(
        f"  4. Primary HC4 + Sens.     : L4_p_hc4={rep.L4_p_hc4:.4f} (t_hc4={rep.L4_t_hc4:+.2f}), "
        f"p_wb_hc3={rep.L4_p_wb_hc3:.4f}, p_hc2_bm={rep.L4_p_hc2_bm:.4f}, "
        f"p_drop3_hc4={rep.L4_p_drop3_hc4:.4f}, p_INT_hc4={rep.L4_int_p_hc4:.4f}"
    )
    print(
        f"  5. Variance decomposition  : R2_single={rep.r2_best_single:.3f}, "
        f"R2_add={rep.r2_additive:.3f}, Delta_R2_inter={rep.delta_r2_inter:.3f}, MDE_80={rep.mde_80:.3f} ({rep.mde_unit})"
    )
    print(f"  6. Verdict                 : collapse_step={rep.collapse_step} | survived_L4={rep.survived_L4}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    toy_csv = root / "examples" / "toy_ablation_demo.csv"
    df = make_toy_dataset(toy_csv)
    print(f"[quickstart] Wrote {len(df)} synthetic models to {toy_csv}")

    # 1) Five-step ablation: Genuine interaction vs M4 heteroscedastic outlier artifact
    rep_true = run_ablation_ladder(
        y=df["AUC_true_inter"].to_numpy(),
        A_raw=df["BRAF_all_nonsyn"].to_numpy(),
        B_raw=df["EGFR_expr"].to_numpy(),
        a_bin=True, b_bin=False,
        lineage=df["lineage"].to_numpy(),
        A_driver=df["BRAF_driver"].to_numpy(),
        tmb=df["TMB"].to_numpy(), msi=df["MSI"].to_numpy(), sex=df["sex"].to_numpy(),
        expected_sign=+1, B_perm=1999, seed=42,
    )
    print_checklist("Genuine BRAF x EGFR Interaction", rep_true)

    rep_m4 = run_ablation_ladder(
        y=df["AUC_m4_artifact"].to_numpy(),
        A_raw=df["BRAF_all_nonsyn"].to_numpy(),
        B_raw=df["MAP3K8_expr"].to_numpy(),
        a_bin=True, b_bin=False,
        lineage=df["lineage"].to_numpy(),
        A_driver=df["BRAF_driver"].to_numpy(),
        tmb=df["TMB"].to_numpy(), msi=df["MSI"].to_numpy(), sex=df["sex"].to_numpy(),
        expected_sign=+1, B_perm=1999, seed=42,
    )
    print_checklist("M4 Heteroscedastic 2-Outlier Artifact (BRAF x MAP3K8)", rep_m4)

    # 2) Augmented quadratic kernel (y-free, auto linear adjustment) vs standard kernel under M5 PC1^2 curvature null
    rng = np.random.default_rng(7)
    n_k, p_k = 180, 35
    codes_k = rng.integers(0, 4, size=n_k)
    pc1 = rng.normal(size=n_k)
    Z = np.outer(pc1, rng.normal(size=p_k)) + rng.normal(scale=0.6, size=(n_k, p_k))
    y_m5 = 0.85 * (pc1 ** 2) + rng.normal(size=n_k)
    k_std = quadratic_kernel_test(Z, y_m5, orthonormal_basis([], codes_k), codes_k, B=499, seed=1)
    k_aug = quadratic_kernel_test(
        Z, y_m5, build_augmented_null(Z, y_m5, codes_k, n_pcs=5, top_h=0), codes_k, B=499, seed=1
    )
    print(
        f"\n=== Global Off-Diagonal Quadratic Kernel under M5 PC1^2 Null ===\n"
        f"  Linear-adjusted std kernel (mode={k_std.linear_adjustment_used}) p={k_std.p_perm:.4f} -> "
        f"InterAudit augmented kernel (y-free, mode={k_aug.linear_adjustment_used}) p={k_aug.p_perm:.4f}"
    )

    # 3) Multi-feature pairwise scan with sequential conditional pruning
    X = rng.normal(size=(300, 12))
    X[:, 2] = 0.85 * X[:, 0] + np.sqrt(1 - 0.85**2) * rng.normal(size=300)
    hinge = np.maximum(0.0, X[:, 4] - np.quantile(X[:, 4], 0.85))
    y_scan = 1.2 * hinge + 0.5 * X[:, 0] - 0.4 * X[:, 1] + 0.70 * (X[:, 0] * X[:, 1]) + rng.normal(size=300)
    sc = scan_pairs_with_pruning(y_scan, X, rng.integers(0, 4, size=300), fdr_q=0.10, screen_mode="znbr", inference="hc4", seed=3)
    print(f"\n=== Multi-Feature Conditional Pruning (Planted (0,1) + r=0.85 proxy + M1 hinge) ===\n  Marginal BH pairs: {sc['marginal_selected']} -> Conditional pruned: {sc['cond_selected']}")

    # 4) Power Atlas feasibility check
    r_gw = min_detectable_r(950, 0.05 / 12_500_000, target_power=0.80)
    r_cand = min_detectable_r(950, 0.05, target_power=0.80)
    print(f"\n=== Power Atlas (n=950, 80% power) ===\n  Candidate (M=1): |r*|={r_cand:.3f} | Genome-wide 5000x5000 (M=1.25e7): |r*|={r_gw:.3f}")


if __name__ == "__main__":
    main()
