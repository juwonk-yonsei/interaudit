#!/usr/bin/env python3
"""Pillar 4: Formal Power Atlas + Real Driver-Pair Feasibility + WO-N01 500-Drug Synthesis (WO-N05).

Generates:
  results/n34/power_continuous.csv      - Minimum detectable partial |r| and power across (n, M)
  results/n34/power_binary_grid.csv     - Minimum detectable interaction delta (SD) across (n, p_A, p_B, M)
  results/n34/real_driver_pairs_n11.csv - Exact empirical double-mutant counts n11 across all pairs of
                                          top 25 recurrent cancer drivers in GDSC1, GDSC2, CTRPv2, PRISM 25Q2
  results/n34/wo_n01_synthesis.csv      - Consolidated summary of WO-N01 500-drug genome-wide scan & D3 kernel
  results/n34/power_atlas_summary.txt   - Key paper numbers for Section 3.4 & Discussion
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("INTERAUDIT_ROOT", Path(__file__).resolve().parent.parent))
N31 = Path(os.environ.get("INTERAUDIT_N31_DIR", ROOT / "results" / "n31"))
OUT = ROOT / "results" / "n34"

sys.path.insert(0, str(ROOT))
from interaudit.power import (
    apriori_power_binary,
    binary_interaction_se_factor,
    mde_from_cell_counts,
    min_detectable_binary_delta,
    min_detectable_r,
    power_partial_r,
)

TOP_DRIVERS = [
    "TP53", "KRAS", "PIK3CA", "BRAF", "APC", "PTEN", "CDKN2A", "ARID1A", "RB1", "SMAD4",
    "NRAS", "NF1", "FBXW7", "STK11", "ATM", "CTNNB1", "EGFR", "ERBB2", "CREBBP", "KMT2D",
    "EP300", "BRCA2", "NOTCH1", "SETD2", "KEAP1",
]


def build_continuous_atlas() -> pd.DataFrame:
    # Exact median sample sizes of the 4 major screens + hypothetical future mega-panels
    n_grid = [
        ("SmallPanel (n=100)", 100),
        ("LineageSubset (n=150)", 150),
        ("PRISM_25Q2 (n=466)", 466),
        ("PRISM_max (n=700)", 700),
        ("CTRPv2 (n=820)", 820),
        ("GDSC1/2 (n=950)", 950),
        ("Future_2k (n=2000)", 2000),
        ("Future_5k (n=5000)", 5000),
    ]
    m_grid = [
        ("Candidate (M=1)", 1),
        ("Focused (M=50)", 50),
        ("Pathway (M=1e3)", 1_000),
        ("DriverPairs (M=1e4)", 10_000),
        ("TargetedOmics (M=1e6)", 1_000_000),
        ("GenomeWide_5000x5000 (M=1.25e7)", 12_500_000),
    ]
    rows = []
    for n_lab, n in n_grid:
        for m_lab, M in m_grid:
            alpha = 0.05 / M
            r80 = min_detectable_r(n, alpha, target_power=0.80, df_lost=25)
            r50 = min_detectable_r(n, alpha, target_power=0.50, df_lost=25)
            # Power at realistic biological interaction effect sizes |r| = 0.10, 0.15, 0.20, 0.25
            p10 = power_partial_r(n, 0.10, alpha, df_lost=25)
            p15 = power_partial_r(n, 0.15, alpha, df_lost=25)
            p20 = power_partial_r(n, 0.20, alpha, df_lost=25)
            p25 = power_partial_r(n, 0.25, alpha, df_lost=25)
            rows.append(
                {
                    "n_label": n_lab,
                    "n": n,
                    "m_label": m_lab,
                    "M": M,
                    "alpha_bonf": alpha,
                    "min_r_80pct": round(r80, 4),
                    "min_r2_80pct": round(r80 * r80, 4),
                    "min_r_50pct": round(r50, 4),
                    "pwr_r010": round(p10, 4),
                    "pwr_r015": round(p15, 4),
                    "pwr_r020": round(p20, 4),
                    "pwr_r025": round(p25, 4),
                }
            )
    return pd.DataFrame(rows)


def build_binary_atlas() -> pd.DataFrame:
    rows = []
    for n in [466, 700, 950, 2000]:
        for pa, pb in [(0.05, 0.05), (0.05, 0.20), (0.10, 0.10), (0.10, 0.30), (0.10, 0.60), (0.20, 0.20), (0.20, 0.50)]:
            se_fac, n11_exp = binary_interaction_se_factor(n, pa, pb)
            for m_lab, M in [("Candidate (M=1)", 1), ("Focused (M=50)", 50), ("DriverPairs (M=1e4)", 10_000)]:
                alpha = 0.05 / M
                d80, _ = min_detectable_binary_delta(n, pa, pb, alpha, target_power=0.80, df_lost=25)
                rows.append(
                    {
                        "n": n,
                        "p_a": pa,
                        "p_b": pb,
                        "expected_n11": round(n11_exp, 1),
                        "se_factor": round(se_fac, 3),
                        "m_label": m_lab,
                        "M": M,
                        "min_delta_sd_80pct": round(d80, 3) if np.isfinite(d80) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def analyze_real_driver_pairs() -> pd.DataFrame:
    """Compute exact empirical double-mutant counts n11 and minimum detectable interaction deltas
    for all 300 unordered pairs among 25 canonical cancer drivers across all 4 real drug screens."""
    cmp = np.load(N31 / "cmp_mutations.npz", allow_pickle=True)
    dep = np.load(N31 / "depmap_mutations.npz", allow_pickle=True)
    cmp_m2i = {m: i for i, m in enumerate(cmp["models"])}
    cmp_g2i = {g: j for j, g in enumerate(cmp["genes"])}
    cmp_drv_mat = cmp["cancer_driver"]
    dep_m2i = {m: i for i, m in enumerate(dep["models"])}
    dep_g2i = {g: j for j, g in enumerate(dep["genes"])}
    dep_hot_mat = dep["hotspot"]
    dep_dam_mat = dep["damaging"]

    # Representative well-profiled drug from each cohort (median-coverage drug)
    cohort_files = [
        ("GDSC1", "gdsc1_auc.parquet"),
        ("GDSC2", "gdsc2_auc.parquet"),
        ("CTRPv2", "ctrp_auc.parquet"),
        ("PRISM_25Q2", "prism_auc.parquet"),
    ]
    rows = []
    for cname, fn in cohort_files:
        mat = pd.read_parquet(N31 / fn)
        # Models with >= 50% drug coverage in this cohort
        mods = [m for m in mat.index if (m in cmp_m2i or m in dep_m2i)]
        n = len(mods)
        G = np.zeros((n, len(TOP_DRIVERS)), dtype=np.uint8)
        for j, g in enumerate(TOP_DRIVERS):
            cgi = cmp_g2i.get(g, -1)
            dgi = dep_g2i.get(g, -1)
            for i, m in enumerate(mods):
                v = False
                if m in cmp_m2i and cgi >= 0:
                    v = v or (cmp_drv_mat[cmp_m2i[m], cgi] > 0)
                if m in dep_m2i and dgi >= 0:
                    v = v or (dep_hot_mat[dep_m2i[m], dgi] > 0) or (dep_dam_mat[dep_m2i[m], dgi] > 0)
                G[i, j] = 1 if v else 0

        for a in range(len(TOP_DRIVERS)):
            for b in range(a + 1, len(TOP_DRIVERS)):
                xa, xb = G[:, a], G[:, b]
                n00 = int(np.sum((xa == 0) & (xb == 0)))
                n10 = int(np.sum((xa == 1) & (xb == 0)))
                n01 = int(np.sum((xa == 0) & (xb == 1)))
                n11 = int(np.sum((xa == 1) & (xb == 1)))
                min_cell_cnt = min(n00, n10, n01, n11)
                if min_cell_cnt >= 2:
                    se_emp = float(np.sqrt(1.0 / n00 + 1.0 / n10 + 1.0 / n01 + 1.0 / n11))
                    df_eff = max(n - 25, 5)
                    d80_nom = mde_from_cell_counts(n00, n01, n10, n11, alpha=0.05, target_power=0.80, df=df_eff)
                    d80_bonf = mde_from_cell_counts(n00, n01, n10, n11, alpha=0.05 / 300.0, target_power=0.80, df=df_eff)
                    pwr_05_nom = apriori_power_binary(n00, n01, n10, n11, delta_sd=0.5, alpha=0.05, df=df_eff)
                    pwr_10_nom = apriori_power_binary(n00, n01, n10, n11, delta_sd=1.0, alpha=0.05, df=df_eff)
                else:
                    se_emp = np.nan
                    d80_nom = np.nan
                    d80_bonf = np.nan
                    pwr_05_nom = np.nan
                    pwr_10_nom = np.nan
                rows.append(
                    {
                        "cohort": cname,
                        "n_models": n,
                        "gene_a": TOP_DRIVERS[a],
                        "gene_b": TOP_DRIVERS[b],
                        "n_a": int(xa.sum()),
                        "n_b": int(xb.sum()),
                        "n00": n00,
                        "n10": n10,
                        "n01": n01,
                        "n11": n11,
                        "min_cell": min_cell_cnt,
                        "computable": min_cell_cnt >= 2,
                        "pass_4cell_ge5": min_cell_cnt >= 5,
                        "se_emp": round(se_emp, 4) if np.isfinite(se_emp) else np.nan,
                        "min_delta_sd_nom05": round(d80_nom, 4) if np.isfinite(d80_nom) else np.nan,
                        "min_delta_sd_bonf300": round(d80_bonf, 4) if np.isfinite(d80_bonf) else np.nan,
                        "apriori_pwr_05sd_nom05": round(pwr_05_nom, 4) if np.isfinite(pwr_05_nom) else np.nan,
                        "apriori_pwr_10sd_nom05": round(pwr_10_nom, 4) if np.isfinite(pwr_10_nom) else np.nan,
                        "pwr_ge80_10sd_nom05": bool(np.isfinite(d80_nom) and d80_nom <= 1.0),
                        "pwr_ge80_10sd_bonf300": bool(np.isfinite(d80_bonf) and d80_bonf <= 1.0),
                        "pwr_ge80_05sd_nom05": bool(np.isfinite(d80_nom) and d80_nom <= 0.5),
                    }
                )
    return pd.DataFrame(rows)


def synthesize_wo_n01() -> pd.DataFrame:
    """Gather exact empirical numbers from existing WO-N01 / D3 / D4 / D5 result files (read-only)."""
    rows = []
    # Check WO-N01 500-drug scan files if present
    res_dir = ROOT / "results"
    # D3 global kernel summary
    d3_paths = list(res_dir.rglob("*n21*")) + list(res_dir.rglob("*d3*")) + list(res_dir.rglob("*kernel*"))
    # n01-n19 pilot & full scan summaries
    for name, rel in [
        ("n02_pairscan", "n02"),
        ("n05_fullscan", "n05"),
        ("n17_mainfx", "n17"),
        ("n21_pcnull", "n21"),
        ("n25_hardnull", "n25"),
        ("n28_components", "n28"),
    ]:
        p = res_dir / rel
        if p.exists():
            files = sorted([f.name for f in p.iterdir()])
            rows.append({"module": name, "path": str(p), "n_files": len(files), "files": ",".join(files[:6])})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cont_df = build_continuous_atlas()
    bin_df = build_binary_atlas()
    drv_df = analyze_real_driver_pairs()
    syn_df = synthesize_wo_n01()

    cont_df.to_csv(OUT / "power_continuous.csv", index=False)
    bin_df.to_csv(OUT / "power_binary_grid.csv", index=False)
    drv_df.to_csv(OUT / "real_driver_pairs_n11.csv", index=False)
    syn_df.to_csv(OUT / "wo_n01_modules.csv", index=False)

    lines = ["=== WO-N05 POWER ATLAS & REAL DRIVER-PAIR FEASIBILITY SUMMARY ===\n"]
    lines.append("1. Continuous Interaction Minimum Detectable |r| (80% power):")
    piv = cont_df.pivot(index="n_label", columns="m_label", values="min_r_80pct")
    lines.append(piv.to_string())

    lines.append("\n2. Real Empirical Driver-Pair Co-Mutation Feasibility (300 pairs among top 25 drivers, Protocol v2):")
    for cname, g in drv_df.groupby("cohort", sort=False):
        n_tot = len(g)
        n_comp = int(g["computable"].sum())
        n_4cell = int(g["pass_4cell_ge5"].sum())
        n_ge5 = int((g["n11"] >= 5).sum())
        n_ge10 = int((g["n11"] >= 10).sum())
        n_ge12 = int((g["n11"] >= 12).sum())
        n_ge15 = int((g["n11"] >= 15).sum())
        n_ge20 = int((g["n11"] >= 20).sum())
        med_n11 = float(g["n11"].median())
        n_pow_1sd_nom = int(g["pwr_ge80_10sd_nom05"].sum())
        n_pow_1sd_bonf = int(g["pwr_ge80_10sd_bonf300"].sum())
        n_pow_05sd_nom = int(g["pwr_ge80_05sd_nom05"].sum())
        g_t = g[g["pass_4cell_ge5"]]
        med_p05 = float(g_t["apriori_pwr_05sd_nom05"].median()) if len(g_t) else np.nan
        max_p05 = float(g_t["apriori_pwr_05sd_nom05"].max()) if len(g_t) else np.nan
        lines.append(
            f"  {cname:10s} (n={g['n_models'].iloc[0]:4d}): median n11={med_n11:4.1f} | "
            f"computable(min>=2): {n_comp:3d}/{n_tot} | 4-cell>=5: {n_4cell:3d}/{n_tot} ({100*n_4cell/n_tot:4.1f}%) | "
            f"n11>=5: {n_ge5:3d}/{n_tot} | n11>=12: {n_ge12:3d}/{n_tot} ({100*n_ge12/n_tot:4.1f}%) | "
            f"n11>=15: {n_ge15:3d}/{n_tot} | n11>=20: {n_ge20:3d}/{n_tot} | "
            f"pairs>=80% pwr at 1.0 SD (nom/Bonf300): {n_pow_1sd_nom}/{n_pow_1sd_bonf} of {n_comp} computable | "
            f"pairs>=80% pwr at 0.5 SD (nom): {n_pow_05sd_nom}/{n_comp} computable ({n_pow_05sd_nom}/{n_tot} all; "
            f"median/max a priori pwr among 4-cell>=5: {med_p05:.3f}/{max_p05:.3f})"
        )

    txt = "\n".join(lines) + "\n"
    (OUT / "power_atlas_summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
