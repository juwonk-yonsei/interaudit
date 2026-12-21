#!/usr/bin/env python3
"""Publication-Grade Figure Suite for WO-N06 (NAR Genomics and Bioinformatics, Branch B).

Generates 5 multi-panel 300-DPI figures directly from locked Protocol v2 outputs:
  figures/fig1_mechanism_diagnostics.png    - Step 1/1b + M2/M3 non-circular mechanism stress-test
  figures/fig2_benchmark_comparison.png     - Part C fair-default named R packages (glinternet/hierNet) vs interaudit
  figures/fig3_ablation_audit.png           - Protocol v2 4-screen ablation audit (Naive vs Faithful L0, L3b, engine concordance)
  figures/fig4_claim_heatmap_and_cases.png  - 4-screen HC4 survival matrix + L0->L4->L3b mechanistic trajectories
  figures/fig5_power_atlas_and_won01.png    - A priori Power Atlas, real driver-pair n11 feasibility & WO-N01 M5 audit
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Clean journal-ready styling (colorblind-safe Okabe-Ito palette)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "legend.frameon": True,
    "legend.edgecolor": "#cccccc",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_NAIVE = "#D55E00"   # vermilion
C_HC3   = "#E69F00"   # orange
C_HC4   = "#0072B2"   # strong blue (primary Protocol v2)
C_BM    = "#009E73"   # bluish green
C_WB    = "#CC79A7"   # reddish purple
C_CARR  = "#56B4E9"   # sky blue
C_STRAT = "#7F7F7F"   # slate gray
C_FL    = "#9467BD"   # purple
C_DARK  = "#222222"


# =============================================================================
# FIGURE 1: 5-Mechanism Stress-Test & Finite-Sample Diagnostics (Step 1/1b + M2/M3)
# =============================================================================
def make_fig1(*, save=True):
    df_a1 = pd.read_csv(ROOT / "results/n40/part1b_A1_grid.csv")
    df_a2 = pd.read_csv(ROOT / "results/n40/part1b_A2_power.csv")
    df_b  = pd.read_csv(ROOT / "results/n40/part1b_B_zneighbor.csv")
    df_c  = pd.read_csv(ROOT / "results/n40/part1b_C_m5_ksweep.csv")
    df_m23 = pd.read_csv(ROOT / "results/n41/m2m3_clean_summary.csv")
    df_olsfl = pd.read_csv(ROOT / "results/n40/part1b_A1_ols_fl_fixed.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
    fig.subplots_adjust(wspace=0.33, hspace=0.40)

    # --- Panel A: M1 (y-free Z-neighbor RCS, incl. hard shapes) + Clean Nulls + M2 + M3 ---
    ax = axes[0, 0]
    m1_rows = [
        ("q80 hinge\n(|r|>=.65)",      "m1_q80_hinge",       "strong_ge65"),
        ("q92 hinge\n(|r|>=.65)",      "m1_q92_hinge",       "strong_ge65"),
        ("unscreened\n(|r|>=.65)",     "m1_unscreened_corr", "strong_ge65"),
        ("q85 step\n(|r|=.3-.5)",      "m1_q85_step",        "moderate_30_50"),
    ]
    labels, y_naive, y_rcs, y_hc4, y_alt = [], [], [], [], []
    err_naive, err_rcs, err_hc4, err_alt = [], [], [], []

    for lab, sc, reg in m1_rows:
        r = df_b[(df_b["scenario"] == sc) & (df_b["corr_regime"] == reg)].iloc[0]
        labels.append(lab)
        y_naive.append(r["naive_ols_rate"]); err_naive.append([r["naive_ols_rate"] - r["naive_ols_lo"], r["naive_ols_hi"] - r["naive_ols_rate"]])
        y_rcs.append(r["lin_rcs_hc3_rate"]); err_rcs.append([r["lin_rcs_hc3_rate"] - r["lin_rcs_hc3_lo"], r["lin_rcs_hc3_hi"] - r["lin_rcs_hc3_rate"]])
        y_hc4.append(r["znbr3_rcs_hc4_rate"]); err_hc4.append([r["znbr3_rcs_hc4_rate"] - r["znbr3_rcs_hc4_lo"], r["znbr3_rcs_hc4_hi"] - r["znbr3_rcs_hc4_rate"]])
        y_alt.append(r["ia_cf_hc2bm_rate"]); err_alt.append([r["ia_cf_hc2bm_rate"] - r["ia_cf_hc2bm_lo"], r["ia_cf_hc2bm_hi"] - r["ia_cf_hc2bm_rate"]])

    def _wilson(k: int, n: int) -> tuple[float, float]:
        p = k / n
        z = 1.959963984540054
        d = 1.0 + z * z / n
        c = (p + z * z / (2.0 * n)) / d
        h = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / d
        return max(0.0, c - h), min(1.0, c + h)

    raw_m23 = pd.read_csv(ROOT / "results/n41/m2m3_clean_raw.csv")
    sub_m2_sd = raw_m23[(raw_m23["scenario"] == "null_passenger_tmb") & (raw_m23["p_interaudit_hc4"].notna())]
    n_m2_sd = len(sub_m2_sd)

    for lab, sc, mid_m in [
        ("Clean\n(bg=0)",              "null_clean_pure",    "p_lin_hc3"),
        ("Clean+5bg\n(3rd-mom)",       "null_clean",         "p_lin_hc3"),
        (f"M2: TMB\n(n={n_m2_sd})",    "null_passenger_tmb", "p_tmb_nonsyn_hc4"),
        ("M3: chrX\n(N=2000)",         "null_sex_chrx",      "p_lin_hc3"),
    ]:
        labels.append(lab)
        if sc == "null_passenger_tmb":
            # Compute ALL 4 M2 bars and Wilson CIs on the EXACT same denominator (n = 1,414 testable draws)
            for lst, elst, col in [
                (y_naive, err_naive, "p_naive_ols"),
                (y_rcs, err_rcs, mid_m),
                (y_hc4, err_hc4, "p_interaudit_hc4"),
                (y_alt, err_alt, "p_interaudit_hc2bm"),
            ]:
                k_hit = int((sub_m2_sd[col] <= 0.05).sum())
                v = k_hit / n_m2_sd
                lo, hi = _wilson(k_hit, n_m2_sd)
                lst.append(v); elst.append([v - lo, hi - v])
        else:
            g = df_m23[df_m23["scenario"] == sc].set_index("method")
            for lst, elst, col in [
                (y_naive, err_naive, "p_naive_ols"),
                (y_rcs, err_rcs, mid_m),
                (y_hc4, err_hc4, "p_interaudit_hc4"),
                (y_alt, err_alt, "p_interaudit_hc2bm"),
            ]:
                v, lo, hi = g.loc[col, "rej_05"], g.loc[col, "ci_lo"], g.loc[col, "ci_hi"]
                lst.append(v); elst.append([v - lo, hi - v])

    x = np.arange(len(labels))
    w = 0.20
    ax.axhspan(0.035, 0.065, color="#e8f4f8", zorder=0)
    ax.axhline(0.05, color="#333333", ls="--", lw=0.9, zorder=1)
    ax.bar(x - 1.5*w, y_naive, w, yerr=np.array(err_naive).T, capsize=1.5, color=C_NAIVE, label="Naive OLS", error_kw=dict(lw=0.6))
    ax.bar(x - 0.5*w, y_rcs,   w, yerr=np.array(err_rcs).T,   capsize=1.5, color=C_HC3,   label="Lin+RCS HC3 (or TMB-all / Lin-HC3)", error_kw=dict(lw=0.6))
    ax.bar(x + 0.5*w, y_hc4,   w, yerr=np.array(err_hc4).T,   capsize=1.5, color=C_HC4,   label="interaudit Primary HC4 (y-free Z-nbr3 / Driver)", error_kw=dict(lw=0.6))
    ax.bar(x + 1.5*w, y_alt,   w, yerr=np.array(err_alt).T,   capsize=1.5, color=C_BM,    label="Cross-fit HC2-BM (M1) / HC2-BM (Clean, M2-M3)", error_kw=dict(lw=0.6))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.4)
    ax.set_ylabel("Empirical Type I Error Rate (alpha = 0.05)")
    ax.set_ylim(0, 0.72)
    ax.set_title("A. Non-Circular M1 (incl. Hard Shapes), Clean Nulls, M2 & M3")
    ax.legend(loc="upper right", fontsize=6.3)
    ax.text(6.0, 0.31, "M2: 586/2000 (29.3%)\ndriver_depleted\n(reported separately)", fontsize=6.2, ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#fff8e6", ec="#ccaa55", lw=0.6))

    # --- Panel B: M4 High-Precision n11 Sweep under 16x double-mutant variance inflation (ALL from exact realized n11!) ---
    ax = axes[0, 1]
    sub16 = df_a1[df_a1["het_mode"] == "het_11_v16"].sort_values("target_n11")
    fl16 = df_olsfl[df_olsfl["het_mode"] == "het_11_v16"].sort_values("target_n11")
    n11s = sub16["target_n11"].to_numpy()
    ax.axhspan(0.035, 0.065, color="#e8f4f8", zorder=0, label="Calibration band [0.035, 0.065]")
    ax.axhline(0.05, color="#333333", ls="--", lw=0.9, zorder=1)
    ax.axvline(8, color="#888888", ls=":", lw=0.9)
    ax.text(8.3, 0.178, "n11 = 8\nWB-Webb6\n<= 0.065", fontsize=6.1, color="#555555", va="top")
    ax.axvline(15, color="#666666", ls=":", lw=1.0)
    ax.text(15.3, 0.178, "n11 = 15\nHC3 & BM\n<= 0.065", fontsize=6.1, color="#444444", va="top")

    # Same exact-realized-n11 design: conventional homoscedastic OLS-t FL (var-group Lin x A & carrier-only A)
    for col, lab, c, mk, ls in [
        ("vgrp_ols_fl",     "Var-Grp (Lin×A) OLS-t FL",         C_FL,      "s", "--"),
        ("carr_ols_fl",     "Carrier-Only (A) OLS-t FL",        "#6A3D9A", "d", ":"),
    ]:
        y = fl16[f"{col}_rate"].to_numpy()
        lo = y - fl16[f"{col}_lo"].to_numpy()
        hi = fl16[f"{col}_hi"].to_numpy() - y
        ax.errorbar(n11s, y, yerr=[lo, hi], fmt=f"{mk}{ls}", color=c, lw=1.5, ms=4.2, capsize=2, label=lab)

    for col, lab, c, mk in [
        ("hc3",              "HC3",                        C_HC3,   "^"),
        ("hc2_bm",           "HC2-BM (Bell-McCaffrey)",    C_BM,    "D"),
        ("wb_webb6",         "Wild Bootstrap (Webb-6)",    C_WB,    "o"),
        ("carrier_only_hc3", "Carrier-Only FL-HC3 (A)",    C_CARR,  "v"),
        ("hc4",              "HC4 (Protocol v2 Primary)",  C_HC4,   "o"),
    ]:
        y = sub16[f"{col}_rate"].to_numpy()
        lo = y - sub16[f"{col}_lo"].to_numpy()
        hi = sub16[f"{col}_hi"].to_numpy() - y
        lw = 2.2 if col == "hc4" else 1.4
        ax.errorbar(n11s, y, yerr=[lo, hi], fmt=f"{mk}-", color=c, lw=lw, ms=4.8 if col == "hc4" else 4.0, capsize=2, label=lab)

    ax.text(17.5, 0.088,
            f"Off-scale (exact n11):\nNaive OLS: {sub16['ols_rate'].min():.3f}-{sub16['ols_rate'].max():.3f}\n"
            f"Lin-Only OLS-t FL: {fl16['lin_only_ols_fl_rate'].min():.4f}-{fl16['lin_only_ols_fl_rate'].max():.4f}",
            fontsize=6.1, color=C_NAIVE,
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff2eb", ec=C_NAIVE, lw=0.7))
    ax.set_xticks(n11s)
    ax.set_xlabel("Exact Realized Double-Mutant Cell Count (n11)")
    ax.set_ylabel("Type I Error under 16x Var Inflation (alpha = 0.05)")
    ax.set_ylim(0.02, 0.305)
    ax.set_title("B. M4 Binary x Binary Size (Exact Realized n11, N=5,000/2,000)")
    ax.legend(loc="upper center", fontsize=5.8, ncol=2)

    # --- Panel C: Exact Power Trade-Off of HC4 vs Over-Stratification (Delta = 1.0 SD, homo) ---
    ax = axes[1, 0]
    subp = df_a2[(df_a2["het_mode"] == "homo") & (np.isclose(df_a2["delta"], 1.0))].sort_values("target_n11")
    n11p = subp["target_n11"].to_numpy()
    for col, lab, c, mk, ls in [
        ("ols",              "OLS (invalid under M4)",          C_NAIVE, "x", ":"),
        ("hc3",              "HC3",                             C_HC3,   "^", "-"),
        ("hc2_bm",           "HC2-BM",                          C_BM,    "D", "-"),
        ("wb_webb6",         "Wild Bootstrap (Webb-6)",         C_WB,    "s", "--"),
        ("carrier_only_hc3", "Carrier-Only FL-HC3 (A-strata)",  C_CARR,  "v", "--"),
        ("hc4",              "HC4 (Protocol v2 Primary)",       C_HC4,   "o", "-"),
        ("strat_fl_hc3",     "Legacy Lin x A Strat FL-HC3",     C_STRAT, "P", "-."),
    ]:
        m = subp[col].notna()
        lw = 2.2 if col in ("hc4", "strat_fl_hc3") else 1.3
        ax.plot(n11p[m], subp.loc[m, col], marker=mk, ls=ls, color=c, lw=lw, ms=4.5, label=lab)

    sp_idx = subp.set_index("target_n11")
    c5 = 100.0 * (sp_idx.loc[5, "hc4"] - sp_idx.loc[5, "hc3"])
    c12 = 100.0 * (sp_idx.loc[12, "hc4"] - sp_idx.loc[12, "hc3"])
    c15 = 100.0 * (sp_idx.loc[15, "hc4"] - sp_idx.loc[15, "hc3"])
    c20 = 100.0 * (sp_idx.loc[20, "hc4"] - sp_idx.loc[20, "hc3"])
    ov5 = 100.0 * (sp_idx.loc[5, "strat_fl_hc3"] - sp_idx.loc[5, "hc3"])
    ax.axvline(12, color="#666666", ls=":", lw=1.0)
    ax.annotate(f"HC4 vs HC3 cost:\n{c5:+.1f} pp (n11=5)\n{c12:+.1f} pp (n11=12)\n{c15:+.1f} pp (n11=15)\n{c20:+.1f} pp (n11=20)",
                xy=(5, sp_idx.loc[5, "hc4"]), xytext=(12.6, 0.44), fontsize=6.6,
                arrowprops=dict(arrowstyle="->", color=C_HC4, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.25", fc="#eef6fc", ec=C_HC4, lw=0.7))
    ax.annotate(f"Lin x A over-strat.\n({ov5:+.1f} pp at n11=5\nvs HC3)",
                xy=(5, sp_idx.loc[5, "strat_fl_hc3"]), xytext=(8.0, 0.10), fontsize=6.5, color="#444444",
                arrowprops=dict(arrowstyle="->", color=C_STRAT, lw=0.8))
    ax.set_xticks(n11p)
    ax.set_xlabel("Exact Realized Double-Mutant Cell Count (n11)")
    ax.set_ylabel("Power at Delta = 1.0 SD (Homo, alpha = 0.05)")
    ax.set_ylim(0.05, 1.03)
    ax.set_title("C. HC4 Power Cost vs Over-Stratification (N = 2,000 / 1,000)")
    ax.legend(loc="lower right", fontsize=6.3)

    # --- Panel D: M5 Three-Regime Sweep k in {0, 5, 10, 20} (Q=[Z,PC^2] vs omitted Z vs fixed OOF) ---
    ax = axes[1, 1]
    ks = [0, 5, 10, 20]
    scen_meta = [
        ("clean",           "p_zfree_k", "Linear Null (Q=[Z, PC^2], OLS lin. adj.)", C_HC4,   "o", "-"),
        ("clean",           "p_yfree_k", "Linear Null (no lin Z: omission bias)",    C_NAIVE, "v", "--"),
        ("pure_gauss_null", "p_k",       "Pure Noise (+fixed OOF: refit artifact)",  C_FL,    "x", ":"),
        ("pc1_5_quad",      "p_zfree_k", "Null: PC1-5^2 (Q=[Z, PC^2])",              C_WB,    "s", "-"),
        ("pc6_20_quad",     "p_zfree_k", "Null: PC6-20^2 (Q=[Z, PC^2])",             C_HC3,   "^", "-"),
        ("diffuse_pair_12", "p_zfree_k", "Signal: 10 Pairs, V=0.12 (Q=[Z, PC^2])",   C_BM,    "P", "-"),
    ]
    ax.axhspan(0.035, 0.065, color="#e8f4f8", zorder=0)
    ax.axhline(0.05, color="#333333", ls="--", lw=0.9, zorder=1)
    for sc, pref, lab, c, mk, ls in scen_meta:
        g = df_c[df_c["scenario"] == sc]
        rates = [(g[f"{pref}{k}"] <= 0.05).mean() for k in ks]
        ax.plot(ks, rates, marker=mk, ls=ls, color=c, lw=1.7, ms=4.8, label=lab)
    cl_om0 = (df_c[df_c["scenario"] == "clean"]["p_yfree_k0"] <= 0.05).mean()
    cl_z0 = (df_c[df_c["scenario"] == "clean"]["p_zfree_k0"] <= 0.05).mean()
    pc6_5 = (df_c[df_c["scenario"] == "pc6_20_quad"]["p_zfree_k5"] <= 0.05).mean()
    ax.annotate(f"Adding linear Z cuts clean\n{cl_om0:.3f} -> {cl_z0:.3f} at k=0\n(mild residual 0.062-0.076);\nPC6-20^2 remains {pc6_5:.3f} at k=5",
                xy=(5, pc6_5), xytext=(6.2, 0.42), fontsize=5.9, color="#222222",
                arrowprops=dict(arrowstyle="->", color=C_HC3, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.22", fc="#fffaf0", ec=C_HC3, lw=0.6))
    ax.set_xticks(ks)
    ax.set_xlabel("Leading PC^2 Terms Projected Out (k)")
    ax.set_ylabel("Kernel Rejection Rate (alpha = 0.05, N = 500)")
    ax.set_ylim(0.0, 1.03)
    ax.set_title("D. M5: Low-Rank Non-Identifiability vs Omission & Fixed-OOF")
    ax.legend(loc="upper right", fontsize=5.6)

    if not save:  # Return live artists for the journal-size layout, without touching originals.
        return fig
    fig.savefig(FIG / "fig1_mechanism_diagnostics.png")
    fig.savefig(FIG / "fig1_mechanism_diagnostics.pdf")
    plt.close(fig)
    print("Saved fig1_mechanism_diagnostics.png/.pdf")


# =============================================================================
# FIGURE 2: Fair Default Named-Package Pair-Scan Benchmark (p=30, N=50)
# =============================================================================
def make_fig2(*, save=True):
    p_sum = ROOT / "results/n32/named_r/named_comparison_summary.csv"
    p_raw = ROOT / "results/n32/named_r/named_comparison_raw.csv"
    if not p_sum.exists():
        print("Skipping fig2 (named_comparison_summary.csv not yet generated)")
        return
    df = pd.read_csv(p_sum)
    raw = pd.read_csv(p_raw)

    methods_order = [
        ("naive_ols_BH10",            "Naive OLS (BH 10%)",      C_NAIVE),
        ("ols_hc3_BH10",              "OLS+HC3 (BH 10%)",        C_HC3),
        ("glinternet_min",            "glinternet (CV min)",     "#8C564B"),
        ("glinternet_1se",            "glinternet (CV 1SE)",     "#BC80BD"),
        ("hierNet_min",               "hierNet (CV min)",        "#9467BD"),
        ("hierNet_1se",               "hierNet (CV 1SE)",        "#7F7F7F"),
        ("interaudit_rcs_HC4_BH10",   "interaudit RCS+HC4",      C_CARR),
        ("interaudit_znbr_HC4_BH10",  "interaudit Z-nbr+HC4",    C_HC4),
        ("interaudit_cond_heuristic", "interaudit +Cond. Prune", C_BM),
    ]
    m_keys = [m[0] for m in methods_order]
    m_labs = [m[1] for m in methods_order]
    m_cols = [m[2] for m in methods_order]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8))
    fig.subplots_adjust(wspace=0.26, hspace=0.48)

    # Panel A: M1 Nonlinear Null (C_null_thresh) mean FP pairs + FWER
    ax = axes[0, 0]
    sub = df[df["scenario"] == "C_null_thresh"].set_index("method").loc[m_keys]
    x = np.arange(len(m_keys))
    ax.bar(x, sub["mean_fp_pairs"], color=m_cols, edgecolor="#333333", lw=0.5)
    for xi, (fp, fw) in enumerate(zip(sub["mean_fp_pairs"], sub["fwer_any_fp"])):
        ax.text(xi, fp + max(sub["mean_fp_pairs"]) * 0.02, f"{fp:.1f}\n({100*fw:.0f}%)", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x); ax.set_xticklabels(m_labs, fontsize=6.8, rotation=28, ha="right")
    ax.set_ylabel("Mean False-Positive Pairs per Dataset")
    ax.set_ylim(0, max(sub["mean_fp_pairs"]) * 1.24 + 2)
    ax.set_title("A. M1 Nonlinear Confounding Null (C_null_thresh; % = FWER)")

    # Panel B: M4 Heteroscedastic Null (C_null_hetero) + Clean Null (C_null_clean)
    ax = axes[0, 1]
    sub_h = df[df["scenario"] == "C_null_hetero"].set_index("method").loc[m_keys]
    sub_c = df[df["scenario"] == "C_null_clean"].set_index("method").loc[m_keys]
    w = 0.38
    ax.bar(x - w/2, sub_h["mean_fp_pairs"], w, color=m_cols, edgecolor="#333333", lw=0.5, label="M4 Heteroscedastic Null")
    ax.bar(x + w/2, sub_c["mean_fp_pairs"], w, color=m_cols, edgecolor="#333333", lw=0.5, alpha=0.40, hatch="//", label="Clean Null (hatched)")
    ymax_b = max(float(sub_h["mean_fp_pairs"].max()), float(sub_c["mean_fp_pairs"].max()))
    for xi, (fph, fpc) in enumerate(zip(sub_h["mean_fp_pairs"], sub_c["mean_fp_pairs"])):
        ax.text(xi - w/2, fph + ymax_b * 0.02, f"{fph:.1f}", ha="center", va="bottom", fontsize=6.2)
        if fpc >= 2.0:
            ax.text(xi + w/2, fpc + ymax_b * 0.02, f"{fpc:.1f}", ha="center", va="bottom", fontsize=6.0, color="#444444")
    ax.set_xticks(x); ax.set_xticklabels(m_labs, fontsize=6.8, rotation=28, ha="right")
    ax.set_ylabel("Mean False-Positive Pairs per Dataset")
    ax.set_ylim(0, ymax_b * 1.24 + 1)
    ax.set_title("B. M4 Heteroscedastic & Clean Nulls (Fair Package Defaults)")
    ax.legend(loc="upper right", fontsize=7.0)

    # Panel C: Power vs False Positives under Signal + M1 Confounding (C_power_inter)
    ax = axes[1, 0]
    sub_p = df[df["scenario"] == "C_power_inter"].set_index("method").loc[m_keys]
    annot_pos = {
        "interaudit_cond_heuristic": (0.32, 0.92, "left"),
        "glinternet_1se":            (0.85, 0.62, "left"),
        "hierNet_1se":               (2.00, 1.05, "center"),
        "interaudit_znbr_HC4_BH10":  (4.40, 0.83, "right"),
        "interaudit_rcs_HC4_BH10":   (11.5, 0.74, "center"),
        "glinternet_min":            (9.80, 1.09, "center"),
        "hierNet_min":               (46.0, 1.08, "center"),
        "ols_hc3_BH10":              (43.0, 0.78, "center"),
        "naive_ols_BH10":            (100., 0.87, "center"),
    }
    for mk, ml, mc in methods_order:
        r = sub_p.loc[mk]
        xv = r["mean_fp_pairs"] + 0.1
        yv = r["power_true_pair"]
        ax.scatter(xv, yv, s=85, color=mc, edgecolor="#222222", lw=0.7, zorder=4)
        tx, ty, ha = annot_pos[mk]
        ax.annotate(f"{ml}\n(FDR={r['realized_fdr']:.2f})",
                    xy=(xv, yv), xytext=(tx, ty), ha=ha, va="center",
                    fontsize=6.3, color="#222222",
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, shrinkA=2, shrinkB=4))
    ax.set_xscale("log")
    ax.set_xlim(0.22, 240)
    ax.set_ylim(0.54, 1.13)
    ax.set_xlabel("Mean False-Positive Pairs + 0.1 (Log Scale, Lower is Better)")
    ax.set_ylabel("True-Pair Recall (Power, C_power_inter)")
    ax.set_title("C. True-Pair Recovery vs False-Positive Burden Under Confounding")
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.5)

    # Panel D: Runtime Comparison per Dataset (p=30, 435 pairs, 1 CPU core)
    ax = axes[1, 1]
    rt_vals = [
        ("interaudit\n(Z-nbr + HC4)", float(raw["py_sec"].median()), float(raw["py_sec"].quantile(0.25)), float(raw["py_sec"].quantile(0.75)), C_HC4),
        ("hierNet\n(default nlam=20)", float(raw["hn_sec"].median()), float(raw["hn_sec"].quantile(0.25)), float(raw["hn_sec"].quantile(0.75)), "#9467BD"),
        ("glinternet\n(default nLam=50)", float(raw["gl_sec"].median()), float(raw["gl_sec"].quantile(0.25)), float(raw["gl_sec"].quantile(0.75)), "#8C564B"),
    ]
    rx = np.arange(len(rt_vals))
    meds = [r[1] for r in rt_vals]
    q75s = [r[3] for r in rt_vals]
    errs = [[r[1] - r[2] for r in rt_vals], [r[3] - r[1] for r in rt_vals]]
    ax.bar(rx, meds, yerr=errs, capsize=4, color=[r[4] for r in rt_vals], edgecolor="#333333", lw=0.6, width=0.50)
    q75_max = max(q75s)
    for xi, (lab, md, q25, q75, _) in enumerate(rt_vals):
        ax.text(xi, q75 + q75_max * 0.03, f"{md:.2f} s\n(IQR {q25:.1f}–{q75:.1f})", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(rx); ax.set_xticklabels([r[0] for r in rt_vals], fontsize=8.0)
    ax.set_ylabel("Median Wall-Clock Time per Dataset (s, IQR bars)")
    ax.set_ylim(0, q75_max * 1.28)
    ax.set_title("D. Single-Core Runtime per Dataset (n = 400, p = 30, 435 Pairs)")

    if not save:
        return fig
    fig.savefig(FIG / "fig2_benchmark_comparison.png")
    fig.savefig(FIG / "fig2_benchmark_comparison.pdf")
    plt.close(fig)
    print("Saved fig2_benchmark_comparison.png/.pdf")


# =============================================================================
# FIGURE 3: Protocol v2 4-Screen Ablation Audit (Naive vs Faithful L0, L3b, Concordance)
# =============================================================================
def make_fig3(*, save=True):
    df = pd.read_csv(ROOT / "results/n33/audit_primary_auc.csv")
    pan = df[df["scope"] == "pan"].copy()
    testable = pan[pan["status"] == "ok"].copy()

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.7))
    fig.subplots_adjust(wspace=0.32)

    # --- Panel A: Naive L0 vs Faithful L0 Complete Accounting (n = 200 pan AUC) ---
    ax = axes[0]
    cats = [
        ("SURVIVED",               "Survived L4 HC4 (from L0)",      C_HC4),
        ("SURVIVED_AFTER_L0_MISS", "Survived L4 (after L0 miss)",    C_CARR),
        ("L4_het_hc4",             "Collapsed: L4 (M4 HC4)",         C_NAIVE),
        ("L3_nonlinear_mains",     "Collapsed: L3 (M1 RCS)",         C_WB),
        ("L2_confounders_driver",  "Collapsed: L2 (TMB/Sex/Driver)", C_HC3),
        ("L2_driver_depleted",     "Collapsed: L2 (Driver Depl.)",   "#D95F02"),
        ("L1_lineage",             "Collapsed: L1 (Lineage FE)",     "#8C564B"),
        ("L0_not_sig",             "Not Significant at L0",          "#BDBDBD"),
        ("untestable_sparse",      "Untestable (gate failed)",       "#E5E5E5"),
    ]
    c_naive = pan["collapse_step"].value_counts()
    c_faith = pan["collapse_step_faithful"].value_counts()
    xs = [0, 1]
    bot = np.zeros(2)
    for key, lab, col in cats:
        vals = np.array([c_naive.get(key, 0), c_faith.get(key, 0)], dtype=float)
        ax.bar(xs, vals, bottom=bot, width=0.52, color=col, edgecolor="#333333", lw=0.4, label=lab)
        for i, v in enumerate(vals):
            if v >= 10:
                tc = "white" if col in (C_HC4, C_NAIVE, "#8C564B") else "#111111"
                ax.text(xs[i], bot[i] + v / 2, f"{int(v)}", ha="center", va="center", fontsize=7.5, fontweight="bold", color=tc)
        bot += vals

    # Annotate L0 expected-sign attrition rates dynamically (+ same-denominator ok=115 note)
    excl_l0 = ["L0_not_sig", "untestable_sparse", "untestable_raw_L0", "SURVIVED_AFTER_L0_MISS"]
    n_l0n = int((~pan["collapse_step"].isin(excl_l0)).sum())
    n_svn = int((pan["collapse_step"] == "SURVIVED").sum())
    n_l0f = int((~pan["collapse_step_faithful"].isin(excl_l0)).sum())
    n_svf = int((pan["collapse_step_faithful"] == "SURVIVED").sum())
    ok_l0n = int((~testable["collapse_step"].isin(excl_l0)).sum())
    ok_svn = int((testable["collapse_step"] == "SURVIVED").sum())
    ok_l0f = int((~testable["collapse_step_faithful"].isin(excl_l0)).sum())
    ok_svf = int((testable["collapse_step_faithful"] == "SURVIVED").sum())
    ax.text(0, 204, f"{n_l0n} L0 hits\n{n_l0n-n_svn}/{n_l0n} ({100*(n_l0n-n_svn)/n_l0n:.1f}%)\n[ok: {ok_l0n-ok_svn}/{ok_l0n}={100*(ok_l0n-ok_svn)/ok_l0n:.1f}%]", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_NAIVE)
    ax.text(1, 204, f"{n_l0f} L0 hits\n{n_l0f-n_svf}/{n_l0f} ({100*(n_l0f-n_svf)/n_l0f:.1f}%)\n[ok: {ok_l0f-ok_svf}/{ok_l0f}={100*(ok_l0f-ok_svf)/ok_l0f:.1f}%]", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_NAIVE)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Naive L0\n(all_nonsyn, n=200)", "Tier-Matched L0\n(author-tier, n=200)"], fontsize=8.0)
    ax.set_ylabel("Pan-Cancer Primary AUC Evaluations")
    ax.set_ylim(0, 248)
    ax.set_title("A. Full Accounting & Attrition (Protocol v2)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=6.6)

    # --- Panel B: Stratified Survival by Claim Class, Drug Match, Role & Uniform L3b ---
    ax = axes[1]
    strata = [
        ("All Testable\nPan AUC",          testable),
        ("Interaction\nClaims",            testable[testable["claim_class"] == "interaction_claim"]),
        ("Pred. Rules\n(Residual A*B)",    testable[testable["claim_class"] == "predictive_rule"]),
        ("Exact /\nSynonym Drug",          testable[testable["drug_match_type"].isin(["exact", "synonym"])]),
        ("Class-Proxy\nDrug",              testable[testable["drug_match_type"] == "class_proxy"]),
        ("Discovery-Screen\nFamily",       testable[testable["role"] == "discovery"]),
        ("External\nScreen",               testable[testable["role"] == "external"]),
    ]
    y_pos = np.arange(len(strata) + 1)
    rates, labels_b, ann_b, cols_b = [], [], [], []
    for lab, sub in strata:
        n_ok = len(sub)
        n_sv = int(sub["survived_L4"].sum())
        rates.append(100.0 * n_sv / max(n_ok, 1))
        labels_b.append(lab)
        ann_b.append(f"{n_sv}/{n_ok} ({100*n_sv/max(n_ok,1):.1f}%)")
        cols_b.append(C_HC4 if lab != "Class-Proxy\nDrug" else C_HC3)
    # Add Uniform L3b row (among applicable pan-cancer HC4 survivors)
    surv_pan = testable[testable["survived_L4"] == True]
    l3b_app = surv_pan[surv_pan["L3b_p_hc4"].notna()]
    l3b_ok = int((l3b_app["L3b_survived"] == True).sum())
    rates.append(100.0 * l3b_ok / max(len(l3b_app), 1))
    labels_b.append("Uniform L3b\n(+Driver x Lin)*")
    ann_b.append(f"{l3b_ok}/{len(l3b_app)} ({100*l3b_ok/max(len(l3b_app),1):.1f}%)")
    cols_b.append(C_NAIVE)

    ax.barh(y_pos, rates, color=cols_b, edgecolor="#333333", lw=0.5, height=0.62)
    for yi, (rt, an) in enumerate(zip(rates, ann_b)):
        ax.text(rt + 1.0, yi, an, va="center", ha="left", fontsize=7.2, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b, fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlabel("Survival Rate (%)")
    ax.set_xlim(0, 52)
    ax.set_title("B. Survival by Class, Match, Role & Uniform L3b")
    med_br = float(l3b_app["L3b_beta_ratio"].median())
    br_lo, br_hi = float(l3b_app["L3b_beta_ratio"].min()), float(l3b_app["L3b_beta_ratio"].max())
    med_se = float(l3b_app["L3b_se_inflation"].median())
    ax.text(0.02, -0.24, f"*L3b denom. = {len(l3b_app)} applicable pan HC4 survivors (h<0.99):\n {l3b_ok}/{len(l3b_app)} persist (C10 GDSC1/PRISM, C37 CTRP); beta_ratio {br_lo:.2f}-{br_hi:.2f} (med {med_br:.2f}), SE {med_se:.2f}x.",
            transform=ax.transAxes, fontsize=6.2, color="#444444")

    # --- Panel C: Sensitivity Engine Concordance (24 Survivors + Full 115-Row & min_p<0.10 kappa) ---
    ax = axes[2]
    n_s = len(surv_pan)
    s_hc4 = testable["survived_L4"].astype(bool).to_numpy()
    def _exp_ok(tcol, pcol):
        sgn = testable["expected_sign"].fillna(0)
        ok_s = (sgn == 0) | (np.sign(testable[tcol]) == sgn)
        return (ok_s & (testable[pcol] <= 0.05)).to_numpy()
    def _kappa(a, b):
        po = float(np.mean(a == b))
        pe = float(np.mean(a) * np.mean(b) + np.mean(~a) * np.mean(~b))
        return (po - pe) / (1.0 - pe) if (1.0 - pe) > 1e-12 else 1.0
    s_wb = _exp_ok("L4_t_hc4", "L4_p_wb_hc3")
    s_bm = _exp_ok("L4_t_hc2", "L4_p_hc2_bm")
    s_h3 = _exp_ok("L4_t_hc3", "L4_p_hc3")
    c_wb, k_wb = int(np.sum(s_hc4 == s_wb)), _kappa(s_hc4, s_wb)
    c_bm, k_bm = int(np.sum(s_hc4 == s_bm)), _kappa(s_hc4, s_bm)
    c_h3, k_h3 = int(np.sum(s_hc4 == s_h3)), _kappa(s_hc4, s_h3)
    any_p10 = ((testable["L4_p_hc4"] < 0.10) | (testable["L4_p_hc3"] < 0.10) |
               (testable["L4_p_wb_hc3"] < 0.10) | (testable["L4_p_hc2_bm"] < 0.10)).to_numpy()
    n_p10 = int(any_p10.sum())
    c10_h3 = int(np.sum(s_hc4[any_p10] == s_h3[any_p10]))
    c10_wb = int(np.sum(s_hc4[any_p10] == s_wb[any_p10]))
    c10_bm = int(np.sum(s_hc4[any_p10] == s_bm[any_p10]))
    checks = [
        ("Primary HC4",   n_s,                                                   C_HC4),
        ("WB-Webb6",      int((surv_pan["L4_p_wb_hc3"] <= 0.05).sum()),          C_WB),
        ("HC2-BM",        int((surv_pan["L4_p_hc2_bm"] <= 0.05).sum()),          C_BM),
        ("Drop-3 HC4",    int(surv_pan["survived_L4_drop3"].sum()),              C_CARR),
        ("BH q<=0.10",    int((surv_pan["q_audit_pan"] <= 0.10).sum()),          "#5E4FA2"),
        ("Rank-INT",      int((surv_pan["L4_int_p_hc4"] <= 0.05).sum()),         C_HC3),
        ("BH q<=0.05",    int((surv_pan["q_audit_pan"] <= 0.05).sum()),          "#7F7F7F"),
    ]
    cx = np.arange(len(checks))
    cvals = [c[1] for c in checks]
    ax.bar(cx, cvals, color=[c[2] for c in checks], edgecolor="#333333", lw=0.5, width=0.58)
    for xi, cv in enumerate(cvals):
        ax.text(xi, cv + 0.45, f"{cv}/{n_s}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(cx)
    ax.set_xticklabels([c[0] for c in checks], fontsize=7.3, rotation=30, ha="right")
    ax.set_ylabel("Concordant Evaluations (out of 24 HC4 Survivors)")
    ax.set_ylim(0, 36)
    ax.set_title("C. Engine Concordance (115 Testable) & Hygiene")
    n_ok_all = int((df["status"] == "ok").sum())
    n_l3_hi = int(((df["status"] == "ok") & (df["max_leverage"] >= 0.999)).sum())
    l3b_eval = df[(df["status"] == "ok") & df["L3b_p_hc4"].notna()]
    n_l3b_hi = int((l3b_eval["L3b_max_leverage"] >= 0.999).sum())
    ax.text(0.5, 0.87,
            f"All 115: HC3 {100*c_h3/len(testable):.1f}% (κ={k_h3:.2f}) | WB {100*c_wb/len(testable):.1f}% (κ={k_wb:.2f}) | BM {100*c_bm/len(testable):.1f}% (κ={k_bm:.2f})\n"
            f"min(p)<0.10 (n={n_p10}): HC3 {100*c10_h3/n_p10:.1f}% | WB {100*c10_wb/n_p10:.1f}% | BM {100*c10_bm/n_p10:.1f}%\n"
            f"Leverage >=0.999: {n_l3_hi}/{n_ok_all} L3 & {n_l3b_hi}/{len(l3b_eval)} L3b",
            transform=ax.transAxes, ha="center", va="center", fontsize=5.8,
            bbox=dict(boxstyle="round,pad=0.24", fc="#eef9f2", ec=C_BM, lw=0.7))

    if not save:
        return fig
    fig.savefig(FIG / "fig3_ablation_audit.png")
    fig.savefig(FIG / "fig3_ablation_audit.pdf")
    plt.close(fig)
    print("Saved fig3_ablation_audit.png/.pdf")


# =============================================================================
# FIGURE 4: 4-Screen Primary HC4 Survival Heatmap + Mechanistic Case Trajectories
# =============================================================================
def make_fig4(*, save=True):
    df = pd.read_csv(ROOT / "results/n33/audit_primary_auc.csv")
    pan = df[df["scope"] == "pan"].copy()
    csum = pd.read_csv(ROOT / "results/n33/audit_claim_summary.csv")

    # Select all claims with >=1 survivor OR notable classic collapse (C19, C02, C15, C33, C36)
    surv_ids = csum[csum["n_surv"] > 0]["claim_id"].tolist()
    extra_collapse = ["C02", "C15", "C19", "C33", "C36", "C48"]
    show_ids = sorted(set(surv_ids + [c for c in extra_collapse if c in set(pan["claim_id"])]),
                      key=lambda cid: (0 if cid in set(pan[pan["claim_class"] == "interaction_claim"]["claim_id"]) else 1,
                                       -int(csum.set_index("claim_id").loc[cid, "n_surv"]), cid))

    cohorts = ["GDSC1", "GDSC2", "CTRP", "PRISM"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.34)

    # Status encoding:
    # 0=Not in screen, 1=Untestable/Driver-depleted, 2=L0 Not Sig, 3=Collapsed L1-L4,
    # 4=Survived (class_proxy or drop-3 fragile), 5=Survived (exact/synonym HC4 + drop-3)
    cmap_cols = ["#FFFFFF", "#E0E0E0", "#F7F7F7", "#F4A582", "#56B4E9", "#0072B2"]
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(cmap_cols)

    mat = np.zeros((len(show_ids), len(cohorts)), dtype=int)
    ann = [["" for _ in cohorts] for _ in show_ids]
    ylabels = []

    for i, cid in enumerate(show_ids):
        sub = pan[pan["claim_id"] == cid]
        r0 = sub.iloc[0]
        tag = "[Rule]" if r0["claim_class"] == "predictive_rule" else ""
        fa = str(r0["feature_a"]).replace("hot:", "").replace("drv:", "").replace("expr:", "").replace("lin:", "")
        fb = str(r0["feature_b"]).replace("hot:", "").replace("drv:", "").replace("expr:", "").replace("lin:", "")
        ylabels.append(f"{cid}: {fa} x {fb} {tag}".strip())
        for j, coh in enumerate(cohorts):
            rc = sub[sub["cohort"] == coh]
            if len(rc) == 0:
                mat[i, j] = 0; ann[i][j] = "—"
                continue
            r = rc.iloc[0]
            star = "*" if r["role"] == "discovery" else ""
            if r["status"] != "ok":
                mat[i, j] = 1
                ann[i][j] = f"depl{star}" if r["status"] == "driver_depleted" else f"gate{star}"
            elif bool(r["survived_L4"]):
                is_proxy = r["drug_match_type"] == "class_proxy"
                is_frag = not bool(r["survived_L4_drop3"])
                mat[i, j] = 4 if (is_proxy or is_frag) else 5
                dag = "†" if (pd.notna(r["L3b_survived"]) and bool(r["L3b_survived"])) else ""
                lo_tag = "↓" if r["feasibility_tier"] == "low_n11_hc4_only" else ""
                p = float(r["L4_p_hc4"])
                p_str = f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"
                ann[i][j] = f"{p_str}{star}{dag}{lo_tag}"
            elif r["collapse_step"] == "L0_not_sig":
                mat[i, j] = 2
                ann[i][j] = f"NS{star}"
            else:
                mat[i, j] = 3
                cs = str(r["collapse_step"]).replace("L1_lineage", "L1").replace("L2_confounders_driver", "L2") \
                     .replace("L2_driver_depleted", "L2d").replace("L3_nonlinear_mains", "L3").replace("L4_het_hc4", "L4")
                ann[i][j] = f"{cs}{star}"

    ax1.imshow(mat, cmap=cmap, vmin=0, vmax=5, aspect="auto")
    for i in range(len(show_ids)):
        for j in range(len(cohorts)):
            tc = "white" if mat[i, j] == 5 else "#111111"
            fw = "bold" if mat[i, j] in (4, 5) else "normal"
            ax1.text(j, i, ann[i][j], ha="center", va="center", fontsize=6.9, color=tc, fontweight=fw)

    # Separator line between interaction_claims and predictive_rules
    n_inter = sum(1 for cid in show_ids if pan[pan["claim_id"] == cid].iloc[0]["claim_class"] == "interaction_claim")
    if 0 < n_inter < len(show_ids):
        ax1.axhline(n_inter - 0.5, color="#111111", lw=1.6)

    ax1.set_xticks(range(len(cohorts)))
    ax1.set_xticklabels(["GDSC1", "GDSC2", "CTRPv2", "PRISM 25Q2"], fontsize=8.5, fontweight="bold")
    ax1.set_yticks(range(len(show_ids)))
    ax1.set_yticklabels(ylabels, fontsize=7.2)
    ax1.set_xticks(np.arange(-0.5, len(cohorts), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(show_ids), 1), minor=True)
    ax1.grid(which="minor", color="#cccccc", lw=0.5)
    ax1.tick_params(which="minor", length=0)
    ax1.set_title("A. 4-Screen Primary AUC Audit Matrix (HC4 p-values)\n(*discovery-screen family, †survives L3b driver×lin, ↓n11 in [5,11])")

    patches = [
        mpatches.Patch(fc="#0072B2", ec="#333", label="Survived HC4 + drop-3 (exact/syn)"),
        mpatches.Patch(fc="#56B4E9", ec="#333", label="Survived (class_proxy or drop-3 fragile)"),
        mpatches.Patch(fc="#F4A582", ec="#333", label="Collapsed at L1-L4"),
        mpatches.Patch(fc="#F7F7F7", ec="#333", label="L0 Not Sig (NS)"),
        mpatches.Patch(fc="#E0E0E0", ec="#333", label="Driver-depleted / gate failed"),
    ]
    ax1.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.48, -0.09), ncol=2, fontsize=6.6)

    # --- Panel B: Mechanistic Ablation Trajectories L0 -> L1 -> L2 -> L3 -> L4(HC4) -> L3b ---
    # Auto-derive gene/drug names directly from audit_primary_auc.csv so labels can NEVER mismatch
    cases = [
        ("C46a", "GDSC2", "Rule; survives",      "#009E73", "o", "-"),
        ("C37",  "CTRP",  "survives L3b",        C_HC4,     "s", "-"),
        ("C10",  "GDSC1", "survives L3b",        C_WB,      "D", "-"),
        ("C10",  "CTRP",  "L3b SE infl. 2.19x",  "#5E4FA2", "P", "--"),
        ("C18",  "GDSC1", "drop-3 fragile",      C_CARR,    "^", "--"),
        ("C43",  "GDSC2", "M4 HC4 collapse",     C_NAIVE,   "v", "-"),
        ("C19",  "GDSC2", "M2 driver-depleted",  C_HC3,     "X", ":"),
    ]
    stages = ["L0_p", "L1_p", "L2_p", "L3_p", "L4_p_hc4", "L3b_p_hc4"]
    st_labs = ["L0\nNaive", "L1\n+Lineage", "L2\n+TMB/Drv", "L3\n+RCS", "L4\n+HC4", "L3b\n+Drv×Lin"]

    ax2.axhline(-np.log10(0.05), color="#333333", ls="--", lw=1.0, label="p = 0.05 threshold")
    for cid, coh, note, c, mk, ls in cases:
        rc = pan[(pan["claim_id"] == cid) & (pan["cohort"] == coh)]
        if len(rc) == 0:
            continue
        r = rc.iloc[0]
        fa = str(r["feature_a"]).replace("hot:", "").replace("drv:", "").replace("expr:", "").replace("lin:", "").replace("mut:", "").replace("loss:", "")
        fb = str(r["feature_b"]).replace("hot:", "").replace("drv:", "").replace("expr:", "").replace("lin:", "").replace("mut:", "").replace("loss:", "")
        lab = f"{cid} ({coh}): {fa}×{fb} / {r['drug']} [{note}]"
        xs_c, ys_c = [], []
        for idx, col in enumerate(stages):
            v = r[col]
            if pd.notna(v) and v > 0:
                xs_c.append(idx)
                ys_c.append(min(-np.log10(max(float(v), 1e-20)), 14.0))
        ax2.plot(xs_c, ys_c, marker=mk, ls=ls, color=c, lw=1.8, ms=5.5, label=lab)

    ax2.set_xticks(range(len(stages)))
    ax2.set_xticklabels(st_labs, fontsize=7.6)
    ax2.set_ylabel("-log10(p)  [capped at 14]")
    ax2.set_ylim(-0.3, 14.8)
    ax2.set_title("B. Mechanistic Ablation Trajectories Across Protocol v2")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=1, fontsize=6.6)
    ax2.grid(True, axis="y", ls=":", lw=0.5, alpha=0.6)

    if not save:
        return fig
    fig.savefig(FIG / "fig4_claim_heatmap_and_cases.png")
    fig.savefig(FIG / "fig4_claim_heatmap_and_cases.pdf")
    plt.close(fig)
    print("Saved fig4_claim_heatmap_and_cases.png/.pdf")


# =============================================================================
# FIGURE 5: A Priori Power Atlas, Empirical Driver n11 & Real-Data M5 Audit (WO-N01)
# =============================================================================
def make_fig5(*, save=True):
    cont = pd.read_csv(ROOT / "results/n34/power_continuous.csv")
    drv  = pd.read_csv(ROOT / "results/n34/real_driver_pairs_n11.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    fig.subplots_adjust(wspace=0.30)

    # --- Panel A: Continuous Interaction MDE |r*| (80% A Priori Power) ---
    ax = axes[0]
    m_sel = [
        ("Candidate (M=1)",                "Candidate (M=1)",           C_BM,    "o"),
        ("Focused (M=50)",                 "Focused (M=50)",            C_HC4,   "s"),
        ("DriverPairs (M=1e4)",            "Driver Pairs (M=10^4)",     C_WB,    "^"),
        ("GenomeWide_5000x5000 (M=1.25e7)","Genome-Wide (M=1.25x10^7)", C_NAIVE, "D"),
    ]
    for mkey, mlab, col, mk in m_sel:
        sub = cont[cont["m_label"] == mkey].sort_values("n")
        ax.plot(sub["n"], sub["min_r_80pct"], marker=mk, color=col, lw=1.7, ms=4.5, label=mlab)
    ax.axhspan(0.10, 0.15, color="#f0f0f0", zorder=0)
    ax.text(2600, 0.125, "Plausible partial |r|\n(0.10 - 0.15)", fontsize=6.7, color="#444444", ha="center", va="center")
    for xn, xtag in [(466, "PRISM\n466"), (820, "CTRP\n820"), (950, "GDSC\n950")]:
        ax.axvline(xn, color="#aaaaaa", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Cohort Size n (Log Scale)")
    ax.set_ylabel("Minimum Detectable Partial |r*| (80% Power)")
    ax.set_ylim(0.0, 0.68)
    ax.set_title("A. Continuous A Priori Power Atlas", fontsize=9.0)
    ax.legend(loc="upper right", fontsize=6.5)

    # --- Panel B: Empirical Double-Mutant n11 Across All 300 Top-25 Driver Pairs ---
    ax = axes[1]
    coh_meta = [
        ("GDSC1",      "GDSC1 (n=969)",      C_HC4),
        ("CTRPv2",     "CTRPv2 (n=857)",     C_BM),
        ("PRISM_25Q2", "PRISM 25Q2 (n=721)", C_NAIVE),
    ]
    for cname, clab, col in coh_meta:
        vals = np.sort(drv[drv["cohort"] == cname]["n11"].to_numpy())
        # Empirical survival function: fraction of 300 pairs with n11 >= x
        xs = np.arange(0, 41)
        frac = [100.0 * np.mean(vals >= x) for x in xs]
        ax.step(xs, frac, where="post", color=col, lw=1.8, label=clab)

    ax.axvline(5, color="#333333", ls="--", lw=1.0)
    ax.axvline(12, color=C_WB, ls=":", lw=1.2)
    ax.text(5.4, 92, "n11 = 5\nHC4 min\n(4-cell>=5:\n59-65%)", fontsize=6.4, va="top")
    ax.text(12.4, 65, "n11 = 12\ncount tier\n(30-32%)", fontsize=6.7, va="top", color=C_WB)
    ax.text(19.5, 28, "0/259-277 computable\npairs reach 80% power\nat Delta=0.5 SD\n(med pwr: 0.24-0.27)",
            fontsize=6.3, bbox=dict(boxstyle="round,pad=0.25", fc="#fff2eb", ec=C_NAIVE, lw=0.7))
    ax.set_xlabel("Double-Mutant Cell Count Threshold (n11 >= x)")
    ax.set_ylabel("Curated 25-Driver Pairs Meeting Threshold (%, / 300)")
    ax.set_xlim(0, 40); ax.set_ylim(0, 102)
    ax.set_title("B. Curated 25-Driver Feasibility (300 Pairs)", fontsize=9.0)
    ax.legend(loc="upper right", fontsize=6.6)

    # --- Panel C: Real-Covariate Synthetic n07 Kernel Audit (p=5,000-5,083, n=300-712, B=499) ---
    ax = axes[2]
    df_n07 = pd.read_csv(ROOT / "results/n40/part1b_C_n07_real_r2.csv")
    df_n07k = pd.read_csv(ROOT / "results/n40/part1b_C_n07_kernel_diag.csv")
    dq5, ns5 = float(df_n07["dr2_quad_given_lin_k5"].median()), float(df_n07["dr2_noise_k5"].median())
    dq10, ns10 = float(df_n07["dr2_quad_given_lin_k10"].median()), float(df_n07["dr2_noise_k10"].median())
    dq20, ns20 = float(df_n07["dr2_quad_given_lin_k20"].median()), float(df_n07["dr2_noise_k20"].median())
    lin_sub = df_n07k[df_n07k["kind"].isin(["lin25", "lin40", "lin55"])]
    nl_sub = df_n07k[df_n07k["kind"].isin(["quadhub", "quadrand", "hinge", "ceil"])]
    ks_n = [0, 5, 10, 20]
    r_omit = [100.0 * (lin_sub[f"p_yfree_k{k}"] <= 0.05).mean() for k in ks_n]
    r_oof  = [100.0 * (lin_sub[f"p_ydep_k{k}"] <= 0.05).mean() for k in ks_n]
    r_rf_l = [100.0 * (lin_sub[f"p_refit_k{k}"] <= 0.05).mean() for k in ks_n]
    r_rf_nl = [100.0 * (nl_sub[f"p_refit_k{k}"] <= 0.05).mean() for k in ks_n]
    r_rf_a = [100.0 * (df_n07k[f"p_refit_k{k}"] <= 0.05).mean() for k in ks_n]
    r_cr_a = [100.0 * (df_n07k[f"p_ydep_cross_k{k}"] <= 0.05).mean() for k in (5, 10, 20)]

    ax.axhspan(3.5, 6.5, color="#e8f4f8", zorder=0)
    ax.axhline(5.0, color="#333333", ls="--", lw=0.9, zorder=1)
    ax.plot(ks_n, r_omit, "v--", color=C_NAIVE, lw=1.6, ms=4.8, label="Linear nulls: y-free PC^2 (no lin Z)")
    ax.plot(ks_n, r_oof,  "s:",  color=C_FL,    lw=1.6, ms=4.6, label="Linear nulls: fixed OOF + PC^2")
    ax.plot(ks_n, r_rf_nl, "P-", color="#D95F02", lw=1.9, ms=5.0, label="Nonlin. nulls (incl. ceil, n=128): GCV-Ridge FL")
    ax.plot([5, 10, 20], r_cr_a, "D-.", color=C_HC3, lw=1.4, ms=4.2, label="All 288: fixed OOF + PC^2 + cross")
    ax.plot(ks_n, r_rf_a, "^-",  color=C_WB,    lw=1.6, ms=4.8, label="All 288: GCV-Ridge FL (raw X)")
    ax.plot(ks_n, r_rf_l, "o-",  color=C_HC4,   lw=2.0, ms=5.0, label="Linear nulls (n=96): GCV-Ridge FL")
    if "p_refit_int_k0" in df_n07k.columns:
        r_rfi_l = [100.0 * (lin_sub[f"p_refit_int_k{k}"] <= 0.05).mean() for k in ks_n]
        ax.plot(ks_n, r_rfi_l, "o--", color=C_BM, lw=1.5, ms=4.2, label="Linear nulls: GCV-Ridge FL (rank-INT)")
    ax.set_xticks(ks_n)
    ax.set_xlabel("Leading PC^2 Terms Projected Out (k)")
    ax.set_ylabel("Kernel Rejection Rate (%, alpha = 0.05)")
    ax.set_ylim(0, 96)
    ax.set_title("C. Real-Cov. n07 Kernel Audit (p=5,000-5,083)", fontsize=9.0)
    ax.legend(loc="upper right", fontsize=5.2)
    ax.text(0.58, 0.56,
            f"Overall median dR^2_quad|lin (vs noise):\n"
            f"k=5: {dq5:.4f} ({ns5:.4f}) | k=10: {dq10:.4f} ({ns10:.4f})\n"
            f"k=20: {dq20:.4f} ({ns20:.4f})",
            transform=ax.transAxes, ha="center", va="center", fontsize=5.5,
            bbox=dict(boxstyle="round,pad=0.22", fc="#eef6fc", ec=C_HC4, lw=0.6))

    if not save:
        return fig
    fig.savefig(FIG / "fig5_power_atlas_and_won01.png")
    fig.savefig(FIG / "fig5_power_atlas_and_won01.pdf")
    plt.close(fig)
    print("Saved fig5_power_atlas_and_won01.png/.pdf")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("All publication figures generated successfully.")
