#!/usr/bin/env python3
"""Real-design empirical diagnostics addressing Major Comments 1 & 3:
  1. Covariate-adjusted 4-genotype expected responses & conditional contrasts on
     representative binary/mut_x_lineage and mixed binary x continuous survivors
     -> results/n33/audit_genotype_contrasts.csv
  2. Fixed-X real empirical audit design matrix null calibration stress-test
     (N = 5,000 analytic OLS/HC3/HC2-BM/HC4; N = 1,000 Webb-6 wild bootstrap)
     across sparse mut_x_lineage (C17 PRISM n=471 n11=5; C18 GDSC1 n=941 n11=7),
     binary x binary (C10 GDSC1; C37 Lung GDSC2 n=166), and small-n mixed
     (C44 Skin|Bowel GDSC1 n=79, CTRPv2 n=85) real design matrices under
     Gaussian homoscedastic, 4x/16x heteroscedastic, and empirical real-AUC
     residual bootstrap error distributions
     -> results/n40/part1b_A1_real_designs.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("INTERAUDIT_ROOT", Path(__file__).resolve().parent.parent))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from interaudit.core import (
    collapse_rare_lineages,
    deterministic_seed,
    factorize_codes,
    ols_fit,
    orthonormal_basis,
    rcs_basis,
)
from interaudit.perm import wild_bootstrap_webb6
from scripts.n33_audit import CATALOG, N31, OUT as OUT33, OmicsStore

OUT40 = ROOT / "results" / "n40"
OUT40.mkdir(parents=True, exist_ok=True)


def wilson_ci(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    z = 1.959963984540054
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / d
    return max(0.0, c - h), min(1.0, c + h)


def build_exact_l3_design(
    store: OmicsStore,
    screens: dict[str, pd.DataFrame],
    crow: pd.Series,
    scope: str,
    cohort: str,
    drug: str,
) -> dict:
    """Reconstruct the EXACT L3/L4 covariate basis Q_L3, Ad, Bd, inter_d, y, and codes
    used by scripts/n33_audit.py for a given (claim_id, scope, cohort)."""
    mat = screens[cohort]
    y_ser = mat[drug].dropna()

    spec_a, spec_b = str(crow["feature_a"]), str(crow["feature_b"])
    A_raw_s, A_drv_s, a_bin = store.get_feature(spec_a)
    B_raw_s, B_drv_s, b_bin = store.get_feature(spec_b)

    common = y_ser.index.intersection(A_drv_s.dropna().index).intersection(B_drv_s.dropna().index)
    if scope != "pan":
        allowed = set(scope.split("|"))
        common = common[store.meta.loc[common, "OncotreeLineage"].isin(allowed)]

    y = y_ser.loc[common].to_numpy(dtype=np.float64)
    Ad = A_drv_s.loc[common].to_numpy(dtype=np.float64)
    Bd = B_drv_s.loc[common].to_numpy(dtype=np.float64)
    if not a_bin:
        Ad = (Ad - Ad.mean()) / (Ad.std() if Ad.std() > 1e-12 else 1.0)
    if not b_bin:
        Bd = (Bd - Bd.mean()) / (Bd.std() if Bd.std() > 1e-12 else 1.0)

    lin_raw = store.meta.loc[common, "OncotreeLineage"].fillna("Unknown").astype(str).to_numpy()
    lin = None if len(np.unique(lin_raw)) < 2 else lin_raw
    tmb = store.meta.loc[common, "TMB_coding_nonsyn"].to_numpy(dtype=np.float64)
    msi = store.meta.loc[common, "MSIScore"].to_numpy(dtype=np.float64)
    sex = store.meta.loc[common, "Sex"].fillna("Unknown").astype(str).to_numpy()
    chry = store.meta.loc[common, "chrY_expr_mean"].to_numpy(dtype=np.float64)
    chry_imp = np.where(np.isfinite(chry), chry, np.nanmedian(chry) if np.any(np.isfinite(chry)) else 0.0)
    extra_covs = [chry_imp] if np.std(chry_imp) > 1e-8 else None

    # Exact L3 basis construction matching interaudit/audit.py
    min_lineage_n = 5
    min_ind = max(min_lineage_n, 2)
    n = len(y)
    if lin is None:
        codes = None
    else:
        col_lin, _, n_lin_col = collapse_rare_lineages(lin, min_n=min_lineage_n)
        codes = None if n_lin_col < 2 else factorize_codes(col_lin)[0]

    conf_cols: list[np.ndarray] = []
    # TMB
    miss_tmb = (~np.isfinite(tmb)).astype(np.float64)
    med_tmb = float(np.nanmedian(tmb)) if np.any(np.isfinite(tmb)) else 0.0
    conf_cols.append(np.log1p(np.maximum(np.where(np.isfinite(tmb), tmb, med_tmb), 0.0)))
    if min_ind <= miss_tmb.sum() <= n - min_ind:
        conf_cols.append(miss_tmb)
    # MSI
    miss_msi = (~np.isfinite(msi)).astype(np.float64)
    med_msi = float(np.nanmedian(msi)) if np.any(np.isfinite(msi)) else 0.0
    msi_imp = np.where(np.isfinite(msi), msi, med_msi)
    conf_cols.append(np.log1p(np.maximum(msi_imp, 0.0)))
    msi_hi = (msi_imp > 20.0).astype(np.float64)
    if min_ind <= msi_hi.sum() <= n - min_ind:
        conf_cols.append(msi_hi)
    if min_ind <= miss_msi.sum() <= n - min_ind:
        conf_cols.append(miss_msi)
    # Sex
    sex_col, _, n_sex_col = collapse_rare_lineages(sex, min_n=min_ind)
    if n_sex_col >= 2:
        s_codes, _ = factorize_codes(sex_col)
        for k in range(1, int(s_codes.max()) + 1):
            conf_cols.append((s_codes == k).astype(np.float64))
    if extra_covs:
        conf_cols.extend(extra_covs)

    main_A = [Ad] if a_bin else [rcs_basis(Ad, n_knots=4)]
    main_B = [Bd] if b_bin else [rcs_basis(Bd, n_knots=4)]
    Q_L3 = orthonormal_basis(conf_cols + main_A + main_B, codes)
    inter_d = Ad * Bd
    fit_real = ols_fit(y, inter_d, Q_L3, codes, compute_drop=False, compute_bm=True)

    # Full dense regression matrix (with centered confounders) for adjusted genotype predictions
    Z_conf = []
    if codes is not None:
        for g in range(1, int(codes.max()) + 1):
            Z_conf.append((codes == g).astype(np.float64))
    Z_conf.extend(conf_cols)
    Z_conf_mat = np.column_stack(Z_conf) if Z_conf else np.zeros((n, 0))
    if Z_conf_mat.shape[1] > 0:
        Z_conf_mat = Z_conf_mat - Z_conf_mat.mean(axis=0, keepdims=True)

    # Real L3 residual vector (under null H0: beta_AB = 0, i.e., residualized on Q_L3 + codes)
    y_c = y - (np.bincount(codes, weights=y)[codes] / np.bincount(codes)[codes] if codes is not None else y.mean())
    real_resid_null = y_c - Q_L3 @ (Q_L3.T @ y_c) if Q_L3.shape[1] > 0 else y_c.copy()
    real_resid_null = real_resid_null - real_resid_null.mean()

    return {
        "claim_id": str(crow["claim_id"]),
        "scope": scope,
        "cohort": cohort,
        "drug": drug,
        "logic_type": str(crow["logic_type"]),
        "a_bin": a_bin,
        "b_bin": b_bin,
        "n": n,
        "y": y,
        "Ad": Ad,
        "Bd": Bd,
        "inter_d": inter_d,
        "codes": codes,
        "Q_L3": Q_L3,
        "Z_conf_centered": Z_conf_mat,
        "fit_real": fit_real,
        "real_resid_null": real_resid_null,
    }


def compute_genotype_contrasts(
    store: OmicsStore,
    screens: dict[str, pd.DataFrame],
    cat: pd.DataFrame,
    auc: pd.DataFrame,
) -> pd.DataFrame:
    """Compute covariate-adjusted 4-genotype expected responses (binary/mut_x_lineage)
    and conditional slopes (mixed binary x continuous) on representative survivors."""
    targets = [
        ("C10", "pan", "GDSC1"),
        ("C10", "pan", "PRISM"),
        ("C11", "pan", "CTRP"),
        ("C37", "pan", "CTRP"),
        ("C37", "Lung", "GDSC2"),
        ("C17", "pan", "PRISM"),
        ("C18", "pan", "GDSC1"),
        ("C34", "pan", "CTRP"),
        ("C44", "Skin|Bowel", "GDSC1"),
        ("C44", "Skin|Bowel", "GDSC2"),
        ("C44", "Skin|Bowel", "CTRP"),
    ]
    rows = []
    for cid, scope, cohort in targets:
        crow = cat[cat["claim_id"] == cid].iloc[0]
        arow = auc[(auc["claim_id"] == cid) & (auc["scope"] == scope) & (auc["cohort"] == cohort)].iloc[0]
        d = build_exact_l3_design(store, screens, crow, scope, cohort, str(arow["drug"]))
        err = abs(d["fit_real"].beta - float(arow["L4_beta"]))
        assert err < 1e-10, f"L4_beta parity mismatch on {cid} {scope} {cohort}: {d['fit_real'].beta} vs {arow['L4_beta']}"

        n = d["n"]
        y = d["y"]
        Ad, Bd = d["Ad"], d["Bd"]
        Zc = d["Z_conf_centered"]

        if d["a_bin"] and d["b_bin"] and d["logic_type"] == "mut_x_lineage":
            # B (target lineage indicator) is collinear with intercept + lineage FE in Zc;
            # drop duplicate B so X = [1, A, A*B, Zc] has full rank. Absolute genotype means
            # are non-identifiable under lineage FE, whereas conditional mutation effects
            # delta(A|B=0), delta(A|B=1) and DiD are uniquely identified.
            X = np.column_stack([np.ones(n), Ad, Ad * Bd, Zc]) if Zc.shape[1] > 0 else np.column_stack([np.ones(n), Ad, Ad * Bd])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            delta_b0 = float(coef[1])
            did = float(coef[2])
            delta_b1 = float(coef[1] + coef[2])
            assert abs(did - d["fit_real"].beta) < 1e-10
            rows.append({
                "claim_id": cid,
                "scope": scope,
                "cohort": cohort,
                "drug": d["drug"],
                "pair_type": "mut_x_lineage",
                "n": n,
                "n00": int(((Ad == 0) & (Bd == 0)).sum()),
                "n10": int(((Ad == 1) & (Bd == 0)).sum()),
                "n01": int(((Ad == 0) & (Bd == 1)).sum()),
                "n11": int(((Ad == 1) & (Bd == 1)).sum()),
                "adj_mu_00": np.nan,
                "adj_mu_10_Aonly": np.nan,
                "adj_mu_01_Bonly": np.nan,
                "adj_mu_11_double": np.nan,
                "adj_mu_11_additive_exp": np.nan,
                "delta_A_given_B0": round(delta_b0, 4),
                "delta_A_given_B1": round(delta_b1, 4),
                "L4_beta_DiD": round(did, 4),
                "L4_p_hc4": float(arow["L4_p_hc4"]),
                "marginal_double_beta": round(float(arow["rule_beta"]), 4),
                "marginal_double_p_hc4": float(arow["rule_p_hc4"]),
                "cond_slope_B_A0": np.nan,
                "cond_slope_B_A1": np.nan,
            })
        elif d["a_bin"] and d["b_bin"]:
            # Pure binary x binary (non-lineage B): fit y ~ 1 + A + B + A*B + Z_conf_centered
            X = np.column_stack([np.ones(n), Ad, Bd, Ad * Bd, Zc]) if Zc.shape[1] > 0 else np.column_stack([np.ones(n), Ad, Bd, Ad * Bd])
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            mu00 = float(coef[0])
            mu10 = float(coef[0] + coef[1])
            mu01 = float(coef[0] + coef[2])
            mu11 = float(coef[0] + coef[1] + coef[2] + coef[3])
            mu11_add = float(coef[0] + coef[1] + coef[2])
            did = float(coef[3])
            assert abs(did - d["fit_real"].beta) < 1e-10
            rows.append({
                "claim_id": cid,
                "scope": scope,
                "cohort": cohort,
                "drug": d["drug"],
                "pair_type": "binary_x_binary",
                "n": n,
                "n00": int(((Ad == 0) & (Bd == 0)).sum()),
                "n10": int(((Ad == 1) & (Bd == 0)).sum()),
                "n01": int(((Ad == 0) & (Bd == 1)).sum()),
                "n11": int(((Ad == 1) & (Bd == 1)).sum()),
                "adj_mu_00": round(mu00, 4),
                "adj_mu_10_Aonly": round(mu10, 4),
                "adj_mu_01_Bonly": round(mu01, 4),
                "adj_mu_11_double": round(mu11, 4),
                "adj_mu_11_additive_exp": round(mu11_add, 4),
                "delta_A_given_B0": round(mu10 - mu00, 4),
                "delta_A_given_B1": round(mu11 - mu01, 4),
                "L4_beta_DiD": round(did, 4),
                "L4_p_hc4": float(arow["L4_p_hc4"]),
                "marginal_double_beta": round(float(arow["rule_beta"]), 4),
                "marginal_double_p_hc4": float(arow["rule_p_hc4"]),
                "cond_slope_B_A0": np.nan,
                "cond_slope_B_A1": np.nan,
            })
        else:
            # Mixed binary A x continuous B (standardized B):
            #   - Separate auxiliary linear-B model gives descriptive conditional slopes (slope_a0, slope_a1)
            #   - Primary L4 interaction uses 4-knot RCS(B); slope_a1 - slope_a0 therefore differs from L4_beta_DiD
            #   - Marginal binary I(A=1 & B=1) contrast is not applicable (NaN) for continuous B
            B_rcs = rcs_basis(Bd, n_knots=4)
            X_lin = np.column_stack([np.ones(n), Ad, Bd, Ad * Bd, Zc]) if Zc.shape[1] > 0 else np.column_stack([np.ones(n), Ad, Bd, Ad * Bd])
            coef_lin, *_ = np.linalg.lstsq(X_lin, y, rcond=None)
            slope_a0 = float(coef_lin[2])
            slope_a1 = float(coef_lin[2] + coef_lin[3])
            X_rcs = np.column_stack([np.ones(n), Ad, B_rcs, Ad * Bd, Zc]) if Zc.shape[1] > 0 else np.column_stack([np.ones(n), Ad, B_rcs, Ad * Bd])
            coef_rcs, *_ = np.linalg.lstsq(X_rcs, y, rcond=None)
            beta_ab_rcs = float(coef_rcs[2 + B_rcs.shape[1]])
            assert abs(beta_ab_rcs - d["fit_real"].beta) < 1e-10
            rows.append({
                "claim_id": cid,
                "scope": scope,
                "cohort": cohort,
                "drug": d["drug"],
                "pair_type": "binary_x_continuous",
                "n": n,
                "n00": np.nan,
                "n10": np.nan,
                "n01": np.nan,
                "n11": np.nan,
                "adj_mu_00": np.nan,
                "adj_mu_10_Aonly": np.nan,
                "adj_mu_01_Bonly": np.nan,
                "adj_mu_11_double": np.nan,
                "adj_mu_11_additive_exp": np.nan,
                "delta_A_given_B0": round(float(coef_lin[1]), 4),
                "delta_A_given_B1": round(float(coef_lin[1] + coef_lin[3]), 4),
                "L4_beta_DiD": round(beta_ab_rcs, 4),
                "L4_p_hc4": float(arow["L4_p_hc4"]),
                "marginal_double_beta": np.nan,
                "marginal_double_p_hc4": np.nan,
                "cond_slope_B_A0": round(slope_a0, 4),
                "cond_slope_B_A1": round(slope_a1, 4),
            })

    out_df = pd.DataFrame(rows)
    out_path = OUT33 / "audit_genotype_contrasts.csv"
    out_df.to_csv(out_path, index=False)
    print(f"[Contrasts] Wrote {out_path} ({len(out_df)} rows)")
    return out_df


def _run_real_design_cell(args: tuple) -> dict:
    """Worker for one (design, error_regime) cell of Fixed-X real-design null calibration."""
    label, pair_type, n, n11_or_nA, max_lev, Q, x, codes, grp_mask, real_resid, regime, n_rep, n_wb = args
    rng = np.random.default_rng(deterministic_seed("n42_real_design", label, regime))

    # Precompute fixed FWL projections once since X and Q are frozen!
    n_obs = len(x)
    if codes is not None:
        g_cnt = int(codes.max()) + 1
        cnt_g = np.bincount(codes, minlength=g_cnt).astype(np.float64)
        inv_ng = 1.0 / np.maximum(cnt_g, 1.0)
        x_c = x - (np.bincount(codes, weights=x, minlength=g_cnt) * inv_ng)[codes]
    else:
        g_cnt = 1
        inv_ng = np.array([1.0 / n_obs])
        x_c = x - x.mean()
    x_res = x_c - Q @ (Q.T @ x_c) if Q.shape[1] > 0 else x_c
    ssx = float(x_res @ x_res)
    p_eff = g_cnt + Q.shape[1] + 1
    df = n_obs - p_eff
    # Exact hat diagonals h_i = 1/n_g + ||Q_i||^2 + x_res_i^2 / ssx
    h_lin = inv_ng[codes] if codes is not None else np.full(n_obs, 1.0 / n_obs)
    h_q = np.sum(Q * Q, axis=1) if Q.shape[1] > 0 else np.zeros(n_obs)
    h = np.clip(h_lin + h_q + (x_res * x_res) / ssx, 0.0, 1.0 - 1e-12)
    one_m_h = 1.0 - h
    delta_hc4 = np.minimum(4.0, (n_obs * h) / max(p_eff, 1))
    # Precompute exact Bell-McCaffrey weights (fixed for fixed X, Q!)
    # M = I - H_full; v_i = (x_res_i / ssx) / sqrt(1 - h_i)
    # Use ols_fit's exact BM df computation once? Wait: BM nu depends ONLY on X and Q, NOT y!
    fit0 = ols_fit(real_resid, x, Q, codes, compute_drop=False, compute_bm=True)
    nu_bm = float(fit0.nu_bm)
    assert np.isfinite(nu_bm) and nu_bm > 1.0, f"Invalid nu_bm={nu_bm} for {label}"

    from scipy import stats as sp_stats
    t_crit_df = float(sp_stats.t.ppf(0.975, df))
    t_crit_bm = float(sp_stats.t.ppf(0.975, nu_bm)) if np.isfinite(nu_bm) and nu_bm > 1.0 else t_crit_df

    # Variance multiplier vector
    if regime == "gauss_homo":
        sd_vec = np.ones(n_obs)
    elif regime == "het_v4":
        sd_vec = np.where(grp_mask, 2.0, 1.0)
    elif regime == "het_v16":
        sd_vec = np.where(grp_mask, 4.0, 1.0)
    else:
        sd_vec = None

    # Precompute empirical residual pools for real_resid_boot (preserving real non-Gaussianity + group heteroscedasticity)
    r_grp1 = real_resid[grp_mask]
    r_grp0 = real_resid[~grp_mask]
    r_grp1 = r_grp1 - r_grp1.mean()
    r_grp0 = r_grp0 - r_grp0.mean()
    idx1 = np.where(grp_mask)[0]
    idx0 = np.where(~grp_mask)[0]

    c_ols = c_hc3 = c_hc4 = c_bm = c_wb = 0
    for rep in range(n_rep):
        if regime == "real_resid_boot":
            # Stratified empirical residual bootstrap preserving exact group variance ratio & non-Gaussian shape
            y = np.empty(n_obs, dtype=np.float64)
            y[idx1] = rng.choice(r_grp1, size=len(idx1), replace=True)
            y[idx0] = rng.choice(r_grp0, size=len(idx0), replace=True)
        else:
            y = rng.standard_normal(n_obs) * sd_vec

        # Fast exact FWL residuals (identical to interaudit.core.ols_fit to <1e-13)
        if codes is not None:
            y_c = y - (np.bincount(codes, weights=y, minlength=g_cnt) * inv_ng)[codes]
        else:
            y_c = y - y.mean()
        y_res = y_c - Q @ (Q.T @ y_c) if Q.shape[1] > 0 else y_c
        beta = float(x_res @ y_res) / ssx
        e = y_res - beta * x_res
        e2 = e * e
        x2e2 = (x_res * x_res) * e2

        se_ols = np.sqrt(float(e2.sum()) / (df * ssx))
        se_hc2 = np.sqrt(float(np.sum(x2e2 / one_m_h))) / ssx
        se_hc3 = np.sqrt(float(np.sum(x2e2 / (one_m_h * one_m_h)))) / ssx
        se_hc4 = np.sqrt(float(np.sum(x2e2 / (one_m_h ** delta_hc4)))) / ssx

        c_ols += int(abs(beta / se_ols) > t_crit_df)
        c_hc3 += int(abs(beta / se_hc3) > t_crit_df)
        c_hc4 += int(abs(beta / se_hc4) > t_crit_df)
        c_bm += int(abs(beta / se_hc2) > t_crit_bm)

        if rep < n_wb:
            wb_seed = deterministic_seed("n42_wb", label, regime, rep)
            wb_res = wild_bootstrap_webb6(y, x, Q, codes, B=499, seed=wb_seed)
            c_wb += int(wb_res.p_wb_hc3 <= 0.05)

    ci_hc4 = wilson_ci(c_hc4, n_rep)
    ci_hc3 = wilson_ci(c_hc3, n_rep)
    ci_bm = wilson_ci(c_bm, n_rep)
    ci_wb = wilson_ci(c_wb, n_wb) if n_wb > 0 else (np.nan, np.nan)
    return {
        "design": label,
        "pair_type": pair_type,
        "n": n,
        "n11_or_nA": n11_or_nA,
        "max_leverage": round(max_lev, 4),
        "p_eff": p_eff,
        "nu_bm": round(nu_bm, 2),
        "regime": regime,
        "N_analytic": n_rep,
        "N_wb": n_wb,
        "ols": round(c_ols / n_rep, 4),
        "hc3": round(c_hc3 / n_rep, 4),
        "hc3_ci_lo": round(ci_hc3[0], 4),
        "hc3_ci_hi": round(ci_hc3[1], 4),
        "hc2_bm": round(c_bm / n_rep, 4),
        "bm_ci_lo": round(ci_bm[0], 4),
        "bm_ci_hi": round(ci_bm[1], 4),
        "hc4": round(c_hc4 / n_rep, 4),
        "hc4_ci_lo": round(ci_hc4[0], 4),
        "hc4_ci_hi": round(ci_hc4[1], 4),
        "wb_webb6": round(c_wb / n_wb, 4) if n_wb > 0 else np.nan,
        "wb_ci_lo": round(ci_wb[0], 4) if n_wb > 0 else np.nan,
        "wb_ci_hi": round(ci_wb[1], 4) if n_wb > 0 else np.nan,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Genotype contrasts & real-design Fixed-X null stress test")
    ap.add_argument("--contrasts-only", action="store_true", help="Recompute only Part 1 genotype contrasts (preserve existing Part 2 real-design CSV)")
    args = ap.parse_args()

    t0 = time.time()
    cat = pd.read_csv(CATALOG)
    auc = pd.read_csv(OUT33 / "audit_primary_auc.csv")
    screens = {
        "GDSC1": pd.read_parquet(N31 / "gdsc1_auc.parquet"),
        "GDSC2": pd.read_parquet(N31 / "gdsc2_auc.parquet"),
        "CTRP": pd.read_parquet(N31 / "ctrp_auc.parquet"),
        "PRISM": pd.read_parquet(N31 / "prism_auc.parquet"),
    }
    testable = cat[cat["testable_status"] == "testable"]
    needed_specs = set(testable["feature_a"]).union(set(testable["feature_b"]))
    store = OmicsStore(needed_specs, n_z_expr=50)

    # 1. Major Comment 1: Identifiable covariate-adjusted genotype contrasts
    cdf = compute_genotype_contrasts(store, screens, cat, auc)
    print(cdf[["claim_id", "scope", "cohort", "pair_type", "n", "adj_mu_00", "adj_mu_10_Aonly", "adj_mu_01_Bonly", "adj_mu_11_double", "adj_mu_11_additive_exp", "delta_A_given_B0", "delta_A_given_B1", "L4_beta_DiD", "marginal_double_beta", "cond_slope_B_A0", "cond_slope_B_A1"]].to_string(index=False))

    if args.contrasts_only:
        print(f"[Contrasts] Done (--contrasts-only) in {time.time() - t0:.1f}s")
        return

    # 2. Major Comment 3: Fixed-X Real Empirical Audit Design Matrices Null Stress Test
    real_specs = [
        ("C17_PRISM_pan", "C17", "pan", "PRISM"),
        ("C18_GDSC1_pan", "C18", "pan", "GDSC1"),
        ("C10_GDSC1_pan", "C10", "pan", "GDSC1"),
        ("C37_Lung_GDSC2", "C37", "Lung", "GDSC2"),
        ("C44_SkinBowel_GDSC1", "C44", "Skin|Bowel", "GDSC1"),
        ("C44_SkinBowel_CTRP", "C44", "Skin|Bowel", "CTRP"),
    ]
    tasks = []
    regimes = ["gauss_homo", "het_v4", "het_v16", "real_resid_boot"]
    for label, cid, scope, cohort in real_specs:
        crow = cat[cat["claim_id"] == cid].iloc[0]
        arow = auc[(auc["claim_id"] == cid) & (auc["scope"] == scope) & (auc["cohort"] == cohort)].iloc[0]
        d = build_exact_l3_design(store, screens, crow, scope, cohort, str(arow["drug"]))
        if d["a_bin"] and d["b_bin"]:
            grp_mask = (d["Ad"] == 1) & (d["Bd"] == 1)
            n11_or_nA = int(grp_mask.sum())
            ptype = "mut_x_lineage" if d["logic_type"] == "mut_x_lineage" else "binary_x_binary"
        else:
            grp_mask = d["Ad"] == 1
            n11_or_nA = int(grp_mask.sum())
            ptype = "binary_x_continuous"
        for reg in regimes:
            n_wb = 1000 if reg in ("gauss_homo", "het_v16", "real_resid_boot") else 0
            tasks.append((
                label, ptype, d["n"], n11_or_nA, float(d["fit_real"].max_leverage),
                d["Q_L3"], d["inter_d"], d["codes"], grp_mask, d["real_resid_null"],
                reg, 5000, n_wb,
            ))

    with ProcessPoolExecutor(max_workers=8) as ex:
        res_rows = list(ex.map(_run_real_design_cell, tasks))

    rdf = pd.DataFrame(res_rows)
    out_r = OUT40 / "part1b_A1_real_designs.csv"
    rdf.to_csv(out_r, index=False)
    print(f"\n[RealDesigns] Wrote {out_r} ({len(rdf)} rows) in {time.time() - t0:.1f}s")
    print(rdf[["design", "pair_type", "n", "n11_or_nA", "max_leverage", "nu_bm", "regime", "ols", "hc3", "hc2_bm", "hc4", "hc4_ci_lo", "hc4_ci_hi", "wb_webb6"]].to_string(index=False))


if __name__ == "__main__":
    main()
