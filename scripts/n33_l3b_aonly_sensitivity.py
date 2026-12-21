#!/usr/bin/env python3
"""Reproducible Protocol v2 audit sensitivities:
  1. L3b literal P2:55 A-only vs. implemented Both(A+B) across all 12 applicable
     pan-cancer binary-driver HC4 survivors -> results/n33/audit_l3b_aonly_vs_both.csv
  2. Catalog-defined lineage-restricted combinations excluded by the n >= 25
     pre-filter in scripts/n33_audit.py -> results/n33/audit_prefilter_excluded.csv

Verifies < 1e-12 numerical parity of the Both(A+B) path against results/n33/audit_primary_auc.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from interaudit.audit import run_ablation_ladder
from interaudit.core import deterministic_seed
from scripts.n33_audit import CATALOG, N31, OUT, OmicsStore


def main() -> None:
    cat = pd.read_csv(CATALOG)
    testable = cat[cat["testable_status"] == "testable"].copy()
    auc = pd.read_csv(OUT / "audit_primary_auc.csv")

    screens = {
        "GDSC1": pd.read_parquet(N31 / "gdsc1_auc.parquet"),
        "GDSC2": pd.read_parquet(N31 / "gdsc2_auc.parquet"),
        "CTRP": pd.read_parquet(N31 / "ctrp_auc.parquet"),
        "PRISM": pd.read_parquet(N31 / "prism_auc.parquet"),
    }
    needed_specs = set(testable["feature_a"]).union(set(testable["feature_b"]))
    store = OmicsStore(needed_specs, n_z_expr=50)
    meta = store.meta
    feat_cache = {spec: store.get_feature(spec) for spec in needed_specs}
    cohort_drug_col = {
        "GDSC1": "drug_gdsc1",
        "GDSC2": "drug_gdsc2",
        "CTRP": "drug_ctrp",
        "PRISM": "drug_prism",
    }

    # --- 1. L3b A-only vs Both(A+B) across all 12 applicable pan-cancer binary-driver HC4 survivors ---
    surv_pan = (
        auc[(auc["scope"] == "pan") & (auc["survived_L4"] == True) & (auc["L3b_p_hc4"].notna())]
        .sort_values(["claim_id", "cohort"])
        .copy()
    )
    l3b_rows = []
    max_parity_err = 0.0
    for _, r in surv_pan.iterrows():
        cid, cohort = str(r["claim_id"]), str(r["cohort"])
        crow = testable[testable["claim_id"] == cid].iloc[0]
        fa_raw, fa_drv, a_bin = feat_cache[crow["feature_a"]]
        fb_raw, fb_drv, b_bin = feat_cache[crow["feature_b"]]
        drug = str(crow[cohort_drug_col[cohort]]).strip()
        y_ser = screens[cohort][drug].dropna()
        common = (
            y_ser.index.intersection(fa_raw.dropna().index)
            .intersection(fb_raw.dropna().index)
            .intersection(meta.index)
        )
        y = y_ser.loc[common].to_numpy(dtype=np.float64)
        A_raw = fa_raw.loc[common].to_numpy(dtype=np.float64)
        B_raw = fb_raw.loc[common].to_numpy(dtype=np.float64)
        A_drv = fa_drv.loc[common].to_numpy(dtype=np.float64)
        B_drv = fb_drv.loc[common].to_numpy(dtype=np.float64)
        lin = meta.loc[common, "OncotreeLineage"].fillna("Unknown").astype(str).to_numpy()
        tmb = meta.loc[common, "TMB_coding_nonsyn"].to_numpy(dtype=np.float64)
        msi = meta.loc[common, "MSIScore"].to_numpy(dtype=np.float64)
        sex = meta.loc[common, "Sex"].fillna("Unknown").astype(str).to_numpy()
        chry = meta.loc[common, "chrY_expr_mean"].to_numpy(dtype=np.float64)
        chry_imp = np.where(np.isfinite(chry), chry, np.nanmedian(chry) if np.any(np.isfinite(chry)) else 0.0)
        extra_covs = [chry_imp] if np.std(chry_imp) > 1e-8 else None
        es = int(crow["expected_sign"])
        seed = deterministic_seed("n33_v2", cid, cohort, "AUC", "pan")

        common_kw = dict(
            y=y, A_raw=A_raw, B_raw=B_raw, a_bin=a_bin, b_bin=b_bin,
            lineage=lin, A_driver=A_drv, B_driver=B_drv,
            tmb=tmb, msi=msi, sex=sex, extra_covs=extra_covs,
            logic=str(crow["logic_type"]), faithful_tier=str(crow["faithful_tier"]),
            expected_sign=es, min_cell=5, low_n11_threshold=12, min_lineage_n=5,
            B_perm=199, seed=seed,
        )
        rep_a = run_ablation_ladder(**common_kw, l3b_mode="p2_literal")
        rep_b = run_ablation_ladder(**common_kw, l3b_mode="both")

        err = abs(rep_b.L3b_p_hc4 - float(r["L3b_p_hc4"]))
        max_parity_err = max(max_parity_err, err)
        assert err < 1e-12, f"Parity mismatch on {cid} {cohort}: {rep_b.L3b_p_hc4} vs {r['L3b_p_hc4']}"

        a_applicable = bool(rep_a.L3b_n_cols > 0 and np.isfinite(rep_a.L3b_p_hc4))
        a_sign_ok = bool(np.sign(rep_a.L3b_t_hc4) == es) if a_applicable else np.nan
        a_adj_surv = bool(rep_a.L3b_survived) if a_applicable else np.nan
        # Policy-carried convention: if 0 A*lineage columns satisfy >=5/lineage, retain unadjusted L4 result
        a_policy_p = float(rep_a.L3b_p_hc4) if a_applicable else float(rep_a.L4_p_hc4)
        a_policy_surv = bool(rep_a.L3b_survived) if a_applicable else bool(rep_a.survived_L4)

        b_applicable = bool(rep_b.L3b_n_cols > 0 and np.isfinite(rep_b.L3b_p_hc4))
        b_sign_ok = bool(np.sign(rep_b.L3b_t_hc4) == es) if b_applicable else np.nan

        l3b_rows.append({
            "claim_id": cid,
            "cohort": cohort,
            "pair_type": "binary_x_binary" if (a_bin and b_bin) else "binary_x_continuous",
            "drug": drug,
            "expected_sign": es,
            "n": rep_b.n,
            "n11": rep_b.n11,
            "L4_t_hc4": round(float(rep_b.L4_t_hc4), 6),
            "L4_p_hc4": float(rep_b.L4_p_hc4),
            "aonly_n_added_cols": int(rep_a.L3b_n_cols),
            "aonly_guard_triggered": bool(rep_a.L3b_guard_triggered),
            "aonly_dropped_cols": rep_a.L3b_dropped_cols,
            "aonly_t_hc4": round(float(rep_a.L3b_t_hc4), 6) if a_applicable else np.nan,
            "aonly_sign_ok": a_sign_ok,
            "aonly_p_hc4": float(rep_a.L3b_p_hc4) if a_applicable else np.nan,
            "aonly_beta_ratio": round(float(rep_a.L3b_beta_ratio), 4) if a_applicable else np.nan,
            "aonly_se_inflation": round(float(rep_a.L3b_se_inflation), 4) if a_applicable else np.nan,
            "aonly_adjusted_applicable": a_applicable,
            "aonly_adjusted_survived": a_adj_surv,
            "aonly_policy_carried_p_hc4": a_policy_p,
            "aonly_policy_carried_survived": a_policy_surv,
            "both_n_added_cols": int(rep_b.L3b_n_cols),
            "both_guard_triggered": bool(rep_b.L3b_guard_triggered),
            "both_dropped_cols": rep_b.L3b_dropped_cols,
            "both_t_hc4": round(float(rep_b.L3b_t_hc4), 6) if b_applicable else np.nan,
            "both_sign_ok": b_sign_ok,
            "both_p_hc4": float(rep_b.L3b_p_hc4) if b_applicable else np.nan,
            "both_beta_ratio": round(float(rep_b.L3b_beta_ratio), 4) if b_applicable else np.nan,
            "both_se_inflation": round(float(rep_b.L3b_se_inflation), 4) if b_applicable else np.nan,
            "both_adjusted_applicable": b_applicable,
            "both_survived": bool(rep_b.L3b_survived) if b_applicable else np.nan,
        })

    l3b_df = pd.DataFrame(l3b_rows)
    out_l3b = OUT / "audit_l3b_aonly_vs_both.csv"
    l3b_df.to_csv(out_l3b, index=False)

    bxb = l3b_df[l3b_df["pair_type"] == "binary_x_binary"]
    bxb_adj = bxb[bxb["aonly_adjusted_applicable"]]
    all_adj = l3b_df[l3b_df["aonly_adjusted_applicable"]]
    print(f"[L3b] Wrote {out_l3b} ({len(l3b_df)} rows, max parity err = {max_parity_err:.2e})")
    print(
        f"  binary_x_binary: A-only adjusted={int(bxb_adj['aonly_adjusted_survived'].sum())}/{len(bxb_adj)} "
        f"(policy-carried={int(bxb['aonly_policy_carried_survived'].sum())}/{len(bxb)}) vs. "
        f"Both(A+B)={int(bxb['both_survived'].sum())}/{len(bxb)}"
    )
    print(
        f"  all 12 binary-driver: A-only adjusted={int(all_adj['aonly_adjusted_survived'].sum())}/{len(all_adj)} "
        f"(policy-carried={int(l3b_df['aonly_policy_carried_survived'].sum())}/{len(l3b_df)}) vs. "
        f"Both(A+B)={int(l3b_df['both_survived'].sum())}/{len(l3b_df)}"
    )

    # --- 2. All catalog-defined restricted-scope AUC combinations excluded by len(common) < 25 ---
    excl_rows = []
    for _, row in testable.iterrows():
        lin_scope = str(row["lineage_scope"]).strip()
        if lin_scope == "pan" or str(row["logic_type"]) == "mut_x_lineage":
            continue
        cid = str(row["claim_id"])
        fa_raw, fa_drv, a_bin = feat_cache[row["feature_a"]]
        fb_raw, fb_drv, b_bin = feat_cache[row["feature_b"]]
        allowed = [x.strip() for x in lin_scope.split("|")]
        for cohort, dcol in cohort_drug_col.items():
            drug = str(row[dcol]).strip() if pd.notna(row[dcol]) else ""
            if not drug or drug not in screens[cohort].columns:
                continue
            y_ser = screens[cohort][drug].dropna()
            common = (
                y_ser.index.intersection(fa_raw.dropna().index)
                .intersection(fb_raw.dropna().index)
                .intersection(meta.index)
            )
            common_lin = common[meta.loc[common, "OncotreeLineage"].isin(allowed)]
            if len(common_lin) < 25:
                Ar = fa_raw.loc[common_lin].to_numpy(dtype=float)
                Br = fb_raw.loc[common_lin].to_numpy(dtype=float)
                Ad = fa_drv.loc[common_lin].to_numpy(dtype=float)
                Bd = fb_drv.loc[common_lin].to_numpy(dtype=float)
                c00_r, c01_r = int(((Ar == 0) & (Br == 0)).sum()), int(((Ar == 0) & (Br == 1)).sum())
                c10_r, c11_r = int(((Ar == 1) & (Br == 0)).sum()), int(((Ar == 1) & (Br == 1)).sum())
                c00_d, c01_d = int(((Ad == 0) & (Bd == 0)).sum()), int(((Ad == 0) & (Bd == 1)).sum())
                c10_d, c11_d = int(((Ad == 1) & (Bd == 0)).sum()), int(((Ad == 1) & (Bd == 1)).sum())
                or_pos_d = int((np.maximum(Ad, Bd) > 0.5).sum()) if (a_bin and b_bin) else np.nan
                or_neg_d = int(len(common_lin) - or_pos_d) if (a_bin and b_bin) else np.nan
                excl_rows.append({
                    "claim_id": cid,
                    "lineage_scope": lin_scope,
                    "cohort": cohort,
                    "drug": drug,
                    "logic_type": str(row["logic_type"]),
                    "pair_type": "binary_x_binary" if (a_bin and b_bin) else ("mixed" if (a_bin or b_bin) else "continuous"),
                    "n_complete_case": int(len(common_lin)),
                    "raw_cells_00_01_10_11": f"{c00_r},{c01_r},{c10_r},{c11_r}",
                    "drv_cells_00_01_10_11": f"{c00_d},{c01_d},{c10_d},{c11_d}",
                    "p2_raw_gate_pass": bool(min(c00_r, c01_r, c10_r, c11_r) >= 5) if (a_bin and b_bin) else False,
                    "p2_drv_gate_pass": bool(min(c00_d, c01_d, c10_d, c11_d) >= 5) if (a_bin and b_bin) else False,
                    "drv_binary_or_1_0": f"{or_pos_d}/{or_neg_d}" if str(row["logic_type"]).upper() == "OR" else "",
                    "exclusion_reason": "n_complete_case < 25 pre-filter (also fails P2 4-cell >= 5 gate)",
                })
    excl_df = pd.DataFrame(excl_rows)
    out_excl = OUT / "audit_prefilter_excluded.csv"
    excl_df.to_csv(out_excl, index=False)
    print(f"[PreFilter] Wrote {out_excl} ({len(excl_df)} rows):")
    print(excl_df.to_string(index=False))


if __name__ == "__main__":
    main()
