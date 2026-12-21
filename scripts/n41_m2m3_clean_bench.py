#!/usr/bin/env python3
"""WO-N06 Clean Deterministic Benchmark for M2 (Passenger/TMB), M3 (chrX/Sex), and Clean Null.

Fixes two v1 benchmark flaws flagged in peer review:
  1. Uses deterministic CRC32 seeds (never salted Python hash()).
  2. In M2 (null_passenger_tmb), separates `driver_depleted` (n11 < 5 at driver tier)
     explicitly instead of hardcoding p = 1.0, AND evaluates TMB/MSI-adjusted all_nonsyn HC4
     so readers see both driver curation and TMB adjustment separately.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("INTERAUDIT_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT))

from interaudit.core import deterministic_seed, ols_fit, orthonormal_basis, rcs_basis

BUNDLE = ROOT / "results" / "n32" / "sim_bundle.npz"
OUT = ROOT / "results" / "n41"
OUT.mkdir(parents=True, exist_ok=True)

LONG_PASSENGERS = ["TTN", "CSMD1", "SYNE2", "MUC16", "RYR2", "OBSCN", "USH2A", "LRP1B", "FAT4", "DST", "NBEA", "SON"]


def wilson(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    z = 1.959964
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def main(n_rep: int = 2000) -> None:
    t0 = time.time()
    B = np.load(BUNDLE, allow_pickle=True)
    Z, codes = B["Z"].astype(float), B["codes"].astype(int)
    tmb, msi, sex = B["tmb"].astype(float), B["msi"].astype(float), B["sex"].astype(float)
    X_x = B["X_chrx"].astype(float)
    mut_genes = list(B["mut_genes"])
    g2i = {g: i for i, g in enumerate(mut_genes)}
    all_ns = B["all_nonsyn"].astype(float)
    drv_mat = B["driver_mat"].astype(float)
    uncorr_pairs = B["uncorr_pairs"]
    n = Z.shape[0]

    log_tmb = np.log1p(np.maximum(tmb, 0.0))
    log_msi = np.log1p(np.maximum(msi, 0.0))
    msi_hi = (msi > 20.0).astype(float)
    confs = [log_tmb, log_msi, msi_hi, sex]
    lt_std = (log_tmb - log_tmb.mean()) / max(log_tmb.std(), 1e-12)
    sx_std = (sex - sex.mean()) / max(sex.std(), 1e-12)
    pas_pool = [g for g in LONG_PASSENGERS if g in g2i]

    rows = []
    for scen, eff in [
        ("null_clean_pure", 0.0),
        ("null_clean", 0.0),
        ("null_passenger_tmb", 0.12),
        ("null_sex_chrx", 0.08),
    ]:
        # Precompute top-3 unsupervised Z neighbors once for znbr3 diagnostic on clean nulls
        C_abs = np.abs(np.corrcoef(Z, rowvar=False))
        np.fill_diagonal(C_abs, -1.0)
        top3_nbr = np.argsort(-C_abs, axis=1)[:, :3]
        for rep in range(n_rep):
            rng = np.random.default_rng(deterministic_seed("n41", scen, eff, rep))
            g_lin = rng.normal(0.0, 0.35, size=int(codes.max()) + 1)
            if scen == "null_clean_pure":
                bg = 0.0
            else:
                bg_idx = rng.choice(Z.shape[1], size=5, replace=False)
                bg = Z[:, bg_idx] @ rng.normal(size=5)
                bg = 0.4 * (bg - bg.mean()) / max(bg.std(), 1e-12)
            y_base = g_lin[codes] + bg + rng.normal(0.0, 1.0, size=n)

            if scen in ("null_clean_pure", "null_clean"):
                pair = uncorr_pairs[rng.integers(len(uncorr_pairs))]
                ia_p, ib_p = int(pair[0]), int(pair[1])
                A0, B0 = Z[:, ia_p], Z[:, ib_p]
                y = y_base + 0.3 * A0 - 0.3 * B0
                f_naive = ols_fit(y, A0 * B0, orthonormal_basis([A0, B0], None), None, compute_drop=False, compute_bm=False)
                f_hc3 = ols_fit(y, A0 * B0, orthonormal_basis([A0, B0], codes), codes, compute_drop=False, compute_bm=False)
                Q_ia = orthonormal_basis(confs + [rcs_basis(A0, 4), rcs_basis(B0, 4)], codes)
                f_ia = ols_fit(y, A0 * B0, Q_ia, codes, compute_drop=False, compute_bm=True)
                nbrs = []
                for ig in list(top3_nbr[ia_p]) + list(top3_nbr[ib_p]):
                    ig_i = int(ig)
                    if ig_i not in (ia_p, ib_p) and ig_i not in nbrs:
                        nbrs.append(ig_i)
                Q_zn = orthonormal_basis(
                    confs + [rcs_basis(A0, 4), rcs_basis(B0, 4)] + [rcs_basis(Z[:, ig], 4) for ig in nbrs],
                    codes,
                )
                f_zn = ols_fit(y, A0 * B0, Q_zn, codes, compute_drop=False, compute_bm=False)
                rows.append(dict(
                    scenario=scen, rep=rep, status="ok", n11_drv=np.nan,
                    p_naive_ols=f_naive.p_ols, p_lin_hc3=f_hc3.p_hc3,
                    p_tmb_nonsyn_hc4=f_ia.p_hc4, p_interaudit_hc4=f_ia.p_hc4,
                    p_interaudit_hc2bm=f_ia.p_hc2_bm, p_znbr3_hc4=f_zn.p_hc4,
                ))

            elif scen == "null_passenger_tmb":
                drv_name = str(rng.choice(["BRAF", "TP53", "KRAS"]))
                pas_name = str(rng.choice(pas_pool))
                ia, ib = g2i[drv_name], g2i[pas_name]
                A0, B0 = all_ns[:, ia], all_ns[:, ib]
                Ad, Bd = drv_mat[:, ia], drv_mat[:, ib]
                y = y_base - 0.5 * Ad - lt_std * np.sqrt(eff / (1.0 - eff) * np.var(y_base))
                f_naive = ols_fit(y, A0 * B0, orthonormal_basis([A0, B0], None), None, compute_drop=False, compute_bm=False)
                f_hc3 = ols_fit(y, A0 * B0, orthonormal_basis([A0, B0], codes), codes, compute_drop=False, compute_bm=False)
                # TMB+MSI+Sex adjusted on all_nonsyn (shows TMB adjustment alone!)
                Q_ns = orthonormal_basis(confs + [A0, B0], codes)
                f_ns = ols_fit(y, A0 * B0, Q_ns, codes, compute_drop=False, compute_bm=False)
                # Curated driver tier: explicitly separate driver_depleted (n11 < 5) instead of hardcoding p=1.0!
                n11_d = int(np.sum((Ad > 0) & (Bd > 0)))
                if n11_d < 5:
                    rows.append(dict(
                        scenario=scen, rep=rep, status="driver_depleted", n11_drv=n11_d,
                        p_naive_ols=f_naive.p_ols, p_lin_hc3=f_hc3.p_hc3,
                        p_tmb_nonsyn_hc4=f_ns.p_hc4, p_interaudit_hc4=np.nan,
                        p_interaudit_hc2bm=np.nan, p_znbr3_hc4=np.nan,
                    ))
                else:
                    Q_d = orthonormal_basis(confs + [Ad, Bd], codes)
                    f_d = ols_fit(y, Ad * Bd, Q_d, codes, compute_drop=False, compute_bm=True)
                    rows.append(dict(
                        scenario=scen, rep=rep, status="ok", n11_drv=n11_d,
                        p_naive_ols=f_naive.p_ols, p_lin_hc3=f_hc3.p_hc3,
                        p_tmb_nonsyn_hc4=f_ns.p_hc4, p_interaudit_hc4=f_d.p_hc4,
                        p_interaudit_hc2bm=f_d.p_hc2_bm, p_znbr3_hc4=np.nan,
                    ))

            elif scen == "null_sex_chrx":
                i, j = rng.choice(X_x.shape[1], size=2, replace=False)
                A0, B0 = X_x[:, i], X_x[:, j]
                y = y_base + sx_std * np.sqrt(eff / (1.0 - eff) * np.var(y_base)) + 0.25 * (A0 + B0)
                f_naive = ols_fit(y, A0 * B0, orthonormal_basis([A0, B0], None), None, compute_drop=False, compute_bm=False)
                f_hc3 = ols_fit(y, A0 * B0, orthonormal_basis([A0, B0], codes), codes, compute_drop=False, compute_bm=False)
                Q_ia = orthonormal_basis(confs + [rcs_basis(A0, 4), rcs_basis(B0, 4)], codes)
                f_ia = ols_fit(y, A0 * B0, Q_ia, codes, compute_drop=False, compute_bm=True)
                rows.append(dict(
                    scenario=scen, rep=rep, status="ok", n11_drv=np.nan,
                    p_naive_ols=f_naive.p_ols, p_lin_hc3=f_hc3.p_hc3,
                    p_tmb_nonsyn_hc4=f_ia.p_hc4, p_interaudit_hc4=f_ia.p_hc4,
                    p_interaudit_hc2bm=f_ia.p_hc2_bm, p_znbr3_hc4=np.nan,
                ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "m2m3_clean_raw.csv", index=False)

    sum_rows = []
    lines = [f"=== WO-N06 CLEAN M2/M3/CLEAN-NULL BENCHMARK (N={n_rep}, deterministic CRC32) ==="]
    for sc, g in df.groupby("scenario", sort=False):
        n_dep = int((g["status"] == "driver_depleted").sum())
        n_ok = int((g["status"] == "ok").sum())
        lines.append(f"\n[{sc}] N={len(g)} (ok={n_ok}, driver_depleted={n_dep})")
        for col in ["p_naive_ols", "p_lin_hc3", "p_tmb_nonsyn_hc4", "p_interaudit_hc4", "p_interaudit_hc2bm", "p_znbr3_hc4"]:
            v = g[col].dropna()
            if len(v) == 0:
                continue
            k05 = int((v <= 0.05).sum())
            p, lo, hi = wilson(k05, len(v))
            lines.append(f"  {col:22s}: {p:.4f} [{lo:.4f}, {hi:.4f}] (n_eval={len(v)})")
            sum_rows.append(dict(
                scenario=sc, method=col, n_total=len(g), n_eval=len(v), n_driver_depleted=n_dep,
                rej_05=round(p, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
            ))
    pd.DataFrame(sum_rows).to_csv(OUT / "m2m3_clean_summary.csv", index=False)
    txt = "\n".join(lines) + f"\n\nDone in {time.time() - t0:.1f}s.\n"
    (OUT / "m2m3_summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main(2000)
