#!/usr/bin/env python3
"""WO-N06 Step 1b Targeted Refinements (Pre-Step-2 Verification).

Addresses every methodological refinement requested after Step 1:
  1b-A1: High-precision n11 x variance-ratio calibration grid:
         n11 in {5, 8, 10, 12, 15, 20, 30}, het_11 var_ratio in {2, 4, 8, 16} + homo, het_A, het_B
         - Analytic methods (ols, hc3, hc4, hc2_bm): N = 5,000 per cell (Wilson 95% +/- 0.006)
         - Resampling (carrier_only_hc3, wb_webb6, and strat_fl_hc3 on key nulls): N = 2,000 (B = 499)
  1b-A2: Exact power cost of HC4 and carrier_only_hc3 across n11 x delta in {0.75, 1.00, 1.25}
         under both homoscedastic and het_A (SD=3) regimes (N = 2,000 analytic; N = 1,000 resampling)
  1b-B:  Unsupervised (y-free) Z-neighbor RCS (top-3 correlated neighbors of A, B) tested on BOTH
         strong-neighbor (|r| >= 0.65) AND anti-circularity moderate-neighbor (|r| in [0.30, 0.50])
         M1 smooth/hinge nulls + correlated power (N = 500)
  1b-C:  M5 non-identifiability check:
         (i) Synthetic DepMap Z (p=200) across k in {0, 5, 10, 20} for clean, PC1-5^2, PC6-20^2,
             diffuse PC1-20^2, and diffuse pairwise interactions (N = 500, B = 499)
         (ii) Direct variance-explained diagnostic on real n07 calibration nulls (PC1-5^2 vs PC6-10^2 vs PC11-20^2)

Usage:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/n40_step1b_refinements.py [n_jobs]
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import n39_step1_diagnostics as n39
from interaudit.core import center_within, factorize_codes, orthonormal_basis, project_out, rcs_basis
from interaudit.kernel import quadratic_kernel_test
from interaudit.perm import build_variance_strata

OUT = ROOT / "results" / "n40"
ALPHA = 0.05
B_RESAMP = 499


def _fast_fl_hc3_only(
    fit: dict,
    Q: np.ndarray,
    codes: np.ndarray,
    strata: np.ndarray,
    B: int,
    seed: int,
) -> float:
    """Fast vectorized HC3-studentized FL permutation p-value using exact BLAS projection."""
    if not fit["ok"]:
        return np.nan
    yr = fit["yr"]
    xr = fit["xr"]
    sxx = fit["sxx"]
    n = len(yr)
    inv_one_m_h = 1.0 / np.clip(1.0 - fit["lev"], 1e-6, None)
    xr2_h = (xr * inv_one_m_h) ** 2
    U_full = n39._build_u_full(Q, codes, n)
    abs_hc3 = abs(fit["t_hc3"]) - 1e-12

    st, _ = factorize_codes(strata)
    perm_groups = [g for k in range(int(st.max()) + 1) if (g := np.flatnonzero(st == k)).shape[0] >= 2]
    rng = np.random.default_rng(seed)
    P = np.broadcast_to(yr[:, None], (n, B)).copy()
    for g in perm_groups:
        order = np.argsort(rng.random((g.shape[0], B)), axis=0)
        P[g, :] = yr[g[order]]
    Pr = P - U_full @ (U_full.T @ P)
    b_hat = (xr @ Pr) / sxx
    E = Pr - np.outer(xr, b_hat)
    h_p = b_hat / (np.sqrt(np.maximum(xr2_h @ (E * E), 1e-30)) / sxx)
    cnt = int(np.sum(np.abs(h_p) >= abs_hc3))
    return (1.0 + cnt) / (B + 1.0)


def _fast_wb_webb6(fit: dict, Q: np.ndarray, codes: np.ndarray, B: int, seed: int) -> float:
    if not fit["ok"]:
        return np.nan
    yr = fit["yr"]
    xr = fit["xr"]
    sxx = fit["sxx"]
    n = len(yr)
    inv_one_m_h = 1.0 / np.clip(1.0 - fit["lev"], 1e-6, None)
    xr2_h = (xr * inv_one_m_h) ** 2
    U_full = n39._build_u_full(Q, codes, n)
    abs_hc3 = abs(fit["t_hc3"]) - 1e-12

    rng = np.random.default_rng(seed)
    W = n39.WEBB6_PTS[rng.integers(0, 6, size=(n, B))]
    P = yr[:, None] * W
    Pr = P - U_full @ (U_full.T @ P)
    b_hat = (xr @ Pr) / sxx
    E = Pr - np.outer(xr, b_hat)
    h_p = b_hat / (np.sqrt(np.maximum(xr2_h @ (E * E), 1e-30)) / sxx)
    cnt = int(np.sum(np.abs(h_p) >= abs_hc3))
    return (1.0 + cnt) / (B + 1.0)


# =============================================================================
# PART 1b-A1: High-Precision EXACT-REALIZED n11 x Variance-Ratio Grid (N=5,000 / N=2,000)
# =============================================================================

def _draw_exact_n11(
    rng: np.random.Generator,
    n: int,
    p_B: float,
    target_n11: int,
    design: str = "fixed_n11",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate binary (A, B) with exact realized n11 (without replacement) or 4-cell-gated Bernoulli."""
    if design == "fixed_n11":
        n_B = int(round(n * p_B))
        n10 = max(5, int(round(target_n11 * (1.0 - p_B) / p_B)))
        perm = rng.permutation(n)
        idx_B1 = perm[:n_B]
        idx_B0 = perm[n_B:]
        B = np.zeros(n, dtype=np.float64)
        B[idx_B1] = 1.0
        A = np.zeros(n, dtype=np.float64)
        A[idx_B1[:target_n11]] = 1.0
        A[idx_B0[:n10]] = 1.0
        return A, B, target_n11
    if design == "corner_min5":
        # Extreme audit-gate corner: all 3 minor cells fixed at exact audit boundary (n11=target, n10=5, n01=5)
        perm = rng.permutation(n)
        A = np.zeros(n, dtype=np.float64)
        B = np.zeros(n, dtype=np.float64)
        A[perm[:target_n11]] = 1.0
        B[perm[:target_n11]] = 1.0
        A[perm[target_n11 : target_n11 + 5]] = 1.0
        B[perm[target_n11 + 5 : target_n11 + 10]] = 1.0
        return A, B, target_n11
    if design == "bern_4cell_ge5":
        p_A = target_n11 / (n * p_B)
        for _ in range(2000):
            A = (rng.random(n) < p_A).astype(np.float64)
            B = (rng.random(n) < p_B).astype(np.float64)
            n11 = int(np.sum((A > 0) & (B > 0)))
            n10 = int(np.sum((A > 0) & (B == 0)))
            n01 = int(np.sum((A == 0) & (B > 0)))
            n00 = n - n11 - n10 - n01
            if min(n00, n01, n10, n11) >= 5:
                return A, B, n11
        return _draw_exact_n11(rng, n, p_B, target_n11, design="fixed_n11")
    raise ValueError(f"Unknown design={design!r}")


def _run_a1_cell(args: tuple) -> dict:
    if len(args) == 5:
        target_n11, het_mode, n_analytic, n_resamp, do_strat_fl = args
        design = "fixed_n11"
    else:
        target_n11, het_mode, n_analytic, n_resamp, do_strat_fl, design = args
    n, G = 900, 20
    p_B = 0.30

    cnt = {m: 0 for m in ("ols", "hc3", "hc4", "hc2_bm", "carrier_only_hc3", "wb_webb6", "strat_fl_hc3")}
    n11_list = []
    min_cell_list = []
    nu_list = []

    for r in range(n_analytic):
        seed = n39.det_seed(f"1bA1:{design}:{target_n11}:{het_mode}:{r}")
        rng = np.random.default_rng(seed)
        codes = np.repeat(np.arange(G, dtype=np.int64), n // G)
        rng.shuffle(codes)
        A, B, n11 = _draw_exact_n11(rng, n, p_B, target_n11, design=design)
        n10 = int(np.sum((A > 0) & (B == 0)))
        n01 = int(np.sum((A == 0) & (B > 0)))
        n00 = n - n11 - n10 - n01
        n11_list.append(n11)
        min_cell_list.append(min(n00, n01, n10, n11))

        g_eff = rng.normal(0.0, 0.35, size=G)
        sd = np.ones(n, dtype=np.float64)
        if het_mode == "het_A_v9":
            sd[A > 0] = 3.0
        elif het_mode == "het_B_v9":
            sd[B > 0] = 3.0
        elif het_mode.startswith("het_11_v"):
            vr = float(het_mode.split("_v")[1])
            sd[(A > 0) & (B > 0)] = np.sqrt(vr)

        x = A * B
        y = g_eff[codes] - 0.5 * A - 0.3 * B + rng.normal(size=n) * sd
        Q = orthonormal_basis([A, B], codes)
        fit = n39.fit_parametric_suite(y, x, Q, codes)
        nu_list.append(fit["nu_bm"])

        if fit["p_ols"] <= ALPHA: cnt["ols"] += 1
        if fit["p_hc3"] <= ALPHA: cnt["hc3"] += 1
        if fit["p_hc4"] <= ALPHA: cnt["hc4"] += 1
        if fit["p_hc2_bm"] <= ALPHA: cnt["hc2_bm"] += 1

        if r < n_resamp:
            st_c = A.astype(np.int64)
            if _fast_fl_hc3_only(fit, Q, codes, st_c, B_RESAMP, seed + 11) <= ALPHA:
                cnt["carrier_only_hc3"] += 1
            if _fast_wb_webb6(fit, Q, codes, B_RESAMP, seed + 23) <= ALPHA:
                cnt["wb_webb6"] += 1
            if do_strat_fl:
                st_la = build_variance_strata(codes, carrier_a=A, carrier_b=B, x_test=fit["xr"])
                if _fast_fl_hc3_only(fit, Q, codes, st_la, B_RESAMP, seed + 37) <= ALPHA:
                    cnt["strat_fl_hc3"] += 1

    res = dict(
        design=design,
        target_n11=target_n11, het_mode=het_mode,
        min_n11=int(np.min(n11_list)),
        med_n11=float(np.median(n11_list)),
        max_n11=int(np.max(n11_list)),
        min_cell_obs=int(np.min(min_cell_list)),
        med_nu_bm=float(np.median(nu_list)),
        n_analytic=n_analytic, n_resamp=n_resamp, do_strat_fl=do_strat_fl,
    )
    for m in ("ols", "hc3", "hc4", "hc2_bm"):
        lo, hi = n39.wilson_ci(cnt[m], n_analytic)
        res[f"{m}_rate"] = cnt[m] / n_analytic
        res[f"{m}_lo"], res[f"{m}_hi"] = lo, hi
    for m in ("carrier_only_hc3", "wb_webb6"):
        if n_resamp > 0:
            lo, hi = n39.wilson_ci(cnt[m], n_resamp)
            res[f"{m}_rate"] = cnt[m] / n_resamp
            res[f"{m}_lo"], res[f"{m}_hi"] = lo, hi
        else:
            res[f"{m}_rate"] = res[f"{m}_lo"] = res[f"{m}_hi"] = np.nan
    if do_strat_fl and n_resamp > 0:
        lo, hi = n39.wilson_ci(cnt["strat_fl_hc3"], n_resamp)
        res["strat_fl_hc3_rate"] = cnt["strat_fl_hc3"] / n_resamp
        res["strat_fl_hc3_lo"], res["strat_fl_hc3_hi"] = lo, hi
    else:
        res["strat_fl_hc3_rate"] = res["strat_fl_hc3_lo"] = res["strat_fl_hc3_hi"] = np.nan
    return res


def run_part_a1(n_jobs: int) -> pd.DataFrame:
    tasks = []
    n11_grid = (5, 8, 10, 12, 15, 20, 30)
    het_modes = ("homo", "het_A_v9", "het_B_v9", "het_11_v2", "het_11_v4", "het_11_v8", "het_11_v16")
    resamp_modes = {"homo", "het_A_v9", "het_B_v9", "het_11_v4", "het_11_v16"}
    strat_modes = {"homo", "het_11_v16"}
    for n11 in n11_grid:
        for het in het_modes:
            n_res = 2000 if het in resamp_modes else 0
            do_st = het in strat_modes
            tasks.append((n11, het, 5000, n_res, do_st, "fixed_n11"))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        rows = list(ex.map(_run_a1_cell, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "part1b_A1_grid.csv", index=False)
    print(f"[1b-A1] Done {len(df)} exact-realized-n11 cells (N=5,000 analytic / N=2,000 resamp) in {time.time() - t0:.1f}s")

    # 4-cell audit-gate sensitivity: bern_4cell_ge5 + extreme corner_min5 (n10=n01=5)
    sens_tasks = []
    for design in ("bern_4cell_ge5", "corner_min5"):
        for n11 in (5, 8, 10, 12):
            for het in ("homo", "het_A_v9", "het_11_v16"):
                sens_tasks.append((n11, het, 5000, 2000, False, design))
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        srows = list(ex.map(_run_a1_cell, sens_tasks))
    dfs = pd.DataFrame(srows)
    dfs.to_csv(OUT / "part1b_A1_gate_sens.csv", index=False)
    print(f"[1b-A1-sens] Done {len(dfs)} 4-cell-gate sensitivity cells in {time.time() - t1:.1f}s")
    return df


def _run_a1_ols_fl_cell(args: tuple) -> dict:
    """Exact realized-n11 comparison of conventional homoscedastic OLS-t vs HC3-studentized
    Freedman-Lane permutation across pure lineage-only, variance-group (lineage x A), and
    carrier-only (A) strata on the identical fixed_n11 seed sequence as 1b-A1.
    """
    target_n11, het_mode, n_rep = args
    n, G = 900, 20
    p_B = 0.30
    methods = (
        "lin_only_ols_fl", "lin_only_hc3_fl",
        "vgrp_ols_fl", "vgrp_hc3_fl",
        "carr_ols_fl", "carr_hc3_fl",
    )
    cnt = {m: 0 for m in methods}
    n11_list = []

    for r in range(n_rep):
        seed = n39.det_seed(f"1bA1:fixed_n11:{target_n11}:{het_mode}:{r}")
        rng = np.random.default_rng(seed)
        codes = np.repeat(np.arange(G, dtype=np.int64), n // G)
        rng.shuffle(codes)
        A, B, n11 = _draw_exact_n11(rng, n, p_B, target_n11, design="fixed_n11")
        n11_list.append(n11)

        g_eff = rng.normal(0.0, 0.35, size=G)
        sd = np.ones(n, dtype=np.float64)
        if het_mode == "het_A_v9":
            sd[A > 0] = 3.0
        elif het_mode == "het_B_v9":
            sd[B > 0] = 3.0
        elif het_mode.startswith("het_11_v"):
            vr = float(het_mode.split("_v")[1])
            sd[(A > 0) & (B > 0)] = np.sqrt(vr)

        x = A * B
        y = g_eff[codes] - 0.5 * A - 0.3 * B + rng.normal(size=n) * sd
        Q = orthonormal_basis([A, B], codes)
        fit = n39.fit_parametric_suite(y, x, Q, codes)

        p_lo_t, p_lo_h = n39.stratified_fl_both(fit, Q, codes, codes, B=B_RESAMP, seed=seed + 101)
        st_vg = build_variance_strata(codes, carrier_a=A, carrier_b=B, x_test=fit["xr"])
        p_vg_t, p_vg_h = n39.stratified_fl_both(fit, Q, codes, st_vg, B=B_RESAMP, seed=seed + 103)
        st_c = A.astype(np.int64)
        p_ca_t, p_ca_h = n39.stratified_fl_both(fit, Q, codes, st_c, B=B_RESAMP, seed=seed + 107)

        if p_lo_t <= ALPHA: cnt["lin_only_ols_fl"] += 1
        if p_lo_h <= ALPHA: cnt["lin_only_hc3_fl"] += 1
        if p_vg_t <= ALPHA: cnt["vgrp_ols_fl"] += 1
        if p_vg_h <= ALPHA: cnt["vgrp_hc3_fl"] += 1
        if p_ca_t <= ALPHA: cnt["carr_ols_fl"] += 1
        if p_ca_h <= ALPHA: cnt["carr_hc3_fl"] += 1

    res = dict(
        design="fixed_n11",
        target_n11=target_n11,
        het_mode=het_mode,
        min_n11=int(np.min(n11_list)),
        med_n11=float(np.median(n11_list)),
        max_n11=int(np.max(n11_list)),
        n_rep=n_rep,
    )
    for m in methods:
        lo, hi = n39.wilson_ci(cnt[m], n_rep)
        res[f"{m}_rate"] = cnt[m] / n_rep
        res[f"{m}_lo"] = lo
        res[f"{m}_hi"] = hi
    return res


def run_a1_ols_fl_fixed_n11(n_jobs: int = 8) -> pd.DataFrame:
    t0 = time.time()
    n11_grid = [5, 8, 10, 12, 15, 20, 30]
    tasks = [(n11, hm, 2000) for hm in ("homo", "het_11_v16") for n11 in n11_grid]
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        rows = list(ex.map(_run_a1_ols_fl_cell, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "part1b_A1_ols_fl_fixed.csv", index=False)
    print(f"[1b-A1-olsfl] Done {len(df)} exact-n11 FL OLS-t vs HC3 cells in {time.time() - t0:.1f}s")
    return df


# =============================================================================
# PART 1b-A2: Exact Power Cost of HC4 & carrier_only_hc3 (Exact Realized n11)
# =============================================================================

def _run_a2_cell(args: tuple) -> dict:
    target_n11, het_mode, delta, n_analytic, n_resamp = args
    n, G = 900, 20
    p_B = 0.30
    cnt = {m: 0 for m in ("ols", "hc3", "hc4", "hc2_bm", "carrier_only_hc3", "strat_fl_hc3", "wb_webb6")}

    for r in range(n_analytic):
        seed = n39.det_seed(f"1bA2:fixed_n11:{target_n11}:{het_mode}:{delta}:{r}")
        rng = np.random.default_rng(seed)
        codes = np.repeat(np.arange(G, dtype=np.int64), n // G)
        rng.shuffle(codes)
        A, B, _ = _draw_exact_n11(rng, n, p_B, target_n11, design="fixed_n11")
        g_eff = rng.normal(0.0, 0.35, size=G)
        sd = np.ones(n, dtype=np.float64)
        if het_mode == "het_A_v9":
            sd[A > 0] = 3.0
        x = A * B
        y = g_eff[codes] - 0.5 * A - 0.3 * B + delta * x + rng.normal(size=n) * sd
        Q = orthonormal_basis([A, B], codes)
        fit = n39.fit_parametric_suite(y, x, Q, codes)
        if fit["p_ols"] <= ALPHA: cnt["ols"] += 1
        if fit["p_hc3"] <= ALPHA: cnt["hc3"] += 1
        if fit["p_hc4"] <= ALPHA: cnt["hc4"] += 1
        if fit["p_hc2_bm"] <= ALPHA: cnt["hc2_bm"] += 1

        if r < n_resamp:
            if _fast_fl_hc3_only(fit, Q, codes, A.astype(np.int64), B_RESAMP, seed + 11) <= ALPHA:
                cnt["carrier_only_hc3"] += 1
            st_la = build_variance_strata(codes, carrier_a=A, carrier_b=B, x_test=fit["xr"])
            if _fast_fl_hc3_only(fit, Q, codes, st_la, B_RESAMP, seed + 23) <= ALPHA:
                cnt["strat_fl_hc3"] += 1
            if _fast_wb_webb6(fit, Q, codes, B_RESAMP, seed + 37) <= ALPHA:
                cnt["wb_webb6"] += 1

    res = dict(target_n11=target_n11, het_mode=het_mode, delta=delta, n_analytic=n_analytic, n_resamp=n_resamp)
    for m in ("ols", "hc3", "hc4", "hc2_bm"):
        res[m] = cnt[m] / n_analytic
    for m in ("carrier_only_hc3", "strat_fl_hc3", "wb_webb6"):
        res[m] = cnt[m] / n_resamp if n_resamp > 0 else np.nan
    return res


def run_part_a2(n_jobs: int) -> pd.DataFrame:
    tasks = []
    for het in ("homo", "het_A_v9"):
        for n11 in (5, 8, 10, 12, 15, 20, 30):
            for delta in (0.75, 1.00, 1.25):
                n_res = 1000 if (n11 in (5, 8, 10, 15, 30) and delta in (0.75, 1.00)) else 0
                tasks.append((n11, het, delta, 2000, n_res))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        rows = list(ex.map(_run_a2_cell, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "part1b_A2_power.csv", index=False)
    print(f"[1b-A2] Done {len(df)} power cells in {time.time() - t0:.1f}s")
    return df


# =============================================================================
# PART 1b-B: Unsupervised (y-free) Z-Neighbor RCS (Strong & Anti-Circularity Moderate)
# =============================================================================

_Z_ABS_CORR: np.ndarray | None = None
_TOP_NBRS: np.ndarray | None = None


def _get_nbr_cache() -> tuple[dict, np.ndarray]:
    global _Z_ABS_CORR, _TOP_NBRS
    cache = n39._get_b_cache()
    if _TOP_NBRS is None:
        # Purely unsupervised correlation matrix within Z (ZERO use of y!)
        C = np.abs(cache["Cmat"]).copy()
        np.fill_diagonal(C, -1.0)
        _Z_ABS_CORR = C
        # Top-5 neighbors per gene
        _TOP_NBRS = np.argsort(-C, axis=1)[:, :5]
    return cache, _TOP_NBRS


def _run_b_nbr_scenario(args: tuple) -> dict:
    scenario, corr_regime, param, n_rep = args
    cache, top_nbrs = _get_nbr_cache()
    Z, codes, Cmat = cache["Z"], cache["codes"], cache["Cmat"]
    n, p = cache["n"], cache["p"]

    # Pre-build moderate-correlation triples (k, i, j) where |r(k,i)|, |r(k,j)| in [0.30, 0.50] and k NOT in top-3 of i or j
    mod_triples = []
    if corr_regime == "moderate_30_50":
        absC = np.abs(Cmat)
        for k in cache["hub_idx"]:
            cand = np.flatnonzero((absC[k] >= 0.30) & (absC[k] <= 0.50))
            # Filter pairs (i, j) from cand where k is NOT in top-3 neighbors of i or j and |r(i,j)| >= 0.30
            good = [u for u in cand if k not in top_nbrs[u, :3]]
            if len(good) >= 2:
                for a_idx in range(min(len(good), 25)):
                    for b_idx in range(a_idx + 1, min(len(good), 25)):
                        u, v = good[a_idx], good[b_idx]
                        if absC[u, v] >= 0.30:
                            mod_triples.append((int(k), int(u), int(v)))

    cnt = {m: 0 for m in ("naive_ols", "lin_rcs_hc3", "znbr3_rcs_hc3", "znbr3_rcs_hc4", "znbr3_rcs_hc2bm", "ia_cf_hc2bm")}

    for rep in range(n_rep):
        seed = n39.det_seed(f"1bB:{scenario}:{corr_regime}:{param}:{rep}")
        rng = np.random.default_rng(seed)
        g_lin = rng.normal(0.0, 0.35, size=int(codes.max()) + 1)
        bg = Z[:, rng.choice(p, size=5, replace=False)] @ rng.normal(size=5)
        bg = 0.4 * (bg - bg.mean()) / max(bg.std(), 1e-12)
        eps = rng.normal(0.0, 1.0, size=n)
        y_base = g_lin[codes] + bg + eps

        if scenario.startswith("pwr_"):
            pair = cache["corr_pairs"][rng.integers(len(cache["corr_pairs"]))]
            i, j = int(pair[0]), int(pair[1])
            A, B_feat = Z[:, i], Z[:, j]
            w = A * B_feat
            Q_m = orthonormal_basis([A, B_feat], codes)
            wr = project_out(w, Q_m, codes)
            wr = wr / max(np.std(wr), 1e-12)
            r_t = float(param)
            nl_a = -0.25 * (1.0 / (1.0 + np.exp(-2.0 * A)))
            y = y_base + 0.3 * A - 0.3 * B_feat + nl_a + wr * (r_t / np.sqrt(1.0 - r_t * r_t) * np.std(eps))
        else:
            if corr_regime == "strong_ge65":
                k = int(rng.choice(cache["hub_idx"]))
                nbrs = np.flatnonzero((np.abs(Cmat[k]) >= 0.65) & (np.arange(p) != k))
                if len(nbrs) >= 2:
                    i, j = rng.choice(nbrs, size=2, replace=False)
                else:
                    i, j = rng.choice(np.argsort(-np.abs(Cmat[k]))[1:6], size=2, replace=False)
                i, j = int(i), int(j)
            else:
                k, i, j = mod_triples[rng.integers(len(mod_triples))]
            A, B_feat = Z[:, i], Z[:, j]
            zk = Z[:, k]
            V = 0.12
            if scenario == "m1_q80_hinge":
                s = -np.maximum(zk - np.percentile(zk, 80), 0.0)
            elif scenario == "m1_q85_step":
                s = -(zk >= np.percentile(zk, 85)).astype(np.float64)
            elif scenario == "m1_q92_hinge":
                s = -np.maximum(zk - np.percentile(zk, 92), 0.0)
            elif scenario == "m1_smooth_sigmoid":
                s = -1.0 / (1.0 + np.exp(-2.0 * zk))
            elif scenario == "m1_smooth_exp":
                s = -np.exp(0.7 * np.clip(zk, -4.0, 4.0))
            elif scenario == "m1_smooth_quad":
                s = -(zk ** 2)
            elif scenario == "m1_unscreened_corr":
                # True nonlinear driver k is excluded from BOTH neighbor search and cross-fit screening
                s = -np.maximum(zk - np.percentile(zk, 85), 0.0)
            elif scenario == "m1_multi_nl_10":
                others = rng.choice([h for h in cache["hub_idx"] if h != k], size=9, replace=False)
                hubs10 = np.concatenate([[k], others])
                s = np.zeros(n, dtype=np.float64)
                for idx_m, hm in enumerate(hubs10):
                    zm = Z[:, hm]
                    comp = -np.maximum(zm - np.percentile(zm, 85), 0.0) if idx_m % 2 == 0 else -(zm ** 2)
                    comp = (comp - comp.mean()) / max(comp.std(), 1e-12)
                    s += (2.0 if idx_m == 0 else 1.0) * comp
            else:
                raise ValueError(scenario)
            s = (s - s.mean()) / max(s.std(), 1e-12)
            y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))

        x = A * B_feat
        # 1. naive_ols
        f_lin = n39.fit_parametric_suite(y, x, orthonormal_basis([A, B_feat], codes), codes)
        # 2. lin_rcs_hc3
        Q_rcs = orthonormal_basis([rcs_basis(A, 4), rcs_basis(B_feat, 4)], codes)
        f_rcs = n39.fit_parametric_suite(y, x, Q_rcs, codes)
        # 3. Unsupervised Z-neighbor RCS (ZERO y usage!): union of top-3 neighbors of i and j (excluding i, j)
        excl_k = k if (not scenario.startswith("pwr_") and scenario == "m1_unscreened_corr") else None
        nbr_set = []
        for idx_g in list(top_nbrs[i, :5]) + list(top_nbrs[j, :5]):
            ig = int(idx_g)
            if ig in (i, j) or ig == excl_k:
                continue
            if ig not in nbr_set:
                nbr_set.append(ig)
            # Keep up to 3 neighbors per target (same budget as top-3 union)
            if len(nbr_set) >= 6:
                break
        if excl_k is None:
            # Exact union of top-3 neighbors of i and j (identical to previous runs)
            nbr_set = []
            for idx_g in list(top_nbrs[i, :3]) + list(top_nbrs[j, :3]):
                ig = int(idx_g)
                if ig not in (i, j) and ig not in nbr_set:
                    nbr_set.append(ig)
        cols_znbr = [rcs_basis(A, 4), rcs_basis(B_feat, 4)] + [rcs_basis(Z[:, ig], 4) for ig in nbr_set]
        Q_znbr = orthonormal_basis(cols_znbr, codes)
        f_znbr = n39.fit_parametric_suite(y, x, Q_znbr, codes)
        # 4. Cross-fit OOF hinge for direct side-by-side comparison
        eta_oof = n39._crossfit_oof_hinge(y, cache, excluded_gene=excl_k)
        f_cf = n39.fit_parametric_suite(y, x, orthonormal_basis([Q_rcs, eta_oof], codes), codes)

        if f_lin["p_ols"] <= ALPHA: cnt["naive_ols"] += 1
        if f_rcs["p_hc3"] <= ALPHA: cnt["lin_rcs_hc3"] += 1
        if f_znbr["p_hc3"] <= ALPHA: cnt["znbr3_rcs_hc3"] += 1
        if f_znbr["p_hc4"] <= ALPHA: cnt["znbr3_rcs_hc4"] += 1
        if f_znbr["p_hc2_bm"] <= ALPHA: cnt["znbr3_rcs_hc2bm"] += 1
        if f_cf["p_hc2_bm"] <= ALPHA: cnt["ia_cf_hc2bm"] += 1

    res = dict(scenario=scenario, corr_regime=corr_regime, param=param, n_rep=n_rep)
    for m, k_hit in cnt.items():
        lo, hi = n39.wilson_ci(k_hit, n_rep)
        res[f"{m}_rate"] = k_hit / n_rep
        res[f"{m}_lo"], res[f"{m}_hi"] = lo, hi
    return res


def run_part_b(n_jobs: int) -> pd.DataFrame:
    tasks = [
        # All 8 Step-1 M1 scenarios under strong_ge65 (including restored m1_q92_hinge, m1_smooth_exp, m1_unscreened_corr)
        ("m1_q80_hinge", "strong_ge65", 0.12, 500),
        ("m1_q85_step", "strong_ge65", 0.12, 500),
        ("m1_q92_hinge", "strong_ge65", 0.12, 500),
        ("m1_smooth_sigmoid", "strong_ge65", 0.12, 500),
        ("m1_smooth_exp", "strong_ge65", 0.12, 500),
        ("m1_smooth_quad", "strong_ge65", 0.12, 500),
        ("m1_multi_nl_10", "strong_ge65", 0.12, 500),
        ("m1_unscreened_corr", "strong_ge65", 0.12, 500),
        # Anti-circularity moderate_30_50 regime (true driver NOT in top-3 neighbors of A or B)
        ("m1_q80_hinge", "moderate_30_50", 0.12, 500),
        ("m1_q85_step", "moderate_30_50", 0.12, 500),
        ("m1_q92_hinge", "moderate_30_50", 0.12, 500),
        ("m1_smooth_sigmoid", "moderate_30_50", 0.12, 500),
        ("m1_smooth_exp", "moderate_30_50", 0.12, 500),
        ("m1_smooth_quad", "moderate_30_50", 0.12, 500),
        # Correlated power benchmarks
        ("pwr_cont_corr_r15", "corr_pairs", 0.15, 500),
        ("pwr_cont_corr_r20", "corr_pairs", 0.20, 500),
        ("pwr_cont_corr_r25", "corr_pairs", 0.25, 500),
    ]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        rows = list(ex.map(_run_b_nbr_scenario, tasks))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "part1b_B_zneighbor.csv", index=False)
    print(f"[1b-B] Done {len(df)} scenarios (N=500 each) in {time.time() - t0:.1f}s")
    return df


# =============================================================================
# PART 1b-C: M5 Non-Identifiability Sweep (k=0,5,10,20) + Real-Covariate n07 Check
#   Explicitly separates THREE distinct regimes:
#     (i)   y-free linear-adjusted Q = [Z, PC1..k^2] (p=200 < n=928) -> reduces omission bias (mild 0.062-0.076 lift) & exposes M5 (p_zfree_k*)
#     (ii)  y-free Q = [PC1..k, PC1..k^2] omitting linear Z          -> linear omission  (p_yfree_k*)
#     (iii) legacy fixed y-dependent rcs(y_oof) without refitting    -> refit artifact   (p_k*)
#   and on p=5,000-5,083 > n=300-712 real-covariate synthetic n07 nulls compares:
#     - y-free [PC, PC^2] (missing linear Z),
#     - fixed OOF + PC^2 (squares only) vs fixed OOF + PC^2 + PC cross-terms,
#     - shipped orthogonalized in-permutation GCV-Ridge Freedman-Lane + PC^2 (raw X & rank-INT X).
# =============================================================================

_C1B_CACHE: dict | None = None


def _get_c1b_cache() -> dict:
    global _C1B_CACHE
    if _C1B_CACHE is None:
        base = n39._get_c_cache()
        Z, Zc, codes = base["Z"], base["Zc"], base["codes"]
        U, sv, _ = np.linalg.svd(Zc, full_matrices=False)
        pcs20 = U[:, :20] * sv[:20]
        pcs20 = pcs20 / np.maximum(pcs20.std(axis=0, keepdims=True), 1e-12)
        pcq_map = {k: np.hstack([pcs20[:, :k], pcs20[:, :k] ** 2]) if k > 0 else np.empty((len(Zc), 0)) for k in (0, 5, 10, 20)}
        q_free_map = {
            k: orthonormal_basis([pcq_map[k]] if k > 0 else [], codes)
            for k in (0, 5, 10, 20)
        }
        q_zfree_map = {
            k: orthonormal_basis([Z] + ([pcs20[:, :k] ** 2] if k > 0 else []), codes)
            for k in (0, 5, 10, 20)
        }
        _C1B_CACHE = dict(
            base=base, pcs20=pcs20, pcq_map=pcq_map, q_free_map=q_free_map, q_zfree_map=q_zfree_map
        )
    return _C1B_CACHE


def _run_c1b_rep(args: tuple) -> dict:
    scenario, rep = args
    c1b = _get_c1b_cache()
    cache = c1b["base"]
    Z, Zc, codes, pcs20 = cache["Z"], cache["Zc"], cache["codes"], c1b["pcs20"]
    n, p = cache["n"], cache["p"]
    seed = n39.det_seed(f"1bC:{scenario}:{rep}")
    rng = np.random.default_rng(seed)

    g_lin = rng.normal(0.0, 0.35, size=int(codes.max()) + 1)
    if scenario == "pure_gauss_null":
        y_base = g_lin[codes] + rng.normal(0.0, 1.0, size=n)
    else:
        lin_sig = Z[:, rng.choice(p, size=10, replace=False)] @ rng.normal(size=10)
        lin_sig = 0.5 * (lin_sig - lin_sig.mean()) / max(lin_sig.std(), 1e-12)
        y_base = g_lin[codes] + lin_sig + rng.normal(0.0, 1.0, size=n)
    V = 0.12

    if scenario in ("pure_gauss_null", "clean"):
        y = y_base
    elif scenario == "pc1_5_quad":
        w = rng.normal(size=5)
        s = (pcs20[:, :5] ** 2) @ w
        s = (s - s.mean()) / max(s.std(), 1e-12)
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    elif scenario == "pc6_20_quad":
        w = rng.normal(size=15)
        s = (pcs20[:, 5:20] ** 2) @ w
        s = (s - s.mean()) / max(s.std(), 1e-12)
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    elif scenario == "diffuse_pc1_20_quad":
        w = rng.normal(size=20)
        s = (pcs20 ** 2) @ w
        s = (s - s.mean()) / max(s.std(), 1e-12)
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    elif scenario == "diffuse_pair_12":
        s = np.zeros(n, dtype=np.float64)
        for _ in range(10):
            i, j = rng.choice(p, size=2, replace=False)
            s += rng.choice((-1.0, 1.0)) * (Zc[:, i] * Zc[:, j])
        s = (s - s.mean()) / max(s.std(), 1e-12)
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    else:
        raise ValueError(scenario)

    y_oof, _ = n39._oof_ridge_and_hinge(y, cache)
    out = dict(scenario=scenario, rep=rep)
    pg = cache["perm_groups"]
    K_off = cache["K_off"]
    for idx_k, k in enumerate((0, 5, 10, 20)):
        pseed = seed + 11 + idx_k * 7
        # 1. y-free OLS linear-adjusted Q = [Z, PC1..k^2] (reduces linear omission, exposes M5; mild 0.062-0.076 residual anti-conservatism)
        out[f"p_zfree_k{k}"] = n39._kernel_perm_p(K_off, y, c1b["q_zfree_map"][k], codes, pg, B_RESAMP, pseed)
        # 2. y-free WITHOUT linear Z: Q = [PC1..k, PC1..k^2] (linear omission diagnostic)
        out[f"p_yfree_k{k}"] = n39._kernel_perm_p(K_off, y, c1b["q_free_map"][k], codes, pg, B_RESAMP, pseed)
        # 3. Legacy fixed y-dependent Q = [rcs(y_oof), PC1..k, PC1..k^2] (NOT refitted inside perms)
        cols_ydep = [rcs_basis(y_oof, 4)] + ([c1b["pcq_map"][k]] if k > 0 else [])
        Q_ydep = orthonormal_basis(cols_ydep, codes)
        out[f"p_k{k}"] = n39._kernel_perm_p(K_off, y, Q_ydep, codes, pg, B_RESAMP, pseed)
    return out


def run_part_c(n_jobs: int) -> pd.DataFrame:
    scenarios = ("pure_gauss_null", "clean", "pc1_5_quad", "pc6_20_quad", "diffuse_pc1_20_quad", "diffuse_pair_12")
    tasks = [(sc, r) for sc in scenarios for r in range(500)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        rows = list(ex.map(_run_c1b_rep, tasks, chunksize=20))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "part1b_C_m5_ksweep.csv", index=False)
    print(f"[1b-C] Done {len(df)} M5 k-sweep reps (z-free, y-free, fixed-y_oof) in {time.time() - t0:.1f}s")
    return df


_N07_WORKER_CACHE: dict[str, dict] | None = None


def _get_n07_set_cache() -> dict[str, dict]:
    global _N07_WORKER_CACHE
    if _N07_WORKER_CACHE is None:
        bz = np.load(ROOT / "results/n07/bundle.npz", allow_pickle=True)
        meta = pd.read_csv(ROOT / "results/n07/datasets.csv")
        sc_map: dict[str, dict] = {}
        for st in meta["set"].unique():
            X = np.asarray(bz[f"{st}/X"], dtype=np.float64)
            L = np.asarray(bz[f"{st}/L"], dtype=np.float64)
            if np.allclose(L.sum(axis=1), 1.0):
                codes = np.argmax(L, axis=1).astype(np.int64)
            else:
                codes = np.where(L.sum(axis=1) > 0.5, np.argmax(L, axis=1) + 1, 0).astype(np.int64)
            codes = factorize_codes(codes)[0]
            Xc = center_within(X, codes)
            sd = Xc.std(axis=0, keepdims=True)
            keep = sd[0] > 1e-10
            Zs = Xc[:, keep] / sd[:, keep]
            n, p = Zs.shape
            U, sv, _ = np.linalg.svd(Zs, full_matrices=False)
            pcs20 = U[:, :20] * sv[:20]
            pcs20 = pcs20 / np.maximum(pcs20.std(axis=0, keepdims=True), 1e-12)
            q_lin = {k: orthonormal_basis([pcs20[:, :k]], codes) for k in (5, 10, 20)}
            q_tot = {k: orthonormal_basis([pcs20[:, :k], pcs20[:, :k] ** 2], codes) for k in (5, 10, 20)}
            cross_map = {
                k: np.column_stack([pcs20[:, a] * pcs20[:, b] for a in range(k) for b in range(a + 1, k)])
                for k in (5, 10, 20)
            }
            # Exact generating scale of n07_calib4.py: per-gene rank-INT followed by within-lineage centering
            R_int = stats.rankdata(X, axis=0, method="average")
            X_int = stats.norm.ppf((R_int - 0.5) / float(n))
            Xic = center_within(X_int, codes)
            sdi = Xic.std(axis=0, keepdims=True)
            keepi = sdi[0] > 1e-10
            Zsi = Xic[:, keepi] / sdi[:, keepi]
            Ui, svi, _ = np.linalg.svd(Zsi, full_matrices=False)
            pcs20_int = Ui[:, :20] * svi[:20]
            pcs20_int = pcs20_int / np.maximum(pcs20_int.std(axis=0, keepdims=True), 1e-12)
            q_tot_int = {k: orthonormal_basis([pcs20_int[:, :k], pcs20_int[:, :k] ** 2], codes) for k in (5, 10, 20)}

            G = Zs @ Zs.T
            Z2 = Zs * Zs
            K_off = (G * G - Z2 @ Z2.T) / float(p * (p - 1))
            pg = [g for c in range(int(codes.max()) + 1) if (g := np.flatnonzero(codes == c)).shape[0] >= 2]
            sc_map[str(st)] = dict(
                n=n, p=p, X=X, X_int=X_int, codes=codes, pcs20=pcs20, q_lin=q_lin, q_tot=q_tot,
                q_tot_int=q_tot_int, cross_map=cross_map, K_off=K_off, pg=pg,
            )
        _N07_WORKER_CACHE = sc_map
    return _N07_WORKER_CACHE


def _run_n07_unit(args: tuple) -> tuple[dict, dict]:
    st, ds, kind, B_k = args
    sc = _get_n07_set_cache()[st]
    bz = np.load(ROOT / "results/n07/bundle.npz", allow_pickle=True)
    codes, pcs20 = sc["codes"], sc["pcs20"]
    y = np.asarray(bz[f"ds{ds}/y"], dtype=np.float64)
    en = np.asarray(bz[f"ds{ds}/en"], dtype=np.float64)
    enq = np.asarray(bz[f"ds{ds}/enq"], dtype=np.float64)
    stump = np.asarray(bz[f"ds{ds}/stump"], dtype=np.float64)
    yc = center_within(y, codes)

    rng_g = np.random.default_rng(n39.det_seed(f"n07_gauss:{ds}"))
    yg = center_within(rng_g.normal(size=sc["n"]), codes)

    def _r2(vec: np.ndarray, Q: np.ndarray) -> float:
        tot = float(vec @ vec)
        if tot <= 1e-18 or Q.shape[1] == 0:
            return 0.0
        pr = Q.T @ vec
        return float(pr @ pr) / tot

    row_r2 = dict(ds=ds, set=st, kind=kind, n=sc["n"], p=sc["p"])
    for k in (5, 10, 20):
        ql, qt = sc["q_lin"][k], sc["q_tot"][k]
        r2_l = _r2(yc, ql)
        r2_t = _r2(yc, qt)
        q_el = orthonormal_basis([en, pcs20[:, :k]], codes)
        q_et = orthonormal_basis([en, pcs20[:, :k], pcs20[:, :k] ** 2], codes)
        row_r2[f"r2_lin_k{k}"] = r2_l
        row_r2[f"r2_tot_k{k}"] = r2_t
        row_r2[f"dr2_quad_given_lin_k{k}"] = r2_t - r2_l
        row_r2[f"dr2_quad_given_en_lin_k{k}"] = _r2(yc, q_et) - _r2(yc, q_el)
        row_r2[f"dr2_noise_k{k}"] = _r2(yg, qt) - _r2(yg, ql)

    base_ydep = [en, enq, stump, rcs_basis(en, 4)]
    row_k = dict(ds=ds, set=st, kind=kind, n=sc["n"], p=sc["p"])
    for k in (0, 5, 10, 20):
        pc_cols = [pcs20[:, :k], pcs20[:, :k] ** 2] if k > 0 else []
        Q_free = sc["q_tot"][k] if k > 0 else np.empty((sc["n"], 0))
        Q_free_int = sc["q_tot_int"][k] if k > 0 else np.empty((sc["n"], 0))
        Q_ydep = orthonormal_basis(base_ydep + pc_cols, codes)
        sd_k = n39.det_seed(f"n07k:{ds}:{k}")
        row_k[f"p_yfree_k{k}"] = n39._kernel_perm_p(sc["K_off"], y, Q_free, codes, sc["pg"], B_k, sd_k)
        row_k[f"p_ydep_k{k}"] = n39._kernel_perm_p(sc["K_off"], y, Q_ydep, codes, sc["pg"], B_k, sd_k)
        # Raw-scale (transformation-mismatched stress test) via shipped API
        kr_api = quadratic_kernel_test(
            sc["X"], y, Q_free, codes, B=B_k, seed=sd_k, off_diagonal=True, linear_adjustment="auto"
        )
        assert kr_api.linear_adjustment_used == "ridge_gcv"
        row_k[f"p_refit_k{k}"] = kr_api.p_perm
        # Scale-matched rank-INT (exact generating scale of n07_calib4.py) via shipped API
        kr_int = quadratic_kernel_test(
            sc["X_int"], y, Q_free_int, codes, B=B_k, seed=sd_k, off_diagonal=True, linear_adjustment="auto"
        )
        assert kr_int.linear_adjustment_used == "ridge_gcv"
        row_k[f"p_refit_int_k{k}"] = kr_int.p_perm
        if k > 0:
            Q_cross = orthonormal_basis(base_ydep + pc_cols + [sc["cross_map"][k]], codes)
            row_k[f"p_ydep_cross_k{k}"] = n39._kernel_perm_p(sc["K_off"], y, Q_cross, codes, sc["pg"], B_k, sd_k)
    return row_r2, row_k


def inspect_n07_real_pc_variance(n_jobs: int = 8, B_k: int = 499) -> str:
    """Decompose linear PC R^2 vs incremental quadratic dR^2_quad|lin across all 288 real-covariate
    synthetic n07 nulls (p=5,000 > n~465), and compare four kernel specifications:
      (1) y-free [PC, PC^2] omitting linear Z,
      (2) fixed y-dependent OOF + PC^2 (squares only),
      (3) fixed y-dependent OOF + PC^2 + k(k-1)/2 PC cross-products,
      (4) exact orthogonalized in-permutation GCV-Ridge Freedman-Lane + PC^2.
    Saves results/n40/part1b_C_n07_real_r2.csv and results/n40/part1b_C_n07_kernel_diag.csv.
    """
    bpath = ROOT / "results/n07/bundle.npz"
    mpath = ROOT / "results/n07/datasets.csv"
    if not bpath.exists() or not mpath.exists():
        return (
            "[n07 check skipped: results/n07/bundle.npz or results/n07/datasets.csv not found. "
            "Place the companion Zenodo n07 bundle into results/n07/ to re-run this block; "
            "note scripts/n36_make_tables.py reads the shipped results/n40/part1b_C_n07_*.csv "
            "directly without requiring the 347 MB bundle.]"
        )

    t0 = time.time()
    meta = pd.read_csv(mpath)
    sets = meta["set"].unique()
    tasks = [(str(r["set"]), int(r["ds"]), str(r["kind"]), B_k) for _, r in meta.iterrows()]
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        out_pairs = list(ex.map(_run_n07_unit, tasks, chunksize=8))

    df_r2 = pd.DataFrame([p[0] for p in out_pairs])
    df_k = pd.DataFrame([p[1] for p in out_pairs])
    df_r2.to_csv(OUT / "part1b_C_n07_real_r2.csv", index=False)
    df_k.to_csv(OUT / "part1b_C_n07_kernel_diag.csv", index=False)

    lines = [
        f"## REAL-COVARIATE SYNTHETIC n07 NULL DECOMPOSITION (all {len(df_r2)} nulls across {len(sets)} drug sets, median n={int(df_r2['n'].median())})"
    ]
    for k in (5, 10, 20):
        med_l = df_r2[f"r2_lin_k{k}"].median()
        med_t = df_r2[f"r2_tot_k{k}"].median()
        med_dq = df_r2[f"dr2_quad_given_lin_k{k}"].median()
        q25, q75 = df_r2[f"dr2_quad_given_lin_k{k}"].quantile([0.25, 0.75])
        med_deq = df_r2[f"dr2_quad_given_en_lin_k{k}"].median()
        med_ns = df_r2[f"dr2_noise_k{k}"].median()
        lines.append(
            f"  k={k:2d}: R2_lin={med_l:.4f} | R2_tot(lin+sq)={med_t:.4f} | "
            f"dR2_quad|lin={med_dq:.4f} (IQR {q25:.4f}-{q75:.4f}; Gaussian noise={med_ns:.4f}) | "
            f"dR2_quad|(en+lin)={med_deq:.4f}"
        )
    lines.append("  By null kind (median dR2_quad|lin at k=5, 10, 20):")
    for kind, g in df_r2.groupby("kind", sort=True):
        lines.append(
            f"    {kind:10s} (n={len(g):2d}): k=5 {g['dr2_quad_given_lin_k5'].median():.4f} | "
            f"k=10 {g['dr2_quad_given_lin_k10'].median():.4f} | k=20 {g['dr2_quad_given_lin_k20'].median():.4f}"
        )

    lines.append(f"\n## REAL-COVARIATE SYNTHETIC n07 KERNEL FPR DIAGNOSTIC (all {len(df_k)} nulls, p={int(df_k['p'].min())}-{int(df_k['p'].max())}, n={int(df_k['n'].min())}-{int(df_k['n'].max())}, median n={int(df_k['n'].median())}, B={B_k})")
    for label, sub in [
        ("ALL 288 nulls", df_k),
        ("Linear nulls (lin25/40/55, n=96)", df_k[df_k["kind"].isin(["lin25", "lin40", "lin55"])]),
        ("Nonlinear nulls (quad/hinge/ceil, n=128)", df_k[df_k["kind"].isin(["quadhub", "quadrand", "hinge", "ceil"])]),
        ("Pure additive nonlinear (quad/hinge excl ceil, n=96)", df_k[df_k["kind"].isin(["quadhub", "quadrand", "hinge"])]),
        ("Semi/t3 nulls (n=64)", df_k[df_k["kind"].isin(["semi", "t3"])]),
    ]:
        s_free = "  ".join(f"k={k}:{(sub[f'p_yfree_k{k}']<=ALPHA).mean():.3f}" for k in (0, 5, 10, 20))
        s_ydep = "  ".join(f"k={k}:{(sub[f'p_ydep_k{k}']<=ALPHA).mean():.3f}" for k in (0, 5, 10, 20))
        s_cr = "  ".join(f"k={k}:{(sub[f'p_ydep_cross_k{k}']<=ALPHA).mean():.3f}" for k in (5, 10, 20))
        s_rf = "  ".join(f"k={k}:{(sub[f'p_refit_k{k}']<=ALPHA).mean():.3f}" for k in (0, 5, 10, 20))
        s_rfi = "  ".join(f"k={k}:{(sub[f'p_refit_int_k{k}']<=ALPHA).mean():.3f}" for k in (0, 5, 10, 20))
        lines.append(f"  {label}:")
        lines.append(f"    y-free PC^2 (no lin Z)           | {s_free}")
        lines.append(f"    fixed OOF + PC^2                 | {s_ydep}")
        lines.append(f"    fixed OOF + PC^2 + PC cross      |         {s_cr}")
        lines.append(f"    in-perm GCV-Ridge (raw X)        | {s_rf}")
        lines.append(f"    in-perm GCV-Ridge (rank-INT X)   | {s_rfi}")

    print(f"[1b-n07] Done real-covariate n07 decomposition + 4-spec kernel diag (B={B_k}) in {time.time() - t0:.1f}s")
    return "\n".join(lines)


def summarize_1b(dfA1: pd.DataFrame, dfA2: pd.DataFrame, dfB: pd.DataFrame, dfC: pd.DataFrame, n07_txt: str) -> None:
    lines = ["=== WO-N06 STEP 1b TARGETED REFINEMENTS SUMMARY (alpha=0.05) ===\n"]

    lines.append("## 1b-A1: High-Precision n11 x Variance-Ratio Grid (Analytic N=5,000; Resampling N=2,000, B=499)")
    hdr = f"{'n11':>4s} {'het':>10s} {'m11':>4s} {'mNu':>5s} | {'ols':>17s} | {'hc3':>17s} | {'hc4':>17s} | {'hc2_bm':>17s} | {'carr_hc3':>17s} | {'wb_webb6':>17s} | {'strat_hc3':>17s}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for _, r in dfA1.iterrows():
        def fm(m):
            v = r[f"{m}_rate"]
            if np.isnan(v):
                return f"{'—':>17s}"
            return f"{v:.3f}[{r[f'{m}_lo']:.3f},{r[f'{m}_hi']:.3f}]"
        lines.append(
            f"{int(r['target_n11']):4d} {r['het_mode']:>10s} {r['med_n11']:4.0f} {r['med_nu_bm']:5.1f} | "
            f"{fm('ols')} | {fm('hc3')} | {fm('hc4')} | {fm('hc2_bm')} | {fm('carrier_only_hc3')} | {fm('wb_webb6')} | {fm('strat_fl_hc3')}"
        )

    lines.append("\n## 1b-A1-olsfl: Exact Realized-n11 Conventional Homoscedastic OLS-t vs HC3-Studentized FL (N=2,000, B=499)")
    olsfl_path = OUT / "part1b_A1_ols_fl_fixed.csv"
    if olsfl_path.exists():
        dfF = pd.read_csv(olsfl_path)
        hdrF = f"{'n11':>4s} {'het':>10s} | {'lin_ols_fl':>17s} | {'lin_hc3_fl':>17s} | {'vgrp_ols_fl':>17s} | {'vgrp_hc3_fl':>17s} | {'carr_ols_fl':>17s} | {'carr_hc3_fl':>17s}"
        lines.append(hdrF)
        lines.append("-" * len(hdrF))
        for _, r in dfF.iterrows():
            def fmf(m):
                return f"{r[f'{m}_rate']:.3f}[{r[f'{m}_lo']:.3f},{r[f'{m}_hi']:.3f}]"
            lines.append(
                f"{int(r['target_n11']):4d} {r['het_mode']:>10s} | "
                f"{fmf('lin_only_ols_fl')} | {fmf('lin_only_hc3_fl')} | "
                f"{fmf('vgrp_ols_fl')} | {fmf('vgrp_hc3_fl')} | "
                f"{fmf('carr_ols_fl')} | {fmf('carr_hc3_fl')}"
            )

    lines.append("\n## 1b-A1-sens: 4-Cell Audit-Gate Sensitivity (bern_4cell_ge5 & corner_min5; N=5,000 / N=2,000)")
    gs_path = OUT / "part1b_A1_gate_sens.csv"
    if gs_path.exists():
        dfS = pd.read_csv(gs_path)
        hdrS = f"{'design':>15s} {'n11':>4s} {'het':>10s} {'min11':>5s} {'med11':>5s} {'minC':>4s} | {'hc3':>17s} | {'hc4':>17s} | {'hc2_bm':>17s} | {'carr_hc3':>17s} | {'wb_webb6':>17s}"
        lines.append(hdrS)
        lines.append("-" * len(hdrS))
        for _, r in dfS.iterrows():
            def fms(m):
                v = r[f"{m}_rate"]
                if np.isnan(v):
                    return f"{'—':>17s}"
                return f"{v:.3f}[{r[f'{m}_lo']:.3f},{r[f'{m}_hi']:.3f}]"
            lines.append(
                f"{r['design']:>15s} {int(r['target_n11']):4d} {r['het_mode']:>10s} "
                f"{int(r['min_n11']):5d} {r['med_n11']:5.0f} {int(r['min_cell_obs']):4d} | "
                f"{fms('hc3')} | {fms('hc4')} | {fms('hc2_bm')} | {fms('carrier_only_hc3')} | {fms('wb_webb6')}"
            )

    lines.append("\n## 1b-A2: Exact Power Cost of HC4 & carrier_only_hc3 (Analytic N=2,000; Resampling N=1,000)")
    hdr2 = f"{'het':>8s} {'n11':>4s} {'d':>4s} | {'ols':>6s} {'hc3':>6s} {'hc4':>6s} {'hc2bm':>6s} | {'carr':>6s} {'strat':>6s} {'webb6':>6s}"
    lines.append(hdr2)
    lines.append("-" * len(hdr2))
    for _, r in dfA2.iterrows():
        f3 = lambda v: f"{v:6.3f}" if np.isfinite(v) else f"{'—':>6s}"
        lines.append(
            f"{r['het_mode']:>8s} {int(r['target_n11']):4d} {r['delta']:4.2f} | "
            f"{f3(r['ols'])} {f3(r['hc3'])} {f3(r['hc4'])} {f3(r['hc2_bm'])} | "
            f"{f3(r['carrier_only_hc3'])} {f3(r['strat_fl_hc3'])} {f3(r['wb_webb6'])}"
        )

    lines.append("\n## 1b-B: Unsupervised (y-free) Z-Neighbor RCS (top-3) vs lin_rcs & cross-fit (N=500)")
    hdrB = f"{'regime':>14s} {'scenario':>18s} | {'naive':>6s} {'rcs_hc3':>7s} {'znbr_hc3':>8s} {'znbr_hc4':>8s} {'znbr_bm':>7s} {'cf_bm':>6s}"
    lines.append(hdrB)
    lines.append("-" * len(hdrB))
    for _, r in dfB.iterrows():
        lines.append(
            f"{r['corr_regime']:>14s} {r['scenario']:>18s} | "
            f"{r['naive_ols_rate']:6.3f} {r['lin_rcs_hc3_rate']:7.3f} {r['znbr3_rcs_hc3_rate']:8.3f} "
            f"{r['znbr3_rcs_hc4_rate']:8.3f} {r['znbr3_rcs_hc2bm_rate']:7.3f} {r['ia_cf_hc2bm_rate']:6.3f}"
        )

    lines.append("\n## 1b-C1: M5 Sweep k in {0, 5, 10, 20} — y-FREE OLS LINEAR-ADJUSTED Q = [Z, PC1..k^2] (Reduces Linear Omission, Mild 0.062-0.076 Lift, Exposes M5; N=500, B=499)")
    hdrC = f"{'scenario':>22s} | {'k=0':>17s} | {'k=5':>17s} | {'k=10':>17s} | {'k=20':>17s}"
    lines.append(hdrC)
    lines.append("-" * len(hdrC))
    for sc, g in dfC.groupby("scenario", sort=False):
        parts = []
        for k in (0, 5, 10, 20):
            col = f"p_zfree_k{k}"
            if col not in g.columns:
                parts.append(f"{'—':>17s}")
                continue
            hit = int((g[col] <= ALPHA).sum())
            lo, hi = n39.wilson_ci(hit, len(g))
            parts.append(f"{hit/len(g):.3f}[{lo:.3f},{hi:.3f}]")
        lines.append(f"{sc:>22s} | " + " | ".join(parts))

    lines.append("\n## 1b-C2: M5 Sweep — y-FREE WITHOUT LINEAR Z: Q = [PC1..k, PC1..k^2] (Linear Main-Effect Omission; N=500, B=499)")
    lines.append(hdrC)
    lines.append("-" * len(hdrC))
    for sc, g in dfC.groupby("scenario", sort=False):
        parts = []
        for k in (0, 5, 10, 20):
            col = f"p_yfree_k{k}"
            if col not in g.columns:
                parts.append(f"{'—':>17s}")
                continue
            hit = int((g[col] <= ALPHA).sum())
            lo, hi = n39.wilson_ci(hit, len(g))
            parts.append(f"{hit/len(g):.3f}[{lo:.3f},{hi:.3f}]")
        lines.append(f"{sc:>22s} | " + " | ".join(parts))

    lines.append("\n## 1b-C3: M5 Sweep — LEGACY FIXED rcs(y_oof) WITHOUT PERMUTATION REFITTING (Artifact Demo, N=500)")
    lines.append(hdrC)
    lines.append("-" * len(hdrC))
    for sc, g in dfC.groupby("scenario", sort=False):
        parts = []
        for k in (0, 5, 10, 20):
            hit = int((g[f"p_k{k}"] <= ALPHA).sum())
            lo, hi = n39.wilson_ci(hit, len(g))
            parts.append(f"{hit/len(g):.3f}[{lo:.3f},{hi:.3f}]")
        lines.append(f"{sc:>22s} | " + " | ".join(parts))

    lines.append("\n" + n07_txt)
    txt = "\n".join(lines) + "\n"
    (OUT / "step1b_summary.txt").write_text(txt)
    print("\n" + txt)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    n_jobs = 8
    only: set[str] | None = None
    for arg in sys.argv[1:]:
        if arg.startswith("--only="):
            only = {s.strip() for s in arg.split("=", 1)[1].split(",") if s.strip()}
        elif arg.isdigit():
            n_jobs = min(8, int(arg))
    t0 = time.time()
    dfA1 = run_part_a1(n_jobs) if (only is None or "A1" in only) else pd.read_csv(OUT / "part1b_A1_grid.csv")
    if only is None or "A1_olsfl" in only:
        run_a1_ols_fl_fixed_n11(n_jobs)
    dfA2 = run_part_a2(n_jobs) if (only is None or "A2" in only) else pd.read_csv(OUT / "part1b_A2_power.csv")
    dfB = run_part_b(n_jobs) if (only is None or "B" in only) else pd.read_csv(OUT / "part1b_B_zneighbor.csv")
    dfC = run_part_c(n_jobs) if (only is None or "C" in only) else pd.read_csv(OUT / "part1b_C_m5_ksweep.csv")
    n07_txt = inspect_n07_real_pc_variance(n_jobs=n_jobs, B_k=499) if (only is None or "n07" in only) else ""
    summarize_1b(dfA1, dfA2, dfB, dfC, n07_txt)
    print(f"[n40] Total Step 1b runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
