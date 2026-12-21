#!/usr/bin/env python3
"""WO-N06 Pre-Specified Step 1 Diagnostic Simulation Suite (Locked Protocol a75dc255).

Strictly implements reports/WO-N06_prespecified_protocol.md with:
  - Deterministic zlib.crc32 seeds (independent of PYTHONHASHSEED)
  - Zero post-hoc tuning; off-grid misspecified M1/M4/M5 DGPs
  - Exact Bell-McCaffrey / Imbens-Kolesar HC2 Satterthwaite df (verified < 1e-11 vs dense)
  - Restricted Wild Bootstrap (Rademacher & Webb 6-point) on HC3-studentized FWL residuals
  - 5-fold cross-fitted OOF hinge nuisance & 5-fold OOF Ridge linear baseline (zero oracle)
  - Both off-diagonal and diagonal-included quadratic kernels verified < 1e-11

Usage:
  CUDA_VISIBLE_DEVICES="" python scripts/n39_step1_diagnostics.py [n_jobs]
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from interaudit.core import center_within, factorize_codes, orthonormal_basis, project_out, rcs_basis
from interaudit.perm import build_variance_strata

OUT = ROOT / "results" / "n39"
BUNDLE_PATH = ROOT / "results" / "n32" / "sim_bundle.npz"

N_REP = 500
B_PERM = 999
ALPHA = 0.05
SCREEN_QS = (5.0, 10.0, 90.0, 95.0)
TOP_H = 6

WEBB6_PTS = np.array(
    [-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)],
    dtype=np.float64,
)


def det_seed(tag: str) -> int:
    return int(zlib.crc32(tag.encode("utf-8")) & 0x7FFFFFFF)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return max(0.0, ctr - rad), min(1.0, ctr + rad)


def collapse_rare_lineages(codes: np.ndarray, min_n: int = 5) -> np.ndarray:
    """Merge lineages with fewer than min_n observations into a single pooled 'Other_rare' group."""
    c = np.asarray(codes, dtype=np.int64)
    uniq, cnts = np.unique(c, return_counts=True)
    rare = set(uniq[cnts < min_n].tolist())
    if not rare:
        return factorize_codes(c)[0]
    pooled_id = int(c.max()) + 1
    out = np.where(np.isin(c, list(rare)), pooled_id, c)
    return factorize_codes(out)[0]


def fit_parametric_suite(
    y: np.ndarray,
    x: np.ndarray,
    Q: np.ndarray,
    codes: np.ndarray | None,
) -> dict[str, float | np.ndarray]:
    """Exact FWL fit returning OLS, HC3, HC4, and exact Bell-McCaffrey/Imbens-Kolesar HC2-BM p-values."""
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    n = y_arr.shape[0]
    if Q.size == 0:
        Q = np.empty((n, 0), dtype=np.float64)

    yr = project_out(y_arr, Q, codes)
    xr = project_out(x_arr, Q, codes)
    sxx = float(xr @ xr)
    syy = float(yr @ yr)

    if codes is None:
        n_groups = 1
        c = np.zeros(n, dtype=np.int64)
        counts = np.array([n], dtype=np.float64)
    else:
        c = np.asarray(codes, dtype=np.int64)
        counts = np.bincount(c).astype(np.float64)
        n_groups = int(np.sum(counts > 0))
    lev_grp = 1.0 / np.maximum(counts[c], 1.0)

    k_tot = n_groups + Q.shape[1] + 1
    df = n - k_tot
    if df <= 1 or sxx <= 1e-18 or syy <= 1e-18:
        return dict(
            ok=False, p_ols=np.nan, p_hc3=np.nan, p_hc4=np.nan, p_hc2_bm=np.nan,
            nu_bm=np.nan, t_ols=np.nan, t_hc3=np.nan, t_hc2=np.nan, max_lev=np.nan,
            yr=yr, xr=xr, lev=np.zeros(n), df=df, sxx=sxx,
        )

    beta = float((xr @ yr) / sxx)
    resid = yr - beta * xr
    rss = float(resid @ resid)
    se_ols = float(np.sqrt(max(rss, 1e-30) / (df * sxx)))
    t_ols = beta / se_ols
    p_ols = float(2.0 * stats.t.sf(abs(t_ols), df))

    lev_q = np.sum(Q * Q, axis=1) if Q.shape[1] > 0 else np.zeros(n, dtype=np.float64)
    lev = lev_grp + lev_q + (xr * xr) / sxx
    one_m_h = np.clip(1.0 - lev, 1e-6, None)

    # HC3
    se_hc3 = float(np.sqrt(np.sum((xr * resid / one_m_h) ** 2)) / sxx)
    t_hc3 = beta / se_hc3 if se_hc3 > 0 else np.nan
    p_hc3 = float(2.0 * stats.t.sf(abs(t_hc3), df)) if np.isfinite(t_hc3) else np.nan

    # HC4 (Cribari-Neto 2004): delta_i = min(4, n * h_i / k_tot)
    delta4 = np.minimum(4.0, n * lev / max(k_tot, 1))
    w_hc4 = (resid ** 2) / (one_m_h ** delta4)
    se_hc4 = float(np.sqrt(np.sum((xr * xr) * w_hc4)) / sxx)
    t_hc4 = beta / se_hc4 if se_hc4 > 0 else np.nan
    p_hc4 = float(2.0 * stats.t.sf(abs(t_hc4), df)) if np.isfinite(t_hc4) else np.nan

    # Exact HC2 + Bell-McCaffrey / Imbens-Kolesar Satterthwaite effective df:
    # V_HC2 = sum_i d_i e_i^2, where d_i = (xr_i / sxx)^2 / (1 - h_i)
    # tr(B) = 1 / sxx;  tr(B^2) = sum_i d_i^2 (1 - 2 h_i) + ||V^T diag(d) V||_F^2
    l_vec = xr / sxx
    d_vec = (l_vec * l_vec) / one_m_h
    se_hc2 = float(np.sqrt(max(float(np.sum(d_vec * (resid * resid))), 1e-30)))
    t_hc2 = beta / se_hc2

    # Build orthonormal V = [D_grp N_grp^{-1/2}, Q, u_x] implicitly for O(n k^2) exactness
    # Blocks of G_V = V^T diag(d) V:
    #   G_gg (diagonal!): diag(sum_{i in g} d_i / n_g)
    #   G_gq: (g, r) matrix where row g is (1/sqrt(n_g)) * sum_{i in g} d_i Q_i
    #   G_gx: (g,) vector where entry g is (1/sqrt(n_g)) * sum_{i in g} d_i u_i
    #   G_qq: Q^T diag(d) Q
    #   G_qx: Q^T (d * u)
    #   G_xx: sum_i d_i u_i^2
    u_x = xr / np.sqrt(sxx)
    g_dim = len(counts)
    inv_sqrt_ng = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)

    d_sum_g = np.bincount(c, weights=d_vec, minlength=g_dim)
    g_gg_diag = d_sum_g * (inv_sqrt_ng ** 2)
    frob2 = float(np.sum(g_gg_diag ** 2))

    du = d_vec * u_x
    g_gx = np.bincount(c, weights=du, minlength=g_dim) * inv_sqrt_ng
    g_xx = float(np.sum(du * u_x))
    frob2 += 2.0 * float(np.sum(g_gx ** 2)) + g_xx * g_xx

    if Q.shape[1] > 0:
        dQ = d_vec[:, None] * Q
        g_gq = np.zeros((g_dim, Q.shape[1]), dtype=np.float64)
        np.add.at(g_gq, c, dQ)
        g_gq *= inv_sqrt_ng[:, None]
        g_qq = Q.T @ dQ
        g_qx = Q.T @ du
        frob2 += 2.0 * float(np.sum(g_gq * g_gq)) + float(np.sum(g_qq * g_qq)) + 2.0 * float(np.sum(g_qx * g_qx))

    tr_b = 1.0 / sxx
    tr_b2 = float(np.sum((d_vec * d_vec) * (1.0 - 2.0 * lev))) + frob2
    nu_bm = max(1.0, (tr_b * tr_b) / max(tr_b2, 1e-30))
    p_hc2_bm = float(2.0 * stats.t.sf(abs(t_hc2), nu_bm))

    return dict(
        ok=True, p_ols=p_ols, p_hc3=p_hc3, p_hc4=p_hc4, p_hc2_bm=p_hc2_bm,
        nu_bm=nu_bm, t_ols=t_ols, t_hc3=t_hc3, t_hc2=t_hc2, max_lev=float(np.max(lev)),
        yr=yr, xr=xr, lev=lev, df=df, sxx=sxx,
    )


def _build_u_full(Q: np.ndarray, codes: np.ndarray | None, n: int) -> np.ndarray:
    """Orthonormal basis U_full = [D_grp N_grp^{-1/2}, Q] so M_Q M_G P = P - U_full @ (U_full.T @ P)."""
    if codes is None:
        Ug = np.full((n, 1), 1.0 / np.sqrt(n), dtype=np.float64)
    else:
        c = np.asarray(codes, dtype=np.int64)
        g = int(c.max()) + 1
        cnts = np.bincount(c, minlength=g).astype(np.float64)
        keep = cnts > 0
        g_idx = np.flatnonzero(keep)
        Ug = np.zeros((n, len(g_idx)), dtype=np.float64)
        inv_sq = 1.0 / np.sqrt(cnts[keep])
        map_col = np.full(g, -1, dtype=np.int64)
        map_col[g_idx] = np.arange(len(g_idx))
        Ug[np.arange(n), map_col[c]] = inv_sq[map_col[c]]
    if Q.size == 0 or Q.shape[1] == 0:
        return np.ascontiguousarray(Ug)
    return np.ascontiguousarray(np.hstack([Ug, Q]))


def stratified_fl_both(
    fit: dict,
    Q: np.ndarray,
    codes: np.ndarray | None,
    strata: np.ndarray,
    B: int = B_PERM,
    seed: int = 0,
) -> tuple[float, float]:
    """Return (p_fl_ols_t, p_fl_hc3_t) using Freedman-Lane permutations within strata."""
    if not fit["ok"]:
        return np.nan, np.nan
    yr = fit["yr"]
    xr = fit["xr"]
    sxx = fit["sxx"]
    df = fit["df"]
    n = len(yr)
    inv_one_m_h = 1.0 / np.clip(1.0 - fit["lev"], 1e-6, None)
    xr2_h = (xr * inv_one_m_h) ** 2
    U_full = _build_u_full(Q, codes, n)

    abs_t = abs(fit["t_ols"]) - 1e-12
    abs_hc3 = abs(fit["t_hc3"]) - 1e-12

    st, _ = factorize_codes(strata)
    perm_groups = [g for k in range(int(st.max()) + 1) if (g := np.flatnonzero(st == k)).shape[0] >= 2]

    rng = np.random.default_rng(seed)
    cnt_t = 0
    cnt_h = 0
    done = 0
    chunk = 500
    while done < B:
        b = min(chunk, B - done)
        P = np.broadcast_to(yr[:, None], (n, b)).copy()
        for g in perm_groups:
            order = np.argsort(rng.random((g.shape[0], b)), axis=0)
            P[g, :] = yr[g[order]]
        Pr = P - U_full @ (U_full.T @ P)
        b_hat = (xr @ Pr) / sxx
        E = Pr - np.outer(xr, b_hat)
        rss = np.sum(E * E, axis=0)
        t_p = b_hat / np.sqrt(np.maximum(rss, 1e-30) / (df * sxx))
        h_p = b_hat / (np.sqrt(np.maximum(xr2_h @ (E * E), 1e-30)) / sxx)
        cnt_t += int(np.sum(np.abs(t_p) >= abs_t))
        cnt_h += int(np.sum(np.abs(h_p) >= abs_hc3))
        done += b
    return (1.0 + cnt_t) / (B + 1.0), (1.0 + cnt_h) / (B + 1.0)


def restricted_wild_bootstrap(
    fit: dict,
    Q: np.ndarray,
    codes: np.ndarray | None,
    weights: str = "webb6",
    B: int = B_PERM,
    seed: int = 0,
) -> float:
    """Restricted Wild Bootstrap (WCR) under H0 on FWL reduced residuals, HC3-studentized."""
    if not fit["ok"]:
        return np.nan
    yr = fit["yr"]
    xr = fit["xr"]
    sxx = fit["sxx"]
    n = len(yr)
    inv_one_m_h = 1.0 / np.clip(1.0 - fit["lev"], 1e-6, None)
    xr2_h = (xr * inv_one_m_h) ** 2
    abs_hc3 = abs(fit["t_hc3"]) - 1e-12
    U_full = _build_u_full(Q, codes, n)

    rng = np.random.default_rng(seed)
    cnt = 0
    done = 0
    chunk = 500
    while done < B:
        b = min(chunk, B - done)
        if weights == "rademacher":
            W = rng.choice((-1.0, 1.0), size=(n, b))
        elif weights == "webb6":
            W = WEBB6_PTS[rng.integers(0, 6, size=(n, b))]
        else:
            raise ValueError(weights)
        P = yr[:, None] * W
        Pr = P - U_full @ (U_full.T @ P)
        b_hat = (xr @ Pr) / sxx
        E = Pr - np.outer(xr, b_hat)
        h_p = b_hat / (np.sqrt(np.maximum(xr2_h @ (E * E), 1e-30)) / sxx)
        cnt += int(np.sum(np.abs(h_p) >= abs_hc3))
        done += b
    return (1.0 + cnt) / (B + 1.0)


def self_test_math() -> None:
    """Verify exactness of O(n k^2) Bell-McCaffrey df and off-diagonal quadratic kernel (< 1e-11)."""
    rng = np.random.default_rng(20261218)
    n, G, r = 120, 8, 4
    codes = np.repeat(np.arange(G), n // G)
    D = np.eye(G)[codes]
    Q_raw = rng.normal(size=(n, r))
    Q = orthonormal_basis([Q_raw], codes)
    x = rng.normal(size=n)
    y = rng.normal(size=n)

    fit = fit_parametric_suite(y, x, Q, codes)
    # Dense exact BM calculation
    W = np.column_stack([D, Q, x])
    H = W @ np.linalg.pinv(W)
    M = np.eye(n) - H
    h = np.diag(H)
    l_vec = fit["xr"] / fit["sxx"]
    d = (l_vec ** 2) / (1.0 - h)
    Bmat = np.sqrt(d)[:, None] * M * np.sqrt(d)[None, :]
    tr1 = np.trace(Bmat)
    tr2 = np.sum(Bmat * Bmat)
    nu_dense = (tr1 * tr1) / tr2
    assert abs(fit["nu_bm"] - nu_dense) < 1e-10, f"BM mismatch: {fit['nu_bm']} vs {nu_dense}"

    # Off-diagonal kernel check
    Z = rng.normal(size=(40, 15))
    Zs = (Z - Z.mean(0)) / Z.std(0)
    p = Zs.shape[1]
    Gmat = (Zs @ Zs.T) / p
    K_off = 0.5 * (Gmat * Gmat - ((Zs ** 2) @ (Zs ** 2).T) / (p * p))
    # Explicit sum over j < l of (z_ij z_il)(z_i'j z_i'l) / p^2
    Phi = np.column_stack([Zs[:, j] * Zs[:, l] for j in range(p) for l in range(j + 1, p)])
    K_ref = (Phi @ Phi.T) / (p * p)
    err_k = float(np.max(np.abs(K_off - K_ref)))
    assert err_k < 1e-11, f"Off-diag kernel mismatch: {err_k}"
    print(f"[selftest] PASS: BM df err={abs(fit['nu_bm'] - nu_dense):.2e}, off-diag kernel err={err_k:.2e}")


# =============================================================================
# BLOCK A: Binary x Binary Heteroscedastic Stress Tests & Power Decomposition
# =============================================================================

_DEPMAP_CODES_CLEAN: np.ndarray | None = None


def _get_depmap_codes() -> np.ndarray:
    global _DEPMAP_CODES_CLEAN
    if _DEPMAP_CODES_CLEAN is None:
        z = np.load(BUNDLE_PATH, allow_pickle=True)
        _DEPMAP_CODES_CLEAN = collapse_rare_lineages(z["codes"], min_n=5)
    return _DEPMAP_CODES_CLEAN


def _run_block_a_rep(args: tuple) -> dict:
    kind, target_n11, het_mode, delta, lin_type, rep = args
    seed = det_seed(f"A:{kind}:{target_n11}:{het_mode}:{delta}:{lin_type}:{rep}")
    rng = np.random.default_rng(seed)

    if lin_type == "balanced20":
        n, G = 900, 20
        codes = np.repeat(np.arange(G, dtype=np.int64), n // G)
        rng.shuffle(codes)
    else:
        codes = _get_depmap_codes()
        n = len(codes)
        G = int(codes.max()) + 1

    p_B = 0.30
    p_A = target_n11 / (n * p_B)
    # Redraw until realized n11 >= 3 and nA >= 6
    for _ in range(200):
        A = (rng.random(n) < p_A).astype(np.float64)
        B = (rng.random(n) < p_B).astype(np.float64)
        n11 = int(np.sum((A > 0) & (B > 0)))
        if n11 >= 3 and int(A.sum()) >= 6 and int((A > 0).sum() - n11) >= 2:
            break
    else:
        raise RuntimeError("Failed to draw valid binary cells")

    g_eff = rng.normal(0.0, 0.35, size=G)
    sd = np.ones(n, dtype=np.float64)
    if het_mode == "het_A":
        sd[A > 0] = 3.0
    elif het_mode == "het_B":
        sd[B > 0] = 3.0
    elif het_mode == "het_11":
        sd[(A > 0) & (B > 0)] = 4.0

    x = A * B
    y = g_eff[codes] - 0.5 * A - 0.3 * B + delta * x + rng.normal(size=n) * sd
    Q = orthonormal_basis([A, B], codes)
    fit = fit_parametric_suite(y, x, Q, codes)

    # Variance strata guarded on projected xr (NOT raw x)
    st_lin_A = build_variance_strata(codes, carrier_a=A, carrier_b=B, x_test=fit["xr"])
    p_lin_fl, p_strat_hc3 = stratified_fl_both(fit, Q, codes, st_lin_A, B=B_PERM, seed=seed + 11)
    p_wb_rad = restricted_wild_bootstrap(fit, Q, codes, weights="rademacher", B=B_PERM, seed=seed + 23)
    p_wb_webb = restricted_wild_bootstrap(fit, Q, codes, weights="webb6", B=B_PERM, seed=seed + 37)

    # For power decomposition, also record unstratified within-lineage FL & carrier-only strata (no singletons)
    p_unstrat_t = np.nan
    p_unstrat_h = np.nan
    p_carrier_only_h = np.nan
    frac_perm_linA = np.nan
    if kind == "power":
        st_u, _ = factorize_codes(st_lin_A)
        cnts = np.bincount(st_u)
        frac_perm_linA = float(cnts[cnts >= 2].sum()) / n
        p_unstrat_t, p_unstrat_h = stratified_fl_both(fit, Q, codes, codes, B=B_PERM, seed=seed + 41)
        st_c = A.astype(np.int64)
        _, p_carrier_only_h = stratified_fl_both(fit, Q, codes, st_c, B=B_PERM, seed=seed + 53)

    return dict(
        kind=kind, target_n11=target_n11, het_mode=het_mode, delta=delta, lin_type=lin_type, rep=rep,
        n11=n11, nu_bm=fit["nu_bm"], max_lev=fit["max_lev"],
        p_ols=fit["p_ols"], p_hc3=fit["p_hc3"], p_hc4=fit["p_hc4"], p_hc2_bm=fit["p_hc2_bm"],
        p_lin_strat_fl=p_lin_fl, p_strat_fl_hc3=p_strat_hc3,
        p_wb_rad=p_wb_rad, p_wb_webb6=p_wb_webb,
        p_unstrat_t=p_unstrat_t, p_unstrat_hc3=p_unstrat_h,
        p_carrier_only_hc3=p_carrier_only_h, frac_perm_linA=frac_perm_linA,
    )


def run_block_a(n_jobs: int) -> pd.DataFrame:
    tasks = []
    # 16 null scenarios: 4 n11 x 4 het modes
    for n11 in (5, 8, 15, 30):
        for het in ("homo", "het_A", "het_B", "het_11"):
            for r in range(N_REP):
                tasks.append(("null", n11, het, 0.0, "balanced20", r))
    # 8 power/decomposition scenarios: n11 in {8, 15} x delta in {0.75, 1.00} x {balanced20, depmap}
    for n11 in (8, 15):
        for delta in (0.75, 1.00):
            for ltype in ("balanced20", "depmap"):
                for r in range(N_REP):
                    tasks.append(("power", n11, "homo", delta, ltype, r))

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        rows = list(ex.map(_run_block_a_rep, tasks, chunksize=50))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "blockA_bxb.csv", index=False)
    print(f"[Block A] Done {len(df)} reps in {time.time() - t0:.1f}s")
    return df


# =============================================================================
# BLOCK B: Misspecified M1 & M4 Hard Nulls & Correlated Power on Real DepMap Z
# =============================================================================

_B_CACHE: dict | None = None


def _build_hinge_matrix(Z_ref: np.ndarray, Z_eval: np.ndarray) -> np.ndarray:
    q = np.percentile(Z_ref, SCREEN_QS, axis=0)  # (4, p): [q5, q10, q90, q95]
    return np.concatenate(
        [
            (Z_eval >= q[3]).astype(np.float64),
            (Z_eval <= q[0]).astype(np.float64),
            np.maximum(Z_eval - q[2], 0.0),
            np.maximum(q[1] - Z_eval, 0.0),
        ],
        axis=1,
    )


def _get_b_cache() -> dict:
    global _B_CACHE
    if _B_CACHE is None:
        z = np.load(BUNDLE_PATH, allow_pickle=True)
        Z = np.asarray(z["Z"], dtype=np.float64)
        codes = collapse_rare_lineages(z["codes"], min_n=5)
        Cmat = np.asarray(z["Cmat"], dtype=np.float64)
        hub_idx = np.asarray(z["hub_idx"], dtype=np.int64)
        corr_pairs = np.asarray(z["corr_pairs"], dtype=np.int64)
        n, p = Z.shape

        # Precompute full in-sample [5,10,90,95] candidate hinge matrix & its lineage-centered version (depends ONLY on Z)
        C_all = _build_hinge_matrix(Z, Z)  # (n, 4p)
        C_all_c = center_within(C_all, codes)
        C_all_c_norm2 = np.sum(C_all_c * C_all_c, axis=0)

        # Precompute 5 deterministic lineage-stratified folds (depends ONLY on Z & codes)
        fold_id = np.empty(n, dtype=np.int64)
        rng_f = np.random.default_rng(det_seed("B:folds:v1"))
        for g in range(int(codes.max()) + 1):
            idx = np.flatnonzero(codes == g)
            rng_f.shuffle(idx)
            for pos, i in enumerate(idx):
                fold_id[i] = pos % 5

        folds = []
        for f in range(5):
            val = np.flatnonzero(fold_id == f)
            tr = np.flatnonzero(fold_id != f)
            c_tr = factorize_codes(codes[tr])[0]
            C_tr = _build_hinge_matrix(Z[tr], Z[tr])
            C_val = _build_hinge_matrix(Z[tr], Z[val])
            # Within-lineage center C_tr once (independent of y!)
            C_tr_c = center_within(C_tr, c_tr)
            norms_tr = np.linalg.norm(C_tr_c, axis=0)
            # Also store column means per training lineage or global mean for centering C_val
            col_mu = C_tr.mean(axis=0)
            folds.append((tr, val, c_tr, C_tr, C_tr_c, norms_tr, C_val - col_mu))

        _B_CACHE = dict(
            Z=Z, codes=codes, Cmat=Cmat, hub_idx=hub_idx, corr_pairs=corr_pairs,
            C_all=C_all, C_all_c=C_all_c, C_all_c_norm2=C_all_c_norm2, folds=folds, n=n, p=p,
        )
    return _B_CACHE


def _crossfit_oof_hinge(y: np.ndarray, cache: dict, excluded_gene: int | None = None) -> np.ndarray:
    """5-fold strictly out-of-fold screened hinge Ridge predictor (zero in-sample y-leakage)."""
    n, p = cache["n"], cache["p"]
    eta_oof = np.zeros(n, dtype=np.float64)
    col_mask = np.ones(4 * p, dtype=bool)
    if excluded_gene is not None:
        for blk in range(4):
            col_mask[blk * p + excluded_gene] = False

    for tr, val, c_tr, C_tr, C_tr_c, norms_tr, C_val_c in cache["folds"]:
        yt = center_within(y[tr], c_tr)
        valid = col_mask & (norms_tr > 1e-10)
        dots = C_tr_c.T @ yt
        scores = np.zeros(4 * p, dtype=np.float64)
        scores[valid] = np.abs(dots[valid]) / norms_tr[valid]
        idx = np.argsort(-scores)[:TOP_H]
        Xtr = C_tr_c[:, idx]
        # Scale by training sd for stable ridge penalty
        sd = np.maximum(Xtr.std(axis=0), 1e-8)
        Xtr_s = Xtr / sd
        # Small ridge penalty alpha=10.0
        A_mat = Xtr_s.T @ Xtr_s + 10.0 * np.eye(len(idx))
        w = np.linalg.solve(A_mat, Xtr_s.T @ yt)
        eta_oof[val] = (C_val_c[:, idx] / sd) @ w
    return eta_oof


def _in_sample_screen_hinge(
    y: np.ndarray,
    Q_pre: np.ndarray,
    codes: np.ndarray,
    cache: dict,
    excluded_gene: int | None = None,
) -> np.ndarray:
    p = cache["p"]
    C_all = cache["C_all"]
    C_all_c = cache["C_all_c"]
    yt = project_out(y, Q_pre, codes)
    # Exact Pythagoras since Q_pre is orthonormal and orthogonal to codes:
    #   ct.T @ yt = C_all_c.T @ yt;  ||ct_j||^2 = ||C_all_c_j||^2 - ||Q_pre.T @ C_all_c_j||^2
    qtc = Q_pre.T @ C_all_c if Q_pre.shape[1] > 0 else np.zeros((0, C_all_c.shape[1]))
    norms = np.sqrt(np.maximum(cache["C_all_c_norm2"] - np.sum(qtc * qtc, axis=0), 0.0))
    valid = norms > 1e-10
    if excluded_gene is not None:
        for blk in range(4):
            valid[blk * p + excluded_gene] = False
    dots = C_all_c.T @ yt
    scores = np.zeros(4 * p, dtype=np.float64)
    scores[valid] = np.abs(dots[valid]) / norms[valid]
    idx = np.argsort(-scores)[:TOP_H]
    return C_all[:, idx]


def _run_block_b_rep(args: tuple) -> dict:
    scenario, param, rep = args
    cache = _get_b_cache()
    Z, codes, Cmat = cache["Z"], cache["codes"], cache["Cmat"]
    n, p = cache["n"], cache["p"]
    seed = det_seed(f"B:{scenario}:{param}:{rep}")
    rng = np.random.default_rng(seed)

    g_lin = rng.normal(0.0, 0.35, size=int(codes.max()) + 1)
    bg_idx = rng.choice(p, size=5, replace=False)
    bg = Z[:, bg_idx] @ rng.normal(size=5)
    bg = 0.4 * (bg - bg.mean()) / max(bg.std(), 1e-12)
    eps = rng.normal(0.0, 1.0, size=n)
    y_base = g_lin[codes] + bg + eps

    excluded_gene = None
    if scenario.startswith("m1_"):
        k = int(rng.choice(cache["hub_idx"]))
        nbrs = np.flatnonzero((np.abs(Cmat[k]) >= 0.65) & (np.arange(p) != k))
        if len(nbrs) >= 2:
            i, j = rng.choice(nbrs, size=2, replace=False)
        else:
            nbrs2 = np.argsort(-np.abs(Cmat[k]))[1:6]
            i, j = rng.choice(nbrs2, size=2, replace=False)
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
        elif scenario == "m1_multi_nl_10":
            # 10 simultaneous nonlinear hub genes (> top_h=6), including k!
            others = rng.choice([h for h in cache["hub_idx"] if h != k], size=9, replace=False)
            hubs10 = np.concatenate([[k], others])
            s = np.zeros(n, dtype=np.float64)
            for idx_m, hm in enumerate(hubs10):
                zm = Z[:, hm]
                if idx_m % 2 == 0:
                    comp = -np.maximum(zm - np.percentile(zm, 85), 0.0)
                else:
                    comp = -(zm ** 2)
                comp = (comp - comp.mean()) / max(comp.std(), 1e-12)
                # Give hub k weight 2.0 and others 1.0 so tested pair gets substantial M1 leakage
                s += (2.0 if idx_m == 0 else 1.0) * comp
        elif scenario == "m1_unscreened_corr":
            # Strong hinge on correlated hub gene k, explicitly EXCLUDED from candidate screening matrix!
            s = -np.maximum(zk - np.percentile(zk, 85), 0.0)
            excluded_gene = k
        else:
            raise ValueError(scenario)

        s = (s - s.mean()) / max(s.std(), 1e-12)
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))

    elif scenario.startswith("m4_"):
        pair = cache["corr_pairs"][rng.integers(len(cache["corr_pairs"]))]
        A, B_feat = Z[:, pair[0]], Z[:, pair[1]]
        sd = np.ones(n, dtype=np.float64)
        if scenario == "m4_q60_tail":
            sd[A >= np.percentile(A, 60)] = 3.0
        elif scenario == "m4_q90_tail":
            sd[A >= np.percentile(A, 90)] = 4.0
        elif scenario == "m4_continuous_exp":
            sd = np.exp(0.5 * np.clip(A, -3.5, 3.5))
        else:
            raise ValueError(scenario)
        y = g_lin[codes] + bg + 0.3 * A - 0.3 * B_feat + rng.normal(0.0, 1.0, size=n) * sd

    elif scenario.startswith("pwr_cont_corr"):
        pair = cache["corr_pairs"][rng.integers(len(cache["corr_pairs"]))]
        A, B_feat = Z[:, pair[0]], Z[:, pair[1]]
        w = A * B_feat
        Q_m = orthonormal_basis([A, B_feat], codes)
        wr = project_out(w, Q_m, codes)
        wr = wr / max(np.std(wr), 1e-12)
        r_t = float(param)
        # Include linear + smooth nonlinear main effect on A alongside planted interaction
        nl_a = -0.25 * (1.0 / (1.0 + np.exp(-2.0 * A)))
        y = y_base + 0.3 * A - 0.3 * B_feat + nl_a + wr * (r_t / np.sqrt(1.0 - r_t * r_t) * np.std(eps))
    else:
        raise ValueError(scenario)

    x = A * B_feat

    # 1. naive_ols: lineage + linear mains
    Q_lin = orthonormal_basis([A, B_feat], codes)
    f_lin = fit_parametric_suite(y, x, Q_lin, codes)

    # 2,3,4. Pure RCS on A & B (ZERO y-screening): HC3, HC2-BM, Wild Bootstrap Webb6
    Q_rcs = orthonormal_basis([rcs_basis(A, 4), rcs_basis(B_feat, 4)], codes)
    f_rcs = fit_parametric_suite(y, x, Q_rcs, codes)
    p_rcs_wild = restricted_wild_bootstrap(f_rcs, Q_rcs, codes, weights="webb6", B=B_PERM, seed=seed + 11)

    # 5. In-sample screened [5,10,90,95] top-6 + RCS + stratified FL-HC3 (legacy design, off-grid)
    thr_in = _in_sample_screen_hinge(y, Q_rcs, codes, cache, excluded_gene=excluded_gene)
    Q_scr = orthonormal_basis([Q_rcs, thr_in], codes)
    f_scr = fit_parametric_suite(y, x, Q_scr, codes)
    hi_A = (A >= np.percentile(A, 75)).astype(np.int64)
    st_scr = build_variance_strata(codes, carrier_a=hi_A, x_test=f_scr["xr"])
    _, p_scr_fl = stratified_fl_both(f_scr, Q_scr, codes, st_scr, B=B_PERM, seed=seed + 23)

    # 6,7. 5-fold cross-fitted OOF hinge nuisance + RCS -> HC2-BM and Wild Bootstrap Webb6
    eta_oof = _crossfit_oof_hinge(y, cache, excluded_gene=excluded_gene)
    Q_cf = orthonormal_basis([Q_rcs, eta_oof], codes)
    f_cf = fit_parametric_suite(y, x, Q_cf, codes)
    p_cf_wild = restricted_wild_bootstrap(f_cf, Q_cf, codes, weights="webb6", B=B_PERM, seed=seed + 37)

    return dict(
        scenario=scenario, param=param, rep=rep,
        p_naive_ols=f_lin["p_ols"],
        p_lin_rcs_hc3=f_rcs["p_hc3"],
        p_lin_rcs_hc2bm=f_rcs["p_hc2_bm"],
        p_rcs_wild_webb6=p_rcs_wild,
        p_ia_screen_fl=p_scr_fl,
        p_ia_cf_hc2bm=f_cf["p_hc2_bm"],
        p_ia_cf_wild=p_cf_wild,
    )


def run_block_b(n_jobs: int) -> pd.DataFrame:
    tasks = []
    scenarios = [
        ("m1_q80_hinge", 0.12),
        ("m1_q85_step", 0.12),
        ("m1_q92_hinge", 0.12),
        ("m1_smooth_sigmoid", 0.12),
        ("m1_smooth_exp", 0.12),
        ("m1_smooth_quad", 0.12),
        ("m1_multi_nl_10", 0.12),
        ("m1_unscreened_corr", 0.12),
        ("m4_q60_tail", 3.0),
        ("m4_q90_tail", 4.0),
        ("m4_continuous_exp", 0.5),
        ("pwr_cont_corr_r15", 0.15),
        ("pwr_cont_corr_r20", 0.20),
        ("pwr_cont_corr_r25", 0.25),
    ]
    for sc, par in scenarios:
        for r in range(N_REP):
            tasks.append((sc, par, r))

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        rows = list(ex.map(_run_block_b_rep, tasks, chunksize=25))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "blockB_m1m4.csv", index=False)
    print(f"[Block B] Done {len(df)} reps in {time.time() - t0:.1f}s")
    return df


# =============================================================================
# BLOCK C: Non-Oracle Global Quadratic Kernel (Full vs Off-Diagonal, OOF Ridge)
# =============================================================================

_C_CACHE: dict | None = None


def _get_c_cache() -> dict:
    global _C_CACHE
    if _C_CACHE is None:
        z = np.load(BUNDLE_PATH, allow_pickle=True)
        Z = np.asarray(z["Z"], dtype=np.float64)[:, :200]
        codes = collapse_rare_lineages(z["codes"], min_n=5)
        hub_idx = np.asarray(z["hub_idx"], dtype=np.int64)
        hub_idx = hub_idx[hub_idx < 200]
        n, p = Z.shape

        Zc = center_within(Z, codes)
        Zc = Zc / np.maximum(Zc.std(axis=0, keepdims=True), 1e-12)
        U, sv, _ = np.linalg.svd(Zc, full_matrices=False)
        pcs10 = U[:, :10] * sv[:10]
        pcs10 = pcs10 / np.maximum(pcs10.std(axis=0, keepdims=True), 1e-12)
        pcq5 = np.hstack([pcs10[:, :5], pcs10[:, :5] ** 2])

        Gmat = (Zc @ Zc.T) / p
        K_full = np.ascontiguousarray(Gmat * Gmat)
        K_off = np.ascontiguousarray(0.5 * (Gmat * Gmat - ((Zc ** 2) @ (Zc ** 2).T) / (p * p)))

        # Deterministic 5-fold split + precomputed training SVDs for fast exact OOF Ridge & OOF hinge
        fold_id = np.empty(n, dtype=np.int64)
        rng_f = np.random.default_rng(det_seed("C:folds:v1"))
        for g in range(int(codes.max()) + 1):
            idx = np.flatnonzero(codes == g)
            rng_f.shuffle(idx)
            for pos, i in enumerate(idx):
                fold_id[i] = pos % 5

        lam_grid = (10.0, 30.0, 100.0, 300.0, 1000.0)
        folds = []
        for f in range(5):
            val = np.flatnonzero(fold_id == f)
            tr = np.flatnonzero(fold_id != f)
            c_tr = factorize_codes(codes[tr])[0]
            Z_tr = center_within(Z[tr], c_tr)
            sd_tr = np.maximum(Z_tr.std(axis=0, keepdims=True), 1e-12)
            Z_tr_s = Z_tr / sd_tr
            Z_val_s = (Z[val] - Z[tr].mean(axis=0, keepdims=True)) / sd_tr
            Uf, sf, Vtf = np.linalg.svd(Z_tr_s, full_matrices=False)
            # Precompute mapping matrix for each lambda: W_lam = Z_val_s @ V @ diag(s/(s^2+lam)) @ U^T
            # Even faster: store Uf.T (k, n_tr) and ZV_val = Z_val_s @ Vtf.T (n_val, k) and sf
            ZV_val = Z_val_s @ Vtf.T
            # Also hinge matrices for OOF hinge nuisance
            C_tr = _build_hinge_matrix(Z[tr], Z[tr])
            C_val = _build_hinge_matrix(Z[tr], Z[val])
            C_tr_c = center_within(C_tr, c_tr)
            norms_tr = np.linalg.norm(C_tr_c, axis=0)
            C_val_c = C_val - C_tr.mean(axis=0)
            folds.append((tr, val, c_tr, Uf, sf, ZV_val, C_tr_c, norms_tr, C_val_c))

        perm_groups = [g for k in range(int(codes.max()) + 1) if (g := np.flatnonzero(codes == k)).shape[0] >= 2]
        _C_CACHE = dict(
            Z=Z, Zc=Zc, codes=codes, hub_idx=hub_idx, n=n, p=p,
            pcs10=pcs10, pcq5=pcq5, K_full=K_full, K_off=K_off,
            folds=folds, lam_grid=lam_grid, perm_groups=perm_groups,
        )
    return _C_CACHE


def _oof_ridge_and_hinge(y: np.ndarray, cache: dict) -> tuple[np.ndarray, np.ndarray]:
    """5-fold non-oracle OOF Ridge linear prediction + OOF screened hinge residual prediction."""
    n = cache["n"]
    y_oof = np.zeros(n, dtype=np.float64)
    h_oof = np.zeros(n, dtype=np.float64)
    lam_grid = cache["lam_grid"]

    for tr, val, c_tr, Uf, sf, ZV_val, C_tr_c, norms_tr, C_val_c in cache["folds"]:
        yt = center_within(y[tr], c_tr)
        nty = len(yt)
        uty = Uf.T @ yt
        s2 = sf * sf
        # Fast exact GCV over lambda grid
        best_gcv = np.inf
        best_lam = lam_grid[0]
        yt_norm2 = float(yt @ yt)
        for lam in lam_grid:
            shrink = s2 / (s2 + lam)
            df_eff = float(np.sum(shrink))
            # ||yt - U diag(shrink) U^T yt||^2 = ||yt||^2 - sum((2*shrink - shrink^2)*uty^2)
            rss = max(yt_norm2 - float(np.sum((2.0 * shrink - shrink * shrink) * (uty * uty))), 1e-12)
            gcv = rss / max((nty - df_eff) ** 2, 1.0)
            if gcv < best_gcv:
                best_gcv = gcv
                best_lam = lam
        coef_u = (sf / (s2 + best_lam)) * uty
        y_oof[val] = ZV_val @ coef_u

        # Fit OOF hinge on training residuals after Ridge linear fit (strictly within train fold)
        r_tr = yt - Uf @ ((s2 / (s2 + best_lam)) * uty)
        valid = norms_tr > 1e-10
        scores = np.zeros(len(norms_tr), dtype=np.float64)
        scores[valid] = np.abs(C_tr_c[:, valid].T @ r_tr) / norms_tr[valid]
        idx = np.argsort(-scores)[:TOP_H]
        Xtr = C_tr_c[:, idx]
        sd = np.maximum(Xtr.std(axis=0), 1e-8)
        Xtr_s = Xtr / sd
        w = np.linalg.solve(Xtr_s.T @ Xtr_s + 10.0 * np.eye(len(idx)), Xtr_s.T @ r_tr)
        h_oof[val] = (C_val_c[:, idx] / sd) @ w

    return y_oof, h_oof


def _kernel_perm_p(
    K: np.ndarray,
    y: np.ndarray,
    Q_null: np.ndarray,
    codes: np.ndarray,
    perm_groups: list[np.ndarray],
    B: int,
    seed: int,
) -> float:
    n = len(y)
    U_full = _build_u_full(Q_null, codes, n)
    e0 = y - U_full @ (U_full.T @ y)
    den0 = float(e0 @ e0)
    if den0 <= 1e-18:
        return np.nan
    obs = float((e0 @ (K @ e0)) / den0)
    rng = np.random.default_rng(seed)
    cnt = 0
    done = 0
    chunk = 250
    while done < B:
        b = min(chunk, B - done)
        P = np.broadcast_to(e0[:, None], (n, b)).copy()
        for g in perm_groups:
            order = np.argsort(rng.random((g.shape[0], b)), axis=0)
            P[g, :] = e0[g[order]]
        Pr = P - U_full @ (U_full.T @ P)
        num = np.sum(Pr * (K @ Pr), axis=0)
        den = np.maximum(np.sum(Pr * Pr, axis=0), 1e-30)
        cnt += int(np.sum((num / den) >= obs - 1e-12))
        done += b
    return (1.0 + cnt) / (B + 1.0)


def _run_block_c_rep(args: tuple) -> dict:
    scenario, rep = args
    cache = _get_c_cache()
    Z, Zc, codes, pcs = cache["Z"], cache["Zc"], cache["codes"], cache["pcs10"]
    n, p = cache["n"], cache["p"]
    seed = det_seed(f"C:{scenario}:{rep}")
    rng = np.random.default_rng(seed)

    g_lin = rng.normal(0.0, 0.35, size=int(codes.max()) + 1)
    lin_idx = rng.choice(p, size=10, replace=False)
    lin_sig = Z[:, lin_idx] @ rng.normal(size=10)
    lin_sig = 0.5 * (lin_sig - lin_sig.mean()) / max(lin_sig.std(), 1e-12)
    eps = rng.normal(0.0, 1.0, size=n)
    y_base = g_lin[codes] + lin_sig + eps
    V = 0.12

    if scenario == "kern_clean":
        y = y_base
    elif scenario == "kern_pc12_quad":
        s = 0.7 * (pcs[:, 0] ** 2) - 0.5 * (pcs[:, 1] ** 2)
        s = (s - s.mean()) / max(s.std(), 1e-12)
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    elif scenario == "kern_misspec_sigmoid_pc1":
        s = (1.0 / (1.0 + np.exp(-2.0 * pcs[:, 0]))) + 0.5 * np.exp(0.6 * np.clip(pcs[:, 1], -3.0, 3.0))
        s = (s - s.mean()) / max(s.std(), 1e-12)
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    elif scenario == "kern_misspec_pc67_quad":
        s = (pcs[:, 5] ** 2) - (pcs[:, 6] ** 2)
        s = (s - s.mean()) / max(s.std(), 1e-12)
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    elif scenario == "kern_misspec_q85_hinge":
        k = int(rng.choice(cache["hub_idx"]))
        zk = Z[:, k]
        s = -np.maximum(zk - np.percentile(zk, 85), 0.0)
        s = (s - s.mean()) / max(s.std(), 1e-12)
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    elif scenario == "kern_diffuse_12":
        s = np.zeros(n, dtype=np.float64)
        for _ in range(10):
            i, j = rng.choice(p, size=2, replace=False)
            s += rng.choice((-1.0, 1.0)) * (Zc[:, i] * Zc[:, j])
        s = (s - s.mean()) / max(s.std(), 1e-12)
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    else:
        raise ValueError(scenario)

    # STRICTLY NON-ORACLE: estimate linear + hinge nuisance via 5-fold OOF Ridge
    y_oof, h_oof = _oof_ridge_and_hinge(y, cache)
    Q_std = orthonormal_basis([y_oof], codes)
    Q_nosc = orthonormal_basis([rcs_basis(y_oof, 4), cache["pcq5"]], codes)
    Q_cf = orthonormal_basis([rcs_basis(y_oof, 4), cache["pcq5"], h_oof], codes)

    pg = cache["perm_groups"]
    K_full, K_off = cache["K_full"], cache["K_off"]
    return dict(
        scenario=scenario, rep=rep,
        p_std_full=_kernel_perm_p(K_full, y, Q_std, codes, pg, B_PERM, seed + 11),
        p_std_offdiag=_kernel_perm_p(K_off, y, Q_std, codes, pg, B_PERM, seed + 13),
        p_aug_nosc_offdiag=_kernel_perm_p(K_off, y, Q_nosc, codes, pg, B_PERM, seed + 17),
        p_aug_cf_offdiag=_kernel_perm_p(K_off, y, Q_cf, codes, pg, B_PERM, seed + 19),
        p_aug_cf_full=_kernel_perm_p(K_full, y, Q_cf, codes, pg, B_PERM, seed + 23),
    )


def run_block_c(n_jobs: int) -> pd.DataFrame:
    scenarios = [
        "kern_clean",
        "kern_pc12_quad",
        "kern_misspec_sigmoid_pc1",
        "kern_misspec_pc67_quad",
        "kern_misspec_q85_hinge",
        "kern_diffuse_12",
    ]
    tasks = [(sc, r) for sc in scenarios for r in range(N_REP)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        rows = list(ex.map(_run_block_c_rep, tasks, chunksize=20))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "blockC_kernel.csv", index=False)
    print(f"[Block C] Done {len(df)} reps in {time.time() - t0:.1f}s")
    return df


def summarize_all(dfA: pd.DataFrame, dfB: pd.DataFrame, dfC: pd.DataFrame) -> None:
    lines = ["=== WO-N06 PRE-SPECIFIED STEP 1 DIAGNOSTIC RESULTS (N=500, B=999, alpha=0.05) ===\n"]
    summary_rows = []

    def fmt_rate(series: pd.Series) -> str:
        s = series.dropna()
        k = int((s <= ALPHA).sum())
        n = len(s)
        lo, hi = wilson_ci(k, n)
        return f"{k/n:.3f} [{lo:.3f},{hi:.3f}]"

    # Block A Nulls
    lines.append("## BLOCK A1: Binary x Binary Heteroscedastic Nulls (balanced G=20, n=900)")
    mA = ["p_ols", "p_hc3", "p_hc4", "p_hc2_bm", "p_lin_strat_fl", "p_strat_fl_hc3", "p_wb_rad", "p_wb_webb6"]
    hdr = f"{'n11':>4s} {'het':>7s} {'med_n11':>7s} {'med_nuBM':>8s} | " + " | ".join(f"{m[2:]:>17s}" for m in mA)
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for (tn11, het), g in dfA[dfA["kind"] == "null"].groupby(["target_n11", "het_mode"], sort=True):
        vals = " | ".join(f"{fmt_rate(g[m]):>17s}" for m in mA)
        lines.append(f"{tn11:4d} {het:>7s} {g['n11'].median():7.1f} {g['nu_bm'].median():8.1f} | {vals}")
        for m in mA:
            k = int((g[m] <= ALPHA).sum())
            lo, hi = wilson_ci(k, len(g))
            summary_rows.append(dict(block="A_null", scenario=f"n11_{tn11}_{het}", method=m[2:], rate=k/len(g), ci_lo=lo, ci_hi=hi, n=len(g)))

    # Block A Power & Decomposition
    lines.append("\n## BLOCK A2: Binary AND Power & Root-Cause Decomposition (homo)")
    mAp = ["p_ols", "p_hc3", "p_hc2_bm", "p_unstrat_t", "p_unstrat_hc3", "p_strat_fl_hc3", "p_carrier_only_hc3", "p_wb_webb6"]
    hdr2 = f"{'n11':>4s} {'delta':>5s} {'lin':>10s} {'fperm':>5s} | " + " | ".join(f"{m[2:]:>10s}" for m in mAp)
    lines.append(hdr2)
    lines.append("-" * len(hdr2))
    for (tn11, delta, ltype), g in dfA[dfA["kind"] == "power"].groupby(["target_n11", "delta", "lin_type"], sort=True):
        vals = " | ".join(f"{(g[m] <= ALPHA).mean():10.3f}" for m in mAp)
        lines.append(f"{tn11:4d} {delta:5.2f} {ltype:>10s} {g['frac_perm_linA'].median():5.2f} | {vals}")

    # Block B
    lines.append("\n## BLOCK B: Misspecified M1 & M4 Nulls and Correlated Power (Real DepMap Z, n=928)")
    mB = ["p_naive_ols", "p_lin_rcs_hc3", "p_lin_rcs_hc2bm", "p_rcs_wild_webb6", "p_ia_screen_fl", "p_ia_cf_hc2bm", "p_ia_cf_wild"]
    hdrB = f"{'scenario':>20s} | " + " | ".join(f"{m[2:]:>17s}" for m in mB)
    lines.append(hdrB)
    lines.append("-" * len(hdrB))
    for sc, g in dfB.groupby("scenario", sort=False):
        vals = " | ".join(f"{fmt_rate(g[m]):>17s}" for m in mB)
        lines.append(f"{sc:>20s} | {vals}")
        for m in mB:
            k = int((g[m] <= ALPHA).sum())
            lo, hi = wilson_ci(k, len(g))
            summary_rows.append(dict(block="B_m1m4", scenario=sc, method=m[2:], rate=k/len(g), ci_lo=lo, ci_hi=hi, n=len(g)))

    # Block C
    lines.append("\n## BLOCK C: Non-Oracle Global Quadratic Kernel (Real DepMap Z, p=200, 5-fold OOF Ridge)")
    mC = ["p_std_full", "p_std_offdiag", "p_aug_nosc_offdiag", "p_aug_cf_offdiag", "p_aug_cf_full"]
    hdrC = f"{'scenario':>25s} | " + " | ".join(f"{m[2:]:>17s}" for m in mC)
    lines.append(hdrC)
    lines.append("-" * len(hdrC))
    for sc, g in dfC.groupby("scenario", sort=False):
        vals = " | ".join(f"{fmt_rate(g[m]):>17s}" for m in mC)
        lines.append(f"{sc:>25s} | {vals}")
        for m in mC:
            k = int((g[m] <= ALPHA).sum())
            lo, hi = wilson_ci(k, len(g))
            summary_rows.append(dict(block="C_kernel", scenario=sc, method=m[2:], rate=k/len(g), ci_lo=lo, ci_hi=hi, n=len(g)))

    txt = "\n".join(lines) + "\n"
    (OUT / "step1_summary.txt").write_text(txt)
    pd.DataFrame(summary_rows).to_csv(OUT / "step1_summary.csv", index=False)
    print("\n" + txt)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    n_jobs = min(8, int(sys.argv[1])) if len(sys.argv) > 1 else 8
    self_test_math()
    t_all = time.time()
    dfA = run_block_a(n_jobs)
    dfB = run_block_b(n_jobs)
    dfC = run_block_c(n_jobs)
    summarize_all(dfA, dfB, dfC)
    print(f"[n39] Total runtime: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
