"""Resampling inference: Restricted Wild Bootstrap (Webb 6-point, HC3/HC4-studentized)
and variance-group stratified studentized Freedman-Lane permutation tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import factorize_codes, ols_fit, project_out

_WEBB6 = np.array(
    [-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)],
    dtype=np.float64,
)


@dataclass(frozen=True)
class PermResult:
    t_ols: float
    t_hc3: float
    p_fl_t: float
    p_fl_hc3: float
    p_fl_t_one_sided: float
    p_fl_hc3_one_sided: float
    n_perm: int
    n_strata: int
    frac_permutable: float


@dataclass(frozen=True)
class WildBootResult:
    t_ols: float
    t_hc3: float
    t_hc4: float
    p_wb_hc3: float
    p_wb_hc3_one_sided: float
    p_wb_hc4: float
    p_wb_hc4_one_sided: float
    n_boot: int


def wild_bootstrap_webb6(
    y: np.ndarray,
    x: np.ndarray,
    Q: np.ndarray,
    codes: np.ndarray | None,
    B: int = 9999,
    seed: int = 0,
    expected_sign: int = 0,
    chunk: int = 500,
    early_stop_hits: int | None = None,
) -> WildBootResult:
    """Restricted Wild Bootstrap using Webb's 6-point weights with HC3 and HC4 studentization.

    Imposes the null H0: beta_x = 0 via reduced-model residuals e0 = M0 y, generates
    y*_b = v_b * e0 with i.i.d. Webb-6 weights v_b, re-projects orthogonal to lineage + Q,
    and studentizes with exact HC3 and HC4 denominators.

    Empirically calibrated across tested cell-specific variance regimes (up to 16x) once
    exact realized double-mutant count n11 >= 8 in Step 1b (N = 2,000), while showing
    small-cell inflation at realized n11 = 5 (MacKinnon & Webb 2017/2018).
    """
    fit = ols_fit(y, x, Q, codes, compute_drop=False, compute_bm=False)
    n = fit.n
    if not np.isfinite(fit.t_hc3) or not np.isfinite(fit.t_hc4) or fit.df <= 1:
        nan = float("nan")
        return WildBootResult(
            t_ols=fit.t_ols, t_hc3=fit.t_hc3, t_hc4=fit.t_hc4,
            p_wb_hc3=nan, p_wb_hc3_one_sided=nan,
            p_wb_hc4=nan, p_wb_hc4_one_sided=nan,
            n_boot=0,
        )

    yr = fit.yr
    xr = fit.xr
    sxx = float(xr @ xr)
    n_groups = 1 if codes is None else int(np.sum(np.bincount(np.asarray(codes, dtype=np.int64)) > 0))
    p_eff = n_groups + (Q.shape[1] if Q.size > 0 else 0) + 1
    one_m_h = np.clip(1.0 - fit.leverage, 1e-6, None)
    xr2_hc3 = (xr / one_m_h) ** 2
    delta_hc4 = np.minimum(4.0, (n * fit.leverage) / max(float(p_eff), 1.0))
    xr2_hc4 = (xr * xr) / (one_m_h ** delta_hc4)

    t3_obs = fit.t_hc3
    t4_obs = fit.t_hc4
    abs_t3 = abs(t3_obs) - 1e-12
    abs_t4 = abs(t4_obs) - 1e-12
    sgn = expected_sign if expected_sign in (-1, 1) else (1 if fit.t_ols >= 0 else -1)

    rng = np.random.default_rng(seed)
    cnt3_2 = cnt3_1 = cnt4_2 = cnt4_1 = 0
    done = 0

    while done < B:
        b = min(chunk, B - done)
        W = _WEBB6[rng.integers(0, 6, size=(n, b))]
        P = yr[:, None] * W
        Pr = project_out(P, Q, codes)
        b_hat = (xr @ Pr) / sxx
        E = Pr - np.outer(xr, b_hat)
        E2 = E * E

        se3 = np.sqrt(np.maximum(xr2_hc3 @ E2, 1e-30)) / sxx
        t3_p = b_hat / se3
        se4 = np.sqrt(np.maximum(xr2_hc4 @ E2, 1e-30)) / sxx
        t4_p = b_hat / se4

        cnt3_2 += int(np.sum(np.abs(t3_p) >= abs_t3))
        cnt4_2 += int(np.sum(np.abs(t4_p) >= abs_t4))
        if sgn > 0:
            cnt3_1 += int(np.sum(t3_p >= t3_obs - 1e-12))
            cnt4_1 += int(np.sum(t4_p >= t4_obs - 1e-12))
        else:
            cnt3_1 += int(np.sum(t3_p <= t3_obs + 1e-12))
            cnt4_1 += int(np.sum(t4_p <= t4_obs + 1e-12))
        done += b
        if early_stop_hits is not None and cnt3_2 >= early_stop_hits and cnt4_2 >= early_stop_hits:
            break

    return WildBootResult(
        t_ols=fit.t_ols,
        t_hc3=t3_obs,
        t_hc4=t4_obs,
        p_wb_hc3=(1.0 + cnt3_2) / (done + 1.0),
        p_wb_hc3_one_sided=(1.0 + cnt3_1) / (done + 1.0),
        p_wb_hc4=(1.0 + cnt4_2) / (done + 1.0),
        p_wb_hc4_one_sided=(1.0 + cnt4_1) / (done + 1.0),
        n_boot=done,
    )


def build_variance_strata(
    codes: np.ndarray | None,
    carrier_a: np.ndarray | None = None,
    carrier_b: np.ndarray | None = None,
    x_test: np.ndarray | None = None,
    min_permutable_frac: float = 0.5,
    min_x_within_var_frac: float = 0.05,
    carrier_only: bool = False,
) -> np.ndarray:
    """Construct exchangeability strata preserving group & carrier variance structure.

    When testing a binary x binary interaction A * B, stratifying jointly by lineage x A
    creates over-stratification (singleton A=1 cells across lineages) and incurs a 15-25 pp
    power loss. Setting ``carrier_only=True`` stratifies strictly on the sparser binary
    carrier while lineage fixed effects remain in the regression projection.
    """
    n = (
        len(codes)
        if codes is not None
        else len(carrier_a)
        if carrier_a is not None
        else len(carrier_b)
        if carrier_b is not None
        else len(x_test)
    )
    lin = np.zeros(n, dtype=np.int64) if codes is None else np.asarray(codes, dtype=np.int64)
    a = None if carrier_a is None else (np.asarray(carrier_a) > 0).astype(np.int64)
    b = None if carrier_b is None else (np.asarray(carrier_b) > 0).astype(np.int64)

    candidates = []
    if a is not None and b is not None:
        pa = min(float(a.mean()), 1.0 - float(a.mean()))
        pb = min(float(b.mean()), 1.0 - float(b.mean()))
        c1, c2 = (a, b) if pa <= pb else (b, a)
        if carrier_only:
            candidates.extend([c1, c2, lin])
        else:
            candidates.extend([lin * 2 + c1, c1, lin * 2 + c2, c2, lin])
    elif a is not None:
        candidates.extend([a, lin] if carrier_only else [lin * 2 + a, a, lin])
    elif b is not None:
        candidates.extend([b, lin] if carrier_only else [lin * 2 + b, b, lin])
    else:
        candidates.append(lin)

    xv = None
    xv_tot = 0.0
    if x_test is not None:
        xv = np.asarray(x_test, dtype=np.float64)
        xv_tot = float(np.sum((xv - xv.mean()) ** 2))

    for cand in candidates:
        st, _ = factorize_codes(cand)
        cnt = np.bincount(st)
        frac = float(cnt[cnt >= 2].sum()) / max(n, 1)
        if frac < min_permutable_frac:
            continue
        if xv is not None and xv_tot > 1e-12:
            w_ss = 0.0
            for k in range(int(st.max()) + 1):
                m = st == k
                if m.sum() >= 2:
                    xk = xv[m]
                    w_ss += float(np.sum((xk - xk.mean()) ** 2))
            if w_ss / xv_tot < min_x_within_var_frac:
                continue
        return st
    st, _ = factorize_codes(lin)
    return st


def stratified_fl_perm(
    y: np.ndarray,
    x: np.ndarray,
    Q: np.ndarray,
    codes: np.ndarray | None,
    strata: np.ndarray | None = None,
    B: int = 9999,
    seed: int = 0,
    expected_sign: int = 0,
    chunk: int = 500,
    early_stop_hits: int | None = None,
) -> PermResult:
    """Freedman-Lane permutation test (unstudentized OLS-t and HC3-studentized t) within strata.

    Note on literature attribution:
    - Unstudentized OLS-t permutation (`p_fl_t`) is NOT asymptotically valid under
      heteroscedasticity (Janssen 1997; DiCiccio & Romano 2017).
    - Studentized permutation (`p_fl_hc3`) follows DiCiccio & Romano (2017), paired with
      Winkler et al. (2014) variance-group exchangeability blocks (note Winkler et al. 2014
      likewise recommends a studentized Welch-like G statistic rather than unstudentized OLS-t).
    - For sparse binary x binary interactions with cell-specific heteroscedasticity, prefer
      Cribari-Neto HC4 (`ols_fit().p_hc4`) or Restricted Wild Bootstrap (`wild_bootstrap_webb6`).
    """
    fit = ols_fit(y, x, Q, codes, compute_drop=False, compute_bm=False)
    n = fit.n
    if not np.isfinite(fit.t_ols) or fit.df <= 1:
        nan = float("nan")
        return PermResult(
            t_ols=fit.t_ols, t_hc3=fit.t_hc3,
            p_fl_t=nan, p_fl_hc3=nan,
            p_fl_t_one_sided=nan, p_fl_hc3_one_sided=nan,
            n_perm=0, n_strata=0, frac_permutable=0.0,
        )

    if strata is None:
        st = np.zeros(n, dtype=np.int64) if codes is None else np.asarray(codes, dtype=np.int64)
    else:
        st, _ = factorize_codes(strata)

    groups = [np.flatnonzero(st == k) for k in range(int(st.max()) + 1)]
    perm_groups = [g for g in groups if g.shape[0] >= 2]
    frac_perm = float(sum(g.shape[0] for g in perm_groups)) / max(n, 1)

    yr = fit.yr
    xr = fit.xr
    sxx = float(xr @ xr)
    df = fit.df
    inv_one_m_h = 1.0 / np.clip(1.0 - fit.leverage, 1e-6, None)
    xr2_h = (xr * inv_one_m_h) ** 2

    t_obs = fit.t_ols
    hc3_obs = fit.t_hc3
    abs_t = abs(t_obs) - 1e-12
    abs_hc3 = abs(hc3_obs) - 1e-12 if np.isfinite(hc3_obs) else float("inf")
    sgn = expected_sign if expected_sign in (-1, 1) else (1 if t_obs >= 0 else -1)

    rng = np.random.default_rng(seed)
    cnt_t2 = cnt_h2 = cnt_t1 = cnt_h1 = 0
    done = 0

    while done < B:
        b = min(chunk, B - done)
        P = np.broadcast_to(yr[:, None], (n, b)).copy()
        for g in perm_groups:
            m = g.shape[0]
            order = np.argsort(rng.random((m, b)), axis=0)
            P[g, :] = yr[g[order]]

        Pr = project_out(P, Q, codes)
        b_hat = (xr @ Pr) / sxx
        E = Pr - np.outer(xr, b_hat)
        E2 = E * E
        rss = np.sum(E2, axis=0)
        se_ols = np.sqrt(np.maximum(rss, 1e-30) / (df * sxx))
        t_perm = b_hat / se_ols

        se_hc3 = np.sqrt(np.maximum(xr2_h @ E2, 1e-30)) / sxx
        hc3_perm = b_hat / se_hc3

        cnt_t2 += int(np.sum(np.abs(t_perm) >= abs_t))
        cnt_h2 += int(np.sum(np.abs(hc3_perm) >= abs_hc3))
        if sgn > 0:
            cnt_t1 += int(np.sum(t_perm >= t_obs - 1e-12))
            cnt_h1 += int(np.sum(hc3_perm >= hc3_obs - 1e-12))
        else:
            cnt_t1 += int(np.sum(t_perm <= t_obs + 1e-12))
            cnt_h1 += int(np.sum(hc3_perm <= hc3_obs + 1e-12))
        done += b
        if early_stop_hits is not None and cnt_h2 >= early_stop_hits:
            break

    return PermResult(
        t_ols=t_obs,
        t_hc3=hc3_obs,
        p_fl_t=(1.0 + cnt_t2) / (done + 1.0),
        p_fl_hc3=(1.0 + cnt_h2) / (done + 1.0),
        p_fl_t_one_sided=(1.0 + cnt_t1) / (done + 1.0),
        p_fl_hc3_one_sided=(1.0 + cnt_h1) / (done + 1.0),
        n_perm=done,
        n_strata=len(groups),
        frac_permutable=frac_perm,
    )
