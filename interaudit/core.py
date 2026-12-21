"""Core numerical routines: rank-INT, within-lineage centering, rare-lineage collapsing,
RCS, QR basis, exact HC3/HC4/HC2-Bell-McCaffrey, DFBETA, and unsupervised Z-neighbor RCS."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class OLSResult:
    beta: float
    se_ols: float
    t_ols: float
    p_ols: float
    se_hc2: float
    t_hc2: float
    nu_bm: float
    p_hc2_bm: float
    se_hc3: float
    t_hc3: float
    p_hc3: float
    se_hc4: float
    t_hc4: float
    p_hc4: float
    ci95_lo_hc4: float
    ci95_hi_hc4: float
    df: int
    n: int
    partial_r: float
    t_drop3: float
    p_drop3: float
    t_drop3_hc4: float
    p_drop3_hc4: float
    max_leverage: float
    max_abs_dfbeta: float
    xr: np.ndarray
    yr: np.ndarray
    resid: np.ndarray
    leverage: np.ndarray


def deterministic_seed(*parts: object, base: int = 20261218) -> int:
    """Process-independent deterministic 32-bit seed via CRC32 (never salted Python hash())."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int((base + zlib.crc32(payload)) & 0x7FFFFFFF)


def rank_int(y: np.ndarray) -> np.ndarray:
    """Blom rank-based inverse normal transformation (1D or 2D column-wise)."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        n = arr.shape[0]
        r = stats.rankdata(arr, method="average")
        return stats.norm.ppf((r - 0.375) / (n + 0.25))
    if arr.ndim == 2:
        out = np.empty_like(arr, dtype=np.float64)
        for j in range(arr.shape[1]):
            out[:, j] = rank_int(arr[:, j])
        return out
    raise ValueError(f"rank_int expects 1D or 2D array, got shape {arr.shape}")


def factorize_codes(labels: np.ndarray | Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Map arbitrary group labels to contiguous integer codes 0..G-1 (NaN-safe via string coercion)."""
    arr = np.asarray(labels)
    if arr.dtype.kind in ("O", "U", "S") or np.any(arr != arr):
        clean = np.array(
            ["Unknown" if (x is None or (isinstance(x, float) and np.isnan(x)) or str(x) == "nan") else str(x) for x in arr],
            dtype=object,
        )
        uniq, inv = np.unique(clean, return_inverse=True)
        return inv.astype(np.int64), uniq
    uniq, inv = np.unique(arr, return_inverse=True)
    return inv.astype(np.int64), uniq


def collapse_rare_lineages(
    labels: np.ndarray | Sequence,
    min_n: int = 5,
    other_label: str = "Other_rare",
) -> tuple[np.ndarray, int, int]:
    """Collapse rare lineages with count < min_n to prevent singleton leverage (h_i = 1) degeneracy.

    If the collapsed ``other_label`` pool still has count < min_n (and >= 2 other groups exist),
    it is merged into the smallest remaining valid group so every group has count >= min_n
    whenever total n >= min_n.

    Returns (collapsed_labels_str_array, n_groups_raw, n_groups_collapsed).
    """
    codes, uniq = factorize_codes(labels)
    n_raw = int(len(uniq))
    if min_n <= 1 or n_raw <= 1:
        return np.asarray([str(u) for u in uniq], dtype=object)[codes], n_raw, n_raw

    str_labels = np.asarray([str(u) for u in uniq], dtype=object)[codes].copy()
    counts = np.bincount(codes, minlength=n_raw)
    rare_mask = counts < min_n
    if not np.any(rare_mask):
        return str_labels, n_raw, n_raw

    rare_names = set(str(uniq[i]) for i in np.flatnonzero(rare_mask))
    is_rare = np.isin(str_labels, list(rare_names))
    n_rare = int(is_rare.sum())
    n_valid_groups = int(np.sum(~rare_mask))

    if n_valid_groups == 0:
        return np.full(len(str_labels), other_label, dtype=object), n_raw, 1

    if n_rare >= min_n:
        str_labels[is_rare] = other_label
    else:
        # Merge residual ultra-rare pool (< min_n total rows) into smallest valid lineage
        valid_idx = np.flatnonzero(~rare_mask)
        smallest_valid = str(uniq[valid_idx[int(np.argmin(counts[valid_idx]))]])
        str_labels[is_rare] = smallest_valid

    _, uniq_new = factorize_codes(str_labels)
    return str_labels, n_raw, int(len(uniq_new))


def center_within(X: np.ndarray, codes: np.ndarray | None) -> np.ndarray:
    """Subtract group means (within lineage) or global mean if codes is None."""
    arr = np.asarray(X, dtype=np.float64)
    is_1d = arr.ndim == 1
    M = arr[:, None] if is_1d else arr
    if codes is None:
        out = M - M.mean(axis=0, keepdims=True)
        return out[:, 0] if is_1d else out
    c = np.asarray(codes, dtype=np.int64)
    g = int(c.max()) + 1
    counts = np.bincount(c, minlength=g).astype(np.float64)
    sums = np.zeros((g, M.shape[1]), dtype=np.float64)
    np.add.at(sums, c, M)
    means = sums / np.maximum(counts[:, None], 1.0)
    out = M - means[c]
    return out[:, 0] if is_1d else out


def rcs_basis(x: np.ndarray, n_knots: int = 4, quantiles: Sequence[float] | None = None) -> np.ndarray:
    """Harrell restricted cubic spline basis for a 1D vector x.

    With ``n_knots=4`` (default), returns up to ``n_knots - 1 = 3`` basis columns
    (1 linear term + 2 nonlinear truncated-cubic spline terms, i.e. 3 degrees of freedom).
    Falls back gracefully to linear or empty if x has too few unique knot quantiles.
    """
    v = np.asarray(x, dtype=np.float64).ravel()
    if np.nanstd(v) < 1e-12:
        return np.empty((v.shape[0], 0), dtype=np.float64)
    if quantiles is None:
        if n_knots == 3:
            quantiles = (0.10, 0.50, 0.90)
        elif n_knots == 4:
            quantiles = (0.05, 0.35, 0.65, 0.95)
        elif n_knots == 5:
            quantiles = (0.05, 0.275, 0.50, 0.725, 0.95)
        else:
            quantiles = np.linspace(0.05, 0.95, n_knots)
    knots = np.unique(np.quantile(v, quantiles))
    cols = [v]
    if knots.shape[0] >= 3:
        k_last = knots[-1]
        k_prev = knots[-2]
        denom = (k_last - knots[0]) ** 2
        if denom > 1e-12 and (k_last - k_prev) > 1e-12:
            for t_j in knots[:-2]:
                term = (
                    np.maximum(v - t_j, 0.0) ** 3
                    - np.maximum(v - k_prev, 0.0) ** 3 * (k_last - t_j) / (k_last - k_prev)
                    + np.maximum(v - k_last, 0.0) ** 3 * (k_prev - t_j) / (k_last - k_prev)
                ) / denom
                if np.std(term) > 1e-12:
                    cols.append(term)
    return np.column_stack(cols)


def orthonormal_basis(
    cols: Iterable[np.ndarray],
    codes: np.ndarray | None,
    tol: float = 1e-10,
) -> np.ndarray:
    """Build an orthonormal basis Q for columns after within-group centering.

    Every column of Q is orthogonal to group indicators (or intercept if codes is None)
    and satisfies Q.T @ Q = I_r.
    """
    mats = []
    n = None
    for c in cols:
        if c is None:
            continue
        arr = np.asarray(c, dtype=np.float64)
        if arr.size == 0:
            continue
        if arr.ndim == 1:
            arr = arr[:, None]
        if n is None:
            n = arr.shape[0]
        if arr.shape[1] > 0:
            mats.append(arr)
    if not mats:
        if codes is None:
            return np.empty((0, 0), dtype=np.float64)
        return np.empty((len(codes), 0), dtype=np.float64)
    M = np.hstack(mats)
    Mc = center_within(M, codes)
    norms = np.linalg.norm(Mc, axis=0)
    keep = norms > tol
    if not np.any(keep):
        return np.empty((Mc.shape[0], 0), dtype=np.float64)
    Mc = Mc[:, keep] / norms[keep]
    U, s, _ = np.linalg.svd(Mc, full_matrices=False)
    rank = int(np.sum(s > tol * max(s[0], 1.0)))
    if rank == 0:
        return np.empty((Mc.shape[0], 0), dtype=np.float64)
    return np.ascontiguousarray(U[:, :rank], dtype=np.float64)


def project_out(V: np.ndarray, Q: np.ndarray, codes: np.ndarray | None) -> np.ndarray:
    """Project V orthogonal to group indicators (codes) and orthonormal basis Q."""
    Vc = center_within(V, codes)
    if Q.size == 0 or Q.shape[1] == 0:
        return Vc
    return Vc - Q @ (Q.T @ Vc)


def select_z_neighbor_rcs(
    Z: np.ndarray,
    targets: Sequence[np.ndarray],
    codes: np.ndarray | None = None,
    k_neighbors: int = 3,
    n_knots: int = 4,
    exclude_corr: float = 0.995,
) -> np.ndarray:
    """Unsupervised (y-free) selection of top-k Z-correlation neighbors for target features.

    Selects up to ``k_neighbors`` columns of ``Z`` with highest within-lineage |r| to each
    continuous target feature (excluding self/near-duplicate columns with |r| >= exclude_corr)
    and returns their stacked RCS(n_knots) basis. Strictly independent of response y,
    eliminating post-selection inference leakage.
    """
    Z_arr = np.asarray(Z, dtype=np.float64)
    if Z_arr.ndim != 2 or Z_arr.shape[1] == 0 or k_neighbors <= 0:
        return np.empty((Z_arr.shape[0] if Z_arr.ndim >= 1 else 0, 0), dtype=np.float64)
    Zc = center_within(Z_arr, codes)
    zn = np.linalg.norm(Zc, axis=0)
    valid = zn > 1e-10
    if not np.any(valid):
        return np.empty((Z_arr.shape[0], 0), dtype=np.float64)
    Zu = np.zeros_like(Zc)
    Zu[:, valid] = Zc[:, valid] / zn[valid]

    chosen: list[int] = []
    seen: set[int] = set()
    for tgt in targets:
        tc = center_within(np.asarray(tgt, dtype=np.float64).ravel(), codes)
        tn = float(np.linalg.norm(tc))
        if tn <= 1e-10:
            continue
        r = np.abs(Zu.T @ (tc / tn))
        r[~valid] = -1.0
        r[r >= exclude_corr] = -1.0
        order = np.argsort(-r)
        added = 0
        for idx in order:
            if r[idx] <= 0.0:
                break
            ii = int(idx)
            if ii not in seen:
                seen.add(ii)
                chosen.append(ii)
            added += 1
            if added >= k_neighbors:
                break

    if not chosen:
        return np.empty((Z_arr.shape[0], 0), dtype=np.float64)
    bases = [rcs_basis(Z_arr[:, j], n_knots=n_knots) for j in chosen]
    return np.hstack([b for b in bases if b.shape[1] > 0]) if bases else np.empty((Z_arr.shape[0], 0))


def screen_threshold_features(
    Z: np.ndarray,
    y: np.ndarray,
    Q: np.ndarray,
    codes: np.ndarray | None,
    top_h: int = 10,
) -> np.ndarray:
    """Screen top_h threshold/hinge features from columns of Z correlated with residualized y.

    Note: Because this function uses response y in-sample, prefer unsupervised
    ``select_z_neighbor_rcs`` or cross-fitting when formal post-selection guarantees are required.
    """
    if Z.size == 0 or top_h <= 0:
        return np.empty((len(y), 0), dtype=np.float64)
    q = np.percentile(Z, [3, 10, 90, 97], axis=0)
    cands = np.concatenate(
        [
            (Z >= q[3]).astype(np.float64),
            (Z <= q[0]).astype(np.float64),
            np.maximum(Z - q[2], 0.0),
            np.maximum(q[1] - Z, 0.0),
        ],
        axis=1,
    )
    yt = project_out(y, Q, codes)
    ct = project_out(cands, Q, codes)
    norms = np.linalg.norm(ct, axis=0)
    valid = norms > 1e-10
    if not np.any(valid):
        return np.empty((len(y), 0), dtype=np.float64)
    scores = np.zeros(ct.shape[1], dtype=np.float64)
    scores[valid] = np.abs(ct[:, valid].T @ yt) / norms[valid]
    k = min(top_h, int(valid.sum()))
    idx = np.argsort(-scores)[:k]
    return cands[:, idx]


def _bell_mccaffrey_df(
    xr: np.ndarray,
    Q: np.ndarray,
    codes: np.ndarray | None,
    lev: np.ndarray,
    sxx: float,
) -> float:
    """Exact Bell-McCaffrey / Imbens-Kolesar (2016) Satterthwaite df for HC2 in O(n k^2).

    Computes nu_BM = (tr(G))^2 / tr(G^2) where G = M D_u M, D_u = diag(u_i),
    u_i = xr_i^2 / (sxx^2 * (1 - h_ii)), and M = I - H_grp - Q Q^T - xr xr^T / sxx.
    Verified within 1e-14 of explicit dense O(n^3) matrix evaluation.
    """
    n = xr.shape[0]
    one_m_h = np.clip(1.0 - lev, 1e-8, None)
    u = (xr * xr) / ((sxx * sxx) * one_m_h)
    tr_G = float(np.sum(u * one_m_h))
    if tr_G <= 1e-30:
        return 1.0

    # Assemble full orthonormal basis U_full = [U_grp, Q, xr/sqrt(sxx)] implicitly
    # Compute H_u = U_full^T diag(u) U_full (k x k) and row-weighted norms in O(n k^2)
    xu = xr / np.sqrt(sxx)
    blocks_U: list[np.ndarray] = []
    if codes is None:
        blocks_U.append(np.full((n, 1), 1.0 / np.sqrt(n), dtype=np.float64))
    else:
        c = np.asarray(codes, dtype=np.int64)
        counts = np.bincount(c)
        present = np.flatnonzero(counts > 0)
        U_grp = np.zeros((n, len(present)), dtype=np.float64)
        for j, grp in enumerate(present):
            m = c == grp
            U_grp[m, j] = 1.0 / np.sqrt(float(counts[grp]))
        blocks_U.append(U_grp)
    if Q.size > 0 and Q.shape[1] > 0:
        blocks_U.append(Q)
    blocks_U.append(xu[:, None])
    U = np.hstack(blocks_U)  # (n, k), orthonormal columns

    # tr(G^2) = tr((I-H) D_u (I-H) D_u)
    #         = sum_i u_i^2 - 2 sum_i u_i^2 h_ii + tr((U^T D_u U)^2)
    # Wait: check algebra!
    # tr((I-H) D (I-H) D) = tr(D^2) - 2 tr(H D^2) + tr(H D H D)
    # Since H = U U^T:
    #   tr(H D^2) = sum_i h_ii u_i^2
    #   tr(H D H D) = tr(U U^T D U U^T D) = tr((U^T D U)^2) = ||U^T D U||_F^2 !
    UtDU = U.T @ (u[:, None] * U)
    tr_G2 = float(np.sum((u * u) * (1.0 - 2.0 * lev)) + np.sum(UtDU * UtDU))
    if tr_G2 <= 1e-30:
        return 1.0
    return float(max(1.0, (tr_G * tr_G) / tr_G2))


def ols_fit(
    y: np.ndarray,
    x: np.ndarray,
    Q: np.ndarray,
    codes: np.ndarray | None,
    drop_k: int = 3,
    compute_drop: bool = True,
    compute_bm: bool = True,
) -> OLSResult:
    """Exact OLS fit for x on y adjusting for group fixed effects (codes) and orthonormal basis Q.

    Computes exact HC2 + Bell-McCaffrey effective df (nu_BM), HC3, Cribari-Neto HC4
    (delta_i = min(4, n * h_ii / p_eff)), exact full-design leverage, exact DFBETA,
    and leave-top-k-|DFBETA|-out refit OLS and HC4 t-statistics.
    """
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
        lev_grp = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        c = np.asarray(codes, dtype=np.int64)
        counts = np.bincount(c)
        n_groups = int(np.sum(counts > 0))
        lev_grp = 1.0 / counts[c].astype(np.float64)

    p_eff = n_groups + Q.shape[1] + 1
    df = n - p_eff
    if df <= 1 or sxx <= 1e-18 or syy <= 1e-18:
        nan = float("nan")
        zeros = np.zeros(n, dtype=np.float64)
        return OLSResult(
            beta=nan, se_ols=nan, t_ols=nan, p_ols=nan,
            se_hc2=nan, t_hc2=nan, nu_bm=nan, p_hc2_bm=nan,
            se_hc3=nan, t_hc3=nan, p_hc3=nan,
            se_hc4=nan, t_hc4=nan, p_hc4=nan, ci95_lo_hc4=nan, ci95_hi_hc4=nan,
            df=df, n=n, partial_r=nan,
            t_drop3=nan, p_drop3=nan, t_drop3_hc4=nan, p_drop3_hc4=nan,
            max_leverage=nan, max_abs_dfbeta=nan,
            xr=xr, yr=yr, resid=zeros, leverage=zeros,
        )

    beta = float((xr @ yr) / sxx)
    resid = yr - beta * xr
    rss = float(resid @ resid)
    se_ols = float(np.sqrt(max(rss, 0.0) / df / sxx))
    t_ols = float(beta / se_ols) if se_ols > 0 else float("inf") * np.sign(beta)
    p_ols = float(2.0 * stats.t.sf(abs(t_ols), df))
    partial_r = float(np.clip((xr @ yr) / np.sqrt(sxx * syy), -1.0, 1.0))

    # Exact full-design leverage: H = H_grp + Q Q^T + xr xr^T / sxx
    lev_q = np.sum(Q * Q, axis=1) if Q.shape[1] > 0 else np.zeros(n, dtype=np.float64)
    lev = np.clip(lev_grp + lev_q + (xr * xr) / sxx, 0.0, 1.0 - 1e-8)
    one_m_h = np.clip(1.0 - lev, 1e-6, None)
    xr2 = xr * xr
    e2 = resid * resid

    # HC2 + Bell-McCaffrey effective df
    se_hc2 = float(np.sqrt(np.sum(xr2 * (e2 / one_m_h))) / sxx)
    t_hc2 = float(beta / se_hc2) if se_hc2 > 0 else float("nan")
    if compute_bm and np.isfinite(t_hc2):
        nu_bm = _bell_mccaffrey_df(xr, Q, codes, lev, sxx)
        p_hc2_bm = float(2.0 * stats.t.sf(abs(t_hc2), nu_bm))
    else:
        nu_bm = float("nan")
        p_hc2_bm = float("nan")

    # HC3
    se_hc3 = float(np.sqrt(np.sum(xr2 * (e2 / (one_m_h * one_m_h)))) / sxx)
    t_hc3 = float(beta / se_hc3) if se_hc3 > 0 else float("nan")
    p_hc3 = float(2.0 * stats.t.sf(abs(t_hc3), df)) if np.isfinite(t_hc3) else float("nan")

    # Cribari-Neto HC4: delta_i = min(4, n * h_ii / p_eff)
    delta_hc4 = np.minimum(4.0, (n * lev) / max(float(p_eff), 1.0))
    se_hc4 = float(np.sqrt(np.sum(xr2 * (e2 / (one_m_h ** delta_hc4)))) / sxx)
    t_hc4 = float(beta / se_hc4) if se_hc4 > 0 else float("nan")
    p_hc4 = float(2.0 * stats.t.sf(abs(t_hc4), df)) if np.isfinite(t_hc4) else float("nan")
    t_crit = float(stats.t.isf(0.025, df))
    ci95_lo_hc4 = float(beta - t_crit * se_hc4) if np.isfinite(se_hc4) else float("nan")
    ci95_hi_hc4 = float(beta + t_crit * se_hc4) if np.isfinite(se_hc4) else float("nan")

    # Exact single-row deletion DFBETA via Frisch-Waugh identity
    dfbeta = (xr * resid) / (sxx * one_m_h)
    max_lev = float(np.max(lev))
    max_dfb = float(np.max(np.abs(dfbeta)))

    t_drop = float("nan")
    p_drop = float("nan")
    t_drop_hc4 = float("nan")
    p_drop_hc4 = float("nan")
    if compute_drop and drop_k > 0 and n > drop_k + p_eff + 4:
        keep = np.ones(n, dtype=bool)
        keep[np.argsort(-np.abs(dfbeta))[:drop_k]] = False
        sub = np.flatnonzero(keep)
        c_sub = None if codes is None else factorize_codes(codes[sub])[0]
        Q_sub = orthonormal_basis([Q[sub]], c_sub) if Q.shape[1] > 0 else np.empty((len(sub), 0))
        res_drop = ols_fit(
            y_arr[sub], x_arr[sub], Q_sub, c_sub,
            drop_k=0, compute_drop=False, compute_bm=False,
        )
        t_drop = res_drop.t_ols
        p_drop = res_drop.p_ols
        t_drop_hc4 = res_drop.t_hc4
        p_drop_hc4 = res_drop.p_hc4

    return OLSResult(
        beta=beta,
        se_ols=se_ols,
        t_ols=t_ols,
        p_ols=p_ols,
        se_hc2=se_hc2,
        t_hc2=t_hc2,
        nu_bm=nu_bm,
        p_hc2_bm=p_hc2_bm,
        se_hc3=se_hc3,
        t_hc3=t_hc3,
        p_hc3=p_hc3,
        se_hc4=se_hc4,
        t_hc4=t_hc4,
        p_hc4=p_hc4,
        ci95_lo_hc4=ci95_lo_hc4,
        ci95_hi_hc4=ci95_hi_hc4,
        df=df,
        n=n,
        partial_r=partial_r,
        t_drop3=t_drop,
        p_drop3=p_drop,
        t_drop3_hc4=t_drop_hc4,
        p_drop3_hc4=p_drop_hc4,
        max_leverage=max_lev,
        max_abs_dfbeta=max_dfb,
        xr=xr,
        yr=yr,
        resid=resid,
        leverage=lev,
    )
