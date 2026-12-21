"""Global quadratic interaction kernel test with unified off-diagonal kernel and M5 diagnostics.

Methodological note on Mechanism M5 (Structural Non-Identifiability) & Linear Adjustment:
1. Kernel-machine interaction tests MUST include linear main effects of ``Z`` in the null
   model. Omitting linear ``Z`` from ``Q_null`` induces severe false-positive leakage even
   under purely linear data-generating processes (analogous to M1, not M5):
   - When ``p < n`` with adequate residual degrees of freedom, pass ``include_linear_z=True``
     in ``build_augmented_null`` to form the strictly y-free basis ``Q = [Z, PC1..k^2]``.
   - When ``p >= n`` (high-dimensional transcriptome scans), set
     ``linear_adjustment="ridge_gcv"`` in ``quadratic_kernel_test`` to perform exact
     orthogonalized in-permutation GCV-Ridge Freedman-Lane refitting on ``Z_perp``.
2. Because low-rank PC curvature ``PC_k^2 = (sum_j v_{kj} z_j)^2`` expands into off-diagonal
   pairwise products ``z_j z_l``, low-rank latent curvature and diffuse pairwise epistasis
   occupy the same second-order polynomial function space. Even after exact linear ``Z``
   adjustment, unmodeled PC curvature outside the top-``k`` basis (e.g. ``PC6-20^2`` when
   ``k = 5``) remains non-identifiable from diffuse epistasis (true Mechanism M5), while
   increasing ``k`` attenuates true pairwise power.
3. IMPORTANT: Passing y-dependent out-of-fold predictions (``y_oof``) or y-screened
   thresholds (``top_h > 0``) into a FIXED null basis ``Q_null`` without refitting them
   inside every Freedman-Lane permutation breaks residual exchangeability and inflates
   Type I error as ``n_pcs`` increases (especially with PC cross-products). Keep
   ``y_oof=None`` and ``top_h=0`` unless refitting the nuisance learner inside every
   permutation.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np

from .core import center_within, orthonormal_basis, project_out, rcs_basis, screen_threshold_features


@dataclass(frozen=True)
class KernelResult:
    stat: float
    p_perm: float
    n_perm: int
    null_rank: int
    off_diagonal: bool
    linear_adjustment_used: str = "none"


def _standardize_within(Z: np.ndarray, codes: np.ndarray | None) -> np.ndarray:
    Zc = center_within(Z, codes)
    sd = Zc.std(axis=0, keepdims=True)
    keep = sd[0] > 1e-10
    if not np.any(keep):
        return np.empty((Zc.shape[0], 0), dtype=np.float64)
    return Zc[:, keep] / sd[:, keep]


def pc_quadratic_features(
    Z: np.ndarray,
    codes: np.ndarray | None,
    n_pcs: int = 5,
    include_cross: bool = False,
) -> np.ndarray:
    """Leading PCs of standardized Z and their squares (optionally cross-products)."""
    Zs = _standardize_within(Z, codes)
    k = min(n_pcs, Zs.shape[0] - 2, Zs.shape[1])
    if k <= 0:
        return np.empty((Zs.shape[0], 0), dtype=np.float64)
    U, s, _ = np.linalg.svd(Zs, full_matrices=False)
    pcs = U[:, :k] * s[:k]
    pcs = pcs / np.maximum(pcs.std(axis=0, keepdims=True), 1e-12)
    cols = [pcs, pcs * pcs]
    if include_cross and k >= 2:
        cross = [pcs[:, a] * pcs[:, b] for a in range(k) for b in range(a + 1, k)]
        cols.append(np.column_stack(cross))
    return np.hstack(cols)


def build_augmented_null(
    Z: np.ndarray,
    y: np.ndarray,
    codes: np.ndarray | None,
    base_covariates: list[np.ndarray] | None = None,
    y_oof: np.ndarray | None = None,
    n_pcs: int = 5,
    include_pc_cross: bool = False,
    include_linear_z: bool = False,
    top_h: int = 0,
    warn_y_dependent: bool = True,
) -> np.ndarray:
    """Build augmented null basis Q containing base covariates and strictly y-free leading PC^2.

    Defaults to ``y_oof=None``, ``n_pcs=5``, ``include_linear_z=False``, and ``top_h=0``
    (strictly y-free basis). When ``p < n`` with adequate degrees of freedom, set
    ``include_linear_z=True`` to include linear ``Z`` main effects directly in ``Q``
    (preventing linear-signal leakage). When ``p >= n``, leave ``include_linear_z=False``
    and pass ``linear_adjustment="ridge_gcv"`` to ``quadratic_kernel_test`` for exact
    in-permutation ridge refitting.
    """
    cols: list[np.ndarray] = []
    if base_covariates:
        cols.extend(base_covariates)
    if include_linear_z:
        Zs = _standardize_within(Z, codes)
        n_lin = int(np.max(codes)) + 1 if codes is not None and len(codes) > 0 else 1
        if Zs.shape[1] >= Zs.shape[0] - n_lin - 10:
            warnings.warn(
                "include_linear_z=True requested with p >= n - n_lineage - 10; residual degrees "
                "of freedom will be exhausted. Use linear_adjustment='ridge_gcv' in "
                "quadratic_kernel_test() for high-dimensional p >= n scans.",
                UserWarning,
                stacklevel=2,
            )
        if Zs.shape[1] > 0:
            cols.append(Zs)
    if y_oof is not None:
        if warn_y_dependent:
            warnings.warn(
                "Passing y-dependent `y_oof` into a fixed null basis without refitting inside "
                "permutations breaks residual exchangeability and inflates Type I error as "
                "`n_pcs` grows; use `y_oof=None` (with `include_linear_z=True` when p < n or "
                "`linear_adjustment='ridge_gcv'` when p >= n).",
                UserWarning,
                stacklevel=2,
            )
        cols.append(rcs_basis(y_oof, n_knots=4))
    if n_pcs > 0:
        cols.append(pc_quadratic_features(Z, codes, n_pcs=n_pcs, include_cross=include_pc_cross))
    Q_pre = orthonormal_basis(cols, codes)
    if top_h > 0:
        if warn_y_dependent:
            warnings.warn(
                "Using `top_h > 0` screens threshold features in-sample using `y`; without "
                "refitting inside permutations this induces post-selection leakage.",
                UserWarning,
                stacklevel=2,
            )
        thr = screen_threshold_features(Z, y, Q_pre, codes, top_h=top_h)
        if thr.shape[1] > 0:
            cols.append(thr)
            return orthonormal_basis(cols, codes)
    return Q_pre


def _ridge_gcv_resid_batch(
    Y: np.ndarray,
    U_nuis: np.ndarray,
    Up: np.ndarray,
    s2p: np.ndarray,
    df_eff: int,
    lam_grid: np.ndarray,
) -> np.ndarray:
    """Exact simultaneous OLS on hard nuisance U_nuis + GCV-Ridge on orthogonalized Zs_perp."""
    Yp = Y - U_nuis @ (U_nuis.T @ Y)
    if Up.shape[1] == 0:
        return Yp
    UtY = Up.T @ Yp
    UtY2 = UtY * UtY
    tot2 = np.sum(Yp * Yp, axis=0)
    rem = np.maximum(tot2 - np.sum(UtY2, axis=0), 0.0)
    best_gcv = np.full(Y.shape[1], np.inf)
    best_lam = np.full(Y.shape[1], lam_grid[-1])
    for lam in lam_grid:
        w = lam / (s2p + lam)
        rss = np.maximum(rem + (w * w) @ UtY2, 1e-30)
        tr_i_h = max(df_eff - float(np.sum(1.0 - w)), 1.0)
        gcv = rss / (tr_i_h * tr_i_h)
        imp = gcv < best_gcv
        best_gcv[imp] = gcv[imp]
        best_lam[imp] = lam
    E = Yp.copy()
    for lam in np.unique(best_lam):
        cols = np.flatnonzero(best_lam == lam)
        shrink = s2p / (s2p + lam)
        E[:, cols] -= Up @ (shrink[:, None] * UtY[:, cols])
    return E


def quadratic_kernel_test(
    Z: np.ndarray,
    y: np.ndarray,
    Q_null: np.ndarray,
    codes: np.ndarray | None,
    B: int = 999,
    seed: int = 0,
    chunk: int = 250,
    off_diagonal: bool = True,
    linear_adjustment: str = "auto",
) -> KernelResult:
    """Score test for global pairwise non-additivity via within-lineage Freedman-Lane permutation.

    When ``off_diagonal=True`` (default, unified across package and manuscript), builds the
    exact off-diagonal pairwise product kernel:
        K_offdiag = [(Zs Zs^T)^2 - (Zs^2)(Zs^2)^T] / (p * (p - 1)),
    which equals (2 / (p*(p-1))) * sum_{j < l} (z_j * z_l)(z_j * z_l)^T and excludes
    diagonal self-square z_j^2 terms. Set ``off_diagonal=False`` for legacy (G o G).

    Parameters
    ----------
    linear_adjustment : {"auto", "linear_z", "ridge_gcv", "none"}, default "auto"
        - ``"auto"`` (safe default): if linear ``Z`` is already spanned by ``[lineage, Q_null]``
          (e.g. via ``build_augmented_null(..., include_linear_z=True)``), projects ``Q_null``
          as-is; otherwise appends exact ``y``-free linear ``Z`` when ``p <= df_avail // 2``
          and ``df_avail - p >= 25`` (``"linear_z"``), or dispatches to exact orthogonalized
          in-permutation GCV-Ridge Freedman-Lane (``"ridge_gcv"``) in high dimensions.
        - ``"linear_z"``: appends standardized ``Z`` to ``Q_null`` (strictly ``y``-free OLS).
        - ``"ridge_gcv"``: exact orthogonalized simultaneous OLS on ``Q_null`` + GCV-Ridge on
          ``Zs_perp = (I - P_{U_nuis}) Zs``, refitted inside every Freedman-Lane permutation
          ``Y_perm = yhat0 + pi(e0)`` for valid high-dimensional (``p >= n``) linear adjustment.
        - ``"none"``: projects out ``Q_null`` and lineage intercepts only (use only if linear
          ``Z`` is already in ``Q_null`` or for explicit omission diagnostics).
    """
    if linear_adjustment not in ("auto", "linear_z", "ridge_gcv", "none"):
        raise ValueError(
            f"Unknown linear_adjustment={linear_adjustment!r}; expected 'auto', 'linear_z', 'ridge_gcv', or 'none'."
        )
    n = len(y)
    Zs = _standardize_within(Z, codes)
    p = Zs.shape[1]
    if p < 2:
        return KernelResult(
            stat=float("nan"), p_perm=float("nan"), n_perm=0,
            null_rank=Q_null.shape[1], off_diagonal=off_diagonal,
            linear_adjustment_used="none",
        )

    G = Zs @ Zs.T
    if off_diagonal:
        Z2 = Zs * Zs
        K = (G * G - Z2 @ Z2.T) / float(p * (p - 1))
    else:
        K = (G * G) / float(p * p)

    c = np.zeros(n, dtype=np.int64) if codes is None else np.asarray(codes, dtype=np.int64)
    n_g = int(c.max()) + 1
    groups = [np.flatnonzero(c == k) for k in range(n_g)]
    perm_groups = [g for g in groups if g.shape[0] >= 2]

    # Build lineage + Q_null orthonormal nuisance basis to inspect linear Z coverage & df
    Ug = np.zeros((n, n_g), dtype=np.float64)
    for g in range(n_g):
        m = c == g
        cnt_g = int(np.sum(m))
        if cnt_g > 0:
            Ug[m, g] = 1.0 / np.sqrt(cnt_g)
    U_nuis = np.hstack([Ug, Q_null]) if Q_null.shape[1] > 0 else Ug
    df_avail = max(n - U_nuis.shape[1], 1)

    mode = linear_adjustment
    if mode == "auto":
        Zs_perp_chk = Zs - U_nuis @ (U_nuis.T @ Zs)
        max_rem = float(np.max(np.sum(Zs_perp_chk * Zs_perp_chk, axis=0))) if p > 0 else 0.0
        if max_rem <= 1e-8 * n:
            mode = "already_in_Q"
        elif p <= max(1, df_avail // 2) and (df_avail - p) >= 25:
            mode = "linear_z"
        else:
            mode = "ridge_gcv"

    Q_eff = Q_null
    if mode == "linear_z":
        Q_eff = orthonormal_basis([Q_null, Zs] if Q_null.shape[1] > 0 else [Zs], codes)
        e0 = project_out(y, Q_eff, codes)
        yhat0 = None
    elif mode == "ridge_gcv":
        Zs_perp = Zs - U_nuis @ (U_nuis.T @ Zs)
        Up, svp, _ = np.linalg.svd(Zs_perp, full_matrices=False)
        s2p = svp * svp
        pos = s2p > 1e-8
        Up, s2p = Up[:, pos], s2p[pos]
        scale_s2 = float(np.median(s2p)) if s2p.size > 0 else float(p)
        lam_grid = scale_s2 * np.logspace(-2.5, 3.5, 25)
        e0 = _ridge_gcv_resid_batch(y[:, None], U_nuis, Up, s2p, df_avail, lam_grid)[:, 0]
        yhat0 = y - e0
    else:
        e0 = project_out(y, Q_eff, codes)
        yhat0 = None

    denom0 = float(e0 @ e0)
    if denom0 <= 1e-18:
        return KernelResult(
            stat=float("nan"), p_perm=float("nan"), n_perm=0,
            null_rank=Q_eff.shape[1], off_diagonal=off_diagonal,
            linear_adjustment_used=mode,
        )
    obs = float((e0 @ (K @ e0)) / denom0)

    rng = np.random.default_rng(seed)
    cnt = 0
    done = 0
    while done < B:
        b = min(chunk, B - done)
        P = np.broadcast_to(e0[:, None], (n, b)).copy()
        for g in perm_groups:
            m = g.shape[0]
            order = np.argsort(rng.random((m, b)), axis=0)
            P[g, :] = e0[g[order]]
        if mode == "ridge_gcv":
            Pr = _ridge_gcv_resid_batch(yhat0[:, None] + P, U_nuis, Up, s2p, df_avail, lam_grid)
        else:
            Pr = project_out(P, Q_eff, codes)
        num = np.sum(Pr * (K @ Pr), axis=0)
        den = np.maximum(np.sum(Pr * Pr, axis=0), 1e-30)
        stats_p = num / den
        cnt += int(np.sum(stats_p >= obs - 1e-12))
        done += b

    return KernelResult(
        stat=obs,
        p_perm=(1.0 + cnt) / (B + 1.0),
        n_perm=B,
        null_rank=Q_eff.shape[1],
        off_diagonal=off_diagonal,
        linear_adjustment_used=mode,
    )
