"""Unit tests for interaudit v1.0.0: exact HC2-BM/HC3/HC4/DFBETA, rare-lineage collapse,
Wild Bootstrap Webb6, off-diagonal kernel, Z-neighbor RCS, sequential L1->L2, L3b, and CLI."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from interaudit import (
    apriori_power_binary,
    build_augmented_null,
    build_power_atlas,
    collapse_rare_lineages,
    deterministic_seed,
    mde_from_cell_counts,
    min_detectable_r,
    ols_fit,
    orthonormal_basis,
    power_partial_r,
    quadratic_kernel_test,
    rank_int,
    rcs_basis,
    run_ablation_ladder,
    scan_pairs_with_pruning,
    select_z_neighbor_rcs,
    stratified_fl_perm,
    wild_bootstrap_webb6,
)
from interaudit.cli import main as cli_main
from interaudit.perm import build_variance_strata


def _dense_ols_all(y, x, covs, codes):
    """Reference dense-matrix OLS + HC2-BM + HC3 + HC4 + exact leave-one-out beta."""
    n = len(y)
    g = int(codes.max()) + 1
    D = np.zeros((n, g), dtype=np.float64)
    D[np.arange(n), codes] = 1.0
    X = np.column_stack([D] + covs + [x])
    p_eff = X.shape[1]
    XtX_inv = np.linalg.inv(X.T @ X)
    beta_hat = XtX_inv @ (X.T @ y)
    e = y - X @ beta_hat
    df = n - p_eff
    H = X @ XtX_inv @ X.T
    h = np.diag(H)
    se_ols = np.sqrt((e @ e) / df * XtX_inv[-1, -1])
    t_ols = beta_hat[-1] / se_ols

    # HC2 + exact dense Bell-McCaffrey nu_BM
    w2 = (e ** 2) / (1.0 - h)
    V_hc2 = XtX_inv @ (X.T * w2) @ X @ XtX_inv
    t_hc2 = beta_hat[-1] / np.sqrt(V_hc2[-1, -1])
    M = np.eye(n) - H
    g_vec = (X @ XtX_inv)[:, -1]
    u = (g_vec ** 2) / (1.0 - h)
    G_bm = M @ np.diag(u) @ M
    nu_bm = (np.trace(G_bm) ** 2) / np.trace(G_bm @ G_bm)

    # HC3
    w3 = (e / (1.0 - h)) ** 2
    V_hc3 = XtX_inv @ (X.T * w3) @ X @ XtX_inv
    t_hc3 = beta_hat[-1] / np.sqrt(V_hc3[-1, -1])

    # HC4
    delta = np.minimum(4.0, n * h / p_eff)
    w4 = (e ** 2) / ((1.0 - h) ** delta)
    V_hc4 = XtX_inv @ (X.T * w4) @ X @ XtX_inv
    t_hc4 = beta_hat[-1] / np.sqrt(V_hc4[-1, -1])

    # Direct leave-one-out beta change
    dfb = np.zeros(n)
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        b_i = np.linalg.lstsq(X[m], y[m], rcond=None)[0][-1]
        dfb[i] = beta_hat[-1] - b_i
    return beta_hat[-1], t_ols, t_hc2, nu_bm, t_hc3, t_hc4, h, dfb


def test_ols_hc2bm_hc3_hc4_leverage_dfbeta_match_dense_exact():
    rng = np.random.default_rng(42)
    n = 120
    codes = rng.integers(0, 5, size=n)
    c1 = rng.normal(size=n)
    c2 = rng.normal(size=n) + 0.5 * c1
    x = rng.normal(size=n) + 0.3 * c1
    y = 0.7 * c1 - 0.4 * c2 + 0.5 * x + rng.normal(scale=1.2, size=n)
    y[0] += 6.0

    Q = orthonormal_basis([c1, c2], codes)
    res = ols_fit(y, x, Q, codes, drop_k=3, compute_drop=True, compute_bm=True)
    b_ref, t_ref, hc2_ref, nu_ref, hc3_ref, hc4_ref, h_ref, dfb_ref = _dense_ols_all(y, x, [c1, c2], codes)

    assert np.isclose(res.beta, b_ref, rtol=1e-10, atol=1e-10)
    assert np.isclose(res.t_ols, t_ref, rtol=1e-10, atol=1e-10)
    assert np.isclose(res.t_hc2, hc2_ref, rtol=1e-10, atol=1e-10)
    assert np.isclose(res.nu_bm, nu_ref, rtol=1e-10, atol=1e-10)
    assert np.isclose(res.t_hc3, hc3_ref, rtol=1e-10, atol=1e-10)
    assert np.isclose(res.t_hc4, hc4_ref, rtol=1e-10, atol=1e-10)
    assert np.allclose(res.leverage, h_ref, rtol=1e-10, atol=1e-10)
    assert np.isclose(res.max_abs_dfbeta, np.max(np.abs(dfb_ref)), rtol=1e-9, atol=1e-9)
    assert np.isfinite(res.t_drop3_hc4) and np.isfinite(res.p_drop3_hc4)


def test_collapse_rare_lineages_and_deterministic_seed():
    labels = ["Lung"] * 10 + ["Skin"] * 8 + ["Embryonal"] * 1 + ["Hair"] * 2
    col, n_raw, n_col = collapse_rare_lineages(labels, min_n=5)
    assert n_raw == 4
    assert n_col == 2  # 3 rare rows < 5 -> merged into smallest valid ("Skin")
    _, counts = np.unique(col, return_counts=True)
    assert np.all(counts >= 5)

    labels2 = ["Lung"] * 10 + ["Skin"] * 8 + ["A"] * 3 + ["B"] * 3
    col2, n_raw2, n_col2 = collapse_rare_lineages(labels2, min_n=5)
    assert n_raw2 == 4 and n_col2 == 3
    assert "Other_rare" in set(col2)

    assert deterministic_seed("C10", "GDSC1") == deterministic_seed("C10", "GDSC1")
    assert deterministic_seed("C10", "GDSC1") != deterministic_seed("C10", "GDSC2")


def test_rcs_and_rank_int_properties():
    rng = np.random.default_rng(7)
    x = rng.lognormal(size=200)
    z = rank_int(x)
    assert abs(z.mean()) < 1e-12
    assert abs(z.std() - 1.0) < 0.05
    B = rcs_basis(x, n_knots=4)
    assert B.shape == (200, 3)  # 4 knots = 3 df (1 linear + 2 spline)
    B_bin = rcs_basis((x > np.median(x)).astype(float), n_knots=4)
    assert B_bin.shape == (200, 1)


def test_hc4_and_wild_bootstrap_control_binary_het_11_null():
    """Verify HC4 and Wild Bootstrap (Webb6) control double-mutant heteroscedasticity at n11 >= 15."""
    rng = np.random.default_rng(2026)
    n = 360
    codes = rng.integers(0, 6, size=n)
    fp_ols = fp_hc4 = fp_wb = 0
    reps = 80
    for r in range(reps):
        A = (rng.random(n) < 0.22).astype(float)
        B = (rng.random(n) < 0.35).astype(float)
        if np.sum((A > 0) & (B > 0)) < 15:
            A[:16] = 1.0
            B[:16] = 1.0
        sd = np.where((A > 0) & (B > 0), 4.0, 1.0)
        y = 0.4 * A - 0.3 * B + rng.normal(0.0, sd)
        Q = orthonormal_basis([A, B], codes)
        fit = ols_fit(y, A * B, Q, codes, compute_drop=False)
        wb = wild_bootstrap_webb6(y, A * B, Q, codes, B=199, seed=r)
        fp_ols += int(fit.p_ols <= 0.05)
        fp_hc4 += int(fit.p_hc4 <= 0.05)
        fp_wb += int(wb.p_wb_hc3 <= 0.05)
    assert fp_ols / reps > 0.30
    assert fp_hc4 / reps <= 0.11
    assert fp_wb / reps <= 0.12


def test_ablation_sequential_L1_before_L2_and_uniform_L3b():
    """Verify L1 failure is NEVER misattributed to L2_driver_depleted, and L3b runs uniformly."""
    rng = np.random.default_rng(321)
    n = 360
    lineage = rng.integers(0, 6, size=n)
    # Case 1: Pure lineage artifact where driver tier has n11 = 0 -> MUST collapse at L1_lineage!
    A_all = (lineage == 0).astype(float)
    B_all = (rng.random(n) < np.where(lineage == 0, 0.7, 0.15)).astype(float)
    A_drv = np.zeros(n)  # 0 drivers -> driver_depleted
    B_drv = np.zeros(n)
    # Lineage 0 has strong main effect; within lineage 0 no interaction
    y_lin = 3.0 * (lineage == 0) + rng.normal(0, 1.0, size=n)
    # Induce naive L0 interaction strictly via lineage pooling (put B=1 in lineage 0 high)
    y_lin = 2.5 * (lineage == 0) - 1.5 * (lineage == 1) + rng.normal(0, 0.8, size=n)
    rep1 = run_ablation_ladder(
        y=y_lin, A_raw=A_all, B_raw=B_all, a_bin=True, b_bin=True,
        lineage=lineage, A_driver=A_drv, B_driver=B_drv, B_perm=199, seed=1,
    )
    assert rep1.status == "driver_depleted"
    assert rep1.collapse_step in ("L0_not_sig", "L1_lineage")

    # Case 2: Genuine pan-cancer binary x continuous interaction survives L4 and populates L3b + MDE
    A_true = (rng.random(n) < 0.25).astype(float)
    B_true = rng.normal(size=n)
    y_true = 0.5 * A_true - 0.3 * B_true + 0.9 * (A_true * B_true) + rng.normal(0, 0.8, size=n)
    rep2 = run_ablation_ladder(
        y=y_true, A_raw=A_true, B_raw=B_true, a_bin=True, b_bin=False,
        lineage=lineage, expected_sign=+1, B_perm=299, seed=2,
    )
    assert rep2.survived_L4
    assert rep2.collapse_step == "SURVIVED"
    assert rep2.L3b_survived is True
    assert np.isfinite(rep2.mde_80) and 0.0 < rep2.mde_80 < 0.5
    assert rep2.L4_ci95_lo < rep2.L4_beta < rep2.L4_ci95_hi


def test_off_diagonal_kernel_exact_and_power_atlas():
    rng = np.random.default_rng(99)
    n, p = 60, 12
    codes = rng.integers(0, 3, size=n)
    Z = rng.normal(size=(n, p))
    y = rng.normal(size=n)
    Q0 = orthonormal_basis([], codes)

    # Verify off_diagonal kernel stat matches explicit sum_{j<l} (z_j * z_l) formula
    from interaudit.kernel import _standardize_within
    Zs = _standardize_within(Z, codes)
    K_explicit = np.zeros((n, n))
    for j in range(p):
        for l in range(j + 1, p):
            v = Zs[:, j] * Zs[:, l]
            K_explicit += np.outer(v, v)
    K_explicit *= 2.0 / (p * (p - 1))
    e0 = y - np.array([y[codes == c].mean() for c in codes])
    stat_explicit = float((e0 @ (K_explicit @ e0)) / (e0 @ e0))
    kr = quadratic_kernel_test(Z, y, Q0, codes, B=99, seed=5, off_diagonal=True, linear_adjustment="none")
    assert np.isclose(kr.stat, stat_explicit, rtol=1e-12, atol=1e-12)
    assert kr.off_diagonal is True
    assert kr.linear_adjustment_used == "none"

    # Power atlas + a priori MDE
    r_star = min_detectable_r(466, 0.05 / 12_500_000, target_power=0.80)
    assert 0.25 < r_star < 0.40
    assert abs(power_partial_r(466, r_star, 0.05 / 12_500_000) - 0.80) < 1e-3
    d_star = mde_from_cell_counts(400, 100, 80, 15, alpha=0.05, target_power=0.80)
    assert abs(apriori_power_binary(400, 100, 80, 15, d_star, alpha=0.05) - 0.80) < 1e-3
    c_df, b_df = build_power_atlas()
    assert len(c_df) > 0 and len(b_df) > 0


def test_z_neighbor_rcs_and_scan_pairs_with_pruning():
    rng = np.random.default_rng(2026)
    n, p = 320, 10
    codes = rng.integers(0, 4, size=n)
    X = rng.normal(size=(n, p))
    X[:, 2] = 0.85 * X[:, 0] + np.sqrt(1 - 0.85 ** 2) * rng.normal(size=n)
    X[:, 3] = 0.85 * X[:, 0] + np.sqrt(1 - 0.85 ** 2) * rng.normal(size=n)
    zn = select_z_neighbor_rcs(X, [X[:, 0]], codes=codes, k_neighbors=2, n_knots=4)
    assert zn.shape == (n, 6)  # 2 neighbors * 3 RCS basis cols

    hinge4 = np.maximum(0.0, X[:, 4] - np.quantile(X[:, 4], 0.85))
    y = 1.2 * hinge4 + 0.5 * X[:, 0] - 0.4 * X[:, 1] + 0.75 * (X[:, 0] * X[:, 1]) + rng.normal(size=n)
    res = scan_pairs_with_pruning(y, X, codes, fdr_q=0.10, screen_mode="znbr", inference="hc4", seed=11)
    assert (0, 1) in res["marginal_selected"], f"True pair missed: {res['marginal_selected']}"
    assert len(res["marginal_selected"]) >= 2, "Expected proxy spillover in marginal scan"
    assert res["cond_selected"] == [(0, 1)], f"Conditional pruning failed: {res['cond_selected']}"


def test_cli_nan_safety_and_all_subcommands(capsys):
    rng = np.random.default_rng(55)
    n = 120
    df = pd.DataFrame(
        {
            "y": rng.normal(size=n),
            "A": (rng.random(n) < 0.3).astype(float),
            "B": rng.normal(size=n),
            "C": rng.normal(size=n),
            "lineage": [np.nan if i < 3 else f"L{i % 4}" for i in range(n)],
            "sex": [np.nan if i < 5 else ("Male" if i % 2 else "Female") for i in range(n)],
        }
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "toy.csv"
        df.to_csv(p, index=False)

        rc1 = cli_main(["audit", "--input", str(p), "--y", "y", "--a", "A", "--b", "B",
                        "--a-binary", "--lineage", "lineage", "--sex", "sex", "--perms", "99"])
        assert rc1 == 0
        out1 = json.loads(capsys.readouterr().out)
        assert out1["status"] == "ok" and np.isfinite(out1["L4_p_hc4"])

        rc2 = cli_main(["scan", "--input", str(p), "--y", "y", "--lineage", "lineage",
                        "--features", "A,B,C", "--inference", "hc4"])
        assert rc2 == 0
        out2 = json.loads(capsys.readouterr().out)
        assert out2["m_pairs"] == 3

        rc3 = cli_main(["kernel", "--input", str(p), "--y", "y", "--lineage", "lineage",
                        "--features", "A,B,C", "--n-pcs", "2", "--perms", "49"])
        assert rc3 == 0
        out3 = json.loads(capsys.readouterr().out)
        assert out3["off_diagonal"] is True and np.isfinite(out3["p_perm"])
        assert out3["linear_adjustment_used"] == "linear_z"


def test_l3b_leverage_guard_prevents_singleton_h1():
    """Verify L3b enforces >=5 carriers/non-carriers AND drops cell-collinear columns that induce h>=0.99."""
    rng = np.random.default_rng(777)
    n = 300
    # 5 lineages of 60 each; replicate C42 geometry: in lineage 0, B=1 ONLY when A=1 (n01=0, n11=10),
    # and outside lineage 0 there is only 1 double-mutant (so B*lin0 + A*B would isolate 1 cell with h=1.0).
    lineage = np.repeat(np.arange(5), 60)
    A = np.zeros(n, dtype=float)
    B = np.zeros(n, dtype=float)
    # Lineage 0: 30 A=1 (10 with B=1), 30 A=0 (0 with B=1)
    A[:30] = 1.0
    B[:10] = 1.0
    # Lineages 1..4: B=1 in 12 cells each (all A=0), except 1 singleton double-mutant in lineage 1
    for g in range(1, 5):
        s = g * 60
        A[s : s + 8] = 1.0
        B[s + 10 : s + 22] = 1.0
    B[60] = 1.0  # single non-lineage-0 double mutant (A=1, B=1)
    y = 0.4 * A - 0.3 * B + 0.5 * (A * B) + rng.normal(0.0, 1.0, size=n)

    rep = run_ablation_ladder(
        y=y, A_raw=A, B_raw=B, a_bin=True, b_bin=True,
        lineage=lineage, B_perm=99, seed=13,
    )
    assert rep.status == "ok"
    assert rep.L3b_n_cols > 0
    assert rep.L3b_guard_triggered is True
    assert np.isfinite(rep.L3b_pre_guard_max_lev) and rep.L3b_pre_guard_max_lev >= 0.99
    assert isinstance(rep.L3b_dropped_cols, str) and len(rep.L3b_dropped_cols) > 0
    assert np.isfinite(rep.L3b_max_leverage) and rep.L3b_max_leverage < 0.99
    assert np.isfinite(rep.L3b_rev_p_hc4) and 0.0 <= rep.L3b_rev_p_hc4 <= 1.0
    assert np.isfinite(rep.L3b_beta_ratio) and np.isfinite(rep.L3b_se_inflation) and np.isfinite(rep.L3b_mde_80)


def test_kernel_yfree_default_and_yoof_warning():
    """Verify build_augmented_null defaults to y-free basis and warns when y_oof is supplied."""
    import pytest

    rng = np.random.default_rng(101)
    n, p = 120, 20
    codes = rng.integers(0, 4, size=n)
    Z = rng.normal(size=(n, p))
    y = rng.normal(size=n)

    Q_free = build_augmented_null(Z, y, codes, n_pcs=5)
    kr = quadratic_kernel_test(Z, y, Q_free, codes, B=99, seed=1)
    assert np.isfinite(kr.p_perm) and 0.0 < kr.p_perm <= 1.0

    with pytest.warns(UserWarning, match="exchangeability"):
        _ = build_augmented_null(Z, y, codes, y_oof=rng.normal(size=n), n_pcs=5)


def test_kernel_linear_z_and_inperm_ridge_gcv():
    """Smoke-test that default auto linear adjustment substantially reduces linear-omission inflation in p < n and p > n."""
    rng = np.random.default_rng(2027)
    # Regime 1: p < n with strong linear Z main effect
    n, p = 150, 25
    codes = rng.integers(0, 4, size=n)
    Z = rng.normal(size=(n, p))
    y_lin = Z[:, :5] @ np.array([2.0, -1.8, 1.5, -1.2, 1.0]) + rng.normal(size=n)

    # Explicit include_linear_z=True -> auto detects Z already in Q
    Q_z = build_augmented_null(Z, y_lin, codes, n_pcs=5, include_linear_z=True)
    assert Q_z.shape[1] == p + 5
    kr1 = quadratic_kernel_test(Z, y_lin, Q_z, codes, B=99, seed=3)
    assert kr1.linear_adjustment_used == "already_in_Q"
    assert np.isfinite(kr1.p_perm) and 0.0 < kr1.p_perm <= 1.0

    # Default path (include_linear_z=False, linear_adjustment="auto") auto-dispatches to linear_z & stays calibrated!
    fp_auto_lowp = 0
    fp_none_lowp = 0
    reps = 40
    for r in range(reps):
        # Correlated skewed features (mimicking RNA-seq expression) where omitted linear Z leaks strongly
        lat = rng.normal(size=(n, 3))
        Zr = np.exp(0.55 * (lat @ rng.normal(size=(3, p)) / np.sqrt(3.0) + rng.normal(size=(n, p))))
        yr = Zr[:, :5] @ np.array([2.0, -1.8, 1.5, -1.2, 1.0]) + rng.normal(size=n)
        Qr = build_augmented_null(Zr, yr, codes, n_pcs=5)
        k_auto = quadratic_kernel_test(Zr, yr, Qr, codes, B=199, seed=r)
        k_none = quadratic_kernel_test(Zr, yr, Qr, codes, B=199, seed=r, linear_adjustment="none")
        assert k_auto.linear_adjustment_used == "linear_z"
        fp_auto_lowp += int(k_auto.p_perm <= 0.05)
        fp_none_lowp += int(k_none.p_perm <= 0.05)
    assert fp_auto_lowp / reps <= 0.15, f"Default auto linear_z failed linear null: {fp_auto_lowp}/{reps}"
    assert fp_none_lowp / reps >= 0.35, f"Expected linear omission inflation with none: {fp_none_lowp}/{reps}"

    # Regime 2: p > n high-dimensional scan -> default auto dispatches to in-perm GCV-Ridge FL & stays calibrated
    n2, p2 = 80, 150
    codes2 = rng.integers(0, 3, size=n2)
    fp_auto_hip = 0
    for r in range(25):
        Z2 = rng.normal(size=(n2, p2))
        y2 = Z2[:, :8] @ rng.normal(scale=1.2, size=8) + rng.normal(size=n2)
        Q2 = build_augmented_null(Z2, y2, codes2, n_pcs=5)
        kr2 = quadratic_kernel_test(Z2, y2, Q2, codes2, B=199, seed=100 + r)
        assert kr2.linear_adjustment_used == "ridge_gcv"
        fp_auto_hip += int(kr2.p_perm <= 0.05)
    assert fp_auto_hip / 25 <= 0.16, f"Default auto ridge_gcv failed p>n linear null: {fp_auto_hip}/25"


def test_ratio_rule_endpoint_and_neutral_l3b_flag():
    """Verify ratio logic computes exact log-ratio A-B separately from residual A*B, binary OR evaluates
    even on mutually exclusive features, continuous OR is marked not_evaluated, and L3b flag is neutral."""
    rng = np.random.default_rng(404)
    n = 240
    lineage = rng.integers(0, 4, size=n)
    # 1) Pure log-ratio signal (additive on log2 expression scale, zero second-order interaction!)
    A_log = rng.normal(5.0, 1.5, size=n)
    B_log = rng.normal(4.0, 1.5, size=n)
    y_ratio = -0.7 * (A_log - B_log) + rng.normal(0.0, 0.8, size=n)
    rep_ratio = run_ablation_ladder(
        y=y_ratio, A_raw=A_log, B_raw=B_log, a_bin=False, b_bin=False,
        lineage=lineage, logic="ratio", expected_sign=+1, B_perm=99, seed=1,
    )
    assert rep_ratio.rule_endpoint == "log_ratio"
    assert rep_ratio.rule_p_hc4 < 1e-10 and rep_ratio.rule_t_hc4 < -8.0
    assert rep_ratio.r2_rule > 0.50
    assert rep_ratio.L4_p_hc4 > 0.05 and not rep_ratio.survived_L4  # zero residual product interaction!

    # 2) Mutually exclusive binary OR (n11=0 -> untestable_sparse for A*B, yet binary_or rule replicates!)
    A_me = np.zeros(n)
    B_me = np.zeros(n)
    A_me[:40] = 1.0
    B_me[40:80] = 1.0
    y_or = -1.2 * np.maximum(A_me, B_me) + rng.normal(0.0, 0.7, size=n)
    rep_or = run_ablation_ladder(
        y=y_or, A_raw=A_me, B_raw=B_me, a_bin=True, b_bin=True,
        lineage=lineage, logic="OR", expected_sign=+1, B_perm=99, seed=2,
    )
    assert rep_or.status == "untestable_sparse"
    assert rep_or.rule_endpoint == "binary_or"
    assert rep_or.rule_p_hc4 < 1e-10 and rep_or.r2_rule > 0.25
    # Verify single-gene & additive partial R^2 are computed independently of the A*B residual gate!
    assert np.isfinite(rep_or.r2_best_single) and np.isfinite(rep_or.r2_additive)
    assert rep_or.r2_additive >= rep_or.r2_best_single - 1e-12

    # 3) Continuous OR -> explicitly not_evaluated (never proxied by product)
    rep_cor = run_ablation_ladder(
        y=y_ratio, A_raw=A_log, B_raw=B_log, a_bin=False, b_bin=False,
        lineage=lineage, logic="OR", expected_sign=+1, B_perm=99, seed=3,
    )
    assert rep_cor.rule_endpoint == "not_evaluated" and np.isnan(rep_cor.r2_rule) and np.isnan(rep_cor.rule_p_hc4)
    assert "L3b_driver_x_lineage_attenuated" not in rep_ratio.flags

    # 4) Positive test for neutral L3b_p_gt_05 flag on a binary-driver interaction where
    #    primary L4 survives (pan-cancer A*B driven entirely by A*lineage heterogeneity) and L3b fails!
    rng_l3b = np.random.default_rng(808)
    n_l = 320
    lin_l = np.repeat(np.arange(4), 80)
    A_l = np.zeros(n_l)
    B_l = np.zeros(n_l)
    # Lineage 0 has B=1 enriched with A=1 AND a strong lineage-0-specific A effect (+2.5*A*I(lin==0))
    for g in range(4):
        s = g * 80
        A_l[s : s + 30] = 1.0
        if g == 0:
            B_l[s : s + 24] = 1.0  # strong co-enrichment of B=1 in lin 0 among A=1
            B_l[s + 30 : s + 42] = 1.0
        else:
            B_l[s : s + 6] = 1.0
            B_l[s + 30 : s + 55] = 1.0
    y_l = 2.4 * A_l * (lin_l == 0) + 0.3 * B_l + rng_l3b.normal(0.0, 0.8, size=n_l)
    rep_l3b = run_ablation_ladder(
        y=y_l, A_raw=A_l, B_raw=B_l, a_bin=True, b_bin=True,
        lineage=lin_l, expected_sign=+1, B_perm=99, seed=4,
    )
    assert rep_l3b.status == "ok"
    assert rep_l3b.survived_L4 is True
    assert rep_l3b.L3b_survived is False
    assert "L3b_p_gt_05" in rep_l3b.flags.split(";")

    # 5) Independent raw vs driver testability (C43 CTRPv2 Skin geometry: driver 35/10 passes, raw 36/9 fails)
    n_d = 45
    A_raw_d = np.zeros(n_d); A_raw_d[:36] = 1.0
    A_drv_d = np.zeros(n_d); A_drv_d[:35] = 1.0
    B_cont_d = rng_l3b.normal(size=n_d)
    y_d = 0.2 * B_cont_d + rng_l3b.normal(size=n_d)
    rep_d = run_ablation_ladder(
        y=y_d, A_raw=A_raw_d, B_raw=B_cont_d, a_bin=True, b_bin=False,
        A_driver=A_drv_d, lineage=None, faithful_tier="driver", expected_sign=+1, B_perm=49, seed=5,
    )
    assert rep_d.status == "ok"
    assert rep_d.nA_raw == 36 and rep_d.nA == 35
    assert rep_d.collapse_step == "untestable_raw_L0"
    assert rep_d.L0_faithful_status == "ok"
    assert np.isfinite(rep_d.apriori_pwr_mid)


def test_l3b_modes_mixed_orientations_zero_cols_and_validation():
    """Verify l3b_mode={'both','p2_literal','a_only'} across both mixed orientations
    (bin x cont and cont x bin), zero eligible L3b columns (NaN, not silently carrying L4),
    and explicit ValueError on invalid l3b_mode."""
    import pytest

    rng = np.random.default_rng(1234)
    n = 240
    lin = np.repeat(np.arange(4), 60)
    bin_v = np.zeros(n)
    for g in range(4):
        bin_v[g * 60 : g * 60 + 20] = 1.0
    cont_v = rng.normal(size=n)
    y = 0.5 * bin_v + 0.3 * cont_v + 0.8 * bin_v * cont_v + rng.normal(size=n)

    # 1) Mixed orientation A=binary, B=continuous: all three modes add A*lineage identically
    r_ab_both = run_ablation_ladder(y, bin_v, cont_v, True, False, lin, B_perm=49, seed=1, l3b_mode="both")
    r_ab_p2 = run_ablation_ladder(y, bin_v, cont_v, True, False, lin, B_perm=49, seed=1, l3b_mode="p2_literal")
    r_ab_a = run_ablation_ladder(y, bin_v, cont_v, True, False, lin, B_perm=49, seed=1, l3b_mode="a_only")
    assert r_ab_both.L3b_n_cols > 0
    assert r_ab_both.L3b_n_cols == r_ab_p2.L3b_n_cols == r_ab_a.L3b_n_cols
    assert abs(r_ab_both.L3b_p_hc4 - r_ab_p2.L3b_p_hc4) < 1e-12
    assert abs(r_ab_both.L3b_p_hc4 - r_ab_a.L3b_p_hc4) < 1e-12

    # 2) Reversed mixed orientation A=continuous, B=binary (e.g. C25 CTRPv2 expr:EGFR x hot:KRAS):
    #    both and p2_literal add B*lineage, whereas a_only intentionally adds 0 columns (NaN).
    r_ba_both = run_ablation_ladder(y, cont_v, bin_v, False, True, lin, B_perm=49, seed=2, l3b_mode="both")
    r_ba_p2 = run_ablation_ladder(y, cont_v, bin_v, False, True, lin, B_perm=49, seed=2, l3b_mode="p2_literal")
    r_ba_a = run_ablation_ladder(y, cont_v, bin_v, False, True, lin, B_perm=49, seed=2, l3b_mode="a_only")
    assert r_ba_both.L3b_n_cols > 0 and r_ba_p2.L3b_n_cols == r_ba_both.L3b_n_cols
    assert abs(r_ba_both.L3b_p_hc4 - r_ba_p2.L3b_p_hc4) < 1e-12
    assert r_ba_a.L3b_n_cols == 0 and np.isnan(r_ba_a.L3b_p_hc4) and r_ba_a.L3b_survived is None

    # 3) Zero eligible A*lineage columns (every lineage has < 5 carriers of A, while B has >= 5):
    #    p2_literal adds 0 cols -> L3b_p_hc4 must remain NaN (never silently carrying L4),
    #    whereas both adds B*lineage cols -> finite L3b_p_hc4.
    A_sparse = np.zeros(n)
    B_dense = np.zeros(n)
    for g in range(4):
        A_sparse[g * 60 : g * 60 + 4] = 1.0  # 4 carriers per lineage (< min_cell=5), total nA=16
        B_dense[g * 60 + 2 : g * 60 + 27] = 1.0  # n11=8, n10=8, n01=92, n00=132 (all 4 cells >= 5)
    y_sp = 0.6 * A_sparse * B_dense + rng.normal(size=n)
    r_zero_p2 = run_ablation_ladder(y_sp, A_sparse, B_dense, True, True, lin, B_perm=49, seed=3, l3b_mode="p2_literal")
    r_zero_both = run_ablation_ladder(y_sp, A_sparse, B_dense, True, True, lin, B_perm=49, seed=3, l3b_mode="both")
    assert r_zero_p2.status == "ok" and r_zero_p2.L3b_n_cols == 0
    assert np.isnan(r_zero_p2.L3b_p_hc4) and r_zero_p2.L3b_survived is None
    assert r_zero_both.L3b_n_cols > 0 and np.isfinite(r_zero_both.L3b_p_hc4)

    # 4) Invalid l3b_mode raises explicit ValueError
    with pytest.raises(ValueError, match="Invalid l3b_mode"):
        run_ablation_ladder(y, bin_v, cont_v, True, False, lin, B_perm=19, seed=4, l3b_mode="invalid_mode")



