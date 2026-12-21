"""Nested ablation audit ladder (Protocol v2) and multi-feature interaction scanner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from .core import (
    center_within,
    collapse_rare_lineages,
    factorize_codes,
    ols_fit,
    orthonormal_basis,
    project_out,
    rank_int,
    rcs_basis,
    screen_threshold_features,
    select_z_neighbor_rcs,
)
from .perm import build_variance_strata, stratified_fl_perm, wild_bootstrap_webb6
from .power import apriori_power_binary, mde_from_cell_counts, min_detectable_r, power_partial_r


@dataclass
class AblationReport:
    status: str
    feasibility_tier: str
    n: int
    n_lineages_raw: int
    n_lineages_collapsed: int
    n00: int | None
    n01: int | None
    n10: int | None
    n11: int | None
    nA: int | None
    nB: int | None
    n00_raw: int | None
    n01_raw: int | None
    n10_raw: int | None
    n11_raw: int | None
    nA_raw: int | None
    nB_raw: int | None
    # Dual baseline L0: naive (all_nonsyn) + faithful (original paper tier)
    L0_t: float
    L0_p: float
    L0_mm_t: float
    L0_mm_p: float
    L0_faithful_status: str
    L0_faithful_t: float
    L0_faithful_p: float
    # Step L1: + lineage fixed effects (evaluated BEFORE driver curation!)
    L1_t: float
    L1_p: float
    L1_faithful_t: float
    L1_faithful_p: float
    # Step L2: + TMB/MSI + Sex/chrY + driver curation (M2 & M3)
    L2_t: float
    L2_p: float
    # Step L3: + flexible nonlinear main effects RCS(4) (M1) + unsupervised Z-neighbor sensitivity
    L3_t: float
    L3_p: float
    L3_znbr3_t_hc4: float
    L3_znbr3_p_hc4: float
    # Step L3b: uniform nuisance interaction check (+ binary_driver x lineage FE across ALL pan claims)
    L3b_n_cols: int
    L3b_beta: float
    L3b_se_hc4: float
    L3b_ci95_lo: float
    L3b_ci95_hi: float
    L3b_t_hc4: float
    L3b_p_hc4: float
    L3b_survived: bool | None
    L3b_max_leverage: float
    L3b_pre_guard_max_lev: float
    L3b_guard_triggered: bool
    L3b_dropped_cols: str
    L3b_rev_p_hc4: float
    L3b_se_inflation: float
    L3b_beta_ratio: float
    L3b_mde_80: float
    # Step L4 (LOCKED PRIMARY TEST: Cribari-Neto HC4) + effect sizes & 95% CI
    L4_beta: float
    L4_se_hc4: float
    L4_ci95_lo: float
    L4_ci95_hi: float
    L4_partial_r: float
    L4_t: float
    L4_t_hc4: float
    L4_p_hc4: float
    # Disaggregated heteroscedastic & outlier & scale sensitivities (separate from primary HC4!)
    L4_t_hc3: float
    L4_p_hc3: float
    L4_t_hc2: float
    L4_nu_bm: float
    L4_p_hc2_bm: float
    L4_p_wb_hc3: float
    L4_p_wb_hc3_one: float
    L4_p_wb_hc4: float
    L4_t_drop3: float
    L4_t_drop3_hc4: float
    L4_p_drop3_hc4: float
    L4_int_t_hc4: float
    L4_int_p_hc4: float
    # Predictive content (within lineage + L2 confounders) & separate composite-rule endpoint
    r2_best_single: float
    r2_additive: float
    rule_endpoint: str
    r2_rule: float
    rule_beta: float
    rule_se_hc4: float
    rule_t_hc4: float
    rule_p_hc4: float
    r2_full: float
    delta_r2_inter: float
    # A priori detectable effect & pre-specified benchmark power (NO post-hoc observed power!)
    mde_unit: str
    mde_80: float
    apriori_pwr_mod: float
    apriori_pwr_mid: float
    apriori_pwr_lg: float
    # Diagnostics & attribution
    var_ratio_mut_wt: float
    max_leverage: float
    max_abs_dfbeta: float
    collapse_step: str
    collapse_step_faithful: str
    survived_L4: bool
    survived_L4_drop3: bool
    flags: str

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _std_if_cont(v: np.ndarray, is_bin: bool) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    if is_bin:
        return (arr > 0).astype(np.float64)
    sd = np.std(arr)
    return (arr - np.mean(arr)) / sd if sd > 1e-12 else arr - np.mean(arr)


def _r2_given_base(
    y: np.ndarray, cols: list[np.ndarray], Q_base: np.ndarray, codes: np.ndarray | None
) -> float:
    yr = project_out(y, Q_base, codes)
    syy = float(yr @ yr)
    if syy <= 1e-18:
        return 0.0
    Q_aug = orthonormal_basis([Q_base] + cols, codes) if Q_base.shape[1] > 0 else orthonormal_basis(cols, codes)
    er = project_out(y, Q_aug, codes)
    return float(max(0.0, 1.0 - float(er @ er) / syy))


def _cell_counts(a: np.ndarray, a_bin: bool, b: np.ndarray, b_bin: bool):
    if a_bin and b_bin:
        c00 = int(np.sum((a == 0) & (b == 0)))
        c01 = int(np.sum((a == 0) & (b > 0)))
        c10 = int(np.sum((a > 0) & (b == 0)))
        c11 = int(np.sum((a > 0) & (b > 0)))
        return c00, c01, c10, c11, int(np.sum(a > 0)), int(np.sum(b > 0))
    nA = int(np.sum(a > 0)) if a_bin else None
    nB = int(np.sum(b > 0)) if b_bin else None
    return None, None, None, None, nA, nB


def _check_testable(a: np.ndarray, a_bin: bool, b: np.ndarray, b_bin: bool, min_cell: int) -> bool:
    c00, c01, c10, c11, nA, nB = _cell_counts(a, a_bin, b, b_bin)
    if a_bin and b_bin:
        return min(c00, c01, c10, c11) >= min_cell
    if a_bin and (nA < 2 * min_cell or (len(a) - nA) < 2 * min_cell):
        return False
    if b_bin and (nB < 2 * min_cell or (len(b) - nB) < 2 * min_cell):
        return False
    return True


def _empty_report(
    status: str,
    tier: str,
    n: int,
    n_lin_raw: int,
    n_lin_col: int,
    c00: int | None,
    c01: int | None,
    c10: int | None,
    c11: int | None,
    nA: int | None,
    nB: int | None,
    collapse: str,
    collapse_faith: str,
    *,
    c00_raw: int | None = None,
    c01_raw: int | None = None,
    c10_raw: int | None = None,
    c11_raw: int | None = None,
    nA_raw: int | None = None,
    nB_raw: int | None = None,
    **overrides: Any,
) -> AblationReport:
    nan = float("nan")
    kw: dict[str, Any] = dict(
        status=status,
        feasibility_tier=tier,
        n=n,
        n_lineages_raw=n_lin_raw,
        n_lineages_collapsed=n_lin_col,
        n00=c00, n01=c01, n10=c10, n11=c11, nA=nA, nB=nB,
        n00_raw=c00_raw, n01_raw=c01_raw, n10_raw=c10_raw, n11_raw=c11_raw,
        nA_raw=nA_raw, nB_raw=nB_raw,
        L0_t=nan, L0_p=nan, L0_mm_t=nan, L0_mm_p=nan,
        L0_faithful_status="untestable_sparse", L0_faithful_t=nan, L0_faithful_p=nan,
        L1_t=nan, L1_p=nan, L1_faithful_t=nan, L1_faithful_p=nan,
        L2_t=nan, L2_p=nan,
        L3_t=nan, L3_p=nan, L3_znbr3_t_hc4=nan, L3_znbr3_p_hc4=nan,
        L3b_n_cols=0, L3b_beta=nan, L3b_se_hc4=nan, L3b_ci95_lo=nan, L3b_ci95_hi=nan,
        L3b_t_hc4=nan, L3b_p_hc4=nan, L3b_survived=None, L3b_max_leverage=nan,
        L3b_pre_guard_max_lev=nan, L3b_guard_triggered=False, L3b_dropped_cols="",
        L3b_rev_p_hc4=nan,
        L3b_se_inflation=nan, L3b_beta_ratio=nan, L3b_mde_80=nan,
        L4_beta=nan, L4_se_hc4=nan, L4_ci95_lo=nan, L4_ci95_hi=nan, L4_partial_r=nan,
        L4_t=nan, L4_t_hc4=nan, L4_p_hc4=nan,
        L4_t_hc3=nan, L4_p_hc3=nan, L4_t_hc2=nan, L4_nu_bm=nan, L4_p_hc2_bm=nan,
        L4_p_wb_hc3=nan, L4_p_wb_hc3_one=nan, L4_p_wb_hc4=nan,
        L4_t_drop3=nan, L4_t_drop3_hc4=nan, L4_p_drop3_hc4=nan,
        L4_int_t_hc4=nan, L4_int_p_hc4=nan,
        r2_best_single=nan, r2_additive=nan,
        rule_endpoint="not_evaluated", r2_rule=nan,
        rule_beta=nan, rule_se_hc4=nan, rule_t_hc4=nan, rule_p_hc4=nan,
        r2_full=nan, delta_r2_inter=nan,
        mde_unit="delta_sd" if (c11 is not None) else "partial_r",
        mde_80=nan, apriori_pwr_mod=nan, apriori_pwr_mid=nan, apriori_pwr_lg=nan,
        var_ratio_mut_wt=nan, max_leverage=nan, max_abs_dfbeta=nan,
        collapse_step=collapse, collapse_step_faithful=collapse_faith,
        survived_L4=False, survived_L4_drop3=False, flags="",
    )
    kw.update(overrides)
    return AblationReport(**kw)


def _eval_single_and_add_r2(
    y_arr: np.ndarray,
    Ad: np.ndarray,
    Bd: np.ndarray,
    a_bin: bool,
    b_bin: bool,
    Q_base: np.ndarray,
    codes: np.ndarray | None,
) -> tuple[float, float]:
    """Compute partial R^2 of best single feature and additive (A + B) model given Q_base,
    independent of whether the second-order product A * B passes the residual interaction gate."""
    nan = float("nan")
    has_a = float(np.std(Ad)) > 1e-12
    has_b = float(np.std(Bd)) > 1e-12
    if not (has_a or has_b):
        return nan, nan
    mA = ([Ad] if a_bin else [rcs_basis(Ad, n_knots=4)]) if has_a else []
    mB = ([Bd] if b_bin else [rcs_basis(Bd, n_knots=4)]) if has_b else []
    r2_a = _r2_given_base(y_arr, mA, Q_base, codes) if mA else 0.0
    r2_b = _r2_given_base(y_arr, mB, Q_base, codes) if mB else 0.0
    r2_best = max(r2_a, r2_b)
    r2_add = _r2_given_base(y_arr, mA + mB, Q_base, codes)
    return r2_best, r2_add


def _eval_rule_endpoint(
    y_arr: np.ndarray,
    A_raw_arr: np.ndarray,
    B_raw_arr: np.ndarray,
    Ad: np.ndarray,
    Bd: np.ndarray,
    inter_d: np.ndarray,
    a_bin: bool,
    b_bin: bool,
    logic: str,
    Q_base: np.ndarray,
    codes: np.ndarray | None,
    min_cell: int,
) -> tuple[str, float, float, float, float, float]:
    """Evaluate direct composite-rule association separately from residual interaction.

    Regression model fitted: y ~ lineage + background_confounders (Q_base) + rule_vec (HC4).
    Crucially, Q_base excludes A/B main effects and RCS (because A - B is linearly dependent
    on linear A, B and max(A, B) = A + B - AB would reduce to testing -AB). Thus rule_p_hc4
    and r2_rule quantify confounder-adjusted composite-rule association and in-sample partial
    R^2, distinct from both incremental predictive gain and residual A*B interaction (L4).

    - Binary OR: rule_vec = max(Ad, Bd) (evaluated whenever union has >= min_cell in both classes,
      even when A and B are mutually exclusive with n11 < min_cell).
    - Continuous ratio (log2 expression scale): rule_vec = A_raw - B_raw (= log2((TPM_A+1)/(TPM_B+1))).
    - Continuous/mixed OR: explicitly marked 'not_evaluated' (never proxied by a product).
    - Other (AND / product / mut_x_lineage): 'interaction_term' (residual product inter_d).
    """
    nan = float("nan")
    logic_up = logic.upper()
    if logic_up == "OR":
        if a_bin and b_bin:
            rule_vec = np.maximum(Ad, Bd)
            n_pos = int(np.sum(rule_vec > 0))
            if n_pos >= min_cell and (len(rule_vec) - n_pos) >= min_cell:
                r2_r = _r2_given_base(y_arr, [rule_vec], Q_base, codes)
                fr = ols_fit(y_arr, rule_vec, Q_base, codes, compute_drop=False, compute_bm=False)
                return "binary_or", r2_r, fr.beta, fr.se_hc4, fr.t_hc4, fr.p_hc4
            return "binary_or_sparse", nan, nan, nan, nan, nan
        return "not_evaluated", nan, nan, nan, nan, nan
    if logic_up == "RATIO" and (not a_bin) and (not b_bin):
        rule_vec = A_raw_arr - B_raw_arr
        if float(np.std(rule_vec)) > 1e-12:
            r2_r = _r2_given_base(y_arr, [rule_vec], Q_base, codes)
            fr = ols_fit(y_arr, rule_vec, Q_base, codes, compute_drop=False, compute_bm=False)
            return "log_ratio", r2_r, fr.beta, fr.se_hc4, fr.t_hc4, fr.p_hc4
        return "log_ratio_degenerate", nan, nan, nan, nan, nan
    if float(np.std(inter_d)) > 1e-12:
        r2_r = _r2_given_base(y_arr, [inter_d], Q_base, codes)
        fr = ols_fit(y_arr, inter_d, Q_base, codes, compute_drop=False, compute_bm=False)
        return "interaction_term", r2_r, fr.beta, fr.se_hc4, fr.t_hc4, fr.p_hc4
    return "interaction_term", nan, nan, nan, nan, nan


def run_ablation_ladder(
    y: np.ndarray,
    A_raw: np.ndarray,
    B_raw: np.ndarray,
    a_bin: bool,
    b_bin: bool,
    lineage: np.ndarray | None = None,
    A_driver: np.ndarray | None = None,
    B_driver: np.ndarray | None = None,
    tmb: np.ndarray | None = None,
    msi: np.ndarray | None = None,
    sex: np.ndarray | None = None,
    extra_covs: list[np.ndarray] | None = None,
    Z_expr: np.ndarray | None = None,
    logic: str = "AND",
    faithful_tier: str = "driver",
    expected_sign: int = 0,
    is_sex_chr: bool = False,
    min_cell: int = 5,
    low_n11_threshold: int = 12,
    min_lineage_n: int = 5,
    B_perm: int = 9999,
    seed: int = 0,
    alpha: float = 0.05,
    l3b_mode: str = "both",
) -> AblationReport:
    """Run the Protocol v2 nested ablation ladder (L0 -> L1 -> L2 -> L3 -> L3b -> L4).

    Primary test (locked Protocol v2): Cribari-Neto HC4 (p_hc4 <= alpha in expected direction).
    Sensitivities reported separately: Restricted Wild Bootstrap (Webb 6-point), HC2-BM,
    HC3, leave-top-3-DFBETA-out HC4, rank-INT HC4, uniform L3b (driver x lineage), and
    unsupervised (y-free) top-3 Z-neighbor RCS.

    l3b_mode : {'both', 'p2_literal', 'a_only'}
        - ``'both'`` (default, implemented audit rule): appends ``A * lineage`` when
          ``a_bin`` is True AND ``B * lineage`` when ``b_bin`` is True.
        - ``'p2_literal'`` (literal Protocol v2 line 55): appends ``A * lineage`` when
          ``a_bin`` is True, and appends ``B * lineage`` only when ``a_bin`` is False
          and ``b_bin`` is True (supporting both mixed-pair orientations).
        - ``'a_only'``: appends ``A * lineage`` only when ``a_bin`` is True (omits
          ``B * lineage`` even when ``a_bin`` is False and ``b_bin`` is True).
    """
    if l3b_mode not in ("both", "p2_literal", "a_only"):
        raise ValueError(
            f"Invalid l3b_mode={l3b_mode!r}; expected one of 'both', 'p2_literal', 'a_only'."
        )
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    n = y_arr.shape[0]
    A_raw_arr = np.asarray(A_raw, dtype=np.float64).ravel()
    B_raw_arr = np.asarray(B_raw, dtype=np.float64).ravel()
    A0 = _std_if_cont(A_raw_arr, a_bin)
    B0 = _std_if_cont(B_raw_arr, b_bin)
    Ad = _std_if_cont(A_raw_arr if A_driver is None else A_driver, a_bin)
    Bd = _std_if_cont(B_raw_arr if B_driver is None else B_driver, b_bin)

    # Collapse rare lineages (< min_lineage_n) to eliminate singleton leverage h_i = 1.0
    lin_labels: np.ndarray | None = None
    if lineage is None:
        codes = None
        n_lin_raw = 1
        n_lin_col = 1
    else:
        col_lin, n_lin_raw, n_lin_col = collapse_rare_lineages(lineage, min_n=min_lineage_n)
        if n_lin_col < 2:
            codes = None
        else:
            codes, lin_labels = factorize_codes(col_lin)

    # Build L2 confounder columns early so composite-rule endpoints (e.g. mutually exclusive binary OR)
    # can be evaluated cleanly even when the second-order interaction cell n11 < min_cell.
    conf_cols: list[np.ndarray] = []
    min_ind = max(int(min_lineage_n), 2)
    if tmb is not None:
        tmb_arr = np.asarray(tmb, dtype=np.float64)
        miss_tmb = (~np.isfinite(tmb_arr)).astype(np.float64)
        med = float(np.nanmedian(tmb_arr)) if np.any(np.isfinite(tmb_arr)) else 0.0
        tmb_imp = np.where(np.isfinite(tmb_arr), tmb_arr, med)
        conf_cols.append(np.log1p(np.maximum(tmb_imp, 0.0)))
        if min_ind <= miss_tmb.sum() <= n - min_ind:
            conf_cols.append(miss_tmb)
    if msi is not None:
        msi_arr = np.asarray(msi, dtype=np.float64)
        miss_msi = (~np.isfinite(msi_arr)).astype(np.float64)
        med = float(np.nanmedian(msi_arr)) if np.any(np.isfinite(msi_arr)) else 0.0
        msi_imp = np.where(np.isfinite(msi_arr), msi_arr, med)
        conf_cols.append(np.log1p(np.maximum(msi_imp, 0.0)))
        msi_hi = (msi_imp > 20.0).astype(np.float64)
        if min_ind <= msi_hi.sum() <= n - min_ind:
            conf_cols.append(msi_hi)
        if min_ind <= miss_msi.sum() <= n - min_ind:
            conf_cols.append(miss_msi)
    if sex is not None:
        sex_col, _, n_sex_col = collapse_rare_lineages(sex, min_n=min_ind)
        if n_sex_col >= 2:
            s_codes, _ = factorize_codes(sex_col)
            for k in range(1, int(s_codes.max()) + 1):
                conf_cols.append((s_codes == k).astype(np.float64))
    if extra_covs:
        conf_cols.extend(extra_covs)
    Q_base = orthonormal_basis(conf_cols, codes)

    c00_r, c01_r, c10_r, c11_r, nA_r, nB_r = _cell_counts(A0, a_bin, B0, b_bin)
    c00, c01, c10, c11, nA, nB = _cell_counts(Ad, a_bin, Bd, b_bin)
    raw_kw = dict(c00_raw=c00_r, c01_raw=c01_r, c10_raw=c10_r, c11_raw=c11_r, nA_raw=nA_r, nB_raw=nB_r)
    nan = float("nan")

    def _sig_ok(t_val: float, p_val: float) -> bool:
        if not (np.isfinite(t_val) and np.isfinite(p_val)):
            return False
        if expected_sign in (-1, 1) and np.sign(t_val) != expected_sign:
            return False
        return p_val <= alpha

    # Evaluate raw (all_nonsyn) and curated driver testability INDEPENDENTLY so that
    # rows passing the driver gate (e.g. hot:BRAF 35/10 in Skin) are never dropped solely
    # because all_nonsyn failed the gate (e.g. 36/9).
    raw_testable = (n >= 25) and _check_testable(A0, a_bin, B0, b_bin, min_cell)
    driver_testable = (n >= 25) and _check_testable(Ad, a_bin, Bd, b_bin, min_cell)

    if n < 25 or (not raw_testable and not driver_testable):
        rule_kw: dict[str, Any] = {}
        if n >= 25 and logic.upper() == "OR" and a_bin and b_bin:
            re_ep, r2_r, rb, rse, rt, rp = _eval_rule_endpoint(
                y_arr, A_raw_arr, B_raw_arr, Ad, Bd, Ad * Bd, a_bin, b_bin, logic, Q_base, codes, min_cell
            )
            r2_bs, r2_ad = _eval_single_and_add_r2(y_arr, Ad, Bd, a_bin, b_bin, Q_base, codes)
            rule_kw = dict(
                rule_endpoint=re_ep, r2_rule=r2_r,
                r2_best_single=r2_bs, r2_additive=r2_ad,
                rule_beta=rb, rule_se_hc4=rse, rule_t_hc4=rt, rule_p_hc4=rp,
            )
        return _empty_report(
            status="untestable_sparse", tier="untestable_sparse",
            n=n, n_lin_raw=n_lin_raw, n_lin_col=n_lin_col,
            c00=c00, c01=c01, c10=c10, c11=c11, nA=nA, nB=nB,
            collapse="untestable_sparse", collapse_faith="untestable_sparse",
            **raw_kw, **rule_kw,
        )

    inter0 = A0 * B0
    inter_d = Ad * Bd

    # --- L0 & L1 Naive (all_nonsyn; computed whenever raw_testable) ---
    if raw_testable:
        Q0 = orthonormal_basis([A0, B0], None)
        f0 = ols_fit(y_arr, inter0, Q0, None, compute_drop=False, compute_bm=False)
        if a_bin and b_bin:
            mm_rule = (A0 > 0).astype(np.float64) * (B0 > 0).astype(np.float64)
            f0_mm = ols_fit(y_arr, mm_rule, np.empty((n, 0)), None, compute_drop=False, compute_bm=False)
            l0_mm_t, l0_mm_p = f0_mm.t_ols, f0_mm.p_ols
        else:
            l0_mm_t, l0_mm_p = f0.t_ols, f0.p_ols
        Q1 = orthonormal_basis([A0, B0], codes)
        f1 = ols_fit(y_arr, inter0, Q1, codes, compute_drop=False, compute_bm=False)
        l0_t, l0_p, l1_t, l1_p = f0.t_ols, f0.p_ols, f1.t_ols, f1.p_ols
    else:
        l0_t, l0_p, l0_mm_t, l0_mm_p, l1_t, l1_p = nan, nan, nan, nan, nan, nan

    # --- L0 & L1 Faithful (matching original paper curation tier) ---
    use_drv_faith = faithful_tier == "driver" and (a_bin or b_bin)
    if use_drv_faith:
        if driver_testable:
            Q0f = orthonormal_basis([Ad, Bd], None)
            f0f = ols_fit(y_arr, inter_d, Q0f, None, compute_drop=False, compute_bm=False)
            Q1f = orthonormal_basis([Ad, Bd], codes)
            f1f = ols_fit(y_arr, inter_d, Q1f, codes, compute_drop=False, compute_bm=False)
            l0_faith_status = "ok"
            l0_faith_t, l0_faith_p = f0f.t_ols, f0f.p_ols
            l1_faith_t, l1_faith_p = f1f.t_ols, f1f.p_ols
        else:
            l0_faith_status = "untestable_sparse"
            l0_faith_t, l0_faith_p = nan, nan
            l1_faith_t, l1_faith_p = nan, nan
    else:
        if raw_testable:
            l0_faith_status = "ok"
            l0_faith_t, l0_faith_p = l0_t, l0_p
            l1_faith_t, l1_faith_p = l1_t, l1_p
        else:
            l0_faith_status = "untestable_sparse"
            l0_faith_t, l0_faith_p = nan, nan
            l1_faith_t, l1_faith_p = nan, nan

    # --- L2 Confounders (+ TMB, MSI, Sex, extra_covs + driver curation) ---
    s0 = _sig_ok(l0_t, l0_p) if raw_testable else False
    s1 = _sig_ok(l1_t, l1_p) if raw_testable else False
    s0f = _sig_ok(l0_faith_t, l0_faith_p) if l0_faith_status == "ok" else False
    s1f = _sig_ok(l1_faith_t, l1_faith_p) if l0_faith_status == "ok" else False

    if not driver_testable:
        # Strictly sequential attribution: check L0 and L1 FIRST before assigning L2_driver_depleted!
        if not s0:
            col_naive = "L0_not_sig"
        elif not s1:
            col_naive = "L1_lineage"
        else:
            col_naive = "L2_driver_depleted"

        if l0_faith_status != "ok":
            col_faith = "untestable_sparse"
        elif not s0f:
            col_faith = "L0_not_sig"
        elif not s1f:
            col_faith = "L1_lineage"
        else:
            col_faith = "L2_driver_depleted"

        rule_kw_d: dict[str, Any] = {}
        if logic.upper() == "OR" and a_bin and b_bin:
            re_ep, r2_r, rb, rse, rt, rp = _eval_rule_endpoint(
                y_arr, A_raw_arr, B_raw_arr, Ad, Bd, inter_d, a_bin, b_bin, logic, Q_base, codes, min_cell
            )
            r2_bs, r2_ad = _eval_single_and_add_r2(y_arr, Ad, Bd, a_bin, b_bin, Q_base, codes)
            rule_kw_d = dict(
                rule_endpoint=re_ep, r2_rule=r2_r,
                r2_best_single=r2_bs, r2_additive=r2_ad,
                rule_beta=rb, rule_se_hc4=rse, rule_t_hc4=rt, rule_p_hc4=rp,
            )

        return _empty_report(
            status="driver_depleted", tier="driver_depleted",
            n=n, n_lin_raw=n_lin_raw, n_lin_col=n_lin_col,
            c00=c00, c01=c01, c10=c10, c11=c11, nA=nA, nB=nB,
            collapse=col_naive, collapse_faith=col_faith,
            L0_t=l0_t, L0_p=l0_p, L0_mm_t=l0_mm_t, L0_mm_p=l0_mm_p,
            L0_faithful_status=l0_faith_status, L0_faithful_t=l0_faith_t, L0_faithful_p=l0_faith_p,
            L1_t=l1_t, L1_p=l1_p, L1_faithful_t=l1_faith_t, L1_faithful_p=l1_faith_p,
            flags="M2_driver_depleted" + (";M3_sex_chr" if is_sex_chr else ""),
            **raw_kw, **rule_kw_d,
        )

    Q2 = orthonormal_basis(conf_cols + [Ad, Bd], codes)
    f2 = ols_fit(y_arr, inter_d, Q2, codes, compute_drop=False, compute_bm=False)

    # --- L3: + Flexible nonlinear main effects RCS(4) (3 basis columns per continuous feature) ---
    main_A = [Ad] if a_bin else [rcs_basis(Ad, n_knots=4)]
    main_B = [Bd] if b_bin else [rcs_basis(Bd, n_knots=4)]
    Q3 = orthonormal_basis(conf_cols + main_A + main_B, codes)
    f3 = ols_fit(y_arr, inter_d, Q3, codes, drop_k=3, compute_drop=True, compute_bm=True)

    # Unsupervised (y-free) top-3 Z-neighbor RCS sensitivity for continuous features
    l3_znbr_t, l3_znbr_p = nan, nan
    if Z_expr is not None and (not a_bin or not b_bin):
        targets = []
        if not a_bin:
            targets.append(Ad)
        if not b_bin:
            targets.append(Bd)
        zn_basis = select_z_neighbor_rcs(Z_expr, targets, codes=codes, k_neighbors=3, n_knots=4)
        if zn_basis.shape[1] > 0:
            Q3_zn = orthonormal_basis(conf_cols + main_A + main_B + [zn_basis], codes)
            f3_zn = ols_fit(y_arr, inter_d, Q3_zn, codes, compute_drop=False, compute_bm=False)
            l3_znbr_t, l3_znbr_p = f3_zn.t_hc4, f3_zn.p_hc4

    # --- L3b: Uniform nuisance interaction check (+ binary_driver x lineage FE across ALL pan claims) ---
    # Enforce Protocol v2 >= 5 sparse-indicator rule on BOTH carriers and non-carriers within each lineage
    # so L3b never introduces leverage-1 singletons (h_ii = 1.0).
    l3b_n_cols = 0
    l3b_beta, l3b_se_hc4, l3b_ci_lo, l3b_ci_hi = nan, nan, nan, nan
    l3b_t_hc4, l3b_p_hc4, l3b_max_lev = nan, nan, nan
    l3b_pre_guard_lev = nan
    l3b_guard_triggered = False
    l3b_dropped_cols = ""
    l3b_rev_p_hc4 = nan
    l3b_se_infl, l3b_beta_ratio, l3b_ssx_ratio = nan, nan, nan
    l3b_df = 0
    l3b_surv: bool | None = None
    min_drv_lin = max(int(min_cell), int(min_lineage_n))
    if codes is not None and n_lin_col >= 2 and logic != "mut_x_lineage" and (a_bin or b_bin):
        drv_lin_named: list[tuple[str, np.ndarray]] = []
        for g in range(int(codes.max()) + 1):
            gm = (codes == g).astype(np.float64)
            ng = int(gm.sum())
            g_lbl = str(lin_labels[g]) if (lin_labels is not None and g < len(lin_labels)) else f"lin{g}"
            if a_bin:
                col_ag = Ad * gm
                npos = int(col_ag.sum())
                if npos >= min_drv_lin and (ng - npos) >= min_drv_lin:
                    drv_lin_named.append((f"A*{g_lbl}", col_ag))
            add_b = b_bin and (l3b_mode == "both" or (l3b_mode == "p2_literal" and not a_bin))
            if add_b:
                col_bg = Bd * gm
                npos = int(col_bg.sum())
                if npos >= min_drv_lin and (ng - npos) >= min_drv_lin:
                    drv_lin_named.append((f"B*{g_lbl}", col_bg))
        drv_lin_cols = [c for _, c in drv_lin_named]
        if drv_lin_cols:
            Q3b = orthonormal_basis(conf_cols + main_A + main_B + drv_lin_cols, codes)
            f3b = ols_fit(y_arr, inter_d, Q3b, codes, compute_drop=False, compute_bm=False)
            l3b_pre_guard_lev = f3b.max_leverage
            # Guard against hidden cell-collinearity leverage-1 singletons (e.g. n01=0 inside
            # a lineage leaving 1 external double-mutant when Ad*gm/Bd*gm combines with inter_d).
            if np.isfinite(f3b.max_leverage) and f3b.max_leverage >= 0.99:
                l3b_guard_triggered = True
                kept_cols: list[np.ndarray] = []
                dropped_names: list[str] = []
                for nm, col in drv_lin_named:
                    Q_try = orthonormal_basis(conf_cols + main_A + main_B + kept_cols + [col], codes)
                    f_try = ols_fit(y_arr, inter_d, Q_try, codes, compute_drop=False, compute_bm=False)
                    if np.isfinite(f_try.max_leverage) and f_try.max_leverage < 0.99:
                        kept_cols.append(col)
                    else:
                        dropped_names.append(nm)
                l3b_dropped_cols = ";".join(dropped_names)
                # Order-reversal diagnostic: re-run sequential pruning in reversed column order
                kept_rev: list[np.ndarray] = []
                for _, col in reversed(drv_lin_named):
                    Q_try = orthonormal_basis(conf_cols + main_A + main_B + kept_rev + [col], codes)
                    f_try = ols_fit(y_arr, inter_d, Q_try, codes, compute_drop=False, compute_bm=False)
                    if np.isfinite(f_try.max_leverage) and f_try.max_leverage < 0.99:
                        kept_rev.append(col)
                if kept_rev:
                    Q3b_rev = orthonormal_basis(conf_cols + main_A + main_B + kept_rev, codes)
                    f3b_rev = ols_fit(y_arr, inter_d, Q3b_rev, codes, compute_drop=False, compute_bm=False)
                    l3b_rev_p_hc4 = f3b_rev.p_hc4
                drv_lin_cols = kept_cols
                if drv_lin_cols:
                    Q3b = orthonormal_basis(conf_cols + main_A + main_B + drv_lin_cols, codes)
                    f3b = ols_fit(y_arr, inter_d, Q3b, codes, compute_drop=False, compute_bm=False)
            if drv_lin_cols:
                l3b_n_cols = int(max(0, Q3b.shape[1] - Q3.shape[1]))
                l3b_beta, l3b_se_hc4 = f3b.beta, f3b.se_hc4
                l3b_ci_lo, l3b_ci_hi = f3b.ci95_lo_hc4, f3b.ci95_hi_hc4
                l3b_t_hc4, l3b_p_hc4 = f3b.t_hc4, f3b.p_hc4
                l3b_max_lev = f3b.max_leverage
                l3b_df = f3b.df
                l3b_surv = bool(_sig_ok(f3b.t_hc4, f3b.p_hc4))
                if np.isfinite(f3.se_hc4) and f3.se_hc4 > 1e-18 and np.isfinite(f3b.se_hc4):
                    l3b_se_infl = float(f3b.se_hc4 / f3.se_hc4)
                if np.isfinite(f3.beta) and abs(f3.beta) > 1e-18 and np.isfinite(f3b.beta):
                    l3b_beta_ratio = float(f3b.beta / f3.beta)
                ssx3 = float(f3.xr @ f3.xr)
                ssx3b = float(f3b.xr @ f3b.xr)
                if ssx3 > 1e-18 and ssx3b > 1e-18:
                    l3b_ssx_ratio = float(ssx3 / ssx3b)

    # --- L4 Sensitivities: Restricted Wild Bootstrap (Webb 6-point) & Rank-INT HC4 ---
    wb = wild_bootstrap_webb6(
        y_arr, inter_d, Q3, codes, B=B_perm, seed=seed, expected_sign=expected_sign
    )
    y_int = rank_int(y_arr)
    f_int = ols_fit(y_int, inter_d, Q3, codes, compute_drop=False, compute_bm=False)

    # Residual variance ratio (double-mutant / carrier vs non-carrier) for M4 diagnostic
    var_ratio = nan
    if a_bin or b_bin:
        e_red = f3.yr
        if a_bin and b_bin:
            m_mask = (Ad > 0) & (Bd > 0)
            if m_mask.sum() < 5:
                m_mask = (Ad > 0) | (Bd > 0)
        else:
            m_mask = (Ad > 0) if a_bin else (Bd > 0)
        if m_mask.sum() >= 3 and (~m_mask).sum() >= 3:
            v_wt = float(np.var(e_red[~m_mask], ddof=1))
            v_mut = float(np.var(e_red[m_mask], ddof=1))
            if v_wt > 1e-18:
                var_ratio = v_mut / v_wt

    # Predictive rule gain vs best single feature and additive model (separate composite-rule endpoint)
    r2_a = _r2_given_base(y_arr, main_A, Q_base, codes)
    r2_b = _r2_given_base(y_arr, main_B, Q_base, codes)
    r2_best_single = max(r2_a, r2_b)
    r2_add = _r2_given_base(y_arr, main_A + main_B, Q_base, codes)
    r2_full = _r2_given_base(y_arr, main_A + main_B + [inter_d], Q_base, codes)
    rule_ep, r2_rule, rule_beta, rule_se_hc4, rule_t_hc4, rule_p_hc4 = _eval_rule_endpoint(
        y_arr, A_raw_arr, B_raw_arr, Ad, Bd, inter_d, a_bin, b_bin, logic, Q_base, codes, min_cell
    )
    delta_r2_inter = max(0.0, r2_full - r2_add)

    # A priori detectable effect (MDE at 80% power) & pre-specified benchmark power (NO post-hoc power!)
    if a_bin and b_bin and c00 is not None and c11 is not None:
        mde_unit = "delta_sd"
        hr_eff = max(float(var_ratio), 1.0) if np.isfinite(var_ratio) else 1.0
        mde_80 = mde_from_cell_counts(c00, c01, c10, c11, alpha=alpha, df=f3.df, het_ratio=hr_eff)
        ap_mod = apriori_power_binary(c00, c01, c10, c11, delta_sd=0.5, alpha=alpha, df=f3.df, het_ratio=hr_eff)
        ap_mid = apriori_power_binary(c00, c01, c10, c11, delta_sd=0.75, alpha=alpha, df=f3.df, het_ratio=hr_eff)
        ap_lg = apriori_power_binary(c00, c01, c10, c11, delta_sd=1.0, alpha=alpha, df=f3.df, het_ratio=hr_eff)
        l3b_mde_80 = float(mde_80 * np.sqrt(max(l3b_ssx_ratio, 1.0))) if np.isfinite(l3b_ssx_ratio) else nan
    else:
        mde_unit = "partial_r"
        df_lost = max(n - f3.df, 1)
        mde_80 = min_detectable_r(n, alpha=alpha, target_power=0.80, df_lost=df_lost)
        ap_mod = power_partial_r(n, r=0.10, alpha=alpha, df_lost=df_lost)
        ap_mid = power_partial_r(n, r=0.15, alpha=alpha, df_lost=df_lost)
        ap_lg = power_partial_r(n, r=0.20, alpha=alpha, df_lost=df_lost)
        l3b_mde_80 = (
            min_detectable_r(n, alpha=alpha, target_power=0.80, df_lost=max(n - l3b_df, 1))
            if l3b_n_cols > 0 and l3b_df > 1
            else nan
        )

    # Feasibility tier
    if a_bin and b_bin and c11 is not None and c11 < low_n11_threshold:
        tier = "low_n11_hc4_only"
    else:
        tier = "full_powered"

    # Locked Protocol v2 survival & disaggregated attribution
    s2 = _sig_ok(f2.t_ols, f2.p_ols)
    s3 = _sig_ok(f3.t_ols, f3.p_ols)
    s4 = bool(_sig_ok(f3.t_hc4, f3.p_hc4))
    s4_drop3 = bool(s4 and _sig_ok(f3.t_drop3_hc4, f3.p_drop3_hc4))

    def _assign_collapse(b0: bool, b1: bool) -> str:
        if not b0:
            return "SURVIVED_AFTER_L0_MISS" if s4 else "L0_not_sig"
        if not b1:
            return "L1_lineage"
        if not s2:
            return "L2_confounders_driver"
        if not s3:
            return "L3_nonlinear_mains"
        if not s4:
            return "L4_het_hc4"
        return "SURVIVED"

    collapse_naive = (
        _assign_collapse(s0, s1)
        if raw_testable
        else ("SURVIVED_AFTER_L0_MISS" if s4 else "untestable_raw_L0")
    )
    collapse_faith = (
        _assign_collapse(s0f, s1f)
        if l0_faith_status == "ok"
        else ("SURVIVED_AFTER_L0_MISS" if s4 else "untestable_sparse")
    )

    flags = []
    if tier == "low_n11_hc4_only":
        flags.append(f"low_n11_{c11}")
    if is_sex_chr:
        flags.append("M3_sex_chr")
    if np.isfinite(f2.t_ols) and np.isfinite(f3.t_ols) and abs(f2.t_ols) > 1.5 and abs(f3.t_ols) < 0.7 * abs(f2.t_ols):
        flags.append("M1_nonlinear_drop")
    if np.isfinite(l1_t) and np.isfinite(f2.t_ols) and abs(l1_t) > 1.5 and abs(f2.t_ols) < 0.7 * abs(l1_t):
        flags.append("M2_confounder_drop")
    if np.isfinite(var_ratio) and var_ratio >= 1.5:
        flags.append(f"M4_het_ratio_{var_ratio:.2f}")
    if s4 and not s4_drop3:
        flags.append("outlier_fragile_drop3")
    if s4 and not _sig_ok(wb.t_hc3, wb.p_wb_hc3):
        flags.append("wb_discordant")
    if s4 and not _sig_ok(f3.t_hc2, f3.p_hc2_bm):
        flags.append("hc2bm_discordant")
    if s4 and (l3b_surv is False):
        flags.append("L3b_p_gt_05")
    if s4 != _sig_ok(f_int.t_hc4, f_int.p_hc4):
        flags.append("scale_dependent")

    return AblationReport(
        status="ok",
        feasibility_tier=tier,
        n=n,
        n_lineages_raw=n_lin_raw,
        n_lineages_collapsed=n_lin_col,
        n00=c00, n01=c01, n10=c10, n11=c11, nA=nA, nB=nB,
        n00_raw=c00_r, n01_raw=c01_r, n10_raw=c10_r, n11_raw=c11_r, nA_raw=nA_r, nB_raw=nB_r,
        L0_t=l0_t, L0_p=l0_p, L0_mm_t=l0_mm_t, L0_mm_p=l0_mm_p,
        L0_faithful_status=l0_faith_status, L0_faithful_t=l0_faith_t, L0_faithful_p=l0_faith_p,
        L1_t=l1_t, L1_p=l1_p, L1_faithful_t=l1_faith_t, L1_faithful_p=l1_faith_p,
        L2_t=f2.t_ols, L2_p=f2.p_ols,
        L3_t=f3.t_ols, L3_p=f3.p_ols, L3_znbr3_t_hc4=l3_znbr_t, L3_znbr3_p_hc4=l3_znbr_p,
        L3b_n_cols=l3b_n_cols, L3b_beta=l3b_beta, L3b_se_hc4=l3b_se_hc4,
        L3b_ci95_lo=l3b_ci_lo, L3b_ci95_hi=l3b_ci_hi,
        L3b_t_hc4=l3b_t_hc4, L3b_p_hc4=l3b_p_hc4, L3b_survived=l3b_surv,
        L3b_max_leverage=l3b_max_lev,
        L3b_pre_guard_max_lev=l3b_pre_guard_lev,
        L3b_guard_triggered=l3b_guard_triggered,
        L3b_dropped_cols=l3b_dropped_cols,
        L3b_rev_p_hc4=l3b_rev_p_hc4,
        L3b_se_inflation=l3b_se_infl,
        L3b_beta_ratio=l3b_beta_ratio, L3b_mde_80=l3b_mde_80,
        L4_beta=f3.beta, L4_se_hc4=f3.se_hc4, L4_ci95_lo=f3.ci95_lo_hc4, L4_ci95_hi=f3.ci95_hi_hc4,
        L4_partial_r=f3.partial_r,
        L4_t=f3.t_ols, L4_t_hc4=f3.t_hc4, L4_p_hc4=f3.p_hc4,
        L4_t_hc3=f3.t_hc3, L4_p_hc3=f3.p_hc3,
        L4_t_hc2=f3.t_hc2, L4_nu_bm=f3.nu_bm, L4_p_hc2_bm=f3.p_hc2_bm,
        L4_p_wb_hc3=wb.p_wb_hc3, L4_p_wb_hc3_one=wb.p_wb_hc3_one_sided, L4_p_wb_hc4=wb.p_wb_hc4,
        L4_t_drop3=f3.t_drop3, L4_t_drop3_hc4=f3.t_drop3_hc4, L4_p_drop3_hc4=f3.p_drop3_hc4,
        L4_int_t_hc4=f_int.t_hc4, L4_int_p_hc4=f_int.p_hc4,
        r2_best_single=r2_best_single, r2_additive=r2_add,
        rule_endpoint=rule_ep, r2_rule=r2_rule,
        rule_beta=rule_beta, rule_se_hc4=rule_se_hc4, rule_t_hc4=rule_t_hc4, rule_p_hc4=rule_p_hc4,
        r2_full=r2_full, delta_r2_inter=delta_r2_inter,
        mde_unit=mde_unit, mde_80=mde_80, apriori_pwr_mod=ap_mod, apriori_pwr_mid=ap_mid, apriori_pwr_lg=ap_lg,
        var_ratio_mut_wt=var_ratio, max_leverage=f3.max_leverage, max_abs_dfbeta=f3.max_abs_dfbeta,
        collapse_step=collapse_naive, collapse_step_faithful=collapse_faith,
        survived_L4=s4, survived_L4_drop3=s4_drop3, flags=";".join(flags),
    )


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def scan_pairs_with_pruning(
    y: np.ndarray,
    X: np.ndarray,
    lineage: np.ndarray,
    *,
    fdr_q: float = 0.10,
    screen_mode: str = "znbr",
    inference: str = "hc4",
    k_neighbors: int = 3,
    top_h: int = 4,
    n_knots: int = 4,
    min_lineage_n: int = 5,
    B_screen: int = 499,
    B_refine: int = 9999,
    B_max: int | None = None,
    max_cond_steps: int = 8,
    seed: int = 0,
) -> dict:
    """Multi-feature pairwise interaction scan with M1+M4 safeguards and empirical conditional pruning.

    Parameters
    ----------
    screen_mode : {'znbr', 'rcs', 'threshold'}
        - ``'znbr'`` (default, y-free): for each pair (i, j), adds RCS(n_knots) of up to
          ``k_neighbors`` top Z-correlation neighbors of i and j (strictly independent of y,
          zero post-selection inference leakage).
        - ``'rcs'`` (y-free): pure per-feature RCS(n_knots) main-effect adjustment.
        - ``'threshold'`` (legacy): screens ``top_h`` threshold/hinge features on y (note: y-dependent).
    inference : {'hc4', 'wb', 'fl'}
        - ``'hc4'`` (default): exact Cribari-Neto HC4 analytical p-values (fast;
          empirically evaluated across tested synthetic and real-design null regimes).
        - ``'wb'``: adaptive Restricted Wild Bootstrap (Webb 6-point, HC3-studentized) on BH-viable candidates.
        - ``'fl'``: adaptive variance-group stratified studentized Freedman-Lane permutation.

    Note on conditional pruning:
        Greedy sequential conditioning on accepted interaction products is an empirical
        co-expression cluster-pruning heuristic rather than a formal post-selection
        conditional FDR guarantee: in correlated DepMap expression panels, observed
        exact-pair FDR is 0.210 in the Part C p=30 benchmark, 0.210/0.197/0.258 across
        multi-interaction K=1/2/3 at fixed p=30 (Table S2A), and 0.120/0.145/0.103/0.097
        across p=30/50/100/200 at fixed K=2 (Table S2B).
    """
    y_arr = np.asarray(y, dtype=np.float64)
    X_arr = np.asarray(X, dtype=np.float64)
    col_lin, _, n_lin_col = collapse_rare_lineages(lineage, min_n=min_lineage_n)
    codes = None if n_lin_col < 2 else factorize_codes(col_lin)[0]
    n, p = X_arr.shape
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    m = len(pairs)
    g_cnt = 1 if codes is None else int(codes.max()) + 1
    inv_ng = np.full(n, 1.0 / n) if codes is None else (1.0 / np.bincount(codes)[codes])

    rcs_list = [rcs_basis(X_arr[:, k], n_knots=n_knots) for k in range(p)]

    # Pre-compute unsupervised Z-neighbor indices per feature (strictly y-free!)
    nbr_idx: list[list[int]] = [[] for _ in range(p)]
    if screen_mode == "znbr" and k_neighbors > 0 and p > 2:
        Xc = center_within(X_arr, codes)
        xn = np.linalg.norm(Xc, axis=0)
        valid = xn > 1e-10
        Xu = np.zeros_like(Xc)
        Xu[:, valid] = Xc[:, valid] / xn[valid]
        R_abs = np.abs(Xu.T @ Xu)
        np.fill_diagonal(R_abs, -1.0)
        R_abs[R_abs >= 0.995] = -1.0
        for k in range(p):
            order = np.argsort(-R_abs[k])
            nbr_idx[k] = [int(idx) for idx in order[:k_neighbors] if R_abs[k, idx] > 0.0]

    thr_feats = np.empty((n, 0), dtype=np.float64)
    if screen_mode == "threshold" and top_h > 0:
        Q_empty = orthonormal_basis([], codes)
        thr_feats = screen_threshold_features(X_arr, y_arr, Q_empty, codes, top_h=top_h)

    Q_thr = orthonormal_basis([thr_feats] if thr_feats.shape[1] > 0 else [], codes)
    r_thr = Q_thr.shape[1]
    h_base = inv_ng + (np.sum(Q_thr * Q_thr, axis=1) if r_thr > 0 else 0.0)

    def _proj_thr(v: np.ndarray) -> np.ndarray:
        vc = center_within(v, codes)
        if r_thr > 0:
            vc = vc - Q_thr @ (Q_thr.T @ vc)
        return vc

    y_t = _proj_thr(y_arr)
    R_t = [_proj_thr(rcs_list[k]) for k in range(p)]

    def _pair_blocks(i: int, j: int, extra: list[np.ndarray] | None = None) -> list[np.ndarray]:
        feat_set = [i, j]
        if screen_mode == "znbr":
            seen = {i, j}
            for nb in nbr_idx[i] + nbr_idx[j]:
                if nb not in seen:
                    seen.add(nb)
                    feat_set.append(nb)
        blocks = [rcs_list[k] for k in feat_set]
        if thr_feats.shape[1] > 0:
            blocks.append(thr_feats)
        if extra:
            blocks.extend(extra)
        return blocks

    # Fast exact Stage-1 HC4 screen across all m pairs
    p_stage1 = np.ones(m, dtype=np.float64)
    idx = 0
    for i in range(p):
        if i + 1 >= p:
            break
        P_batch = _proj_thr(X_arr[:, i : i + 1] * X_arr[:, i + 1 :])
        for off, j in enumerate(range(i + 1, p)):
            if screen_mode == "znbr":
                feat_cols = [i, j]
                seen = {i, j}
                for nb in nbr_idx[i] + nbr_idx[j]:
                    if nb not in seen:
                        seen.add(nb)
                        feat_cols.append(nb)
                M_ij = np.column_stack([R_t[k] for k in feat_cols])
            else:
                M_ij = np.column_stack([R_t[i], R_t[j]])

            cn = np.linalg.norm(M_ij, axis=0)
            if np.any(cn <= 1e-10):
                Q_full = orthonormal_basis(_pair_blocks(i, j), codes)
                p_stage1[idx] = ols_fit(
                    y_arr, X_arr[:, i] * X_arr[:, j], Q_full, codes, compute_drop=False, compute_bm=False
                ).p_hc4
                idx += 1
                continue

            Q_ij, R_ij = np.linalg.qr(M_ij / cn, mode="reduced")
            diag = np.abs(np.diag(R_ij))
            tol = 1e-10 * (float(diag.max()) if diag.size else 1.0)
            if not np.all(diag > tol):
                Q_full = orthonormal_basis(_pair_blocks(i, j), codes)
                p_stage1[idx] = ols_fit(
                    y_arr, X_arr[:, i] * X_arr[:, j], Q_full, codes, compute_drop=False, compute_bm=False
                ).p_hc4
                idx += 1
                continue

            p_eff = g_cnt + r_thr + Q_ij.shape[1] + 1
            df = n - p_eff
            if df <= 1:
                idx += 1
                continue
            yr = y_t - Q_ij @ (Q_ij.T @ y_t)
            pt = P_batch[:, off]
            xr = pt - Q_ij @ (Q_ij.T @ pt)
            sxx = float(xr @ xr)
            if sxx <= 1e-18:
                idx += 1
                continue
            beta = float(xr @ yr) / sxx
            e = yr - beta * xr
            h = np.clip(h_base + np.sum(Q_ij * Q_ij, axis=1) + (xr * xr) / sxx, 0.0, 1.0 - 1e-8)
            one_m_h = np.clip(1.0 - h, 1e-6, None)
            delta_hc4 = np.minimum(4.0, (n * h) / max(float(p_eff), 1.0))
            w = (e * e) / (one_m_h ** delta_hc4)
            se_hc4 = float(np.sqrt(max(float((xr * xr) @ w), 1e-30))) / sxx
            t_hc4 = beta / se_hc4
            p_stage1[idx] = float(2.0 * stats.t.sf(abs(t_hc4), df))
            idx += 1

    # Stage 2 resampling (only if inference in ('wb', 'fl'))
    p_marg = p_stage1.copy()
    b_needed = int(np.ceil(2.0 * m / max(fdr_q, 1e-4))) - 1
    b_auto = min(249_999, max(B_refine, b_needed)) if B_max is None else B_max

    def _pair_pval(prod: np.ndarray, xi: np.ndarray, Q: np.ndarray, base_seed: int, require_bh: bool = False) -> float:
        if inference == "hc4":
            return float(ols_fit(y_arr, prod, Q, codes, compute_drop=False, compute_bm=False).p_hc4)
        if inference == "wb":
            wb = wild_bootstrap_webb6(
                y_arr, prod, Q, codes, B=B_screen, seed=base_seed,
                chunk=min(250, B_screen), early_stop_hits=15,
            )
            s2_gate = 0.01 if m <= 500 else max(0.004, min(0.008, 25.0 * fdr_q / m))
            if wb.p_wb_hc3 <= s2_gate and B_refine > B_screen:
                wb = wild_bootstrap_webb6(
                    y_arr, prod, Q, codes, B=B_refine, seed=base_seed + 5000,
                    chunk=1000, early_stop_hits=20,
                )
            s3_gate = 0.002 if require_bh else max(0.0005, min(0.001, 10.0 * fdr_q / m))
            if b_auto > B_refine and wb.p_wb_hc3 <= s3_gate:
                wb = wild_bootstrap_webb6(
                    y_arr, prod, Q, codes, B=b_auto, seed=base_seed + 15000,
                    chunk=2000, early_stop_hits=20,
                )
            return float(wb.p_wb_hc3)
        # Legacy stratified FL
        hi_i = (xi >= np.quantile(xi, 0.75)).astype(int)
        strata = build_variance_strata(codes, carrier_a=hi_i, x_test=prod, carrier_only=True)
        fl = stratified_fl_perm(
            y_arr, prod, Q, codes, strata=strata, B=B_screen, seed=base_seed,
            chunk=min(250, B_screen), early_stop_hits=15,
        )
        s2_gate = 0.01 if m <= 500 else max(0.004, min(0.008, 25.0 * fdr_q / m))
        if fl.p_fl_hc3 <= s2_gate and B_refine > B_screen:
            fl = stratified_fl_perm(
                y_arr, prod, Q, codes, strata=strata, B=B_refine, seed=base_seed + 5000,
                chunk=1000, early_stop_hits=20,
            )
        s3_gate = 0.002 if require_bh else max(0.0005, min(0.001, 10.0 * fdr_q / m))
        if b_auto > B_refine and fl.p_fl_hc3 <= s3_gate:
            fl = stratified_fl_perm(
                y_arr, prod, Q, codes, strata=strata, B=b_auto, seed=base_seed + 15000,
                chunk=2000, early_stop_hits=20,
            )
        return float(fl.p_fl_hc3)

    if inference in ("wb", "fl"):
        q_s1 = _bh_fdr(p_stage1)
        cands = set(np.flatnonzero(q_s1 <= min(0.50, 5.0 * fdr_q)).tolist()) | set(np.argsort(p_stage1)[: min(m, 15)].tolist())
        if m <= 500:
            cands |= set(np.flatnonzero(p_stage1 < 0.02).tolist())
        for k_c, idx_c in enumerate(sorted(cands)):
            i, j = pairs[idx_c]
            Q = orthonormal_basis(_pair_blocks(i, j), codes)
            p_marg[idx_c] = _pair_pval(X_arr[:, i] * X_arr[:, j], X_arr[:, i], Q, seed + k_c)

    q_marg = _bh_fdr(p_marg)
    marg_sel = [pairs[k] for k in np.flatnonzero(q_marg <= fdr_q)]

    # Empirical sequential conditional pruning (cluster-spillover reduction heuristic)
    cond_idx: list[int] = []
    remaining = list(np.flatnonzero(q_marg <= fdr_q))
    extra_prods: list[np.ndarray] = []
    for step_k in range(min(max_cond_steps, len(remaining))):
        best_idx = -1
        best_p = 2.0
        for idx_r in remaining:
            i, j = pairs[idx_r]
            Q_c = orthonormal_basis(_pair_blocks(i, j, extra_prods), codes)
            pc = ols_fit(
                y_arr, X_arr[:, i] * X_arr[:, j], Q_c, codes, compute_drop=False, compute_bm=False
            ).p_hc4
            if pc < best_p:
                best_p = pc
                best_idx = idx_r
        if best_idx < 0:
            break
        i, j = pairs[best_idx]
        prod = X_arr[:, i] * X_arr[:, j]
        Q_c = orthonormal_basis(_pair_blocks(i, j, extra_prods), codes)
        p_cond = _pair_pval(prod, X_arr[:, i], Q_c, seed + 80000 + step_k * 100, require_bh=True)
        if p_cond <= fdr_q * (len(cond_idx) + 1) / m:
            cond_idx.append(best_idx)
            extra_prods.append(prod)
            remaining.remove(best_idx)
        else:
            break

    return {
        "pairs": pairs,
        "p_marginal": p_marg,
        "q_marginal": q_marg,
        "marginal_selected": marg_sel,
        "cond_selected": [pairs[k] for k in cond_idx],
        "screen_mode": screen_mode,
        "inference": inference,
    }
