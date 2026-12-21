"""Analytic power atlas and a priori minimum-detectable-effect (MDE) calculators.

Strictly computes a priori power at pre-specified effect sizes and 80%-power MDEs
(never post-hoc observed-effect power; Hoenig & Heisey 2001).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats


def _nct_two_sided_power(crit: float, df: int, nc: float) -> float:
    """Two-sided P(|T_{df, nc}| > crit) with overflow-safe normal fallback for large nc."""
    nc = abs(float(nc))
    if nc == 0.0:
        return float(2.0 * stats.t.sf(crit, df))
    if nc <= 15.0 and df <= 200:
        p = float(stats.nct.sf(crit, df, nc) + stats.nct.cdf(-crit, df, nc))
        if np.isfinite(p):
            return p
    c_adj = crit * (1.0 - 1.0 / (4.0 * df))
    denom = np.sqrt(1.0 + (crit * crit) / (2.0 * df))
    p_hi = float(stats.norm.sf((c_adj - nc) / denom))
    p_lo = float(stats.norm.cdf((-c_adj - nc) / denom))
    return float(np.clip(p_hi + p_lo, 0.0, 1.0))


def power_partial_r(n: int, r: float, alpha: float, df_lost: int = 35) -> float:
    """A priori two-sided power for a pre-specified partial correlation r."""
    df = max(int(n) - int(df_lost), 5)
    r = float(np.clip(abs(r), 0.0, 0.999999))
    if r == 0.0:
        return alpha
    crit = float(stats.t.isf(alpha / 2.0, df))
    nc = float(np.sqrt(df) * r / np.sqrt(1.0 - r * r))
    return _nct_two_sided_power(crit, df, nc)


def min_detectable_r(n: int, alpha: float, target_power: float = 0.80, df_lost: int = 35) -> float:
    """Minimum partial correlation r* achieving target_power at two-sided alpha."""
    if power_partial_r(n, 0.99, alpha, df_lost) < target_power:
        return float("nan")
    return float(
        optimize.brentq(lambda r: power_partial_r(n, r, alpha, df_lost) - target_power, 1e-6, 0.99)
    )


def binary_interaction_se_factor(n: int, pA: float, pB: float, corr_ab: float = 0.0) -> tuple[float, float]:
    """Return (se_factor, expected_n11) for a 2x2 binary interaction term (beta_AB)."""
    p11 = pA * pB + corr_ab * np.sqrt(pA * (1.0 - pA) * pB * (1.0 - pB))
    p11 = float(np.clip(p11, 1e-6, min(pA, pB) - 1e-6))
    p10 = pA - p11
    p01 = pB - p11
    p00 = 1.0 - pA - pB + p11
    if min(p00, p01, p10, p11) <= 1e-6:
        return float("inf"), 0.0
    n00, n01, n10, n11 = n * p00, n * p01, n * p10, n * p11
    se_unit = np.sqrt(1.0 / n00 + 1.0 / n01 + 1.0 / n10 + 1.0 / n11)
    return float(se_unit), float(n11)


def apriori_power_binary(
    n00: int,
    n01: int,
    n10: int,
    n11: int,
    delta_sd: float,
    alpha: float = 0.05,
    df: int | None = None,
    het_ratio: float = 1.0,
) -> float:
    """A priori two-sided power for a pre-specified binary x binary effect delta_sd (in WT residual SD units)."""
    if min(n00, n01, n10, n11) < 1:
        return float("nan")
    n_tot = int(n00 + n01 + n10 + n11)
    df_eff = max(int(df) if df is not None else n_tot - 4, 5)
    # Under double-mutant variance inflation het_ratio = sigma^2_11 / sigma^2_wt:
    # Var(beta_hat_AB) = sigma^2_wt * (1/n00 + 1/n01 + 1/n10 + het_ratio/n11)
    se_eff = np.sqrt(1.0 / n00 + 1.0 / n01 + 1.0 / n10 + max(float(het_ratio), 1.0) / n11)
    crit = float(stats.t.isf(alpha / 2.0, df_eff))
    nc = abs(float(delta_sd)) / se_eff
    return _nct_two_sided_power(crit, df_eff, nc)


def mde_from_cell_counts(
    n00: int,
    n01: int,
    n10: int,
    n11: int,
    alpha: float = 0.05,
    target_power: float = 0.80,
    df: int | None = None,
    het_ratio: float = 1.0,
) -> float:
    """Minimum detectable binary x binary interaction Delta* (in WT residual SD units) for exact cell counts."""
    if min(n00, n01, n10, n11) < 2:
        return float("nan")
    if apriori_power_binary(n00, n01, n10, n11, 20.0, alpha, df, het_ratio) < target_power:
        return float("nan")
    return float(
        optimize.brentq(
            lambda d: apriori_power_binary(n00, n01, n10, n11, d, alpha, df, het_ratio) - target_power,
            1e-6,
            20.0,
        )
    )


def min_detectable_binary_delta(
    n: int,
    pA: float,
    pB: float,
    alpha: float,
    target_power: float = 0.80,
    df_lost: int = 35,
    het_ratio: float = 1.0,
) -> tuple[float, float]:
    """Minimum detectable binary x binary interaction effect (in residual SD units) & expected n11."""
    se_unit, n11 = binary_interaction_se_factor(n, pA, pB)
    if not np.isfinite(se_unit) or n11 < 2.0:
        return float("nan"), n11
    se_eff = se_unit * np.sqrt(max(het_ratio, 1.0))
    df = max(int(n) - int(df_lost), 5)
    crit = float(stats.t.isf(alpha / 2.0, df))

    def _pwr(delta: float) -> float:
        return _nct_two_sided_power(crit, df, float(delta / se_eff))

    if _pwr(20.0) < target_power:
        return float("nan"), n11
    delta_star = float(optimize.brentq(lambda d: _pwr(d) - target_power, 1e-6, 20.0))
    return delta_star, n11


def build_power_atlas(
    ns=(100, 220, 466, 700, 1000),
    ms=(1, 10, 50, 500, 10_000, 250_000, 12_500_000),
    prevalences=((0.05, 0.05), (0.05, 0.20), (0.10, 0.10), (0.10, 0.30), (0.20, 0.50)),
    q: float = 0.05,
    target_power: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate continuous (partial r*) and binary (Delta* in SD units) power atlas tables."""
    cont_rows = []
    for n in ns:
        df_lost = min(35, max(5, n // 15))
        for m in ms:
            alpha = q / m
            r_star = min_detectable_r(n, alpha, target_power=target_power, df_lost=df_lost)
            cont_rows.append(
                dict(n=n, M=m, alpha=alpha, target_power=target_power, r_star=r_star, r2_star=r_star ** 2)
            )

    bin_rows = []
    for n in ns:
        df_lost = min(35, max(5, n // 15))
        for pA, pB in prevalences:
            for m in (1, 10, 50, 500, 10_000):
                alpha = q / m
                d_hom, n11 = min_detectable_binary_delta(n, pA, pB, alpha, target_power, df_lost, het_ratio=1.0)
                d_het, _ = min_detectable_binary_delta(n, pA, pB, alpha, target_power, df_lost, het_ratio=2.0)
                bin_rows.append(
                    dict(
                        n=n, pA=pA, pB=pB, expected_n11=n11, M=m, alpha=alpha,
                        delta_sd_hom=d_hom, delta_sd_het2=d_het,
                    )
                )
    return pd.DataFrame(cont_rows), pd.DataFrame(bin_rows)
