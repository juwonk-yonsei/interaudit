#!/usr/bin/env python3
"""WO-N05 Phase 3: Formal Type I Error (Hard-Null) and Power Simulation Benchmark on real DepMap covariates.

Uses authentic DepMap cell-line covariate matrices (expression, lineage, TMB, MSI, Sex, chrX CN,
Sanger CMP all-nonsyn mutations, and DepMap driver mutations) so feature correlation hubs,
hypermutation structure, sex-chromosome collinearity, and lineage confounding are real.

Part A (Candidate/Pair Interaction Benchmark, N_REP=500, B=999):
  Hard-Nulls (6 mechanisms, true interaction = 0):
    1. null_clean          Linear additive null (homoscedastic Gaussian noise)
    2. null_threshold_few  M1: co-expressed hub gene extreme-responder step -1{z_k >= q97} (V=0.12)
    3. null_threshold_hng  M1: co-expressed hub gene hinge -(z_k - q90)+ (V=0.12)
    4. null_passenger_tmb  M2: true TMB/MSI response (V=0.12); test driver x long-gene all-nonsyn passenger
    5. null_sex_chrx       M3: true Sex response (V=0.08); test chrX CN x chrX CN pair
    6. null_het_mutmix     M4: mutant-group responder mixture (25% of carriers respond -> sigma^2_mut > sigma^2_wt)
  Power (5 alternative regimes, true interaction != 0):
    1. pwr_cont_uncorr     Uncorrelated continuous pair product (r = 0.15, 0.20, 0.25)
    2. pwr_cont_corr       Correlated continuous pair product (0.4 <= |rho| <= 0.7; r = 0.15, 0.20, 0.25)
    3. pwr_bin_cont        Driver mutation x continuous expression (r = 0.15, 0.20, 0.25)
    4. pwr_bin_and         Binary x Binary AND synthetic sensitivity (Delta = 0.75, 1.00, 1.25 SD)
    5. pwr_bin_or          Binary x Binary OR saturation (Delta = -1.00 SD)
  Methods compared on identical datasets:
    naive_ols     Unadjusted linear mains, all-nonsyn, asymptotic OLS p
    ols_hc3       Lineage + linear mains, HC3 sandwich p
    unstrat_fl    Lineage + linear mains, within-lineage unstratified FL permutation
    lin_strat_fl  Lineage + TMB/MSI/Sex + linear mains, variance-group stratified FL permutation
    interaudit    Lineage + TMB/MSI/Sex + driver + RCS(+screened hub) + stratified studentized (HC3) FL

Part B (Global Quadratic Kernel Benchmark, N_REP=500, B=999):
  Hard-Nulls: kern_clean, kern_pc_curve (PC1/PC2 quadratic, V=0.12), kern_threshold_few (V=0.12), kern_hinge (V=0.12)
  Power:      kern_diffuse_08 (10 true pairwise interactions, V=0.08), kern_diffuse_12 (V=0.12)
  Methods:    std_kernel (lineage + linear PCs) vs interaudit_kernel (PC^2 + spline + screened thresholds)

Usage:
  python scripts/n32_benchmark.py run_pairs [N_JOBS]
  python scripts/n32_benchmark.py run_kernel [N_JOBS]
  python scripts/n32_benchmark.py analyze
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gzip
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

ROOT = Path(os.environ.get("INTERAUDIT_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT))

from interaudit.core import (
    center_within,
    factorize_codes,
    ols_fit,
    orthonormal_basis,
    rcs_basis,
    screen_threshold_features,
)
from interaudit.kernel import build_augmented_null, quadratic_kernel_test
from interaudit.perm import build_variance_strata, stratified_fl_perm


def _resolve_data_root(root: Path) -> Path:
    if "INTERAUDIT_DATA_ROOT" in os.environ:
        return Path(os.environ["INTERAUDIT_DATA_ROOT"])
    ext_local = root / "data" / "external"
    if (
        (ext_local / "processed" / "expr_default.parquet").exists()
        or (ext_local / "raw" / "depmap" / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv").exists()
    ):
        return ext_local
    sibling = root.parent / "project_q1" / "data"
    if sibling.exists():
        return sibling
    return ext_local


Q1 = _resolve_data_root(ROOT)
STORE = ROOT / "results" / "n31"
OUT = ROOT / "results" / "n32"
LOGF = ROOT / "logs" / "n32_benchmark.log"

N_REP = 500
B_PERM = 999
LONG_PASSENGERS = ["TTN", "CSMD1", "SYNE2", "MUC16", "RYR2", "OBSCN", "USH2A", "LRP1B", "FAT4", "DST", "NBEA", "SON"]
DRIVERS_POOL = ["TP53", "KRAS", "BRAF", "PIK3CA", "APC", "PTEN", "ARID1A", "RB1", "CDKN2A", "NF1", "SMAD4", "NRAS"]


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOGF.parent.mkdir(parents=True, exist_ok=True)
    with open(LOGF, "a") as fh:
        fh.write(line + "\n")


def _load_expr_default() -> pd.DataFrame:
    """Load default-entry protein-coding expression (parquet cache or raw DepMap CSV)."""
    parq = Q1 / "processed" / "expr_default.parquet"
    if parq.exists():
        return pd.read_parquet(parq)
    raw_csv = Q1 / "raw" / "depmap" / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
    if raw_csv.exists():
        log(f"Loading raw DepMap expression CSV (no parquet cache): {raw_csv}")
        df = pd.read_csv(raw_csv, low_memory=False)
        if "IsDefaultEntryForModel" in df.columns:
            df = df[df["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
        df = df.drop_duplicates("ModelID").set_index("ModelID")
        drop_meta = {"Unnamed: 0", "SequencingID", "ModelConditionID", "IsDefaultEntryForMC", "IsDefaultEntryForModel"}
        gene_cols = [c for c in df.columns if c not in drop_meta]
        return df[gene_cols].apply(pd.to_numeric, errors="coerce")
    raise FileNotFoundError(
        f"Missing expression input: expected {parq} or {raw_csv}. "
        "Download DepMap 26Q3 OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv and set INTERAUDIT_DATA_ROOT."
    )


def load_chrx_genes() -> set[str]:
    gtf = Q1 / "raw/gencode/gencode.v38.annotation.gtf.gz"
    if not gtf.exists():
        raise FileNotFoundError(
            f"Missing GENCODE v38 GTF: {gtf}. "
            "Download gencode.v38.annotation.gtf.gz from https://www.gencodegenes.org/human/release_38.html "
            "and place it under $INTERAUDIT_DATA_ROOT/raw/gencode/."
        )
    chrx: set[str] = set()
    with gzip.open(gtf, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split("\t", 9)
            if parts[0] == "chrX" and parts[2] == "gene":
                m = parts[8].split('gene_name "')
                if len(m) > 1:
                    chrx.add(m[1].split('"', 1)[0])
    return chrx


def build_sim_bundle(force_rebuild: bool = False) -> Path:
    """Create (or reuse) a read-only numpy cache of real DepMap covariates for benchmark workers."""
    cache = OUT / "sim_bundle.npz"
    if cache.exists() and not force_rebuild:
        log(f"Reusing cached simulation covariate bundle: {cache}")
        return cache
    OUT.mkdir(parents=True, exist_ok=True)
    log("Building real-DepMap simulation covariate bundle from harmonized store + raw inputs ...")
    meta = pd.read_parquet(STORE / "models.parquet")
    expr_full = _load_expr_default()
    expr_full.columns = [c.split(" (")[0].strip() for c in expr_full.columns]
    if expr_full.columns.duplicated().any():
        expr_full = expr_full.loc[:, ~expr_full.columns.duplicated()]

    cmp = np.load(STORE / "cmp_mutations.npz", allow_pickle=True)
    dep = np.load(STORE / "depmap_mutations.npz", allow_pickle=True)
    cmp_models = set(cmp["models"])
    dep_models = set(dep["models"])

    # Select ~550 pan-cancer cell lines with full expression, CMP mutations, DepMap mutations, lineage, and known sex
    elig = meta.index[
        meta.index.isin(expr_full.index)
        & meta.index.isin(cmp_models)
        & meta.index.isin(dep_models)
        & meta["OncotreeLineage"].notna()
        & meta["Sex"].isin(["Male", "Female"])
        & meta["TMB_coding_nonsyn"].notna()
    ]
    # Keep lineages with >= 10 models so within-lineage strata are realistic
    vc = meta.loc[elig, "OncotreeLineage"].value_counts()
    keep_lin = set(vc[vc >= 10].index)
    models = sorted(meta.loc[elig].index[meta.loc[elig, "OncotreeLineage"].isin(keep_lin)])
    log(f"Simulation cohort: {len(models)} real DepMap/CMP cell lines across {len(keep_lin)} lineages")

    # Top 600 variable protein-coding genes (real correlation structure, fast SVD/screening)
    X_expr = expr_full.loc[models]
    top_genes = X_expr.var(axis=0).sort_values(ascending=False).index[:600].tolist()
    Z = X_expr[top_genes].to_numpy(dtype=np.float64)
    # Standardize columns globally
    Z = (Z - Z.mean(0)) / np.maximum(Z.std(0), 1e-12)

    # Precompute correlation pairs on within-lineage centered Z
    codes, lin_names = factorize_codes(meta.loc[models, "OncotreeLineage"].to_numpy())
    Zc = center_within(Z, codes)
    Zc = Zc / np.maximum(Zc.std(0), 1e-12)
    Cmat = (Zc.T @ Zc) / len(models)
    np.fill_diagonal(Cmat, 0.0)

    # Hub genes: >= 3 neighbors with |corr| >= 0.65
    hub_idx = np.flatnonzero((np.abs(Cmat) >= 0.65).sum(1) >= 3)
    # Correlated pairs: 0.45 <= |corr| <= 0.70
    iu, ju = np.triu_indices(Z.shape[1], k=1)
    r_ut = np.abs(Cmat[iu, ju])
    corr_mask = (r_ut >= 0.45) & (r_ut <= 0.70)
    uncorr_mask = r_ut < 0.08
    corr_pairs = np.column_stack([iu[corr_mask], ju[corr_mask]])
    uncorr_pairs = np.column_stack([iu[uncorr_mask], ju[uncorr_mask]])

    # Extract real chrX CN genes from OmicsCNGeneWGS.csv
    chrx_set = load_chrx_genes()
    cn_hdr = pd.read_csv(Q1 / "raw/depmap/OmicsCNGeneWGS.csv", nrows=0).columns
    cn_x_cols = [c for c in cn_hdr if c.split(" (")[0].strip() in chrx_set][:80]
    cn_df = pd.read_csv(Q1 / "raw/depmap/OmicsCNGeneWGS.csv", usecols=["ModelID"] + cn_x_cols, low_memory=False)
    cn_df = cn_df.drop_duplicates("ModelID").set_index("ModelID").reindex(models)
    cn_df = cn_df.fillna(cn_df.median())
    X_chrx = cn_df.to_numpy(dtype=np.float64)
    keep_x = X_chrx.std(0) > 1e-4
    X_chrx = X_chrx[:, keep_x]
    X_chrx = (X_chrx - X_chrx.mean(0)) / X_chrx.std(0)

    # Extract real CMP all-nonsyn & DepMap driver matrices for passenger + driver pool
    cmp_m_idx = {m: i for i, m in enumerate(cmp["models"])}
    cmp_g_idx = {g: j for j, g in enumerate(cmp["genes"])}
    dep_m_idx = {m: i for i, m in enumerate(dep["models"])}
    dep_g_idx = {g: j for j, g in enumerate(dep["genes"])}
    cm_rows = np.array([cmp_m_idx[m] for m in models])
    dm_rows = np.array([dep_m_idx[m] for m in models])

    mut_genes = sorted(set(LONG_PASSENGERS + DRIVERS_POOL))
    all_nonsyn = np.zeros((len(models), len(mut_genes)), dtype=np.uint8)
    driver_mat = np.zeros((len(models), len(mut_genes)), dtype=np.uint8)
    for j, g in enumerate(mut_genes):
        if g in cmp_g_idx:
            all_nonsyn[:, j] = cmp["all_nonsyn"][cm_rows, cmp_g_idx[g]]
        if g in dep_g_idx:
            dj = dep_g_idx[g]
            driver_mat[:, j] = np.maximum(dep["hotspot"][dm_rows, dj], dep["damaging"][dm_rows, dj])

    tmb = meta.loc[models, "TMB_coding_nonsyn"].to_numpy(dtype=np.float64)
    msi = meta.loc[models, "MSIScore"].fillna(meta["MSIScore"].median()).to_numpy(dtype=np.float64)
    sex = (meta.loc[models, "Sex"].to_numpy() == "Male").astype(np.float64)

    np.savez_compressed(
        cache,
        models=np.array(models, dtype=object),
        codes=codes,
        Z=Z,
        Cmat=Cmat,
        hub_idx=hub_idx,
        corr_pairs=corr_pairs,
        uncorr_pairs=uncorr_pairs,
        X_chrx=X_chrx,
        mut_genes=np.array(mut_genes, dtype=object),
        all_nonsyn=all_nonsyn,
        driver_mat=driver_mat,
        tmb=tmb,
        msi=msi,
        sex=sex,
    )
    log(
        f"Saved sim_bundle.npz: n={len(models)}, Z={Z.shape}, hubs={len(hub_idx)}, "
        f"corr_pairs={len(corr_pairs)}, chrX_CN={X_chrx.shape[1]}, mut_genes={len(mut_genes)}"
    )
    return cache


_BUNDLE = None


def get_bundle():
    global _BUNDLE
    if _BUNDLE is None:
        with np.load(OUT / "sim_bundle.npz", allow_pickle=True) as z:
            _BUNDLE = {k: z[k] for k in z.files}
    return _BUNDLE


def _eval_pair_methods(
    y: np.ndarray,
    A_raw: np.ndarray,
    B_raw: np.ndarray,
    a_bin: bool,
    b_bin: bool,
    codes: np.ndarray,
    tmb: np.ndarray,
    msi: np.ndarray,
    sex: np.ndarray,
    A_drv: np.ndarray | None,
    B_drv: np.ndarray | None,
    Z_screen: np.ndarray | None,
    rng_seed: int,
    B_perm: int = B_PERM,
) -> dict[str, float]:
    """Run all 5 candidate-pair methods on identical (y, A, B) and return two-sided p-values."""
    A0 = A_raw.astype(float)
    B0 = B_raw.astype(float)
    Ad = A0 if A_drv is None else A_drv.astype(float)
    Bd = B0 if B_drv is None else B_drv.astype(float)
    inter0 = A0 * B0
    inter_d = Ad * Bd

    # 1. Naive OLS (no lineage, no TMB/sex, linear mains, all-nonsyn)
    Q_naive = orthonormal_basis([A0, B0], None)
    p_naive = ols_fit(y, inter0, Q_naive, None, compute_drop=False).p_ols

    # 2. OLS + HC3 (lineage + linear mains, all-nonsyn)
    Q_lin = orthonormal_basis([A0, B0], codes)
    p_hc3 = ols_fit(y, inter0, Q_lin, codes, compute_drop=False).p_hc3

    # 3. Unstratified FL permutation (lineage + linear mains, all-nonsyn)
    p_unstrat = stratified_fl_perm(y, inter0, Q_lin, codes, strata=codes, B=B_perm, seed=rng_seed + 1).p_fl_t

    # 4. Linear mains + confounders + variance-group stratified FL (no nonlinear mains / no driver switch)
    log_tmb = np.log1p(np.maximum(tmb, 0.0))
    confs = [log_tmb, msi, (msi > 20.0).astype(float), sex]
    Q_conf = orthonormal_basis(confs + [A0, B0], codes)
    st0 = build_variance_strata(
        codes, carrier_a=A0 if a_bin else None, carrier_b=B0 if b_bin else None, x_test=inter0
    )
    p_lin_strat = stratified_fl_perm(y, inter0, Q_conf, codes, strata=st0, B=B_perm, seed=rng_seed + 2).p_fl_t

    # 5. Proposed interaudit: driver switch + confounders + RCS (+ hub threshold screen if continuous)
    #    + variance-group stratified studentized (HC3) FL permutation
    if a_bin and b_bin:
        n11 = int(np.sum((Ad > 0) & (Bd > 0)))
        if n11 < 3:
            # Driver-depleted passenger artifact: cannot be called significant under driver definition
            return dict(
                p_naive_ols=p_naive,
                p_ols_hc3=p_hc3,
                p_unstrat_fl=p_unstrat,
                p_lin_strat_fl=p_lin_strat,
                p_interaudit=1.0,
            )
    main_a = [Ad] if a_bin else [rcs_basis(Ad, n_knots=4)]
    main_b = [Bd] if b_bin else [rcs_basis(Bd, n_knots=4)]
    Q_base = orthonormal_basis(confs + main_a + main_b, codes)
    if Z_screen is not None:
        thr = screen_threshold_features(Z_screen, y, Q_base, codes, top_h=6)
        Q_ia = orthonormal_basis(confs + main_a + main_b + ([thr] if thr.shape[1] > 0 else []), codes)
    else:
        Q_ia = Q_base
    st_d = build_variance_strata(
        codes, carrier_a=Ad if a_bin else None, carrier_b=Bd if b_bin else None, x_test=inter_d
    )
    p_ia = stratified_fl_perm(y, inter_d, Q_ia, codes, strata=st_d, B=B_perm, seed=rng_seed + 3).p_fl_hc3
    return dict(
        p_naive_ols=p_naive,
        p_ols_hc3=p_hc3,
        p_unstrat_fl=p_unstrat,
        p_lin_strat_fl=p_lin_strat,
        p_interaudit=p_ia,
    )


def _pair_task(item: tuple[str, float, int]) -> dict:
    scenario, eff, rep = item
    B = get_bundle()
    Z, codes, Cmat = B["Z"], B["codes"], B["Cmat"]
    tmb, msi, sex = B["tmb"], B["msi"], B["sex"]
    n = Z.shape[0]
    seed = abs(hash((scenario, eff, rep))) % (2**31 - 1)
    rng = np.random.default_rng(seed)

    # Lineage baseline (explains ~10% of variance) + background additive signal (5 random genes, ~15%)
    g_lin = rng.normal(0.0, 0.35, size=int(codes.max()) + 1)
    bg_idx = rng.choice(Z.shape[1], size=5, replace=False)
    bg_w = rng.normal(size=5)
    bg = Z[:, bg_idx] @ bg_w
    bg = 0.4 * (bg - bg.mean()) / max(bg.std(), 1e-12)
    eps = rng.normal(0.0, 1.0, size=n)
    y_base = g_lin[codes] + bg + eps

    mut_genes = list(B["mut_genes"])
    g2i = {g: i for i, g in enumerate(mut_genes)}
    a_bin = b_bin = False
    A_drv = B_drv = None
    Z_scr = None

    if scenario == "null_clean":
        p = B["uncorr_pairs"][rng.integers(len(B["uncorr_pairs"]))]
        A_raw, B_raw = Z[:, p[0]], Z[:, p[1]]
        y = y_base + 0.3 * A_raw - 0.3 * B_raw

    elif scenario in ("null_threshold_few", "null_threshold_hinge"):
        k = int(rng.choice(B["hub_idx"]))
        nbrs = np.flatnonzero(np.abs(Cmat[k]) >= 0.65)
        i, j = rng.choice(nbrs, size=2, replace=False) if len(nbrs) >= 2 else (k, int(nbrs[0]))
        A_raw, B_raw = Z[:, i], Z[:, j]
        zk = Z[:, k]
        s = (
            -(zk >= np.percentile(zk, 97)).astype(float)
            if scenario == "null_threshold_few"
            else -np.maximum(zk - np.percentile(zk, 90), 0.0)
        )
        s = (s - s.mean()) / max(s.std(), 1e-12)
        V = eff  # variance fraction explained by threshold main effect
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
        Z_scr = Z

    elif scenario == "null_passenger_tmb":
        a_bin = b_bin = True
        # Pick a driver (BRAF or TP53) and a long passenger gene
        drv_name = str(rng.choice(["BRAF", "TP53", "KRAS"]))
        pas_name = str(rng.choice([g for g in LONG_PASSENGERS if g in g2i]))
        ia, ib = g2i[drv_name], g2i[pas_name]
        A_raw, B_raw = B["all_nonsyn"][:, ia], B["all_nonsyn"][:, ib]
        A_drv, B_drv = B["driver_mat"][:, ia], B["driver_mat"][:, ib]
        # True response depends on log(TMB) (e.g. DNA-damage / melanoma sensitivity) + driver main effect
        lt = np.log1p(tmb)
        lt = (lt - lt.mean()) / max(lt.std(), 1e-12)
        V = eff
        y = y_base - 0.5 * A_drv - lt * np.sqrt(V / (1.0 - V) * np.var(y_base))

    elif scenario == "null_sex_chrx":
        X_x = B["X_chrx"]
        i, j = rng.choice(X_x.shape[1], size=2, replace=False)
        A_raw, B_raw = X_x[:, i], X_x[:, j]
        sx = (sex - sex.mean()) / max(sex.std(), 1e-12)
        V = eff
        # Sex main effect + nonlinear sex x dosage structure
        y = y_base + sx * np.sqrt(V / (1.0 - V) * np.var(y_base)) + 0.25 * (A_raw + B_raw)

    elif scenario == "null_het_mutmix":
        a_bin, b_bin = True, False
        # Pick a driver with 20-80 carriers
        cands = [g for g in DRIVERS_POOL if g in g2i and 20 <= B["driver_mat"][:, g2i[g]].sum() <= 90]
        gname = str(rng.choice(cands))
        A_raw = B["driver_mat"][:, g2i[gname]].astype(float)
        A_drv = A_raw
        B_raw = Z[:, rng.integers(Z.shape[1])]
        # 25% of carriers are strong responders (-2.5 SD) -> pure carrier heteroscedasticity, NO interaction with B
        carriers = np.flatnonzero(A_raw > 0)
        resp = rng.choice(carriers, size=max(4, len(carriers) // 4), replace=False)
        s = np.zeros(n)
        s[resp] = -eff
        y = y_base + s

    elif scenario == "pwr_cont_uncorr":
        p = B["uncorr_pairs"][rng.integers(len(B["uncorr_pairs"]))]
        A_raw, B_raw = Z[:, p[0]], Z[:, p[1]]
        w = A_raw * B_raw
        Q_m = orthonormal_basis([A_raw, B_raw], codes)
        wr = center_within(w, codes)
        wr = wr - Q_m @ (Q_m.T @ wr)
        wr = wr / max(np.std(wr), 1e-12)
        r_t = eff
        y = y_base + 0.3 * A_raw - 0.3 * B_raw + wr * (r_t / np.sqrt(1.0 - r_t * r_t) * np.std(eps))
        Z_scr = Z

    elif scenario == "pwr_cont_corr":
        p = B["corr_pairs"][rng.integers(len(B["corr_pairs"]))]
        A_raw, B_raw = Z[:, p[0]], Z[:, p[1]]
        w = A_raw * B_raw
        Q_m = orthonormal_basis([A_raw, B_raw], codes)
        wr = center_within(w, codes)
        wr = wr - Q_m @ (Q_m.T @ wr)
        wr = wr / max(np.std(wr), 1e-12)
        r_t = eff
        y = y_base + 0.3 * A_raw - 0.3 * B_raw + wr * (r_t / np.sqrt(1.0 - r_t * r_t) * np.std(eps))
        Z_scr = Z

    elif scenario == "pwr_bin_cont":
        a_bin, b_bin = True, False
        cands = [g for g in DRIVERS_POOL if g in g2i and 25 <= B["driver_mat"][:, g2i[g]].sum() <= 120]
        gname = str(rng.choice(cands))
        A_raw = B["driver_mat"][:, g2i[gname]].astype(float)
        A_drv = A_raw
        B_raw = Z[:, rng.integers(Z.shape[1])]
        w = A_raw * B_raw
        Q_m = orthonormal_basis([A_raw, B_raw], codes)
        wr = center_within(w, codes)
        wr = wr - Q_m @ (Q_m.T @ wr)
        wr = wr / max(np.std(wr), 1e-12)
        r_t = eff
        y = y_base - 0.4 * A_raw + 0.2 * B_raw + wr * (r_t / np.sqrt(1.0 - r_t * r_t) * np.std(eps))

    elif scenario in ("pwr_bin_and", "pwr_bin_or"):
        a_bin = b_bin = True
        # Pick two driver genes with >= 10 double-mutant cell lines
        valid_pairs = []
        drvs = [g2i[g] for g in DRIVERS_POOL if g in g2i]
        for x_i in range(len(drvs)):
            for y_i in range(x_i + 1, len(drvs)):
                ia, ib = drvs[x_i], drvs[y_i]
                n11 = int(np.sum((B["driver_mat"][:, ia] > 0) & (B["driver_mat"][:, ib] > 0)))
                if n11 >= 10:
                    valid_pairs.append((ia, ib))
        ia, ib = valid_pairs[rng.integers(len(valid_pairs))]
        A_raw = B["driver_mat"][:, ia].astype(float)
        B_raw = B["driver_mat"][:, ib].astype(float)
        A_drv, B_drv = A_raw, B_raw
        if scenario == "pwr_bin_and":
            # Synthetic sensitivity: double mutants shifted by -eff SD
            y = y_base - 0.3 * A_raw - 0.3 * B_raw - eff * (A_raw * B_raw)
        else:
            # OR saturation: each main -eff SD, both together saturated (no extra gain -> +eff interaction)
            y = y_base - eff * np.maximum(A_raw, B_raw)
    else:
        raise ValueError(f"Unknown scenario {scenario}")

    res = _eval_pair_methods(
        y, A_raw, B_raw, a_bin, b_bin, codes, tmb, msi, sex, A_drv, B_drv, Z_scr, rng_seed=seed
    )
    res.update(scenario=scenario, eff=eff, rep=rep)
    return res


def _kernel_task(item: tuple[str, float, int]) -> dict:
    scenario, eff, rep = item
    B = get_bundle()
    Z_full, codes = B["Z"], B["codes"]
    # Use top 200 variable genes for fast, realistic global kernel matrix (n=550, p=200)
    Z = Z_full[:, :200]
    n, p = Z.shape
    seed = abs(hash(("kern", scenario, eff, rep))) % (2**31 - 1)
    rng = np.random.default_rng(seed)

    Zc = center_within(Z, codes)
    Zc = Zc / np.maximum(Zc.std(0), 1e-12)
    U, s_vals, _ = np.linalg.svd(Zc, full_matrices=False)
    pcs = U[:, :10] * s_vals[:10]
    pcs = pcs / np.maximum(pcs.std(0), 1e-12)

    g_lin = rng.normal(0.0, 0.35, size=int(codes.max()) + 1)
    # Linear additive main effect on top 10 genes
    lin_idx = rng.choice(p, size=10, replace=False)
    lin_sig = Z[:, lin_idx] @ rng.normal(size=10)
    lin_sig = 0.5 * (lin_sig - lin_sig.mean()) / max(lin_sig.std(), 1e-12)
    eps = rng.normal(0.0, 1.0, size=n)
    y_base = g_lin[codes] + lin_sig + eps

    if scenario == "kern_clean":
        y = y_base
    elif scenario == "kern_pc_curve":
        # Pure leading-PC quadratic curvature (no pairwise gene interaction beyond PC1/PC2)
        s = 0.7 * (pcs[:, 0] ** 2) - 0.5 * (pcs[:, 1] ** 2)
        s = (s - s.mean()) / max(s.std(), 1e-12)
        V = eff
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    elif scenario == "kern_threshold_few":
        k = int(rng.choice(B["hub_idx"][B["hub_idx"] < p]))
        zk = Z[:, k]
        s = -(zk >= np.percentile(zk, 97)).astype(float)
        s = (s - s.mean()) / max(s.std(), 1e-12)
        V = eff
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    elif scenario == "kern_hinge":
        k = int(rng.choice(B["hub_idx"][B["hub_idx"] < p]))
        zk = Z[:, k]
        s = -np.maximum(zk - np.percentile(zk, 90), 0.0)
        s = (s - s.mean()) / max(s.std(), 1e-12)
        V = eff
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    elif scenario == "kern_diffuse_pwr":
        # 10 genuine pairwise interactions across random pairs explaining fraction eff of variance
        s = np.zeros(n)
        for _ in range(10):
            i, j = rng.choice(p, size=2, replace=False)
            s += rng.choice([-1.0, 1.0]) * (Zc[:, i] * Zc[:, j])
        s = (s - s.mean()) / max(s.std(), 1e-12)
        V = eff
        y = y_base + s * np.sqrt(V / (1.0 - V) * np.var(y_base))
    else:
        raise ValueError(f"Unknown kernel scenario {scenario}")

    # Standard kernel null: lineage + linear main-effect signal (oracle linear part)
    Q_std = orthonormal_basis([lin_sig], codes)
    # Proposed augmented null: linear part + PC1..10^2 + spline(lin_sig) + top-8 screened thresholds
    Q_aug = build_augmented_null(Z, y, codes, base_covariates=[lin_sig], y_oof=lin_sig, n_pcs=10, top_h=8)

    k_std = quadratic_kernel_test(Z, y, Q_std, codes, B=B_PERM, seed=seed + 11)
    k_aug = quadratic_kernel_test(Z, y, Q_aug, codes, B=B_PERM, seed=seed + 23)
    return dict(
        scenario=scenario,
        eff=eff,
        rep=rep,
        p_std_kernel=k_std.p_perm,
        p_interaudit_kernel=k_aug.p_perm,
    )


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    rad = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return max(0.0, ctr - rad), min(1.0, ctr + rad)


def run_pairs(jobs: int = 8) -> None:
    build_sim_bundle()
    f_out = OUT / "bench_pairs.csv"
    specs = [
        # 6 Hard-Null mechanisms
        ("null_clean", 0.0),
        ("null_threshold_few", 0.12),
        ("null_threshold_hinge", 0.12),
        ("null_passenger_tmb", 0.12),
        ("null_sex_chrx", 0.08),
        ("null_het_mutmix", 2.5),
        # 5 Power regimes
        ("pwr_cont_uncorr", 0.15),
        ("pwr_cont_uncorr", 0.20),
        ("pwr_cont_corr", 0.15),
        ("pwr_cont_corr", 0.20),
        ("pwr_bin_cont", 0.15),
        ("pwr_bin_cont", 0.20),
        ("pwr_bin_and", 0.75),
        ("pwr_bin_and", 1.00),
        ("pwr_bin_or", 1.00),
    ]
    items = [(sc, ef, r) for sc, ef in specs for r in range(N_REP)]
    if f_out.exists():
        df_done = pd.read_csv(f_out)
        done = set(zip(df_done["scenario"], df_done["eff"], df_done["rep"]))
        items = [it for it in items if it not in done]
    log(f"run_pairs: {len(items)} tasks remaining (N_REP={N_REP}, B={B_PERM}, jobs={jobs})")
    t0 = time.time()
    batch = jobs * 25
    for i in range(0, len(items), batch):
        sub = items[i : i + batch]
        rows = Parallel(n_jobs=jobs, backend="loky")(delayed(_pair_task)(it) for it in sub)
        pd.DataFrame(rows).to_csv(f_out, mode="a", header=not f_out.exists(), index=False)
        log(f"  pairs progress: {min(i + batch, len(items))}/{len(items)} ({time.time() - t0:.1f}s)")
    log(f"run_pairs finished in {time.time() - t0:.1f}s -> {f_out}")


def run_kernel(jobs: int = 8) -> None:
    build_sim_bundle()
    f_out = OUT / "bench_kernel.csv"
    specs = [
        ("kern_clean", 0.0),
        ("kern_pc_curve", 0.12),
        ("kern_threshold_few", 0.12),
        ("kern_hinge", 0.12),
        ("kern_diffuse_pwr", 0.08),
        ("kern_diffuse_pwr", 0.12),
    ]
    items = [(sc, ef, r) for sc, ef in specs for r in range(N_REP)]
    if f_out.exists():
        df_done = pd.read_csv(f_out)
        done = set(zip(df_done["scenario"], df_done["eff"], df_done["rep"]))
        items = [it for it in items if it not in done]
    log(f"run_kernel: {len(items)} tasks remaining (N_REP={N_REP}, B={B_PERM}, jobs={jobs})")
    t0 = time.time()
    batch = jobs * 25
    for i in range(0, len(items), batch):
        sub = items[i : i + batch]
        rows = Parallel(n_jobs=jobs, backend="loky")(delayed(_kernel_task)(it) for it in sub)
        pd.DataFrame(rows).to_csv(f_out, mode="a", header=not f_out.exists(), index=False)
        log(f"  kernel progress: {min(i + batch, len(items))}/{len(items)} ({time.time() - t0:.1f}s)")
    log(f"run_kernel finished in {time.time() - t0:.1f}s -> {f_out}")


def analyze() -> None:
    lines = [f"WO-N05 Formal Benchmark Summary (N_REP={N_REP}, B={B_PERM})"]
    summary_rows = []
    for tag, fn in (("PAIR", OUT / "bench_pairs.csv"), ("KERNEL", OUT / "bench_kernel.csv")):
        if not fn.exists():
            continue
        df = pd.read_csv(fn)
        pcols = [c for c in df.columns if c.startswith("p_")]
        lines.append(f"\n=== {tag} BENCHMARK ({len(df)} rows) ===")
        for (sc, ef), grp in df.groupby(["scenario", "eff"], sort=False):
            n = len(grp)
            lines.append(f"  {sc:22s} (eff={ef:4.2f}, n={n}):")
            for c in pcols:
                p = grp[c].dropna()
                k05 = int((p <= 0.05).sum())
                k01 = int((p <= 0.01).sum())
                lo, hi = wilson_ci(k05, len(p))
                lines.append(
                    f"    {c[2:]:18s}  p<=0.05: {k05/len(p):.3f} ({lo:.3f}-{hi:.3f})  p<=0.01: {k01/len(p):.3f}"
                )
                summary_rows.append(
                    dict(
                        suite=tag, scenario=sc, eff=ef, method=c[2:], n=len(p),
                        rej_05=k05 / len(p), ci_lo_05=lo, ci_hi_05=hi, rej_01=k01 / len(p),
                    )
                )
    pd.DataFrame(summary_rows).to_csv(OUT / "bench_summary.csv", index=False)
    txt = "\n".join(lines) + "\n"
    (OUT / "bench_summary.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Real-DepMap covariate simulation benchmark (bundle, run_pairs, run_kernel, analyze)."
    )
    ap.add_argument(
        "cmd",
        nargs="?",
        default="bundle",
        choices=["bundle", "run_pairs", "run_kernel", "analyze"],
        help="Subcommand to run (default: bundle, builds/verifies results/n32/sim_bundle.npz).",
    )
    ap.add_argument(
        "jobs",
        nargs="?",
        type=int,
        default=8,
        help="Number of CPU workers for run_pairs/run_kernel (default: 8).",
    )
    ap.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Ignore existing results/n32/sim_bundle.npz cache and rebuild from raw/harmonized inputs.",
    )
    args = ap.parse_args()

    if args.cmd == "bundle":
        path = build_sim_bundle(force_rebuild=args.force_rebuild)
        print(f"[n32] Simulation covariate bundle ready: {path}")
    elif args.cmd == "run_pairs":
        build_sim_bundle(force_rebuild=args.force_rebuild)
        run_pairs(args.jobs)
    elif args.cmd == "run_kernel":
        build_sim_bundle(force_rebuild=args.force_rebuild)
        run_kernel(args.jobs)
    elif args.cmd == "analyze":
        analyze()
