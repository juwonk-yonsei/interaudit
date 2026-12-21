# `interaudit` (v1.0.0): Diagnostic Stress-Testing and Four-Screen Auditing of Combinatorial Pharmacogenomic Interactions

[![CI](https://github.com/juwonk-yonsei/interaudit/actions/workflows/ci.yml/badge.svg)](https://github.com/juwonk-yonsei/interaudit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

`interaudit` is a lightweight, pure NumPy/SciPy/Pandas Python package for **finite-sample calibrated interaction testing, multi-step false-positive auditing (Protocol v2), and a priori power feasibility analysis** in cancer pharmacogenomics (GDSC1/2, CTRPv2, PRISM, CCLE/DepMap, or custom multi-omic cohorts).

It provides targeted diagnostics and locked-protocol remedies for **five structural false-positive mechanisms (M1–M5)** that distort OLS regression, hierarchical LASSO (`glinternet`, `hierNet`), and global quadratic kernel tests:

| ID | Mechanism | `interaudit` v1.0.0 Diagnostic / Protocol v2 Mitigation |
|---|---|---|
| **M1** | Nonlinear / threshold main-effect leakage onto correlated products | 4-knot (3-df) restricted cubic splines (`rcs_basis`) + **unsupervised \(y\)-free top-3 \(Z\)-neighbor RCS** (`select_z_neighbor_rcs`) — zero \(y\)-peeking or post-selection bias |
| **M2** | Passenger-gene length & TMB/MSI hypermutation confounding | Curated `driver` vs. `all_nonsyn` contrast + `log1p(TMB)` + `log1p(MSI)` + `MSI > 20` adjustment; `driver_depleted` (\(n_{11} < 5\)) reported explicitly rather than coerced |
| **M3** | Lineage & sex-chromosome confounding + leverage-1 singletons | Rare-lineage collapsing (`collapse_rare_lineages(min_n=5)`), donor sex + `chrY` index, and leverage-guarded uniform **`L3b` (+ binary driver \(\times\) lineage FE, \(\ge 5\) carriers/non-carriers & \(h_{ii} < 0.99\))** with neutral `L3b_p_gt_05` flag, `L3b_beta_ratio`, `L3b_se_inflation`, `L3b_mde_80`, `L3b_pre_guard_max_lev`, `L3b_dropped_cols`, and `L3b_rev_p_hc4` |
| **M4** | Small-cell leverage & double-mutant heteroscedasticity | Locked primary **HC4** (`ols_fit`; empirically \(\le 0.058\) across all 49 exact-realized-\(n_{11}\) cells up to 16\(\times\) and all 24 4-cell-gate sensitivity cells) with data-type testability gates (four-cell \(\ge 5\) binary \(\times\) binary; \(\ge 10\) per level & \(n \ge 25\) mixed), paired with secondary **Webb-6 wild bootstrap** (`wild_bootstrap_webb6`), exact **Bell–McCaffrey HC2-BM**, **HC3**, **drop-3 HC4**, and **rank-INT** checks |
| **M5** | Global quadratic kernel non-identifiability, linear omission & fixed-OOF leakage | Unified exact off-diagonal quadratic kernel \(K_{\mathrm{offdiag}}\) (`quadratic_kernel_test(off_diagonal=True, linear_adjustment="auto")`) with strictly \(y\)-free `y_oof=None, n_pcs=5` default (`build_augmented_null`): `"auto"` checks whether `Z` is already in `Q`, else selects direct \(y\)-free linear `Z` when `p <= df_avail // 2` and `df_avail - p >= 25` (`"linear_z"`, reducing omission bias substantially while retaining mild residual anti-conservatism `0.062–0.076`) or in-permutation GCV-Ridge refitting (`"ridge_gcv"`) otherwise (controlling linear nulls while remaining an omnibus test sensitive to additive nonlinear main effects); warns if fixed `y_oof` is passed |

For multi-feature omics matrices, `scan_pairs_with_pruning` pairs unsupervised \(y\)-free \(Z\)-neighbor RCS + HC4 (BH \(q = 0.10\)) with an optional **empirical co-expression cluster-pruning heuristic** (greedy conditional forward pruning), scaling to \(p = 200\) genes (19,900 pairs) in ~43 s and <10 MB peak `tracemalloc` Python heap on 1 CPU core.

---

## Installation & Verification

For **Supplementary Software S1**, extract the ZIP, change into `interaudit-1.0.0/` and start at the `pip install` commands below. No GitHub checkout or matrix bundle is needed to run the tests or recreate the displays from the archived results. This software supplement contains the analysis workflow and numerical outputs; journal typesetting files and original third-party matrices are separate.

```bash
git clone https://github.com/juwonk-yonsei/interaudit.git
cd interaudit
pip install -e .                           # core package & CLI (numpy, scipy, pandas only)
pip install -e ".[dev,figures,benchmarks]" # full reproduction extras (pytest, matplotlib, tabulate, joblib, pyarrow, openpyxl)
```

Core API/CLI usage requires only `numpy>=1.24`, `scipy>=1.10`, and `pandas>=2.0` (add `.[dev]` to run `pytest`, and `.[dev,figures,benchmarks]` for table/figure/pipeline reproduction). Verify all **13/13** unit tests covering exact linear-algebra (dense HC3/HC4/DFBETA, exact Bell–McCaffrey \(\nu_{\mathrm{BM}}\), exact off-diagonal quadratic kernel, deterministic CRC32 seeding), independent raw/driver testability gates, `L3b` leverage guard, `l3b_mode` (`"both"`, `"p2_literal"`, `"a_only"`) across both mixed orientations, zero eligible `L3b` columns, and `ValueError` validation, positive `L3b_p_gt_05` flag, direct composite-rule endpoints (`log_ratio`, `binary_or` with gate-independent `r2_best_single`/`r2_additive`, `not_evaluated`), `y`-free kernel warning, default-path `linear_adjustment="auto"` regression smoke tests (`N=40` low-dim, `N=25` high-dim), and pruning:

```bash
pytest tests/test_interaudit.py
```

---

## 1-Minute Quickstart

### 1. Python API (Protocol v2)

```python
import pandas as pd
from interaudit import (
    run_ablation_ladder,
    scan_pairs_with_pruning,
    build_augmented_null,
    quadratic_kernel_test,
    min_detectable_r,
)

df = pd.read_csv("examples/toy_ablation_demo.csv")
rep = run_ablation_ladder(
    y=df["AUC_true_inter"].to_numpy(),
    A_raw=df["BRAF_all_nonsyn"].to_numpy(),
    B_raw=df["EGFR_expr"].to_numpy(),
    a_bin=True,
    b_bin=False,
    lineage=df["lineage"].to_numpy(),
    A_driver=df["BRAF_driver"].to_numpy(),
    tmb=df["TMB"].to_numpy(),
    msi=df["MSI"].to_numpy(),
    sex=df["sex"].to_numpy(),
    expected_sign=+1,
    B_perm=999,
    seed=42,
)
print(rep.collapse_step, rep.survived_L4, rep.L4_p_hc4, rep.L4_p_wb_hc3, rep.L4_p_hc2_bm, rep.mde_80)
```

Run the bundled end-to-end quickstart demo:

```bash
python examples/quickstart.py
```

### 2. Command-Line Interface (`interaudit`)

`interaudit` exposes four CLI subcommands (`audit`, `scan`, `kernel`, `power-atlas`):

```bash
# 1. Protocol v2 ablation audit on a candidate pair (outputs JSON)
interaudit audit \
  --input examples/toy_ablation_demo.csv \
  --y AUC_true_inter \
  --a BRAF_all_nonsyn --a-binary --a-driver BRAF_driver \
  --b EGFR_expr \
  --lineage lineage --tmb TMB --msi MSI --sex sex \
  --sign 1 --perms 999 --seed 42

# 2. Multi-feature unsupervised y-free Z-neighbor RCS + HC4 pairwise scan
interaudit scan --input matrix.csv --y AUC --features gene1,gene2,gene3,gene4 --lineage lineage

# 3. Off-diagonal global quadratic kernel M5 diagnostic (defaults to --linear-adjustment auto)
interaudit kernel --input matrix.csv --y AUC --features gene1,gene2,gene3,gene4 --lineage lineage --n-pcs 5

# 4. A priori Power Atlas CSVs (strictly a priori MDEs, never post-hoc power)
interaudit power-atlas --out-prefix my_power_atlas
```

---

## Six-Point Minimum Reporting Checklist Mapping

Every `AblationReport` returned by `run_ablation_ladder` populates all six Protocol v2 reporting items:

1. **Exact cell counts (raw & driver tiers) & feasibility tier:** `n00_raw..nB_raw`, `n00..nB`, `feasibility_tier` (`full_powered` count-feasibility tier, `low_n11_hc4_only`, `driver_depleted`, `untestable_sparse`), `var_ratio_mut_wt`
2. **Leverage hygiene & M2/M3 covariates:** `n_lineages_collapsed`, `max_leverage`, `L1_p`, `L2_p`, `flags` (including neutral `L3b_p_gt_05`)
3. **Flexible nonlinear main effects (M1) & tissue-conditional drivers (`L3b`):** `L3_p`, `L3_znbr3_p_hc4`, `L3b_p_hc4`, `L3b_survived`, `L3b_beta_ratio`, `L3b_se_inflation`, `L3b_mde_80`, `L3b_max_leverage`, `L3b_pre_guard_max_lev`, `L3b_guard_triggered`, `L3b_dropped_cols`, `L3b_rev_p_hc4`
4. **Locked primary HC4 + secondary sensitivity checks (M4):** `L4_p_hc4`, `L4_ci95_lo`, `L4_ci95_hi`, `L4_p_wb_hc3`, `L4_p_hc2_bm`, `L4_nu_bm`, `L4_p_drop3_hc4`, `L4_int_p_hc4`
5. **Separate direct composite-rule associations (`y ~ Q_base + rule_vec`, HC4) vs. residual epistasis:** `rule_endpoint` (`log_ratio`, `binary_or`, `not_evaluated`), `rule_beta`, `rule_p_hc4`, `r2_rule`, `r2_best_single`, `r2_additive`, `delta_r2_inter`
6. **Approximate analytical a priori power feasibility (no post-hoc power):** `mde_80`, `mde_unit`, `apriori_pwr_mod`, `apriori_pwr_mid`, `apriori_pwr_lg`

---

## Repository Contents

- `interaudit/` — Core Python package (`core.py`, `perm.py`, `kernel.py`, `audit.py`, `power.py`, `cli.py`)
- `tests/` — Exact dense linear-algebra, regression smoke tests (`N=40`/`N=25`), determinism, independent raw/driver testability gates, `L3b` leverage guard + `l3b_mode` (`both`/`p2_literal`/`a_only`, mixed orientations, 0-col `NaN`, validation) + positive `L3b_p_gt_05` flag, direct rule endpoints with gate-independent `r2_best_single`/`r2_additive`, and pruning unit tests (`test_interaudit.py`, 13/13 passing)
- `examples/` — Toy pharmacogenomic ablation dataset (`toy_ablation_demo.csv`) and Protocol v2 quickstart (`quickstart.py`)
- `data/claims_catalog.csv` — Curated catalog of 54 published combinatorial claims (22 peer-reviewed studies, 2008–2021) with `claim_class`, `faithful_tier`, `source_locator`, and screen-specific drug match tiers
- `data/external/SOURCES.txt` — Download URLs and MD5 checksums for public third-party archives (Sanger CMP, GDSC1, CTRPv2, DepMap 24Q4 `OmicsSignatures_24Q4.csv`, CCLE annotations)
- `reports/` — Locked pre-specified simulation protocol (`WO-N06_prespecified_protocol.md`), locked Protocol v2 audit plan (`WO-N06_protocol_v2_audit.md`), PRISMA screening log (`literature_screening.md`), and Supplementary Information (`supplementary_information_NARGAB.md`)
- `results/` — Complete numerical outputs of Step 1/1b (`n39/`, `n40/`, including `part1b_A1_real_designs.csv`), clean M2/M3 (`n41/`), fair-default CRAN R benchmark (`n32/named_r/`, including shard-invariant `gl_seed`/`hn_seed` `manifest.csv`), Protocol v2 4-screen audit (`n33/`, including `audit_genotype_contrasts.csv`, `audit_l3b_aonly_vs_both.csv`, `audit_prefilter_excluded.csv`, `audit_pure_union_sensitivity.csv`, and `audit_c45_drug_sensitivity.csv`), a priori Power Atlas (`n34/`), and scalability benchmark (`n37/`)
- `results/tables/` & `figures/` — Manuscript Tables 1–4 (including Table 3B), Supplementary Tables S1–S2 and S5–S6, Figures 1–5, and Supplementary Figure S1
- `scripts/` — Analysis pipelines (`n31`–`n37`, `n39`–`n42`, including `n33_l3b_aonly_sensitivity.py`). The `n38_artwork.py` layout uses the saved results; the document build is separate from the scientific workflow.

---

## Third-Party Reproduction Guide

- **Reference Environment:** Python `3.12.4` (CI verified on `3.10`, `3.11`, `3.12`), `numpy 1.26.4`, `scipy 1.13.1`, `pandas 2.2.2`, `matplotlib 3.8.4`, `pyarrow 14.0.2`, `openpyxl 3.1.2`, `tabulate 0.9.0`, `pytest 7.4.4`, `pandoc 3.13`; CRAN R benchmark (`n32_named_r.R` only): `R 4.3.3`, `glinternet 1.0.13`, `hierNet 1.10.1`.
- **Portable Configuration:** All scripts resolve the project root dynamically (`INTERAUDIT_ROOT` optional) and locate raw third-party datasets via `INTERAUDIT_DATA_ROOT`, `INTERAUDIT_EXTERNAL_DIR`, `INTERAUDIT_N31_DIR`, `INTERAUDIT_R_LIBS`, and `PANDOC_BIN`.
- **Tier A — Direct from Archived `results/` CSVs (Fresh Clone, Zero Raw Data/Bundles Required):**
  ```bash
  pip install -e ".[dev,figures,benchmarks]"   # installs pytest, matplotlib, tabulate, joblib, pyarrow, openpyxl (pip install -e . installs core package/CLI only)
  pytest tests/test_interaudit.py              # 13/13 unit tests PASS
  python examples/quickstart.py                # End-to-end Protocol v2 + M5 + scan demo
  python scripts/n36_make_tables.py            # Regenerate all 14 tables (1-4, 3B, S1, S2A-B, S5-S6)
  python scripts/n35_make_figures.py           # Regenerate Figures 1-5 from results/
  python scripts/n38_artwork.py                # Print versions, including S1, in submission/artwork/
  ```
- **Tier B — Cache-Reuse Simulation Reproduction:** With a local `results/n32/sim_bundle.npz` (7.2 MB, built in Tier C), run `n32_named_r.py`, `n39`, `n40`, `n41`, `n37`. Rerunning the separate `n07` check requires its original `results/n07/bundle.npz` (347 MB) and `datasets.csv`. Neither matrix bundle is part of the software ZIP. Without the `n07` bundle, `n40` skips this block and `n35`/`n36` read the archived `results/n40/part1b_C_n07_*.csv` directly.
- **Tier C — Rebuild from External Raw Archives (Empty Cache, `--force-rebuild`):** Stage raw archives (`data/external/SOURCES.txt` + DepMap 26Q3 raw CSVs, GENCODE v38 GTF `gencode.v38.annotation.gtf.gz`, GDSC2 XLSX, and PRISM 25Q2 raw CSVs under `INTERAUDIT_DATA_ROOT`; `n31`/`n32`/`n33` support raw DepMap/PRISM CSVs directly without requiring pre-built `processed/*.parquet`), then run `n31_build_store.py` → `n32_benchmark.py bundle --force-rebuild` → `n32_named_r.py` → `n39` → `n40` (see Tier B for the independent `n07` inputs) → `n41` → `n33_audit.py` & `n33_l3b_aonly_sensitivity.py` → `n42_real_design_and_contrasts.py` → `n34_power_atlas.py` & `n37_supp_scalability.py` → `n36` → `n35`. See `reports/supplementary_information_NARGAB.md` (Section S4) for exact input paths and file schemas.

---

## Citation & Archival

This snapshot is version **1.0.0**. [Zenodo 10.5281/zenodo.25374040](https://doi.org/10.5281/zenodo.25374040) identifies **0.1.0**, not the analysis version in Supplementary Software S1. If you use `interaudit` or the four-screen audit catalog (`data/claims_catalog.csv`), please cite:

> Kang J, Choi J. *Diagnostic Stress-Testing and Four-Screen Audit of Combinatorial Pharmacogenomic Interactions.* Manuscript (2026). Software: [interaudit](https://github.com/juwonk-yonsei/interaudit), version 1.0.0.
