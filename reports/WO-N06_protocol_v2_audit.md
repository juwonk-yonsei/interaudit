# WO-N06 Pre-Specified Audit Protocol v2 (Locked Before Step 2 Execution)

- **Date locked:** 2026-12-18 (immediately after Step 1b `n40_step1b_refinements.py` completion; BEFORE editing `interaudit/audit.py`, `data/claims_catalog.csv`, or running `scripts/n33_audit.py`)
- **Supersedes:** Audit rules in `reports/WO-N06_prespecified_protocol.md` (which locked Step 1 simulations; this document locks the Step 2 multi-cohort audit protocol based strictly on Step 1 + Step 1b simulation evidence, without inspecting post-edit audit p-values).
- **Target framing:** **Branch B** (*NAR Genomics and Bioinformatics* — Diagnostic Audit, Methodological Stress-Test & Multi-Cohort Resource Paper).

---

## 1. Evidence Basis from Step 1 & Step 1b (`results/n39`, `results/n40`)
From `n40_step1b_refinements.py` (`N = 5,000` analytic replications, `N = 2,000` resampling replications at `B = 499`, Wilson 95% CI width `±0.006` near `α = 0.05`):
1. **Binary × binary heteroscedastic size (`1b-A1`, 49 cells across `n11 ∈ {5,8,10,12,15,20,30}` × 7 variance regimes up to 16× variance ratio):**
   - `HC4` (Cribari-Neto 2004, `δ_i = min(4, n h_ii / k)`) is the **only** method controlling Type-I error `≤ 0.058` across all 49 cells (`0.043–0.053` under 16× double-mutant heteroscedasticity `het_11_v16`), at a quantified homoscedastic small-cell power cost (`-14.2 pp` at `n11 = 5`, `-9.3 pp` at `n11 = 8`, `-4.6 pp` at `n11 = 12`, `-3.4 pp` at `n11 = 15`, `≤ 1.1 pp` at `n11 ≥ 20` vs `HC3`), while still providing `+6.4 pp` to `+14.3 pp` higher power than legacy `lineage × A` stratified FL (`strat_fl_hc3`).
   - Restricted Wild Bootstrap (`Webb 6-point`, HC3-studentized) fails at `n11 = 5` (`0.096` under `het_11_v16`, reproducing MacKinnon & Webb 2017/2018) and stabilizes cleanly at `n11 ≥ 12` (`0.048–0.056`).
   - `HC2 + Bell–McCaffrey` (`ν_BM`) is mildly liberal at `n11 = 5–10` under `16×` variance ratio (`0.068–0.079`) and stabilizes at `n11 ≥ 12` (`0.052–0.062`).
   - Unstudentized within-lineage Freedman–Lane (`lin_strat_fl`) fails asymptotically under heteroscedasticity (`0.148` at `n11 = 30`), confirming Janssen (1997) and DiCiccio–Romano (2017) (not to be misattributed to Winkler et al. 2014).
2. **Unsupervised (`y`-free) `Z`-neighbor RCS (`1b-B`):**
   - Selecting top-3 `Z`-correlation neighbors of `A, B` (strictly independent of `y`, zero post-selection inference leakage) and including their RCS(4) bases controls M1 hub confounding (`0.050–0.068`) when `|r| ≥ 0.65`, while honestly retaining residual inflation (`0.078–0.092` vs naive `0.180–0.280`) when confounders sit outside the top-3 correlation neighborhood (`|r| ∈ [0.30, 0.50]`).

---

## 2. Locked Primary Inference Rule (Applied Uniformly to ALL Claims)

**Zero post-hoc engine switching:** every testable `(claim × cohort × metric × scope)` evaluation is adjudicated by the exact same primary rule below.

### 2.1 Sample & Lineage Pre-Processing
- **Rare-lineage & sparse-indicator collapsing (`min_lineage_n = 5`):** Within each evaluation sample, any `OncotreeLineage` with `< 5` cell lines is merged into `"Other_rare"` (and if `"Other_rare"` itself has `< 5` cell lines, it is merged into the smallest remaining valid lineage). Likewise, sparse binary nuisance indicators (`miss_tmb`, `miss_msi`, `msi > 20`, and rare `Sex` categories) are included only when `5 <= count <= n - 5`, and right-skewed `MSIScore` is transformed via `log1p(MSI)` on the same scale as `log1p(TMB)` (strictly `y`-free covariate normalization) to prevent single-cell leverage spikes (`h_ii -> 1.0`) from destabilizing HC4 weights `(1 - h_ii)^(-delta)`.

### 2.2 Explicit `n11` Feasibility Tiering (Binary × Binary Claims)
- **Tier 0 — `untestable_sparse` (`n11 < 5`, or `min(n00, n01, n10, n11) < 5`):** Excluded from statistical refutation counts and reported transparently as **"Not testable / Sparse (`n11 < 5`)"**. Rationale: `HC4` calibration in Step 1b was established down to `n11 = 5`, and `drop-3` leave-3-out stability is undefined when `n11 ≤ 4`.
  - For binary × continuous claims: require `min(n_carrier, n - n_carrier) ≥ 10`.
  - For continuous × continuous claims: require `n ≥ 25`.
- **Tier 1 — `low_n11_hc4_only` (`5 ≤ n11 < 12`):** Evaluated by **primary `HC4`** (which maintains `≤ 0.049` Type-I error at `N = 5,000` even under 16× variance ratio), **explicitly flagged `low_n11`** because resampling (`WB-Webb6`) and `HC2-BM` lose worst-case calibration below `n11 = 12` and statistical power is restricted to large effects (`Δ* ≥ 1.1–1.5 SD`).
- **Tier 2 — `full_powered` (`n11 ≥ 12`, or non-binary×binary claims meeting sample floor):** Full primary `HC4` inference + calibrated sensitivity agreement across `WB-Webb6` and `HC2-BM`.

### 2.3 Primary Survival Definition & Disaggregated Step Attribution
To eliminate the v1 attribution bugs (skipping `L1` on `driver_depleted` rows; bundling `HC3` and `drop-3` into one opaque `L4` bucket):

1. **Dual Baseline (`L0_naive` and `L0_faithful`):**
   - `L0_naive`: Unadjusted OLS on `all_nonsyn` mutations (measures worst-case unadjusted screen inflation).
   - `L0_faithful`: Matches each claim's original paper mutation curation tier (`driver/hotspot` vs `all_nonsyn` vs `continuous`) and original lineage scope (with explicit `source_locator` citation in `data/claims_catalog.csv`).
   - Primary attrition accounting is reported for **both** `L0_naive` and `L0_faithful`, and separately for **`interaction_claim`** (`AND`, `product`, `mut_x_lineage`) vs **`predictive_rule`** (`OR`, `ratio`, which are additive/saturating predictive rules rather than claimed multiplicative epistasis).
2. **Strictly Sequential Monotonic Ladder (`L0 → L1 → L2 → L3 → L4`):**
   - `L1_lineage`: `+ Lineage fixed effects` (rare lineages collapsed at `min_lineage_n = 5`). **Evaluated strictly BEFORE switching to driver mutations** so `L1` failures are NEVER misattributed to `L2`.
   - `L2_confounders_driver`: `+ log1p(TMB) + MSI + donor Sex + chrY_expr + driver curation`.
     - If an evaluation *passed* `L1` (`L1_sig = True`) and switching from `all_nonsyn` to curated `driver` drops `n11 < 5`, it is classified explicitly as **`L2_driver_depleted`** (separated cleanly from statistical refutation on testable samples).
     - If an evaluation already failed `L1`, its collapse step is **`L1_lineage`**, regardless of subsequent driver depletion.
   - `L3_nonlinear_mains`: `+ RCS(4)` (3 basis columns per continuous feature) for nonlinear main-effect control (M1).
     - Also compute sensitivity column `L3_znbr3_p_hc4` using **unsupervised (`y`-free) top-3 `Z`-neighbor RCS(4)** for continuous expression claims.
   - `L4_het_hc4` (**LOCKED PRIMARY TEST**): Cribari-Neto **`HC4` two-sided \(t\)-test** (`p_hc4 <= 0.05` AND `sign(t_hc4) == expected_sign` when `expected_sign ∈ {-1, +1}`).
3. **Uniform Pre-Specified Sensitivity & Robustness Columns (Reported for EVERY Testable Evaluation — NEVER Cherry-Picked to Override `L4_het_hc4`):**
   - **Outlier stability (`L4_drop3`):** Leave-top-3-`|DFBETA|`-out refit `HC4` `t` and `p` (`t_drop3_hc4`, `p_drop3_hc4`), plus OLS `t_drop3`. Flagged `outlier_fragile` if `p_drop3_hc4 > 0.05` or sign flips. Reported cleanly separate from `L4_het_hc4` so reviewers can see exact HC4 vs drop-3 attribution!
   - **Heteroscedastic sensitivity 1 (`WB-Webb6`):** Restricted Wild Bootstrap with Webb 6-point weights and HC3 studentization (`B = 9,999`, deterministic `zlib.crc32` seed).
   - **Heteroscedastic sensitivity 2 (`HC2-BM` & `HC3`):** Exact Bell–McCaffrey effective-df `HC2-BM` `p`-value and `HC3` `p`-value.
   - **Scale sensitivity (`rank-INT`):** Blom rank-INT transformed response tested by `HC4` (`L4_int_p_hc4`).
   - **Uniform Nuisance Interaction Check (`L3b_driver_x_lineage`):** Applied **identically to ALL pan-cancer claims with a binary driver feature** (NOT selectively on C10/C44!): adds `(binary_driver × lineage)` fixed-effect interactions (`A × lineage` when `A` is binary and `B` is not `lin:*`; plus `B × lineage` when `B` is binary and `A` is continuous) to test whether a pan-cancer interaction is actually masked `driver × lineage` heterogeneity (e.g., *BRAF* in Skin vs Bowel). **Leverage-hygiene implementation rule (strictly matching §2.1):** each candidate `(driver × lineage)` indicator requires `>= 5` carriers AND `>= 5` non-carriers within that lineage AND is sequentially retained only if the full design `[Q3b, inter_d]` keeps `max_leverage < 0.99` (preventing hidden cell-collinear leverage-1 singletons such as `C42` where `n01 = 0` inside Skin leaves 1 external double-mutant). Report `L3b_beta_ratio`, `L3b_se_inflation`, `L3b_mde_80`, and `L3b_max_leverage` alongside `L3b_p_hc4` to separate true effect attenuation from collinearity-driven SE inflation.
   - **Effect sizes & 95% CIs:** `beta`, `se_hc4`, `ci95_lo`, `ci95_hi`, `partial_r`, `delta_r2_inter`, `r2_best_single`, `r2_additive`, `r2_rule`, `r2_full`.
   - **A priori detectable effect (NO post-hoc observed power — Hoenig & Heisey 2001):** For every evaluation, compute exact **minimum detectable effect at 80% power (`α = 0.05`)**: `mde_delta_sd` (in residual SD units for binary×binary, given actual `n00, n01, n10, n11` and observed variance ratio) and `mde_partial_r` (for continuous/mixed), plus a priori power at **pre-specified benchmark effect sizes** (`Δ = 0.5 SD`, `Δ = 1.0 SD` for binary×binary; `|r| = 0.10, 0.15, 0.20` for continuous).
   - **Audit-level multiplicity control:** Compute Benjamini–Hochberg `q_audit` across all testable primary-AUC evaluations (`pan` and `lineage-restricted` separately, and within `interaction_claim` vs `predictive_rule`).

---

## 3. Catalog Hygiene & Replication Accounting Rules (Locked)
1. **`C34` deduplication:** Remove `AFATINIB` from `drug_gdsc1` and `drug_gdsc2` in `C34` (which duplicated `C18`); evaluate `C34` strictly on `NERATINIB` (`CTRP`, `PRISM`).
2. **Exact vs Synonym vs Class-Proxy drug tagging:** Add `drug_match_gdsc1`, `drug_match_gdsc2`, `drug_match_ctrp`, `drug_match_prism` (`exact`, `synonym`, `class_proxy`, `none`) and report **exact/synonym replication** separately from **class-proxy** evaluations. Use `PLX 4720` in PRISM for `C33` and `C43` (where the original papers tested PLX-4720 and `PLX 4720` is directly profiled in PRISM!).
3. **Directional polarity (`expected_sign`):** Lock exact original-paper directions for `C17` (`+1`), `C45` (`+1` for attenuation residual, tagged `predictive_rule`), `C46a` (`+1`, tagged `predictive_rule`), `C46b` (`+1`, tagged `predictive_rule`), `C48` (`+1`). Zero lenient `0` wildcards among testable claims.
4. **Cross-assay terminology:** Because GDSC1/GDSC2/CTRPv2/PRISM share overlapping DepMap/CMP cell lines and harmonized genomic annotations, multi-cohort survival is strictly described as **"cross-screen / multi-assay replication"** (reporting exact cell-line overlap Jaccard/counts across screens), never as independent patient/sample replication.
5. **Metadata fixes:** Correct CGIdb authorship (`Han Y et al., 2019`, DOI `10.1016/j.omtn.2019.07.003`), add explicit `source_locator` (`Table/Figure/Section`) and `claim_class` (`interaction_claim` vs `predictive_rule`) + `faithful_tier` (`driver` vs `all_nonsyn` vs `continuous`) for every row in `data/claims_catalog.csv`.
