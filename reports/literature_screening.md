# Systematic Literature Screening Protocol & Published Claims Catalog (WO-N06 / Protocol v2)

## 1. Objective & Scope
To construct a reproducible, non-cherry-picked benchmark catalog of published combinatorial and interaction drug-response biomarker claims reported on cancer cell-line pharmacogenomics panels (GDSC1/2, CCLE, CTRPv1/2, NCI-60, or focused panels subsequently generalized to pan-cancer panels), and to audit each claim across **both its original discovery screen** (where available) and **external cross-screen cohorts** (GDSC1, GDSC2, CTRPv2, PRISM 25Q2; sharing overlapping DepMap/CMP cell lines and harmonized genomic annotations) using the locked Protocol v2 nested ablation ladder (`reports/WO-N06_protocol_v2_audit.md`).

## 2. Search Strategy (PRISMA-Style Protocol)
Literature identification combined three complementary, reproducible streams executed prior to multi-cohort auditing (18 Dec 2026):

1. **Automated EuropePMC API Queries**:
   - *Query A (broad pharmacogenomics combinatorial/epistasis)*:
     `("GDSC" OR "CCLE" OR "CTRP" OR "PRISM" OR "cell line panel") AND ("drug sensitivity" OR "drug response") AND ("combinatorial biomarker" OR "Boolean logic" OR "synthetic cytotoxicity" OR "gene-gene interaction" OR "co-mutation" OR "epistasis" OR "genetic interaction")` → **781 records**.
   - *Query B (targeted TITLE/ABSTRACT)*:
     `TITLE_ABS:("cancer cell line" OR "GDSC" OR "CCLE" OR "CTRP") AND TITLE_ABS:("drug sensitivity" OR "drug response") AND TITLE_ABS:("Boolean" OR "combinatorial biomarker" OR "synthetic cytotoxicity" OR "gene-gene interaction" OR "genetic interaction" OR "co-mutation" OR "double mutant")` → **11 records** (high-precision core hits including Lee JH et al. 2021, Lenhof et al. 2021).
   - *Query C (citation & method-specific expansion)*:
     `"LOBICO" AND "GDSC" AND "Boolean"` (**6 records**; identified Lenhof et al. 2021 MERIDA and Kim et al. 2020 NETPHIX) and `"CGIdb"` (**8 records**; identified Han Y et al. 2019 *Mol Ther Nucleic Acids*, DOI `10.1016/j.omtn.2019.07.003`).
2. **Foundational Pharmacogenomics & Mechanistic Anchor Papers**:
   - Flagship cell-line resource papers reporting explicit 2-feature combinatorial rules or mutation × lineage / mutation × expression interactions (Barretina et al. 2012 *Nature*; Basu et al. 2013 *Cell*; Iorio et al. 2016 *Cell*; Rajapakse et al. 2018 *iScience*; Goncalves et al. 2020 *Mol Syst Biol*).
   - Canonical mechanistic co-alteration & bypass-resistance biomarker studies frequently cited as positive benchmarks in cell-line pharmacogenomics (Eichhorn et al. 2008; Wee et al. 2009; Ihle et al. 2009; Di Nicolantonio et al. 2010; Johannessen et al. 2010; Paraiso et al. 2011; Prahallad et al. 2012; Konieczkowski et al. 2014; Skoulidis et al. 2015; Punnoose et al. 2016).

## 3. Inclusion, Exclusion, and Deduplication Criteria
**Included** if a peer-reviewed paper reported:
1. A named small-molecule oncology drug profiled in at least one of GDSC1, GDSC2, CTRPv2, or PRISM 25Q2 (with every cohort drug explicitly tagged as `exact`, `synonym`, or `class_proxy` in `data/claims_catalog.csv`; **explicit mechanistic-anchor exception:** `C39` [Ihle et al. 2009, original pan-PI3K inhibitor PX-866, absent from all four public screens] was retained as an explicit `class_proxy` mechanistic anchor mapped to pan-PI3K inhibitor pictilisib/GDC-0941 across all four screens, and an explicit `C39`-excluded sensitivity is reported in Table 3 [`23/111 = 20.7%` pan-cancer HC4 survival vs. `24/115 = 20.9%`]);
2. Two explicit molecular features (somatic mutation, copy-number alteration, mRNA expression, CRISPR dependency, or tissue lineage) combined via a two-feature rule (`AND`, `OR`, multiplicative `product`, expression `ratio`, or `mut_x_lineage`), backed by an explicit original-paper `source_locator` (Figure/Table citation);
3. A verifiable directional claim (`expected_sign ∈ {-1, +1}` locked for all 52 testable claims; zero undirected `0` wildcards).

**Deduplication & Structural Separation (Protocol v2)**:
- **C34 (Basu et al. 2013, Neratinib):** Evaluated strictly on `NERATINIB` in CTRPv2 and PRISM (`exact`); GDSC1/2 `AFATINIB` proxy mappings were removed so C34 never duplicates C18 (`EGFR × Lung` on Afatinib).
- **C33 & C43 (PLX-4720):** Mapped directly to `PLX 4720` (`exact`) in PRISM 25Q2.
- **Claim-class separation:** `interaction_claim` (40 testable claims: `AND`, `product`, `mut_x_lineage`) is analyzed separately from `predictive_rule` (12 testable claims: `OR`, `ratio`, evaluated for both additive/rule predictive gain and non-additive residual without straw-manning additive log-ratios or pathway unions as multiplicative epistasis).
- **Dual L0 baseline:** Every claim carries an explicit `faithful_tier` (`driver`, `all_nonsyn`, or `continuous`) matching its original paper's feature curation, audited alongside `L0_naive`.

**Excluded** (documented transparently):
- Pure drug–drug synergy studies (two drugs × one biomarker rather than two biomarkers × one drug);
- Black-box multi-omic deep learning or ≥3-feature composite rules without a reportable pairwise contrast (e.g., Lenhof et al. 2021 MERIDA, PMID 34352075 — screened from full text PMC8570817);
- Claims whose molecular feature is absent from harmonized Sanger CMP / DepMap 26Q3 matrices:
  - **C04** (Knijnenburg et al. 2016, Selumetinib: `EWS-FLI1` fusion — fusion calls absent from harmonized WES/CN/expression matrices);
  - **C24** (Lee JH et al. 2021, Paclitaxel: `TP53 × PRY` — `PRY` is a multicopy ampliconic Y-chromosome gene removed from modern Sanger CMP 2024 and DepMap 26Q3 WES pipelines; explicitly retained in the catalog and Discussion as a direct real-world example of Mechanism M3 sex-chromosome artifact).

## 4. Final Catalog Summary (`data/claims_catalog.csv`)
- **Total peer-reviewed papers included**: **22** (published 2008–2021, all DOIs and authors verified, including Han Y et al. 2019 for CGIdb).
- **Total cataloged claims**: **54** rows (C01–C53 with C46 split into C46a `BCL2:MCL1` and C46b `BCL2:BCL2L1`).
- **Testable claims**: **52** (2 documented exclusions: C04, C24).
- **Claim classes & logic types among 52 testable claims**:
  - `interaction_claim` (**40**): `AND` (including `AND-NOT` resistance modifiers): **29**; `product`: **7**; `mut_x_lineage`: **4**.
  - `predictive_rule` (**12**): `OR` (pathway union / saturation): **9**; `ratio` (expression ratios evaluated for both additive log-ratio `R²` and non-additive residual `ΔR²`): **3**.
- **Faithful L0 original mutation tiers among 52 testable claims**: `driver` (**34**), `all_nonsyn` (**10**), `continuous` (**8**).
- **Lineage scope preservation**: 13 claims with lineage-specific discovery contexts (`Skin` 4, `Skin|Bowel` 3, `Breast` 2, `Lymphoid|Myeloid` 2, `Head and Neck` 1, `Lung` 1) are audited in **both** pan-cancer and exact lineage-restricted sub-analyses (plus `Skin`-only for `Skin|Bowel` claims).
- **Total `(claim × cohort × metric × scope)` Protocol v2 audit evaluations executed**: **444** (200 pan-cancer primary AUC, 58 lineage-restricted primary AUC, plus 186 secondary IC50 evaluations across GDSC1, GDSC2, and PRISM).
