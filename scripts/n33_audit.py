#!/usr/bin/env python3
"""Multi-cohort Protocol v2 nested ablation audit of published combinatorial claims (WO-N06).

Implements locked `reports/WO-N06_protocol_v2_audit.md`:
  - Primary test (applied uniformly to ALL claims): Cribari-Neto HC4 (p_hc4 <= 0.05 in expected direction)
  - Rare-lineage collapsing (min_lineage_n = 5) eliminating singleton leverage (h_i = 1) degeneracy
  - Explicit count-feasibility tiers (with independent raw/driver gating):
      * four-cell < 5 (or mixed < 10 per level, or n < 25): untestable_sparse / driver_depleted
      * 5 <= n11 < 12: low_n11_hc4_only (HC4 empirically <= 0.058 across all 49 tested cells up to 16x; flagged underpowered)
      * n11 >= 12 (or continuous/mixed): full_powered (administrative count-feasibility tier; Webb-6 stabilizes from n11 >= 8 and HC3/HC2-BM by n11 >= 15 under 16x het_11)
  - Dual L0 baselines: L0_naive (all_nonsyn) + L0_faithful (original paper tier)
  - Strictly sequential attribution: L1 (lineage) evaluated BEFORE L2 (driver curation)
  - Disaggregated sensitivities: Webb6 Wild Bootstrap (B=9,999), HC2-BM, HC3, drop-3 HC4,
    rank-INT HC4, uniform L3b (binary_driver x lineage FE), and unsupervised top-3 Z-neighbor RCS
  - Strictly a priori MDE (80% power) and pre-specified benchmark power (NO post-hoc observed power)
  - Audit-level Benjamini-Hochberg FDR (q_audit) and 4-screen cell-line overlap matrix
  - Clean separation of interaction_claim (AND/product/mut_x_lineage) vs predictive_rule (OR/ratio)
    and exact/synonym vs class_proxy drug matches

Usage:
  python scripts/n33_audit.py [n_jobs]
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("INTERAUDIT_ROOT", Path(__file__).resolve().parent.parent))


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
N31 = Path(os.environ.get("INTERAUDIT_N31_DIR", ROOT / "results" / "n31"))
OUT = ROOT / "results" / "n33"
CATALOG = ROOT / "data" / "claims_catalog.csv"

sys.path.insert(0, str(ROOT))
from interaudit.audit import _bh_fdr, run_ablation_ladder
from interaudit.core import deterministic_seed

B_PERM = 9999


class OmicsStore:
    """Harmonized multi-omics feature builder supporting all_nonsyn, driver, and Z-neighbor expression."""

    def __init__(self, needed_specs: set[str], n_z_expr: int = 500):
        meta = pd.read_parquet(N31 / "models.parquet")
        if "ModelID" in meta.columns:
            meta = meta.set_index("ModelID")
        self.meta = meta
        self.models = self.meta.index

        expr_genes, cn_genes, crispr_genes = set(), set(), set()
        for spec in needed_specs:
            for part in spec.split("|"):
                if ":" not in part:
                    continue
                k, g = part.split(":", 1)
                if k == "expr":
                    expr_genes.add(g)
                elif k in ("amp", "del", "loss"):
                    cn_genes.add(g)
                elif k == "crispr":
                    crispr_genes.add(g)

        # 1. CMP all_nonsyn + cancer_driver
        cmp = np.load(N31 / "cmp_mutations.npz", allow_pickle=True)
        self.cmp_m2i = {m: i for i, m in enumerate(cmp["models"])}
        self.cmp_g2i = {g: j for j, g in enumerate(cmp["genes"])}
        self.cmp_ns = cmp["all_nonsyn"]
        self.cmp_drv = cmp["cancer_driver"]

        # 2. DepMap Hotspot + Damaging
        dep = np.load(N31 / "depmap_mutations.npz", allow_pickle=True)
        self.dep_m2i = {m: i for i, m in enumerate(dep["models"])}
        self.dep_g2i = {g: j for j, g in enumerate(dep["genes"])}
        self.dep_hot = dep["hotspot"]
        self.dep_dam = dep["damaging"]

        # 3. Expression (log2 TPM+1): target genes + top-500 variable genes for unsupervised Z-neighbor RCS
        expr_parq = Q1 / "processed/expr_default.parquet"
        if expr_parq.exists():
            expr_raw = pd.read_parquet(expr_parq)
        else:
            raw_expr = Q1 / "raw/depmap/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
            if not raw_expr.exists():
                raise FileNotFoundError(f"Missing expression input: {expr_parq} or {raw_expr}")
            df_e = pd.read_csv(raw_expr, low_memory=False)
            if "IsDefaultEntryForModel" in df_e.columns:
                df_e = df_e[df_e["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
            df_e = df_e.drop_duplicates("ModelID").set_index("ModelID")
            drop_meta = {"Unnamed: 0", "SequencingID", "ModelConditionID", "IsDefaultEntryForMC", "IsDefaultEntryForModel"}
            expr_raw = df_e[[c for c in df_e.columns if c not in drop_meta]].apply(pd.to_numeric, errors="coerce")
        e_map = {c.split(" (")[0].strip(): c for c in expr_raw.columns}
        keep_e = [e_map[g] for g in sorted(expr_genes) if g in e_map]
        self.expr = expr_raw[keep_e].copy()
        self.expr.columns = [c.split(" (")[0].strip() for c in self.expr.columns]
        self.expr = self.expr.reindex(self.models)

        expr_aligned = expr_raw.reindex(self.models)
        var_top = expr_aligned.var(axis=0, skipna=True).nlargest(n_z_expr).index.tolist()
        self.z_expr = expr_aligned[var_top].copy()
        # Median-impute rare missing expression values inside Z pool
        self.z_expr = self.z_expr.fillna(self.z_expr.median(axis=0))

        # 4. Copy number (relative WGS CN)
        cn_path = Q1 / "raw/depmap/OmicsCNGeneWGS.csv"
        cn_hdr = pd.read_csv(cn_path, nrows=0).columns
        c_map = {c.split(" (")[0].strip(): c for c in cn_hdr if " (" in c}
        keep_c = [c_map[g] for g in sorted(cn_genes) if g in c_map]
        cn_df = pd.read_csv(cn_path, usecols=["ModelID", "IsDefaultEntryForModel"] + keep_c, low_memory=False)
        cn_df = cn_df[cn_df["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
        cn_df = cn_df.drop_duplicates("ModelID").set_index("ModelID").drop(columns=["IsDefaultEntryForModel"])
        cn_df.columns = [c.split(" (")[0].strip() for c in cn_df.columns]
        self.cn = cn_df.reindex(self.models)

        # 5. CRISPR Gene Effect
        cr_path = Q1 / "raw/depmap/CRISPRGeneEffect.csv"
        cr_hdr = pd.read_csv(cr_path, nrows=0).columns
        cr_map = {c.split(" (")[0].strip(): c for c in cr_hdr if " (" in c}
        keep_cr = [cr_map[g] for g in sorted(crispr_genes) if g in cr_map]
        id_col = cr_hdr[0]
        cr_df = pd.read_csv(cr_path, usecols=[id_col] + keep_cr, low_memory=False).rename(columns={id_col: "ModelID"})
        cr_df = cr_df.drop_duplicates("ModelID").set_index("ModelID")
        cr_df.columns = [c.split(" (")[0].strip() for c in cr_df.columns]
        self.crispr = cr_df.reindex(self.models)

    def _one_mut(self, kind: str, gene: str, tier: str, ignore_cmp_gene_block: bool = False) -> pd.Series:
        vals = np.full(len(self.models), np.nan, dtype=np.float64)
        c_gi = self.cmp_g2i.get(gene, -1)
        d_gi = self.dep_g2i.get(gene, -1)
        cmp_drv_total = int(self.cmp_drv[:, c_gi].sum()) if c_gi >= 0 else 0

        for idx, mid in enumerate(self.models):
            ci = self.cmp_m2i.get(mid, -1)
            di = self.dep_m2i.get(mid, -1)
            if tier == "all_nonsyn":
                if ci >= 0:
                    vals[idx] = float(self.cmp_ns[ci, c_gi] > 0) if c_gi >= 0 else 0.0
                elif di >= 0:
                    h = (self.dep_hot[di, d_gi] > 0) if d_gi >= 0 else False
                    d = (self.dep_dam[di, d_gi] > 0) if d_gi >= 0 else False
                    vals[idx] = float(h or d)
            else:
                if kind == "hot":
                    if di >= 0 and d_gi >= 0:
                        vals[idx] = float(self.dep_hot[di, d_gi] > 0)
                    elif ci >= 0 and c_gi >= 0:
                        vals[idx] = float(self.cmp_drv[ci, c_gi] > 0)
                    elif di >= 0 or ci >= 0:
                        vals[idx] = 0.0
                else:
                    if (not ignore_cmp_gene_block) and cmp_drv_total == 0:
                        if ci >= 0 or di >= 0:
                            vals[idx] = 0.0
                    else:
                        if ci >= 0 and c_gi >= 0:
                            v = self.cmp_drv[ci, c_gi] > 0
                            if di >= 0 and d_gi >= 0:
                                v = v or (self.dep_hot[di, d_gi] > 0) or (self.dep_dam[di, d_gi] > 0)
                            vals[idx] = float(v)
                        elif di >= 0 and d_gi >= 0:
                            vals[idx] = float((self.dep_hot[di, d_gi] > 0) or (self.dep_dam[di, d_gi] > 0))
                        elif ci >= 0 or di >= 0:
                            vals[idx] = 0.0
        return pd.Series(vals, index=self.models)

    def get_feature(self, spec: str, ignore_cmp_gene_block: bool = False) -> tuple[pd.Series, pd.Series, bool]:
        parts = spec.split("|")
        if parts[0].startswith("lin:"):
            lins = [parts[0].split(":", 1)[1]] + parts[1:]
            s = self.meta["OncotreeLineage"].isin(lins).astype(float)
            s[self.meta["OncotreeLineage"].isna()] = np.nan
            return s, s.copy(), True

        if len(parts) == 1 and parts[0].startswith(("expr:", "crispr:")):
            k, g = parts[0].split(":", 1)
            s = self.expr[g] if k == "expr" else self.crispr[g]
            return s.astype(float), s.astype(float), False

        raw_list, drv_list = [], []
        for p in parts:
            k, g = p.split(":", 1)
            if k in ("hot", "mut"):
                raw_list.append(self._one_mut(k, g, "all_nonsyn"))
                drv_list.append(self._one_mut(k, g, "driver", ignore_cmp_gene_block=ignore_cmp_gene_block))
            elif k == "amp":
                s = (self.cn[g] >= 3.0).astype(float)
                s[self.cn[g].isna()] = np.nan
                raw_list.append(s)
                drv_list.append(s)
            elif k == "del":
                s = (self.cn[g] < 0.25).astype(float)
                s[self.cn[g].isna()] = np.nan
                raw_list.append(s)
                drv_list.append(s)
            elif k == "loss":
                m_raw = self._one_mut("mut", g, "all_nonsyn")
                m_drv = self._one_mut("mut", g, "driver", ignore_cmp_gene_block=ignore_cmp_gene_block)
                c_del = (self.cn[g] < 0.25).astype(float)
                c_del[self.cn[g].isna()] = np.nan
                raw_list.append(pd.concat([m_raw, c_del], axis=1).max(axis=1))
                drv_list.append(pd.concat([m_drv, c_del], axis=1).max(axis=1))
            else:
                raise ValueError(f"Unknown feature prefix: {p}")

        return pd.concat(raw_list, axis=1).max(axis=1), pd.concat(drv_list, axis=1).max(axis=1), True


# Worker-shared read-only Z_expr matrix (avoids serializing 500 cols per task)
_Z_EXPR_MAT: np.ndarray | None = None
_Z_EXPR_M2I: dict[str, int] | None = None


def _init_worker(z_mat: np.ndarray, z_models: list[str]) -> None:
    global _Z_EXPR_MAT, _Z_EXPR_M2I
    _Z_EXPR_MAT = z_mat
    _Z_EXPR_M2I = {m: i for i, m in enumerate(z_models)}


def _run_task(task: dict) -> dict:
    y = task["y"]
    A_raw = task["A_raw"]
    B_raw = task["B_raw"]
    A_drv = task["A_drv"]
    B_drv = task["B_drv"]
    lin = task["lineage"]
    tmb = task["tmb"]
    msi = task["msi"]
    sex = task["sex"]
    chry = task["chry"]

    chry_imp = np.where(np.isfinite(chry), chry, np.nanmedian(chry) if np.any(np.isfinite(chry)) else 0.0)
    extra_covs = [chry_imp] if np.std(chry_imp) > 1e-8 else None
    logic_arg = task["logic_type"]

    Z_sub = None
    if task["has_expr"] and _Z_EXPR_MAT is not None and _Z_EXPR_M2I is not None:
        idx = [_Z_EXPR_M2I[m] for m in task["model_ids"]]
        Z_sub = _Z_EXPR_MAT[idx]

    rep = run_ablation_ladder(
        y=y,
        A_raw=A_raw,
        B_raw=B_raw,
        a_bin=task["a_bin"],
        b_bin=task["b_bin"],
        lineage=lin,
        A_driver=A_drv,
        B_driver=B_drv,
        tmb=tmb,
        msi=msi,
        sex=sex,
        extra_covs=extra_covs,
        Z_expr=Z_sub,
        logic=logic_arg,
        faithful_tier=task["faithful_tier"],
        expected_sign=task["expected_sign"],
        min_cell=5,
        low_n11_threshold=12,
        min_lineage_n=5,
        B_perm=B_PERM,
        seed=task["seed"],
    )

    # Sensitivity: keep all_nonsyn at L2-L4 (adjusting for TMB/MSI/Sex/RCS + HC4)
    rep_ns = None
    if task["a_bin"] or task["b_bin"]:
        if not (np.array_equal(A_raw, A_drv) and np.array_equal(B_raw, B_drv)):
            rep_ns = run_ablation_ladder(
                y=y,
                A_raw=A_raw,
                B_raw=B_raw,
                a_bin=task["a_bin"],
                b_bin=task["b_bin"],
                lineage=lin,
                A_driver=A_raw,
                B_driver=B_raw,
                tmb=tmb,
                msi=msi,
                sex=sex,
                extra_covs=extra_covs,
                logic=logic_arg,
                faithful_tier="all_nonsyn",
                expected_sign=task["expected_sign"],
                min_cell=5,
                low_n11_threshold=12,
                min_lineage_n=5,
                B_perm=999,
                seed=task["seed"] + 500,
            )

    d = rep.to_dict()
    d.update(
        {
            "claim_id": task["claim_id"],
            "paper": task["paper"],
            "year": task["year"],
            "source_locator": task["source_locator"],
            "discovery_cohort": task["discovery_cohort"],
            "cohort": task["cohort"],
            "metric": task["metric"],
            "role": task["role"],
            "scope": task["scope"],
            "drug": task["drug"],
            "drug_match_type": task["drug_match_type"],
            "claim_class": task["claim_class"],
            "faithful_tier": task["faithful_tier"],
            "logic_type": task["logic_type"],
            "feature_a": task["feature_a"],
            "feature_b": task["feature_b"],
            "expected_sign": task["expected_sign"],
            "risk_mechanisms": task["risk_mechanisms"],
            "L4_nonsyn_tmb_t_hc4": rep_ns.L4_t_hc4 if rep_ns is not None else rep.L4_t_hc4,
            "L4_nonsyn_tmb_p_hc4": rep_ns.L4_p_hc4 if rep_ns is not None else rep.L4_p_hc4,
            "L4_nonsyn_tmb_survived": rep_ns.survived_L4 if rep_ns is not None else rep.survived_L4,
        }
    )
    return d


def _compute_screen_overlap(screens_auc: dict[str, pd.DataFrame]) -> pd.DataFrame:
    names = ["GDSC1", "GDSC2", "CTRP", "PRISM"]
    sets = {k: set(screens_auc[k].dropna(how="all").index) for k in names}
    rows = []
    for a in names:
        for b in names:
            inter = len(sets[a] & sets[b])
            union = len(sets[a] | sets[b])
            rows.append(
                {
                    "screen_a": a,
                    "screen_b": b,
                    "n_a": len(sets[a]),
                    "n_b": len(sets[b]),
                    "n_shared": inter,
                    "jaccard": round(inter / max(union, 1), 4),
                    "pct_of_a": round(100.0 * inter / max(len(sets[a]), 1), 1),
                }
            )
    return pd.DataFrame(rows)


def _add_audit_fdr(df: pd.DataFrame, mask: pd.Series, col_name: str) -> None:
    df[col_name] = np.nan
    sub_idx = df.index[mask & (df["status"] == "ok") & df["L4_p_hc4"].notna()]
    if len(sub_idx) > 0:
        df.loc[sub_idx, col_name] = _bh_fdr(df.loc[sub_idx, "L4_p_hc4"].to_numpy(float))


def main(n_jobs: int = 8) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cat = pd.read_csv(CATALOG)
    testable = cat[cat["testable_status"] == "testable"].copy()
    print(f"[n33-v2] Loaded catalog: {len(cat)} total ({len(testable)} testable: "
          f"{int((testable['claim_class']=='interaction_claim').sum())} interaction_claim, "
          f"{int((testable['claim_class']=='predictive_rule').sum())} predictive_rule)")

    screens = {
        ("GDSC1", "AUC"): pd.read_parquet(N31 / "gdsc1_auc.parquet"),
        ("GDSC1", "LN_IC50"): pd.read_parquet(N31 / "gdsc1_lnic50.parquet"),
        ("GDSC2", "AUC"): pd.read_parquet(N31 / "gdsc2_auc.parquet"),
        ("GDSC2", "LN_IC50"): pd.read_parquet(N31 / "gdsc2_lnic50.parquet"),
        ("CTRP", "AUC"): pd.read_parquet(N31 / "ctrp_auc.parquet"),
        ("PRISM", "AUC"): pd.read_parquet(N31 / "prism_auc.parquet"),
        ("PRISM", "LOG2_IC50"): pd.read_parquet(N31 / "prism_ic50.parquet"),
    }

    overlap_df = _compute_screen_overlap({k: screens[(k, "AUC")] for k in ("GDSC1", "GDSC2", "CTRP", "PRISM")})
    overlap_df.to_csv(OUT / "screen_cell_overlap.csv", index=False)

    needed_specs = set(testable["feature_a"]).union(set(testable["feature_b"]))
    store = OmicsStore(needed_specs, n_z_expr=500)
    meta = store.meta
    feat_cache = {spec: store.get_feature(spec) for spec in needed_specs}
    print(f"[n33-v2] Pre-cached {len(feat_cache)} omics vectors + {store.z_expr.shape[1]}-gene Z pool in {time.time() - t0:.1f}s", flush=True)

    cohort_drug_col = {
        "GDSC1": ("drug_gdsc1", "drug_match_gdsc1"),
        "GDSC2": ("drug_gdsc2", "drug_match_gdsc2"),
        "CTRP": ("drug_ctrp", "drug_match_ctrp"),
        "PRISM": ("drug_prism", "drug_match_prism"),
    }

    tasks = []
    for _, row in testable.iterrows():
        cid = row["claim_id"]
        fa_raw, fa_drv, a_bin = feat_cache[row["feature_a"]]
        fb_raw, fb_drv, b_bin = feat_cache[row["feature_b"]]
        has_expr = str(row["feature_a"]).startswith("expr:") or str(row["feature_b"]).startswith("expr:")
        lin_scope = str(row["lineage_scope"]).strip()

        scopes = [("pan", None)]
        if lin_scope != "pan":
            allowed = [x.strip() for x in lin_scope.split("|")]
            scopes.append((lin_scope, allowed))
            if set(allowed) == {"Skin", "Bowel"}:
                scopes.append(("Skin", ["Skin"]))

        for (cohort, metric), mat in screens.items():
            dcol, mcol = cohort_drug_col[cohort]
            drug = str(row[dcol]).strip() if pd.notna(row[dcol]) else ""
            if not drug or drug not in mat.columns:
                continue
            dmatch = str(row[mcol]).strip() if pd.notna(row[mcol]) else "unknown"
            y_ser = mat[drug].dropna()
            disc = str(row["discovery_cohort"]).strip()
            role = "discovery" if cohort == disc else "external"

            for scope_name, allowed_lins in scopes:
                if row["logic_type"] == "mut_x_lineage" and scope_name != "pan":
                    continue
                common = (
                    y_ser.index.intersection(fa_raw.dropna().index)
                    .intersection(fb_raw.dropna().index)
                    .intersection(meta.index)
                )
                if allowed_lins is not None:
                    common = common[meta.loc[common, "OncotreeLineage"].isin(allowed_lins)]
                if len(common) < 25:
                    continue

                lin_arr = meta.loc[common, "OncotreeLineage"].fillna("Unknown").astype(str).to_numpy()
                if len(np.unique(lin_arr)) < 2:
                    lin_arr = None

                tasks.append(
                    {
                        "claim_id": cid,
                        "paper": row["paper"],
                        "year": int(row["year"]),
                        "source_locator": row["source_locator"],
                        "discovery_cohort": disc,
                        "cohort": cohort,
                        "metric": metric,
                        "role": role,
                        "scope": scope_name,
                        "drug": drug,
                        "drug_match_type": dmatch,
                        "claim_class": row["claim_class"],
                        "faithful_tier": row["faithful_tier"],
                        "logic_type": row["logic_type"],
                        "feature_a": row["feature_a"],
                        "feature_b": row["feature_b"],
                        "expected_sign": int(row["expected_sign"]),
                        "risk_mechanisms": row["risk_mechanisms"],
                        "has_expr": has_expr,
                        "model_ids": list(common),
                        "y": y_ser.loc[common].to_numpy(dtype=np.float64),
                        "A_raw": fa_raw.loc[common].to_numpy(dtype=np.float64),
                        "B_raw": fb_raw.loc[common].to_numpy(dtype=np.float64),
                        "A_drv": fa_drv.loc[common].to_numpy(dtype=np.float64),
                        "B_drv": fb_drv.loc[common].to_numpy(dtype=np.float64),
                        "a_bin": a_bin,
                        "b_bin": b_bin,
                        "lineage": lin_arr,
                        "tmb": meta.loc[common, "TMB_coding_nonsyn"].to_numpy(dtype=np.float64),
                        "msi": meta.loc[common, "MSIScore"].to_numpy(dtype=np.float64),
                        "sex": meta.loc[common, "Sex"].fillna("Unknown").astype(str).to_numpy(),
                        "chry": meta.loc[common, "chrY_expr_mean"].to_numpy(dtype=np.float64),
                        "seed": deterministic_seed("n33_v2", cid, cohort, metric, scope_name),
                    }
                )

    print(f"[n33-v2] Running {len(tasks)} Protocol v2 audit tasks on {n_jobs} workers ...", flush=True)
    z_mat = store.z_expr.to_numpy(dtype=np.float64)
    z_models = list(store.z_expr.index)

    results = []
    t1 = time.time()
    with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init_worker, initargs=(z_mat, z_models)) as ex:
        futs = [ex.submit(_run_task, t) for t in tasks]
        for k, f in enumerate(as_completed(futs), 1):
            results.append(f.result())
            if k % 50 == 0 or k == len(tasks):
                print(f"  [n33-v2] progress: {k}/{len(tasks)} ({time.time() - t1:.1f}s)", flush=True)

    df = pd.DataFrame(results).sort_values(["claim_id", "scope", "cohort", "metric"]).reset_index(drop=True)

    # Audit-level BH FDR q_audit (within primary AUC pan & lineage-restricted, overall & by claim_class, plus IC50 pan)
    is_auc = df["metric"] == "AUC"
    _add_audit_fdr(df, is_auc & (df["scope"] == "pan"), "q_audit_pan")
    _add_audit_fdr(df, is_auc & (df["scope"] == "pan") & (df["claim_class"] == "interaction_claim"), "q_audit_pan_inter")
    _add_audit_fdr(df, is_auc & (df["scope"] == "pan") & (df["claim_class"] == "predictive_rule"), "q_audit_pan_rule")
    _add_audit_fdr(df, is_auc & (df["scope"] != "pan"), "q_audit_lin")
    _add_audit_fdr(df, is_auc & (df["scope"] != "pan") & (df["claim_class"] == "interaction_claim"), "q_audit_lin_inter")
    _add_audit_fdr(df, is_auc & (df["scope"] != "pan") & (df["claim_class"] == "predictive_rule"), "q_audit_lin_rule")
    _add_audit_fdr(df, (~is_auc) & (df["scope"] == "pan"), "q_audit_ic50")

    df.to_csv(OUT / "audit_all.csv", index=False)
    df_auc = df[is_auc].copy()
    df_auc.to_csv(OUT / "audit_primary_auc.csv", index=False)

    # --- Sensitivity 1: Pure-Union Driver Definition (no gene-level cmp_drv_total == 0 block) ---
    zero_cmp_cids = set()
    for _, row in testable.iterrows():
        for sp in (str(row["feature_a"]), str(row["feature_b"])):
            if sp.startswith(("lin:", "expr:", "crispr:")):
                continue
            for part in sp.split("|"):
                if ":" not in part:
                    continue
                k, g = part.split(":", 1)
                if k in ("mut", "loss"):
                    c_gi = store.cmp_g2i.get(g, -1)
                    if (int(store.cmp_drv[:, c_gi].sum()) if c_gi >= 0 else 0) == 0:
                        zero_cmp_cids.add(row["claim_id"])
    pu_rows = []
    for cid in sorted(zero_cmp_cids):
        row = testable[testable["claim_id"] == cid].iloc[0]
        fa_raw, fa_drv_u, a_bin = store.get_feature(row["feature_a"], ignore_cmp_gene_block=True)
        fb_raw, fb_drv_u, b_bin = store.get_feature(row["feature_b"], ignore_cmp_gene_block=True)
        lin_scope = str(row["lineage_scope"]).strip()
        scopes = [("pan", None)]
        if lin_scope != "pan":
            allowed = [x.strip() for x in lin_scope.split("|")]
            scopes.append((lin_scope, allowed))
        for cohort in ("GDSC1", "GDSC2", "CTRP", "PRISM"):
            mat = screens[(cohort, "AUC")]
            dcol, mcol = cohort_drug_col[cohort]
            drug = str(row[dcol]).strip() if pd.notna(row[dcol]) else ""
            if not drug or drug not in mat.columns:
                continue
            y_ser = mat[drug].dropna()
            for scope_name, allowed_lins in scopes:
                common = (
                    y_ser.index.intersection(fa_raw.dropna().index)
                    .intersection(fb_raw.dropna().index)
                    .intersection(meta.index)
                )
                if allowed_lins is not None:
                    common = common[meta.loc[common, "OncotreeLineage"].isin(allowed_lins)]
                if len(common) < 25:
                    continue
                lin_arr = meta.loc[common, "OncotreeLineage"].fillna("Unknown").astype(str).to_numpy()
                if len(np.unique(lin_arr)) < 2:
                    lin_arr = None
                chry = meta.loc[common, "chrY_expr_mean"].to_numpy(float)
                chry_imp = np.where(np.isfinite(chry), chry, np.nanmedian(chry) if np.any(np.isfinite(chry)) else 0.0)
                extra = [chry_imp] if np.std(chry_imp) > 1e-8 else None
                rep = run_ablation_ladder(
                    y=y_ser.loc[common].to_numpy(float),
                    A_raw=fa_raw.loc[common].to_numpy(float),
                    B_raw=fb_raw.loc[common].to_numpy(float),
                    a_bin=a_bin, b_bin=b_bin, lineage=lin_arr,
                    A_driver=fa_drv_u.loc[common].to_numpy(float),
                    B_driver=fb_drv_u.loc[common].to_numpy(float),
                    tmb=meta.loc[common, "TMB_coding_nonsyn"].to_numpy(float),
                    msi=meta.loc[common, "MSIScore"].to_numpy(float),
                    sex=meta.loc[common, "Sex"].fillna("Unknown").astype(str).to_numpy(),
                    extra_covs=extra, logic=row["logic_type"], faithful_tier=row["faithful_tier"],
                    expected_sign=int(row["expected_sign"]), B_perm=999,
                    seed=deterministic_seed("n33_v2", cid, cohort, "AUC", scope_name),
                )
                prim_row = df_auc[(df_auc["claim_id"] == cid) & (df_auc["cohort"] == cohort) & (df_auc["scope"] == scope_name)]
                prim_status = prim_row["status"].iloc[0] if len(prim_row) else "missing"
                pu_rows.append(
                    {
                        "claim_id": cid, "cohort": cohort, "scope": scope_name, "drug": drug,
                        "primary_status": prim_status, "pure_union_status": rep.status,
                        "n": rep.n, "nA": rep.nA, "nB": rep.nB, "n11": rep.n11,
                        "L4_t_hc4": rep.L4_t_hc4, "L4_p_hc4": rep.L4_p_hc4,
                        "survived_L4": rep.survived_L4, "collapse_step": rep.collapse_step,
                        "collapse_step_faithful": rep.collapse_step_faithful,
                    }
                )
    pu_df = pd.DataFrame(pu_rows)
    pu_df.to_csv(OUT / "audit_pure_union_sensitivity.csv", index=False)

    # --- Sensitivity 2: C45 Exact PLX-4720 vs Prior Proxy (PLX-4032 / VEMURAFENIB) ---
    c45_row = testable[testable["claim_id"] == "C45"].iloc[0]
    fa45, _, _ = feat_cache[c45_row["feature_a"]]
    fb45, _, _ = feat_cache[c45_row["feature_b"]]
    c45_sens = []
    for cohort, drug_specs in [
        ("GDSC1", [("PLX-4720", "exact")]),
        ("GDSC2", [("PLX-4720", "exact")]),
        ("CTRP", [("PLX-4720", "exact"), ("PLX-4032", "class_proxy")]),
        ("PRISM", [("PLX 4720", "exact"), ("VEMURAFENIB", "class_proxy")]),
    ]:
        mat = screens[(cohort, "AUC")]
        for drug, dmatch in drug_specs:
            y_ser = mat[drug].dropna()
            for scope_name, allowed in [("pan", None), ("Skin", ["Skin"])]:
                common = y_ser.index.intersection(fa45.dropna().index).intersection(fb45.dropna().index).intersection(meta.index)
                if allowed is not None:
                    common = common[meta.loc[common, "OncotreeLineage"].isin(allowed)]
                lin_arr = meta.loc[common, "OncotreeLineage"].fillna("Unknown").astype(str).to_numpy()
                if len(np.unique(lin_arr)) < 2:
                    lin_arr = None
                chry = meta.loc[common, "chrY_expr_mean"].to_numpy(float)
                chry_imp = np.where(np.isfinite(chry), chry, np.nanmedian(chry) if np.any(np.isfinite(chry)) else 0.0)
                extra = [chry_imp] if np.std(chry_imp) > 1e-8 else None
                rep = run_ablation_ladder(
                    y=y_ser.loc[common].to_numpy(float),
                    A_raw=fa45.loc[common].to_numpy(float), B_raw=fb45.loc[common].to_numpy(float),
                    a_bin=False, b_bin=False, lineage=lin_arr,
                    tmb=meta.loc[common, "TMB_coding_nonsyn"].to_numpy(float),
                    msi=meta.loc[common, "MSIScore"].to_numpy(float),
                    sex=meta.loc[common, "Sex"].fillna("Unknown").astype(str).to_numpy(),
                    extra_covs=extra, logic="ratio", faithful_tier="continuous",
                    expected_sign=1, B_perm=999,
                    seed=deterministic_seed("n33_v2", "C45", cohort, "AUC", scope_name),
                )
                c45_sens.append(
                    {
                        "cohort": cohort, "drug": drug, "drug_match_type": dmatch, "scope": scope_name,
                        "n": rep.n, "L0_p": rep.L0_p, "L4_t_hc4": rep.L4_t_hc4, "L4_p_hc4": rep.L4_p_hc4,
                        "survived_L4": rep.survived_L4, "rule_t_hc4": rep.rule_t_hc4, "rule_p_hc4": rep.rule_p_hc4,
                        "r2_rule": rep.r2_rule, "r2_best_single": rep.r2_best_single, "r2_additive": rep.r2_additive,
                    }
                )
    c45_sens_df = pd.DataFrame(c45_sens)
    c45_sens_df.to_csv(OUT / "audit_c45_drug_sensitivity.csv", index=False)

    # --- Exhaustive Transparent Summary ---
    lines = []
    lines.append(f"=== WO-N06 PROTOCOL v2 MULTI-COHORT AUDIT SUMMARY ({len(df)} evaluations, HC4 primary) ===")
    lines.append("\n[4-SCREEN CELL-LINE OVERLAP (Cross-Screen Replication, Shared DepMap/CMP Genomics)]")
    lines.append(overlap_df[overlap_df["screen_a"] < overlap_df["screen_b"]].to_string(index=False))

    for label, sub in [
        ("ALL_PRIMARY_AUC_PAN", df_auc[df_auc["scope"] == "pan"]),
        ("INTERACTION_CLAIMS_AUC_PAN", df_auc[(df_auc["scope"] == "pan") & (df_auc["claim_class"] == "interaction_claim")]),
        ("PREDICTIVE_RULES_AUC_PAN", df_auc[(df_auc["scope"] == "pan") & (df_auc["claim_class"] == "predictive_rule")]),
        ("EXACT_OR_SYNONYM_AUC_PAN", df_auc[(df_auc["scope"] == "pan") & (df_auc["drug_match_type"].isin(["exact", "synonym"]))]),
        ("CLASS_PROXY_AUC_PAN", df_auc[(df_auc["scope"] == "pan") & (df_auc["drug_match_type"] == "class_proxy")]),
        ("DISCOVERY_AUC_PAN", df_auc[(df_auc["scope"] == "pan") & (df_auc["role"] == "discovery")]),
        ("EXTERNAL_AUC_PAN", df_auc[(df_auc["scope"] == "pan") & (df_auc["role"] == "external")]),
        ("LINEAGE_RESTRICTED_AUC", df_auc[df_auc["scope"] != "pan"]),
        ("GDSC1_LN_IC50_PAN", df[(df["cohort"] == "GDSC1") & (df["metric"] == "LN_IC50") & (df["scope"] == "pan")]),
        ("GDSC2_LN_IC50_PAN", df[(df["cohort"] == "GDSC2") & (df["metric"] == "LN_IC50") & (df["scope"] == "pan")]),
    ]:
        vc_n = sub["collapse_step"].value_counts().to_dict()
        vc_f = sub["collapse_step_faithful"].value_counts().to_dict()
        vc_st = sub["feasibility_tier"].value_counts().to_dict()
        n_ok = int((sub["status"] == "ok").sum())
        n_surv = int(sub["survived_L4"].sum())
        n_surv_d3 = int(sub["survived_L4_drop3"].sum())
        lines.append(f"\n[{label}] n_total={len(sub)} | testable_ok={n_ok} | SURVIVED_HC4={n_surv} (drop3={n_surv_d3})")
        lines.append(f"  tiers:           {vc_st}")
        lines.append(f"  naive_collapse:  {vc_n}")
        lines.append(f"  faithful_coll.:  {vc_f}")

    # Leverage cleanup verification
    ok_all = df_auc[df_auc["status"] == "ok"]
    lines.append(
        f"\n[LEVERAGE CHECK AFTER min_lineage_n=5] testable primary AUC rows={len(ok_all)} | "
        f"median max_lev={ok_all['max_leverage'].median():.3f} | "
        f"rows with max_lev >= 0.999: {int((ok_all['max_leverage'] >= 0.999).sum())}"
    )

    # Full detailed listing of EVERY SURVIVED L4 row on primary AUC
    surv = df_auc[df_auc["survived_L4"]].sort_values(["claim_class", "claim_id", "scope", "cohort"])
    lines.append(f"\n--- SURVIVED PRIMARY HC4 ON PRIMARY AUC ({len(surv)} rows across {surv['claim_id'].nunique()} unique claims) ---")
    scols = [
        "claim_id", "claim_class", "scope", "cohort", "role", "drug", "drug_match_type",
        "feasibility_tier", "n", "n11", "L4_t_hc4", "L4_p_hc4", "q_audit_pan",
        "L4_p_wb_hc3", "L4_p_hc2_bm", "L4_p_drop3_hc4", "L3b_p_hc4", "L3_znbr3_p_hc4",
        "L4_int_p_hc4", "delta_r2_inter", "mde_80", "flags",
    ]
    if len(surv) > 0:
        lines.append(surv[scols].to_string(index=False))

    # Per-claim summary (pan-cancer primary AUC)
    pan = df_auc[df_auc["scope"] == "pan"]
    cl_rows = []
    for cid, g in pan.groupby("claim_id", sort=True):
        disc_g = g[g["role"] == "discovery"]
        ext_g = g[g["role"] == "external"]
        ex_g = g[g["drug_match_type"].isin(["exact", "synonym"])]
        cl_rows.append(
            {
                "claim_id": cid,
                "class": g["claim_class"].iloc[0],
                "logic": g["logic_type"].iloc[0],
                "n_coh": len(g),
                "n_ok": int((g["status"] == "ok").sum()),
                "n_surv": int(g["survived_L4"].sum()),
                "n_surv_exact": int(ex_g["survived_L4"].sum()),
                "n_surv_drop3": int(g["survived_L4_drop3"].sum()),
                "disc_coll_f": disc_g["collapse_step_faithful"].iloc[0] if len(disc_g) else "N/A",
                "surv_cohorts": ",".join(g[g["survived_L4"]]["cohort"].tolist()) or "-",
                "ext_surv": ",".join(ext_g[ext_g["survived_L4"]]["cohort"].tolist()) or "-",
                "max_dR2": round(float(g["delta_r2_inter"].max()), 4) if g["delta_r2_inter"].notna().any() else np.nan,
            }
        )
    cl_df = pd.DataFrame(cl_rows)
    cl_df.to_csv(OUT / "audit_claim_summary.csv", index=False)
    lines.append("\n--- PER-CLAIM MULTI-COHORT SUMMARY (PAN-CANCER PRIMARY AUC) ---")
    lines.append(cl_df.to_string(index=False))

    # --- Append Sensitivity Summaries (Driver-Only Gate, Pure-Union Driver, C45 Exact vs Proxy) ---
    drv_only_rows = df_auc[(df_auc["status"] == "ok") & (df_auc["collapse_step"] == "untestable_raw_L0")]
    lines.append(f"\n--- SENSITIVITY A: DRIVER-TESTABLE BUT RAW-UNTESTABLE ROWS ({len(drv_only_rows)} primary AUC rows) ---")
    if len(drv_only_rows) > 0:
        lines.append(
            drv_only_rows[
                ["claim_id", "cohort", "scope", "n", "nA_raw", "nA", "L4_t_hc4", "L4_p_hc4", "survived_L4", "collapse_step", "collapse_step_faithful"]
            ].to_string(index=False)
        )

    pu_pan = pu_df[pu_df["scope"] == "pan"]
    newly_ok_pan = pu_pan[(pu_pan["primary_status"] != "ok") & (pu_pan["pure_union_status"] == "ok")]
    lines.append(
        f"\n--- SENSITIVITY B: PURE-UNION DRIVER (NO GENE-LEVEL cmp_drv_total==0 BLOCK) ---\n"
        f"Pan-AUC newly testable={len(newly_ok_pan)} (from driver_depleted={int((newly_ok_pan['primary_status']=='driver_depleted').sum())}, "
        f"from untestable_sparse={int((newly_ok_pan['primary_status']=='untestable_sparse').sum())}) | "
        f"newly survived HC4={int(newly_ok_pan['survived_L4'].sum())}"
    )
    lines.append(pu_df.to_string(index=False))

    lines.append("\n--- SENSITIVITY C: C45 (MITF/AXL) EXACT PLX-4720 VS PRIOR PROXY (PLX-4032 / VEMURAFENIB) ---")
    lines.append(c45_sens_df.to_string(index=False))

    txt = "\n".join(lines) + "\n"
    (OUT / "audit_summary.txt").write_text(txt)
    print(txt)
    print(f"[n33-v2] ALL DONE in {time.time() - t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    main(jobs)
