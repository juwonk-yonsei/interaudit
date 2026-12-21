#!/usr/bin/env python3
"""WO-N05 Phase 1: Build harmonized 4-screen (GDSC1, GDSC2, CTRPv2, PRISM 25Q2) and multi-omics store.

Read-only inputs:
  - project_q1/data/raw/depmap/{Model.csv, OmicsSomaticMutationsMatrixHotspot.csv,
    OmicsSomaticMutationsMatrixDamaging.csv, OmicsCNGeneWGS.csv}
  - project_q1/data/processed/{expr_default.parquet, prism_h25q2_auc.parquet, compound_annotation.csv}
  - project_q1/data/raw/prism_h25q2/REPURPOSINGLog2IC50Matrix.csv
  - project_q1/data/raw/gdsc2_r85/{GDSC2_fitted_dose_response_27Oct23.xlsx, screened_compounds_rel_8.5.csv}
  - data/external/{GDSC1_fitted_dose_response_27Oct23.xlsx, model_list_20241212.csv,
    mutations_all_20241212.zip, CTRPv2.0_2015_ctd2_ExpandedDataset.zip, OmicsSignatures_24Q4.csv}

Outputs (results/n31/):
  - models.parquet                   Unified model metadata (ModelID, lineage, sex, chrY expr, TMB, MSI, ploidy)
  - prism_auc.parquet, prism_ic50.parquet
  - gdsc1_auc.parquet, gdsc1_lnic50.parquet
  - gdsc2_auc.parquet, gdsc2_lnic50.parquet
  - ctrp_auc.parquet,  ctrp_ec50.parquet
  - cmp_mutations.npz                Full coding non-synonymous + CMP cancer_driver binary matrices (uint8)
  - depmap_mutations.npz             DepMap 26Q3 Hotspot + Damaging binary matrices (uint8)
  - build_summary.txt                Full N5 provenance & matching diagnostics
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import os
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("INTERAUDIT_ROOT", Path(__file__).resolve().parent.parent))


def _resolve_data_root(root: Path) -> Path:
    if "INTERAUDIT_DATA_ROOT" in os.environ:
        return Path(os.environ["INTERAUDIT_DATA_ROOT"])
    ext_local = root / "data" / "external"
    if (ext_local / "raw" / "depmap" / "Model.csv").exists():
        return ext_local
    sibling = root.parent / "project_q1" / "data"
    if sibling.exists():
        return sibling
    return ext_local


Q1 = _resolve_data_root(ROOT)
EXT = Path(os.environ.get("INTERAUDIT_EXTERNAL_DIR", ROOT / "data" / "external"))
OUT = ROOT / "results" / "n31"
LOG = ROOT / "logs" / "n31_build_store.log"

CHRY_GENES = ["RPS4Y1", "DDX3Y", "KDM5D", "UTY", "EIF1AY"]
LINES: list[str] = []


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LINES.append(line)


def strip_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def strip_gene_col(cols) -> list[str]:
    return [c.split(" (")[0].strip() for c in cols]


def build_models() -> tuple[pd.DataFrame, dict[str, str], dict[str, str], dict[str, str]]:
    log("Loading DepMap Model.csv and Sanger CMP model_list_20241212.csv ...")
    dep = pd.read_csv(Q1 / "raw/depmap/Model.csv", low_memory=False)
    dep = dep.drop_duplicates("ModelID").set_index("ModelID")
    log(f"DepMap Model.csv: {len(dep)} models")

    cmp = pd.read_csv(EXT / "model_list_20241212.csv", low_memory=False)
    log(f"Sanger CMP model_list: {len(cmp)} rows, unique model_id: {cmp['model_id'].nunique()}")

    # Authoritative exact mapping from DepMap Model.csv SangerModelID & COSMICID, plus stripped name fallback
    sidm_to_mid: dict[str, str] = {}
    cosmic_to_mid: dict[str, str] = {}
    dep_by_strip: dict[str, str] = {}
    for mid, r in dep.iterrows():
        if pd.notna(r.get("SangerModelID")):
            sidm = str(r["SangerModelID"]).strip()
            if sidm and sidm not in sidm_to_mid:
                sidm_to_mid[sidm] = mid
        if pd.notna(r.get("COSMICID")):
            try:
                cid = str(int(float(r["COSMICID"])))
                if cid not in cosmic_to_mid:
                    cosmic_to_mid[cid] = mid
            except ValueError:
                pass
        for col in ("StrippedCellLineName", "CellLineName", "CCLEName"):
            val = str(r.get(col, "")) if pd.notna(r.get(col)) else ""
            if col == "CCLEName" and "_" in val:
                val = val.split("_")[0]
            k = strip_name(val)
            if k and k not in dep_by_strip:
                dep_by_strip[k] = mid

    n_exact_sidm = len(sidm_to_mid)
    n_name = 0
    for _, r in cmp.iterrows():
        sidm = str(r["model_id"]).strip() if pd.notna(r["model_id"]) else ""
        if not sidm or sidm in sidm_to_mid:
            continue
        k = strip_name(str(r.get("model_name", "")))
        if k in dep_by_strip:
            sidm_to_mid[sidm] = dep_by_strip[k]
            n_name += 1
    log(
        f"CMP -> DepMap matched: {len(sidm_to_mid)} SIDM "
        f"({n_exact_sidm} exact DepMap SangerModelID, {n_name} stripped name), "
        f"{len(cosmic_to_mid)} exact DepMap COSMICID"
    )

    # Assemble unified metadata frame indexed by DepMap ModelID
    meta = pd.DataFrame(index=dep.index)
    meta["CellLineName"] = dep["CellLineName"]
    meta["StrippedCellLineName"] = dep["StrippedCellLineName"].fillna("").map(strip_name)
    meta["OncotreeLineage"] = dep["OncotreeLineage"]
    meta["OncotreePrimaryDisease"] = dep["OncotreePrimaryDisease"]
    meta["OncotreeSubtype"] = dep["OncotreeSubtype"]
    meta["Sex_depmap"] = dep["Sex"].fillna("Unknown")

    # Join CMP model fields via mapped ModelID (first matched row)
    cmp_mapped = cmp.copy()
    cmp_mapped["ModelID"] = cmp_mapped["model_id"].map(sidm_to_mid)
    cmp_mapped = cmp_mapped.dropna(subset=["ModelID"]).drop_duplicates("ModelID").set_index("ModelID")
    meta["SANGER_MODEL_ID"] = cmp_mapped["model_id"]
    meta["COSMIC_ID"] = cmp_mapped["COSMIC_ID"]
    meta["Sex_cmp"] = cmp_mapped["gender"].fillna("Unknown")
    meta["MSI_status_cmp"] = cmp_mapped["msi_status"]
    meta["TMB_cmp_meta"] = pd.to_numeric(cmp_mapped["mutational_burden"], errors="coerce")

    # Join DepMap 24Q4 OmicsSignatures (MSI, Ploidy, WGD)
    sig = pd.read_csv(EXT / "OmicsSignatures_24Q4.csv", index_col=0)
    meta["MSIScore"] = pd.to_numeric(sig["MSIScore"], errors="coerce").reindex(meta.index)
    meta["Ploidy"] = pd.to_numeric(sig["Ploidy"], errors="coerce").reindex(meta.index)
    meta["WGD"] = pd.to_numeric(sig["WGD"], errors="coerce").reindex(meta.index)
    meta["MSI_high"] = (meta["MSIScore"] > 20.0) | (meta["MSI_status_cmp"].astype(str).str.upper() == "MSI-H")

    # Compute chrY expression mean from expr_default.parquet (or raw DepMap CSV fallback) to audit sex & Y-loss (M3)
    expr_parq = Q1 / "processed/expr_default.parquet"
    if expr_parq.exists():
        expr = pd.read_parquet(expr_parq)
    else:
        raw_expr = Q1 / "raw/depmap/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
        if not raw_expr.exists():
            raise FileNotFoundError(f"Missing expression input: {expr_parq} or {raw_expr}")
        log(f"Loading chrY expression from raw DepMap CSV: {raw_expr}")
        hdr = pd.read_csv(raw_expr, nrows=0).columns
        y_cols = [c for c in hdr if c.split(" (")[0].strip() in CHRY_GENES]
        usecols = [c for c in ("ModelID", "IsDefaultEntryForModel") if c in hdr] + y_cols
        expr = pd.read_csv(raw_expr, usecols=usecols, low_memory=False)
        if "IsDefaultEntryForModel" in expr.columns:
            expr = expr[expr["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
        expr = expr.drop_duplicates("ModelID").set_index("ModelID")[y_cols].apply(pd.to_numeric, errors="coerce")
    col_by_sym = {c.split(" (")[0].strip(): c for c in expr.columns}
    present_y = [col_by_sym[g] for g in CHRY_GENES if g in col_by_sym]
    meta["chrY_expr_mean"] = expr[present_y].mean(axis=1).reindex(meta.index)
    log(f"chrY expression genes present ({len(present_y)}/{len(CHRY_GENES)}): {present_y}")

    # Unified Sex column: DepMap Sex -> CMP gender -> Unknown
    sex = meta["Sex_depmap"].replace({"": "Unknown"}).copy()
    mask_unk = ~sex.isin(["Male", "Female"])
    sex.loc[mask_unk & meta["Sex_cmp"].isin(["Male", "Female"])] = meta.loc[
        mask_unk & meta["Sex_cmp"].isin(["Male", "Female"]), "Sex_cmp"
    ]
    sex.loc[~sex.isin(["Male", "Female"])] = "Unknown"
    meta["Sex"] = sex
    log(f"Unified Sex counts: {meta['Sex'].value_counts().to_dict()}")

    # Also build stripped-name -> ModelID lookup including CMP aliases for CTRPv2
    name_to_mid = dict(dep_by_strip)
    for _, r in cmp.iterrows():
        sidm = str(r["model_id"]) if pd.notna(r["model_id"]) else ""
        mid = sidm_to_mid.get(sidm)
        if not mid:
            continue
        k = strip_name(str(r.get("model_name", "")))
        if k and k not in name_to_mid:
            name_to_mid[k] = mid
        if pd.notna(r.get("CCLE_ID")):
            k2 = strip_name(str(r["CCLE_ID"]).split("_")[0])
            if k2 and k2 not in name_to_mid:
                name_to_mid[k2] = mid
    return meta, sidm_to_mid, cosmic_to_mid, name_to_mid


def build_cmp_mutations(meta: pd.DataFrame, sidm_to_mid: dict[str, str]) -> pd.DataFrame:
    log("Streaming mutations_all_20241212.zip for coding non-synonymous + cancer_driver + TMB ...")
    t0 = time.time()
    all_pairs: set[tuple[str, str]] = set()
    drv_pairs: set[tuple[str, str]] = set()
    tmb_counts: dict[str, int] = {}
    seen_models: set[str] = set()

    with zipfile.ZipFile(EXT / "mutations_all_20241212.zip") as zf:
        with zf.open("mutations_all_20241212.csv") as fh:
            usecols = ["gene_symbol", "model_id", "cancer_driver", "effect", "coding"]
            for chunk in pd.read_csv(fh, usecols=usecols, chunksize=500_000, low_memory=False):
                mids = chunk["model_id"].map(sidm_to_mid)
                ok_m = mids.notna()
                seen_models.update(mids[ok_m].unique())
                sub = chunk.loc[ok_m & (chunk["coding"] == "t") & (chunk["effect"] != "silent")].copy()
                if sub.empty:
                    continue
                sub["mid"] = mids.loc[sub.index]
                # TMB = total coding non-synonymous mutations per model
                vc = sub["mid"].value_counts()
                for m, c in vc.items():
                    tmb_counts[m] = tmb_counts.get(m, 0) + int(c)
                # Unique (ModelID, gene_symbol) pairs
                pairs = sub[["mid", "gene_symbol"]].dropna().drop_duplicates()
                all_pairs.update(zip(pairs["mid"], pairs["gene_symbol"]))
                dsub = sub[sub["cancer_driver"] == "t"][["mid", "gene_symbol"]].dropna().drop_duplicates()
                drv_pairs.update(zip(dsub["mid"], dsub["gene_symbol"]))

    log(
        f"Streamed CMP mutations in {time.time() - t0:.1f}s: "
        f"{len(seen_models)} mapped models, {len(all_pairs):,} (model, gene) nonsyn pairs, "
        f"{len(drv_pairs):,} driver pairs"
    )

    meta["has_cmp_mut"] = meta.index.isin(seen_models)
    meta["TMB_coding_nonsyn"] = pd.Series(tmb_counts, dtype=float).reindex(meta.index)
    meta.loc[meta["has_cmp_mut"] & meta["TMB_coding_nonsyn"].isna(), "TMB_coding_nonsyn"] = 0.0

    # Build compact uint8 binary matrices over mapped models (genes mutated in >= 3 models)
    models = sorted(seen_models)
    m_idx = {m: i for i, m in enumerate(models)}
    gene_counts: dict[str, int] = {}
    for _, g in all_pairs:
        gene_counts[g] = gene_counts.get(g, 0) + 1
    genes = sorted([g for g, c in gene_counts.items() if c >= 3])
    g_idx = {g: j for j, g in enumerate(genes)}

    mat_all = np.zeros((len(models), len(genes)), dtype=np.uint8)
    for m, g in all_pairs:
        j = g_idx.get(g)
        if j is not None:
            mat_all[m_idx[m], j] = 1

    mat_drv = np.zeros((len(models), len(genes)), dtype=np.uint8)
    for m, g in drv_pairs:
        j = g_idx.get(g)
        if j is not None:
            mat_drv[m_idx[m], j] = 1

    np.savez_compressed(
        OUT / "cmp_mutations.npz",
        models=np.array(models, dtype=object),
        genes=np.array(genes, dtype=object),
        all_nonsyn=mat_all,
        cancer_driver=mat_drv,
    )
    log(
        f"Saved cmp_mutations.npz: shape {mat_all.shape}, "
        f"mean mutated genes/model {mat_all.sum(1).mean():.1f}, "
        f"median TMB {meta['TMB_coding_nonsyn'].dropna().median():.0f}"
    )
    return meta


def build_depmap_mutations(meta: pd.DataFrame) -> None:
    log("Building compact DepMap 26Q3 Hotspot + Damaging npz ...")
    t0 = time.time()

    def load_mat(fn: str) -> pd.DataFrame:
        df = pd.read_csv(Q1 / "raw/depmap" / fn, low_memory=False)
        if "IsDefaultEntryForModel" in df.columns:
            df = df[df["IsDefaultEntryForModel"].astype(str).str.lower().isin(["yes", "true", "1"])]
        df = df.drop_duplicates("ModelID").set_index("ModelID")
        gene_cols = [c for c in df.columns if " (" in str(c)]
        df = df[gene_cols].apply(pd.to_numeric, errors="coerce")
        df.columns = strip_gene_col(df.columns)
        # Drop any duplicate gene columns by taking max
        if df.columns.duplicated().any():
            df = df.T.groupby(level=0).max().T
        return (df.fillna(0) > 0).astype(np.uint8)

    hot = load_mat("OmicsSomaticMutationsMatrixHotspot.csv")
    dam = load_mat("OmicsSomaticMutationsMatrixDamaging.csv")
    models = sorted(set(hot.index) | set(dam.index))
    hot = hot.reindex(models).fillna(0).astype(np.uint8)
    dam = dam.reindex(models).fillna(0).astype(np.uint8)
    genes = sorted(set(hot.columns) | set(dam.columns))
    hot = hot.reindex(columns=genes, fill_value=0).astype(np.uint8)
    dam = dam.reindex(columns=genes, fill_value=0).astype(np.uint8)
    # Keep genes mutated in >= 2 models in either matrix
    keep = (hot.values.sum(0) + dam.values.sum(0)) >= 2
    genes_k = [g for g, k in zip(genes, keep) if k]
    np.savez_compressed(
        OUT / "depmap_mutations.npz",
        models=np.array(models, dtype=object),
        genes=np.array(genes_k, dtype=object),
        hotspot=hot.values[:, keep],
        damaging=dam.values[:, keep],
    )
    log(f"Saved depmap_mutations.npz in {time.time() - t0:.1f}s: models {len(models)}, genes {len(genes_k)}")


def build_gdsc_screen(
    xlsx_path: Path,
    tag: str,
    sidm_to_mid: dict[str, str],
    cosmic_to_mid: dict[str, str],
    name_to_mid: dict[str, str],
) -> None:
    log(f"Reading {tag} fitted dose-response from {xlsx_path.name} ...")
    t0 = time.time()
    df = pd.read_excel(
        xlsx_path,
        usecols=["DRUG_ID", "DRUG_NAME", "SANGER_MODEL_ID", "COSMIC_ID", "CELL_LINE_NAME", "LN_IC50", "AUC"],
    )
    # Map to ModelID: 1. SANGER_MODEL_ID, 2. COSMIC_ID, 3. stripped cell line name
    mid = df["SANGER_MODEL_ID"].astype(str).map(sidm_to_mid)
    miss1 = mid.isna()
    cid_str = df["COSMIC_ID"].apply(lambda v: str(int(float(v))) if pd.notna(v) else "")
    mid.loc[miss1] = cid_str.loc[miss1].map(cosmic_to_mid)
    miss2 = mid.isna()
    mid.loc[miss2] = df.loc[miss2, "CELL_LINE_NAME"].astype(str).map(strip_name).map(name_to_mid)

    n_rows = len(df)
    df["ModelID"] = mid
    matched = df.dropna(subset=["ModelID"]).copy()
    matched["DRUG_UPPER"] = matched["DRUG_NAME"].astype(str).str.strip().str.upper()

    auc_mat = matched.pivot_table(index="ModelID", columns="DRUG_UPPER", values="AUC", aggfunc="mean")
    ic50_mat = matched.pivot_table(index="ModelID", columns="DRUG_UPPER", values="LN_IC50", aggfunc="mean")
    auc_mat.to_parquet(OUT / f"{tag}_auc.parquet")
    ic50_mat.to_parquet(OUT / f"{tag}_lnic50.parquet")

    log(
        f"{tag} done in {time.time() - t0:.1f}s: rows {len(matched):,}/{n_rows:,} "
        f"({100 * len(matched) / n_rows:.1f}%), models {auc_mat.shape[0]}, drugs {auc_mat.shape[1]}"
    )


def build_ctrp(name_to_mid: dict[str, str]) -> None:
    log("Reading CTRPv2 curves + metadata from ZIP ...")
    t0 = time.time()
    with zipfile.ZipFile(EXT / "CTRPv2.0_2015_ctd2_ExpandedDataset.zip") as zf:
        ccl = pd.read_csv(zf.open("v20.meta.per_cell_line.txt"), sep="\t")
        cpd = pd.read_csv(zf.open("v20.meta.per_compound.txt"), sep="\t")
        exp = pd.read_csv(zf.open("v20.meta.per_experiment.txt"), sep="\t", usecols=["experiment_id", "master_ccl_id"])
        curves = pd.read_csv(
            zf.open("v20.data.curves_post_qc.txt"),
            sep="\t",
            usecols=["experiment_id", "master_cpd_id", "area_under_curve", "apparent_ec50_umol"],
        )

    ccl["ModelID"] = ccl["ccl_name"].astype(str).map(strip_name).map(name_to_mid)
    log(f"CTRPv2 cell lines mapped: {ccl['ModelID'].notna().sum()}/{len(ccl)} ({100 * ccl['ModelID'].notna().mean():.1f}%)")

    exp_ccl = exp.drop_duplicates("experiment_id").merge(ccl[["master_ccl_id", "ModelID"]], on="master_ccl_id", how="left")
    cpd_map = cpd.drop_duplicates("master_cpd_id").set_index("master_cpd_id")["cpd_name"].astype(str).str.strip().str.upper()

    curves = curves.merge(exp_ccl[["experiment_id", "ModelID"]], on="experiment_id", how="left")
    curves["DRUG_UPPER"] = curves["master_cpd_id"].map(cpd_map)
    matched = curves.dropna(subset=["ModelID", "DRUG_UPPER"]).copy()
    # Clip positive EC50 for log10 transform
    ec = pd.to_numeric(matched["apparent_ec50_umol"], errors="coerce")
    matched["log10_ec50"] = np.where((ec > 0) & np.isfinite(ec), np.log10(ec), np.nan)

    auc_mat = matched.pivot_table(index="ModelID", columns="DRUG_UPPER", values="area_under_curve", aggfunc="mean")
    ec50_mat = matched.pivot_table(index="ModelID", columns="DRUG_UPPER", values="log10_ec50", aggfunc="mean")
    auc_mat.to_parquet(OUT / "ctrp_auc.parquet")
    ec50_mat.to_parquet(OUT / "ctrp_ec50.parquet")
    log(
        f"CTRPv2 done in {time.time() - t0:.1f}s: rows {len(matched):,}/{len(curves):,} "
        f"({100 * len(matched) / len(curves):.1f}%), models {auc_mat.shape[0]}, drugs {auc_mat.shape[1]}"
    )


def build_prism() -> None:
    log("Building PRISM 25Q2 named-drug AUC and Log2IC50 matrices ...")
    ann_path = Q1 / "processed/compound_annotation.csv"
    if ann_path.exists():
        ann = pd.read_csv(ann_path)
        dpc_to_name = dict(zip(ann["dpc_id"], ann["name"].astype(str).str.strip().str.upper()))
    else:
        rc_path = Q1 / "raw/prism_h25q2/REPURPOSINGResponseCurves.csv"
        if not rc_path.exists():
            raise FileNotFoundError(f"Missing PRISM annotation: {ann_path} or {rc_path}")
        rc = pd.read_csv(rc_path, usecols=["CompoundID", "CompoundName"], low_memory=False).dropna().drop_duplicates("CompoundID")
        dpc_to_name = dict(zip(rc["CompoundID"], rc["CompoundName"].astype(str).str.strip().str.upper()))

    auc_parq = Q1 / "processed/prism_h25q2_auc.parquet"
    if auc_parq.exists():
        auc_long = pd.read_parquet(auc_parq)
        if {"model_id", "dpc_id", "auc"}.issubset(auc_long.columns):
            auc_long["drug_name"] = auc_long["dpc_id"].map(dpc_to_name)
            auc_long = auc_long.dropna(subset=["model_id", "drug_name", "auc"])
            auc = auc_long.pivot_table(
                index="model_id", columns="drug_name", values="auc", aggfunc="mean"
            )
            auc.index.name = "ModelID"
        else:
            auc = auc_long.rename(columns=dpc_to_name)
            auc = auc.loc[:, auc.columns.notna()]
            if auc.columns.duplicated().any():
                auc = auc.T.groupby(level=0).mean().T
    else:
        raw_auc = Q1 / "raw/prism_h25q2/REPURPOSINGAUCMatrix.csv"
        if not raw_auc.exists():
            raise FileNotFoundError(f"Missing PRISM AUC matrix: {auc_parq} or {raw_auc}")
        log(f"Loading raw PRISM AUC matrix CSV: {raw_auc}")
        auc = pd.read_csv(raw_auc, index_col=0)
        if any(str(i).startswith("DPC-") for i in auc.index[:5]):
            auc = auc.T
        auc.columns = [dpc_to_name.get(str(c).split(" ")[0], str(c).upper()) for c in auc.columns]
        if auc.columns.duplicated().any():
            auc = auc.T.groupby(level=0).mean().T
        auc.index.name = "ModelID"
    auc.to_parquet(OUT / "prism_auc.parquet")

    ic50 = pd.read_csv(Q1 / "raw/prism_h25q2/REPURPOSINGLog2IC50Matrix.csv", index_col=0)
    # Rows are DPC-*, columns are ACH-* -> transpose to ModelID x Drug
    if any(str(i).startswith("DPC-") for i in ic50.index[:5]):
        ic50 = ic50.T
    ic50.columns = [dpc_to_name.get(str(c).split(" ")[0], str(c).upper()) for c in ic50.columns]
    if ic50.columns.duplicated().any():
        ic50 = ic50.T.groupby(level=0).mean().T
    ic50.index.name = "ModelID"
    ic50.to_parquet(OUT / "prism_ic50.parquet")
    log(f"PRISM 25Q2 saved: AUC {auc.shape}, Log2IC50 {ic50.shape}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    meta, sidm_to_mid, cosmic_to_mid, name_to_mid = build_models()
    meta = build_cmp_mutations(meta, sidm_to_mid)
    meta.to_parquet(OUT / "models.parquet")
    build_depmap_mutations(meta)
    build_gdsc_screen(EXT / "GDSC1_fitted_dose_response_27Oct23.xlsx", "gdsc1", sidm_to_mid, cosmic_to_mid, name_to_mid)
    build_gdsc_screen(
        Q1 / "raw/gdsc2_r85/GDSC2_fitted_dose_response_27Oct23.xlsx", "gdsc2", sidm_to_mid, cosmic_to_mid, name_to_mid
    )
    build_ctrp(name_to_mid)
    build_prism()
    log(f"ALL STORE ARTIFACTS BUILT in {time.time() - t_all:.1f}s -> {OUT}")
    (OUT / "build_summary.txt").write_text("\n".join(LINES) + "\n")
    LOG.write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "prism_only":
        OUT.mkdir(parents=True, exist_ok=True)
        build_prism()
    else:
        main()
