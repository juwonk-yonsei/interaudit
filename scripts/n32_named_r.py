#!/usr/bin/env python3
"""Part C of WO-N06 simulation benchmark (Fair Defaults + Packaged API):
Head-to-head comparison against named multi-feature interaction methods
(`glinternet` with nLambda=50, lambdaMinRatio=0.01; `hierNet` with diagonal=TRUE,
nlam=20, flmin=0.01) alongside `naive_ols`, `ols_hc3`, and packaged
`interaudit.scan_pairs_with_pruning(screen_mode='znbr', inference='hc4')` (y-free!).

Design (real DepMap correlated covariates, p=30 features -> 435 pairs, n=400, N_REP=50):
  1. C_null_clean  : pure Gaussian null + linear main effects
  2. C_null_thresh : M1 hard null — q85 hinge main effect on hub gene 0
  3. C_null_hetero : M4 hard null — heteroscedastic error driven by hub gene 0 tail
  4. C_power_inter : True bilinear interaction planted on a real correlated pair + M1 hinge
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("INTERAUDIT_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT))

from interaudit.audit import _bh_fdr, scan_pairs_with_pruning
from interaudit.core import center_within, deterministic_seed, ols_fit, orthonormal_basis

OUT = ROOT / "results" / "n32" / "named_r"
BUNDLE = ROOT / "results" / "n32" / "sim_bundle.npz"
R_SCRIPT = ROOT / "scripts" / "n32_named_r.R"

N_REP = 50
P_FEAT = 30
N_SUB = 400
FDR_Q = 0.10


def generate_datasets() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    b = np.load(BUNDLE, allow_pickle=True)
    Z_all = b["Z"].astype(np.float64)
    codes_all = b["codes"].astype(np.int64)
    hubs = b["hub_idx"].astype(np.int64)
    z_names = [f"G{k:03d}" for k in range(Z_all.shape[1])]

    hub_pick = list(hubs[:5])
    C = np.abs(np.corrcoef(Z_all.T))
    np.fill_diagonal(C, -1.0)
    nbr_pick = []
    used = set(hub_pick)
    for h in hub_pick:
        order = np.argsort(-C[h])
        added = 0
        for cand in order:
            if int(cand) not in used and C[h, cand] >= 0.45:
                nbr_pick.append(int(cand))
                used.add(int(cand))
                added += 1
                if added >= 2:
                    break
    rng_sel = np.random.default_rng(42)
    pool_bg = [k for k in range(Z_all.shape[1]) if k not in used]
    bg_pick = rng_sel.choice(pool_bg, size=P_FEAT - len(hub_pick) - len(nbr_pick), replace=False).tolist()
    feat_idx = np.array(hub_pick + nbr_pick + bg_pick, dtype=int)
    feat_names = [str(z_names[k]) for k in feat_idx]

    Z30_full = Z_all[:, feat_idx]
    R30 = np.abs(np.corrcoef(Z30_full.T))
    np.fill_diagonal(R30, 0.0)
    print(
        f"[Part C] Selected p={P_FEAT} realistic DepMap genes: median max|r|={np.median(R30.max(1)):.2f}, "
        f"pairs with |r|>0.5: {int((R30 > 0.5).sum() // 2)}/435",
        flush=True,
    )

    cand_pairs = [(i, j) for i in range(P_FEAT) for j in range(i + 1, P_FEAT) if 0.10 <= R30[i, j] <= 0.45]
    if not cand_pairs:
        cand_pairs = [(0, 15)]

    scenarios = ["C_null_clean", "C_null_thresh", "C_null_hetero", "C_power_inter"]
    manifest_rows = []
    rng = np.random.default_rng(20261218)

    for scen in scenarios:
        for rep in range(N_REP):
            sub = np.sort(rng.choice(len(codes_all), size=N_SUB, replace=False))
            _, codes = np.unique(codes_all[sub], return_inverse=True)
            X = center_within(Z30_full[sub], codes)
            sd = X.std(axis=0)
            X = X / np.where(sd < 1e-8, 1.0, sd)

            eps = rng.standard_normal(N_SUB)
            true_i, true_j = -1, -1

            if scen == "C_null_clean":
                y = 0.55 * X[:, 0] - 0.45 * X[:, 1] + 0.35 * X[:, 2] + eps
            elif scen == "C_null_thresh":
                h0 = X[:, 0]
                hinge = np.maximum(0.0, h0 - np.quantile(h0, 0.85))
                hinge = hinge / (hinge.std() + 1e-8)
                y = 1.60 * hinge + 0.40 * X[:, 1] - 0.30 * X[:, 2] + eps
            elif scen == "C_null_hetero":
                h0 = X[:, 0]
                high = (h0 >= np.quantile(h0, 0.75)).astype(float)
                sig = np.where(high > 0, 2.5, 0.6)
                y = 0.50 * X[:, 0] - 0.35 * X[:, 1] + sig * eps
            elif scen == "C_power_inter":
                ti, tj = cand_pairs[rep % len(cand_pairs)]
                true_i, true_j = int(ti), int(tj)
                prod = X[:, ti] * X[:, tj]
                prod = (prod - prod.mean()) / (prod.std() + 1e-8)
                h0 = X[:, 0]
                hinge = np.maximum(0.0, h0 - np.quantile(h0, 0.85))
                hinge = hinge / (hinge.std() + 1e-8)
                y = 0.80 * hinge + 0.40 * X[:, ti] - 0.35 * X[:, tj] + 0.45 * prod + eps
            else:
                raise ValueError(scen)

            y = center_within(y, codes)

            x_file = f"{scen}_r{rep:03d}_X.csv"
            y_file = f"{scen}_r{rep:03d}_y.csv"
            c_file = f"{scen}_r{rep:03d}_codes.npy"
            pd.DataFrame(X, columns=feat_names).to_csv(OUT / x_file, index=False)
            pd.DataFrame({"y": y}).to_csv(OUT / y_file, index=False)
            np.save(OUT / c_file, codes)

            manifest_rows.append(
                {
                    "scenario": scen,
                    "rep": rep,
                    "n": N_SUB,
                    "p": P_FEAT,
                    "x_file": x_file,
                    "y_file": y_file,
                    "c_file": c_file,
                    "true_i_1based": (true_i + 1) if true_i >= 0 else 0,
                    "true_j_1based": (true_j + 1) if true_j >= 0 else 0,
                    "true_name_i": feat_names[true_i] if true_i >= 0 else "",
                    "true_name_j": feat_names[true_j] if true_j >= 0 else "",
                    "gl_seed": 10000 + rep * 17 + (rep % 25) + 1,
                    "hn_seed": 20000 + rep * 17 + (rep % 25) + 1,
                }
            )

    man = pd.DataFrame(manifest_rows)
    man.to_csv(OUT / "manifest.csv", index=False)
    print(f"[Part C] Generated {len(man)} datasets in {OUT}", flush=True)
    return man


def eval_python_one(row_dict: dict) -> dict:
    """Evaluate Naive OLS, OLS+HC3, and packaged `interaudit.scan_pairs_with_pruning`."""
    X = pd.read_csv(OUT / row_dict["x_file"]).to_numpy(dtype=np.float64)
    y = pd.read_csv(OUT / row_dict["y_file"])["y"].to_numpy(dtype=np.float64)
    codes = np.load(OUT / row_dict["c_file"])
    n, p = X.shape
    ti = int(row_dict["true_i_1based"]) - 1
    tj = int(row_dict["true_j_1based"]) - 1
    true_pair = (min(ti, tj), max(ti, tj)) if (ti >= 0 and tj >= 0) else None

    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    m = len(pairs)

    p_ols = np.ones(m)
    p_hc3 = np.ones(m)
    for idx, (i, j) in enumerate(pairs):
        Q_lin = orthonormal_basis([X[:, i], X[:, j]], codes)
        f_lin = ols_fit(y, X[:, i] * X[:, j], Q_lin, codes, compute_drop=False, compute_bm=False)
        p_ols[idx] = f_lin.p_ols
        p_hc3[idx] = f_lin.p_hc3

    # Directly invoke the packaged interaudit API (zero hand-rolled duplication!)
    # 1. Primary Protocol v2: unsupervised y-free Z-neighbor RCS + HC4
    t0 = time.time()
    ia_znbr = scan_pairs_with_pruning(
        y, X, codes, fdr_q=FDR_Q, screen_mode="znbr", inference="hc4",
        k_neighbors=3, n_knots=4, max_cond_steps=8,
        seed=deterministic_seed("partC_znbr", row_dict["scenario"], row_dict["rep"]),
    )
    py_sec = time.time() - t0

    # 2. Comparison: pure RCS + HC4 (no neighbor adjustment)
    ia_rcs = scan_pairs_with_pruning(
        y, X, codes, fdr_q=FDR_Q, screen_mode="rcs", inference="hc4",
        n_knots=4, max_cond_steps=8,
        seed=deterministic_seed("partC_rcs", row_dict["scenario"], row_dict["rep"]),
    )

    def _cnt(sel_pairs: list[tuple[int, int]]) -> tuple[int, int]:
        s = set(sel_pairs)
        return len(s), int(true_pair in s) if true_pair is not None else 0

    ols_sel = [pairs[k] for k in np.flatnonzero(_bh_fdr(p_ols) <= FDR_Q)]
    hc3_sel = [pairs[k] for k in np.flatnonzero(_bh_fdr(p_hc3) <= FDR_Q)]
    ols_n, ols_hit = _cnt(ols_sel)
    hc3_n, hc3_hit = _cnt(hc3_sel)
    rcs_n, rcs_hit = _cnt(ia_rcs["marginal_selected"])
    ia_n, ia_hit = _cnt(ia_znbr["marginal_selected"])
    ia_cond_n, ia_cond_hit = _cnt(ia_znbr["cond_selected"])

    return {
        "scenario": row_dict["scenario"],
        "rep": int(row_dict["rep"]),
        "ols_n": ols_n, "ols_hit": ols_hit,
        "hc3_n": hc3_n, "hc3_hit": hc3_hit,
        "rcs_n": rcs_n, "rcs_hit": rcs_hit,
        "ia_n": ia_n, "ia_hit": ia_hit,
        "ia_cond_n": ia_cond_n, "ia_cond_hit": ia_cond_hit,
        "py_sec": round(py_sec, 3),
    }


def run_all(n_jobs: int = 8, r_only: bool = False, py_only: bool = False) -> None:
    if r_only and (OUT / "manifest.csv").exists() and (OUT / "python_results.csv").exists():
        man = pd.read_csv(OUT / "manifest.csv")
        py_df = pd.read_csv(OUT / "python_results.csv")
        print(f"[Part C] Reusing existing {len(man)} datasets & python_results.csv", flush=True)
    else:
        if (OUT / "manifest.csv").exists():
            man = pd.read_csv(OUT / "manifest.csv")
            print(f"[Part C] Reusing existing {len(man)} datasets in {OUT}", flush=True)
        else:
            man = generate_datasets()
        rows = man.to_dict("records")

        t0 = time.time()
        py_res = []
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futs = [ex.submit(eval_python_one, r) for r in rows]
            for k, f in enumerate(as_completed(futs), 1):
                py_res.append(f.result())
                if k % 50 == 0 or k == len(rows):
                    print(f"[Python] {k}/{len(rows)} ({time.time() - t0:.1f}s)", flush=True)
        py_df = pd.DataFrame(py_res).sort_values(["scenario", "rep"]).reset_index(drop=True)
        py_df.to_csv(OUT / "python_results.csv", index=False)

    if py_only and (OUT / "r_results.csv").exists():
        r_df = pd.read_csv(OUT / "r_results.csv")
        print(f"[R] Reusing existing {len(r_df)} rows from r_results.csv", flush=True)
    else:
        r_jobs = min(8, n_jobs)
        idx_chunks = [arr for arr in np.array_split(np.arange(len(man)), r_jobs) if len(arr) > 0]
        procs = []
        shard_outs = []
        t1 = time.time()
        for s_idx, idx_arr in enumerate(idx_chunks):
            s_dir = OUT / f"shard_{s_idx}"
            s_dir.mkdir(exist_ok=True)
            sdf2 = man.iloc[idx_arr].copy()
            sdf2["x_file"] = "../" + sdf2["x_file"]
            sdf2["y_file"] = "../" + sdf2["y_file"]
            sdf2.to_csv(s_dir / "manifest.csv", index=False)
            s_out = OUT / f"r_shard_{s_idx}.csv"
            shard_outs.append(s_out)
            p = subprocess.Popen(["Rscript", str(R_SCRIPT), str(s_dir), str(s_out)])
            procs.append(p)
        for p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"R shard exited with code {rc}")
        r_df = pd.concat([pd.read_csv(f) for f in shard_outs], ignore_index=True)
        r_df = r_df.sort_values(["scenario", "rep"]).reset_index(drop=True)
        r_df.to_csv(OUT / "r_results.csv", index=False)
        print(f"[R] All {len(r_df)} datasets finished with package defaults in {time.time() - t1:.1f}s", flush=True)

    merged = py_df.merge(r_df, on=["scenario", "rep"], how="inner")
    assert len(merged) == len(man), f"Merge mismatch: {len(merged)} vs {len(man)}"
    merged.to_csv(OUT / "named_comparison_raw.csv", index=False)

    summary_rows = []
    methods = [
        ("naive_ols_BH10", "ols_n", "ols_hit"),
        ("ols_hc3_BH10", "hc3_n", "hc3_hit"),
        ("glinternet_min", "gl_n_min", "gl_hit_min"),
        ("glinternet_1se", "gl_n_1se", "gl_hit_1se"),
        ("hierNet_min", "hn_n_min", "hn_hit_min"),
        ("hierNet_1se", "hn_n_1se", "hn_hit_1se"),
        ("interaudit_rcs_HC4_BH10", "rcs_n", "rcs_hit"),
        ("interaudit_znbr_HC4_BH10", "ia_n", "ia_hit"),
        ("interaudit_cond_heuristic", "ia_cond_n", "ia_cond_hit"),
    ]
    for scen, g in merged.groupby("scenario", sort=False):
        is_null = scen != "C_power_inter"
        for mname, ncol, hcol in methods:
            n_arr = g[ncol].to_numpy(dtype=float)
            h_arr = g[hcol].to_numpy(dtype=float)
            valid = np.isfinite(n_arr)
            n_arr, h_arr = n_arr[valid], h_arr[valid]
            any_fp = float(np.mean((n_arr - (0 if is_null else h_arr)) > 0))
            mean_fp = float(np.mean(n_arr - (0 if is_null else h_arr)))
            power = float(np.mean(h_arr)) if not is_null else np.nan
            fdr = float(np.mean(np.where(n_arr > 0, (n_arr - (0 if is_null else h_arr)) / np.maximum(n_arr, 1), 0.0)))
            summary_rows.append(
                {
                    "scenario": scen,
                    "method": mname,
                    "n_reps": int(len(n_arr)),
                    "fwer_any_fp": round(any_fp, 4),
                    "mean_fp_pairs": round(mean_fp, 2),
                    "realized_fdr": round(fdr, 4),
                    "power_true_pair": round(power, 4) if np.isfinite(power) else np.nan,
                }
            )
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT / "named_comparison_summary.csv", index=False)
    print("\n=== PART C SUMMARY (Fair R defaults + Packaged y-free Z-nbr HC4, N_REP=50) ===")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else 8
    r_only = "--r-only" in sys.argv
    py_only = "--py-only" in sys.argv
    run_all(jobs, r_only=r_only, py_only=py_only)
