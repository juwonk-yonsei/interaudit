#!/usr/bin/env python3
"""Supplementary Benchmark S1 (Protocol v2): Multi-Interaction Recovery (K=1,2,3) & Scalability (p=30..200).

Upgrades for WO-N06:
  - Uses packaged `interaudit.scan_pairs_with_pruning(screen_mode='znbr', inference='hc4')`
    (unsupervised y-free top-3 Z-neighbor RCS + Cribari-Neto HC4, zero post-selection leakage).
  - Runs N = 50 replications across ALL dimensions p in {30, 50, 100, 200} (fixing v1 N = 12 at p = 200).
  - Clearly labels greedy sequential conditional pruning as an empirical co-expression
    cluster-pruning heuristic (not a formal post-selection FDR guarantee).

Outputs:
  results/n37/multi_interaction_raw.csv
  results/n37/multi_interaction_summary.csv
  results/n37/scalability_raw.csv
  results/n37/scalability_summary.csv
  tables/tableS2a_multi_interaction.csv
  tables/tableS2b_scalability.csv
  tables/tableS2_scalability_multi.md
  figures/figS1_scalability_multi.{pdf,png}
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("INTERAUDIT_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT))

from interaudit.audit import _bh_fdr, scan_pairs_with_pruning
from interaudit.core import center_within, deterministic_seed, ols_fit, orthonormal_basis

OUT = ROOT / "results" / "n37"
TAB = ROOT / "tables"
FIG = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

BUNDLE = ROOT / "results" / "n32" / "sim_bundle.npz"
N_SUB = 400
FDR_Q = 0.10


def _select_correlated_genes(Z_all: np.ndarray, hubs: np.ndarray, p: int) -> np.ndarray:
    """Build a realistic p-gene DepMap panel: 5 hubs + correlated neighbors + diverse background."""
    hub_pick = list(hubs[: min(5, len(hubs))])
    C = np.abs(np.corrcoef(Z_all.T))
    np.fill_diagonal(C, -1.0)
    used = set(hub_pick)
    nbr_pick = []
    n_nbr_per_hub = 2 if p <= 50 else 4
    for h in hub_pick:
        order = np.argsort(-C[h])
        added = 0
        for cand in order:
            ci = int(cand)
            if ci not in used and C[h, ci] >= 0.45:
                nbr_pick.append(ci)
                used.add(ci)
                added += 1
                if added >= n_nbr_per_hub:
                    break
    rng_sel = np.random.default_rng(42 + p)
    pool = [k for k in range(Z_all.shape[1]) if k not in used]
    need = p - len(hub_pick) - len(nbr_pick)
    bg_pick = rng_sel.choice(pool, size=need, replace=False).tolist()
    return np.array(hub_pick + nbr_pick + bg_pick, dtype=int)


def _pick_true_pairs(R: np.ndarray, K: int, rep: int) -> list[tuple[int, int]]:
    """Choose K distinct moderately correlated pairs (for K=3, includes 1 shared-gene hub topology)."""
    p = R.shape[0]
    cands = [(i, j) for i in range(1, p) for j in range(i + 1, p) if 0.10 <= R[i, j] <= 0.40]
    if len(cands) < 20:
        cands = [(i, j) for i in range(1, p) for j in range(i + 1, p)]
    rng = np.random.default_rng(9000 + 131 * K + rep)
    chosen: list[tuple[int, int]] = []
    used_genes: set[int] = set()
    order = rng.permutation(len(cands))

    for idx in order:
        i, j = cands[int(idx)]
        if i not in used_genes and j not in used_genes:
            chosen.append((i, j))
            used_genes.update([i, j])
            if len(chosen) == min(K, 2):
                break
    if K >= 3:
        hub_g = chosen[0][0]
        for g2 in rng.permutation(p):
            g2 = int(g2)
            if g2 != 0 and g2 not in used_genes:
                pair3 = (min(hub_g, g2), max(hub_g, g2))
                if pair3 not in chosen:
                    chosen.append(pair3)
                    used_genes.add(g2)
                    break
    return chosen


def eval_multi_one(args: tuple) -> dict:
    K, rep, X, codes, true_pairs = args
    rng = np.random.default_rng(deterministic_seed("multi", K, rep))
    n, p = X.shape
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    m = len(pairs)

    # Out-of-grid M1 threshold hinge on hub 0 (q85) + K simultaneous bilinear interactions
    h0 = X[:, 0]
    hinge = np.maximum(0.0, h0 - np.quantile(h0, 0.85))
    hinge = hinge / (hinge.std() + 1e-8)
    y = 0.80 * hinge + rng.standard_normal(n)
    beta_inter = 0.48
    for (ti, tj) in true_pairs:
        prod = X[:, ti] * X[:, tj]
        prod = (prod - prod.mean()) / (prod.std() + 1e-8)
        y = y + 0.30 * X[:, ti] - 0.25 * X[:, tj] + beta_inter * prod
    y = center_within(y, codes)

    # Baselines: Naive OLS & OLS+HC3 (linear mains)
    p_ols = np.ones(m)
    p_hc3 = np.ones(m)
    for idx, (i, j) in enumerate(pairs):
        Q_lin = orthonormal_basis([X[:, i], X[:, j]], codes)
        fl = ols_fit(y, X[:, i] * X[:, j], Q_lin, codes, compute_drop=False, compute_bm=False)
        p_ols[idx] = fl.p_ols
        p_hc3[idx] = fl.p_hc3

    t0 = time.time()
    ia = scan_pairs_with_pruning(
        y, X, codes, fdr_q=FDR_Q, screen_mode="znbr", inference="hc4",
        k_neighbors=3, n_knots=4, max_cond_steps=8,
        seed=deterministic_seed("scan_multi", K, rep),
    )
    dt = time.time() - t0

    true_set = set(true_pairs)

    def metrics(sel_pairs: list[tuple[int, int]]) -> tuple[int, int, float, float]:
        sel_set = set(sel_pairs)
        tp = len(sel_set & true_set)
        fp = len(sel_set - true_set)
        rec = tp / len(true_set)
        fdr = fp / len(sel_set) if len(sel_set) > 0 else 0.0
        return tp, fp, rec, fdr

    ols_sel = [pairs[k] for k in np.flatnonzero(_bh_fdr(p_ols) <= FDR_Q)]
    hc3_sel = [pairs[k] for k in np.flatnonzero(_bh_fdr(p_hc3) <= FDR_Q)]

    out = {"K": K, "rep": rep, "ia_sec": round(dt, 3)}
    for tag, sel in [
        ("ols", ols_sel),
        ("hc3", hc3_sel),
        ("ia_marg", ia["marginal_selected"]),
        ("ia_cond", ia["cond_selected"]),
    ]:
        tp, fp, rec, fdr = metrics(sel)
        out[f"{tag}_tp"] = tp
        out[f"{tag}_fp"] = fp
        out[f"{tag}_rec"] = rec
        out[f"{tag}_allk"] = int(tp == K)
        out[f"{tag}_fdr"] = fdr
    return out


def eval_scale_one(args: tuple) -> dict:
    p, mode, rep, X, codes, true_pairs = args
    rng = np.random.default_rng(deterministic_seed("scale", p, mode, rep))
    n = X.shape[0]
    h0 = X[:, 0]
    hinge = np.maximum(0.0, h0 - np.quantile(h0, 0.85))
    hinge = hinge / (hinge.std() + 1e-8)

    if mode == "null_thresh":
        y = 1.50 * hinge + 0.40 * X[:, 1] - 0.30 * X[:, 2] + rng.standard_normal(n)
    else:
        y = 0.80 * hinge + rng.standard_normal(n)
        for (ti, tj) in true_pairs:
            prod = X[:, ti] * X[:, tj]
            prod = (prod - prod.mean()) / (prod.std() + 1e-8)
            y = y + 0.30 * X[:, ti] - 0.25 * X[:, tj] + 0.55 * prod
    y = center_within(y, codes)

    tracemalloc.start()
    t0 = time.time()
    ia = scan_pairs_with_pruning(
        y, X, codes, fdr_q=FDR_Q, screen_mode="znbr", inference="hc4",
        k_neighbors=3, n_knots=4, max_cond_steps=8,
        seed=deterministic_seed("scan_scale", p, mode, rep),
    )
    dt = time.time() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    true_set = set(true_pairs)
    sel_m = set(ia["marginal_selected"])
    sel_c = set(ia["cond_selected"])

    if mode == "null_thresh":
        return {
            "p": p, "m": p * (p - 1) // 2, "mode": mode, "rep": rep,
            "sec": round(dt, 3), "peak_mb": round(peak_bytes / (1024 * 1024), 2),
            "marg_fp": len(sel_m), "marg_any_fp": int(len(sel_m) > 0),
            "cond_fp": len(sel_c), "cond_any_fp": int(len(sel_c) > 0),
            "cond_rec": np.nan, "cond_fdr": float(len(sel_c) > 0),
            "marg_rec": np.nan, "marg_fdr": float(len(sel_m) > 0),
        }
    else:
        tp_c = len(sel_c & true_set)
        fp_c = len(sel_c - true_set)
        tp_m = len(sel_m & true_set)
        fp_m = len(sel_m - true_set)
        return {
            "p": p, "m": p * (p - 1) // 2, "mode": mode, "rep": rep,
            "sec": round(dt, 3), "peak_mb": round(peak_bytes / (1024 * 1024), 2),
            "marg_fp": fp_m, "marg_any_fp": int(fp_m > 0),
            "cond_fp": fp_c, "cond_any_fp": int(fp_c > 0),
            "cond_rec": tp_c / len(true_set),
            "cond_fdr": fp_c / len(sel_c) if len(sel_c) > 0 else 0.0,
            "marg_rec": tp_m / len(true_set),
            "marg_fdr": fp_m / len(sel_m) if len(sel_m) > 0 else 0.0,
        }


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def make_fig_s1(sum_multi: pd.DataFrame, sum_scale: pd.DataFrame, *, save=True):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
        "axes.titleweight": "bold", "axes.labelsize": 8.5, "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8, "legend.fontsize": 7.2,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    C_NAIVE, C_HC3, C_MARG, C_COND, C_GREEN = "#D55E00", "#E69F00", "#56B4E9", "#0072B2", "#009E73"

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]})

    # Panel A: Multi-Interaction Recall & Realized FDR across K=1, 2, 3 (p=30)
    ax = axes[0]
    ks = [1, 2, 3]
    x = np.arange(len(ks))
    w = 0.19
    m_list = [
        ("naive_ols_BH10", "Naive OLS", C_NAIVE),
        ("ols_hc3_BH10", "OLS+HC3", C_HC3),
        ("interaudit_znbr_HC4_BH10", "InterAudit (y-free Z-nbr)", C_MARG),
        ("interaudit_cond_heuristic", "InterAudit + Cond. (heur.)", C_COND),
    ]
    for mi, (mk, ml, col) in enumerate(m_list):
        recs = [float(sum_multi[(sum_multi["K"] == k) & (sum_multi["method"] == mk)]["mean_recall"].iloc[0]) for k in ks]
        fdrs = [float(sum_multi[(sum_multi["K"] == k) & (sum_multi["method"] == mk)]["realized_fdr"].iloc[0]) for k in ks]
        pos = x + (mi - 1.5) * w
        ax.bar(pos, recs, width=w, color=col, label=ml, edgecolor="white", linewidth=0.4)
        for px, rv, fv in zip(pos, recs, fdrs):
            if mk == "interaudit_cond_heuristic":
                ax.text(px + 0.02, rv + 0.03, f"{100*rv:.0f}%\nFDR={fv:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_COND)
    ax.set_xticks(x)
    ax.set_xticklabels(["K = 1\n(1 pair)", "K = 2\n(2 disjoint)", "K = 3\n(2+shared hub)"])
    ax.set_ylim(0, 1.40)
    ax.set_ylabel("Per-pair recall (Sensitivity)")
    ax.set_title("A. Multi-Interaction Recovery (p=30, +M1, N=50)")
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=6.4)

    # Panel B: Scalability — Null FWER and K=2 Recall/FDR across p=30, 50, 100, 200 (N=50 each!)
    ax = axes[1]
    ps = [30, 50, 100, 200]
    x = np.arange(len(ps))
    null_sub = sum_scale[sum_scale["mode"] == "null_thresh"].set_index("p")
    pwr_sub = sum_scale[sum_scale["mode"] == "power_K2"].set_index("p")

    fwer_c = [float(null_sub.loc[p, "cond_fwer"]) for p in ps]
    rec_c = [float(pwr_sub.loc[p, "cond_recall"]) for p in ps]
    fdr_c = [float(pwr_sub.loc[p, "cond_fdr"]) for p in ps]

    wb = 0.25
    ax.bar(x - wb, rec_c, width=wb, color=C_COND, label="K=2 Recall (Cond. heur.)")
    ax.bar(x, fdr_c, width=wb, color=C_HC3, label="K=2 Realized FDR")
    ax.bar(x + wb, fwer_c, width=wb, color=C_GREEN, label="M1 Null FWER")
    ax.axhline(0.10, color="black", linestyle="--", linewidth=0.8, label="Target 0.10")
    for xi, (rv, fv, nv) in enumerate(zip(rec_c, fdr_c, fwer_c)):
        ax.text(xi - wb, rv + 0.025, f"{100*rv:.0f}%", ha="center", fontsize=6.8, color=C_COND, fontweight="bold")
        ax.text(xi, fv + 0.025, f"{fv:.2f}", ha="center", fontsize=6.6, color="#996300")
        ax.text(xi + wb, nv + 0.025, f"{nv:.2f}", ha="center", fontsize=6.6, color=C_GREEN)
    ax.set_xticks(x)
    ax.set_xticklabels([f"p={p}\n({p*(p-1)//2:,})" for p in ps])
    ax.set_ylim(0, 1.38)
    ax.set_ylabel("Rate / Proportion")
    ax.set_title("B. Scalability Calibration & K=2 Power (N=50/cell)")
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=6.4)

    # Panel C: Single-Core Runtime & Peak Memory across m = 435 .. 19,900 pairs
    ax = axes[2]
    ms = [p * (p - 1) // 2 for p in ps]
    sec_null = [float(null_sub.loc[p, "mean_sec"]) for p in ps]
    sec_pwr = [float(pwr_sub.loc[p, "mean_sec"]) for p in ps]
    mem_pwr = [float(pwr_sub.loc[p, "peak_mb"]) for p in ps]

    ax.plot(ms, sec_null, marker="o", color=C_GREEN, linewidth=1.8, label="M1 Null runtime (1 core)")
    ax.plot(ms, sec_pwr, marker="s", color=C_COND, linewidth=1.8, label="K=2 Power runtime (1 core)")
    for mval, sn, sp in zip(ms, sec_null, sec_pwr):
        ax.text(mval, sp * 1.18, f"{sp:.2f}s", ha="center", fontsize=6.9, color=C_COND)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(max(0.05, min(sec_null) * 0.4), max(sec_pwr) * 3.5)
    ax.set_xlabel("Number of candidate pairs m (log scale)")
    ax.set_ylabel("Single-core wall-clock runtime (s)")
    ax.set_title("C. Analytical Z-nbr+HC4 Scaling (n=400)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(ms, mem_pwr, marker="^", linestyle=":", color="#CC79A7", linewidth=1.5, label="Peak RAM (MB)")
    ax2.set_ylabel("Peak traced memory (MB)", color="#CC79A7")
    ax2.tick_params(axis="y", colors="#CC79A7")
    ax2.set_ylim(0, max(mem_pwr) * 1.6 + 10)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=6.6)

    fig.tight_layout()
    if not save:  # Allow typesetting from archived summaries without rerunning the benchmark.
        return fig
    fig.savefig(FIG / "figS1_scalability_multi.pdf", bbox_inches="tight")
    fig.savefig(FIG / "figS1_scalability_multi.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[figS1] saved figures/figS1_scalability_multi.{pdf,png}")


def main(n_jobs: int = 8) -> None:
    b = np.load(BUNDLE, allow_pickle=True)
    Z_all = b["Z"].astype(np.float64)
    codes_all = b["codes"].astype(np.int64)
    hubs = b["hub_idx"].astype(np.int64)

    # --- Experiment A: Multi-Interaction Recovery (K = 1, 2, 3; p = 30; N_REP = 50) ---
    idx30 = _select_correlated_genes(Z_all, hubs, 30)
    Z30 = Z_all[:, idx30]
    R30 = np.abs(np.corrcoef(Z30.T))
    np.fill_diagonal(R30, 0.0)

    tasks_a = []
    rng_a = np.random.default_rng(20261218)
    for K in [1, 2, 3]:
        for rep in range(50):
            sub = np.sort(rng_a.choice(len(codes_all), size=N_SUB, replace=False))
            _, c = np.unique(codes_all[sub], return_inverse=True)
            X = center_within(Z30[sub], c)
            X = X / np.where(X.std(0) < 1e-8, 1.0, X.std(0))
            tp = _pick_true_pairs(R30, K, rep)
            tasks_a.append((K, rep, X, c, tp))

    t0 = time.time()
    res_a = []
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        futs = [ex.submit(eval_multi_one, t) for t in tasks_a]
        for k, f in enumerate(as_completed(futs), 1):
            res_a.append(f.result())
            if k % 50 == 0 or k == len(tasks_a):
                print(f"[Multi-K] {k}/{len(tasks_a)} ({time.time()-t0:.1f}s)", flush=True)
    df_a = pd.DataFrame(res_a).sort_values(["K", "rep"]).reset_index(drop=True)
    df_a.to_csv(OUT / "multi_interaction_raw.csv", index=False)

    sum_a_rows = []
    for K, g in df_a.groupby("K"):
        for mname, tag in [
            ("naive_ols_BH10", "ols"),
            ("ols_hc3_BH10", "hc3"),
            ("interaudit_znbr_HC4_BH10", "ia_marg"),
            ("interaudit_cond_heuristic", "ia_cond"),
        ]:
            sum_a_rows.append({
                "K": int(K),
                "method": mname,
                "n_reps": len(g),
                "mean_recall": round(float(g[f"{tag}_rec"].mean()), 4),
                "all_K_exact_rate": round(float(g[f"{tag}_allk"].mean()), 4),
                "mean_fp_pairs": round(float(g[f"{tag}_fp"].mean()), 2),
                "realized_fdr": round(float(g[f"{tag}_fdr"].mean()), 4),
            })
    sum_a = pd.DataFrame(sum_a_rows)
    sum_a.to_csv(OUT / "multi_interaction_summary.csv", index=False)
    print("\n=== EXPERIMENT S1-A: MULTI-INTERACTION RECOVERY (p=30, N=50, y-free Z-nbr + HC4) ===")
    print(sum_a.to_string(index=False), flush=True)

    # --- Experiment B: High-Dimensional Scalability (p = 30, 50, 100, 200; N = 50 EACH!) ---
    scale_plan = [(30, 50), (50, 50), (100, 50), (200, 50)]
    tasks_b = []
    rng_b = np.random.default_rng(20261219)
    for p, n_rep in scale_plan:
        idxp = _select_correlated_genes(Z_all, hubs, p)
        Zp = Z_all[:, idxp]
        Rp = np.abs(np.corrcoef(Zp.T))
        np.fill_diagonal(Rp, 0.0)
        for mode in ["null_thresh", "power_K2"]:
            for rep in range(n_rep):
                sub = np.sort(rng_b.choice(len(codes_all), size=N_SUB, replace=False))
                _, c = np.unique(codes_all[sub], return_inverse=True)
                X = center_within(Zp[sub], c)
                X = X / np.where(X.std(0) < 1e-8, 1.0, X.std(0))
                tp = _pick_true_pairs(Rp, 2, rep) if mode == "power_K2" else []
                tasks_b.append((p, mode, rep, X, c, tp))

    t1 = time.time()
    res_b = []
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        futs = [ex.submit(eval_scale_one, t) for t in tasks_b]
        for k, f in enumerate(as_completed(futs), 1):
            res_b.append(f.result())
            if k % 50 == 0 or k == len(tasks_b):
                print(f"[Scale] {k}/{len(tasks_b)} ({time.time()-t1:.1f}s)", flush=True)
    df_b = pd.DataFrame(res_b).sort_values(["p", "mode", "rep"]).reset_index(drop=True)
    df_b.to_csv(OUT / "scalability_raw.csv", index=False)

    sum_b_rows = []
    for (p, mode), g in df_b.groupby(["p", "mode"], sort=True):
        sum_b_rows.append({
            "p": int(p),
            "m_pairs": int(p * (p - 1) // 2),
            "mode": mode,
            "n_reps": len(g),
            "mean_sec": round(float(g["sec"].mean()), 2),
            "peak_mb": round(float(g["peak_mb"].max()), 1),
            "marg_fwer": round(float(g["marg_any_fp"].mean()), 3),
            "cond_fwer": round(float(g["cond_any_fp"].mean()), 3),
            "cond_mean_fp": round(float(g["cond_fp"].mean()), 2),
            "cond_recall": round(float(g["cond_rec"].mean()), 3) if mode == "power_K2" else np.nan,
            "cond_fdr": round(float(g["cond_fdr"].mean()), 3),
        })
    sum_b = pd.DataFrame(sum_b_rows)
    sum_b.to_csv(OUT / "scalability_summary.csv", index=False)
    print("\n=== EXPERIMENT S1-B: HIGH-DIMENSIONAL SCALABILITY (p=30..200, N=50 each!) ===")
    print(sum_b.to_string(index=False), flush=True)

    sum_a.to_csv(TAB / "tableS2a_multi_interaction.csv", index=False)
    sum_b.to_csv(TAB / "tableS2b_scalability.csv", index=False)
    sum_b_md = sum_b.copy()
    sum_b_md["cond_recall"] = sum_b_md["cond_recall"].map(lambda v: "—" if pd.isna(v) else f"{v:.3f}")
    md = (
        "### Supplementary Table S2A. Simultaneous Multi-Interaction Recovery (K = 1, 2, 3 Planted Pairs + M1 Hinge, p = 30, 435 Pairs, N = 50; Unsupervised Z-neighbor RCS + HC4)\n\n"
        + df_to_md(sum_a)
        + "\n### Supplementary Table S2B. High-Dimensional Scalability, Memory, M1 Calibration, and K = 2 Recovery (p = 30 to 200, n = 400, N = 50 per cell)\n\n"
        + df_to_md(sum_b_md)
        + "\n*Note: Sequential conditional pruning (`interaudit_cond_heuristic`) is an empirical co-expression cluster-pruning heuristic that reduces proxy spillover relative to marginal BH, not a formal post-selection conditional FDR guarantee.*\n"
    )
    (TAB / "tableS2_scalability_multi.md").write_text(md)

    make_fig_s1(sum_a, sum_b)
    print("[n37] Done.")


if __name__ == "__main__":
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    main(jobs)
