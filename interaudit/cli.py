"""Command-line interface for interaudit (audit, scan, kernel, power-atlas)."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from .audit import run_ablation_ladder, scan_pairs_with_pruning
from .core import collapse_rare_lineages, factorize_codes
from .kernel import build_augmented_null, quadratic_kernel_test
from .power import build_power_atlas


def _safe_str_col(df: pd.DataFrame, col: str | None) -> np.ndarray | None:
    if not col:
        return None
    return df[col].fillna("Unknown").astype(str).to_numpy()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="interaudit",
        description="Calibrated interaction testing and false-positive auditing for pharmacogenomics",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. audit
    p_aud = sub.add_parser("audit", help="Run Protocol v2 nested ablation audit on a CSV table")
    p_aud.add_argument("--input", required=True, help="Input CSV with response and feature columns")
    p_aud.add_argument("--y", required=True, help="Response column (e.g. AUC or LN_IC50)")
    p_aud.add_argument("--a", required=True, help="Feature A column")
    p_aud.add_argument("--b", required=True, help="Feature B column")
    p_aud.add_argument("--a-binary", action="store_true", help="Treat feature A as binary indicator")
    p_aud.add_argument("--b-binary", action="store_true", help="Treat feature B as binary indicator")
    p_aud.add_argument("--a-driver", default=None, help="Optional driver-only column for feature A")
    p_aud.add_argument("--b-driver", default=None, help="Optional driver-only column for feature B")
    p_aud.add_argument("--lineage", default=None, help="Lineage/tissue column (NaN-safe)")
    p_aud.add_argument("--tmb", default=None, help="TMB column")
    p_aud.add_argument("--msi", default=None, help="MSI score column")
    p_aud.add_argument("--sex", default=None, help="Donor sex column (NaN-safe)")
    p_aud.add_argument("--chry", default=None, help="Optional chrY expression mean column")
    p_aud.add_argument("--logic", default="AND", choices=["AND", "OR", "product", "ratio", "mut_x_lineage"])
    p_aud.add_argument("--faithful-tier", default="driver", choices=["driver", "all_nonsyn", "continuous"])
    p_aud.add_argument("--sign", type=int, default=0, choices=[-1, 0, 1])
    p_aud.add_argument("--min-cell", type=int, default=5)
    p_aud.add_argument("--min-lineage-n", type=int, default=5)
    p_aud.add_argument("--perms", type=int, default=9999)
    p_aud.add_argument("--seed", type=int, default=0)

    # 2. scan
    p_scn = sub.add_parser("scan", help="Run pairwise interaction scan with M1+M4 safeguards")
    p_scn.add_argument("--input", required=True, help="Input CSV with response, lineage, and numeric features")
    p_scn.add_argument("--y", required=True, help="Response column")
    p_scn.add_argument("--lineage", required=True, help="Lineage column")
    p_scn.add_argument("--features", default=None, help="Comma-separated feature columns (default: all other numeric cols)")
    p_scn.add_argument("--fdr-q", type=float, default=0.10)
    p_scn.add_argument("--screen-mode", default="znbr", choices=["znbr", "rcs", "threshold"])
    p_scn.add_argument("--inference", default="hc4", choices=["hc4", "wb", "fl"])
    p_scn.add_argument("--seed", type=int, default=0)

    # 3. kernel
    p_krn = sub.add_parser("kernel", help="Run global off-diagonal quadratic kernel test")
    p_krn.add_argument("--input", required=True, help="Input CSV with response, lineage, and numeric features")
    p_krn.add_argument("--y", required=True, help="Response column")
    p_krn.add_argument("--lineage", default=None, help="Optional lineage column")
    p_krn.add_argument("--features", default=None, help="Comma-separated feature columns (default: all other numeric cols)")
    p_krn.add_argument("--n-pcs", type=int, default=5)
    p_krn.add_argument(
        "--linear-adjustment",
        default="auto",
        choices=["auto", "linear_z", "ridge_gcv", "none"],
        help="Linear main-effect adjustment (default: auto selects linear_z when p<<n or in-perm ridge_gcv when p>=n)",
    )
    p_krn.add_argument("--perms", type=int, default=999)
    p_krn.add_argument("--seed", type=int, default=0)

    # 4. power-atlas
    p_pwr = sub.add_parser("power-atlas", help="Compute continuous and binary interaction power atlas")
    p_pwr.add_argument("--out-prefix", default="power_atlas")

    args = parser.parse_args(argv)

    if args.cmd == "audit":
        df = pd.read_csv(args.input)
        cols = [args.y, args.a, args.b]
        if args.a_driver:
            cols.append(args.a_driver)
        if args.b_driver:
            cols.append(args.b_driver)
        df = df.dropna(subset=cols)
        extra = None
        if args.chry:
            ch = df[args.chry].to_numpy(float)
            med = float(np.nanmedian(ch)) if np.any(np.isfinite(ch)) else 0.0
            ch_imp = np.where(np.isfinite(ch), ch, med)
            if np.std(ch_imp) > 1e-8:
                extra = [ch_imp]
        rep = run_ablation_ladder(
            y=df[args.y].to_numpy(float),
            A_raw=df[args.a].to_numpy(float),
            B_raw=df[args.b].to_numpy(float),
            a_bin=args.a_binary,
            b_bin=args.b_binary,
            lineage=_safe_str_col(df, args.lineage),
            A_driver=df[args.a_driver].to_numpy(float) if args.a_driver else None,
            B_driver=df[args.b_driver].to_numpy(float) if args.b_driver else None,
            tmb=df[args.tmb].to_numpy(float) if args.tmb else None,
            msi=df[args.msi].to_numpy(float) if args.msi else None,
            sex=_safe_str_col(df, args.sex),
            extra_covs=extra,
            logic=args.logic,
            faithful_tier=args.faithful_tier,
            expected_sign=args.sign,
            min_cell=args.min_cell,
            min_lineage_n=args.min_lineage_n,
            B_perm=args.perms,
            seed=args.seed,
        )
        print(json.dumps(rep.to_dict(), indent=2))
        return 0

    if args.cmd == "scan":
        df = pd.read_csv(args.input).dropna(subset=[args.y])
        if args.features:
            fcols = [c.strip() for c in args.features.split(",") if c.strip()]
        else:
            exclude = {args.y, args.lineage}
            fcols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
        df = df.dropna(subset=fcols)
        res = scan_pairs_with_pruning(
            y=df[args.y].to_numpy(float),
            X=df[fcols].to_numpy(float),
            lineage=_safe_str_col(df, args.lineage),
            fdr_q=args.fdr_q,
            screen_mode=args.screen_mode,
            inference=args.inference,
            seed=args.seed,
        )
        out = {
            "n": len(df),
            "p": len(fcols),
            "m_pairs": len(res["pairs"]),
            "screen_mode": res["screen_mode"],
            "inference": res["inference"],
            "marginal_selected": [(fcols[i], fcols[j]) for i, j in res["marginal_selected"]],
            "cond_selected": [(fcols[i], fcols[j]) for i, j in res["cond_selected"]],
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "kernel":
        df = pd.read_csv(args.input).dropna(subset=[args.y])
        if args.features:
            fcols = [c.strip() for c in args.features.split(",") if c.strip()]
        else:
            exclude = {args.y} | ({args.lineage} if args.lineage else set())
            fcols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
        df = df.dropna(subset=fcols)
        codes = None
        if args.lineage:
            col_lin, _, n_lin = collapse_rare_lineages(_safe_str_col(df, args.lineage), min_n=5)
            codes = None if n_lin < 2 else factorize_codes(col_lin)[0]
        Z = df[fcols].to_numpy(float)
        y = df[args.y].to_numpy(float)
        Q_null = build_augmented_null(Z, y, codes, n_pcs=args.n_pcs, top_h=0)
        kr = quadratic_kernel_test(
            Z, y, Q_null, codes, B=args.perms, seed=args.seed,
            off_diagonal=True, linear_adjustment=args.linear_adjustment,
        )
        print(json.dumps(kr.__dict__, indent=2))
        return 0

    if args.cmd == "power-atlas":
        c_df, b_df = build_power_atlas()
        c_df.to_csv(f"{args.out_prefix}_continuous.csv", index=False)
        b_df.to_csv(f"{args.out_prefix}_binary.csv", index=False)
        print(c_df.to_string(index=False))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
