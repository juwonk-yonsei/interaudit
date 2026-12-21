"""Typeset the existing n35/n37 plots at publication size, from archived CSVs only.

The analytical plots, axes and data come from their original functions. Layout
coordinates are in points from the upper left of a 177.8 mm wide page.
"""
from pathlib import Path
import re

import n35_make_figures as plots
import n37_supp_scalability as supp
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "submission/artwork"
INK, BLUE, TEAL, GRAY = "#132e42", "#255490", "#00746d", "#435866"
WIDTH = 504


def frame(fig, height):
    fig.set_size_inches(WIDTH / 72, height / 72)
    for ax in fig.axes:
        ax.tick_params(labelsize=6, length=2.7, width=0.6, pad=2, colors=INK)
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)
            spine.set_color(GRAY)
        for item in ax.lines:
            item.set_linewidth(item.get_linewidth() * 0.74)
            item.set_markersize(item.get_markersize() * 0.76)
        for t in ax.texts:
            t.set_fontsize(6.0)


def panel(ax, left, top, width, height, title, xlabel, ylabel):
    h = ax.figure.get_figheight() * 72
    ax.set_position([left / WIDTH, 1 - (top + height) / h, width / WIDTH, height / h])
    ax.set_title("")
    ax.set_title(title, loc="left", pad=7, color=INK, fontsize=8.2)
    ax.set_xlabel(xlabel, fontsize=6.8, labelpad=3, color=INK)
    ax.set_ylabel(ylabel, fontsize=6.8, labelpad=3, color=INK)


def note(fig, x, y, text, size=6.3, color=GRAY, **opts):
    return fig.text(x / WIDTH, 1 - y / (72 * fig.get_figheight()), text,
                    fontsize=size, color=color, va="top", linespacing=1.3, **opts)


def key(ax, labels, x, y, cols=1, *, handles=None, size=5.9):
    if handles is None:
        handles = ax.get_legend_handles_labels()[0]
    assert len(handles) == len(labels), (len(handles), labels)
    if ax.legend_:
        ax.legend_.remove()
    fig = ax.figure
    return fig.legend(handles, labels, loc="upper left", frameon=False, fontsize=size,
                      bbox_to_anchor=(x / WIDTH, 1 - y / (72 * fig.get_figheight())),
                      labelcolor=INK, ncols=cols, handlelength=1.9, columnspacing=1.4,
                      handletextpad=0.6, labelspacing=0.62, borderaxespad=0, borderpad=0)


def clear_notes(ax):
    for t in list(ax.texts):
        t.remove()


def log_ticks(axis):
    axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))


def diagnostics(fig):
    frame(fig, 477)
    a, b, c, d = fig.axes
    panel(a, 34, 22, 306, 94, "A   Nonlinear, background, passenger and sex effects", "", "Null rejection rate")
    a.set_xticks(range(8), ["q80 hinge\n|r| ≥ 0.65", "q92 hinge\n|r| ≥ 0.65", "Unscreened\n|r| ≥ 0.65",
                            "q85 step\n|r| 0.3–0.5", "Clean\nbg = 0", "Clean\nbg = 5", "M2: TMB\nn = 1,414", "M3: chrX\nn = 2,000"])
    clear_notes(a)
    key(a, ["Naive OLS", "RCS + HC3 or linear / TMB control", "Primary HC4 (neighbours or drivers)",
            "HC2-BM (cross-fit for M1)"], 354, 31, size=6.2)
    note(fig, 354, 88, "M2 excludes 586 of 2,000 draws\nwith depleted driver counts.")
    panel(b, 34, 171, 207, 109, "B   Size under 16-fold variance inflation",
          "Double-mutant count", "Null rejection rate")
    offscale = b.texts[-1].get_text().splitlines()[1:]
    clear_notes(b)
    b.set_ylim(0.02, 0.305)
    key(b, ["0.035–0.065 band", "Lineage × A, OLS-t FL", "A carriers, OLS-t FL", "HC3",
            "HC2-BM", "Webb-6 bootstrap", "A carriers, FL-HC3", "Primary HC4"], 35, 310, 2)
    note(fig, 42, 177, "Off scale: " + offscale[0] + "\n" + offscale[1], size=5.8)
    panel(c, 285, 171, 209, 109, "C   Power under equal variances",
          "Double-mutant count", "Power at 1 SD")
    clear_notes(c)
    key(c, ["OLS", "HC3", "HC2-BM", "Webb-6 bootstrap", "A carriers, FL-HC3", "Primary HC4",
            "Lineage × A, FL-HC3"], 286, 310, 2)
    panel(d, 34, 374, 276, 75, "D   Quadratic kernel with 200 genes",
          "Number of squared principal components in the null", "Rejection rate")
    clear_notes(d)
    key(d, ["Linear null: linear terms included", "Linear null: linear terms omitted",
            "Pure noise: fixed OOF prediction", "Squared PC1–5 null: linear terms included",
            "Squared PC6–20 null: linear terms included", "Ten signal pairs: linear terms included"],
        330, 380, size=6.3)


def benchmark(fig):
    frame(fig, 414)
    a, b, c, d = fig.axes
    names = ["OLS", "HC3", "glinternet min", "glinternet 1SE", "hierNet min", "hierNet 1SE",
             "RCS + HC4", "Z-nbr + HC4", "Cond. pruning"]
    for ax, left, title in [(a, 34, "A   Nonlinear hub (percentage: FWER)"),
                            (b, 283, "B   Heteroscedastic and clean nulls")]:
        panel(ax, left, 24, 210, 128, title, "", "Mean false-positive pairs")
        ax.set_xticks(range(9), names, rotation=43, ha="right", fontsize=6.2)
        for t in ax.texts:
            t.set_fontsize(5.6)
    key(b, ["Heteroscedastic", "Clean (hatched)"], 411, 31)
    panel(c, 34, 228, 259, 147, "C   Recovery with nonlinear confounding",
          "Mean false-positive pairs + 0.1 (log scale)", "True-pair recall")
    log_ticks(c.xaxis)
    c.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    # Leave the data anchors untouched. Each two-line label shows method and FDR.
    positions = [(106, 0.82), (38, 0.74), (7.7, 1.093), (1.1, 0.605), (31, 1.074),
                 (1.9, 1.023), (10, 0.722), (2.8, 0.846), (0.55, 0.906)]
    for artist, name, pos, dots in zip(c.texts, names, positions, c.collections, strict=True):
        artist.set_text(name + "\n" + artist.get_text().splitlines()[1].strip("()"))
        artist.set_position(pos)
        artist.set_ha("center")
        artist.set_fontsize(5.8)
        dots.set_sizes([28])
    panel(d, 333, 228, 159, 147, "D   Single-core runtime", "", "Median time (s)")
    d.set_xticks(range(3), ["interaudit\nZ-nbr + HC4", "hierNet\n20 penalties", "glinternet\n50 penalties"])
    raw = pd.read_csv(ROOT / "results/n32/named_r/named_comparison_raw.csv")
    for t, col in zip(d.texts, ["py_sec", "hn_sec", "gl_sec"], strict=True):
        t.set_fontsize(5.6)
        t.set_fontweight("normal")
        lo, med, hi = raw[col].quantile([.25, .5, .75])
        t.set_text(f"{med:.2f} s\n{lo:.2f}–{hi:.2f}")
    note(fig, 338, 233, "Median and interquartile range", size=5.8)


def audit(fig):
    frame(fig, 417)
    a, b, c = fig.axes
    panel(a, 34, 24, 188, 158, "A   Attrition from two baselines", "", "Pan-cancer evaluations")
    a.set_xticks([0, 1], ["Naive L0\nAll nonsynonymous", "Tier-matched L0\nPublished definition"])
    for patch in a.containers[5]:
        patch.set_facecolor("#ceb0d0")
    key(a, ["Survived from L0", "Survived after L0 miss", "Lost: L4, HC4", "Lost: L3, splines",
            "Lost: L2, covariates", "L2: driver depleted", "Lost: L1, lineage", "L0 not significant",
            "Sparse groups"], 33, 211, 2)
    panel(b, 311, 24, 178, 158, "B   Survival by stratum", "Survival (%)", "")
    b.set_xlim(0, 55)
    b.set_yticks(range(8), ["All testable", "Interaction claims", "Rule residuals", "Exact or synonym",
                            "Class proxy", "Discovery family", "External screen", "L3b sensitivity"])
    detail = b.texts[-1].get_text().strip().splitlines()[-1].strip().replace("; ", ";\n")
    b.texts[-1].remove()
    note(fig, 273, 213, "L3b: 12 primary survivors with an eligible model.\n" + detail, size=6.1)
    panel(c, 34, 286, 284, 97, "C   Sensitivity of the 24 primary results", "", "Evaluations retained")
    c.set_ylim(0, 28)
    c.set_xticks(range(7), ["Primary\nHC4", "Webb-6\nWB", "HC2-BM", "Drop-3\nHC4",
                            "BH\nq ≤ 0.10", "Rank-INT", "BH\nq ≤ 0.05"], rotation=0, ha="center")
    summary = c.texts[-1].get_text().splitlines()
    c.texts[-1].remove()
    note(fig, 329, 289, "Agreement with HC4", size=7.1, color=INK, weight="bold")
    note(fig, 329, 304, summary[0].replace(": ", ":\n").replace(" | ", "\n") + "\n\n"
         + summary[1].replace(": ", ":\n") + "\n\n" + summary[2].replace(">=", "≥ "), size=6.2)


def trajectories(fig):
    frame(fig, 490)
    a, b = fig.axes
    panel(a, 170, 21, 323, 212, "A   Pan-cancer interactions by screen (HC4 P-values)", "", "")
    a.tick_params(labelsize=6.4)
    labels = [t.get_text().replace(" x ", " × ") for t in a.get_yticklabels()]
    a.set_yticks(range(len(labels)), labels)
    key(a, ["HC4 and drop-3, exact or synonym", "Class proxy or drop-3 sensitive",
            "Lost at L1–L4", "L0 not significant", "Driver depleted or gate failed"],
        46, 255, 3, handles=a.legend_.legend_handles, size=6.3)
    panel(b, 34, 305, 213, 145, "B   Selected trajectories", "", "−log₁₀(P), capped at 14")
    handles, labels = b.get_legend_handles_labels()
    labels = [s.replace(" [", "\n[").replace("p = 0.05 threshold", "P = 0.05") for s in labels]
    key(b, labels, 264, 307, handles=handles, size=6.1)


def atlas(fig):
    frame(fig, 375)
    a, b, c = fig.axes
    panel(a, 35, 24, 205, 115, "A   Minimum detectable correlation", "Cell lines (log scale)", "Partial |r| for 80% power")
    log_ticks(a.xaxis)
    clear_notes(a)
    note(fig, 120, 30, "Shading: |r| = 0.10–0.15")
    key(a, ["1 test", "50 tests", "10,000 tests", "12.5 million tests"], 44, 171, 2, size=6.3)
    panel(b, 285, 24, 207, 115, "B   Double mutants in 300 driver pairs", "Double-mutant threshold",
          "Pairs meeting threshold (%)")
    # Details of the separate four-cell gate and power denominators are in the text.
    clear_notes(b)
    note(fig, 316, 29, "5 lines", 5.9)
    note(fig, 352, 29, "12 lines", 5.9)
    key(b, ["GDSC1 (969 lines)", "CTRPv2 (857 lines)", "PRISM (721 lines)"], 289, 171, 2, size=6.2)
    panel(c, 35, 224, 253, 121, "C   Quadratic kernel on real PRISM designs",
          "Number of squared principal components in the null", "Rejection rate (%)")
    c.set_ylim(0, 90)
    ref = c.texts[0].get_text().splitlines()
    clear_notes(c)
    names = ["Linear: linear terms omitted", "Linear: fixed OOF + PC²",
             "Nonlinear: ridge refit (128 nulls)", "All: fixed OOF + PC² and cross terms",
             "All: ridge refit (raw X)", "Linear: ridge refit (96 nulls)", "Linear: ridge refit (rank-INT)"]
    key(c, names, 310, 216, size=6.3)
    note(fig, 310, 302, "Median incremental quadratic R² (noise)\n" + "\n".join(ref[1:]).replace(" | ", "\n"),
         size=6.0, bbox={"boxstyle": "round,pad=0.45", "fc": "#eef5fa", "ec": "#bbcdda", "lw": 0.6})


def scalability(fig):
    frame(fig, 352)
    a, b, c, twin = fig.axes
    panel(a, 33, 22, 205, 108, "A   Simultaneous interactions", "", "Per-pair recall")
    a.set_ylim(0, 1.26)
    a.set_xticks(range(3), ["K = 1\nOne pair", "K = 2\nDisjoint", "K = 3\nShared hub"])
    for t in a.texts:
        t.set_position((round(t.get_position()[0]), 1.035))
        t.set_text("Pruned: " + t.get_text())
        t.set_fontsize(5.7)
    key(a, ["Naive OLS", "HC3", "Z-nbr + HC4", "Conditional pruning"], 40, 160, 2, size=6.1)
    panel(b, 283, 22, 210, 108, "B   Performance as gene count increases", "", "Proportion")
    b.set_ylim(0, 1.12)
    for t in b.texts:
        x, y = t.get_position()
        if y < 0.25:
            t.set_y(y + 0.12)
            t.set_va("bottom")
    key(b, ["Target 0.10", "K = 2 recall", "K = 2 realized FDR", "Null FWER"], 292, 160, 2, size=6.1)
    panel(c, 33, 210, 277, 112, "C   Time and peak traced memory", "Candidate pairs (log scale)",
          "Runtime (s, log scale)")
    twin.yaxis.label.set_size(6.8)
    twin.yaxis.label.set_color("#923e77")
    c.set_xticks([435, 1225, 4950, 19900], ["435", "1,225", "4,950", "19,900"])
    c.set_xlim(340, 26000)
    for t in c.texts:
        t.set_y(t.get_position()[1] * 1.12)
    log_ticks(c.yaxis)
    key(c, ["Runtime: M1 null", "Runtime: K = 2", "Peak traced memory: K = 2"],
        360, 242, handles=c.get_lines() + twin.get_lines(), size=6.5)


def graphic(out):
    """Independent graphical abstract using the locked, pan-cancer Table 3 counts."""
    table = pd.read_csv(ROOT / "results/tables/table3_audit_overview.csv")
    data = table[table.iloc[:, 0].str.strip().str.startswith("Estimand ")]
    hc, bh = ("Survived HC4", "BH q<=0.05 (Locked)")

    def counts(which):
        return [tuple(map(int, re.match(r"(\d+)/(\d+)", v).groups())) for v in data[which]]

    primary, adjusted = counts(hc), counts(bh)
    assert primary == [(8, 10), (12, 83), (4, 22)] and adjusted == [(7, 10), (2, 83), (3, 22)]
    fig = plt.figure(figsize=(10, 4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 720), ylim=(288, 0))
    ax.set_axis_off()

    def label(x, y, text, color=INK, size=13, bold=False, ha="left"):
        ax.text(x, y, text, va="center", ha=ha, color=color, fontsize=size,
                weight="bold" if bold else "normal")

    label(18, 23, "Drug-response interactions across four cancer screens", size=16, bold=True)
    label(18, 48, "52 published claims   /   200 pan-cancer evaluations   /   115 testable", GRAY, 13)
    ax.axhline(67, 0.025, 0.975, color="#b3c8d0", lw=1)
    label(18, 89, "Interaction tested", size=12, bold=True)
    x0, x1 = 243, 475
    for pct in [0, 25, 50, 75, 100]:
        x = x0 + (x1 - x0) * pct / 100
        label(x, 89, f"{pct}%", GRAY, 12, ha="center")
        ax.plot([x, x], [107, 221], lw=0.7, color="#d5dfe3")
    for x, text, marker, color in [(547, "HC4", "o", BLUE), (652, "BH 5%", "D", TEAL)]:
        ax.scatter(x - 33, 89, s=66, c=color, marker=marker)
        label(x+6, 89, text, color, 12, True, "center")
    for i, name in enumerate(["Mutation × lineage", "Molecular feature pair", "Predictive-rule residual"]):
        y = 121 + i * 43
        label(18, y, name, size=13)
        (n, denom), (m, same) = primary[i], adjusted[i]
        assert denom == same
        pair = [x0 + (x1 - x0) * v / denom for v in (n, m)]
        ax.plot(pair, [y, y], color="#94afbe", linewidth=2.3, zorder=2)
        for x, num, mark, col, col_x in zip(pair, (n, m), ("o", "D"), (BLUE, TEAL), (547, 652)):
            ax.scatter(x, y, marker=mark, s=90, c=col, zorder=3, edgecolors="white", lw=0.85)
            label(col_x, y, f"{num}/{denom}", col, 14, True, "center")
    ax.axhline(233, 0.025, 0.975, color="#b3c8d0", lw=1)
    label(18, 251, "24 of 115 met the primary criterion; 12 remained after correction.", size=14, bold=True)
    label(18, 274, "HC4: leverage-adjusted test. BH: Benjamini–Hochberg false discovery rate control.", GRAY, 12)
    fig.savefig(out / "Graphical_Abstract.pdf", metadata={"Author": "Juwon Kang; Junjeong Choi"})
    fig.savefig(out / "Graphical_Abstract.png", dpi=300)
    plt.close(fig)


def main(out=ART):
    out.mkdir(parents=True, exist_ok=True)
    st = ROOT / "results/n37"
    jobs = [
        ("fig1_mechanism_diagnostics", plots.make_fig1, diagnostics),
        ("fig2_benchmark_comparison", plots.make_fig2, benchmark),
        ("fig3_ablation_audit", plots.make_fig3, audit),
        ("fig4_claim_heatmap_and_cases", plots.make_fig4, trajectories),
        ("fig5_power_atlas_and_won01", plots.make_fig5, atlas),
        ("figS1_scalability_multi", lambda **kw: supp.make_fig_s1(
            pd.read_csv(st / "multi_interaction_summary.csv"),
            pd.read_csv(st / "scalability_summary.csv"), **kw), scalability),
    ]
    for stem, draw, layout in jobs:
        with plt.rc_context({"pdf.fonttype": 42, "savefig.bbox": None, "figure.dpi": 110}):
            fig = draw(save=False)
            layout(fig)
            fig.savefig(out / (stem + ".pdf"), metadata={"Author": "Juwon Kang; Junjeong Choi"})
            fig.savefig(out / (stem + ".png"), dpi=300)
            plt.close(fig)
    with plt.rc_context({"pdf.fonttype": 42, "savefig.bbox": None}):
        graphic(out)
    print("Rendered 5 main figures, Figure S1 and optional graphical abstract:", out)


if __name__ == "__main__":
    main()
