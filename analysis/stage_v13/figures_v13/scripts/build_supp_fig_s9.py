"""Supp Fig S9 (v13) — Robustness and benchmarking (4 panels).

(a) Leave-one-cohort-out DL forest of the pooled nucleus-score effect g,
    vs the full-panel pooled g = -0.768 reference line; all p<0.05.
(b) Replication-threshold ladder: pooled g + CI for nucleus definitions
    requiring >=3 / >=4 / >=5 cohorts of replication. >=5 (anchor alone)
    is non-significant.
(c) Per-sample nucleus score vs Shannon diversity (pooled rho = 0.54),
    coloured by case/control; annotation shows the Shannon-residualised
    pooled g drops only from -0.75 to -0.59 (p = 0.0027).
(d) Per-cohort discriminatory AUROC, nucleus score vs GMHI, paired bars;
    means nucleus 0.663 vs GMHI 0.615; nucleus wins 6/7; per-sample
    rho(nucleus, GMHI) = 0.45.

Sources:
  analysis/stage_v13/score_fix/loco_v13.tsv
  analysis/stage_v13/score_fix/threshold_v13.tsv
  analysis/stage_v13/load_benchmark/load_richness_v13.tsv
  analysis/stage_v13/load_benchmark/gmhi_vs_nucleus.tsv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats

V11_SCRIPTS = Path(
    "/home/kardokhk/work/Omics/analysis/analysis/stage_v10/figures_v11/scripts"
)
sys.path.insert(0, str(V11_SCRIPTS))
from _v11_common import set_style, save, panel_label, PANEL_WIDTH_FULL, COHORT_SHORT  # noqa: E402

STAGE_V13 = Path("/home/kardokhk/work/Omics/analysis/analysis/stage_v13")
OUT_DIR = STAGE_V13 / "figures_v13" / "supp"

FULL_POOLED_G = -0.768          # full 7-cohort panel reference (primary)
K10_POOLED_G = -0.672          # ten-cohort pool reference (Vervier + Qin + Zhang added)
COHORT_SHORT_LOCAL = {
    "vervier_ibs": "Vervier IBS",
    "qin_t2d": "Qin T2D",
    "li_esrd": "Zhang ESRD",
}
RESID_G_FROM = -0.75            # Shannon-residualised pooled g (before)
RESID_G_TO = -0.59             # Shannon-residualised pooled g (after)
RESID_P = 0.0027
POOLED_RHO = 0.54
NUC_MEAN_AUROC = 0.663
GMHI_MEAN_AUROC = 0.615
RHO_NUC_GMHI = 0.45

C_CASE = "#D55E00"      # vermillion
C_CTRL = "#0072B2"      # blue
C_NUC = "#0072B2"       # nucleus bars
C_GMHI = "#999999"      # gmhi bars
C_REF = "#D55E00"       # reference line / non-sig marker


def short(c):
    return COHORT_SHORT_LOCAL.get(c, COHORT_SHORT.get(c, c))


# ---------------------------------------------------------------- panel a
def panel_a(ax):
    # Ten-cohort leave-one-cohort-out (Vervier IBS, Qin T2D, Zhang ESRD added)
    df = pd.read_csv(STAGE_V13 / "score_fix" / "loco_k10.tsv", sep="\t")
    # Order by left_out cohort effect for a tidy ladder (most-negative top)
    df = df.sort_values("pooled_g").reset_index(drop=True)
    y = np.arange(len(df))[::-1]

    for yi, (_, r) in zip(y, df.iterrows()):
        ax.plot([r["ci_lo"], r["ci_hi"]], [yi, yi], color="#333", lw=1.0,
                solid_capstyle="round", zorder=2)
        ax.plot(r["pooled_g"], yi, "o", color=C_NUC, ms=5.0,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.text(r["ci_hi"] + 0.04, yi, "*", ha="left", va="center",
                fontsize=8, color="#333")

    ax.axvline(K10_POOLED_G, color=C_REF, lw=1.0, ls="--", zorder=1)
    ax.axvline(0, color="#999", lw=0.6, zorder=0)
    ax.annotate(f"10-cohort pool\ng = {K10_POOLED_G:.2f}",
                xy=(K10_POOLED_G, len(df) - 0.5),
                xytext=(-1.32, len(df) - 0.05),
                ha="left", va="top", fontsize=6.0, color=C_REF, linespacing=0.9,
                arrowprops=dict(arrowstyle="-", color=C_REF, lw=0.7,
                                connectionstyle="arc3,rad=0.0"))

    ax.set_yticks(y)
    ax.set_yticklabels([f"– {short(c)}" for c in df["left_out"]], fontsize=6.6)
    ax.set_xlabel("Leave-one-out pooled Hedges' $g$")
    ax.set_ylim(-0.7, len(df) - 0.1 + 0.5)
    ax.set_title("Leave-one-cohort-out stability (k = 10)", pad=4)
    ax.text(0.99, 0.02, "all $p$ < 0.05", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.2, color="#555")


# ---------------------------------------------------------------- panel b
def panel_b(ax):
    df = pd.read_csv(STAGE_V13 / "score_fix" / "threshold_v13.tsv", sep="\t")
    labels = {
        "ge3_33sp": "≥3 cohorts\n(33 sp.)",
        "ge4_12sp": "≥4 cohorts\n(12 sp.)",
        "ge5_1sp":  "≥5 cohorts\n(1 sp., anchor)",
    }
    order = ["ge3_33sp", "ge4_12sp", "ge5_1sp"]
    df = df.set_index("set").reindex(order).reset_index()
    x = np.arange(len(df))

    for xi, (_, r) in zip(x, df.iterrows()):
        sig = r["p"] < 0.05
        col = C_NUC if sig else C_REF
        ax.plot([xi, xi], [r["ci_lo"], r["ci_hi"]], color="#333", lw=1.0,
                solid_capstyle="round", zorder=2)
        ax.plot(xi, r["pooled_g"], "o", color=col, ms=6.0,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        # label g
        ax.text(xi + 0.12, r["pooled_g"], f"g = {r['pooled_g']:.2f}",
                ha="left", va="center", fontsize=6.2)
        if not sig:
            ax.text(xi, r["ci_hi"] + 0.05, "n.s.", ha="center", va="bottom",
                    fontsize=6.5, color=C_REF, fontweight="bold")

    ax.axhline(0, color="#999", lw=0.6, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[s] for s in df["set"]], fontsize=6.4,
                       linespacing=0.95)
    ax.set_xlim(-0.5, len(df) - 0.5 + 0.4)
    ax.set_ylabel("Pooled Hedges' $g$")
    ax.set_title("Replication-threshold ladder", pad=4)


# ---------------------------------------------------------------- panel c
def panel_c(ax):
    df = pd.read_csv(STAGE_V13 / "load_benchmark" / "load_richness_v13.tsv",
                     sep="\t", dtype={"Sample": str})
    case = df[df["group"] == "case"]
    ctrl = df[df["group"] == "control"]

    ax.scatter(ctrl["shannon"], ctrl["nucleus_score"], s=5, c=C_CTRL,
               alpha=0.45, linewidths=0, label="control", zorder=2)
    ax.scatter(case["shannon"], case["nucleus_score"], s=5, c=C_CASE,
               alpha=0.45, linewidths=0, label="case", zorder=2)

    # pooled trend line
    sl, ic, r, p, se = stats.linregress(df["shannon"], df["nucleus_score"])
    xs = np.linspace(df["shannon"].min(), df["shannon"].max(), 50)
    ax.plot(xs, ic + sl * xs, color="#333", lw=1.1, zorder=3)

    ax.set_xlabel("Shannon diversity")
    ax.set_ylabel("Per-sample nucleus score")
    ax.set_title("Nucleus score vs diversity", pad=4)
    ax.text(0.03, 0.97, f"pooled $\\rho$ = {POOLED_RHO:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.6)

    leg = ax.legend(loc="lower right", fontsize=6.2, frameon=False,
                    handletextpad=0.3, markerscale=1.6, borderpad=0.2)

    # residualised-effect annotation box
    txt = ("Shannon-residualised\n"
           f"pooled $g$: {RESID_G_FROM:.2f} → {RESID_G_TO:.2f}\n"
           f"($p$ = {RESID_P:.4f})")
    ax.text(0.03, 0.20, txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=6.0, linespacing=1.05,
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFF7EC",
                      ec="#D55E00", lw=0.7))


# ---------------------------------------------------------------- panel d
def panel_d(ax):
    df = pd.read_csv(STAGE_V13 / "load_benchmark" / "gmhi_vs_nucleus.tsv", sep="\t")
    per = df[df["cohort"] != "POOLED_DL"].copy()
    per = per.sort_values("auroc_nucleus", ascending=False).reset_index(drop=True)

    x = np.arange(len(per))
    w = 0.38
    ax.bar(x - w / 2, per["auroc_nucleus"], w, color=C_NUC,
           edgecolor="black", linewidth=0.4, label="Nucleus score")
    ax.bar(x + w / 2, per["auroc_gmhi"], w, color=C_GMHI,
           edgecolor="black", linewidth=0.4, label="GMHI")

    ax.axhline(0.5, color="#999", lw=0.6, ls=":", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([short(c) for c in per["cohort"]], rotation=30,
                       ha="right", fontsize=6.2)
    ax.set_ylabel("AUROC (case vs control)")
    ax.set_ylim(0.3, 1.05)
    ax.set_title("Discrimination: nucleus vs GMHI", pad=24)

    ax.legend(loc="upper right", fontsize=6.2, frameon=False,
              handlelength=1.1, handletextpad=0.4)
    ann = (f"mean AUROC  nucleus {NUC_MEAN_AUROC:.3f}  vs  GMHI {GMHI_MEAN_AUROC:.3f}\n"
           f"nucleus wins 6/7   ·   per-sample $\\rho$ = {RHO_NUC_GMHI:.2f}")
    ax.text(0.0, 1.075, ann, transform=ax.transAxes, ha="left", va="top",
            fontsize=6.0, linespacing=1.1, color="#333")


def main():
    set_style()
    fig_w = PANEL_WIDTH_FULL
    fig_h = 165 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        2, 2,
        left=0.115, right=0.965, top=0.91, bottom=0.085,
        hspace=0.55, wspace=0.34,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    panel_a(ax_a)
    panel_b(ax_b)
    panel_c(ax_c)
    panel_d(ax_d)

    panel_label(ax_a, "a", x=-0.20, y=1.06)
    panel_label(ax_b, "b", x=-0.18, y=1.06)
    panel_label(ax_c, "c", x=-0.20, y=1.06)
    panel_label(ax_d, "d", x=-0.18, y=1.14)

    out = OUT_DIR / "supp_fig_s9_robustness_benchmarking"
    save(fig, out)
    print(f"Supp Fig S9 written to {out}.pdf / .png")


if __name__ == "__main__":
    main()
