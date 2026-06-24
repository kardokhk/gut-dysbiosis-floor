"""Supp Fig S2 (v17) — Per-cohort full-panel-vs-LOCO dumbbell of the 18-species
nucleus across the nine held-out cohorts.

Distinct from Main Fig 3A: for each cohort we draw BOTH the full-panel Hedges'
g (the in-panel descriptive effect) and the out-of-sample LOCO-CV g (where that
cohort's data never informed the nucleus selection), joined by a line. The
left-ward shrinkage of the LOCO marker relative to the full-panel marker shows
the honest per-cohort out-of-sample attenuation. All nine cohorts are
case-depleted under both estimators; the axis is one-sided (depletion only).

Source: stage_v16/fullpanel_percohort_k10.tsv (full-panel g/CI/MW p)
        stage_v16/loco_cv_percohort_k10.tsv   (out-of-sample LOCO g)
        stage_v16/classifier_auroc_k18.tsv    (one-feature score AUROC, [0.5,1])
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v14_common import (  # noqa: E402
    set_style, save, panel_label, PANEL_WIDTH_HALF,
    COHORT_SHORT, COHORT_DISEASE, DISEASE_COLOR, DISPLAY_ORDER, STAGE_V14,
)


def fmt_p(p):
    if p >= 0.01:
        return f"p={p:.2f}"
    exp = int(np.floor(np.log10(p)))
    mant = p / (10 ** exp)
    return f"p={mant:.1f}e{exp}"


def main():
    set_style()
    full = pd.read_csv(STAGE_V14 / "fullpanel_percohort_k10.tsv",
                       sep="\t").set_index("cohort")
    loco = pd.read_csv(STAGE_V14 / "loco_cv_percohort_k10.tsv",
                       sep="\t").set_index("cohort")
    # one-feature score AUROC (proper [0.5,1] discrimination, oriented so that
    # stronger depletion -> higher AUROC). The fullpanel "auroc" column is the
    # raw case>ctrl rank-AUC, which is <0.5 because the score is depleted in
    # cases (= 1 - auroc_one_feature); the one-feature column is the honest read.
    clf = pd.read_csv(STAGE_V14 / "classifier_auroc_k18.tsv",
                      sep="\t").set_index("cohort")

    order = DISPLAY_ORDER
    n = len(order)
    y = np.arange(n)[::-1].astype(float)

    g_full = full.loc[order, "hedges_g"].values
    g_loco = loco.loc[order, "hedges_g"].values
    lo_full = full.loc[order, "ci_lo"].values
    hi_full = full.loc[order, "ci_hi"].values
    pvals = full.loc[order, "mw_p"].values
    auroc = clf.loc[order, "auroc_one_feature"].values

    fig_w = PANEL_WIDTH_HALF * 2.0
    fig_h = 100 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(1, 1, left=0.22, right=0.78, top=0.91, bottom=0.13)
    ax = fig.add_subplot(gs[0, 0])

    ax.axvline(0, color="#777", ls="--", lw=0.7, zorder=1)

    for yi, gf, gl, coh in zip(y, g_full, g_loco, order):
        col = DISEASE_COLOR[COHORT_DISEASE[coh]]
        # connecting dumbbell line (full -> LOCO), light grey
        ax.plot([gf, gl], [yi, yi], color="#9a9a9a", lw=1.6, zorder=2,
                solid_capstyle="round")
        # full-panel marker: filled disease-coloured circle
        ax.scatter([gf], [yi], marker="o", s=58, c=col,
                   edgecolors="black", linewidths=0.5, zorder=4)
        # LOCO (out-of-sample) marker: hollow disease-coloured diamond
        ax.scatter([gl], [yi], marker="D", s=42, facecolors="white",
                   edgecolors=col, linewidths=1.4, zorder=4)

    xmin = min(g_full.min(), g_loco.min(), lo_full.min()) - 0.30
    xmax = 0.18  # one-sided depletion axis: only a small margin past 0
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(y)
    # label already contains "(DISEASE)"; do not duplicate the disease
    ax.set_yticklabels([COHORT_SHORT[c] for c in order], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Hedges' $g$ (case − control), 18-species nucleus")

    # one-sided depletion shading + single label
    ax.axvspan(xmin, 0, color="#4a6fa5", alpha=0.05, zorder=0)
    ax.text(xmin + 0.08, n - 0.62, "← commensal depletion", fontsize=6.5,
            color="#444", ha="left", va="center")

    # right-margin text column: full-panel g/CI, MW p, AUROC
    ax.text(1.03, 1.0, "g$_{full}$ [95% CI]", transform=ax.transAxes,
            fontsize=6.2, fontweight="bold", ha="left", va="bottom")
    ax.text(1.46, 1.0, "MW p", transform=ax.transAxes, fontsize=6.2,
            fontweight="bold", ha="left", va="bottom")
    ax.text(1.72, 1.0, "AUROC", transform=ax.transAxes, fontsize=6.2,
            fontweight="bold", ha="left", va="bottom")
    for yi, gf, l, h, p, a in zip(y, g_full, lo_full, hi_full, pvals, auroc):
        yf = (yi + 0.6) / n
        ax.text(1.03, yf, f"{gf:+.2f} [{l:+.2f}, {h:+.2f}]",
                transform=ax.transAxes, fontsize=6.0, ha="left", va="center")
        ax.text(1.46, yf, fmt_p(p), transform=ax.transAxes, fontsize=6.0,
                ha="left", va="center")
        ax.text(1.72, yf, f"{a:.3f}", transform=ax.transAxes, fontsize=6.0,
                ha="left", va="center")

    # legend distinguishing the two markers
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#555",
               markeredgecolor="black", markersize=7,
               label="Full-panel $g$ (in-panel)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor="#555", markeredgewidth=1.4, markersize=6,
               label="LOCO-CV $g$ (out-of-sample)"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=6.3,
              frameon=False, handletextpad=0.4, borderaxespad=0.3,
              bbox_to_anchor=(0.0, 0.0))

    panel_label(ax, "a", x=-0.24, y=1.02)

    out = (Path(__file__).resolve().parents[1] / "supp"
           / "supp_fig_s2_per_cohort_forest")
    save(fig, out)
    print(f"Supp Fig S2 -> {out}.pdf/.png  (dumbbell full-vs-LOCO, k={n})")


if __name__ == "__main__":
    main()
