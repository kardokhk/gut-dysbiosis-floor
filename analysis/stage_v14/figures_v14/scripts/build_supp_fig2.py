"""Supp Fig S2 (v14) — Per-cohort directional forest of the 18-species nucleus
across the ten held-out cohorts, with per-cohort MW p and one-feature AUROC.

Companion detail to Main Fig 3 / Supp Fig S8: each cohort's full-panel Hedges'
g with 95% CI (coloured by disease), annotated on the right with the
Mann-Whitney two-sided p and the one-feature (score) AUROC. 9/10 cohorts are
case-depleted; Hirayama PD is the lone direction-inverter.

Source: stage_v14/fullpanel_percohort_k10.tsv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    df = pd.read_csv(STAGE_V14 / "fullpanel_percohort_k10.tsv",
                     sep="\t").set_index("cohort")
    order = DISPLAY_ORDER
    n = len(order)
    y = np.arange(n)[::-1].astype(float)

    g = df.loc[order, "hedges_g"].values
    lo = df.loc[order, "ci_lo"].values
    hi = df.loc[order, "ci_hi"].values
    pvals = df.loc[order, "mw_p"].values
    auroc = df.loc[order, "auroc"].values

    fig_w = PANEL_WIDTH_HALF * 2.0
    fig_h = 100 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(1, 1, left=0.20, right=0.78, top=0.93, bottom=0.13)
    ax = fig.add_subplot(gs[0, 0])

    ax.axvline(0, color="#777", ls="--", lw=0.7, zorder=1)
    for yi, gv, l, h, coh in zip(y, g, lo, hi, order):
        col = DISEASE_COLOR[COHORT_DISEASE[coh]]
        ax.hlines(yi, l, h, colors=col, linewidth=1.3, zorder=2)
        ax.vlines([l, h], yi - 0.12, yi + 0.12, colors=col, linewidth=1.0, zorder=2)
        ax.scatter([gv], [yi], marker="s", s=55, c=col,
                   edgecolors="black", linewidths=0.5, zorder=3)

    xmin = lo.min() - 0.45
    xmax = hi.max() + 0.45
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{COHORT_SHORT[c]} ({COHORT_DISEASE[c]})" for c in order],
                       fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Hedges' $g$ (case − control), 18-species nucleus")

    # right-margin annotations: g, p, AUROC
    ax.text(1.02, 1.0, "g  [95% CI]", transform=ax.transAxes, fontsize=6.2,
            fontweight="bold", ha="left", va="bottom")
    ax.text(1.43, 1.0, "MW p", transform=ax.transAxes, fontsize=6.2,
            fontweight="bold", ha="left", va="bottom")
    ax.text(1.70, 1.0, "AUROC", transform=ax.transAxes, fontsize=6.2,
            fontweight="bold", ha="left", va="bottom")
    for yi, gv, l, h, p, a in zip(y, g, lo, hi, pvals, auroc):
        yf = (yi + 0.6) / n
        ax.text(1.02, yf, f"{gv:+.2f} [{l:+.2f}, {h:+.2f}]",
                transform=ax.transAxes, fontsize=6.0, ha="left", va="center")
        ax.text(1.43, yf, fmt_p(p), transform=ax.transAxes, fontsize=6.0,
                ha="left", va="center")
        ax.text(1.70, yf, f"{a:.3f}", transform=ax.transAxes, fontsize=6.0,
                ha="left", va="center")

    ax.text(xmin + 0.1, -0.45, "← case-depleted", fontsize=6.5, color="#444",
            ha="left", va="center")
    ax.text(xmax - 0.1, -0.45, "case-enriched →", fontsize=6.5, color="#444",
            ha="right", va="center")

    panel_label(ax, "a", x=-0.22, y=1.02)

    out = (Path(__file__).resolve().parents[1] / "supp"
           / "supp_fig_s2_per_cohort_forest")
    save(fig, out)
    print(f"Supp Fig S2 -> {out}.pdf/.png")


if __name__ == "__main__":
    main()
