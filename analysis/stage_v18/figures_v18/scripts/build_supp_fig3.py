"""Supp Fig S3 (v17) — Per-cohort AUROC: multivariate L2 classifier vs
one-feature CLR-mean nucleus score (nine held-out cohorts).

DIFFERENTIATED from Main Fig 3C (which shows the L2 classifier alone). Here the
multivariate 18-feature L2-penalised logistic regression (mean AUROC = 0.699)
and the SINGLE-feature CLR-mean nucleus score (mean AUROC = 0.705) are drawn as
PAIRED bars per cohort, showing the one-feature score matches or exceeds the
multivariate classifier. Both means drawn as dashed reference lines.

Source: stage_v16/classifier_auroc_k18.tsv
        (columns auroc_l2 + auroc_one_feature, per held-out cohort)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v14_common import (  # noqa: E402
    set_style, save, panel_label, PANEL_WIDTH_HALF,
    COHORT_SHORT, COHORT_DISEASE, DISEASE_COLOR, DISPLAY_ORDER, STAGE_V14,
)


def main():
    set_style()
    clf = pd.read_csv(STAGE_V14 / "classifier_auroc_k18.tsv",
                      sep="\t").set_index("cohort")
    # Order by descending one-feature AUROC for a clean paired-bar chart.
    order = clf.loc[DISPLAY_ORDER].sort_values(
        "auroc_one_feature", ascending=False).index.tolist()
    auroc_l2 = clf.loc[order, "auroc_l2"].values.astype(float)
    auroc_1f = clf.loc[order, "auroc_one_feature"].values.astype(float)
    mean_l2 = float(np.mean(clf["auroc_l2"]))
    mean_1f = float(np.mean(clf["auroc_one_feature"]))
    colors = [DISEASE_COLOR[COHORT_DISEASE[c]] for c in order]

    fig_w = PANEL_WIDTH_HALF * 1.7
    fig_h = 88 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(1, 1, left=0.12, right=0.97, top=0.91, bottom=0.30)
    ax = fig.add_subplot(gs[0, 0])

    x = np.arange(len(order))
    w = 0.40
    # Multivariate L2 classifier: solid disease-coloured fill.
    ax.bar(x - w / 2, auroc_l2, w, color=colors,
           edgecolor="black", linewidth=0.5, label="18-feature L2 classifier")
    # One-feature CLR-mean nucleus score: hatched, same disease hue (lighter
    # via hatch + white-ish face so the pairing reads at a glance).
    ax.bar(x + w / 2, auroc_1f, w, color=colors, alpha=0.55,
           edgecolor="black", linewidth=0.5, hatch="///",
           label="One-feature CLR-mean score")

    # Both cross-cohort means as dashed reference lines.
    ax.axhline(mean_l2, color="#555", ls="--", lw=0.7, zorder=1)
    ax.axhline(mean_1f, color="#1a7a1a", ls=":", lw=0.9, zorder=1)
    # Mean-line labels parked together in the clear upper-centre gap (the only
    # bar reaching that height is He at the far left), well separated from each
    # other and from the per-bar value labels.
    ax.text(3.0, 1.075, f"One-feature mean = {mean_1f:.3f}",
            ha="center", va="center", fontsize=6.6, color="#1a7a1a")
    ax.text(3.0, 1.015, f"L2 mean = {mean_l2:.3f}",
            ha="center", va="center", fontsize=6.6, color="#555")

    # Value annotations above each bar (rotated, lifted clear of the bar top).
    # A thin white bbox keeps each label legible where a reference line crosses.
    _vbb = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85)
    for xi, a in zip(x - w / 2, auroc_l2):
        ax.text(xi, a + 0.012, f"{a:.2f}", ha="center", va="bottom",
                fontsize=5.4, color="#222", rotation=90, bbox=_vbb)
    for xi, a in zip(x + w / 2, auroc_1f):
        ax.text(xi, a + 0.012, f"{a:.2f}", ha="center", va="bottom",
                fontsize=5.4, color="#222", rotation=90, bbox=_vbb)

    ax.axhline(0.5, color="#ccc", lw=0.5, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([COHORT_SHORT[c] for c in order], fontsize=6.8,
                       rotation=24, ha="right")
    ax.set_ylim(0.45, 1.18)
    ax.set_ylabel("AUROC (5-fold CV, 18-species nucleus)", fontsize=7.5)

    # Encoding legend: solid = multivariate, hatched = one-feature.
    leg_handles = [
        Patch(facecolor="#888", edgecolor="black", linewidth=0.5,
              label="18-feature L2 classifier"),
        Patch(facecolor="#888", alpha=0.55, edgecolor="black", linewidth=0.5,
              hatch="///", label="One-feature CLR-mean score"),
    ]
    ax.legend(handles=leg_handles, loc="upper right", fontsize=6.2,
              frameon=False, handlelength=1.4, handleheight=1.2,
              bbox_to_anchor=(1.0, 1.0))
    panel_label(ax, "a", x=-0.11, y=1.02)

    out = (Path(__file__).resolve().parents[1] / "supp"
           / "supp_fig_s3_classifier_auroc")
    save(fig, out)
    print(f"Supp Fig S3 -> {out}.pdf/.png  "
          f"(L2 mean AUROC={mean_l2:.3f}, one-feature mean AUROC={mean_1f:.3f})")


if __name__ == "__main__":
    main()
