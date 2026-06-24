"""Supp Fig S3 (v11) — Per-cohort 12-species L2-LR classifier AUROCs.

Bars: 12-feature L2-penalised logistic regression on the nucleus species,
5-fold stratified CV, per held-out cohort. Mean AUROC across cohorts
drawn as a dashed reference line.

This figure was previously Panel C of Main Fig 3 in the v11-round-1
layout; it was moved here when the 12-species nucleus heatmap was
promoted into Main Fig 3 Panel C (the new HERO panel C).

Source:
  analysis/stage_v10/heldout_classifier.tsv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v11_common import (
    set_style, save, panel_label,
    PANEL_WIDTH_FULL, PANEL_WIDTH_HALF, SUPP_DIR,
    STAGE_V10, HELDOUT_COHORTS, COHORT_SHORT,
    COHORT_DISEASE, DISEASE_COLOR,
)


def main():
    set_style()

    classifier = pd.read_csv(
        STAGE_V10 / "heldout_classifier.tsv", sep="\t"
    ).set_index("cohort")
    # Match the Main Fig 3 ordering: descending |Hedges g|
    summary = pd.read_csv(
        STAGE_V10 / "heldout_nucleus_score_sensitivity.tsv", sep="\t"
    ).set_index("cohort")
    order = (
        summary.loc[HELDOUT_COHORTS]
        .assign(absg=lambda d: d["hedges_g"].abs())
        .sort_values("absg", ascending=False)
        .index.tolist()
    )

    auroc = (
        classifier.loc[order, "AUROC_sensitivity_unadjusted"]
        .values.astype(float)
    )
    mean_auroc = float(np.mean(auroc))
    bar_colors = [DISEASE_COLOR[COHORT_DISEASE[c]] for c in order]

    fig_w = PANEL_WIDTH_HALF * 1.25
    fig_h = 78 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        1, 1, left=0.14, right=0.97, top=0.94, bottom=0.20,
    )
    ax = fig.add_subplot(gs[0, 0])

    x = np.arange(len(order))
    ax.bar(x, auroc, color=bar_colors,
           edgecolor="black", linewidth=0.5, width=0.72)

    ax.axhline(mean_auroc, color="#444", linestyle="--", linewidth=0.7)
    ax.text(len(order) - 0.5, mean_auroc + 0.012,
            f"Mean = {mean_auroc:.3f}",
            ha="right", va="bottom", fontsize=7, color="#444")

    for xi, a in zip(x, auroc):
        ax.text(xi, a + 0.012, f"{a:.3f}",
                ha="center", va="bottom", fontsize=6.5, color="#222")

    ax.axhline(0.5, color="#cccccc", linewidth=0.5, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([COHORT_SHORT[c] for c in order],
                       fontsize=7, rotation=18, ha="right")
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("AUROC (L2 logistic, 12-species)", fontsize=7.5)

    panel_label(ax, "a", x=-0.13, y=1.02)

    out = SUPP_DIR / "supp_fig_s3_classifier_auroc"
    save(fig, out)
    print(f"Supp Fig S3 written to {out}")


if __name__ == "__main__":
    main()
