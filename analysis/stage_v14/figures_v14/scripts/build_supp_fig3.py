"""Supp Fig S3 (v14) — Per-cohort 18-species L2-LR classifier AUROCs (ten cohorts).

Bars: 18-feature L2-penalised logistic regression on the nucleus species,
5-fold stratified CV, per held-out cohort. Cross-cohort mean AUROC drawn as a
dashed reference line.

Source: stage_v14/classifier_auroc_k18.tsv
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


def main():
    set_style()
    clf = pd.read_csv(STAGE_V14 / "classifier_auroc_k18.tsv",
                      sep="\t").set_index("cohort")
    # Order by descending AUROC for a clean bar chart.
    order = clf.loc[DISPLAY_ORDER].sort_values("auroc_l2", ascending=False).index.tolist()
    auroc = clf.loc[order, "auroc_l2"].values.astype(float)
    mean_auroc = float(np.mean(clf["auroc_l2"]))
    colors = [DISEASE_COLOR[COHORT_DISEASE[c]] for c in order]

    fig_w = PANEL_WIDTH_HALF * 1.45
    fig_h = 82 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(1, 1, left=0.13, right=0.97, top=0.93, bottom=0.26)
    ax = fig.add_subplot(gs[0, 0])

    x = np.arange(len(order))
    ax.bar(x, auroc, color=colors, edgecolor="black", linewidth=0.5, width=0.72)
    ax.axhline(mean_auroc, color="#444", ls="--", lw=0.7)
    ax.text(len(order) - 0.5, mean_auroc + 0.012, f"Mean = {mean_auroc:.3f}",
            ha="right", va="bottom", fontsize=7, color="#444")
    for xi, a in zip(x, auroc):
        ax.text(xi, a + 0.012, f"{a:.3f}", ha="center", va="bottom",
                fontsize=6.2, color="#222")
    ax.axhline(0.5, color="#ccc", lw=0.5, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([COHORT_SHORT[c] for c in order], fontsize=6.8,
                       rotation=22, ha="right")
    ax.set_ylim(0.45, 1.04)
    ax.set_ylabel("AUROC (L2 logistic, 18-species)", fontsize=7.5)
    panel_label(ax, "a", x=-0.12, y=1.02)

    out = (Path(__file__).resolve().parents[1] / "supp"
           / "supp_fig_s3_classifier_auroc")
    save(fig, out)
    print(f"Supp Fig S3 -> {out}.pdf/.png  (mean AUROC={mean_auroc:.3f})")


if __name__ == "__main__":
    main()
