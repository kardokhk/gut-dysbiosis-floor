"""S5 (v4) — DIABLO classification performance per cohort × component.

Cross-validated AUROC as a function of ncomp, with permutation-null
distributions overlaid as violins.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    STAGE9_DIABLO, SUPP, set_style, save, read_tsv, panel_label,
    COHORT_COLOR, COHORT_SHORT, cohort_label,
)

COHORTS_DIABLO = ["YACHIDA_CRC_2019", "FRANZOSA_IBD_2019", "WANG_ESRD_2020"]


def main():
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 4.2), sharey=True)
    fig.subplots_adjust(wspace=0.18)
    for ax, c in zip(axes, COHORTS_DIABLO):
        auroc = read_tsv(STAGE9_DIABLO / c / "auroc.tsv")
        null = read_tsv(STAGE9_DIABLO / c / "null_dist.tsv")
        summary = read_tsv(STAGE9_DIABLO / c / "summary.tsv")
        col = COHORT_COLOR[c]
        comps = sorted(auroc["comp"].unique())
        positions = list(comps)
        # null violins
        for comp in comps:
            vals = null[null["comp"] == comp]["auc"].values
            if len(vals):
                parts = ax.violinplot([vals], positions=[comp], widths=0.6,
                                      showmeans=False, showmedians=True,
                                      showextrema=False)
                for pc in parts["bodies"]:
                    pc.set_facecolor("lightgray"); pc.set_edgecolor("gray"); pc.set_alpha(0.65)
        # observed
        ax.plot(auroc["comp"], auroc["cv_auc"], "-o", color=col,
                lw=1.5, markersize=8, markeredgecolor="black", markeredgewidth=0.6)
        for _, r in summary.iterrows():
            ax.text(r["comp"], r["cv_auc"] + 0.02,
                    f"p = {r['perm_p']:.2g}", fontsize=7,
                    ha="center", color="black")
        ax.axhline(0.5, color="gray", ls=":", lw=0.6)
        ax.set_xticks(comps)
        ax.set_xlabel("Number of components")
        ax.set_title(cohort_label(c), fontsize=10, color=col, fontweight="bold")
    axes[0].set_ylabel("Cross-validated AUROC")
    axes[0].set_ylim(0.4, 0.95)
    fig.tight_layout(w_pad=1.5)
    save(fig, SUPP / "figS5_diablo_perf_ncomp")


if __name__ == "__main__":
    main()
