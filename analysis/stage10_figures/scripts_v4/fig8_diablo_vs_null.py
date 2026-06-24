"""DEPRECATED — folded into fig7_pooled_vs_stratified.py as new Panel D.
The DIABLO observed-vs-null AUROC visual is now part of Fig 7. This script is
retained for reference only; it is not invoked by run_all.py and its outputs
have been removed from main_v4/.

Fig 8 (v4) — DIABLO observed-vs-null AUROC per cohort (+ HACK 0/17 inset).

Each cohort: observed cross-validated AUROC vs label-shuffled null distribution
(100 perms). ncomp=2 fits; we plot comp=1 to match the caption.
Inset: 0/17 HACK top-tier species surface as control-side hubs in any cohort,
yet 4 (F. prausnitzii, O. splanchnicus, R. inulinivorans, B. thetaiotaomicron)
replicate as cross-cohort depleted at FDR<=0.10 — complementary axes.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    STAGE9_DIABLO, MAIN, set_style, save, read_tsv, panel_label,
    COHORT_COLOR, COHORT_SHORT,
)

COHORTS_DIABLO = ["YACHIDA_CRC_2019", "FRANZOSA_IBD_2019", "WANG_ESRD_2020"]


def main():
    set_style()
    summaries = {}
    nulls = {}
    for c in COHORTS_DIABLO:
        summaries[c] = read_tsv(STAGE9_DIABLO / c / "summary.tsv")
        nulls[c] = read_tsv(STAGE9_DIABLO / c / "null_dist.tsv")

    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(1, 1, top=0.91, bottom=0.32, left=0.10, right=0.97)
    ax = fig.add_subplot(gs[0, 0])

    positions = np.arange(len(COHORTS_DIABLO)) * 1.0
    width = 0.55
    for i, c in enumerate(COHORTS_DIABLO):
        col = COHORT_COLOR[c]
        null_c1 = nulls[c][nulls[c]["comp"] == 1]["auc"].values
        # violin
        parts = ax.violinplot([null_c1], positions=[positions[i]],
                              widths=width, showmeans=False, showmedians=True,
                              showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor("lightgray"); pc.set_edgecolor("gray"); pc.set_alpha(0.7)
        # observed point
        srow = summaries[c][summaries[c]["comp"] == 1].iloc[0]
        obs = srow["cv_auc"]
        ax.scatter([positions[i]], [obs], s=110, color=col,
                   edgecolor="black", lw=0.8, zorder=4)
        p = srow["perm_p"]
        ax.text(positions[i], obs + 0.025, f"AUROC = {obs:.3f}\np = {p:.2g}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        null_med = srow["null_median"]
        ax.scatter([positions[i]], [null_med], marker="_", color="black", s=200, lw=1.5,
                   zorder=3)

    ax.axhline(0.5, color="gray", ls=":", lw=0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels([COHORT_SHORT[c] for c in COHORTS_DIABLO])
    ax.set_ylabel("Cross-validated AUROC (DIABLO, comp = 1)")
    ax.set_title("Observed vs label-shuffled null  ($n$ = 100 perms per cohort, 5-fold × 10 CV, seed 42)",
                 loc="left")
    ax.set_ylim(0.40, 0.95)
    # legend
    obs_handle = plt.Line2D([0], [0], marker="o", color="black",
                            markerfacecolor="white", markersize=8, linestyle="none",
                            label="Observed AUROC (cohort)")
    null_handle = plt.Line2D([0], [0], marker="_", color="black", markersize=12,
                             linestyle="none", label="Null median")
    ax.legend(handles=[obs_handle, null_handle], loc="upper left", fontsize=8)

    # ---- inset: HACK 0/17 fact box (placed BELOW the main axis, not on top of data)
    from _style_v4 import italic as _it
    inset_ax = fig.add_axes([0.10, 0.04, 0.85, 0.22])
    inset_ax.axis("off")
    species_line = (
        f"{_it('F. prausnitzii')}, {_it('O. splanchnicus')}, "
        f"{_it('R. inulinivorans')}, {_it('B. thetaiotaomicron')}"
    )
    inset_ax.text(0.0, 1.0,
                  "HACK top-tier (n = 17):\n"
                  "• 0 surface as control-side degree-centrality hubs\n"
                  "• 4 / 17 replicate as cross-cohort depleted (FDR ≤ 0.10):\n"
                  f"   {species_line}",
                  fontsize=8, va="top", ha="left",
                  bbox=dict(boxstyle="round,pad=0.4", fc="#F4F4F4", ec="gray", lw=0.5))

    save(fig, MAIN / "fig8_diablo_vs_null")


if __name__ == "__main__":
    main()
