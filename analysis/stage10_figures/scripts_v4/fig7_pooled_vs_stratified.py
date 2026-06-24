"""Fig 7 (v4) — Pooled-vs-stratified audit + DIABLO observed-vs-null AUROC.

4 panels:
  A) per-cohort fraction of pooled edges spurious vs fraction stratum-only masked
  B) Jaccard similarity per (study, stratum) vs pooled
  C) stacked counts of pooled-only-vs-stratum and stratum-only edges per
     (study, stratum)
  D) DIABLO observed cross-validated AUROC vs label-shuffled null distribution
     per cohort (YACHIDA, FRANZOSA, WANG) — migrated from former fig8.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    COHORTS, COHORT_SHORT, COHORT_COLOR, STAGE8, STAGE9_DIABLO, MAIN,
    set_style, save, read_tsv, panel_label, cohort_label,
)

COHORTS_DIABLO = ["YACHIDA_CRC_2019", "FRANZOSA_IBD_2019", "WANG_ESRD_2020"]


def main():
    set_style()
    summary = read_tsv(STAGE8 / "pooled_vs_stratified" / "all_six_summary.tsv")
    summary = summary[summary["study"].isin(COHORTS)].copy()

    per_str = []
    for c in COHORTS:
        p = STAGE8 / "pooled_vs_stratified" / f"{c}__per_stratum_vs_pooled.tsv"
        if p.exists():
            df = read_tsv(p)
            per_str.append(df)
    per_str = pd.concat(per_str, ignore_index=True)

    fig = plt.figure(figsize=(7.6, 8.2))
    gs = fig.add_gridspec(2, 2, top=0.94, bottom=0.10, left=0.12, right=0.97,
                          hspace=0.50, wspace=0.55)

    # ---- A: scatter frac_pooled_spurious vs frac_stratum_only_masked
    axA = fig.add_subplot(gs[0, 0])
    handles_A = []
    for _, r in summary.iterrows():
        c = r["study"]
        h = axA.scatter(r["frac_pooled_spurious"], r["frac_stratum_only_masked"],
                        s=70, color=COHORT_COLOR[c], edgecolor="black", lw=0.6,
                        label=cohort_label(c))
        handles_A.append(h)
    axA.set_xlabel("Fraction of pooled edges that are spurious")
    axA.set_ylabel("Fraction of stratum-only masked edges")
    axA.set_xlim(-0.03, 1); axA.set_ylim(0, 1.05)
    axA.legend(loc="lower right", fontsize=7, frameon=True,
               framealpha=0.95, facecolor="white", edgecolor="lightgray")
    panel_label(axA, "A")

    # ---- B: Jaccard per (study, stratum) vs pooled
    axB = fig.add_subplot(gs[0, 1])
    strata_order = []
    bars = []
    for c in COHORTS:
        sub = per_str[per_str["study"] == c].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("jaccard", ascending=False)
        for _, r in sub.iterrows():
            strata_order.append((c, str(r["stratum"])))
            bars.append(r["jaccard"])
    y = np.arange(len(strata_order))
    colors = [COHORT_COLOR[c] for c, _ in strata_order]
    axB.barh(y, bars, color=colors, edgecolor="black", lw=0.3)
    axB.set_yticks(y)
    axB.set_yticklabels([f"{cohort_label(c)} · {s}" for c, s in strata_order], fontsize=6)
    axB.invert_yaxis()
    axB.set_xlabel("Jaccard(pooled, stratum)")
    axB.set_xlim(0, max(bars) * 1.1 if bars else 1)
    panel_label(axB, "B")

    # ---- C: stacked counts per (study, stratum)
    axC = fig.add_subplot(gs[1, 0])
    labels = []; pooled_only = []; stratum_only = []; intersection = []
    for c in COHORTS:
        sub = per_str[per_str["study"] == c]
        for _, r in sub.iterrows():
            labels.append(f"{cohort_label(c)}\n{r['stratum']}")
            pooled_only.append(r["n_in_pooled_only_vs_this_stratum"])
            stratum_only.append(r["n_in_stratum_only"])
            intersection.append(r["n_intersection"])
    x = np.arange(len(labels))
    axC.bar(x, intersection, color="#5DA5DA", label="Intersection (pooled ∩ stratum)",
            edgecolor="white", lw=0.4)
    axC.bar(x, pooled_only, bottom=intersection, color="#FAA43A",
            label="Pooled-only (spurious)", edgecolor="white", lw=0.4)
    axC.bar(x, stratum_only,
            bottom=np.array(intersection) + np.array(pooled_only),
            color="#60BD68", label="Stratum-only (masked)", edgecolor="white", lw=0.4)
    axC.set_yscale("log")
    axC.set_xticks(x)
    axC.set_xticklabels([l.replace("\n", " · ") for l in labels],
                        rotation=70, ha="right", fontsize=6)
    axC.set_ylabel("Edge count (log scale)")
    # legend ABOVE panel, centred, so it doesn't clash with bars or panel-letter
    axC.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1,
               frameon=False)
    panel_label(axC, "C")

    # ---- D: DIABLO observed AUROC vs label-shuffled null per cohort
    axD = fig.add_subplot(gs[1, 1])
    summaries_d = {}
    nulls_d = {}
    for c in COHORTS_DIABLO:
        summaries_d[c] = read_tsv(STAGE9_DIABLO / c / "summary.tsv")
        nulls_d[c] = read_tsv(STAGE9_DIABLO / c / "null_dist.tsv")
    positions = np.arange(len(COHORTS_DIABLO))
    width = 0.55
    for i, c in enumerate(COHORTS_DIABLO):
        col = COHORT_COLOR[c]
        null_c1 = nulls_d[c][nulls_d[c]["comp"] == 1]["auc"].values
        parts = axD.violinplot([null_c1], positions=[positions[i]],
                               widths=width, showmeans=False, showmedians=True,
                               showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor("lightgray"); pc.set_edgecolor("gray"); pc.set_alpha(0.7)
        srow = summaries_d[c][summaries_d[c]["comp"] == 1].iloc[0]
        obs = srow["cv_auc"]
        axD.scatter([positions[i]], [obs], s=80, color=col,
                    edgecolor="black", lw=0.7, zorder=4)
        null_med = srow["null_median"]
        axD.scatter([positions[i]], [null_med], marker="_", color="black", s=140, lw=1.2,
                    zorder=3)
    axD.axhline(0.5, color="gray", ls=":", lw=0.7)
    axD.set_xticks(positions)
    axD.set_xticklabels([cohort_label(c, two_line=True) for c in COHORTS_DIABLO], fontsize=8, rotation=30, ha="right")
    axD.set_ylabel("CV AUROC (DIABLO, comp = 1)")
    axD.set_ylim(0.40, 0.95)
    obs_handle = plt.Line2D([0], [0], marker="o", color="black",
                            markerfacecolor="white", markersize=7, linestyle="none",
                            label="Observed")
    null_handle = plt.Line2D([0], [0], marker="_", color="black", markersize=10,
                             linestyle="none", label="Null median")
    axD.legend(handles=[obs_handle, null_handle], loc="lower left", fontsize=7, frameon=False)
    panel_label(axD, "D")

    save(fig, MAIN / "fig7_pooled_vs_stratified")


if __name__ == "__main__":
    main()
