"""Fig 1 — cohort sample-distribution overview.

Panels:
  A) Stacked bar of paired-sample counts per cohort, broken down by study_group.
  B) Bar of metabolite feature counts (final filter, Stage 4) per cohort, coloured by platform.
  C) Bar of species feature counts (Stage 4 final) per cohort.
  D) Bar of total paired samples per cohort, with disease label.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (
    COHORTS,
    COHORT_COLOR,
    COHORT_DISEASE,
    COHORT_PLATFORM,
    COHORT_SHORT,
    MAIN,
    STAGE4,
    log_done,
    read_tsv,
    save,
    set_style,
)


def load_paired_samples():
    rows = []
    for c in COHORTS:
        p = STAGE4 / c / "raw_paired" / "paired_samples.tsv"
        df = read_tsv(p)
        df["cohort"] = c
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def main():
    set_style()
    paired = load_paired_samples()
    summary = read_tsv(STAGE4 / "stage4_summary.tsv")

    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.35,
                          top=0.90, bottom=0.07)

    # --- Panel A: stacked bar of study_group composition per cohort ---
    axA = fig.add_subplot(gs[0, :])
    pivot = (
        paired.groupby(["cohort", "study_group"]).size().unstack(fill_value=0)
    )
    # Order cohorts by total descending
    pivot = pivot.loc[sorted(pivot.index, key=lambda c: -pivot.loc[c].sum())]
    cohort_labels = [COHORT_SHORT[c] for c in pivot.index]

    palette = plt.get_cmap("tab20").colors
    groups = list(pivot.columns)
    bottom = np.zeros(len(pivot))
    x = np.arange(len(pivot))
    for i, g in enumerate(groups):
        vals = pivot[g].to_numpy()
        axA.bar(x, vals, bottom=bottom, label=g, color=palette[i % len(palette)],
                edgecolor="white", linewidth=0.4)
        bottom = bottom + vals
    max_total = max(bottom)
    axA.set_ylim(0, max_total * 1.13)
    for xi, total in zip(x, bottom):
        axA.text(xi, total + max_total * 0.01, f"n={int(total)}",
                 ha="center", va="bottom", fontsize=8)
    axA.set_xticks(x)
    axA.set_xticklabels(cohort_labels, rotation=15, ha="right")
    axA.set_ylabel("Paired metagenome+metabolome samples")
    axA.set_title("A  Cohort sample distribution by study group",
                  loc="left", fontweight="bold", pad=10)
    axA.legend(ncol=5, bbox_to_anchor=(1.0, 1.18), loc="upper right", fontsize=7)

    # --- Panel B: metabolite feature counts coloured by platform ---
    axB = fig.add_subplot(gs[1, 0])
    summary["cohort_short"] = summary["cohort"].map(COHORT_SHORT)
    summary["platform"] = summary["cohort"].map(COHORT_PLATFORM)
    summary = summary.sort_values("metabolites_final", ascending=True)
    plat_color = {"targeted": "#4c72b0", "untargeted": "#dd8452"}
    colors = [plat_color[p] for p in summary["platform"]]
    axB.barh(summary["cohort_short"], summary["metabolites_final"], color=colors,
             edgecolor="black", linewidth=0.4)
    for y, v in enumerate(summary["metabolites_final"]):
        axB.text(v + max(summary["metabolites_final"]) * 0.01, y, f"{int(v):,}",
                 va="center", fontsize=8)
    axB.set_xlabel("Metabolites (post Stage 4 filtering)")
    axB.set_title("B  Metabolite feature counts", loc="left", fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=plat_color[k]) for k in ["targeted", "untargeted"]]
    axB.legend(handles, ["Targeted", "Untargeted"], loc="lower right")

    # --- Panel C: species feature counts ---
    axC = fig.add_subplot(gs[1, 1])
    summary2 = summary.sort_values("species_final", ascending=True)
    axC.barh(summary2["cohort_short"], summary2["species_final"],
             color=[COHORT_COLOR[c] for c in summary2["cohort"]],
             edgecolor="black", linewidth=0.4)
    for y, v in enumerate(summary2["species_final"]):
        axC.text(v + max(summary2["species_final"]) * 0.01, y, f"{int(v):,}",
                 va="center", fontsize=8)
    axC.set_xlabel("Species (post Stage 4 filtering)")
    axC.set_title("C  Species feature counts", loc="left", fontweight="bold")

    fig.suptitle(
        "Figure 1 | Six-cohort multi-omic sample distribution and feature space",
        fontsize=12, fontweight="bold", y=0.995,
    )
    save(fig, MAIN / "fig1_cohort_overview")
    log_done("fig1_cohort_overview", "ok")


if __name__ == "__main__":
    main()
