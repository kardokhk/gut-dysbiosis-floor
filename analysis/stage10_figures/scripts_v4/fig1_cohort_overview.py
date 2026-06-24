"""Fig 1 (v4) — Paired-omics resource on which the depleted-commensal core is defined.

3-panel A/B/C: samples, metabolite features, species features.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    COHORTS, COHORT_SHORT, COHORT_COLOR, COHORT_PLATFORM,
    STAGE4, MAIN, set_style, save, read_tsv, panel_label, cohort_label,
)


def load_paired():
    rows = []
    for c in COHORTS:
        p = STAGE4 / c / "raw_paired" / "paired_samples.tsv"
        df = read_tsv(p)
        df["cohort"] = c
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def main():
    set_style()
    paired = load_paired()
    summary = read_tsv(STAGE4 / "stage4_summary.tsv")

    fig = plt.figure(figsize=(7.6, 10.2))
    gs = fig.add_gridspec(3, 1, hspace=0.55, top=0.96, bottom=0.06, left=0.18, right=0.96,
                          height_ratios=[1.7, 1.0, 1.0])

    # ---- Panel A: paired samples per cohort, stacked by study_group
    # Per-cohort palettes — colours are reused across cohorts but each bar carries
    # its own in-segment label so colour-clashes never confuse reading.
    axA = fig.add_subplot(gs[0, 0])
    pivot = paired.groupby(["cohort", "study_group"]).size().unstack(fill_value=0)
    pivot = pivot.loc[sorted(pivot.index, key=lambda c: -pivot.loc[c].sum())]
    cohort_labels = [cohort_label(c, two_line=True) for c in pivot.index]
    # ordered group lists per cohort (PI-specified)
    cohort_groups_order = {
        "YACHIDA_CRC_2019":               ["Healthy", "HS", "MP", "Stage_0", "Stage_I_II", "Stage_III_IV"],
        "ERAWIJANTARI_GASTRIC_CANCER_2020": ["Healthy", "Gastrectomy"],
        "FRANZOSA_IBD_2019":              ["Control", "CD", "UC"],
        "iHMP_IBDMDB_2019":               ["nonIBD", "CD", "UC"],
        "MARS_IBS_2020":                  ["H", "C", "D"],
        "WANG_ESRD_2020":                 ["Control", "ESRD"],
    }
    palette = plt.get_cmap("tab20").colors
    x = np.arange(len(pivot))
    totals = np.zeros(len(pivot))
    # draw each cohort with per-cohort group ordering
    for xi, cohort in enumerate(pivot.index):
        order = [g for g in cohort_groups_order.get(cohort, list(pivot.columns))
                 if g in pivot.columns and pivot.loc[cohort, g] > 0]
        bottom_c = 0.0
        for gi, g in enumerate(order):
            v = float(pivot.loc[cohort, g])
            axA.bar(xi, v, bottom=bottom_c, color=palette[gi * 2 % len(palette)],
                    edgecolor="white", linewidth=0.4)
            # in-segment label (only if segment is large enough to read)
            if v >= 18:
                axA.text(xi, bottom_c + v / 2.0, g, ha="center", va="center",
                         fontsize=6.5, color="white", fontweight="bold")
            bottom_c += v
        totals[xi] = bottom_c
    max_total = totals.max()
    # n= count just above bar top (legend strip removed — in-segment labels are sufficient)
    for xi, cohort in enumerate(pivot.index):
        axA.text(xi, totals[xi] + max_total * 0.015, f"n={int(totals[xi])}",
                 ha="center", va="bottom", fontsize=8, fontweight="bold")
    axA.set_ylim(0, max_total * 1.12)
    axA.set_xticks(x)
    axA.set_xticklabels(cohort_labels, rotation=30, ha="right", fontsize=8)
    axA.set_ylabel("Paired metagenome+\nmetabolome samples")
    panel_label(axA, "A", x=-0.14, y=1.08)

    # ---- Panel B: metabolite feature counts coloured by platform
    axB = fig.add_subplot(gs[1, 0])
    summary["cohort_short"] = summary["cohort"].map(lambda c: cohort_label(c))
    summary["platform"] = summary["cohort"].map(COHORT_PLATFORM)
    sB = summary.sort_values("metabolites_final", ascending=True)
    plat_color = {"targeted": "#5D7BAA", "untargeted": "#D88A5A"}
    colors = [plat_color[p] for p in sB["platform"]]
    axB.barh(sB["cohort_short"], sB["metabolites_final"], color=colors,
             edgecolor="black", linewidth=0.4)
    xmax = sB["metabolites_final"].max()
    for y, v in enumerate(sB["metabolites_final"]):
        axB.text(v + xmax * 0.01, y, f"{int(v):,}", va="center", fontsize=8)
    axB.set_xlim(0, xmax * 1.10)
    axB.set_xlabel("Metabolite features after filtering")
    handles = [plt.Rectangle((0, 0), 1, 1, color=plat_color[k]) for k in ["targeted", "untargeted"]]
    axB.legend(handles, ["Targeted (CE / LC / GC)", "Untargeted LC-MS"],
               loc="lower right", fontsize=8, frameon=True, framealpha=0.9)
    panel_label(axB, "B", x=-0.12, y=1.06)

    # ---- Panel C: species feature counts
    axC = fig.add_subplot(gs[2, 0])
    sC = summary.sort_values("species_final", ascending=True)
    axC.barh(sC["cohort_short"], sC["species_final"],
             color=[COHORT_COLOR[c] for c in sC["cohort"]],
             edgecolor="black", linewidth=0.4)
    xmax = sC["species_final"].max()
    for y, v in enumerate(sC["species_final"]):
        axC.text(v + xmax * 0.01, y, f"{int(v):,}", va="center", fontsize=8)
    axC.set_xlim(0, xmax * 1.10)
    axC.set_xlabel("Species features after filtering")
    panel_label(axC, "C", x=-0.12, y=1.06)

    save(fig, MAIN / "fig1_cohort_overview")


if __name__ == "__main__":
    main()
