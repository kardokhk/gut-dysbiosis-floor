"""Fig 2 (v4) — disease-stratum networks reveal microbe-metabolite couplings.

4 panels:
  A) significant edges per stratum vs stratum N on log-y, marker = inference track
  B) modularity vs edge density, primary Spearman
  C) species-track edges vs SGB-track edges (consistency)
  D) mean hub count per stratum (within each cohort)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    COHORTS, COHORT_SHORT, COHORT_COLOR, STAGE6, STAGE7, MAIN, cohort_label,
    set_style, save, read_tsv, panel_label, TRACK_MARKER,
)


def main():
    set_style()
    s6 = read_tsv(STAGE6 / "stage6_summary.tsv")
    s7 = read_tsv(STAGE7 / "stage7_summary.tsv")

    s6["n_edges_fdr05"] = s6["edges_pos_fdr05"].fillna(0) + s6["edges_neg_fdr05"].fillna(0)

    fig = plt.figure(figsize=(7.2, 7.0))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.42,
                          top=0.94, bottom=0.10, left=0.10, right=0.97)

    # ---- A: edges vs N, log-y
    axA = fig.add_subplot(gs[0, 0])
    for tr in ["spearman", "partial_spearman", "spearman_sgb"]:
        sub = s6[s6["method"] == tr]
        for c in COHORTS:
            ss = sub[sub["study"] == c]
            axA.scatter(ss["n_samples_used"], ss["n_edges_fdr05"].replace(0, np.nan),
                        marker=TRACK_MARKER[tr], color=COHORT_COLOR[c],
                        s=30, alpha=0.75, edgecolor="black", linewidth=0.3)
    axA.set_yscale("log")
    axA.set_xlabel("Samples per stratum (N)")
    axA.set_ylabel("Significant edges (|ρ|≥0.3, FDR≤0.05)")
    # legend: tracks
    th = [plt.Line2D([0], [0], marker=TRACK_MARKER[t], color="black",
                     linestyle="none", markersize=6,
                     markerfacecolor="lightgray", markeredgecolor="black")
          for t in ["spearman", "partial_spearman", "spearman_sgb"]]
    axA.legend(th, ["Spearman", "Partial Spearman", "SGB Spearman"],
               loc="lower right", fontsize=7)
    panel_label(axA, "A")

    # ---- B: modularity vs edge density, primary Spearman
    axB = fig.add_subplot(gs[0, 1])
    s7p = s7[s7["track"] == "spearman"].copy()
    s7p["modularity"] = pd.to_numeric(s7p["modularity"], errors="coerce")
    s7p["density"] = pd.to_numeric(s7p["density"], errors="coerce")
    s7p = s7p.dropna(subset=["modularity", "density"])
    s7p = s7p[s7p["n_edges"] > 0]
    for c in COHORTS:
        ss = s7p[s7p["study"] == c]
        axB.scatter(ss["density"], ss["modularity"],
                    color=COHORT_COLOR[c], s=30, alpha=0.8,
                    edgecolor="black", linewidth=0.3,
                    label=cohort_label(c))
    axB.set_xlabel("Edge density")
    axB.set_ylabel("Modularity")
    axB.legend(fontsize=6, loc="upper right", ncol=1)
    panel_label(axB, "B")

    # ---- C: species track vs SGB track edges (per stratum)
    axC = fig.add_subplot(gs[1, 0])
    sp = s6[s6["method"] == "spearman"][["study", "stratum", "n_edges_fdr05"]].rename(
        columns={"n_edges_fdr05": "n_species_track"})
    sg = s6[s6["method"] == "spearman_sgb"][["study", "stratum", "n_edges_fdr05"]].rename(
        columns={"n_edges_fdr05": "n_sgb_track"})
    merged = sp.merge(sg, on=["study", "stratum"])
    merged = merged[(merged["n_species_track"] > 0) | (merged["n_sgb_track"] > 0)]
    for c in COHORTS:
        ss = merged[merged["study"] == c]
        axC.scatter(ss["n_species_track"], ss["n_sgb_track"],
                    color=COHORT_COLOR[c], s=30, alpha=0.85,
                    edgecolor="black", linewidth=0.3, label=cohort_label(c))
    # x=y reference
    mmax = max(merged["n_species_track"].max(), merged["n_sgb_track"].max()) * 1.05
    mmin = max(1, min(merged["n_species_track"].replace(0, np.nan).min(),
                      merged["n_sgb_track"].replace(0, np.nan).min()))
    axC.plot([mmin, mmax], [mmin, mmax], ls="--", color="gray", linewidth=0.7)
    axC.set_xscale("log"); axC.set_yscale("log")
    axC.set_xlabel("Edges (species track)")
    axC.set_ylabel("Edges (SGB track)")
    panel_label(axC, "C")

    # ---- D: mean hub count per stratum within each cohort, primary track
    axD = fig.add_subplot(gs[1, 1])
    s7p["hubs"] = s7p["n_keystone_species"].fillna(0) + s7p["n_keystone_metabolites"].fillna(0)
    hub_per_cohort = s7p.groupby("study")["hubs"].agg(["mean", "std", "count"]).reindex(COHORTS)
    x = np.arange(len(hub_per_cohort))
    axD.bar(x, hub_per_cohort["mean"], yerr=hub_per_cohort["std"].fillna(0),
            color=[COHORT_COLOR[c] for c in hub_per_cohort.index],
            edgecolor="black", linewidth=0.4, capsize=3)
    axD.set_xticks(x)
    axD.set_xticklabels([cohort_label(c) for c in hub_per_cohort.index],
                        rotation=40, ha="right", fontsize=6)
    axD.set_ylabel("Mean hub count per stratum")
    panel_label(axD, "D")

    save(fig, MAIN / "fig2_topology")


if __name__ == "__main__":
    main()
