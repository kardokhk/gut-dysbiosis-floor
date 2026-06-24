"""S2 (v4) — Topology metrics split by inference track."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    COHORTS, COHORT_SHORT, COHORT_COLOR, STAGE6, STAGE7, SUPP,
    set_style, save, read_tsv, panel_label, TRACK_MARKER, cohort_label,
)


def main():
    set_style()
    s6 = read_tsv(STAGE6 / "stage6_summary.tsv")
    s7 = read_tsv(STAGE7 / "stage7_summary.tsv")
    s6["n_edges_fdr05"] = s6["edges_pos_fdr05"].fillna(0) + s6["edges_neg_fdr05"].fillna(0)
    s7["modularity"] = pd.to_numeric(s7["modularity"], errors="coerce")
    s7["density"] = pd.to_numeric(s7["density"], errors="coerce")

    tracks = ["spearman", "partial_spearman", "spearman_sgb"]
    track_labels = {"spearman": "Spearman",
                    "partial_spearman": "Partial Spearman",
                    "spearman_sgb": "SGB Spearman"}

    fig, axes = plt.subplots(3, 3, figsize=(7.5, 8.0))
    for i, tr in enumerate(tracks):
        sub6 = s6[s6["method"] == tr]
        sub7 = s7[s7["track"] == tr].dropna(subset=["modularity", "density"])
        sub7 = sub7[sub7["n_edges"] > 0]
        # edges vs N
        ax = axes[i, 0]
        for c in COHORTS:
            ss = sub6[sub6["study"] == c]
            ax.scatter(ss["n_samples_used"], ss["n_edges_fdr05"].replace(0, np.nan),
                       color=COHORT_COLOR[c], s=22, alpha=0.8,
                       edgecolor="black", lw=0.3)
        ax.set_yscale("log")
        ax.set_ylabel(f"{track_labels[tr]}\nedges (FDR≤0.05)", fontsize=8)
        if i == 2:
            ax.set_xlabel("N per stratum")
        # modularity vs density
        ax = axes[i, 1]
        for c in COHORTS:
            ss = sub7[sub7["study"] == c]
            ax.scatter(ss["density"], ss["modularity"],
                       color=COHORT_COLOR[c], s=22, alpha=0.8,
                       edgecolor="black", lw=0.3)
        if i == 2:
            ax.set_xlabel("Density")
        ax.set_ylabel("Modularity", fontsize=8)
        # hubs per stratum
        ax = axes[i, 2]
        sub7["hubs"] = sub7["n_keystone_species"].fillna(0) + sub7["n_keystone_metabolites"].fillna(0)
        means = sub7.groupby("study")["hubs"].mean().reindex(COHORTS)
        x = np.arange(len(means))
        ax.bar(x, means.values, color=[COHORT_COLOR[c] for c in means.index],
               edgecolor="black", lw=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels([cohort_label(c) for c in means.index],
                           rotation=50, ha="right", fontsize=5.5)
        ax.set_ylabel("Mean hubs / stratum", fontsize=8)
        if i == 0:
            axes[i, 0].set_title("Edges vs N", fontsize=10, loc="left")
            axes[i, 1].set_title("Modularity vs density", fontsize=10, loc="left")
            axes[i, 2].set_title("Hubs per stratum", fontsize=10, loc="left")

    fig.tight_layout(pad=1.2, h_pad=1.5, w_pad=1.5)
    save(fig, SUPP / "figS2_topology_per_track")


if __name__ == "__main__":
    main()
