"""S2 — Topology comparison split by inference track."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import COHORT_COLOR, COHORT_SHORT, STAGE6, STAGE7, SUPP, log_done, read_tsv, save, set_style


def main():
    set_style()
    netw = read_tsv(STAGE6 / "stage6_summary.tsv")
    keys = read_tsv(STAGE7 / "stage7_summary.tsv")
    netw = netw[netw["stratum"] != "pooled"].copy()
    keys = keys[keys["stratum"] != "pooled"].copy()
    tracks = ["spearman", "partial_spearman", "spearman_sgb"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for col, track in enumerate(tracks):
        # Row 0: edges vs samples
        ax = axes[0, col]
        sub = netw[netw["method"] == track]
        for cohort in sub["study"].unique():
            cd = sub[sub["study"] == cohort]
            total = cd["edges_pos_fdr05"] + cd["edges_neg_fdr05"]
            ax.scatter(cd["n_samples_used"], total + 1,
                       color=COHORT_COLOR[cohort], s=45, alpha=0.75,
                       edgecolor="black", linewidth=0.3,
                       label=COHORT_SHORT[cohort])
        ax.set_yscale("log")
        ax.set_xlabel("Samples per stratum")
        ax.set_ylabel("Significant edges (FDR ≤ 0.05) + 1")
        ax.set_title(f"{track}: edges vs N", fontweight="bold")
        if col == 0:
            ax.legend(fontsize=6, loc="lower right")

        # Row 1: modularity vs density
        ax2 = axes[1, col]
        ks = keys[(keys["track"] == track) & (keys["n_edges"] > 0)]
        ks = ks.dropna(subset=["modularity"])
        for cohort in ks["study"].unique():
            cd = ks[ks["study"] == cohort]
            ax2.scatter(cd["density"], cd["modularity"],
                        color=COHORT_COLOR[cohort], s=45, alpha=0.8,
                        edgecolor="black", linewidth=0.3,
                        label=COHORT_SHORT[cohort])
        ax2.set_xlabel("Density")
        ax2.set_ylabel("Modularity")
        ax2.set_title(f"{track}: modularity vs density", fontweight="bold")

    fig.suptitle("Supplementary Fig S2 | Topology metrics per inference track",
                 fontsize=11, fontweight="bold", y=0.995)
    fig.tight_layout()
    save(fig, SUPP / "figS2_topology_per_track")
    log_done("figS2_topology_per_track", "ok")


if __name__ == "__main__":
    main()
