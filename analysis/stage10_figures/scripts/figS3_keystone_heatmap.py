"""S3 — Heatmap of keystone counts (study × stratum × track)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import COHORT_SHORT, STAGE7, SUPP, log_done, read_tsv, save, set_style


def main():
    set_style()
    df = read_tsv(STAGE7 / "stage7_summary.tsv").copy()
    df["total_ks"] = df["n_keystone_species"].fillna(0) + df["n_keystone_metabolites"].fillna(0)
    df["label"] = (df["study"].map(COHORT_SHORT).fillna(df["study"])
                   + " · " + df["stratum"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 8), sharey=True)
    for ax, track in zip(axes, ["spearman", "partial_spearman", "spearman_sgb"]):
        sub = df[df["track"] == track].copy()
        pivot = sub.pivot_table(index="label",
                                values=["n_keystone_species", "n_keystone_metabolites"],
                                aggfunc="mean").fillna(0)
        pivot = pivot.reindex(columns=["n_keystone_species", "n_keystone_metabolites"])
        pivot = pivot.sort_values("n_keystone_species", ascending=True)
        im = ax.imshow(pivot.values, aspect="auto", cmap="magma_r",
                       vmin=0, vmax=max(70, pivot.values.max() + 1))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Species", "Metabolite"], rotation=20)
        ax.set_yticks(range(len(pivot)))
        ax.set_yticklabels(pivot.index, fontsize=6)
        ax.set_title(track, fontweight="bold")
        for y in range(pivot.shape[0]):
            for x in range(pivot.shape[1]):
                ax.text(x, y, f"{int(pivot.values[y, x])}", ha="center", va="center",
                        fontsize=6, color="white")
        if track == "spearman_sgb":
            cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
            cbar.set_label("Keystone count", fontsize=8)

    fig.suptitle("Supplementary Fig S3 | Keystone counts per study × stratum × track",
                 fontsize=11, fontweight="bold", y=0.995)
    fig.tight_layout()
    save(fig, SUPP / "figS3_keystone_heatmap")
    log_done("figS3_keystone_heatmap", "ok")


if __name__ == "__main__":
    main()
