"""S3 (v4) — Hub-count heatmap study x stratum x track."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    COHORTS, COHORT_SHORT, STAGE7, SUPP, cohort_label,
    set_style, save, read_tsv,
)


def main():
    set_style()
    s7 = read_tsv(STAGE7 / "stage7_summary.tsv")
    s7["hubs"] = s7["n_keystone_species"].fillna(0) + s7["n_keystone_metabolites"].fillna(0)
    s7["row"] = s7["study"] + " · " + s7["stratum"].astype(str)

    tracks = ["spearman", "partial_spearman", "spearman_sgb"]
    track_labels = {"spearman": "Spearman",
                    "partial_spearman": "Partial Spearman",
                    "spearman_sgb": "SGB Spearman"}

    rows = sorted(s7["row"].unique(), key=lambda x: (
        COHORTS.index(x.split(" · ")[0]) if x.split(" · ")[0] in COHORTS else 99,
        x))

    mat = np.full((len(rows), len(tracks)), np.nan)
    nedge = np.full((len(rows), len(tracks)), np.nan)
    for i, r in enumerate(rows):
        for j, tr in enumerate(tracks):
            sub = s7[(s7["row"] == r) & (s7["track"] == tr)]
            if len(sub):
                mat[i, j] = sub["hubs"].iloc[0]
                nedge[i, j] = sub["n_edges"].iloc[0]
    # blank cells where degenerate (n_edges == 0)
    mat_masked = np.where(nedge == 0, np.nan, mat)

    fig, ax = plt.subplots(figsize=(4.5, max(6.5, 0.18 * len(rows))))
    im = ax.imshow(mat_masked, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(tracks)))
    ax.set_xticklabels([track_labels[t] for t in tracks], rotation=30, ha="right")
    ax.set_yticks(range(len(rows)))
    # shorter row labels
    short_rows = []
    for r in rows:
        c, s = r.split(" · ", 1)
        short_rows.append(f"{cohort_label(c)} · {s}")
    ax.set_yticklabels(short_rows, fontsize=6)
    # annotate
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat_masked[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{int(v)}", ha="center", va="center",
                        fontsize=6, color="white" if v > np.nanmax(mat_masked) / 2 else "black")
    fig.colorbar(im, ax=ax, label="Hub count (species + metabolite)", shrink=0.4)
    n_blank = int(np.sum(nedge == 0))
    ax.set_title(f"Hub counts (blank cells = degenerate 0-edge strata, n = {n_blank})", fontsize=9)
    fig.tight_layout()
    save(fig, SUPP / "figS3_keystone_heatmap")


if __name__ == "__main__":
    main()
