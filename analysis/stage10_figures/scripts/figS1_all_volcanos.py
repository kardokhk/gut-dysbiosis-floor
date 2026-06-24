"""S1 — Per-cohort/arm log2FC volcanos (all comparisons)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import STAGE8, SUPP, log_done, read_tsv, save, set_style


def volcano(ax, df, title):
    df = df.copy()
    df["p"] = df["p_log2fc_degree"].clip(lower=1e-20)
    df["nlogp"] = -np.log10(df["p"])
    keystone = df["is_keystone_any"].fillna(False)
    species_mask = df["type"] == "species"
    metab_mask = df["type"] == "metabolite"
    bg = df[(~keystone)]
    ax.scatter(bg["log2fc_degree"], bg["nlogp"], s=3, color="lightgrey",
               alpha=0.4, edgecolor="none")
    ks = df[keystone & species_mask]
    ax.scatter(ks["log2fc_degree"], ks["nlogp"], s=15, color="#2a9d8f",
               edgecolor="black", linewidth=0.2, label="Species ks")
    km = df[keystone & metab_mask]
    ax.scatter(km["log2fc_degree"], km["nlogp"], s=15, color="#e76f51",
               edgecolor="black", linewidth=0.2, label="Metabolite ks")
    ax.axhline(-np.log10(0.05), color="red", lw=0.4, ls="--", alpha=0.5)
    ax.axvline(0, color="black", lw=0.3, alpha=0.3)
    ax.set_title(title, fontsize=8)


def main():
    set_style()
    files = sorted([p for p in (STAGE8 / "log2fc").glob("*.tsv")
                    if "summary" not in p.name])
    n = len(files)
    ncol = 3
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.2 * nrow))
    axes = axes.flatten()
    for i, p in enumerate(files):
        df = read_tsv(p)
        title = p.stem.replace("__", "  ")
        volcano(axes[i], df, title)
        if i == 0:
            axes[i].legend(fontsize=7, loc="upper left")
        if i % ncol == 0:
            axes[i].set_ylabel("−log₁₀ p")
        if i // ncol == nrow - 1:
            axes[i].set_xlabel("log₂FC degree")
    for j in range(n, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Supplementary Fig S1 | All log2FC volcanos (Stage 8a)",
                 fontsize=11, fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, SUPP / "figS1_all_volcanos")
    log_done("figS1_all_volcanos", "ok")


if __name__ == "__main__":
    main()
