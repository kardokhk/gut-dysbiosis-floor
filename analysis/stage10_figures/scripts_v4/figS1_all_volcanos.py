"""S1 (v4) — Per-cohort × disease-arm log2FC volcanos (Stage 8a)."""
from __future__ import annotations
import re
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    STAGE8, SUPP, set_style, save, read_tsv, panel_label,
    DEPLETED_COLOR, ENRICHED_COLOR, NEUTRAL_GRAY, DISPLAY_LABEL,
)


def volcano(ax, df, title):
    df = df.copy()
    df["p"] = df["p_log2fc_degree"].clip(lower=1e-20)
    df["nlogp"] = -np.log10(df["p"])
    keystone = df["is_keystone_any"].fillna(False)
    species_mask = df["type"] == "species"
    metab_mask = df["type"] == "metabolite"
    bg = df[~keystone]
    ax.scatter(bg["log2fc_degree"], bg["nlogp"], s=3, color=NEUTRAL_GRAY,
               alpha=0.35, edgecolor="none")
    ks = df[keystone & species_mask]
    ax.scatter(ks["log2fc_degree"], ks["nlogp"], s=18, color=DEPLETED_COLOR,
               edgecolor="black", linewidth=0.25, label="Hub species")
    km = df[keystone & metab_mask]
    ax.scatter(km["log2fc_degree"], km["nlogp"], s=18, color=ENRICHED_COLOR,
               edgecolor="black", linewidth=0.25, label="Hub metabolite")
    ax.axhline(-np.log10(0.05), color="red", lw=0.5, ls="--", alpha=0.65)
    ax.axvline(0, color="black", lw=0.3, alpha=0.4)
    ax.set_title(title, fontsize=5.5, pad=3)


def main():
    set_style()
    files = sorted([p for p in (STAGE8 / "log2fc").glob("*.tsv")
                    if "summary" not in p.name])
    n = len(files)
    ncol = 3
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.5, 2.5 * nrow))
    axes = axes.flatten()
    for i, p in enumerate(files):
        df = read_tsv(p)
        # shorten title: replace cohort with display label; drop "spearman" segment entirely
        stem = p.stem.replace("__", " · ")
        for _old in sorted(DISPLAY_LABEL.keys(), key=len, reverse=True):
            if _old in stem:
                stem = stem.replace(_old, DISPLAY_LABEL[_old])
                break
        stem = stem.replace(" · spearman", "").replace("spearman · ", "").replace("spearman", "")
        stem = re.sub(r"_vs_", " vs. ", stem).replace("_", " ")
        volcano(axes[i], df, stem)
        if i == 0:
            axes[i].legend(fontsize=7, loc="upper left")
        if i % ncol == 0:
            axes[i].set_ylabel("-log$_{10}$ p")
        if i // ncol == nrow - 1:
            axes[i].set_xlabel("log$_2$FC degree")
    for j in range(n, len(axes)):
        axes[j].set_visible(False)
    fig.tight_layout(pad=1.2, w_pad=1.5, h_pad=1.5)
    save(fig, SUPP / "figS1_all_volcanos")


if __name__ == "__main__":
    main()
