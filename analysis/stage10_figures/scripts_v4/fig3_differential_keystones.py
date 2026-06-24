"""Fig 3 (v4) — Volcano of meta-analysis: 70 depleted vs 6 enriched.

Volcano of per-species pooled log2FC vs -log10 BH-FDR, coloured by I^2.
70-species depleted set defined as n_studies>=3, pooled<-1, FDR<=0.05.
6-species enriched set: n_studies>=3, pooled>1, FDR<=0.05.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    STAGE8, MAIN, set_style, save, read_tsv, panel_label,
    DEPLETED_COLOR, ENRICHED_COLOR, NEUTRAL_GRAY, italic,
)

NAMED = [
    "Clostridium_scindens",
    "Anaerostipes_caccae",
    "Sellimonas_intestinalis",
    "Coprococcus_phoceensis",
    "Blautia_producta",
    "Faecalibacterium_prausnitzii",
    "Odoribacter_splanchnicus",
    "Roseburia_inulinivorans",
    "Bacteroides_thetaiotaomicron",
]


def is_dep_70(row):
    return (row["n_studies"] >= 3) and (row["pooled"] < -1) and (row["fdr_bh"] <= 0.05)


def is_enr_6(row):
    return (row["n_studies"] >= 3) and (row["pooled"] > 1) and (row["fdr_bh"] <= 0.05)


def main():
    set_style()
    df = read_tsv(STAGE8 / "meta" / "meta_analysis_species.tsv")
    # cap at 50 for plotting so extreme points don't compress the rest
    df["neglog10fdr_raw"] = -np.log10(df["fdr_bh"].clip(lower=1e-300))
    Y_CAP = 25.0
    df["neglog10fdr"] = df["neglog10fdr_raw"].clip(upper=Y_CAP)
    df["I2"] = pd.to_numeric(df["I2"], errors="coerce").fillna(0).clip(0, 100)

    df["set"] = "other"
    df.loc[df.apply(is_dep_70, axis=1), "set"] = "dep70"
    df.loc[df.apply(is_enr_6, axis=1), "set"] = "enr6"

    n_dep = (df["set"] == "dep70").sum()
    n_enr = (df["set"] == "enr6").sum()

    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(1, 1, top=0.97, bottom=0.11, left=0.10, right=0.92)
    ax = fig.add_subplot(gs[0, 0])

    # background
    others = df[df["set"] == "other"]
    ax.scatter(others["pooled"], others["neglog10fdr"], s=8, color=NEUTRAL_GRAY,
               alpha=0.35, edgecolor="none", rasterized=True)

    # depleted & enriched, coloured by I^2 via Viridis
    for grp, marker, edge in [("dep70", "o", DEPLETED_COLOR), ("enr6", "s", ENRICHED_COLOR)]:
        sub = df[df["set"] == grp]
        sc = ax.scatter(sub["pooled"], sub["neglog10fdr"],
                        c=sub["I2"], cmap="viridis", vmin=0, vmax=100,
                        s=35, marker=marker, edgecolor=edge, linewidth=0.8,
                        alpha=0.95)
    # colorbar
    cb = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.02, aspect=20)
    cb.set_label("$I^2$ heterogeneity (%)", fontsize=9)

    # FDR threshold lines
    ax.axhline(-np.log10(0.05), color="black", ls="--", lw=0.7, alpha=0.6)
    ax.axvline(-1, color=DEPLETED_COLOR, ls=":", lw=0.7, alpha=0.6)
    ax.axvline(1, color=ENRICHED_COLOR, ls=":", lw=0.7, alpha=0.6)

    # label named exemplars
    name_map = {
        "Clostridium_scindens":          (-2.815, "C. scindens"),
        "Anaerostipes_caccae":           (-2.362, "A. caccae"),
        "Sellimonas_intestinalis":       (-2.965, "S. intestinalis"),
        "Coprococcus_phoceensis":        (-2.752, "C. phoceensis"),
        "Blautia_producta":              (-2.558, "B. producta"),
        "Faecalibacterium_prausnitzii":  (-1.625, "F. prausnitzii"),
        "Odoribacter_splanchnicus":      (-2.164, "O. splanchnicus"),
        "Roseburia_inulinivorans":       (-1.504, "R. inulinivorans"),
        "Bacteroides_thetaiotaomicron":  (-1.432, "B. thetaiotaomicron"),
    }
    # staggered y-offsets so labels don't pile up on top of each other
    stagger = [3.5, 5.0, 6.5, 8.0, 9.5, 11.0, 12.5, 14.0, 15.5]
    for i, sp in enumerate(NAMED):
        row = df[df["species_leaf"] == sp]
        if row.empty:
            continue
        x = row["pooled"].iloc[0]
        y = row["neglog10fdr"].iloc[0]
        short = name_map[sp][1]
        ty = stagger[i % len(stagger)]
        tx = x - 2.0
        ax.annotate(italic(short), xy=(x, y), xytext=(tx, ty),
                    fontsize=7.5, ha="right", va="center",
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.4))

    ax.set_xlabel("Pooled log$_2$FC (disease vs control, network degree)")
    ax.set_ylabel("-log$_{10}$ BH-FDR")

    # set range to leave room for label arrows
    ax.set_xlim(df["pooled"].min() - 1.5, df["pooled"].max() + 1.0)
    ax.set_ylim(-0.5, Y_CAP * 1.08)
    n_capped = int((df["neglog10fdr_raw"] > Y_CAP).sum())
    if n_capped:
        ax.text(0.98, 0.99,
                f"({n_capped} points capped at -log$_{{10}}$ FDR = {Y_CAP:g})",
                transform=ax.transAxes, fontsize=7, ha="right", va="top",
                color="gray")

    panel_label(ax, "", x=0, y=1.01)
    save(fig, MAIN / "fig3_differential_keystones")


if __name__ == "__main__":
    main()
