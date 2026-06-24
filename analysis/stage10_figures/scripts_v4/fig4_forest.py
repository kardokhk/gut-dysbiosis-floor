"""Fig 4 (v4) — Forest plot of top 20 named depleted commensals by |pooled log2FC|.

Includes k (n_comparisons), I^2, FDR; highlights HACK-recovered exemplars
F. prausnitzii, O. splanchnicus, R. inulinivorans, B. thetaiotaomicron
plus C. scindens (bile-acid 7a-dehydroxylator) and A. caccae (butyrate producer).
"""
from __future__ import annotations
import sys
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    STAGE8, MAIN, set_style, save, read_tsv, panel_label,
    DEPLETED_COLOR, ENRICHED_COLOR, italic,
)

HIGHLIGHT = {
    "Faecalibacterium_prausnitzii",
    "Odoribacter_splanchnicus",
    "Roseburia_inulinivorans",
    "Bacteroides_thetaiotaomicron",
    "Clostridium_scindens",
    "Anaerostipes_caccae",
}


def pretty(name: str) -> str:
    parts = name.split("_")
    if len(parts) >= 2:
        return f"{parts[0][0]}. {'_'.join(parts[1:])}".replace("_", " ")
    return name


def is_named(name: str) -> bool:
    """Keep only species with a real Latin binomial (skip SGB / GGB / unnamed)."""
    if re.search(r"SGB\d+|GGB\d+|unclassified|_sp$|_sp_", name):
        return False
    parts = name.split("_")
    if len(parts) < 2:
        return False
    if not parts[0][:1].isupper():
        return False
    return True


def main():
    set_style()
    df = read_tsv(STAGE8 / "meta" / "meta_analysis_species.tsv")
    df["I2"] = pd.to_numeric(df["I2"], errors="coerce").fillna(0)
    # depleted & FDR <= 0.10
    dep = df[(df["pooled"] < 0) & (df["fdr_bh"] <= 0.10) & (df["n_studies"] >= 3)].copy()
    dep = dep[dep["species_leaf"].apply(is_named)]
    dep["abs_pooled"] = dep["pooled"].abs()
    dep = dep.sort_values("abs_pooled", ascending=False).head(20).copy()
    dep = dep.sort_values("pooled", ascending=True)  # most negative at top

    n_st = dep["n_studies"].astype(int).values
    n_cmp = dep["n_comparisons"].astype(int).values
    fdr = dep["fdr_bh"].values
    I2 = dep["I2"].values
    pool = dep["pooled"].values
    lo = dep["ci_lo"].values
    hi = dep["ci_hi"].values
    names = dep["species_leaf"].values

    fig = plt.figure(figsize=(7.2, 8.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.7, 1.5],
                          left=0.04, right=0.97, top=0.93, bottom=0.07, wspace=0.05)

    axF = fig.add_subplot(gs[0, 0])
    axT = fig.add_subplot(gs[0, 1], sharey=axF)

    y = np.arange(len(dep))
    for i, name in enumerate(names):
        is_hl = name in HIGHLIGHT
        c = DEPLETED_COLOR if not is_hl else "#0F3D52"
        lw = 1.6 if is_hl else 1.1
        axF.errorbar(pool[i], y[i],
                     xerr=[[pool[i] - lo[i]], [hi[i] - pool[i]]],
                     fmt="o", color=c, ecolor=c, capsize=2,
                     markersize=6 if is_hl else 4.5, lw=lw,
                     markeredgecolor="black" if is_hl else c,
                     markeredgewidth=0.6 if is_hl else 0)
    axF.axvline(0, color="black", ls="-", lw=0.6)
    axF.axvline(-1, color=DEPLETED_COLOR, ls=":", lw=0.7, alpha=0.7)
    axF.set_yticks(y)
    yticks = []
    for n in names:
        label = italic(pretty(n))
        if n in HIGHLIGHT:
            label = "★ " + label
        yticks.append(label)
    axF.set_yticklabels(yticks, fontsize=8)
    axF.set_xlabel("Pooled log$_2$FC (95% CI)")
    axF.set_title("Top 20 depleted commensals by $|$pooled log$_2$FC$|$",
                  loc="left", fontsize=11)
    axF.invert_yaxis()

    # text table on right
    axT.set_xlim(0, 1)
    axT.set_ylim(axF.get_ylim())
    axT.axis("off")
    headers = ["k", "studies", "I²", "FDR"]
    cols_x = [0.10, 0.30, 0.58, 0.85]
    for cx, h in zip(cols_x, headers):
        axT.text(cx, -0.55, h, fontsize=8.5, fontweight="bold",
                 ha="center", va="bottom")
    for i in range(len(dep)):
        axT.text(cols_x[0], y[i], f"{n_cmp[i]}", fontsize=8, ha="center", va="center")
        axT.text(cols_x[1], y[i], f"{n_st[i]}", fontsize=8, ha="center", va="center")
        axT.text(cols_x[2], y[i], f"{I2[i]:.0f}%", fontsize=8, ha="center", va="center")
        axT.text(cols_x[3], y[i], f"{fdr[i]:.1e}", fontsize=8, ha="center", va="center")

    # legend
    axF.scatter([], [], s=40, color="#0F3D52", edgecolor="black",
                label="★ HACK-recovered / named exemplar")
    axF.scatter([], [], s=25, color=DEPLETED_COLOR, label="Depleted commensal")
    axF.legend(loc="lower left", fontsize=8, frameon=True,
               framealpha=0.95, facecolor="white", edgecolor="lightgray")

    save(fig, MAIN / "fig4_forest")


if __name__ == "__main__":
    main()
