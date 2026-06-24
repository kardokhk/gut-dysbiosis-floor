"""Fig 4 — Cross-study meta-analysis integration.

Panels:
  A) Volcano of pooled log2FC effect vs −log10 FDR (Stage 8c meta), I² as colour.
  B) Forest plot of top 20 species by |pooled effect| meeting FDR≤0.10; CI bars + I².
  C) Stacked bar of how many studies vs comparisons each top species appears in.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MAIN, STAGE8, log_done, read_tsv, save, set_style


def main():
    set_style()
    meta = read_tsv(STAGE8 / "meta" / "meta_analysis_species.tsv")
    meta = meta.copy()
    # Clip extreme FDR values for plotting so a handful of zeros don't dominate
    meta["nlog_fdr"] = -np.log10(meta["fdr_bh"].clip(lower=1e-20))
    meta["nlog_fdr"] = meta["nlog_fdr"].clip(upper=20)

    fig = plt.figure(figsize=(14, 9.5))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.55,
                          width_ratios=[1, 1.0])

    # --- A: volcano ---
    axA = fig.add_subplot(gs[0, 0])
    bg = meta[meta["fdr_bh"] >= 0.10]
    sig = meta[meta["fdr_bh"] < 0.10]
    axA.scatter(bg["pooled"], bg["nlog_fdr"], s=6, color="lightgrey",
                alpha=0.5, edgecolor="none")
    sc = axA.scatter(sig["pooled"], sig["nlog_fdr"], c=sig["I2"], cmap="viridis_r",
                     s=30, edgecolor="black", linewidth=0.3, vmin=0, vmax=100)
    axA.axhline(-np.log10(0.10), color="red", lw=0.5, ls="--", alpha=0.6,
                label="FDR=0.10")
    axA.axvline(0, color="black", lw=0.3, alpha=0.4)
    axA.set_xlabel("Pooled effect (log₂ FC degree)")
    axA.set_ylabel("−log₁₀ FDR  (clipped at 20)")
    axA.set_title("A  Random-effects meta-analysis volcano", loc="left", fontweight="bold")
    cbar = fig.colorbar(sc, ax=axA, fraction=0.04, pad=0.02)
    cbar.set_label("Heterogeneity I² (%)", fontsize=8)
    axA.legend(fontsize=7)

    # --- B: forest plot top 20 by |pooled| with FDR ≤ 0.10 ---
    axB = fig.add_subplot(gs[:, 1])
    sub = meta[meta["fdr_bh"] <= 0.10].copy()
    sub["abs_pooled"] = sub["pooled"].abs()
    sub = sub.nlargest(20, "abs_pooled").sort_values("pooled")
    y = np.arange(len(sub))
    colors = ["#1f77b4" if v < 0 else "#d62728" for v in sub["pooled"]]
    axB.hlines(y, sub["ci_lo"], sub["ci_hi"], color="grey", lw=1.2, alpha=0.6)
    axB.scatter(sub["pooled"], y, color=colors, s=50,
                edgecolor="black", linewidth=0.4, zorder=3)
    axB.axvline(0, color="black", lw=0.5)
    axB.set_yticks(y)
    species_lbl = [s[:32] for s in sub["species_leaf"]]
    axB.set_yticklabels(species_lbl, fontsize=7)
    # Expand x-limits to make room for annotation strip on the right
    xmin = sub["ci_lo"].min() - 1
    xmax = sub["ci_hi"].max() + 6
    axB.set_xlim(xmin, xmax)
    for yi, i2, k, fdr in zip(y, sub["I2"], sub["k"], sub["fdr_bh"]):
        axB.text(sub["ci_hi"].max() + 0.5, yi,
                 f"k={int(k)}  I²={i2:.0f}%  FDR={fdr:.1e}",
                 fontsize=6, va="center")
    axB.set_xlabel("Pooled log₂FC degree (disease − control)")
    axB.set_title("B  Top 20 species by |pooled effect|, FDR ≤ 0.10",
                  loc="left", fontweight="bold")

    # --- C: stacked bar of n_studies, n_comparisons for those top species ---
    axC = fig.add_subplot(gs[1, 0])
    nbar = np.arange(len(sub))
    width = 0.4
    axC.barh(nbar - width / 2, sub["n_studies"], width, color="#4c72b0",
             edgecolor="black", linewidth=0.3, label="Studies contributing")
    axC.barh(nbar + width / 2, sub["n_comparisons"], width, color="#dd8452",
             edgecolor="black", linewidth=0.3, label="Disease-arm comparisons")
    axC.set_yticks(nbar)
    axC.set_yticklabels([s[:28] for s in sub["species_leaf"]], fontsize=6)
    axC.set_xlabel("Count")
    axC.set_title("C  Support across studies & arms", loc="left", fontweight="bold")
    axC.legend(loc="lower right", fontsize=7)

    fig.suptitle("Figure 4 | Cross-study integration via random-effects meta-analysis",
                 fontsize=12, fontweight="bold", y=0.995)
    save(fig, MAIN / "fig4_cross_study")
    log_done("fig4_cross_study", "ok")


if __name__ == "__main__":
    main()
