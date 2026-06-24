"""Fig 2 — network topology comparison across cohorts/strata/tracks.

Panels:
  A) Total significant edges (FDR<=0.05) vs sample size n_samples_used, per stratum, marker=track.
  B) Density vs modularity, coloured by cohort; only spearman track, exclude pooled.
  C) SGB-vs-genome edge counts: scatter of n_edges (spearman) vs n_edges (spearman_sgb)
     per cohort/stratum on log scale.
  D) Bar of n_keystone_species per cohort (mean across non-pooled strata, spearman track).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (
    COHORT_COLOR,
    COHORT_SHORT,
    MAIN,
    STAGE6,
    STAGE7,
    log_done,
    read_tsv,
    save,
    set_style,
)


TRACK_MARKER = {"spearman": "o", "partial_spearman": "s", "spearman_sgb": "^"}


def main():
    set_style()
    netw = read_tsv(STAGE6 / "stage6_summary.tsv")
    keys = read_tsv(STAGE7 / "stage7_summary.tsv")

    netw = netw[netw["stratum"] != "pooled"].copy()
    keys = keys[keys["stratum"] != "pooled"].copy()

    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.3)

    # --- A: total significant edges vs sample size ---
    axA = fig.add_subplot(gs[0, 0])
    for track in ["spearman", "partial_spearman", "spearman_sgb"]:
        sub = netw[netw["method"] == track]
        for cohort in sub["study"].unique():
            cd = sub[sub["study"] == cohort]
            total_edges = cd["edges_pos_fdr05"] + cd["edges_neg_fdr05"]
            axA.scatter(cd["n_samples_used"], total_edges + 1,
                        marker=TRACK_MARKER[track], color=COHORT_COLOR[cohort],
                        s=40, alpha=0.75, edgecolor="black", linewidth=0.3,
                        label=cohort if track == "spearman" else None)
    axA.set_yscale("log")
    axA.set_xlabel("Samples per stratum")
    axA.set_ylabel("Significant edges (FDR ≤ 0.05) + 1")
    axA.set_title("A  Edge density grows with sample size", loc="left", fontweight="bold")

    # Cohort legend
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", color=COHORT_COLOR[c],
                          markeredgecolor="black", markersize=6, label=COHORT_SHORT[c])
               for c in COHORT_COLOR]
    handles += [plt.Line2D([0], [0], marker=TRACK_MARKER[t], linestyle="", color="grey",
                            markeredgecolor="black", markersize=6, label=t)
                for t in TRACK_MARKER]
    axA.legend(handles=handles, ncol=2, fontsize=7, loc="lower right")

    # --- B: density vs modularity (spearman track) ---
    axB = fig.add_subplot(gs[0, 1])
    keys_sp = keys[keys["track"] == "spearman"].copy()
    keys_sp = keys_sp.dropna(subset=["modularity"])
    keys_sp = keys_sp[keys_sp["n_edges"] > 0]
    for cohort in keys_sp["study"].unique():
        cd = keys_sp[keys_sp["study"] == cohort]
        axB.scatter(cd["density"], cd["modularity"],
                    color=COHORT_COLOR[cohort], s=50, alpha=0.8,
                    edgecolor="black", linewidth=0.3, label=COHORT_SHORT[cohort])
    axB.set_xlabel("Network density")
    axB.set_ylabel("Louvain modularity")
    axB.set_title("B  Sparser networks are more modular", loc="left", fontweight="bold")
    axB.legend(fontsize=7, loc="upper right")

    # --- C: SGB vs genome edge counts ---
    axC = fig.add_subplot(gs[1, 0])
    sp = netw[netw["method"] == "spearman"][["study", "stratum", "edges_pos_fdr05", "edges_neg_fdr05"]]
    sp["edges"] = sp["edges_pos_fdr05"] + sp["edges_neg_fdr05"]
    sgb = netw[netw["method"] == "spearman_sgb"][["study", "stratum", "edges_pos_fdr05", "edges_neg_fdr05"]]
    sgb["edges_sgb"] = sgb["edges_pos_fdr05"] + sgb["edges_neg_fdr05"]
    merged = sp[["study", "stratum", "edges"]].merge(sgb[["study", "stratum", "edges_sgb"]],
                                                       on=["study", "stratum"])
    for cohort in merged["study"].unique():
        cd = merged[merged["study"] == cohort]
        axC.scatter(cd["edges"] + 1, cd["edges_sgb"] + 1,
                    color=COHORT_COLOR[cohort], s=50, alpha=0.8,
                    edgecolor="black", linewidth=0.3, label=COHORT_SHORT[cohort])
    lim_lo, lim_hi = 1, max(merged[["edges", "edges_sgb"]].max().max() * 1.5, 10)
    axC.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "--", color="grey", lw=0.8)
    axC.set_xscale("log")
    axC.set_yscale("log")
    axC.set_xlim(lim_lo, lim_hi)
    axC.set_ylim(lim_lo, lim_hi)
    axC.set_xlabel("Edges (genome-resolved, +1)")
    axC.set_ylabel("Edges (SGB, +1)")
    axC.set_title("C  SGB vs genome recovery is concordant", loc="left", fontweight="bold")
    axC.legend(fontsize=7, loc="lower right")

    # --- D: keystone counts per cohort (mean across non-pooled strata, spearman) ---
    axD = fig.add_subplot(gs[1, 1])
    k_sp = keys[keys["track"] == "spearman"]
    agg = (k_sp.groupby("study")[["n_keystone_species", "n_keystone_metabolites"]]
              .mean().reset_index())
    agg["total"] = agg["n_keystone_species"] + agg["n_keystone_metabolites"]
    agg = agg.sort_values("total", ascending=True)
    y = np.arange(len(agg))
    axD.barh(y, agg["n_keystone_species"], color="#2a9d8f",
             edgecolor="black", linewidth=0.3, label="Species keystones")
    axD.barh(y, agg["n_keystone_metabolites"], left=agg["n_keystone_species"],
             color="#e76f51", edgecolor="black", linewidth=0.3, label="Metabolite keystones")
    axD.set_yticks(y)
    axD.set_yticklabels([COHORT_SHORT[c] for c in agg["study"]])
    axD.set_xlabel("Mean keystones per stratum (spearman track)")
    axD.set_title("D  Keystone count by cohort", loc="left", fontweight="bold")
    axD.legend(loc="lower right")

    fig.suptitle("Figure 2 | Network topology across cohorts, strata, and inference tracks",
                 fontsize=12, fontweight="bold", y=0.995)
    save(fig, MAIN / "fig2_topology")
    log_done("fig2_topology", "ok")


if __name__ == "__main__":
    main()
