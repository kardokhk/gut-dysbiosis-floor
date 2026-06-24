"""S5 — Cross-cohort relaxed-threshold edges: bipartite-style edge tables and counts."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import COHORT_COLOR, COHORT_SHORT, STAGE9, SUPP, log_done, read_tsv, save, set_style


def main():
    set_style()
    edges = read_tsv(STAGE9 / "minttea" / "cross_cohort_relaxed_edges.tsv")

    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.35)

    # A: edge weight histograms per cohort
    axA = fig.add_subplot(gs[0, 0])
    for cohort, sub in edges.groupby("cohort"):
        axA.hist(sub["edge_weight"], bins=15, histtype="step",
                 color=COHORT_COLOR.get(cohort, "black"), lw=1.6,
                 label=COHORT_SHORT.get(cohort, cohort))
    axA.set_xlabel("Edge weight (relaxed threshold)")
    axA.set_ylabel("Edge count")
    axA.set_title("A  Cross-view edge weight distribution", loc="left", fontweight="bold")
    axA.legend(fontsize=7)

    # B: edge counts by pair_type per cohort
    axB = fig.add_subplot(gs[0, 1])
    ct = (edges.groupby(["cohort", "pair_type"]).size()
                .unstack(fill_value=0))
    ct = ct.loc[sorted(ct.index)]
    x = np.arange(len(ct))
    width = 0.25
    for i, p in enumerate(ct.columns):
        axB.bar(x + i * width, ct[p], width, label=p, edgecolor="black", linewidth=0.3)
    axB.set_xticks(x + width)
    axB.set_xticklabels([COHORT_SHORT.get(c, c) for c in ct.index], rotation=15)
    axB.set_ylabel("Edge count")
    axB.set_title("B  Edge count by view-pair type", loc="left", fontweight="bold")
    axB.legend(fontsize=7)

    # C: top features by degree per cohort (combined)
    axC = fig.add_subplot(gs[1, :])
    rows = []
    for cohort, sub in edges.groupby("cohort"):
        names = list(sub["feature.x"]) + list(sub["feature.y"])
        c = Counter(names).most_common(10)
        for n, v in c:
            short = n.replace("T__", "T:").replace("M__", "M:")
            short = short[:36]
            rows.append({"cohort": cohort, "feature": short, "degree": v})
    rdf = pd.DataFrame(rows)
    rdf["row_label"] = rdf["cohort"].map(COHORT_SHORT) + " | " + rdf["feature"]
    rdf = rdf.sort_values(["cohort", "degree"])
    axC.barh(rdf["row_label"], rdf["degree"],
             color=[COHORT_COLOR.get(c, "grey") for c in rdf["cohort"]],
             edgecolor="black", linewidth=0.3)
    axC.set_xlabel("Degree in relaxed cross-view network")
    axC.set_title("C  Top 10 hub features per cohort (relaxed cross-view network)",
                  loc="left", fontweight="bold")
    axC.tick_params(axis="y", labelsize=6)

    fig.suptitle("Supplementary Fig S5 | Relaxed-threshold cross-view edges from MintTea",
                 fontsize=11, fontweight="bold", y=0.995)
    save(fig, SUPP / "figS5_cross_cohort_relaxed")
    log_done("figS5_cross_cohort_relaxed", "ok")


if __name__ == "__main__":
    main()
