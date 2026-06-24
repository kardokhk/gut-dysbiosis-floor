"""Fig 6 — Pooled vs stratified inference demonstration.

Demonstrates Simpson's-paradox-style discordance between a single pooled correlation
network and per-stratum networks.

Panels:
  A) Per-study fraction of pooled edges that are 'pooled-only spurious' (not present in
     any stratum) and 'stratum-only masked' (present in some stratum but not pooled).
  B) Per-stratum Jaccard with pooled (lower = more divergence) — grouped bars.
  C) Per-stratum n_in_pooled_only (pooled edges absent in that stratum) and
     n_in_stratum_only (stratum-specific edges) — stacked bars per study.
  D) Counts of sign-flipped edges per stratum (Franzosa: 49 in CD, 69 in Control, 0 in UC).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import COHORT_COLOR, COHORT_SHORT, MAIN, STAGE8, log_done, read_tsv, save, set_style


PVS_DIR = STAGE8 / "pooled_vs_stratified"
STUDIES = ["FRANZOSA_IBD_2019", "YACHIDA_CRC_2019", "WANG_ESRD_2020"]


def main():
    set_style()
    summary = read_tsv(PVS_DIR / "pooled_vs_stratified_summary.tsv")
    summary = summary.set_index("study").loc[STUDIES].reset_index()

    per_stratum = []
    for s in STUDIES:
        df = read_tsv(PVS_DIR / f"{s}__per_stratum_vs_pooled.tsv")
        df["study"] = s
        per_stratum.append(df)
    per_stratum = pd.concat(per_stratum, ignore_index=True)

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.35)

    # --- A: Fraction spurious / masked ---
    axA = fig.add_subplot(gs[0, 0])
    x = np.arange(len(summary))
    width = 0.35
    axA.bar(x - width / 2, summary["frac_pooled_spurious"], width,
            color="#d62728", edgecolor="black", linewidth=0.4,
            label="Pooled-only spurious  (pooled edges not in any stratum)")
    axA.bar(x + width / 2, summary["frac_stratum_only_masked"], width,
            color="#1f77b4", edgecolor="black", linewidth=0.4,
            label="Stratum-only masked  (stratum edges absent from pooled)")
    for xi, s, m in zip(x, summary["frac_pooled_spurious"], summary["frac_stratum_only_masked"]):
        axA.text(xi - width / 2, s + 0.02, f"{s:.0%}", ha="center", fontsize=7)
        axA.text(xi + width / 2, m + 0.02, f"{m:.0%}", ha="center", fontsize=7)
    axA.set_xticks(x)
    axA.set_xticklabels([COHORT_SHORT[s] for s in summary["study"]], rotation=10)
    axA.set_ylabel("Fraction of edge set")
    axA.set_ylim(0, 1.0)
    axA.set_title("A  Pooled inference fails in both directions",
                  loc="left", fontweight="bold")
    axA.legend(fontsize=7, loc="upper right")

    # --- B: Per-stratum Jaccard ---
    axB = fig.add_subplot(gs[0, 1])
    for s, color in zip(STUDIES, ["#911eb4", "#e6194b", "#4363d8"]):
        cd = per_stratum[per_stratum["study"] == s]
        xs = np.arange(len(cd))
        axB.bar(xs + STUDIES.index(s) * 0.0, cd["jaccard"],
                color=COHORT_COLOR[s], edgecolor="black", linewidth=0.3,
                alpha=0.85, label=COHORT_SHORT[s])
    # Combined index style
    cd_all = per_stratum.reset_index(drop=True)
    x_all = np.arange(len(cd_all))
    axB.clear()
    bars = axB.bar(x_all, cd_all["jaccard"],
                   color=[COHORT_COLOR[s] for s in cd_all["study"]],
                   edgecolor="black", linewidth=0.3)
    axB.set_xticks(x_all)
    axB.set_xticklabels([f"{COHORT_SHORT[s].split()[0]}:{st}" for s, st in
                         zip(cd_all["study"], cd_all["stratum"])],
                        rotation=45, ha="right", fontsize=7)
    axB.set_ylabel("Jaccard(pooled, stratum)")
    axB.set_title("B  Edge-set agreement between pooled and each stratum is low",
                  loc="left", fontweight="bold")
    axB.set_ylim(0, max(cd_all["jaccard"]) * 1.2)

    # --- C: per-stratum counts (in_pooled_only vs in_stratum_only) ---
    axC = fig.add_subplot(gs[1, 0])
    axC.bar(x_all, cd_all["n_in_pooled_only_vs_this_stratum"],
            color="#d62728", edgecolor="black", linewidth=0.3,
            label="Pooled edge absent in stratum (potential confound)")
    axC.bar(x_all, cd_all["n_in_stratum_only"],
            bottom=cd_all["n_in_pooled_only_vs_this_stratum"],
            color="#1f77b4", edgecolor="black", linewidth=0.3,
            label="Stratum-specific edge missed by pooled")
    axC.set_xticks(x_all)
    axC.set_xticklabels([f"{COHORT_SHORT[s].split()[0]}:{st}" for s, st in
                         zip(cd_all["study"], cd_all["stratum"])],
                        rotation=45, ha="right", fontsize=7)
    axC.set_ylabel("Number of edges")
    axC.set_title("C  Edge discordance by stratum", loc="left", fontweight="bold")
    axC.legend(fontsize=7, loc="upper right")

    # --- D: sign-flipped counts (only Franzosa has non-zero) ---
    axD = fig.add_subplot(gs[1, 1])
    sign_x = np.arange(len(cd_all))
    axD.bar(sign_x, cd_all["n_sign_flipped_vs_pooled"],
            color=[COHORT_COLOR[s] for s in cd_all["study"]],
            edgecolor="black", linewidth=0.3)
    for xi, n in zip(sign_x, cd_all["n_sign_flipped_vs_pooled"]):
        if n > 0:
            axD.text(xi, n + 0.5, str(int(n)), ha="center", fontsize=7)
    axD.set_xticks(sign_x)
    axD.set_xticklabels([f"{COHORT_SHORT[s].split()[0]}:{st}" for s, st in
                         zip(cd_all["study"], cd_all["stratum"])],
                        rotation=45, ha="right", fontsize=7)
    axD.set_ylabel("Sign-flipped edges vs pooled")
    axD.set_title("D  Direct Simpson's-paradox events  (sign flips)",
                  loc="left", fontweight="bold")

    fig.suptitle("Figure 6 | Pooled-vs-stratified inference: confounding produces both "
                 "spurious and masked associations",
                 fontsize=12, fontweight="bold", y=0.995)
    save(fig, MAIN / "fig6_pooled_vs_stratified")
    log_done("fig6_pooled_vs_stratified", "ok")


if __name__ == "__main__":
    main()
