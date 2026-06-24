"""Fig 3 — Differential keystones.

Panels (3 + 1 layout):
  A) Volcano (log2FC_degree, −log10 p) for Franzosa Control vs CD; keystones highlighted.
  B) Volcano for Yachida Healthy vs Stage_III_IV.
  C) Volcano for Wang Control vs ESRD.
  D) Heatmap of top conserved-control keystones (Stage 8b) showing frac_keystone in
     control vs disease arms; species ordered by Δ frac.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MAIN, STAGE8, log_done, read_tsv, save, set_style


COMPARISONS = [
    ("FRANZOSA_IBD_2019__spearman__Control_vs_CD.tsv", "Franzosa  Control vs CD"),
    ("YACHIDA_CRC_2019__spearman__Healthy_vs_Stage_III_IV.tsv", "Yachida  Healthy vs Stage III/IV"),
    ("WANG_ESRD_2020__spearman__Control_vs_ESRD.tsv", "Wang  Control vs ESRD"),
]


def volcano(ax, df, title):
    df = df.copy()
    # Clip very small p-values to a visualisation floor so a few exact-zeros
    # don't squash the rest of the points to the bottom of the panel.
    df["p"] = df["p_log2fc_degree"].clip(lower=1e-20)
    df["nlogp"] = -np.log10(df["p"])
    df["abs_log2fc"] = df["log2fc_degree"].abs()

    keystone = df["is_keystone_any"].fillna(False)
    species_mask = df["type"] == "species"
    metab_mask = df["type"] == "metabolite"

    # background non-keystone, non-significant
    bg = df[(~keystone) & (df["p"] >= 0.05)]
    ax.scatter(bg["log2fc_degree"], bg["nlogp"], s=4, color="lightgrey",
               alpha=0.5, edgecolor="none")

    # significant non-keystone
    sig = df[(~keystone) & (df["p"] < 0.05)]
    ax.scatter(sig["log2fc_degree"], sig["nlogp"], s=6, color="grey",
               alpha=0.65, edgecolor="none")

    # keystone species
    ks = df[keystone & species_mask]
    ax.scatter(ks["log2fc_degree"], ks["nlogp"], s=22, color="#2a9d8f",
               edgecolor="black", linewidth=0.3, label="Species keystone")
    # keystone metabolite
    km = df[keystone & metab_mask]
    ax.scatter(km["log2fc_degree"], km["nlogp"], s=22, color="#e76f51",
               edgecolor="black", linewidth=0.3, label="Metabolite keystone")

    # label top movers (by |log2fc| * sig)
    label_pool = df[keystone].copy()
    label_pool["rank"] = label_pool["abs_log2fc"] * label_pool["nlogp"]
    top = label_pool.nlargest(8, "rank")
    for _, r in top.iterrows():
        name = str(r["name"]).split("__", 1)[-1][:28]
        ax.annotate(name, (r["log2fc_degree"], r["nlogp"]),
                    fontsize=6, alpha=0.85,
                    xytext=(3, 2), textcoords="offset points")

    ax.axhline(-np.log10(0.05), color="red", lw=0.5, ls="--", alpha=0.6)
    ax.axvline(0, color="black", lw=0.3, alpha=0.4)
    ax.axvline(-1, color="black", lw=0.3, ls=":", alpha=0.4)
    ax.axvline(1, color="black", lw=0.3, ls=":", alpha=0.4)
    ax.set_xlabel("log₂ FC degree  (disease / control)")
    ax.set_ylabel("−log₁₀ p   (clipped at 20)")
    ax.legend(fontsize=6, loc="upper left")


def main():
    set_style()

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.4,
                          height_ratios=[1.0, 1.2],
                          top=0.93, bottom=0.18)

    # --- Volcanos A,B,C ---
    panel_letters = "ABC"
    for i, (fname, ttl) in enumerate(COMPARISONS):
        ax = fig.add_subplot(gs[0, i])
        df = read_tsv(STAGE8 / "log2fc" / fname)
        volcano(ax, df, ttl)
        ax.set_title(f"{panel_letters[i]}  {ttl}", loc="left", fontweight="bold",
                     fontsize=9, pad=4)

    # --- Panel D: conservation heatmap ---
    axD = fig.add_subplot(gs[1, :])
    cons = read_tsv(STAGE8 / "conservation" / "conservation_species_merged.tsv")
    # Show species seen in at least 2 control studies as keystone OR with strong delta
    cons = cons[(cons["n_studies_keystone_control"] >= 2) |
                (cons["delta_frac_keystone_disease_minus_control"].abs() >= 0.5)]
    cons = cons.copy()
    cons["abs_delta"] = cons["delta_frac_keystone_disease_minus_control"].abs()
    top = cons.nlargest(30, "abs_delta").sort_values(
        "delta_frac_keystone_disease_minus_control")

    mat = top[["frac_keystone_control", "frac_keystone_disease"]].to_numpy()
    species = top["species_leaf"].tolist()
    im = axD.imshow(mat.T, aspect="auto", cmap="RdYlBu_r", vmin=0, vmax=1)
    axD.set_yticks([0, 1])
    axD.set_yticklabels(["Control arms", "Disease arms"])
    axD.set_xticks(range(len(species)))
    axD.set_xticklabels(species, rotation=80, ha="right", fontsize=7)
    cbar = fig.colorbar(im, ax=axD, fraction=0.025, pad=0.01)
    cbar.set_label("Fraction of arms where species is a keystone", fontsize=8)
    # Annotate Δ on top axis as numeric strip
    deltas = top["delta_frac_keystone_disease_minus_control"].to_numpy()
    for xi, d in enumerate(deltas):
        axD.text(xi, -0.7, f"{d:+.2f}", ha="center", va="bottom", fontsize=6,
                 color=("#d62728" if d > 0 else "#1f77b4"))
    axD.set_title("D  Conserved-control keystones lost (or gained) in disease  (Δ shown above)",
                  loc="left", fontweight="bold")

    fig.suptitle("Figure 3 | Differential keystones across cohorts",
                 fontsize=12, fontweight="bold", y=0.995)
    save(fig, MAIN / "fig3_differential_keystones")
    log_done("fig3_differential_keystones", "ok")


if __name__ == "__main__":
    main()
