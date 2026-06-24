"""Supp Fig S6 (v11) — HACK comparison.

Two-panel:
  A. Overlap between HACK top-17 catalogue and the 142-species v10 core
     (depleted at BH-q <= 0.05). Bar / two-set Venn-style visual.
     The 142-species core picks up *F. prausnitzii* (q = 7.7e-6) and
     *R. inulinivorans* (q = 1.1e-5) from the HACK extended list.
  B. HACK species report card: for each HACK species in our universe,
     show its mixed-model coef (x) and BH-q (y, -log10 scale, capped),
     coloured by HACK tier (top17 vs extended). q = 0.05 dashed line.
     Trends (O. splanchnicus q ~ 0.35), passes (F. prausnitzii, R.
     inulinivorans), and non-trends (B. thetaiotaomicron coef +0.27,
     q ~ 0.24) all visible.

Source:
  analysis/stage8_meta/hack/hack_reference.tsv          (HACK list + tier)
  analysis/stage_v10/discovery_maaslin/all_results.tsv  (coef + q in our fit)
  analysis/stage_v10/discovery_core.tsv                 (142-core species set)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v11_common import (
    set_style, save, panel_label, italic_species,
    PANEL_WIDTH_FULL,
    STAGE_V10, ANALYSIS,
)
from _v18_common import COHORT_SHORT, MAIN_DIR, SUPP_DIR  # noqa: F401


def _panel_a(ax, hack_top, core_set, overlap_top):
    """Two-circle Venn-style for HACK top-17 vs 142-species core."""
    n_hack = len(hack_top)
    n_core = len(core_set)
    n_overlap = len(overlap_top)

    # Position two overlapping circles
    cA = (-0.55, 0)
    cB = (0.55, 0)
    rA = 0.85
    rB = 1.25

    circA = Circle(cA, rA, color="#1b9e77", alpha=0.45, linewidth=0)
    circB = Circle(cB, rB, color="#d95f02", alpha=0.40, linewidth=0)
    ax.add_patch(circA)
    ax.add_patch(circB)

    ax.text(-1.20, 0.92, "HACK top-17", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color="#0f5a44")
    ax.text(1.30, 1.30, "142-species core", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color="#7a3500")

    ax.text(-0.85, 0, f"{n_hack - n_overlap}",
            ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(1.00, 0, f"{n_core - n_overlap}",
            ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(0.05, 0, f"{n_overlap}",
            ha="center", va="center", fontsize=10, fontweight="bold",
            color="#222")

    # Annotate the overlap species, two columns if more than 2
    if overlap_top:
        ax.text(0.0, -1.55, "overlap species:",
                ha="center", va="top", fontsize=5.8, color="#222")
        # Two per line
        for i in range(0, len(overlap_top), 2):
            line = ", ".join(italic_species(s) for s in overlap_top[i:i + 2])
            ax.text(0.0, -1.78 - 0.20 * (i // 2), line,
                    ha="center", va="top", fontsize=5.6, color="#222")

    # Layout: leave room above for title and below for caption
    ax.set_xlim(-2.0, 2.5)
    ax.set_ylim(-2.4, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")


def _panel_b(ax, report):
    """HACK report card: coef (x) vs -log10(q) (y), tiered."""
    report = report.dropna(subset=["coef", "qval"]).copy()
    report["nlq"] = -np.log10(report["qval"].clip(lower=1e-30))

    tier_colors = {"top17": "#1b9e77", "extended": "#d95f02"}
    for tier, sub in report.groupby("tier"):
        ax.scatter(sub["coef"], sub["nlq"],
                   c=tier_colors.get(tier, "#666"),
                   edgecolor="black", linewidth=0.4,
                   s=32, label=tier, zorder=3)

    # q = 0.05 threshold (-log10(0.05) = 1.301)
    ax.axhline(-np.log10(0.05), color="#444", linestyle="--",
               linewidth=0.6, zorder=1)
    ax.axvline(0, color="#888", linestyle=":", linewidth=0.5, zorder=1)
    xr = max(0.5, np.nanmax(np.abs(report["coef"])) * 1.1)
    yr = max(1.6, np.nanmax(report["nlq"]) * 1.08)

    # De-cluttered labelling: ONLY the four HACK-top-17 species that overlap the
    # 142-core (F. prausnitzii, R. intestinalis, F. saccharivorans, C. catus)
    # plus B. thetaiotaomicron (the high-coef non-trend contrast). Dropping the
    # dense overlapping minor-point labels.
    label_set = {
        "Faecalibacterium_prausnitzii",
        "Roseburia_intestinalis",
        "Fusicatenibacter_saccharivorans",
        "Coprococcus_catus",
        "Bacteroides_thetaiotaomicron",
    }
    labels = []
    for _, r in report.iterrows():
        sp = r["species"]
        if sp in label_set:
            labels.append(ax.text(r["coef"], r["nlq"],
                                  italic_species(sp),
                                  fontsize=5.8, color="#222", ha="center"))
    if labels:
        try:
            from adjustText import adjust_text
            adjust_text(labels, ax=ax,
                        arrowprops=dict(arrowstyle="-", color="#666", lw=0.3),
                        force_text=(0.5, 0.8),
                        force_points=(0.4, 0.6),
                        expand_text=(1.15, 1.4),
                        expand_points=(1.2, 1.4))
        except Exception as exc:  # pragma: no cover
            print(f"  [warn] adjust_text on S6 failed: {exc}")

    ax.text(0.02, -np.log10(0.05) + 0.05, "q = 0.05",
            transform=ax.get_yaxis_transform(),
            fontsize=5.8, color="#444", va="bottom")

    ax.set_xlabel("Per-species case-vs-control coefficient (mixed model)")
    ax.set_ylabel("-log10(BH-q)")
    ax.set_xlim(-xr, xr)
    ax.set_ylim(0, yr)
    ax.legend(title="HACK tier", title_fontsize=6.5, fontsize=6,
              loc="upper right", frameon=True, framealpha=0.85,
              edgecolor="#999")


def main():
    set_style()

    hack = pd.read_csv(
        ANALYSIS / "stage8_meta/hack/hack_reference.tsv", sep="\t")
    all_res = pd.read_csv(
        STAGE_V10 / "discovery_maaslin/all_results.tsv", sep="\t")
    core = pd.read_csv(STAGE_V10 / "discovery_core.tsv", sep="\t")
    core_set = set(core["species"].tolist())

    # Build per-HACK-species report joining mixed-model coef + q
    all_res = all_res.rename(columns={"feature": "species"})
    # If duplicated species, take the CaseCtrl=Case row
    if "metadata" in all_res.columns:
        all_res = all_res[all_res["metadata"] == "CaseCtrl"]
    report = hack.merge(
        all_res[["species", "coef", "pval", "qval"]],
        left_on="species_leaf", right_on="species",
        how="left",
    )

    hack_top = hack[hack["tier"] == "top17"]["species_leaf"].tolist()
    overlap_top = [s for s in hack_top if s in core_set]
    # If overlap_top is < 2, broaden: count from ALL HACK (top17+extended)
    # against core, to show the F. prausnitzii / R. inulinivorans hits.
    hack_all = hack["species_leaf"].tolist()
    overlap_all = [s for s in hack_all if s in core_set]
    # Use overlap_top for the strict HACK-top-17 overlap circle;
    # report overlap_all in the caption underneath.

    fig_w = PANEL_WIDTH_FULL
    fig_h = 95 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[0.42, 0.58],
        wspace=0.30, left=0.05, right=0.97, top=0.84, bottom=0.16,
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    _panel_a(axA, hack_top, core_set, overlap_top)
    _panel_b(axB, report)

    # Sub-caption under panel A reporting full overlap (top17 + extended)
    overlap_all_lbl = ", ".join(italic_species(s) for s in overlap_all) \
        if overlap_all else "(none)"
    axA.text(
        0.0, -2.55,
        f"full HACK (top-17 + extended) overlap with 142-core: "
        f"{len(overlap_all)} species",
        ha="center", va="top", fontsize=5.8, color="#333",
    )

    panel_label(axA, "a", x=0.02, y=1.02)
    panel_label(axB, "b", x=-0.10, y=1.02)

    out = SUPP_DIR / "supp_fig_s6_hack_comparison"
    save(fig, out)
    print(f"Supp Fig S6 written to {out}; "
          f"top17_overlap={len(overlap_top)} all_overlap={len(overlap_all)}")


if __name__ == "__main__":
    main()
