"""Main Fig 2 (v14) — Discovery 142-species depleted-commensal core.

The discovery 142-core is UNCHANGED from v11; only the nucleus-membership
annotation is updated to the v14 EIGHTEEN-species ten-cohort nucleus. There is
no cross-cohort log2FC matrix in this figure, so no held-out columns are added.

Two-panel composition:
  A. Volcano of all species tested by MaAsLin2 on MMUPHin-adjusted CLR;
     points coloured by significance + direction. The 18-species nucleus is
     annotated; F. prausnitzii (butyrate positive control) is flagged.
  B. Forest plot of the top 20 case-depleted species by BH-q, point size
     proportional to overall prevalence.

Data sources:
  - stage_v10/discovery_maaslin/all_results.tsv (full volcano universe)
  - stage_v10/discovery_core.tsv (142-species depleted core; for top-20 forest)
  - Nucleus: _v17_common.NUCLEUS (18 species, identical to v14/v16)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_v10/figures_v11/scripts")
from _v11_common import (
    set_style, save, panel_label, italic_species,
    PANEL_WIDTH_FULL, STAGE_V10,
)
from _v17_common import NUCLEUS, MAIN_DIR, COHORT_SHORT  # noqa: F401

# Positive-control / catalogue-overlap species annotated separately.
# (R. inulinivorans is now part of the 18-species nucleus, so it is removed here.)
HACK_2 = [
    "Faecalibacterium_prausnitzii",
]


def _find_feature(df: pd.DataFrame, target: str, column: str) -> str | None:
    """Return the feature/species id in df matching target (relaxed match)."""
    if target in df[column].values:
        return target
    # Try a relaxed match: collapse underscores/spaces and case
    norm = (df[column].astype(str)
            .str.lower()
            .str.replace(r"[\s_\.-]+", "_", regex=True))
    tnorm = target.lower().replace(" ", "_")
    tnorm = tnorm.replace(".", "_").replace("-", "_")
    while "__" in tnorm:
        tnorm = tnorm.replace("__", "_")
    match = df[norm == tnorm]
    if len(match):
        return match[column].iloc[0]
    # Last-resort substring match on first 2 tokens (Genus_species)
    toks = target.split("_")
    if len(toks) >= 2:
        head = (toks[0] + "_" + toks[1]).lower()
        cand = df[norm.str.startswith(head)]
        if len(cand):
            return cand[column].iloc[0]
    return None


def _panel_a_volcano(ax, all_df: pd.DataFrame):
    df = all_df.copy()
    df["nlogq"] = -np.log10(df["qval"].clip(lower=1e-30))

    q_cutoff = 0.05
    sig = df["qval"] <= q_cutoff
    case_dep = sig & (df["coef"] < 0)
    case_enr = sig & (df["coef"] > 0)
    ns = ~sig

    ax.scatter(df.loc[ns, "coef"], df.loc[ns, "nlogq"],
               s=8, color="#cccccc", edgecolor="none", alpha=0.65,
               label=f"ns (q > 0.05, n={int(ns.sum())})", zorder=1)
    ax.scatter(df.loc[case_enr, "coef"], df.loc[case_enr, "nlogq"],
               s=14, color="#E5826E", edgecolor="black", linewidth=0.25,
               label=f"case-enriched (q ≤ 0.05, n={int(case_enr.sum())})",
               zorder=2)
    ax.scatter(df.loc[case_dep, "coef"], df.loc[case_dep, "nlogq"],
               s=14, color="#1f3a6b", edgecolor="black", linewidth=0.25,
               label=f"case-depleted (q ≤ 0.05, n={int(case_dep.sum())})",
               zorder=2)

    ax.axhline(-np.log10(q_cutoff), ls="--", color="#444", linewidth=0.6)
    xlim = ax.get_xlim()
    ax.text(xlim[1], -np.log10(q_cutoff) + 0.1,
            "BH q = 0.05", fontsize=6.5, ha="right", color="#444")
    ax.axvline(0, ls=":", color="#999", linewidth=0.5)

    # ---- Annotate the 18 nucleus species (filled markers) ----
    nucleus_ids = []
    nucleus_rows = []
    for tgt in NUCLEUS:
        fid = _find_feature(df, tgt, "feature")
        if fid is None:
            print(f"  [warn] nucleus species not found in maaslin table: {tgt}")
            continue
        row = df[df["feature"] == fid].iloc[0]
        nucleus_ids.append(fid)
        nucleus_rows.append(row)

    label_texts = []
    if nucleus_rows:
        nx = [r["coef"] for r in nucleus_rows]
        ny = [r["nlogq"] for r in nucleus_rows]
        ax.scatter(nx, ny, s=42, facecolor="#fdbb2d", edgecolor="black",
                   linewidth=0.5, zorder=4,
                   label=f"18-species nucleus (annotated)")
        for r in nucleus_rows:
            label_texts.append(
                ax.text(r["coef"], r["nlogq"], italic_species(r["feature"]),
                        fontsize=6, color="#222", zorder=5, ha="center")
            )

    # ---- Annotate the 2 HACK overlap species (distinct colour) ----
    hack_rows = []
    for tgt in HACK_2:
        fid = _find_feature(df, tgt, "feature")
        if fid is None:
            print(f"  [warn] HACK species not in maaslin table: {tgt}")
            continue
        row = df[df["feature"] == fid].iloc[0]
        hack_rows.append(row)

    if hack_rows:
        hx = [r["coef"] for r in hack_rows]
        hy = [r["nlogq"] for r in hack_rows]
        ax.scatter(hx, hy, s=42, marker="D",
                   facecolor="#16a085", edgecolor="black", linewidth=0.5,
                   zorder=4,
                   label=f"butyrate positive control (n={len(hack_rows)})")
        for r in hack_rows:
            label_texts.append(
                ax.text(r["coef"], r["nlogq"], italic_species(r["feature"]),
                        fontsize=6, color="#0e6b56", zorder=5, ha="center")
            )

    ax.set_xlabel(
        "MaAsLin2 disease coefficient (CLR; negative = case-depleted)")
    ax.set_ylabel(r"$-\log_{10}$(BH q)")
    # Legend OUTSIDE the panel below (horizontal, 5 columns) so it never
    # collides with species annotations or volcano points.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=3, fontsize=6, handlelength=1.2,
              borderpad=0.3, columnspacing=1.2, labelspacing=0.3,
              frameon=False)

    # Resolve overlaps for the 14 highlighted-species labels (12 nucleus + 2 HACK)
    if label_texts:
        try:
            from adjustText import adjust_text
            adjust_text(
                label_texts, ax=ax,
                arrowprops=dict(arrowstyle="-", color="#777",
                                lw=0.3, shrinkA=2, shrinkB=2),
                force_text=(1.2, 1.6),
                force_points=(0.6, 0.9),
            )
        except Exception as exc:  # pragma: no cover
            print(f"  [warn] adjust_text failed: {exc}")


def _panel_b_forest(ax, core_df: pd.DataFrame):
    """One-sided ranked depletion lollipop of the top 20 depleted species.

    Every one of the top-20 species is case-depleted (coef < 0), so the
    x-axis spans only the populated depletion range (min CI to just past 0).
    There is no enriched half. Dot size is proportional to overall prevalence;
    species are ordered by effect (most depleted at the bottom).
    """
    df = core_df.sort_values("q", ascending=True).head(20).copy()
    df["lo"] = df["coef"] - 1.96 * df["stderr"]
    df["hi"] = df["coef"] + 1.96 * df["stderr"]
    # Order by effect: most depleted (most negative coef) at the bottom,
    # least depleted at the top.
    df = df.sort_values("coef", ascending=True).reset_index(drop=True)

    y = np.arange(len(df))

    # Size proportional to prevalence_overall (clipped for legibility)
    prev = df["prevalence_overall"].clip(0.02, 1.0).values
    sizes = 18 + prev * 110  # 18..128 pt^2 across [0..1] prevalence

    # Lollipop stems from the dashed zero reference to each effect estimate,
    # plus the 95% CI whisker.
    ax.hlines(y, df["coef"], 0.0,
              colors="#9bb0d0", linewidth=0.8, zorder=1)
    ax.hlines(y, df["lo"], df["hi"],
              colors="#1f3a6b", linewidth=1.0, zorder=2)
    ax.scatter(df["coef"], y, s=sizes, color="#1f3a6b",
               edgecolor="black", linewidth=0.4, zorder=3)

    ax.axvline(0, color="#888", linestyle="--", linewidth=0.6, zorder=1)

    ax.set_yticks(y)
    ax.set_yticklabels([italic_species(s) for s in df["species"]])
    ax.set_xlabel("MaAsLin2 disease coefficient (CLR, 95% CI)")
    ax.set_ylim(-0.9, len(df) - 0.3)

    # ONE-SIDED depletion axis: span only the populated (negative) range
    # plus a small margin past zero. No empty case-enriched expanse.
    xlo = float(min(df["lo"])) - 0.10
    xhi = 0.10
    ax.set_xlim(xlo, xhi)

    # Lightly shade the depletion region and label it once (no enriched arrow).
    ax.axvspan(xlo, 0.0, color="#1f3a6b", alpha=0.04, zorder=0)
    ax.text(xlo + 0.05, -0.7, "case-depleted",
            ha="left", va="center", fontsize=6.5, color="#1f3a6b")

    # Size legend (prevalence) — upper-left, in the depleted region where the
    # top rows' whiskers sit nearer zero (clear of the longest bottom whiskers
    # and of the species labels on the right).
    leg_prevs = [0.10, 0.40, 0.80]
    handles = [
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor="#1f3a6b", markeredgecolor="black",
               markeredgewidth=0.4,
               markersize=np.sqrt(18 + p * 110),
               label=f"{int(p * 100)}%")
        for p in leg_prevs
    ]
    ax.legend(handles=handles, loc="upper left",
              title="prevalence", title_fontsize=6.5,
              fontsize=6, handlelength=1.0, labelspacing=0.6,
              borderpad=0.4,
              framealpha=0.9, edgecolor="#bbb")


def main():
    set_style()

    all_df = pd.read_csv(
        STAGE_V10 / "discovery_maaslin" / "all_results.tsv", sep="\t")
    all_df = all_df[all_df["value"] == "Case"].copy()

    core_df = pd.read_csv(STAGE_V10 / "discovery_core.tsv", sep="\t")

    fig_w = PANEL_WIDTH_FULL * 1.20                # ~216 mm (wider than 180 mm)
    fig_h = 130 / 25.4                             # ~130 mm

    fig = plt.figure(figsize=(fig_w, fig_h))
    # Panel A (volcano) wider than Panel B (forest); larger wspace so the
    # forest's species labels do not collide with the volcano's annotations.
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.30, 1.0],
        wspace=0.85,
        left=0.04, right=0.985, top=0.94, bottom=0.20,
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])

    _panel_a_volcano(axA, all_df)
    _panel_b_forest(axB, core_df)

    panel_label(axA, "a", x=-0.10, y=1.02)
    panel_label(axB, "b", x=-0.36, y=1.02)

    save(fig, MAIN_DIR / "main_fig2_discovery_core")
    print("Main Fig 2 written to", MAIN_DIR / "main_fig2_discovery_core")


if __name__ == "__main__":
    main()
