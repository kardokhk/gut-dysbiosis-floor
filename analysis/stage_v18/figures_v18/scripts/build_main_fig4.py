"""v17 Main Fig 4 — Cross-cohort microbe–metabolite signature (bubble-grid redesign).

REDESIGN (v17): the tangled bipartite S-curve diagram is replaced by a clean
**bubble-grid (dot-plot matrix)**:
  * rows    = the microbe species (italic), grouped by their target metabolite class;
  * columns = the metabolites, grouped by chemistry class, with a slim coloured
              class-annotation strip above the columns
              (Polyamines / Choline / Amino acid + creatine / Dicarboxylic acid);
  * each replicated edge = a dot at (microbe row, metabolite col):
        size   ∝ |DL z|,
        colour = sign of DL z on a diverging blue↔red scale (so the single
                 negative edge reads clearly),
        the replication count (n cohorts ≥ 2) annotated as a small numeral;
  * blank where no replicated edge; light gridlines, no crossing lines.

Single panel (Panel A only). The HMDB super-class / KEGG enrichment dot-plot
companion lives in Supp Fig S7 — kept out of this main figure per the caption.

Every value traces, unchanged, to:
  analysis/stage_v10/cross_cohort_edge_meta.tsv

Outputs:
  analysis/stage_v18/figures_v18/main/main_fig4_microbe_metabolite.{pdf,png}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

from _v11_common import (
    set_style,
    save,
    italic_species,
    PANEL_WIDTH_FULL,
    STAGE_V10,
)

# v17 override: repoint output dir to stage_v18/figures_v18/main.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v18_common import MAIN_DIR  # noqa: E402

EDGE_TSV = STAGE_V10 / "cross_cohort_edge_meta.tsv"
OUT_STEM = MAIN_DIR / "main_fig4_microbe_metabolite"

# ----------------------------------------------------------------------
# Metabolite chemistry-class grouping (locked to spine)
# ----------------------------------------------------------------------
METAB_GROUP = {
    # Polyamines / biogenic amines
    "Putrescine": "Polyamines",
    "N-Acetylputrescine": "Polyamines",
    "1-Methylhistamine": "Polyamines",
    # Choline-related
    "Choline": "Choline",
    # Amino acids / creatine / related
    "L-Lysine": "Amino acid + creatine",
    "Creatine": "Amino acid + creatine",
    "3-Aminoisobutanoic acid": "Amino acid + creatine",
    # Dicarboxylic acids (negative-sign edge)
    "Dodecanedioic acid": "Dicarboxylic acid",
}

GROUP_ORDER = [
    "Polyamines",
    "Choline",
    "Amino acid + creatine",
    "Dicarboxylic acid",
]

# Soft class-strip colours (colour-blind-safe, low saturation).
GROUP_COLOR = {
    "Polyamines":            "#E8923A",   # orange
    "Choline":               "#8E6FBE",   # purple
    "Amino acid + creatine": "#4C9BD1",   # blue
    "Dicarboxylic acid":     "#5CA86B",   # green
}

# Within-class metabolite column order (left → right inside each class block).
METAB_ORDER_IN_GROUP = {
    "Polyamines": ["Putrescine", "N-Acetylputrescine", "1-Methylhistamine"],
    "Choline": ["Choline"],
    "Amino acid + creatine": ["L-Lysine", "Creatine", "3-Aminoisobutanoic acid"],
    "Dicarboxylic acid": ["Dodecanedioic acid"],
}

# Short, tidy metabolite display labels for the column ticks.
METAB_LABEL = {
    "Putrescine": "Putrescine",
    "N-Acetylputrescine": "N-Acetylputrescine",
    "1-Methylhistamine": "1-Methylhistamine",
    "Choline": "Choline",
    "L-Lysine": "L-Lysine",
    "Creatine": "Creatine",
    "3-Aminoisobutanoic acid": "3-Aminoisobutyrate",
    "Dodecanedioic acid": "Dodecanedioic acid",
}

# Diverging blue↔red sign scale (one negative edge must read clearly).
DIVERGING = mcolors.LinearSegmentedColormap.from_list(
    "signz", ["#2166AC", "#D1E5F0", "#F7F7F7", "#FDDBC7", "#B2182B"]
)


def main():
    set_style()

    edges = pd.read_csv(EDGE_TSV, sep="\t")
    edges = edges.dropna(
        subset=["species_leaf", "CanonicalName", "dl_z", "n_cohorts"]
    ).copy()
    edges["dl_z"] = edges["dl_z"].astype(float)
    edges["n_cohorts"] = edges["n_cohorts"].astype(int)
    edges["group"] = edges["CanonicalName"].map(METAB_GROUP).fillna("Other")

    # -- echo every preserved number to stdout (audit trail) --
    print(f"Replicated edges read: {len(edges)}")
    for _, r in edges.sort_values("dl_z", ascending=False).iterrows():
        print(
            f"  {r['species_leaf']:>28s}  x  {r['CanonicalName']:<22s}"
            f"  DL z = {r['dl_z']:+.3f}  sign = {'+' if r['dl_z'] > 0 else '-'}"
            f"  n_cohorts = {r['n_cohorts']}  [{r['group']}]"
        )
    z_abs_max = float(edges["dl_z"].abs().max())
    print(f"  |DL z| range: {edges['dl_z'].abs().min():.3f} – {z_abs_max:.3f}")

    # ------------------------------------------------------------------
    # Column order: metabolites, grouped by chemistry class.
    # ------------------------------------------------------------------
    metab_cols = []          # ordered list of metabolite names (columns)
    col_group = []           # parallel list of class per column
    present = set(edges["CanonicalName"])
    for g in GROUP_ORDER:
        for m in METAB_ORDER_IN_GROUP[g]:
            if m in present:
                metab_cols.append(m)
                col_group.append(g)
    col_idx = {m: i for i, m in enumerate(metab_cols)}
    n_cols = len(metab_cols)

    # ------------------------------------------------------------------
    # Row order: microbes, grouped by their (primary) target metabolite class,
    # then by descending |DL z| within the class block. Each species here has a
    # single edge, so the grouping is unambiguous.
    # ------------------------------------------------------------------
    sp_primary = {}
    sp_absz = {}
    for sp, sub in edges.groupby("species_leaf"):
        top = sub.iloc[sub["dl_z"].abs().argmax()]
        sp_primary[sp] = top["group"]
        sp_absz[sp] = abs(float(top["dl_z"]))
    species_rows = sorted(
        sp_primary,
        key=lambda s: (GROUP_ORDER.index(sp_primary[s]), -sp_absz[s], s),
    )
    row_idx = {s: i for i, s in enumerate(species_rows)}
    n_rows = len(species_rows)

    # ------------------------------------------------------------------
    # Figure / axes geometry.
    # ------------------------------------------------------------------
    fig_w = PANEL_WIDTH_FULL * 0.78           # ~5.5"
    fig_h = 118 / 25.4                         # ~4.65"
    fig = plt.figure(figsize=(fig_w, fig_h))
    # Generous left margin for long italic species names; top margin for the
    # class strip + column labels; right margin for the legends.
    ax = fig.add_axes([0.335, 0.115, 0.475, 0.66])

    # Grid coordinates: column x = 0..n_cols-1, row y = 0..n_rows-1 (top row at
    # the largest y so the most significant species sits at the top).
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.invert_yaxis()  # row 0 (top of sort) drawn at top

    # ---- Light gridlines (no crossing edge lines anywhere) ----
    for xi in range(n_cols):
        ax.axvline(xi, color="#E6E6E6", lw=0.5, zorder=0)
    for yi in range(n_rows):
        ax.axhline(yi, color="#E6E6E6", lw=0.5, zorder=0)

    # ---- Faint class-block shading spanning full row height per column group --
    # group consecutive columns sharing a class
    g_start = 0
    blocks = []
    for i in range(1, n_cols + 1):
        if i == n_cols or col_group[i] != col_group[g_start]:
            blocks.append((col_group[g_start], g_start, i - 1))
            g_start = i
    for g, c0, c1 in blocks:
        ax.add_patch(
            Rectangle(
                (c0 - 0.5, -0.5), (c1 - c0 + 1), n_rows,
                facecolor=GROUP_COLOR[g], alpha=0.06, lw=0, zorder=0,
            )
        )

    # ------------------------------------------------------------------
    # Bubbles: one dot per replicated edge.
    #   size   ∝ |DL z|   (area scaling)
    #   colour = sign of DL z on the diverging scale, saturating at ±z_abs_max
    #   numeral= n_cohorts
    # ------------------------------------------------------------------
    s_min, s_max = 70.0, 620.0
    a_min = edges["dl_z"].abs().min()

    def bub_size(absz):
        # area ∝ |z|, floored so the smallest still reads
        frac = (absz - a_min) / (z_abs_max - a_min) if z_abs_max > a_min else 1.0
        return s_min + (s_max - s_min) * frac

    # symmetric diverging norm centred at 0
    norm = mcolors.TwoSlopeNorm(vmin=-z_abs_max, vcenter=0.0, vmax=z_abs_max)

    for _, r in edges.iterrows():
        x = col_idx[r["CanonicalName"]]
        y = row_idx[r["species_leaf"]]
        z = float(r["dl_z"])
        size = bub_size(abs(z))
        col = DIVERGING(norm(z))
        ax.scatter(
            [x], [y], s=size, color=col,
            edgecolor="#333333", linewidth=0.7, zorder=4,
        )
        # replication count numeral inside the bubble (n ≥ 2)
        # white on the saturated red bubbles, dark elsewhere
        lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
        txt_col = "white" if lum < 0.55 else "#222222"
        ax.text(
            x, y, str(int(r["n_cohorts"])),
            ha="center", va="center", fontsize=6.0,
            color=txt_col, fontweight="bold", zorder=5,
        )

    # ------------------------------------------------------------------
    # Axis ticks / labels.
    # ------------------------------------------------------------------
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(
        [METAB_LABEL.get(m, m) for m in metab_cols],
        fontsize=6.1, rotation=35, ha="right", rotation_mode="anchor",
    )
    ax.tick_params(axis="x", length=0, pad=4)
    ax.xaxis.set_ticks_position("bottom")

    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(
        [italic_species(s) for s in species_rows], fontsize=7.0,
    )
    ax.tick_params(axis="y", length=0, pad=3)

    for spine in ax.spines.values():
        spine.set_visible(False)

    # ------------------------------------------------------------------
    # Coloured class-annotation strip ABOVE the columns.
    # ------------------------------------------------------------------
    strip_h = 0.55                       # in data (row) units, above the top row
    y_top = -0.5                          # top edge of the grid (after invert)
    # For single-column class blocks the strip is too narrow for a horizontal
    # label, so write those vertically; multi-column blocks stay horizontal.
    STRIP_LABEL = {
        "Polyamines": "Polyamines",
        "Choline": "Choline",
        "Amino acid + creatine": "Amino acid\n+ creatine",
        "Dicarboxylic acid": "Dicarboxylic\nacid",
    }
    for g, c0, c1 in blocks:
        ax.add_patch(
            Rectangle(
                (c0 - 0.5, y_top - strip_h), (c1 - c0 + 1), strip_h,
                facecolor=GROUP_COLOR[g], edgecolor="white", linewidth=0.8,
                clip_on=False, zorder=3,
            )
        )
        width_cols = c1 - c0 + 1
        if width_cols == 1:
            ax.text(
                (c0 + c1) / 2.0, y_top - strip_h - 0.05, STRIP_LABEL[g],
                ha="center", va="bottom", fontsize=6.0, color=GROUP_COLOR[g],
                fontweight="bold", clip_on=False, zorder=4, linespacing=0.9,
            )
        else:
            # Long multi-column labels (e.g. "Amino acid + creatine") must fit
            # WITHIN their coloured block; shrink the font when the label is long
            # relative to the block width so it never overruns the block edge.
            fs = 6.6 if len(g) <= len("Polyamines") else 5.6
            ax.text(
                (c0 + c1) / 2.0, y_top - strip_h / 2.0, g,
                ha="center", va="center", fontsize=fs, color="white",
                fontweight="bold", clip_on=False, zorder=4,
            )

    # Axis-group titles.
    ax.text(
        -0.012, 1.10, "Microbe (species)",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.8, fontweight="bold",
    )
    ax.text(
        0.5, 1.155, "Metabolite chemistry class",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=7.8, fontweight="bold", clip_on=False,
    )

    # ------------------------------------------------------------------
    # Legends (compact, right of the grid).
    #   1) |DL z| size key
    #   2) sign colourbar
    #   3) note on the n-cohort numeral
    # ------------------------------------------------------------------
    leg_x = 0.835                         # figure-fraction x for legend column

    # --- size key ---
    z_keys = [2.5, 5.0, 8.0]
    z_keys = [z for z in z_keys if z <= z_abs_max + 0.3]
    if z_abs_max not in z_keys:
        z_keys = sorted(set(z_keys + [round(z_abs_max, 1)]))
    size_handles = [
        Line2D(
            [], [], marker="o", linestyle="none",
            markersize=np.sqrt(bub_size(z)) / 1.55,
            markerfacecolor="#BBBBBB", markeredgecolor="#333333",
            markeredgewidth=0.7, label=f"{z:.1f}",
        )
        for z in z_keys
    ]
    leg1 = fig.legend(
        handles=size_handles, title="|DL z|",
        loc="upper left", bbox_to_anchor=(leg_x, 0.87),
        frameon=False, fontsize=6.4, title_fontsize=7.0,
        labelspacing=1.7, borderpad=0.3, handletextpad=0.8,
    )
    leg1.get_title().set_fontweight("bold")
    fig.add_artist(leg1)

    # --- sign colourbar ---
    cax = fig.add_axes([leg_x + 0.005, 0.235, 0.020, 0.28])
    sm = ScalarMappable(norm=norm, cmap=DIVERGING)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("DL z (sign)", fontsize=7.0, fontweight="bold")
    cb.ax.tick_params(labelsize=6.2, length=2)
    cb.outline.set_linewidth(0.5)
    cax.text(
        0.5, 1.04, "case-enriched", transform=cax.transAxes,
        ha="center", va="bottom", fontsize=5.8, color="#B2182B",
    )
    cax.text(
        0.5, -0.05, "case-depleted", transform=cax.transAxes,
        ha="center", va="top", fontsize=5.8, color="#2166AC",
    )

    # --- numeral note ---
    fig.text(
        leg_x, 0.14,
        "numeral = no. of\ncohorts replicated\n(all 10 edges: n = 2)",
        ha="left", va="top", fontsize=6.0, color="#555555", linespacing=1.25,
    )

    save(fig, OUT_STEM)
    print(f"Saved: {OUT_STEM}.png / .pdf")
    print(f"Grid: {n_rows} species rows x {n_cols} metabolite columns")


if __name__ == "__main__":
    main()
