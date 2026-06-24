"""Main Fig 5 (v13) — Encoded metabolic capacity (division of labour).

Presence/absence heatmap of curated KEGG-Orthology genes across the 15
genome-mapped species, grouped by ecological role (rows) and pathway block
(columns). Makes the division of labour visually obvious:
  - Butyrate backbone (bcd/hbd/6-gene path): only A. rectalis + butyrate
    positive controls (F. prausnitzii, R. inulinivorans proxy).
  - Polyamine core (speB/speE): near-ubiquitous in the nucleus + controls.
  - Polyamine decarboxylase arm (speC/speD): the edge translocators
    (Allisonella, S. mitis, Veillonella).
  - Choline-TMA (cutC/cutD): the Blautia clade + F. fissicatena + M. faecis.

Source:
  analysis/stage_v13/functional_ko/species_KO_matrix.tsv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

V11_SCRIPTS = Path(
    "/home/kardokhk/work/Omics/analysis/analysis/stage_v10/figures_v11/scripts"
)
sys.path.insert(0, str(V11_SCRIPTS))
from _v11_common import set_style, save, panel_label, PANEL_WIDTH_FULL, italic_species  # noqa: E402

STAGE_V13 = Path("/home/kardokhk/work/Omics/analysis/analysis/stage_v13")
OUT_DIR = STAGE_V13 / "figures_v13" / "main"

# Wong present/absent
C_PRESENT = "#0072B2"   # blue
C_ABSENT = "#F0F0F0"    # near-white
EDGE = "#FFFFFF"

# Column blocks: (block_title, [(KO column, display label), ...])
COL_BLOCKS = [
    ("Butyrate", [
        ("K00248", "bcd"),
        ("K00074", "hbd"),
        ("__backbone__", "backbone\n(6-gene)"),
    ]),
    ("Polyamine\ncore", [
        ("K01480", "speB"),
        ("K00797", "speE"),
    ]),
    ("Polyamine\ndecarbox.", [
        ("K01581", "speC"),
        ("K01611", "speD"),
    ]),
    ("Choline\n-TMA", [
        ("K20038", "cutC"),
        ("K20037", "cutD"),
    ]),
]

ROW_GROUPS = {
    "A": "Depleted nucleus",
    "B": "Edge translocator /\npositive control",
}


def short_name(species: str) -> str:
    """Genus-initial + species, dropping parenthetical proxy notes."""
    base = species.split("(")[0].strip()
    parts = base.split()
    if len(parts) >= 2:
        return f"{parts[0][0]}. {parts[1]}"
    return base


def main():
    set_style()
    df = pd.read_csv(STAGE_V13 / "functional_ko" / "species_KO_matrix.tsv", sep="\t")

    # Backbone: derive a binary "complete-or-near-complete" flag from the
    # "butyrate_backbone_n/6" fraction (>=5/6 considered an encoded backbone).
    bb = df["butyrate_backbone_n/6"].str.split("/").str[0].astype(int)
    df["__backbone__"] = (bb >= 5).astype(int)

    # Order rows: group A first, then B; keep controls flagged.
    df = df.sort_values(["group", "species"]).reset_index(drop=True)

    # Build presence matrix in column-block order
    col_keys = []
    col_labels = []
    block_spans = []  # (title, start, end)
    c = 0
    for title, cols in COL_BLOCKS:
        start = c
        for key, lab in cols:
            col_keys.append(key)
            col_labels.append(lab)
            c += 1
        block_spans.append((title, start, c))

    M = df[col_keys].astype(int).values  # rows x cols
    n_rows, n_cols = M.shape

    # x position of each column's left edge, with a gap between blocks
    GAP = 0.6
    xpos = []
    x = 0.0
    block_x = []  # (title, x_left, x_right)
    bi = 0
    for title, s, e in block_spans:
        x_left = x
        for j in range(s, e):
            xpos.append(x)
            x += 1.0
        block_x.append((title, x_left, x))
        x += GAP
        bi += 1
    total_w = x - GAP

    # Row-group spans
    groups = df["group"].values
    row_block_spans = []
    g0 = groups[0]
    start = 0
    for i in range(1, n_rows + 1):
        if i == n_rows or groups[i] != g0:
            row_block_spans.append((g0, start, i))
            if i < n_rows:
                g0 = groups[i]
                start = i

    # Identify positive controls for an asterisk marker
    is_control = df["provenance"].str.contains("positive control", case=False, na=False).values

    # ---- Canvas ----
    fig_w = PANEL_WIDTH_FULL
    fig_h = 115 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0.30, 0.10, 0.62, 0.74])

    # Draw cells
    for i in range(n_rows):
        for j in range(n_cols):
            present = M[i, j] == 1
            ax.add_patch(plt.Rectangle(
                (xpos[j], n_rows - 1 - i), 1, 1,
                facecolor=C_PRESENT if present else C_ABSENT,
                edgecolor=EDGE, linewidth=1.0,
            ))

    ax.set_xlim(-0.05, total_w + 0.05)
    ax.set_ylim(0, n_rows)
    ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)

    # Column tick labels (gene names) at top
    ax.set_xticks([xp + 0.5 for xp in xpos])
    ax.set_xticklabels(col_labels, fontsize=6.8, fontstyle="italic")
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    for t in ax.get_xticklabels():
        t.set_va("bottom")

    # Row tick labels (species, italic) — top row is index 0
    ax.set_yticks(np.arange(n_rows) + 0.5)
    yt = []
    for i in range(n_rows):
        nm = short_name(df["species"].values[n_rows - 1 - i])
        if is_control[n_rows - 1 - i]:
            nm = nm + "  *"
        yt.append(nm)
    ax.set_yticklabels(yt, fontsize=7)
    for tl, i in zip(ax.get_yticklabels(), range(n_rows)):
        tl.set_fontstyle("italic")

    # ---- Column-block brackets (above gene labels) ----
    y_top = n_rows + 1.10
    for title, xl, xr in block_x:
        ax.plot([xl + 0.05, xr - 0.05], [y_top, y_top], color="#333",
                lw=1.0, clip_on=False)
        ax.text((xl + xr) / 2.0, y_top + 0.22, title, ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", clip_on=False, linespacing=0.95)

    # ---- Row-group brackets (left of species) ----
    x_brk = -0.55
    for g, s, e in row_block_spans:
        y0 = n_rows - e + 0.08
        y1 = n_rows - s - 0.08
        ax.plot([x_brk, x_brk], [y0, y1], color="#333", lw=1.0, clip_on=False)
        lab = ROW_GROUPS.get(g, g)
        ax.text(x_brk - 0.22, (y0 + y1) / 2.0, lab, ha="right", va="center",
                rotation=90, fontsize=7.5, fontweight="bold",
                clip_on=False, linespacing=0.95)
        # horizontal separator line between row groups
        if s > 0:
            ax.plot([-0.05, total_w + 0.05], [n_rows - s, n_rows - s],
                    color="#888", lw=0.8, clip_on=False)

    # ---- Legend ----
    handles = [
        Patch(facecolor=C_PRESENT, edgecolor="#CCC", linewidth=0.4, label="KO present"),
        Patch(facecolor=C_ABSENT, edgecolor="#CCC", linewidth=0.4, label="KO absent"),
    ]
    leg = ax.legend(handles=handles, loc="lower left",
                    bbox_to_anchor=(-0.46, -0.13),
                    fontsize=6.8, frameon=False, handlelength=1.2,
                    handleheight=1.2, ncol=1, columnspacing=1.0)
    ax.text(-0.46, -0.235, "*  butyrate positive control",
            transform=ax.transAxes, fontsize=6.5, va="top", ha="left",
            fontstyle="italic")

    out = OUT_DIR / "main_fig5_encoded_metabolic_capacity"
    save(fig, out)
    print(f"Main Fig 5 written to {out}.pdf / .png")


if __name__ == "__main__":
    main()
