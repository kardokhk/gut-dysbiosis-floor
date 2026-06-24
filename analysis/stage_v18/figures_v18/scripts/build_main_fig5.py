"""Main Fig 5 (v14) — Encoded metabolic capacity (division of labour).

Presence/absence heatmap of curated KEGG-Orthology genes across the
genome-mapped 18-species nucleus + edge translocators + positive control,
grouped by ecological role (rows) and pathway block (columns).

v14 update: nucleus expanded to 18 species (11 genome-mapped here); FIVE of the
nucleus species now encode the complete 6/6 butyrate backbone
(A. rectalis, A. hadrus, C. eutactus, R. intestinalis, R. inulinivorans proxy),
with F. prausnitzii (5/6) as the butyrate positive control.

Source: stage_v14/functional_ko/species_KO_matrix.tsv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v14_common import (set_style, save, panel_label, PANEL_WIDTH_FULL,  # noqa: E402
                         STAGE_V14, MAIN_DIR)

C_PRESENT = "#0072B2"
C_ABSENT = "#F0F0F0"
EDGE = "#FFFFFF"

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
    "NUCLEUS": "Depleted nucleus",
    "EDGE": "Edge translocator /\npositive control",
}


def short_name(species: str) -> str:
    base = species.split("(")[0].strip()
    parts = base.split()
    if len(parts) >= 2:
        return f"{parts[0][0]}. {parts[1]}"
    return base


def main():
    set_style()
    df = pd.read_csv(STAGE_V14 / "functional_ko" / "species_KO_matrix.tsv", sep="\t")

    # Keep only nucleus + edge/control rows (drop v13 dropped NON-NUCLEUS species).
    df = df[df["group"].isin(["NUCLEUS", "B", "CTRL"])].copy()
    # Collapse edge (B) + positive control (CTRL) into one display group "EDGE".
    df["rgroup"] = np.where(df["group"] == "NUCLEUS", "NUCLEUS", "EDGE")

    # Backbone binary: complete-or-near-complete (>=5/6) encoded path.
    bb = df["butyrate_backbone_n/6"].str.split("/").str[0].astype(int)
    df["__backbone__"] = (bb >= 5).astype(int)
    df["_bb_n"] = bb

    # Order: nucleus first (butyrate producers grouped to the top by backbone),
    # then edge/control. Within nucleus, sort by backbone completeness desc.
    df["_rorder"] = df["rgroup"].map({"NUCLEUS": 0, "EDGE": 1})
    df = df.sort_values(["_rorder", "_bb_n", "species"],
                        ascending=[True, False, True]).reset_index(drop=True)

    # Build column ordering with inter-block gaps.
    col_keys, col_labels, block_spans = [], [], []
    c = 0
    for title, cols in COL_BLOCKS:
        s = c
        for key, lab in cols:
            col_keys.append(key)
            col_labels.append(lab)
            c += 1
        block_spans.append((title, s, c))

    M = df[col_keys].astype(int).values
    n_rows, n_cols = M.shape

    GAP = 1.15
    xpos, x, block_x = [], 0.0, []
    for title, s, e in block_spans:
        x_left = x
        for _ in range(s, e):
            xpos.append(x)
            x += 1.0
        block_x.append((title, x_left, x))
        x += GAP
    total_w = x - GAP

    groups = df["rgroup"].values
    row_block_spans = []
    g0, start = groups[0], 0
    for i in range(1, n_rows + 1):
        if i == n_rows or groups[i] != g0:
            row_block_spans.append((g0, start, i))
            if i < n_rows:
                g0, start = groups[i], i

    is_control = df["provenance"].str.contains("positive control", case=False,
                                               na=False).values

    fig_w = PANEL_WIDTH_FULL
    fig_h = 135 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    # Wider left margin so the rotated row-group bracket labels sit clear, to the
    # LEFT of the (long) italic species y-tick names without overlapping them.
    ax = fig.add_axes([0.50, 0.10, 0.48, 0.74])

    for i in range(n_rows):
        for j in range(n_cols):
            present = M[i, j] == 1
            ax.add_patch(plt.Rectangle(
                (xpos[j], n_rows - 1 - i), 1, 1,
                facecolor=C_PRESENT if present else C_ABSENT,
                edgecolor=EDGE, linewidth=1.0))

    ax.set_xlim(-0.05, total_w + 0.05)
    ax.set_ylim(0, n_rows)
    ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)

    ax.set_xticks([xp + 0.5 for xp in xpos])
    ax.set_xticklabels(col_labels, fontsize=6.2, fontstyle="italic")
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    for t in ax.get_xticklabels():
        t.set_va("bottom")
    # The two-line "backbone\n(6-gene)" gene label is wider than one column and
    # would graze the neighbouring "hbd" tick; shrink that single tick to fit.
    for t, lab in zip(ax.get_xticklabels(), col_labels):
        if "backbone" in lab:
            t.set_fontsize(5.2)

    ax.set_yticks(np.arange(n_rows) + 0.5)
    yt = []
    for i in range(n_rows):
        idx = n_rows - 1 - i
        nm = short_name(df["species"].values[idx])
        if is_control[idx]:
            nm = nm + "  *"
        yt.append(nm)
    ax.set_yticklabels(yt, fontsize=7)
    for tl in ax.get_yticklabels():
        tl.set_fontstyle("italic")

    y_top = n_rows + 1.10
    for title, xl, xr in block_x:
        ax.plot([xl + 0.05, xr - 0.05], [y_top, y_top], color="#333",
                lw=1.0, clip_on=False)
        ax.text((xl + xr) / 2.0, y_top + 0.22, title, ha="center", va="bottom",
                fontsize=7.5, fontweight="bold", clip_on=False, linespacing=0.95)

    # Place the bracket + rotated group label well to the LEFT of the longest
    # species y-tick name (which reaches to ~data-x -2.6) so they never overlap.
    x_brk = -5.6
    for g, s, e in row_block_spans:
        y0 = n_rows - e + 0.08
        y1 = n_rows - s - 0.08
        ax.plot([x_brk, x_brk], [y0, y1], color="#333", lw=1.0, clip_on=False)
        lab = ROW_GROUPS.get(g, g)
        ax.text(x_brk - 0.55, (y0 + y1) / 2.0, lab, ha="center", va="center",
                rotation=90, fontsize=7.5, fontweight="bold",
                clip_on=False, linespacing=0.95)
        if s > 0:
            ax.plot([-0.05, total_w + 0.05], [n_rows - s, n_rows - s],
                    color="#888", lw=0.8, clip_on=False)

    handles = [
        Patch(facecolor=C_PRESENT, edgecolor="#CCC", linewidth=0.4, label="KO present"),
        Patch(facecolor=C_ABSENT, edgecolor="#CCC", linewidth=0.4, label="KO absent"),
    ]
    ax.legend(handles=handles, loc="lower left",
              bbox_to_anchor=(-0.40, -0.11),
              fontsize=6.8, frameon=False, handlelength=1.2,
              handleheight=1.2, ncol=1, columnspacing=1.0)
    ax.text(-0.40, -0.185, "*  butyrate positive control",
            transform=ax.transAxes, fontsize=6.5, va="top", ha="left",
            fontstyle="italic")

    n_nuc_buty = int(((df["rgroup"] == "NUCLEUS") & (df["__backbone__"] == 1)).sum())
    print(f"  nucleus rows={int((df['rgroup']=='NUCLEUS').sum())}, "
          f"edge/ctrl rows={int((df['rgroup']=='EDGE').sum())}, "
          f"nucleus butyrate(>=5/6)={n_nuc_buty}")

    out = MAIN_DIR / "main_fig5_encoded_metabolic_capacity"
    save(fig, out)
    print(f"Main Fig 5 -> {out}.pdf/.png")


if __name__ == "__main__":
    main()
