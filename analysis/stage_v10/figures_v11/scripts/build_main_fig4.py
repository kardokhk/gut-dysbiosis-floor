"""v11 Main Fig 4 — Cross-cohort microbe–metabolite signature + enrichment dotplot.

Panel A: Bipartite diagram of the 10 cross-cohort replicated edges
(DL q <= 0.05 in >= 2 discovery cohorts), grouped by metabolite chemistry class
(polyamines / choline / amino acid + creatine / dicarboxylic acid).
Panel B: HMDB super-class / KEGG pathway enrichment dotplot for the depleted-core
metabolite partners, highlighting the CRC x "Organic acids and derivatives"
BH-significant hit (q = 0.024).

Every value traces to:
  analysis/stage_v10/cross_cohort_edge_meta.tsv
  analysis/stage_v10/enrichment_top_results.tsv

Outputs:
  analysis/stage_v10/figures_v11/main/main_fig4_microbe_metabolite.{pdf,png}
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath
import matplotlib.patches as mpatches

from _v11_common import (
    set_style,
    save,
    italic_species,
    panel_label,
    DISEASE_COLOR,
    PANEL_WIDTH_FULL,
    STAGE_V10,
    MAIN_DIR,
)

EDGE_TSV = STAGE_V10 / "cross_cohort_edge_meta.tsv"
ENRICH_TSV = STAGE_V10 / "enrichment_top_results.tsv"
OUT_STEM = MAIN_DIR / "main_fig4_microbe_metabolite"

# ----------------------------------------------------------------------
# Metabolite chemistry-class grouping (locked to v11 spine)
# ----------------------------------------------------------------------
METAB_GROUP = {
    # Polyamines / biogenic amines
    "Putrescine": "Polyamines",
    "N-Acetylputrescine": "Polyamines",
    "1-Methylhistamine": "Polyamines",
    # Choline-related
    "Choline": "Choline",
    # Amino acids / creatine / related
    "L-Lysine": "Amino acids / creatine",
    "Creatine": "Amino acids / creatine",
    "3-Aminoisobutanoic acid": "Amino acids / creatine",
    # Dicarboxylic acids (negative-sign edge)
    "Dodecanedioic acid": "Dicarboxylic acids",
}

GROUP_ORDER = [
    "Polyamines",
    "Choline",
    "Amino acids / creatine",
    "Dicarboxylic acids",
]

GROUP_BG = {
    "Polyamines":              "#FCE4D6",   # light orange
    "Choline":                 "#E2D5F0",   # light purple
    "Amino acids / creatine":  "#DDEBF7",   # light blue
    "Dicarboxylic acids":      "#E2EFDA",   # light green
}

# Three most significant edges to highlight (by dl_q)
HIGHLIGHT_EDGES = {
    ("Mediterraneibacter_faecis", "Putrescine"),
    ("Veillonella_atypica",       "N-Acetylputrescine"),
    ("Streptococcus_mitis",       "Choline"),
}


# ----------------------------------------------------------------------
# Panel A: bipartite microbe-metabolite cluster diagram
# ----------------------------------------------------------------------
def draw_panel_a(ax, edges: pd.DataFrame):
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # ---- Order metabolites by chemistry group, then alphabetically ----
    metabs = (
        edges[["CanonicalName"]]
        .drop_duplicates()
        .assign(group=lambda d: d["CanonicalName"].map(METAB_GROUP).fillna("Other"))
    )
    metabs["group_rank"] = metabs["group"].map(
        {g: i for i, g in enumerate(GROUP_ORDER)}
    )
    metabs = metabs.sort_values(["group_rank", "CanonicalName"]).reset_index(drop=True)

    # ---- Order species: cluster by their "primary" metabolite group ----
    species = edges["species_leaf"].drop_duplicates().tolist()
    sp_primary_group = {}
    for sp in species:
        sub = edges[edges["species_leaf"] == sp].copy()
        sub["q_rank"] = -np.log10(sub["dl_q"].clip(lower=1e-300))
        top = sub.sort_values("q_rank", ascending=False).iloc[0]
        sp_primary_group[sp] = METAB_GROUP.get(top["CanonicalName"], "Other")
    species = sorted(
        species,
        key=lambda s: (
            GROUP_ORDER.index(sp_primary_group[s])
            if sp_primary_group[s] in GROUP_ORDER else len(GROUP_ORDER),
            s,
        ),
    )

    # ---- Vertical layout ----
    # bot_y raised so the bipartite floor sits well above the bottom-row
    # legends (chemistry-class legend on the right, edge-sign + thickness
    # legend on the left).
    n_sp = len(species)
    n_mb = len(metabs)
    top_y, bot_y = 0.97, 0.30
    sp_y = {
        sp: top_y - (top_y - bot_y) * (i / max(n_sp - 1, 1))
        for i, sp in enumerate(species)
    }
    mb_y = {
        row["CanonicalName"]:
            top_y - (top_y - bot_y) * (i / max(n_mb - 1, 1))
        for i, row in metabs.iterrows()
    }

    x_sp = 0.30   # species column (right edge of label)
    x_mb = 0.69   # metabolite column (left edge of label)

    # ---- Background bands by metabolite group (no inline group labels — they
    # collide with metabolite text and with Panel B. Labels live in the legend below.)
    band_pad_y = 0.022
    band_x0, band_x1 = 0.68, 0.985
    for group in GROUP_ORDER:
        members = metabs[metabs["group"] == group]["CanonicalName"].tolist()
        if not members:
            continue
        ys = [mb_y[m] for m in members]
        y_lo, y_hi = min(ys) - band_pad_y, max(ys) + band_pad_y
        rect = FancyBboxPatch(
            (band_x0, y_lo),
            band_x1 - band_x0,
            y_hi - y_lo,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            linewidth=0,
            facecolor=GROUP_BG[group],
            alpha=0.55,
            zorder=0,
        )
        ax.add_patch(rect)

    # ---- Edges ----
    z_max = float(edges["dl_z"].abs().max())
    for _, row in edges.iterrows():
        sp = row["species_leaf"]
        mb = row["CanonicalName"]
        z = float(row["dl_z"])
        q = float(row["dl_q"])
        x0, y0 = x_sp + 0.005, sp_y[sp]
        x1, y1 = x_mb - 0.005, mb_y[mb]

        # Edge style
        color = "#D7301F" if z > 0 else "#2166AC"
        lw_base = 0.6 + 2.6 * (abs(z) / z_max)
        is_highlight = (sp, mb) in HIGHLIGHT_EDGES
        lw = lw_base * (1.7 if is_highlight else 1.0)
        alpha = 0.95 if is_highlight else 0.65

        # Cubic Bezier for a gentle S-curve
        ctrl_x0 = x0 + 0.35 * (x1 - x0)
        ctrl_x1 = x0 + 0.65 * (x1 - x0)
        verts = [(x0, y0), (ctrl_x0, y0), (ctrl_x1, y1), (x1, y1)]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
        path = MplPath(verts, codes)
        patch = mpatches.PathPatch(
            path, facecolor="none",
            edgecolor=color, lw=lw, alpha=alpha,
            zorder=2 if not is_highlight else 3,
        )
        ax.add_patch(patch)

        # No inline -log10(q) labels (these were causing visual clutter on the bezier paths).
        # Significance is conveyed by edge thickness; the legend explains line-width ∝ |DL z|.

    # ---- Species labels (left, with a small gap before the point) ----
    LABEL_PAD = 0.025  # x-distance between label and node marker
    for sp in species:
        ax.text(
            x_sp - LABEL_PAD, sp_y[sp],
            italic_species(sp),
            ha="right", va="center",
            fontsize=7, color="#222222",
            zorder=5,
        )
        ax.plot(
            [x_sp], [sp_y[sp]],
            marker="o", ms=3.2, color="#444444", zorder=6,
        )

    # ---- Metabolite labels (right, with a small gap after the point) ----
    for _, row in metabs.iterrows():
        mb = row["CanonicalName"]
        ax.text(
            x_mb + LABEL_PAD, mb_y[mb],
            mb,
            ha="left", va="center",
            fontsize=7, color="#222222",
            zorder=5,
        )
        ax.plot(
            [x_mb], [mb_y[mb]],
            marker="s", ms=3.2, color="#444444", zorder=6,
        )

    # ---- Column headers ----
    ax.text(x_sp - LABEL_PAD, 0.99, "Microbe (species)",
            ha="right", va="bottom", fontsize=7.5, fontweight="bold")
    ax.text(x_mb + LABEL_PAD, 0.99, "Metabolite",
            ha="left", va="bottom", fontsize=7.5, fontweight="bold")

    # ---- Edge sign / thickness legend (bottom-left, below species column) ----
    leg_x, leg_y = 0.0, 0.10
    ax.plot([leg_x, leg_x + 0.04], [leg_y + 0.045, leg_y + 0.045],
            color="#D7301F", lw=2.0, solid_capstyle="round")
    ax.text(leg_x + 0.05, leg_y + 0.045, "positive z",
            va="center", fontsize=6.2, color="#222222")
    ax.plot([leg_x, leg_x + 0.04], [leg_y, leg_y],
            color="#2166AC", lw=2.0, solid_capstyle="round")
    ax.text(leg_x + 0.05, leg_y, "negative z",
            va="center", fontsize=6.2, color="#222222")
    ax.text(leg_x, leg_y - 0.06,
            "line width $\\propto$ |DL z|",
            va="center", ha="left", fontsize=6.2, color="#666666", style="italic")

    # ---- Chemistry-class legend (bottom-right; matches band colours) ----
    # cleg_y is the y-coord of the lowest item; chosen so the four-row legend
    # sits in the [0.02, 0.20] band and is well below the bipartite floor
    # (bot_y = 0.30).
    cleg_y = 0.02
    for i, group in enumerate(GROUP_ORDER):
        ypos = cleg_y + 0.055 * (len(GROUP_ORDER) - 1 - i)
        rect = mpatches.Rectangle(
            (0.62, ypos - 0.014), 0.028, 0.028,
            facecolor=GROUP_BG[group], edgecolor="#999", linewidth=0.3,
            zorder=1, clip_on=False,
        )
        ax.add_patch(rect)
        ax.text(0.66, ypos, group,
                va="center", ha="left", fontsize=6.2, color="#222222",
                clip_on=False)


# ----------------------------------------------------------------------
# Panel B: enrichment dotplot
# ----------------------------------------------------------------------
# Inclusion: any term with q <= 0.10 OR raw p <= 0.01.
B_Q_THRESH = 0.10
B_P_THRESH = 0.01

# Tidy disease order — CRC at top (because it owns the only BH-sig hit)
DISEASE_ORDER_B = ["CRC", "Gastric", "IBS", "ESRD", "IBD"]


def _term_set_short(ts: str) -> str:
    return {
        "HMDB_SuperClass": "HMDB super",
        "HMDB_Class":      "HMDB class",
        "HMDB_SubClass":   "HMDB subclass",
        "KEGG_pathway":    "KEGG",
    }.get(ts, ts)


def draw_panel_b(ax, enrich: pd.DataFrame):
    # Filter to the headline subset
    df = enrich.copy()
    df["q"] = pd.to_numeric(df["q"], errors="coerce")
    df["p"] = pd.to_numeric(df["p"], errors="coerce")
    df = df[(df["q"] <= B_Q_THRESH) | (df["p"] <= B_P_THRESH)]
    df = df.dropna(subset=["p", "a_fg_in_term"]).copy()

    # Keep only diseases we care about (drop CD/UC sub-tags if present)
    df = df[df["disease"].isin(DISEASE_ORDER_B)]

    # Compute -log10(q) (fall back to p when q missing)
    eff_metric = df["q"].where(df["q"].notna(), df["p"])
    df["neglog_q"] = -np.log10(eff_metric.clip(lower=1e-300))
    df["neglog_p"] = -np.log10(df["p"].clip(lower=1e-300))

    # Sort within disease by significance (most significant on top within disease)
    df["disease_rank"] = df["disease"].map(
        {d: i for i, d in enumerate(DISEASE_ORDER_B)}
    )
    df = df.sort_values(
        ["disease_rank", "neglog_q", "neglog_p"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    # Y positions: stack by disease group (top -> bottom)
    df["y_pos"] = np.arange(len(df))[::-1]  # top row = first

    # ---- Sizes from a_fg_in_term ----
    a_min, a_max = df["a_fg_in_term"].min(), df["a_fg_in_term"].max()
    def _size(a):
        if a_max == a_min:
            return 60
        return 18 + 220 * (a - a_min) / (a_max - a_min)
    df["dot_size"] = df["a_fg_in_term"].apply(_size)

    # ---- Colors: depleted-core partners enrich -> navy; otherwise warm ----
    # We do not have a per-row "direction" column, so colour by disease palette
    # for legibility (consistent with v11 colour map). The dotplot caption notes
    # that the foreground = depleted-core metabolite partners.
    df["color"] = df["disease"].map(DISEASE_COLOR).fillna("#444444")

    # Marker shape by term_set
    TS_MARKER = {
        "HMDB_SuperClass": "o",
        "HMDB_Class":      "s",
        "HMDB_SubClass":   "D",
        "KEGG_pathway":    "^",
    }
    # ---- Plot ----
    for ts, sub in df.groupby("term_set"):
        ax.scatter(
            sub["neglog_p"], sub["y_pos"],
            s=sub["dot_size"], c=sub["color"],
            marker=TS_MARKER.get(ts, "o"),
            edgecolor="#222222", linewidth=0.4, alpha=0.92, zorder=3,
        )

    # Y tick labels: term name only. The term_set distinction is conveyed
    # by marker shape (see scatter call above is square-only; we add shape
    # variation here in the colour-stripe legend). Wrap long names.
    TS_SHORT = {
        "HMDB_SuperClass": "Super",
        "HMDB_Class":      "Class",
        "HMDB_SubClass":   "Sub",
        "KEGG_pathway":    "KEGG",
    }
    def _label(row):
        name = str(row["name"])
        if len(name) > 18:
            mid = len(name) // 2
            cut = name.rfind(" ", 0, mid + 6)
            if cut < 5:
                cut = min(mid, 16)
            line1 = name[:cut]
            line2 = name[cut + 1:]
            if len(line1) > 22:
                line1 = line1[:20] + "..."
            if len(line2) > 22:
                line2 = line2[:20] + "..."
            return f"{line1}\n{line2}"
        return name
    # Render labels manually with ax.text so they don't get clipped by
    # matplotlib's default multi-line tick label rendering quirks.
    ax.set_yticks(df["y_pos"])
    ax.set_yticklabels([""] * len(df))
    ax.tick_params(axis="y", length=0)
    x_axis_min2, _ = ax.get_xlim()  # may shift below; use a fixed -ve offset
    for _, row in df.iterrows():
        ax.text(
            -0.04, row["y_pos"], _label(row),
            transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=6.2,
            color="#222", clip_on=False,
        )

    # X axis
    ax.set_xlabel("-log$_{10}$(raw p)", fontsize=7.5)
    xmax = max(df["neglog_p"].max() * 1.18, -math.log10(0.001))
    ax.set_xlim(0, xmax)

    # Reference lines
    ax.axvline(-math.log10(0.05), ls="--", color="#888888", lw=0.6, zorder=1)
    ax.axvline(-math.log10(0.10), ls=":",  color="#BBBBBB", lw=0.6, zorder=1)
    ax.text(-math.log10(0.05), ax.get_ylim()[1] if False else len(df) - 0.4,
            " p=0.05", va="top", ha="left", fontsize=5.8, color="#888888")
    ax.text(-math.log10(0.10), len(df) - 0.4,
            " p=0.10", va="top", ha="left", fontsize=5.8, color="#BBBBBB")

    # Disease colour-coded label strip on the left
    # group consecutive same-disease rows
    df_sorted = df.sort_values("y_pos", ascending=False).reset_index(drop=True)
    strip_x0 = -0.02
    strip_w = 0.012
    x_axis_min, x_axis_max = ax.get_xlim()
    strip_x_data = x_axis_min - 0.06 * (x_axis_max - x_axis_min)
    strip_w_data = 0.025 * (x_axis_max - x_axis_min)

    current_disease = None
    block_start = None
    block_rows = []
    blocks = []
    for _, row in df_sorted.iterrows():
        d = row["disease"]
        if d != current_disease:
            if block_rows:
                blocks.append((current_disease, block_rows))
            current_disease = d
            block_rows = [row["y_pos"]]
        else:
            block_rows.append(row["y_pos"])
    if block_rows:
        blocks.append((current_disease, block_rows))

    for disease, ys in blocks:
        y_lo, y_hi = min(ys) - 0.4, max(ys) + 0.4
        rect = Rectangle(
            (strip_x_data, y_lo),
            strip_w_data, y_hi - y_lo,
            facecolor=DISEASE_COLOR.get(disease, "#444444"),
            edgecolor="none", clip_on=False, zorder=2,
        )
        ax.add_patch(rect)
        ax.text(
            strip_x_data - 0.01 * (x_axis_max - x_axis_min),
            0.5 * (y_lo + y_hi),
            disease,
            ha="right", va="center",
            fontsize=6.5, color=DISEASE_COLOR.get(disease, "#444444"),
            fontweight="bold", clip_on=False,
        )

    # Allow drawing left of axis
    ax.set_clip_on(False)
    for sp in ax.spines.values():
        sp.set_clip_on(False)

    # Highlight the CRC x Organic acids and derivatives FDR-significant dot
    crc_hit = df[
        (df["disease"] == "CRC")
        & (df["term"] == "Organic acids and derivatives")
        & (df["term_set"] == "HMDB_SuperClass")
    ]
    if not crc_hit.empty:
        r = crc_hit.iloc[0]
        ax.annotate(
            "  q = 0.024  (FDR-sig.)",
            xy=(r["neglog_p"], r["y_pos"]),
            xytext=(r["neglog_p"] + 0.35, r["y_pos"] - 1.6),
            fontsize=6.5, color="#B22222", fontweight="bold",
            arrowprops=dict(
                arrowstyle="-|>", lw=0.6, color="#B22222",
                shrinkA=0, shrinkB=3,
            ),
            zorder=10,
        )
        # Star marker overlay
        ax.scatter(
            [r["neglog_p"]], [r["y_pos"]],
            s=180, marker="*", edgecolor="#B22222",
            facecolor="none", linewidth=0.9, zorder=11,
        )

    # Size legend (a_fg_in_term)
    sizes_for_legend = sorted(
        {int(a) for a in [a_min, (a_min + a_max) / 2, a_max]}
    )
    handles = [
        plt.scatter([], [], s=_size(a),
                    facecolor="#888888", edgecolor="#222222",
                    linewidth=0.4,
                    label=f"{int(a)}")
        for a in sizes_for_legend
    ]
    leg = ax.legend(
        handles=handles, title="metabolites\nin term",
        loc="lower right", fontsize=6, title_fontsize=6.5,
        labelspacing=1.0, borderpad=0.6, handletextpad=0.6,
        framealpha=0.85, edgecolor="#bbb",
    )
    if leg is not None:
        leg.get_title().set_fontweight("bold")
        ax.add_artist(leg)

    # Term-set marker-shape legend (placed above the size legend)
    ts_handles = [
        plt.scatter([], [], s=42, marker=TS_MARKER[ts],
                    facecolor="#888", edgecolor="#222", linewidth=0.4,
                    label=lbl)
        for ts, lbl in [
            ("HMDB_SuperClass", "HMDB super"),
            ("HMDB_Class",      "HMDB class"),
            ("HMDB_SubClass",   "HMDB sub"),
            ("KEGG_pathway",    "KEGG"),
        ]
    ]
    leg2 = ax.legend(
        handles=ts_handles, title="term set",
        loc="lower right", bbox_to_anchor=(1.0, 0.22),
        fontsize=6, title_fontsize=6.5,
        labelspacing=0.4, borderpad=0.5, handletextpad=0.5,
        framealpha=0.85, edgecolor="#bbb",
    )
    if leg2 is not None:
        leg2.get_title().set_fontweight("bold")

    # Tidy
    ax.invert_yaxis()  # so y_pos high (= top row in our sort) appears on top
    # We assigned y_pos so first row has the LARGEST value; invert_yaxis displays
    # smallest-y at bottom. After inverting we want largest at top -> already true.
    # But invert flips it; undo to restore intended order:
    ax.invert_yaxis()

    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-1, len(df))


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    set_style()

    edges = pd.read_csv(EDGE_TSV, sep="\t")
    edges = edges.dropna(subset=["species_leaf", "CanonicalName", "dl_z", "dl_q"])

    # Single-panel layout (Panel B / enrichment dotplot removed; lives in
    # the figure caption per author request).
    fig_w = PANEL_WIDTH_FULL * 0.62
    fig_h = 140 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))

    gs = fig.add_gridspec(
        nrows=1, ncols=1,
        left=0.03, right=0.97,
        bottom=0.10, top=0.97,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    draw_panel_a(ax_a, edges)

    save(fig, OUT_STEM)


if __name__ == "__main__":
    main()
