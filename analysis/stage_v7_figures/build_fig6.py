#!/usr/bin/env python
"""Build manuscript v7 Fig 6: 13-cohort x 70-species log2(case/control) heatmap.

Replaces v6 Fig 3 (volcano on 6 discovery) + Fig 6 (panel on 7 validation) with a
single unified visualisation across all 13 cohorts.

Rows = 13 cohorts (Ward/Euclidean on row-standardised log2FC, mean-imputed).
Cols = 70 depleted-core species (Ward/Euclidean on transposed matrix).
Cells= log2(case/ctrl), capped at +/-2 for visibility.

Outputs (idempotent):
- fig6_13cohort_heatmap.pdf  (300 DPI, pdf.fonttype=42)
- fig6_13cohort_heatmap.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
ROOT = Path("/home/kardokhk/work/Omics/analysis/analysis")
SCOPING = ROOT / "stage_v7_scoping"
OUT = ROOT / "stage_v7_figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8,
})

# ----------------------------------------------------------------------
# Per-cohort annotation (disease + country) -- aligned with v7 scoping
# ----------------------------------------------------------------------
COHORT_META = {
    # name              disease  country  type
    "YACHIDA_CRC":          ("CRC",  "Japan",   "discovery"),
    "ERAWIJANTARI_GASTRIC": ("GC",   "Japan",   "discovery"),
    "FRANZOSA_IBD":         ("IBD",  "US",      "discovery"),
    "iHMP_IBDMDB":          ("IBD",  "US",      "discovery"),
    "MARS_IBS":             ("IBS",  "US",      "discovery"),
    "WANG_ESRD":            ("ESRD", "China",   "discovery"),
    "HIRAYAMA_PD":          ("PD",   "Japan",   "held-out"),
    "ZELLER_CRC":           ("CRC",  "Europe",  "held-out"),
    "WALLEN_PD":            ("PD",   "US",      "held-out"),
    "KARLSSON_T2D":         ("T2D",  "Europe",  "held-out"),
    "HEQ_CD":               ("pCD",  "China",   "held-out"),
    "IMSMS_MS":             ("MS",   "US",      "held-out"),
    "ZHUF_SCZ":             ("SCZ",  "China",   "held-out"),
}

DISEASE_COLOR = {
    "CRC":  "#e6194b",
    "GC":   "#f58231",
    "IBD":  "#4363d8",
    "IBS":  "#3cb44b",
    "ESRD": "#911eb4",
    "PD":   "#f032e6",
    "T2D":  "#9a6324",
    "pCD":  "#42d4f4",
    "MS":   "#469990",
    "SCZ":  "#808000",
}

COUNTRY_COLOR = {
    "US":     "#1f77b4",
    "Japan":  "#d62728",
    "China":  "#ff7f0e",
    "Europe": "#2ca02c",
}

TYPE_COLOR = {
    "discovery": "#222222",
    "held-out":  "#bbbbbb",
}

# 5-species nucleus (>=3/7 cohort hits in held-out validation)
NUCLEUS = {
    "Pilosibacter_fragilis",
    "Waltera_acetigignens",
    "Roseburia_inulinivorans",
    "Blautia_massiliensis_ex_Durand_et_al_2017",  # column name in matrix
    "Clostridium_sp_AT4",
}
NUCLEUS_HITS = {
    "Pilosibacter_fragilis":                  "P. fragilis 6/7",
    "Waltera_acetigignens":                   "W. acetigignens 5/7",
    "Roseburia_inulinivorans":                "R. inulinivorans 4/7",
    "Blautia_massiliensis_ex_Durand_et_al_2017": "B. massiliensis 4/7",
    "Clostridium_sp_AT4":                     "C. sp. AT4 4/7",
}

# HACK top-17 species that are also in the 70 depleted core
HACK_TOP17 = {
    "Faecalibacterium_prausnitzii",
    "Odoribacter_splanchnicus",
    "Roseburia_inulinivorans",
    "Bacteroides_thetaiotaomicron",  # may not appear; matched if present
}

# ----------------------------------------------------------------------
# Short, readable labels
# ----------------------------------------------------------------------
def short_species_label(col: str) -> str:
    """Shorten species column name for display (Genus species or G. species)."""
    s = col.replace("_ex_Durand_et_al_2017", "")
    s = s.replace("_", " ")
    # SGB ids look ugly - keep them but compact
    parts = s.split(" ")
    if len(parts) >= 2:
        genus = parts[0]
        rest = " ".join(parts[1:])
        # Genus initial only if both genus and species are typical bacterial names
        # Keep full forms if rest contains 'bacterium' / 'sp ' / 'SGB'
        rest_l = rest.lower()
        if rest_l.startswith("sp ") or "bacterium" in rest_l or rest_l.startswith("sgb"):
            return f"{genus} {rest}"
        return f"{genus[0]}. {rest}"
    return s


# ----------------------------------------------------------------------
# Load matrix
# ----------------------------------------------------------------------
mat_path = SCOPING / "cohort_species_log2fc.tsv"
df = pd.read_csv(mat_path, sep="\t", index_col=0,
                 dtype={"sample_id": str})  # rows = cohorts
# Drop annotation columns
ann_cols = ["class", "type"]
species_cols = [c for c in df.columns if c not in ann_cols]
assert len(species_cols) == 70, f"Expected 70 species, got {len(species_cols)}"

M = df[species_cols].astype(float)               # 13 x 70, may contain NaN
M_cap = M.clip(-2, 2)                            # display cap
nan_mask = M.isna().values                       # for grey overlay

# Cluster cohorts (rows): row-standardise after mean-imputing missing cells
M_for_clust = M.copy()
col_means = M_for_clust.mean(axis=0)
M_imp = M_for_clust.fillna(col_means).fillna(0.0)
Xs_row = StandardScaler().fit_transform(M_imp.values)            # rows = cohorts
Z_row = linkage(Xs_row, method="ward")
row_order = leaves_list(Z_row)

# Cluster species (cols): use same row-standardised matrix transposed
Z_col = linkage(Xs_row.T, method="ward")
col_order = leaves_list(Z_col)

rows_ord = M.index[row_order].tolist()
cols_ord = [species_cols[i] for i in col_order]
M_show = M_cap.iloc[row_order, col_order]
nan_show = nan_mask[np.ix_(row_order, col_order)]

# ----------------------------------------------------------------------
# Figure layout
# ----------------------------------------------------------------------
fig = plt.figure(figsize=(15.5, 8.6), constrained_layout=False)

# Width ratios: dendrogram | type bar | disease bar | country bar | heatmap | cbar
# Height ratios: top-col-annot | heatmap | footer text
gs = gridspec.GridSpec(
    nrows=3, ncols=7, figure=fig,
    width_ratios=[0.85, 0.16, 0.16, 0.16, 1.7, 9.8, 0.30],
    height_ratios=[0.45, 7.0, 0.7],
    wspace=0.05, hspace=0.04,
    left=0.035, right=0.985, top=0.96, bottom=0.07,
)

ax_dend  = fig.add_subplot(gs[1, 0])
ax_btype = fig.add_subplot(gs[1, 1])
ax_bdis  = fig.add_subplot(gs[1, 2])
ax_bcty  = fig.add_subplot(gs[1, 3])
ax_lbl   = fig.add_subplot(gs[1, 4])
ax_hm    = fig.add_subplot(gs[1, 5])
ax_cbar  = fig.add_subplot(gs[1, 6])
ax_colann= fig.add_subplot(gs[0, 5])
ax_foot  = fig.add_subplot(gs[2, :])

# (1) Row dendrogram
dd = dendrogram(Z_row, orientation="left", ax=ax_dend, color_threshold=0,
                above_threshold_color="#444444", no_labels=True)
ax_dend.invert_yaxis()  # match heatmap row order (top = first in row_order)
ax_dend.set_xticks([]); ax_dend.set_yticks([])
for s in ax_dend.spines.values():
    s.set_visible(False)

# dendrogram leaves appear bottom->top; heatmap rows top->bottom = row_order.
# leaves_list(Z_row) matches dendrogram leaf order; we want top->bottom = row_order[::-1]?
# scipy's leaves_list returns the order from left-to-right (orientation='top')
# which for orientation='left' goes bottom->top. We invert y to put first leaf at top.
# Actually safer: align via dd['leaves']
leaf_order = dd["leaves"]            # bottom-to-top in dendrogram coords
# Rebuild heatmap to match leaf_order from top->bottom
top_to_bottom = list(reversed(leaf_order))
rows_ord = M.index[top_to_bottom].tolist()
M_show = M_cap.iloc[top_to_bottom, col_order]
nan_show = nan_mask[np.ix_(top_to_bottom, col_order)]

# (2) Row annotation bars (type, disease, country) -- top-to-bottom order
def cat_bar(ax, values, colormap, title):
    keys = list(colormap.keys())
    idx = np.array([keys.index(v) for v in values])[:, None]
    cmap = ListedColormap([colormap[k] for k in keys])
    ax.imshow(idx, aspect="auto", cmap=cmap, vmin=0, vmax=len(keys)-1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=7, pad=2)

types    = [COHORT_META[c][2] for c in rows_ord]
diseases = [COHORT_META[c][0] for c in rows_ord]
countrys = [COHORT_META[c][1] for c in rows_ord]
cat_bar(ax_btype, types,    TYPE_COLOR,    "type")
cat_bar(ax_bdis,  diseases, DISEASE_COLOR, "disease")
cat_bar(ax_bcty,  countrys, COUNTRY_COLOR, "country")

# (3) Main heatmap
cmap = plt.get_cmap("RdBu_r").copy()
im = ax_hm.imshow(M_show.values, aspect="auto", cmap=cmap, vmin=-2, vmax=2,
                  interpolation="nearest")

# Overlay missing cells in grey with a dotted hatch
if nan_show.any():
    yy, xx = np.where(nan_show)
    ax_hm.scatter(xx, yy, marker=".", s=6, c="#888888", linewidths=0)
    # full grey rectangles too
    for y, x in zip(yy, xx):
        ax_hm.add_patch(plt.Rectangle((x-0.5, y-0.5), 1, 1,
                                      facecolor="#dddddd", edgecolor="none",
                                      zorder=0))

# Cohort labels (dedicated axis left of heatmap, right-aligned)
ax_hm.set_yticks([])
ax_lbl.set_xlim(0, 1)
ax_lbl.set_ylim(len(rows_ord) - 0.5, -0.5)
ax_lbl.set_xticks([]); ax_lbl.set_yticks([])
for s in ax_lbl.spines.values():
    s.set_visible(False)
for i, name in enumerate(rows_ord):
    ax_lbl.text(1.0, i, name, fontsize=8, ha="right", va="center")

# Species labels (bottom)
short_labels = [short_species_label(c) for c in cols_ord]
ax_hm.set_xticks(range(len(cols_ord)))
ax_hm.set_xticklabels(short_labels, rotation=90, fontsize=6)
ax_hm.tick_params(axis="x", which="both", length=2, pad=1)

# Highlight nucleus species' x-tick labels in bold gold
for tl, sp in zip(ax_hm.get_xticklabels(), cols_ord):
    if sp in NUCLEUS:
        tl.set_color("#b8860b")
        tl.set_fontweight("bold")

for s in ax_hm.spines.values():
    s.set_linewidth(0.6)

# (4) Colorbar
cbar = fig.colorbar(im, cax=ax_cbar)
cbar.set_label("log2(case / ctrl)  [capped ±2]", fontsize=8)
cbar.ax.tick_params(labelsize=7)

# (5) Top column annotation: nucleus + HACK top-17 stripes
top_ann = np.zeros((2, len(cols_ord)))
for j, sp in enumerate(cols_ord):
    top_ann[0, j] = 1.0 if sp in NUCLEUS else 0.0
    top_ann[1, j] = 1.0 if sp in HACK_TOP17 else 0.0

# Render as two stacked bars
ax_colann.set_xticks([])
ax_colann.set_yticks([0, 1])
ax_colann.set_yticklabels(["nucleus (≥3/7)", "HACK top-17"], fontsize=7)
ax_colann.tick_params(axis="y", which="both", length=0, pad=2)
for s in ax_colann.spines.values():
    s.set_visible(False)

# Draw nucleus row in gold, HACK row in dark teal
nuc_cmap  = ListedColormap(["#ffffff", "#d4a017"])  # gold
hack_cmap = ListedColormap(["#ffffff", "#0d6b64"])  # teal
ax_colann.imshow(top_ann[0:1], aspect="auto", cmap=nuc_cmap, vmin=0, vmax=1,
                 extent=(-0.5, len(cols_ord)-0.5, 1.5, 0.5))
ax_colann.imshow(top_ann[1:2], aspect="auto", cmap=hack_cmap, vmin=0, vmax=1,
                 extent=(-0.5, len(cols_ord)-0.5, 0.5, -0.5))
ax_colann.set_xlim(-0.5, len(cols_ord)-0.5)
ax_colann.set_ylim(1.5, -0.5)

# (6) Headline annotation text block (corner of heatmap area)
headline = (
    "n_disc = 1,649; n_held = 945; 70 species depleted core (FDR ≤ 0.05 in\n"
    "discovery degree-centrality DL random-effects meta);\n"
    "panel-level cohort-binomial Stouffer z = −5.31 across 7 held-out cohorts\n"
    "(universal depletion rejected); 5-species ≥3/7 nucleus highlighted in gold."
)
fig.text(0.012, 0.965, headline, fontsize=7.2, va="top", ha="left",
         family="DejaVu Sans",
         bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f8f8",
                   edgecolor="#cccccc", linewidth=0.5))

# (7) Footer: nucleus species with per-cohort hit counts
ax_foot.axis("off")
foot_parts = [NUCLEUS_HITS[sp] for sp in
              ["Pilosibacter_fragilis", "Waltera_acetigignens",
               "Roseburia_inulinivorans", "Blautia_massiliensis_ex_Durand_et_al_2017",
               "Clostridium_sp_AT4"]]
foot_text = "5-species ≥3/7 nucleus:  " + "    —    ".join(foot_parts)
ax_foot.text(0.5, 0.7, foot_text, fontsize=8.5, ha="center", va="center",
             style="italic", color="#5b4a08")

# (8) Categorical legends below heatmap
legend_y = 0.025
# disease legend
dis_patches = [mpatches.Patch(color=DISEASE_COLOR[k], label=k) for k in DISEASE_COLOR]
cty_patches = [mpatches.Patch(color=COUNTRY_COLOR[k], label=k) for k in COUNTRY_COLOR]
typ_patches = [mpatches.Patch(color=TYPE_COLOR[k], label=k) for k in TYPE_COLOR]
fig.legend(handles=typ_patches, loc="lower left",
           bbox_to_anchor=(0.04, legend_y), ncol=2, fontsize=6.5,
           frameon=False, title="type", title_fontsize=7)
fig.legend(handles=dis_patches, loc="lower center",
           bbox_to_anchor=(0.48, legend_y), ncol=10, fontsize=6.5,
           frameon=False, title="disease", title_fontsize=7)
fig.legend(handles=cty_patches, loc="lower right",
           bbox_to_anchor=(0.96, legend_y), ncol=4, fontsize=6.5,
           frameon=False, title="country", title_fontsize=7)

# (9) Save
out_pdf = OUT / "fig6_13cohort_heatmap.pdf"
out_png = OUT / "fig6_13cohort_heatmap.png"
fig.savefig(out_pdf)
fig.savefig(out_png, dpi=300)
plt.close(fig)

# ----------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------
nucleus_cols_in_panel = [c for c in cols_ord if c in NUCLEUS]
positions = [cols_ord.index(c) for c in nucleus_cols_in_panel]
pos_str = ", ".join(f"{c}={p}" for c, p in zip(nucleus_cols_in_panel, positions))
print(f"Wrote: {out_pdf}")
print(f"Wrote: {out_png}")
print(f"Row order (top→bottom): {rows_ord}")
print(f"Nucleus columns positions in clustered order: {pos_str}")
print(f"Adjacent gaps between nucleus positions: "
      f"{np.diff(sorted(positions)).tolist()}")
