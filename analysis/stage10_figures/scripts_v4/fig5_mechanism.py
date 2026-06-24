"""Fig 5 (v4) — Mechanism: HMDB / KEGG enrichment + DIABLO cross-view edges.

5-panel A/B/C/D/E:
  A) HMDB super-class per disease (CRC, IBD-CD, IBD-UC, ESRD, IBS)
  B) Cross-disease UNION HMDB super-class top 10
  C) KEGG pathway per disease
  D) Cross-disease UNION HMDB class top 10
  E) DIABLO cross-view edges in YACHIDA-CRC + WANG-ESRD
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    STAGE9, STAGE9_DIABLO, MAIN, set_style, save, read_tsv, panel_label,
    DISEASE_COLOR, DEPLETED_COLOR, ENRICHED_COLOR, VIEW_COLOR, italic,
    cohort_label,
)

DISEASES = ["CRC", "IBD-CD", "IBD-UC", "ESRD", "IBS"]


def load_enrich(level: str) -> dict:
    out = {}
    for d in DISEASES:
        p = STAGE9 / "enrichment" / f"{d}__{level}.tsv"
        if p.exists():
            out[d] = read_tsv(p)
    return out


def dotplot(ax, df_dict, top_n=10, title="", cbar=True):
    """Per-disease dot plot: rows=disease, columns=top terms (union of top_n each)."""
    all_terms = []
    for d, df in df_dict.items():
        sub = df.dropna(subset=["fdr_bh"]).sort_values("p_value").head(top_n)
        all_terms.extend(sub["term_label"].tolist())
    # ordered union, preserving first occurrence
    seen = set(); terms = []
    for t in all_terms:
        if t not in seen:
            terms.append(t); seen.add(t)
    terms = terms[:18]
    if not terms:
        ax.axis("off"); return
    rows = list(df_dict.keys())
    sz_arr = np.full((len(rows), len(terms)), np.nan)
    col_arr = np.full((len(rows), len(terms)), np.nan)
    for i, d in enumerate(rows):
        sub = df_dict[d].set_index("term_label")
        for j, t in enumerate(terms):
            if t in sub.index:
                r = sub.loc[t]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                sz_arr[i, j] = r["fg_hits"]
                col_arr[i, j] = -np.log10(max(float(r["fdr_bh"]), 1e-50))
    smax = np.nanmax(sz_arr) if np.isfinite(np.nanmax(sz_arr)) else 1
    sc = None
    for i in range(len(rows)):
        for j in range(len(terms)):
            if np.isnan(sz_arr[i, j]):
                continue
            s = 20 + (sz_arr[i, j] / smax) * 220
            c = col_arr[i, j]
            sc = ax.scatter(j, i, s=s, c=[c], cmap="viridis", vmin=0, vmax=4,
                       edgecolor="black", linewidth=0.3)
    ax.set_xticks(range(len(terms)))
    ax.set_xticklabels([t[:32] for t in terms], rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=8)
    ax.set_xlim(-0.6, len(terms) - 0.4)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.invert_yaxis()
    ax.grid(True, color="lightgray", lw=0.3, ls="--", alpha=0.4)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=9, pad=8)
    if cbar and sc is not None:
        # inset horizontal colorbar at top-right of panel, doesn't crowd neighbours
        cax = ax.inset_axes([0.65, 1.05, 0.32, 0.035])
        cb = plt.colorbar(sc, cax=cax, orientation="horizontal")
        cb.set_label("-log10 FDR", fontsize=6, labelpad=2)
        cb.ax.tick_params(labelsize=5.5)


def union_top_bar(ax, df, top_n=10, title="", color=DEPLETED_COLOR):
    sub = df.sort_values("p_value").head(top_n).iloc[::-1]
    y = np.arange(len(sub))
    ax.barh(y, sub["fg_hits"], color=color, edgecolor="black", linewidth=0.3)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["term_label"], fontsize=7)
    ax.set_xlabel("Foreground hits (n metabolites)")
    if title:
        ax.set_title(title, loc="left", fontsize=10)
    # annotate FDR
    xmax = sub["fg_hits"].max()
    for yi, (h, fdr) in enumerate(zip(sub["fg_hits"], sub["fdr_bh"])):
        ax.text(h + xmax * 0.02, yi, f"FDR={fdr:.2g}", fontsize=6.5, va="center")


def diablo_network(ax, cohort, title=""):
    p = STAGE9_DIABLO / cohort / "selected_features.tsv"
    df = read_tsv(p)
    df = df[df["comp"] == 1].copy()
    df["abs"] = df["loading"].abs()
    df = df.sort_values("abs", ascending=False)
    microbes = df[df["block"] == "microbe"].head(5)
    metabs = df[df["block"] == "metabolite"].head(5)

    G = nx.Graph()
    for _, r in microbes.iterrows():
        name = r["feature"].replace("T__", "")
        G.add_node(name, kind="microbe", load=r["loading"])
    for _, r in metabs.iterrows():
        nm = r["feature"].split("__")[-1]
        for s in ["YAC_", "WAN_", "FRA_"]:
            nm = nm.replace(s, "")
        # strip leading KEGG-id chunk like C01921_
        parts = nm.split("_", 1)
        if parts[0].startswith("C") and parts[0][1:].isdigit() and len(parts) > 1:
            nm = parts[1]
        G.add_node(nm, kind="metabolite", load=r["loading"])
    # connect every selected microbe to every selected metabolite
    for m in microbes["feature"]:
        mn = m.replace("T__", "")
        for x in metabs["feature"]:
            xn = x.split("__")[-1]
            for s in ["YAC_", "WAN_", "FRA_"]:
                xn = xn.replace(s, "")
            parts = xn.split("_", 1)
            if parts[0].startswith("C") and parts[0][1:].isdigit() and len(parts) > 1:
                xn = parts[1]
            G.add_edge(mn, xn, w=1.0)

    # bipartite layout
    pos = {}
    for i, n in enumerate(microbes["feature"]):
        nm = n.replace("T__", "")
        pos[nm] = (0, -i)
    for i, n in enumerate(metabs["feature"]):
        nm = n.split("__")[-1]
        for s in ["YAC_", "WAN_", "FRA_"]:
            nm = nm.replace(s, "")
        parts = nm.split("_", 1)
        if parts[0].startswith("C") and parts[0][1:].isdigit() and len(parts) > 1:
            nm = parts[1]
        pos[nm] = (1, -i)

    for u, v in G.edges():
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                color="lightgray", lw=0.4, alpha=0.65, zorder=1)
    for n, d in G.nodes(data=True):
        col = VIEW_COLOR["microbe" if d["kind"] == "microbe" else "metabolite"]
        ax.scatter(*pos[n], s=80, color=col, edgecolor="black", lw=0.5, zorder=2)
        ha = "right" if pos[n][0] == 0 else "left"
        xo = -0.16 if pos[n][0] == 0 else 0.16
        label = italic(n.replace("_", " ")) if d["kind"] == "microbe" else n.replace("_", " ")
        ax.text(pos[n][0] + xo, pos[n][1], label, fontsize=7,
                ha=ha, va="center")
    ax.set_xlim(-1.2, 2.2)
    ax.set_ylim(-5.5, 1.0)
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left", fontsize=9)


def main():
    set_style()
    fig = plt.figure(figsize=(7.5, 10.0))
    gs = GridSpec(3, 2, figure=fig, top=0.96, bottom=0.05, left=0.13, right=0.98,
                  hspace=0.95, wspace=1.45,
                  width_ratios=[1.0, 1.05],
                  height_ratios=[1.0, 1.0, 1.25])

    # --- Top row: A (dot) + B (UNION super-class bar)
    axA = fig.add_subplot(gs[0, 0])
    sc = load_enrich("HMDB_Super_Class")
    dotplot(axA, sc, top_n=5, title="HMDB super-class per disease")
    panel_label(axA, "A", x=-0.20, y=1.12)

    axB = fig.add_subplot(gs[0, 1])
    union_sc = read_tsv(STAGE9 / "enrichment" / "UNION__HMDB_Super_Class.tsv")
    union_top_bar(axB, union_sc, top_n=10, title="UNION super-class (cross-disease)", color=DEPLETED_COLOR)
    panel_label(axB, "B", x=-0.55, y=1.06)

    # --- Middle row: C (KEGG dot) + D (UNION class bar)
    axC = fig.add_subplot(gs[1, 0])
    kg = load_enrich("kegg_pathway")
    dotplot(axC, kg, top_n=4, title="KEGG pathway per disease")
    panel_label(axC, "C", x=-0.20, y=1.12)

    axD = fig.add_subplot(gs[1, 1])
    union_cl = read_tsv(STAGE9 / "enrichment" / "UNION__HMDB_Class.tsv")
    union_top_bar(axD, union_cl, top_n=10, title="UNION HMDB class (cross-disease)", color=ENRICHED_COLOR)
    panel_label(axD, "D", x=-0.55, y=1.06)

    # --- Bottom row spanning full width: E (DIABLO networks side by side)
    gs_E = gs[2, :].subgridspec(1, 2, wspace=0.25)
    axE1 = fig.add_subplot(gs_E[0, 0])
    diablo_network(axE1, "YACHIDA_CRC_2019",
                   title=f"DIABLO cross-view edges — {cohort_label('YACHIDA_CRC_2019')}")
    panel_label(axE1, "E", x=-0.05, y=1.02)
    axE2 = fig.add_subplot(gs_E[0, 1])
    diablo_network(axE2, "WANG_ESRD_2020", title=cohort_label("WANG_ESRD_2020"))

    # legend for E
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=VIEW_COLOR["microbe"], edgecolor="black", label="Microbe"),
               Patch(facecolor=VIEW_COLOR["metabolite"], edgecolor="black", label="Metabolite")]
    axE1.legend(handles=handles, loc="lower left", fontsize=7,
                frameon=True, framealpha=0.95, facecolor="white", edgecolor="lightgray")

    save(fig, MAIN / "fig5_mechanism")


if __name__ == "__main__":
    main()
