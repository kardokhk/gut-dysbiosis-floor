"""Fig 5 — Disease-specific networks from MintTea cross-view edges.

Panels:
  A) Yachida CRC — top relaxed-threshold edges containing Peptostreptococcus,
     Gemella, Parvimonas, Granulicatella, with bile-acid partners.
  B) Franzosa IBD — Lachnospiraceae module relaxed edges (taxa-taxa + taxa-metabolite).
  C) Wang ESRD — bile-acid / butyrate-related cross-view edges.

Layout: shell layout via networkx; nodes coloured by view (T=blue, M=red).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MAIN, STAGE9, VIEW_COLOR, log_done, read_tsv, save, set_style


CROSS = STAGE9 / "minttea" / "cross_cohort_relaxed_edges.tsv"


def clean(name: str) -> str:
    s = name.replace("T__", "").replace("M__", "")
    # strip cohort prefixes
    s = re.sub(r"^[A-Z]{3}_", "", s)
    s = re.sub(r"^C\d{5}_", "", s)
    s = s.replace("_", " ")
    if len(s) > 26:
        s = s[:24] + "…"
    return s


def build_subgraph(df: pd.DataFrame, top_n: int = 30) -> nx.Graph:
    g = nx.Graph()
    # de-dup symmetric edges
    pairs = set()
    df = df.sort_values("edge_weight", ascending=False)
    for _, r in df.iterrows():
        a, b = sorted([r["feature.x"], r["feature.y"]])
        if (a, b) in pairs:
            continue
        pairs.add((a, b))
        g.add_node(a, view=("T" if a.startswith("T__") else "M"))
        g.add_node(b, view=("T" if b.startswith("T__") else "M"))
        g.add_edge(a, b, weight=float(r["edge_weight"]),
                   pair_type=r["pair_type"])
        if len(pairs) >= top_n:
            break
    return g


def draw_network(ax, g: nx.Graph, title: str, seed: int = 7):
    pos = nx.spring_layout(g, seed=seed, k=1.2 / np.sqrt(max(len(g), 1)))
    # edges
    weights = np.array([d["weight"] for _, _, d in g.edges(data=True)])
    if len(weights):
        lw = 0.8 + 3.0 * (weights - weights.min()) / (np.ptp(weights) + 1e-9)
    else:
        lw = []
    nx.draw_networkx_edges(g, pos, ax=ax, width=list(lw), edge_color="grey",
                            alpha=0.55)
    # nodes
    node_colors = [VIEW_COLOR[g.nodes[n]["view"]] for n in g.nodes]
    node_sizes = [180 + 35 * g.degree(n) for n in g.nodes]
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes,
                           edgecolors="black", linewidths=0.5, alpha=0.95)
    labels = {n: clean(n) for n in g.nodes}
    nx.draw_networkx_labels(g, pos, labels=labels, ax=ax, font_size=6)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left")


def filter_yachida(df: pd.DataFrame) -> pd.DataFrame:
    targets = ["Peptostreptococcus", "Gemella", "Parvimonas", "Granulicatella",
               "Solobacterium", "Atopobium"]
    pat = "|".join(targets)
    mask_taxa = df["feature.x"].str.contains(pat, case=False, na=False) | \
                df["feature.y"].str.contains(pat, case=False, na=False)
    return df[mask_taxa]


def filter_franzosa(df: pd.DataFrame) -> pd.DataFrame:
    targets = ["Lachnospira", "Roseburia", "Faecalibacterium", "Blautia",
               "Coprococcus", "Eubacterium", "Anaerostipes", "Dorea"]
    pat = "|".join(targets)
    mask_taxa = df["feature.x"].str.contains(pat, case=False, na=False) | \
                df["feature.y"].str.contains(pat, case=False, na=False)
    return df[mask_taxa]


def filter_wang(df: pd.DataFrame) -> pd.DataFrame:
    # Bile-acid metabolites + butyric acid + relevant SGBs
    targets = ["bile", "cholate", "Cholate", "butyr", "Butyr", "Indol",
               "deoxycholate", "lithocholate", "Phenylacetyl"]
    pat = "|".join(targets)
    mask_metab = df["feature.x"].str.contains(pat, case=False, na=False) | \
                  df["feature.y"].str.contains(pat, case=False, na=False)
    return df[mask_metab]


def main():
    set_style()
    cross = read_tsv(CROSS)

    panels = [
        ("YACHIDA_CRC_2019",
         "A  Yachida CRC — oral-pathobiont × bile-acid relaxed edges",
         filter_yachida),
        ("FRANZOSA_IBD_2019",
         "B  Franzosa IBD — Lachnospiraceae cross-view edges",
         filter_franzosa),
        ("WANG_ESRD_2020",
         "C  Wang ESRD — bile-acid / butyrate cross-view edges",
         filter_wang),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    for ax, (cohort, title, ffn) in zip(axes, panels):
        df = cross[cross["cohort"] == cohort].copy()
        sub = ffn(df)
        if len(sub) == 0:
            sub = df.nlargest(20, "edge_weight")
        g = build_subgraph(sub, top_n=25)
        draw_network(ax, g, title)

    # shared legend
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", color=VIEW_COLOR["T"],
                          markeredgecolor="black", markersize=10, label="Taxon"),
               plt.Line2D([0], [0], marker="o", linestyle="", color=VIEW_COLOR["M"],
                          markeredgecolor="black", markersize=10, label="Metabolite")]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.01))

    fig.suptitle("Figure 5 | Disease-specific cross-view networks from MintTea sgCCA "
                 "(edge threshold 0.8 → relaxed 0.5)",
                 fontsize=12, fontweight="bold", y=1.02)
    save(fig, MAIN / "fig5_disease_networks")
    log_done("fig5_disease_networks", "ok")


if __name__ == "__main__":
    main()
