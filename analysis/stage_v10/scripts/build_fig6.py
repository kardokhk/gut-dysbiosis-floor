"""Fig 6 — HMDB Super-Class + KEGG pathway enrichment dotplot per disease."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v10_common import set_style, save, FIG_DIR, STAGE_V10


def dotplot(ax, sub, title, highlight=None):
    """sub: long DF with disease, term, q, hits, fg_size."""
    diseases = list(sub["disease"].unique())
    terms = list(dict.fromkeys(sub["term_label"]))  # preserve order

    x_idx = {d: i for i, d in enumerate(diseases)}
    y_idx = {t: i for i, t in enumerate(terms)}

    sizes = np.clip(sub["a_fg_in_term"].astype(float).values * 8 + 30, 30, 350)
    colors = -np.log10(sub["q"].clip(lower=1e-6).astype(float).values)
    xs = [x_idx[d] for d in sub["disease"]]
    ys = [y_idx[t] for t in sub["term_label"]]
    sc = ax.scatter(xs, ys, s=sizes, c=colors, cmap="viridis",
                    edgecolor="black", linewidth=0.5, vmin=0, vmax=2.5)
    ax.set_xticks(range(len(diseases)))
    ax.set_xticklabels(diseases, rotation=30, ha="right")
    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels(terms, fontsize=8)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(True, linestyle=":", color="#eee", linewidth=0.5)
    ax.set_axisbelow(True)
    # highlight
    if highlight:
        for d, t in highlight:
            if d in x_idx and t in y_idx:
                ax.plot(x_idx[d], y_idx[t], marker="o",
                        markersize=20, markerfacecolor="none",
                        markeredgecolor="#d6604d", markeredgewidth=1.6,
                        zorder=5)
    return sc


def topk_per_disease(df, k):
    rows = []
    for d, g in df.groupby("disease"):
        rows.append(g.sort_values("q").head(k))
    return pd.concat(rows, ignore_index=True)


def main():
    set_style()
    raw = pd.read_csv(STAGE_V10 / "enrichment_top_results.tsv", sep="\t")
    raw = raw[raw["term"].notna() & (raw["term"] != "")].copy()
    # readable label
    raw["term_label"] = raw["name"].fillna(raw["term"]).astype(str)
    # drop empty / NaN terms
    raw = raw[raw["term_label"].str.strip() != ""]

    sc = raw[raw["term_set"] == "HMDB_SuperClass"].copy()
    kg = raw[raw["term_set"] == "KEGG_pathway"].copy()

    # Select top 8 terms across all diseases by best q
    sc_terms = (sc.sort_values("q").drop_duplicates("term_label")
                  .head(8)["term_label"].tolist())
    kg_terms = (kg.sort_values("q").drop_duplicates("term_label")
                  .head(8)["term_label"].tolist())
    sc = sc[sc["term_label"].isin(sc_terms)].copy()
    kg = kg[kg["term_label"].isin(kg_terms)].copy()

    # preserve term order by best q
    sc["term_label"] = pd.Categorical(sc["term_label"], categories=sc_terms,
                                      ordered=True)
    kg["term_label"] = pd.Categorical(kg["term_label"], categories=kg_terms,
                                      ordered=True)
    sc = sc.sort_values(["disease", "term_label"])
    kg = kg.sort_values(["disease", "term_label"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"wspace": 0.5})

    sc_sc = dotplot(axes[0], sc, "A  HMDB Super-Class enrichment",
                    highlight=[("CRC", "Organic acids and derivatives")])
    kg_sc = dotplot(axes[1], kg, "B  KEGG pathway enrichment",
                    highlight=[("CRC", "Protein digestion and absorption")])

    cbar = fig.colorbar(sc_sc, ax=axes[0], shrink=0.6, pad=0.02)
    cbar.set_label("−log10(q)", fontsize=8)
    cbar2 = fig.colorbar(kg_sc, ax=axes[1], shrink=0.6, pad=0.02)
    cbar2.set_label("−log10(q)", fontsize=8)

    # size legend
    size_handles = [
        Line2D([], [], marker="o", linestyle="", markerfacecolor="#bbb",
               markeredgecolor="black",
               markersize=np.sqrt(n * 8 + 30), label=f"{n} hits")
        for n in [5, 15, 30]
    ]
    axes[1].legend(handles=size_handles, loc="upper left",
                   bbox_to_anchor=(1.25, 1.0), title="FG hits",
                   frameon=False, fontsize=7)

    # CRC × Organic acids annotation
    axes[0].text(
        0.02, -0.18,
        "Highlight: CRC × Organic acids and derivatives (q = 0.027) — "
        "the only FDR-significant enrichment.",
        transform=axes[0].transAxes, fontsize=7, color="#a83232",
    )
    axes[1].text(
        0.02, -0.18,
        "Highlight: CRC × Protein digestion and absorption (raw p = 8.6×10⁻⁴, "
        "q = 0.10) — trend only.",
        transform=axes[1].transAxes, fontsize=7, color="#555",
    )

    fig.suptitle("Fig 6 — Cross-disease metabolite-set enrichment",
                 x=0.06, ha="left", fontsize=12, fontweight="bold")
    save(fig, FIG_DIR / "fig6_enrichment_dotplot")
    print("Fig 6 written.")


if __name__ == "__main__":
    main()
