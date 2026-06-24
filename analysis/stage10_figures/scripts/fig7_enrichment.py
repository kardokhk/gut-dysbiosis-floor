"""Fig 7 — pathway enrichment of depleted-keystone metabolite foreground.

Panels:
  A) Dot-plot: HMDB Super-Class × disease (union view shown separately). OR on x-axis,
     dot size = fg_hits, colour = −log10 FDR.
  B) HMDB Class union-view bar chart of FDR ≤ 0.25 terms with OR.
  C) KEGG pathway nominal-p bars per disease, top 10 by p_value.
  D) Union HMDB Super-Class union-view dot column (replicating with FDR).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import DISEASE_COLOR, MAIN, STAGE9, log_done, read_tsv, save, set_style


DISEASES = ["CRC", "GASTRIC", "IBD-CD", "IBD-UC", "IBS", "ESRD"]


def load_disease_table(level: str) -> pd.DataFrame:
    rows = []
    for d in DISEASES:
        p = STAGE9 / "enrichment" / f"{d}__HMDB_{level}.tsv"
        if not p.exists():
            continue
        df = read_tsv(p)
        df["disease"] = d
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def load_union(level: str) -> pd.DataFrame:
    p = STAGE9 / "enrichment" / f"UNION__HMDB_{level}.tsv"
    df = read_tsv(p)
    df["disease"] = "UNION"
    return df


def load_kegg(disease: str) -> pd.DataFrame:
    p = STAGE9 / "enrichment" / f"{disease}__kegg_pathway.tsv"
    if not p.exists():
        return pd.DataFrame()
    return read_tsv(p)


def main():
    set_style()
    sup = load_disease_table("Super_Class")
    sup_union = load_union("Super_Class")
    cls_union = load_union("Class")

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.4,
                          width_ratios=[1.2, 1.0])

    # --- A: per-disease HMDB Super-Class dot-plot ---
    axA = fig.add_subplot(gs[0, 0])
    keep = sup[(sup["fg_hits"] >= 2) & (sup["p_value"] <= 0.5)].copy()
    keep["nlogfdr"] = -np.log10(keep["fdr_bh"].clip(lower=1e-300))
    # Replace inf odds-ratio (zero bg_hits) with a finite cap for plotting
    finite_or = keep["odds_ratio"].replace([np.inf, -np.inf], np.nan).dropna()
    or_cap = finite_or.quantile(0.95) if len(finite_or) else 10
    keep["or_plot"] = keep["odds_ratio"].replace([np.inf], or_cap * 2)
    keep["or_plot"] = keep["or_plot"].clip(upper=or_cap * 2)

    terms = (keep.groupby("term")["p_value"].min().sort_values().index.tolist())
    term_y = {t: i for i, t in enumerate(terms)}
    disease_x = {d: i for i, d in enumerate(DISEASES)}

    for _, r in keep.iterrows():
        if r["term"] not in term_y or r["disease"] not in disease_x:
            continue
        sc = axA.scatter(disease_x[r["disease"]], term_y[r["term"]],
                         s=20 + 12 * r["fg_hits"],
                         c=[r["nlogfdr"]], cmap="Reds",
                         vmin=0, vmax=3.0,
                         edgecolor="black", linewidth=0.4)
    axA.set_xticks(list(disease_x.values()))
    axA.set_xticklabels(DISEASES, rotation=30, ha="right")
    axA.set_yticks(list(term_y.values()))
    axA.set_yticklabels(terms, fontsize=7)
    axA.set_title("A  HMDB Super-Class enrichment per disease",
                  loc="left", fontweight="bold")
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap="Reds",
                                              norm=plt.Normalize(0, 3.0)),
                        ax=axA, fraction=0.04, pad=0.02)
    cbar.set_label("−log₁₀ FDR  (capped at 3)", fontsize=8)
    # size legend
    for fg, s in [(2, 44), (10, 140), (25, 320)]:
        axA.scatter([], [], s=s, color="grey", edgecolor="black",
                    label=f"{fg} foreground hits")
    axA.legend(loc="lower right", fontsize=7, title="Dot size")

    # --- B: Union HMDB Super-Class bars ---
    axB = fig.add_subplot(gs[0, 1])
    su = sup_union.copy()
    su["nlogfdr"] = -np.log10(su["fdr_bh"].clip(lower=1e-300))
    su = su.nsmallest(10, "fdr_bh").sort_values("nlogfdr")
    bars = axB.barh(su["term"], su["nlogfdr"],
                    color=["#d62728" if f < 0.10 else "#bbbbbb" for f in su["fdr_bh"]],
                    edgecolor="black", linewidth=0.4)
    axB.axvline(-np.log10(0.10), color="red", lw=0.5, ls="--", alpha=0.7,
                label="FDR=0.10")
    axB.set_xlabel("−log₁₀ FDR  (union view)")
    axB.set_title("B  Union dysbiosis: Super-Class top 10",
                  loc="left", fontweight="bold")
    for y, (fdr, or_v, fg) in enumerate(zip(su["fdr_bh"], su["odds_ratio"], su["fg_hits"])):
        axB.text(su["nlogfdr"].iloc[y] + 0.05, y,
                 f"OR={or_v:.2f}  n={int(fg)}", va="center", fontsize=7)
    axB.legend(fontsize=7)
    axB.tick_params(axis="y", labelsize=7)

    # --- C: KEGG pathway dot-plot per disease (top 8 by p) ---
    axC = fig.add_subplot(gs[1, 0])
    rows = []
    for d in DISEASES:
        df = load_kegg(d)
        if df.empty:
            continue
        df = df.copy()
        df = df[df["fg_hits"] >= 2]
        df["disease"] = d
        rows.append(df.nsmallest(8, "p_value"))
    keggdf = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not keggdf.empty:
        keggdf["nlogp"] = -np.log10(keggdf["p_value"].clip(lower=1e-300))
        keggdf["term_short"] = keggdf["term_label"].str.slice(0, 40)
        # cap inf ORs
        finite_or = keggdf["odds_ratio"].replace([np.inf, -np.inf], np.nan).dropna()
        or_cap = finite_or.quantile(0.95) if len(finite_or) else 10
        keggdf["or_plot"] = keggdf["odds_ratio"].replace([np.inf], or_cap * 2).clip(upper=or_cap * 2)
        term_y2 = {t: i for i, t in enumerate(keggdf["term_short"].unique())}
        dis_x2 = {d: i for i, d in enumerate(sorted(keggdf["disease"].unique()))}
        for _, r in keggdf.iterrows():
            axC.scatter(dis_x2[r["disease"]], term_y2[r["term_short"]],
                        s=20 + 12 * r["fg_hits"],
                        c=[r["nlogp"]], cmap="Purples",
                        vmin=0, vmax=3.0,
                        edgecolor="black", linewidth=0.4)
        axC.set_xticks(list(dis_x2.values()))
        axC.set_xticklabels(list(dis_x2.keys()), rotation=30, ha="right")
        axC.set_yticks(list(term_y2.values()))
        axC.set_yticklabels(list(term_y2.keys()), fontsize=7)
        axC.set_title("C  KEGG pathway nominal enrichment (per disease, top 8)",
                      loc="left", fontweight="bold")
        cbar = fig.colorbar(plt.cm.ScalarMappable(cmap="Purples",
                                                  norm=plt.Normalize(0, 3.0)),
                            ax=axC, fraction=0.04, pad=0.02)
        cbar.set_label("−log₁₀ p", fontsize=8)
    else:
        axC.set_visible(False)

    # --- D: Union HMDB Class top 10 (bar with OR labels) ---
    axD = fig.add_subplot(gs[1, 1])
    cu = cls_union.copy()
    cu["nlogfdr"] = -np.log10(cu["fdr_bh"].clip(lower=1e-300))
    cu = cu.nsmallest(10, "fdr_bh").sort_values("nlogfdr")
    axD.barh(cu["term"], cu["nlogfdr"],
             color=["#1f77b4" if f < 0.10 else "#bbbbbb" for f in cu["fdr_bh"]],
             edgecolor="black", linewidth=0.4)
    axD.axvline(-np.log10(0.10), color="red", lw=0.5, ls="--", alpha=0.7,
                label="FDR=0.10")
    for y, (fdr, or_v, fg) in enumerate(zip(cu["fdr_bh"], cu["odds_ratio"], cu["fg_hits"])):
        axD.text(cu["nlogfdr"].iloc[y] + 0.05, y,
                 f"OR={or_v:.2f}  n={int(fg)}", va="center", fontsize=7)
    axD.set_xlabel("−log₁₀ FDR  (union view)")
    axD.set_title("D  Union dysbiosis: HMDB Class top 10",
                  loc="left", fontweight="bold")
    axD.legend(fontsize=7)
    axD.tick_params(axis="y", labelsize=7)

    fig.suptitle("Figure 7 | Pathway-level enrichment of disease-depleted keystone metabolites",
                 fontsize=12, fontweight="bold", y=0.995)
    save(fig, MAIN / "fig7_enrichment")
    log_done("fig7_enrichment", "ok")


if __name__ == "__main__":
    main()
