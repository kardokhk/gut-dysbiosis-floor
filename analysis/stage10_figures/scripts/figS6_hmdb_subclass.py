"""S6 — HMDB Sub-Class enrichment dot-plot per disease."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import STAGE9, SUPP, log_done, read_tsv, save, set_style


DISEASES = ["CRC", "GASTRIC", "IBD-CD", "IBD-UC", "IBS", "ESRD"]


def main():
    set_style()
    rows = []
    for d in DISEASES:
        p = STAGE9 / "enrichment" / f"{d}__HMDB_Sub_Class.tsv"
        if not p.exists():
            continue
        df = read_tsv(p)
        df["disease"] = d
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    keep = df[(df["fg_hits"] >= 2) & (df["p_value"] <= 0.5)].copy()
    keep["nlogfdr"] = -np.log10(keep["fdr_bh"].clip(lower=1e-300))

    terms = (keep.groupby("term")["p_value"].min()
                  .sort_values().head(30).index.tolist())
    term_y = {t: i for i, t in enumerate(terms)}
    keep = keep[keep["term"].isin(term_y)]
    dis_x = {d: i for i, d in enumerate(DISEASES)}

    fig, ax = plt.subplots(figsize=(9, max(7, 0.32 * len(terms))))
    for _, r in keep.iterrows():
        ax.scatter(dis_x[r["disease"]], term_y[r["term"]],
                   s=20 + 15 * r["fg_hits"],
                   c=[r["nlogfdr"]], cmap="Reds", vmin=0, vmax=3.0,
                   edgecolor="black", linewidth=0.4)
    ax.set_xticks(list(dis_x.values()))
    ax.set_xticklabels(list(dis_x.keys()), rotation=30, ha="right")
    ax.set_yticks(list(term_y.values()))
    ax.set_yticklabels(list(term_y.keys()), fontsize=7)
    cbar = fig.colorbar(plt.cm.ScalarMappable(cmap="Reds",
                                              norm=plt.Normalize(0, 3.0)),
                        ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("−log₁₀ FDR  (capped at 3)", fontsize=8)
    ax.set_title("Supplementary Fig S6 | HMDB Sub-Class enrichment per disease (top 30 terms)",
                 fontsize=10, fontweight="bold", loc="left")
    fig.tight_layout()
    save(fig, SUPP / "figS6_hmdb_subclass")
    log_done("figS6_hmdb_subclass", "ok")


if __name__ == "__main__":
    main()
