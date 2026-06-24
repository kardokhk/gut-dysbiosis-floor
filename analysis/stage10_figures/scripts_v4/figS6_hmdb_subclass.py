"""S6 (v4) — HMDB sub-class enrichment dot-plot per disease, top 30."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import STAGE9, SUPP, set_style, save, read_tsv

DISEASES = ["CRC", "IBD-CD", "IBD-UC", "ESRD", "IBS"]


def main():
    set_style()
    data = {}
    for d in DISEASES:
        p = STAGE9 / "enrichment" / f"{d}__HMDB_Sub_Class.tsv"
        if p.exists():
            data[d] = read_tsv(p)

    # union of top 30 by fg_hits within each disease
    all_terms = []
    for d, df in data.items():
        sub = df.sort_values("fg_hits", ascending=False).head(30)
        all_terms.extend(sub["term_label"].tolist())
    seen = set(); terms = []
    for t in all_terms:
        if t not in seen:
            terms.append(t); seen.add(t)

    rows = list(data.keys())
    sz = np.full((len(rows), len(terms)), np.nan)
    col = np.full((len(rows), len(terms)), np.nan)
    for i, d in enumerate(rows):
        sub = data[d].set_index("term_label")
        for j, t in enumerate(terms):
            if t in sub.index:
                r = sub.loc[t]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                sz[i, j] = r["fg_hits"]
                col[i, j] = -np.log10(max(float(r["fdr_bh"]), 1e-50))

    fig, ax = plt.subplots(figsize=(7.2, max(4.5, 0.2 * len(terms))))
    smax = np.nanmax(sz) if np.isfinite(np.nanmax(sz)) else 1
    # we want terms on y-axis, diseases on x
    for j in range(len(terms)):
        for i in range(len(rows)):
            if np.isnan(sz[i, j]):
                continue
            s = 12 + (sz[i, j] / smax) * 280
            ax.scatter(i, j, s=s, c=[col[i, j]], cmap="viridis", vmin=0, vmax=4,
                       edgecolor="black", lw=0.3)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(rows, rotation=30, ha="right")
    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels([t[:48] for t in terms], fontsize=6.5)
    ax.invert_yaxis()
    ax.grid(True, color="lightgray", lw=0.3, ls="--", alpha=0.4)
    ax.set_axisbelow(True)
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=0, vmax=4))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, shrink=0.5, pad=0.02, aspect=20)
    cb.set_label("-log$_{10}$ BH-FDR")
    ax.set_title("HMDB sub-class enrichment per disease (top 30 union)", loc="left")
    fig.tight_layout()
    save(fig, SUPP / "figS6_hmdb_subclass")


if __name__ == "__main__":
    main()
