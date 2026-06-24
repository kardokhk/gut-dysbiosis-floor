"""Supp Fig S7 (v11) — Full enrichment dotplot.

Extended version of Main Fig 4 Panel B: show ALL enrichment results in
`enrichment_top_results.tsv` at raw p <= 0.05, regardless of q.

Faceted by term_set (HMDB_SuperClass, HMDB_Class, HMDB_SubClass,
KEGG_pathway), one column per term_set. y = top 10-15 terms per facet
ordered by -log10(p); x = -log10(p). Dot colour = log2(odds ratio);
dot size = fg_size (term hits). q <= 0.05 marked with a star.

Source:
  analysis/stage_v10/enrichment_top_results.tsv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v11_common import (
    set_style, save, panel_label,
    PANEL_WIDTH_FULL, SUPP_DIR, STAGE_V10,
)


FACET_ORDER = ["HMDB_SuperClass", "HMDB_Class", "HMDB_SubClass", "KEGG_pathway"]
MAX_PER_FACET = 15


def _prepare(df):
    df = df.copy()
    df["p"] = pd.to_numeric(df["p"], errors="coerce")
    df["q"] = pd.to_numeric(df["q"], errors="coerce")
    df["odds_ratio"] = pd.to_numeric(df["odds_ratio"], errors="coerce")
    df["a_fg_in_term"] = pd.to_numeric(df["a_fg_in_term"], errors="coerce")
    df = df[df["p"].notna() & (df["p"] <= 0.05)]
    df["nlp"] = -np.log10(df["p"].clip(lower=1e-30))
    # Cap log2-OR for colour scale; treat OR=0 as small finite
    df["lor"] = np.log2(df["odds_ratio"].replace(0, np.nan).clip(lower=1e-3))
    # Two-line label: disease on top, term (truncated) below
    def _wrap(name):
        s = str(name)
        return s if len(s) <= 32 else s[:30] + "..."
    df["label"] = df["disease"] + "\n" + df["name"].apply(_wrap)
    return df


def _facet(ax, sub, vmin, vmax, smax, title):
    sub = sub.sort_values("nlp", ascending=True).tail(MAX_PER_FACET)
    n = len(sub)
    if n == 0:
        ax.text(0.5, 0.5, "no terms at p <= 0.05",
                ha="center", va="center", fontsize=7, color="#666",
                transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        return None
    y = np.arange(n)
    sizes = (sub["a_fg_in_term"].fillna(1) / max(smax, 1)) * 110 + 12
    sc = ax.scatter(
        sub["nlp"], y,
        c=sub["lor"], cmap="RdBu_r",
        vmin=vmin, vmax=vmax,
        s=sizes, edgecolor="black", linewidth=0.4, zorder=3,
    )
    # q<=0.05 stars
    for yi, q in zip(y, sub["q"].values):
        try:
            qv = float(q)
        except Exception:
            qv = np.nan
        if np.isfinite(qv) and qv <= 0.05:
            ax.plot(
                ax.get_xlim()[1] if False else sub["nlp"].max() + 0.18,
                yi, marker="*", markersize=6, color="#d62728",
                markeredgecolor="black", markeredgewidth=0.3, zorder=4,
            )
    ax.axvline(-np.log10(0.05), color="#666", linestyle="--",
               linewidth=0.5, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"].tolist(), fontsize=5.5)
    ax.tick_params(axis="y", pad=1)
    ax.set_xlabel(f"-log10(p)\n{title}", fontsize=6.5)
    return sc


def main():
    set_style()
    df = pd.read_csv(STAGE_V10 / "enrichment_top_results.tsv", sep="\t")
    df = _prepare(df)

    # Shared colour limits across facets for log2(OR)
    lor_finite = df["lor"].replace([np.inf, -np.inf], np.nan).dropna()
    if len(lor_finite) == 0:
        vmax = 1.0
    else:
        vmax = float(np.nanmax(np.abs(lor_finite)))
        vmax = max(vmax, 0.5)
    vmin = -vmax
    smax = float(df["a_fg_in_term"].fillna(0).max() or 1)

    fig_w = PANEL_WIDTH_FULL
    fig_h = 130 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        1, len(FACET_ORDER),
        wspace=1.15,
        left=0.09, right=0.92, top=0.88, bottom=0.10,
    )

    last_sc = None
    for j, ts in enumerate(FACET_ORDER):
        ax = fig.add_subplot(gs[0, j])
        sub = df[df["term_set"] == ts]
        sc = _facet(ax, sub, vmin, vmax, smax, ts)
        if sc is not None:
            last_sc = sc
        if j == 0:
            panel_label(ax, "a", x=-0.55, y=1.04)

    # Shared colorbar
    if last_sc is not None:
        cax = fig.add_axes([0.94, 0.18, 0.012, 0.55])
        cb = fig.colorbar(last_sc, cax=cax)
        cb.set_label("log2(odds ratio)", fontsize=6.5)
        cb.ax.tick_params(labelsize=6)

    out = SUPP_DIR / "supp_fig_s7_full_enrichment"
    save(fig, out)
    print(f"Supp Fig S7 written to {out}; "
          f"n_p<=0.05={len(df)} q<=0.05={int((df['q']<=0.05).sum())}")


if __name__ == "__main__":
    main()
