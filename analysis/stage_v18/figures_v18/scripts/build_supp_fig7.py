"""Supp Fig S7 (v17) — Full enrichment dotplot.

Extended version of Main Fig 4 Panel B: show ALL enrichment results in
`enrichment_top_results.tsv` at raw p <= 0.05, regardless of q.

Faceted by term_set (HMDB_SuperClass, HMDB_Class, HMDB_SubClass,
KEGG_pathway). The HMDB Super/Class/SubClass facets are very sparse (1-2 terms)
relative to KEGG (11 terms); to avoid a ragged grid the facets are STACKED
vertically with row-height PROPORTIONAL to each facet's term count (gridspec
height_ratios) so every dot occupies the same vertical space. x = -log10(p);
dot colour = log2(odds ratio) (diverging); dot size = fg_size (term hits).
q <= 0.05 marked with a red star (CRC x "Organic acids and derivatives",
q = 0.024).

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
    PANEL_WIDTH_FULL, STAGE_V10,
)
# v17 override: repoint output to stage_v18 (no cohort labels used here).
from _v18_common import COHORT_SHORT, MAIN_DIR, SUPP_DIR  # noqa: E402,F401


FACET_ORDER = ["HMDB_SuperClass", "HMDB_Class", "HMDB_SubClass", "KEGG_pathway"]
FACET_TITLE = {
    "HMDB_SuperClass": "HMDB SuperClass",
    "HMDB_Class": "HMDB Class",
    "HMDB_SubClass": "HMDB SubClass",
    "KEGG_pathway": "KEGG pathway",
}
MAX_PER_FACET = 15


def _truncate(name, width=40):
    s = str(name)
    return s if len(s) <= width else s[: width - 1].rstrip() + "…"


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
    # Single-line label: "DISEASE - term" (truncated cleanly).
    df["label"] = df["disease"].astype(str) + " · " \
        + df["name"].apply(lambda s: _truncate(s, 38))
    return df


def _facet(ax, sub, vmin, vmax, smax, title, xmax, show_xlabel,
           label_qline=False):
    sub = sub.sort_values("nlp", ascending=True).tail(MAX_PER_FACET)
    n = len(sub)
    if n == 0:
        ax.text(0.5, 0.5, "no terms at p ≤ 0.05",
                ha="center", va="center", fontsize=7, color="#666",
                transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel(title, fontsize=6.8, rotation=0, ha="right",
                      va="center", labelpad=2)
        return None
    y = np.arange(n)
    sizes = (sub["a_fg_in_term"].fillna(1) / max(smax, 1)) * 110 + 14
    sc = ax.scatter(
        sub["nlp"], y,
        c=sub["lor"], cmap="RdBu_r",
        vmin=vmin, vmax=vmax,
        s=sizes, edgecolor="black", linewidth=0.4, zorder=3,
    )
    # q<=0.05 stars (placed just past the right of each facet's points).
    star_x = xmax - 0.10 * xmax
    for yi, q in zip(y, sub["q"].values):
        try:
            qv = float(q)
        except Exception:
            qv = np.nan
        if np.isfinite(qv) and qv <= 0.05:
            ax.plot(
                star_x, yi, marker="*", markersize=8, color="#d62728",
                markeredgecolor="black", markeredgewidth=0.3, zorder=4,
            )
            ax.annotate(f"q = {qv:.3f}", (star_x, yi),
                        xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=5.6,
                        color="#d62728")
    ax.axvline(-np.log10(0.05), color="#666", linestyle="--",
               linewidth=0.5, zorder=1)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"].tolist(), fontsize=5.6)
    ax.tick_params(axis="y", pad=1)
    # Facet title as a rotated right-side annotation.
    ax.set_ylabel(title, fontsize=6.8, rotation=0, ha="right",
                  va="center", labelpad=2)
    if show_xlabel:
        ax.set_xlabel("−log10(p)", fontsize=7)
    else:
        ax.tick_params(axis="x", labelbottom=False)
    # label the dashed reference line (placed in the tall bottom KEGG facet,
    # near its lower edge so it has horizontal room and clears all dots)
    if label_qline:
        ax.annotate(
            "raw p = 0.05", xy=(-np.log10(0.05), 1.6),
            xytext=(4, 0), textcoords="offset points",
            ha="left", va="center", fontsize=5.6, color="#666",
        )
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
    xmax = float(df["nlp"].max()) * 1.18

    # Per-facet term counts -> height_ratios so the grid is NOT ragged.
    counts = {}
    for ts in FACET_ORDER:
        n = int(min(len(df[df["term_set"] == ts]), MAX_PER_FACET))
        counts[ts] = max(n, 1)  # floor of 1 row so empty facets still show
    height_ratios = [counts[ts] for ts in FACET_ORDER]

    fig_w = PANEL_WIDTH_FULL
    # Height scales with total rows so each row gets a fixed vertical slice.
    total_rows = sum(height_ratios)
    fig_h = (0.62 + 0.225 * total_rows)  # inches
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        len(FACET_ORDER), 1,
        height_ratios=height_ratios,
        hspace=0.45,
        left=0.40, right=0.86, top=0.95, bottom=0.085,
    )

    last_sc = None
    for j, ts in enumerate(FACET_ORDER):
        ax = fig.add_subplot(gs[j, 0])
        sub = df[df["term_set"] == ts]
        show_xlabel = (j == len(FACET_ORDER) - 1)
        sc = _facet(ax, sub, vmin, vmax, smax, FACET_TITLE[ts],
                    xmax, show_xlabel,
                    label_qline=(j == len(FACET_ORDER) - 1))
        if sc is not None:
            last_sc = sc
        if j == 0:
            panel_label(ax, "a", x=-0.62, y=1.10)

    # Shared colorbar
    if last_sc is not None:
        cax = fig.add_axes([0.885, 0.30, 0.018, 0.42])
        cb = fig.colorbar(last_sc, cax=cax)
        cb.set_label("log2(odds ratio)", fontsize=6.5)
        cb.ax.tick_params(labelsize=6)

    out = SUPP_DIR / "supp_fig_s7_full_enrichment"
    save(fig, out)
    print(f"Supp Fig S7 written to {out}; "
          f"n_p<=0.05={len(df)} q<=0.05={int((df['q']<=0.05).sum())} "
          f"facet_rows={height_ratios}")


if __name__ == "__main__":
    main()
