"""Supp Fig S2 (v11) — Per-cohort discovery forest detail.

Intended design: heatmap (top 30 species x 6 discovery cohorts) of signed
coef x -log10(p), with q<=0.05 cells dotted.

Per-cohort MaAsLin2 outputs are NOT available in
stage_v10/discovery_maaslin/ (only the mixed-model pooled fit
`all_results.tsv` exists; cohort enters as a random effect). We therefore
FALLBACK to an extended single-cohort-overall forest of the top 30 species
from discovery_core.tsv (Main Fig 2 Panel B extended from 15 -> 30).

Source:
  analysis/stage_v10/discovery_core.tsv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v11_common import (
    set_style, save, panel_label, italic_species,
    PANEL_WIDTH_HALF, SUPP_DIR, STAGE_V10,
    DISCOVERY_COHORTS,
)


def _try_per_cohort():
    """Look for per-cohort MaAsLin2 outputs; return dict or None."""
    base = STAGE_V10 / "discovery_maaslin"
    per_cohort = {}
    for c in DISCOVERY_COHORTS:
        for cand in (base / c / "all_results.tsv",
                     base / f"{c}_all_results.tsv",
                     base / f"{c}.tsv"):
            if cand.exists():
                per_cohort[c] = pd.read_csv(cand, sep="\t")
                break
    if len(per_cohort) == len(DISCOVERY_COHORTS):
        return per_cohort
    return None


def _heatmap_per_cohort(ax, per_cohort, top_species):
    """Heatmap top 30 species x 6 cohorts: signed coef * -log10(p)."""
    n_sp = len(top_species)
    n_co = len(DISCOVERY_COHORTS)
    mat = np.full((n_sp, n_co), np.nan)
    sig = np.zeros_like(mat, dtype=bool)
    for j, c in enumerate(DISCOVERY_COHORTS):
        df = per_cohort[c]
        # Expect feature, coef, pval, qval columns
        df_idx = df.set_index("feature") if "feature" in df.columns \
            else df.set_index(df.columns[0])
        for i, sp in enumerate(top_species):
            if sp in df_idx.index:
                row = df_idx.loc[sp]
                if hasattr(row, "iloc"):  # duplicate index
                    row = row.iloc[0]
                coef = float(row.get("coef", np.nan))
                pval = float(row.get("pval", row.get("p", np.nan)))
                qval = float(row.get("qval", row.get("q", np.nan)))
                if np.isfinite(coef) and np.isfinite(pval) and pval > 0:
                    mat[i, j] = np.sign(coef) * (-np.log10(pval))
                if np.isfinite(qval) and qval <= 0.05:
                    sig[i, j] = True

    vmax = np.nanmax(np.abs(mat))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax)
    for i in range(n_sp):
        for j in range(n_co):
            if sig[i, j]:
                ax.plot(j, i, marker="o", markersize=2.5,
                        markerfacecolor="black",
                        markeredgecolor="white",
                        markeredgewidth=0.4)
    ax.set_yticks(range(n_sp))
    ax.set_yticklabels([italic_species(s) for s in top_species])
    ax.set_xticks(range(n_co))
    ax.set_xticklabels([c.split("_")[0].title() for c in DISCOVERY_COHORTS],
                       rotation=35, ha="right")
    ax.tick_params(axis="y", labelsize=5.5, pad=1)
    ax.tick_params(axis="x", labelsize=6.5)
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("sign(coef) x -log10(p)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)


def _fallback_extended_forest(ax, core):
    """Plot top 30 depleted species coef +/- SE with q annotation."""
    top = core.sort_values("q").head(30).iloc[::-1]  # smallest q at top
    y = np.arange(len(top))
    coef = top["coef"].values
    se = top["stderr"].values
    q = top["q"].values

    color = ["#0072B2" if c < 0 else "#D55E00" for c in coef]
    ax.errorbar(coef, y, xerr=1.96 * se, fmt="none",
                ecolor="#888", elinewidth=0.6, capsize=1.2, zorder=2)
    ax.scatter(coef, y, c=color, s=14, edgecolor="black",
               linewidth=0.4, zorder=3)
    ax.axvline(0, color="#444", linewidth=0.5, linestyle="--", zorder=1)

    # q annotations
    xmax = ax.get_xlim()[1] if ax.get_xlim()[1] > 0 else 0.5
    for i, qv in enumerate(q):
        ax.text(0.02, y[i], f"q={qv:.1e}",
                transform=ax.get_yaxis_transform(),
                fontsize=5.0, va="center", ha="left", color="#444")
    ax.set_yticks(y)
    ax.set_yticklabels([italic_species(s) for s in top["species"]])
    ax.tick_params(axis="y", labelsize=5.5, pad=1)
    ax.set_xlabel("MaAsLin2 coef (case vs ctrl)")
    ax.set_ylim(-0.7, len(top) - 0.3)


def main():
    set_style()
    core = pd.read_csv(STAGE_V10 / "discovery_core.tsv", sep="\t")
    top_species = core.sort_values("q").head(30)["species"].tolist()

    per_cohort = _try_per_cohort()
    used_fallback = per_cohort is None
    if used_fallback:
        print("[supp_fig_s2] WARN: per-cohort MaAsLin2 outputs missing -> "
              "extended forest fallback used.")

    fig_w = PANEL_WIDTH_HALF * 2.0  # 176mm
    fig_h = 140 / 25.4

    fig = plt.figure(figsize=(fig_w, fig_h))
    if used_fallback:
        gs = fig.add_gridspec(
            1, 1, left=0.30, right=0.94, top=0.94, bottom=0.07,
        )
        ax = fig.add_subplot(gs[0, 0])
        _fallback_extended_forest(ax, core)
        panel_label(ax, "a", x=-0.32, y=1.01)
    else:
        gs = fig.add_gridspec(
            1, 1, left=0.30, right=0.92, top=0.94, bottom=0.10,
        )
        ax = fig.add_subplot(gs[0, 0])
        _heatmap_per_cohort(ax, per_cohort, top_species)
        panel_label(ax, "a", x=-0.32, y=1.01)

    out = SUPP_DIR / "supp_fig_s2_per_cohort_forest"
    save(fig, out)
    print(f"Supp Fig S2 written to {out}; fallback={used_fallback}")


if __name__ == "__main__":
    main()
