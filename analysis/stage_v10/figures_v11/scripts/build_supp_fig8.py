"""Supp Fig S8 (v11 refinement-3) — DerSimonian-Laird random-effects forest
plot of the 12-species nucleus across the 7 held-out cohorts.

This figure was previously Main Fig 3 Panel A in v11-refinement-2; it was
moved to supplement per author request. Per-cohort right-margin g/p
annotations were stripped — the diamond is the only quantitative readout
kept on the figure.

Source:
  analysis/stage_v10/heldout_nucleus_score_sensitivity.tsv
  analysis/stage_v10/heldout_pooled_effect_sensitivity.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v11_common import (
    set_style, save, panel_label,
    PANEL_WIDTH_FULL, SUPP_DIR,
    STAGE_V10, HELDOUT_COHORTS, COHORT_SHORT,
    COHORT_DISEASE, DISEASE_COLOR, COHORT_N,
)


def main():
    set_style()

    summary = pd.read_csv(
        STAGE_V10 / "heldout_nucleus_score_sensitivity.tsv", sep="\t"
    ).set_index("cohort")
    # Pooled DL effect
    pooled_path = STAGE_V10 / "heldout_pooled_effect_sensitivity.json"
    with open(pooled_path) as f:
        pooled_json = json.load(f)
    pooled = pooled_json.get("primary") or pooled_json
    # Normalise key names: TSV uses "pooled_g" not "g"
    if "g" not in pooled and "pooled_g" in pooled:
        pooled["g"] = pooled["pooled_g"]

    # Order by ascending Hedges g (most-depleted at top, inverted at bottom)
    order = (
        summary.loc[HELDOUT_COHORTS]
        .sort_values("hedges_g", ascending=True)
        .index.tolist()
    )

    n = len(order)
    y_positions = np.arange(n)[::-1].astype(float)

    gvals = summary.loc[order, "hedges_g"].values.astype(float)
    se = summary.loc[order, "hedges_g_se"].values.astype(float)
    lo = summary.loc[order, "hedges_g_ci_lo"].values.astype(float)
    hi = summary.loc[order, "hedges_g_ci_hi"].values.astype(float)

    inv_var = 1.0 / (se ** 2)
    s_norm = (inv_var - inv_var.min()) / (inv_var.max() - inv_var.min() + 1e-12)
    marker_sizes = 30 + s_norm * 170

    # ---- Figure layout (full width, ~110 mm tall) ----
    fig_w = PANEL_WIDTH_FULL
    fig_h = 110 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        1, 1, left=0.18, right=0.97, top=0.94, bottom=0.14,
    )
    ax = fig.add_subplot(gs[0, 0])

    ax.axvline(0, color="#777777", linestyle="--", linewidth=0.7, zorder=1)

    for yi, g, l, h, ms, coh in zip(
            y_positions, gvals, lo, hi, marker_sizes, order):
        color = DISEASE_COLOR[COHORT_DISEASE[coh]]
        ax.hlines(yi, l, h, colors=color, linewidth=1.2, zorder=2)
        cap = 0.10
        ax.vlines([l, h], yi - cap, yi + cap,
                  colors=color, linewidth=1.0, zorder=2)
        ax.scatter([g], [yi], marker="s", s=ms, c=color,
                   edgecolors="black", linewidths=0.5, zorder=3)

    # DL pooled diamond
    pg = float(pooled["g"])
    plo = float(pooled["ci_lo"])
    phi = float(pooled["ci_hi"])
    p_pooled = float(pooled["p"])
    i2 = float(pooled["I2"]) if pooled.get("I2") is not None else None

    y_diamond = -1.2
    diamond_h = 0.30
    ax.fill(
        [plo, pg, phi, pg],
        [y_diamond, y_diamond + diamond_h, y_diamond, y_diamond - diamond_h],
        color="#222222", zorder=4,
    )

    # X axis limits with breathing room
    xmin = min(lo.min(), plo) - 0.55
    xmax = max(hi.max(), phi) + 0.55
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(y_diamond - 0.4, n - 0.4)

    # Y tick labels: cohort short with n_case/n_ctrl
    ytick_lab = []
    for coh in order:
        nc, nk, _, _ = COHORT_N[coh]
        d = COHORT_DISEASE[coh]
        ytick_lab.append(f"{COHORT_SHORT[coh]}\n({d}; n = {nc}/{nk})")
    ax.set_yticks(list(y_positions) + [y_diamond])
    ax.set_yticklabels(
        ytick_lab + [f"DL pooled (k = {n})" + (f", I² = {i2:.1f} %" if i2 is not None else "")],
        fontsize=7,
    )
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)

    # DL pooled annotation centred above the diamond so it does not overlap
    ax.text(
        pg, y_diamond + diamond_h + 0.15,
        f"g = {pg:+.2f} [{plo:+.2f}, {phi:+.2f}]   p = {p_pooled:.3f}",
        ha="center", va="bottom", fontsize=7, color="#111",
        fontweight="bold",
    )

    # Directional banner (case-depleted ← / → case-enriched)
    y_band = -0.18
    left_end = xmin + 0.25
    left_start = left_end + 1.5
    right_end = xmax - 0.25
    right_start = right_end - 1.5
    ax.annotate(
        "", xy=(left_end, y_band), xytext=(left_start, y_band),
        arrowprops=dict(arrowstyle="<-", color="#444", lw=0.7),
    )
    ax.text(0.5 * (left_end + left_start), y_band + 0.18, "case-depleted",
            ha="center", va="bottom", fontsize=6.5, color="#444")
    ax.annotate(
        "", xy=(right_end, y_band), xytext=(right_start, y_band),
        arrowprops=dict(arrowstyle="->", color="#444", lw=0.7),
    )
    ax.text(0.5 * (right_end + right_start), y_band + 0.18, "case-enriched",
            ha="center", va="bottom", fontsize=6.5, color="#444")

    ax.set_xlabel("Hedges $g$ (case − control)", labelpad=4)

    panel_label(ax, "a", x=-0.16, y=1.02)

    out = SUPP_DIR / "supp_fig_s8_pooled_forest"
    save(fig, out)
    print(f"Supp Fig S8 written to {out}")


if __name__ == "__main__":
    main()
