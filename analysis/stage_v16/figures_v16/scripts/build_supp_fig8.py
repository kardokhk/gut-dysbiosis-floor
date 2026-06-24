"""Supp Fig S8 (v14) — DerSimonian-Laird random-effects forest of the
18-species nucleus full-panel effect across the ten held-out cohorts.

The full quantitative companion to Main Fig 3 Panel A: per-cohort Hedges' g
with 95% CI, n_case/n_ctrl in the tick labels, and the full-panel pooled
diamond.

Source: stage_v14/MASTER_ten_cohort_panel.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v14_common import (  # noqa: E402
    set_style, save, panel_label, PANEL_WIDTH_FULL,
    COHORT_SHORT, COHORT_DISEASE, DISEASE_COLOR, DISPLAY_ORDER, STAGE_V14,
)


def main():
    set_style()
    master = json.load(open(STAGE_V14 / "MASTER_ten_cohort_panel.json"))
    fp = master["full_panel_per_cohort"]
    pool = master["full_panel_pool"]

    order = DISPLAY_ORDER
    n = len(order)
    y = np.arange(n)[::-1].astype(float)

    g = np.array([fp[c]["g"] for c in order])
    se = np.array([np.sqrt(fp[c]["var"]) for c in order])
    lo = g - 1.96 * se
    hi = g + 1.96 * se

    inv_var = 1.0 / (se ** 2)
    s_norm = (inv_var - inv_var.min()) / (inv_var.max() - inv_var.min() + 1e-12)
    sizes = 30 + s_norm * 170

    fig_w = PANEL_WIDTH_FULL
    fig_h = 120 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(1, 1, left=0.22, right=0.95, top=0.94, bottom=0.13)
    ax = fig.add_subplot(gs[0, 0])

    ax.axvline(0, color="#777", ls="--", lw=0.7, zorder=1)
    for yi, gv, l, h, ms, coh in zip(y, g, lo, hi, sizes, order):
        col = DISEASE_COLOR[COHORT_DISEASE[coh]]
        ax.hlines(yi, l, h, colors=col, linewidth=1.2, zorder=2)
        ax.vlines([l, h], yi - 0.10, yi + 0.10, colors=col, linewidth=1.0, zorder=2)
        ax.scatter([gv], [yi], marker="s", s=ms, c=col,
                   edgecolors="black", linewidths=0.5, zorder=3)

    pg, plo, phi = pool["pooled_g"], pool["ci_lo"], pool["ci_hi"]
    p_pool, i2 = pool["p"], pool["I2"]
    yd = -1.2
    dh = 0.30
    ax.fill([plo, pg, phi, pg], [yd, yd + dh, yd, yd - dh], color="#222", zorder=4)

    xmin = min(lo.min(), plo) - 0.55
    xmax = max(hi.max(), phi) + 0.55
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(yd - 0.4, n - 0.4)

    ytl = []
    for c in order:
        ytl.append(f"{COHORT_SHORT[c]}\n({COHORT_DISEASE[c]}; "
                   f"n = {fp[c]['n_case']}/{fp[c]['n_ctrl']})")
    ax.set_yticks(list(y) + [yd])
    ax.set_yticklabels(
        ytl + [f"DL pooled (k = {pool['k']}), I² = {i2:.1f} %"], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)

    ax.text(pg, yd + dh + 0.15,
            f"g = {pg:+.2f} [{plo:+.2f}, {phi:+.2f}]   p = {p_pool:.1e}",
            ha="center", va="bottom", fontsize=7, color="#111", fontweight="bold")

    # directional banner
    y_band = -0.18
    ax.annotate("", xy=(xmin + 0.25, y_band), xytext=(xmin + 1.75, y_band),
                arrowprops=dict(arrowstyle="<-", color="#444", lw=0.7))
    ax.text(xmin + 1.0, y_band + 0.20, "case-depleted", ha="center", va="bottom",
            fontsize=6.5, color="#444")
    ax.annotate("", xy=(xmax - 0.25, y_band), xytext=(xmax - 1.75, y_band),
                arrowprops=dict(arrowstyle="->", color="#444", lw=0.7))
    ax.text(xmax - 1.0, y_band + 0.20, "case-enriched", ha="center", va="bottom",
            fontsize=6.5, color="#444")

    ax.set_xlabel("Hedges' $g$ (case − control)", labelpad=4)
    panel_label(ax, "a", x=-0.20, y=1.02)

    out = (Path(__file__).resolve().parents[1] / "supp"
           / "supp_fig_s8_pooled_forest")
    save(fig, out)
    print(f"Supp Fig S8 -> {out}.pdf/.png  (pool g={pg:.3f}, I2={i2:.1f})")


if __name__ == "__main__":
    main()
