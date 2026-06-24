"""Supp Fig S8 (v17) — Formal random-effects (DerSimonian-Laird) META-ANALYSIS
forest of the 18-species nucleus full-panel effect across the nine held-out
cohorts.

Distinct from Main Fig 3A (which carries the projection narrative): this is the
quantitative meta-analysis panel. Per-cohort Hedges' g with 95% CI and
n_case/n_ctrl in the tick labels; the DL pooled diamond (g = −0.868
[−1.253, −0.484], p = 9.7e-6) with the full heterogeneity diagnostics
(I² = 91.1 %, τ² = 0.311, Q = 90.0); and a prediction-interval bar beneath the
diamond giving the expected range of a future cohort's true effect. One-sided
depletion axis (no empty case-enriched expanse).

Source: stage_v16/MASTER_ten_cohort_panel.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats as sstats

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
    var = np.array([fp[c]["var"] for c in order])
    se = np.sqrt(var)
    lo = g - 1.96 * se
    hi = g + 1.96 * se

    inv_var = 1.0 / (se ** 2)
    s_norm = (inv_var - inv_var.min()) / (inv_var.max() - inv_var.min() + 1e-12)
    sizes = 30 + s_norm * 170

    # pooled DL estimates + heterogeneity diagnostics (from JSON)
    pg, plo, phi = pool["pooled_g"], pool["ci_lo"], pool["ci_hi"]
    p_pool, i2 = pool["p"], pool["I2"]
    tau2, Q, k = pool["tau2"], pool["Q"], pool["k"]
    se_pool = pool["se"]

    # 95% prediction interval (Higgins-Thompson): mu ± t_{k-2} * sqrt(tau2 + se_pool^2)
    t_crit = sstats.t.ppf(0.975, df=max(k - 2, 1))
    pi_half = t_crit * np.sqrt(tau2 + se_pool ** 2)
    pi_lo, pi_hi = pg - pi_half, pg + pi_half

    fig_w = PANEL_WIDTH_FULL
    fig_h = 135 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(1, 1, left=0.24, right=0.95, top=0.95, bottom=0.16)
    ax = fig.add_subplot(gs[0, 0])

    ax.axvline(0, color="#777", ls="--", lw=0.7, zorder=1)
    for yi, gv, l, h, ms, coh in zip(y, g, lo, hi, sizes, order):
        col = DISEASE_COLOR[COHORT_DISEASE[coh]]
        ax.hlines(yi, l, h, colors=col, linewidth=1.2, zorder=2)
        ax.vlines([l, h], yi - 0.10, yi + 0.10, colors=col, linewidth=1.0, zorder=2)
        ax.scatter([gv], [yi], marker="s", s=ms, c=col,
                   edgecolors="black", linewidths=0.5, zorder=3)

    # pooled diamond
    yd = -1.2
    dh = 0.32
    ax.fill([plo, pg, phi, pg], [yd, yd + dh, yd, yd - dh],
            color="#222", zorder=5)

    # prediction-interval bar under the diamond (right cap handled by the
    # clip arrow below since pi_hi lies past the one-sided right limit)
    ypi = yd - 0.55
    ax.hlines(ypi, pi_lo, pi_hi, colors="#222", linewidth=2.2, zorder=4)
    ax.vlines([pi_lo], ypi - 0.10, ypi + 0.10, colors="#222",
              linewidth=1.3, zorder=4)
    ax.text(pi_lo + 0.05, ypi + 0.20,
            "95% prediction interval", ha="left",
            va="bottom", fontsize=6.3, color="#333")

    # one-sided depletion axis: only a small margin past 0
    xmin = min(lo.min(), pi_lo) - 0.30
    xmax = 0.22
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ypi - 0.95, n - 0.4)

    # the PI upper bound (pi_hi) lies past the one-sided right limit; mark the
    # clip with a right-pointing arrow cap and label the bar inside the plot.
    if pi_hi > xmax:
        ax.plot(xmax, ypi, marker=">", markersize=6, color="#222",
                clip_on=False, zorder=5)

    # depletion shading + single label
    ax.axvspan(xmin, 0, color="#4a6fa5", alpha=0.05, zorder=0)
    ax.text(xmin + 0.10, n - 0.65, "← commensal depletion", fontsize=6.8,
            color="#444", ha="left", va="center")

    # tick labels: et al. label (already has DISEASE) + n_case/n_ctrl only
    ytl = [f"{COHORT_SHORT[c]}\n(n = {fp[c]['n_case']}/{fp[c]['n_ctrl']})"
           for c in order]
    ax.set_yticks(list(y) + [yd])
    ax.set_yticklabels(
        ytl + [f"DL random-effects pool (k = {k})"], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)

    # pooled estimate annotation
    ax.text(pg, yd + dh + 0.14,
            f"g = {pg:+.2f} [{plo:+.2f}, {phi:+.2f}]   p = {p_pool:.1e}",
            ha="center", va="bottom", fontsize=7, color="#111",
            fontweight="bold")

    # heterogeneity diagnostics box (below the prediction-interval bar)
    het = (f"Heterogeneity:  I² = {i2:.1f} %   "
           f"τ² = {tau2:.3f}   Q = {Q:.1f} (df = {k - 1})")
    ax.text(xmin + 0.10, ypi - 0.40, het, ha="left", va="top",
            fontsize=6.5, color="#222",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f4f4f4", ec="#bbb",
                      lw=0.5))

    ax.set_xlabel("Hedges' $g$ (case − control), 18-species nucleus", labelpad=4)
    panel_label(ax, "a", x=-0.22, y=1.02)

    out = (Path(__file__).resolve().parents[1] / "supp"
           / "supp_fig_s8_pooled_forest")
    save(fig, out)
    print(f"Supp Fig S8 -> {out}.pdf/.png  (pool g={pg:.3f} [{plo:.3f},{phi:.3f}] "
          f"I2={i2:.1f} tau2={tau2:.3f} Q={Q:.1f} PI=[{pi_lo:.3f},{pi_hi:.3f}])")


if __name__ == "__main__":
    main()
