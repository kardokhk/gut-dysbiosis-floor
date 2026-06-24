"""Main Fig 1 (v14) — Study design + 16-cohort overview.

v14: 16 cohorts = 6 discovery (paired metagenome+metabolome) + 10 held-out
(projection), n = 1,487 held-out samples, 8 diseases, 4 continents.

Three-panel composition, 180mm wide x ~80mm tall:
  A. Cohort metadata "map": continent x cohort label, marker shape = continent,
     fill = disease, edge = discovery (filled) vs held-out (hollow).
  B. Stacked bar of n per cohort (case + ctrl).
  C. Metabolomics platform donut for the 6 discovery cohorts.

Style + cohort metadata are inherited from `_v11_common`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_v10/figures_v11/scripts")
from _v11_common import (
    set_style, save, panel_label,
    DISCOVERY_COHORTS, HELDOUT_COHORTS as _HELDOUT7,
    COHORT_SHORT as _CS7, COHORT_DISEASE as _CD7,
    COHORT_CONTINENT as _CC7, COHORT_N as _CN7, DISEASE_COLOR,
    COHORT_METABO_PLATFORM, PLATFORM_COLOR,
    PANEL_WIDTH_FULL,
)
# v17: override study labels + repoint output to stage_v18/figures_v18.
from _v18_common import COHORT_SHORT as _CS_V17, MAIN_DIR, SUPP_DIR  # noqa: E402

# v16: nine held-out cohorts = original six (Nishiwaki/hirayama_pd removed) + 3
# new (Vervier IBS, Qin T2D, Zhang ESRD).
HELDOUT_COHORTS = [c for c in _HELDOUT7 if c != "hirayama_pd"] \
    + ["vervier_ibs", "qin_t2d", "li_esrd"]

# v17 unified study-naming labels ("Surname et al. (DISEASE)"; consortia bare),
# keyed by both the v11 discovery keys and the v16 held-out keys.
COHORT_SHORT = dict(_CS7)
COHORT_SHORT.update(_CS_V17)
COHORT_DISEASE = dict(_CD7)
COHORT_DISEASE.update({"vervier_ibs": "IBS", "qin_t2d": "T2D", "li_esrd": "ESRD"})
COHORT_CONTINENT = dict(_CC7)
COHORT_CONTINENT.update({"vervier_ibs": "Europe", "qin_t2d": "Asia",
                         "li_esrd": "Asia"})
# (case, ctrl, total, role) — from stage_v14 MASTER_ten_cohort_panel.json
COHORT_N = dict(_CN7)
COHORT_N.update({
    "vervier_ibs": (56, 56, 112, "heldout"),
    "qin_t2d":     (121, 74, 195, "heldout"),
    "li_esrd":     (124, 111, 235, "heldout"),
})

def _lighten(hex_color: str, frac: float = 0.55) -> tuple:
    """Mix a hex colour with white by `frac` (0 = original, 1 = white)."""
    hc = hex_color.lstrip("#")
    if len(hc) == 3:
        hc = "".join(c * 2 for c in hc)
    r, g, b = (int(hc[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return (r + (1 - r) * frac,
            g + (1 - g) * frac,
            b + (1 - b) * frac)


def _panel_a(ax):
    """Cohort metadata map: continent (x) vs cohort label (y)."""
    # y-order: discovery (top 6), then a divider, then held-out (7)
    cohorts_ordered = DISCOVERY_COHORTS + HELDOUT_COHORTS
    # y descending so discovery sit at top of axis visually
    y_positions = {c: (len(cohorts_ordered) - 1 - i)
                   for i, c in enumerate(cohorts_ordered)}

    continents = ["Asia", "Europe", "Americas"]
    x_positions = {cn: i for i, cn in enumerate(continents)}

    # Single marker shape for every cohort: continent is already the x-axis, so
    # the continent marker-SHAPE channel is redundant and is dropped here.
    # Disease is encoded by fill colour; discovery vs held-out by filled vs
    # hollow.
    for c in cohorts_ordered:
        cont = COHORT_CONTINENT[c]
        disease = COHORT_DISEASE[c]
        is_disc = c in DISCOVERY_COHORTS
        face = DISEASE_COLOR[disease] if is_disc else "white"
        edge = DISEASE_COLOR[disease]
        ax.scatter(
            x_positions[cont], y_positions[c],
            marker="o",
            s=95,
            facecolor=face,
            edgecolor=edge,
            linewidth=1.4,
            zorder=3,
        )

    # Discovery / held-out divider line between rows 6 and 7 (in cohorts_ordered)
    n_disc = len(DISCOVERY_COHORTS)
    divider_y = (len(cohorts_ordered) - 1 - (n_disc - 1)
                 + len(cohorts_ordered) - 1 - n_disc) / 2.0
    ax.axhline(divider_y, color="#999999", linewidth=0.5, linestyle=":",
               zorder=1)

    # Group labels: a thin vertical bracket at the right interior edge of
    # Panel A (past the Americas marker column at x=2) spans each group's rows,
    # with its name set VERTICALLY just outside the bracket. This keeps the
    # annotations clear of every marker, of the inter-panel gap, and of
    # Panel B's cohort labels.
    bracket_x = len(continents) + 0.18        # 3.18 — right of Americas markers
    label_x = bracket_x - 0.14                 # vertical name just left of bracket
    for rows, txt in (
        (DISCOVERY_COHORTS, "discovery (paired)"),
        (HELDOUT_COHORTS, "held-out (projection)"),
    ):
        y_top = y_positions[rows[0]]
        y_bot = y_positions[rows[-1]]
        y_mid = (y_top + y_bot) / 2.0
        # vertical bracket spanning the group's rows
        ax.plot([bracket_x, bracket_x], [y_bot, y_top],
                color="#999", linewidth=0.8, zorder=2,
                clip_on=False, solid_capstyle="butt")
        for yy in (y_bot, y_top):
            ax.plot([bracket_x - 0.07, bracket_x], [yy, yy],
                    color="#999", linewidth=0.8, zorder=2, clip_on=False)
        ax.text(label_x, y_mid, txt,
                ha="center", va="center", fontsize=6.5, color="#666",
                style="italic", rotation=90, zorder=4, clip_on=False)

    ax.set_xticks(list(x_positions.values()))
    ax.set_xticklabels(continents)
    ax.set_xlim(-0.5, len(continents) + 0.85)   # right headroom for the group brackets
    ax.set_yticks([y_positions[c] for c in cohorts_ordered])
    ax.set_yticklabels([COHORT_SHORT[c] for c in cohorts_ordered])
    ax.set_ylim(-0.7, len(cohorts_ordered) - 0.3)
    ax.tick_params(axis="y", pad=1)
    ax.set_xlabel("continent")

    # Legends:
    #   1) disease colour swatch row
    #   2) role glyphs (discovery = filled square, held-out = hollow square)
    # Continent encoding is dropped from the legend because the x-axis already
    # conveys it; the marker SHAPE in the panel is now ignored downstream.
    disease_used = []
    seen = set()
    for c in cohorts_ordered:
        d = COHORT_DISEASE[c]
        if d not in seen:
            seen.add(d)
            disease_used.append(d)
    dis_handles = [
        Patch(facecolor=DISEASE_COLOR[d], edgecolor="#333",
              linewidth=0.4, label=d)
        for d in disease_used
    ]
    role_handles = [
        Line2D([0], [0], marker="o", color="none", linestyle="none",
               markerfacecolor="#666", markeredgecolor="#222",
               markersize=8, markeredgewidth=1.4, label="discovery (paired)"),
        Line2D([0], [0], marker="o", color="none", linestyle="none",
               markerfacecolor="white", markeredgecolor="#222",
               markersize=8, markeredgewidth=1.4, label="held-out (projection)"),
    ]
    # Two-part legend (titles dropped — the swatch colours and filled/hollow
    # glyphs are self-explanatory in context). ncol=5 → 2 rows. Shifted left so
    # the legends align with the left edge of the panel content (the cohort
    # labels / panel label), not the data spine.
    leg1 = ax.legend(handles=dis_handles,
                     loc="upper left",
                     bbox_to_anchor=(-0.30, -0.14),
                     ncol=5, fontsize=6.5, frameon=False,
                     handlelength=1.0, columnspacing=0.8)
    leg1._legend_box.align = "left"
    ax.add_artist(leg1)

    leg2 = ax.legend(handles=role_handles,
                     loc="upper left",
                     bbox_to_anchor=(-0.30, -0.32),
                     ncol=1, fontsize=6.5, frameon=False,
                     handlelength=1.0, columnspacing=0.8)
    leg2._legend_box.align = "left"
    # leg2 is the active `ax.legend_` (auto-added by the call above); do NOT
    # re-add it via add_artist — a double-registration makes get_tightbbox()
    # drop it, so the bbox="tight" save would clip this legend.


def _panel_b(ax):
    """Stacked bar of n per cohort. Discovery = single bar; held-out = case+ctrl."""
    cohorts_ordered = DISCOVERY_COHORTS + HELDOUT_COHORTS
    y = np.arange(len(cohorts_ordered))[::-1]  # top-down to match panel A

    # All cohorts get case (saturated disease colour) + ctrl (lightened)
    # stacked horizontally. Both discovery and held-out share this scheme.
    totals = []
    for i, c in enumerate(cohorts_ordered):
        n_case, n_ctrl, n_tot, role = COHORT_N[c]
        disease = COHORT_DISEASE[c]
        col = DISEASE_COLOR[disease]
        light = _lighten(col, 0.55)
        ax.barh(y[i], n_case, color=col, edgecolor="black",
                linewidth=0.4, height=0.7)
        ax.barh(y[i], n_ctrl, left=n_case, color=light,
                edgecolor="black", linewidth=0.4, height=0.7)
        ax.text(n_tot + 8, y[i], f"{n_tot}",
                va="center", ha="left", fontsize=6.5, fontweight="bold")
        totals.append(n_tot)

    ax.set_yticks(y)
    ax.set_yticklabels([COHORT_SHORT[c] for c in cohorts_ordered])
    ax.set_xlabel("paired samples per cohort (n)")
    ax.set_xlim(0, max(totals) * 1.15)
    ax.set_ylim(-0.7, len(cohorts_ordered) - 0.3)
    ax.tick_params(axis="y", pad=1)

    # Stack legend — saturated bar = case (disease); lighter bar = control.
    legend_handles = [
        Patch(facecolor="#555", edgecolor="black", linewidth=0.4,
              label="case (disease)"),
        Patch(facecolor=_lighten("#555", 0.55), edgecolor="black",
              linewidth=0.4, label="control"),
    ]
    # Shifted left to align with the left edge of the bars (title dropped —
    # the saturated/lightened swatches read clearly as case/control).
    ax.legend(handles=legend_handles, loc="upper left",
              bbox_to_anchor=(0.0, -0.14),
              ncol=1, fontsize=6.5, frameon=False, handlelength=1.0,
              labelspacing=0.6)


def _panel_c(ax):
    """Donut of total paired-n per metabolomics platform across discovery."""
    platform_n = {}
    for c in DISCOVERY_COHORTS:
        plat = COHORT_METABO_PLATFORM[c]
        _, _, n_tot, _ = COHORT_N[c]
        platform_n[plat] = platform_n.get(plat, 0) + n_tot

    # Stable ordering
    plat_order = ["CE-TOF", "NMR + tgt LC-MS",
                  "Untargeted LC-MS", "Untargeted GC/LC-MS"]
    sizes = [platform_n.get(p, 0) for p in plat_order]
    colors = [PLATFORM_COLOR[p] for p in plat_order]
    total = sum(sizes)

    wedges, _ = ax.pie(
        sizes, colors=colors, startangle=90, counterclock=False,
        # narrower ring → larger empty centre for the n / "paired samples" text
        wedgeprops=dict(width=0.30, edgecolor="white", linewidth=1.0),
    )

    # Centre annotation
    ax.text(0, 0.12, f"{total:,}", ha="center", va="center",
            fontsize=13, fontweight="bold")
    ax.text(0, -0.14, "paired\nsamples",
            ha="center", va="center", fontsize=7, color="#444")

    # Outer labels with leader lines
    for w, plat, n in zip(wedges, plat_order, sizes):
        ang = (w.theta2 + w.theta1) / 2.0
        x_a = 1.02 * np.cos(np.deg2rad(ang))
        y_a = 1.02 * np.sin(np.deg2rad(ang))
        x_t = 1.32 * np.cos(np.deg2rad(ang))
        y_t = 1.32 * np.sin(np.deg2rad(ang))
        ha = "left" if x_t >= 0 else "right"
        ax.plot([x_a, x_t], [y_a, y_t], color="#888", lw=0.4, zorder=1)
        ax.text(x_t + (0.03 if ha == "left" else -0.03), y_t,
                f"{plat}\nn = {n}",
                ha=ha, va="center", fontsize=6.5)

    ax.set_xlim(-2.05, 2.05)
    ax.set_ylim(-1.55, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    set_style()

    fig_w = PANEL_WIDTH_FULL  # 180 mm
    fig_h = 80 / 25.4         # ~80 mm

    fig_w = PANEL_WIDTH_FULL * 1.15
    fig_h = 118 / 25.4   # taller: 16 cohort rows (v14)
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        1, 3,
        width_ratios=[0.30, 0.26, 0.48],
        wspace=0.66,
        left=0.07, right=0.99, top=0.93, bottom=0.36,
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[0, 2])

    _panel_a(axA)
    _panel_b(axB)
    _panel_c(axC)

    panel_label(axA, "a", x=-0.32, y=1.02)
    panel_label(axB, "b", x=-0.30, y=1.02)
    panel_label(axC, "c", x=-0.05, y=1.02)

    save(fig, MAIN_DIR / "main_fig1_study_design")
    print("Main Fig 1 written to", MAIN_DIR / "main_fig1_study_design")


if __name__ == "__main__":
    main()
