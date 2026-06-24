"""Main Fig 3 (v17 HERO) — Nine-cohort, 18-species pan-disease nucleus projection.

Panel A  DerSimonian-Laird ONE-SIDED depletion forest of per-cohort full-panel
         Hedges' g for the 18-species nucleus CLR-mean score (case - control),
         with TWO pooled diamonds: the full-panel pool and the out-of-sample
         leave-one-cohort-out cross-validation (LOCO-CV) pool. The axis spans
         only the populated (depleted) range plus a small margin past 0; there
         is no symmetric "case-enriched" half because no cohort populates it.
Panel B  Per-sample case-vs-control nucleus-score compact violins (nine cohorts).
Panel C  Per-cohort L2 logistic-regression AUROC bars (nine) with mean line.

Numerical truth (LOCKED from v16, read via the v17 shim's STAGE_V14 -> stage_v16):
  MASTER_ten_cohort_panel.json   (full_panel + loco_cv per-cohort & pools)
  classifier_auroc_k18.tsv       (per-cohort L2 AUROC)
  fullpanel_percohort_k10.tsv    (per-cohort Mann-Whitney p + n_case/n_ctrl)
Per-sample scores recomputed (full-table CLR, mean over 18 nucleus species).

Cohort labels come from _v18_common.COHORT_SHORT, which already embeds the
disease ("Surname et al. (DISEASE)"); any appended second line shows only the
sample sizes "(n = case/ctrl)" — never a duplicated disease.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v14_common import (  # noqa: E402
    set_style, save, panel_label,
    COHORT_SHORT, COHORT_DISEASE, DISEASE_COLOR, DISPLAY_ORDER,
    PANEL_WIDTH_FULL, MAIN_DIR, STAGE_V14, per_sample_score_df,
)


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n.s."
    if p >= 0.01:
        return f"p = {p:.2f}"
    if p >= 1e-3:
        return f"p = {p:.3f}"
    exp = int(np.floor(np.log10(p)))
    mant = p / (10 ** exp)
    sup = str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"p = {mant:.1f} × 10{sup}"


def main():
    set_style()

    master = json.load(open(STAGE_V14 / "MASTER_ten_cohort_panel.json"))
    fp = master["full_panel_per_cohort"]
    fp_pool = master["full_panel_pool"]
    loco_pool = master["loco_cv_pool"]
    classifier = pd.read_csv(STAGE_V14 / "classifier_auroc_k18.tsv",
                             sep="\t").set_index("cohort")
    pc = pd.read_csv(STAGE_V14 / "fullpanel_percohort_k10.tsv",
                     sep="\t").set_index("cohort")

    order = DISPLAY_ORDER  # strongest depletion at top -> weakest at bottom

    # ---- Per-sample scores (Panel B) ----
    per_sample = {}
    for short in order:
        df, n = per_sample_score_df(short)
        per_sample[short] = df
        print(f"  {short}: k_present={n}, n={0 if df is None else len(df)}", flush=True)

    # ============================================================
    # Layout: A (forest) on top, B (violins) middle, C (AUROC) bottom
    # ============================================================
    fig = plt.figure(figsize=(PANEL_WIDTH_FULL, 210 / 25.4))
    gs = fig.add_gridspec(
        nrows=3, ncols=1,
        height_ratios=[0.46, 0.27, 0.27],
        hspace=0.42,
        left=0.205, right=0.95, top=0.965, bottom=0.075,
    )
    axA = fig.add_subplot(gs[0])
    gsB = gs[1].subgridspec(nrows=1, ncols=len(order), wspace=0.18)
    axBs = [fig.add_subplot(gsB[0, j]) for j in range(len(order))]
    axC = fig.add_subplot(gs[2])

    # ============================================================
    # Panel A — ONE-SIDED depletion DL forest + 2 pooled diamonds
    # ============================================================
    n = len(order)
    # rows: cohorts at y = n+1 .. 2 (top to bottom), then two diamonds at y=0.5,-0.7
    y_top = np.arange(n)[::-1].astype(float) + 2.0
    gvals = np.array([fp[c]["g"] for c in order])
    se = np.array([np.sqrt(fp[c]["var"]) for c in order])
    lo = gvals - 1.96 * se
    hi = gvals + 1.96 * se

    inv_var = 1.0 / (se ** 2)
    s_norm = (inv_var - inv_var.min()) / (inv_var.max() - inv_var.min() + 1e-12)
    marker_sizes = 28 + s_norm * 150

    # One-sided depletion axis: He pCD (g = -3.21) sets the left extent;
    # only a small margin past 0 on the right (no empty "case-enriched" expanse).
    x_left = min(lo.min(), fp_pool["ci_lo"], loco_pool["ci_lo"]) - 0.25  # ~ -3.4
    x_right = 0.30  # just past 0 to show the dashed reference; CIs may touch it

    # Light shading of the depletion region (everything left of 0), labelled once.
    axA.axvspan(x_left, 0.0, color="#4575b4", alpha=0.055, zorder=0)
    axA.axvline(0, color="#777", ls="--", lw=0.7, zorder=1)

    for yi, g, l, h, ms, coh in zip(y_top, gvals, lo, hi, marker_sizes, order):
        color = DISEASE_COLOR[COHORT_DISEASE[coh]]
        axA.hlines(yi, l, h, colors=color, linewidth=1.2, zorder=2)
        axA.vlines([l, h], yi - 0.12, yi + 0.12, colors=color, linewidth=1.0, zorder=2)
        axA.scatter([g], [yi], marker="s", s=ms, c=color,
                    edgecolors="black", linewidths=0.5, zorder=3)
        # g value annotation: place to the LEFT of the marker for the extreme He
        # cohort (whose CI runs off toward the right margin would overlap nothing,
        # but its marker sits at the far left), otherwise to the right of the CI.
        axA.text(h + 0.06, yi, f"{g:+.2f}", va="center", ha="left",
                 fontsize=6.0, color="#333")

    # Two pooled diamonds (both PRESERVED).
    def draw_diamond(yc, pool, faint=False):
        pg, plo, phi = pool["pooled_g"], pool["ci_lo"], pool["ci_hi"]
        dh = 0.32
        col = "#555" if faint else "#1a1a1a"
        axA.fill([plo, pg, phi, pg], [yc, yc + dh, yc, yc - dh],
                 color=col, zorder=4)
        i2 = pool.get("I2")
        axA.text(phi + 0.06, yc,
                 f"{pg:+.2f} [{plo:+.2f}, {phi:+.2f}]  p = {pool['p']:.1e}"
                 + (f"  I² = {i2:.0f}%" if i2 is not None else ""),
                 va="center", ha="left", fontsize=6.3,
                 fontweight="bold" if not faint else "normal",
                 color="#111" if not faint else "#444")

    draw_diamond(0.5, fp_pool, faint=False)
    draw_diamond(-0.7, loco_pool, faint=True)

    axA.set_xlim(x_left, x_right)
    axA.set_ylim(-1.4, y_top.max() + 1.05)

    # ---- y-tick labels: COHORT_SHORT already carries the disease; the second
    #      line shows only the sample sizes (NO duplicated disease). ----
    def n_line(coh):
        nc = int(pc.loc[coh, "n_case"])
        nk = int(pc.loc[coh, "n_ctrl"])
        return f"(n = {nc}/{nk})"

    yt = list(y_top) + [0.5, -0.7]
    ytl = ([f"{COHORT_SHORT[c]}\n{n_line(c)}" for c in order]
           + [f"Full-panel pool (k = {fp_pool['k']})",
              f"Leave-one-cohort-out CV pool (k = {loco_pool['k']})"])
    axA.set_yticks(yt)
    axA.set_yticklabels(ytl, fontsize=7)
    for tl in axA.get_yticklabels()[:n]:
        tl.set_color("#111")
    axA.get_yticklabels()[n].set_fontweight("bold")
    axA.get_yticklabels()[n + 1].set_fontweight("bold")
    axA.get_yticklabels()[n + 1].set_color("#444")
    axA.tick_params(axis="y", length=0)
    axA.spines["left"].set_visible(False)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.set_xlabel("Hedges' $g$ (case − control), 18-species nucleus CLR-mean score")

    # One-sided directional cue only (no symmetric double-arrow banner).
    # Lifted well above the top (He pCD) row so it never grazes that row's CI.
    axA.text(x_left + 0.10, y_top.max() + 0.78, "← nucleus depleted in cases",
             fontsize=6.6, color="#33548a", ha="left", va="center",
             fontstyle="italic")

    panel_label(axA, "a", x=-0.245, y=1.01)

    # ============================================================
    # Panel B — per-sample compact violins (case / ctrl)
    # ============================================================
    all_scores = [per_sample[s]["score"].values for s in order
                  if per_sample[s] is not None]
    cat = np.concatenate(all_scores)
    ymin_B, ymax_B = np.nanmin(cat), np.nanmax(cat)
    pad = (ymax_B - ymin_B) * 0.08
    ymin_B -= pad
    # Extra top headroom so the vertical Mann-Whitney p-labels sit in a clear
    # band above the violin tops (no grazing of the violins or the panel frame).
    ymax_B += pad * 4.4

    for j, short in enumerate(order):
        axb = axBs[j]
        df = per_sample[short]
        disease = COHORT_DISEASE[short]
        case_color = DISEASE_COLOR[disease]
        ctrl_color = "#BFBFBF"
        if df is None or df.empty:
            axb.text(0.5, 0.5, "no data", transform=axb.transAxes,
                     ha="center", va="center", fontsize=7, color="#888")
        else:
            s_case = df.loc[df["group"] == "case", "score"].values
            s_ctrl = df.loc[df["group"] == "control", "score"].values
            for vals, color, px in [(s_case, case_color, 0), (s_ctrl, ctrl_color, 1)]:
                if len(vals) < 2:
                    continue
                parts = axb.violinplot([vals], positions=[px], widths=0.78,
                                       showmeans=False, showmedians=False,
                                       showextrema=False)
                for pc_body in parts["bodies"]:
                    pc_body.set_facecolor(color)
                    pc_body.set_edgecolor("black")
                    pc_body.set_linewidth(0.35)
                    pc_body.set_alpha(0.78)
                q1, med, q3 = np.percentile(vals, [25, 50, 75])
                axb.add_patch(Rectangle((px - 0.075, q1), 0.15, q3 - q1,
                              facecolor="white", edgecolor="black",
                              linewidth=0.5, zorder=4))
                axb.hlines(med, px - 0.075, px + 0.075, color="black",
                           linewidth=0.9, zorder=5)
                lo_w, hi_w = np.percentile(vals, [5, 95])
                axb.vlines(px, lo_w, hi_w, color="black", linewidth=0.45, zorder=3)

        axb.set_xlim(-0.65, 1.65)
        axb.set_ylim(ymin_B, ymax_B)
        axb.set_xticks([0, 1])
        axb.set_xticklabels(["case", "ctrl"], fontsize=6.2)
        axb.tick_params(axis="x", length=0, pad=2)
        if j == 0:
            axb.set_ylabel("nucleus CLR-mean score", fontsize=7.2)
        else:
            axb.set_yticklabels([])
            axb.tick_params(axis="y", length=0)
            axb.spines["left"].set_visible(False)
        # COHORT_SHORT already embeds the disease -> no duplicated disease here.
        # Wrap onto two stacked lines ("Surname et al." / "(DISEASE)") so the
        # full label fits inside the narrow violin column without collisions.
        full_lab = COHORT_SHORT[short]
        if " (" in full_lab:
            name_part, dis_part = full_lab.split(" (", 1)
            wrapped = f"{name_part}\n({dis_part}"
        else:
            wrapped = full_lab
        axb.text(0.5, 1.18, wrapped, transform=axb.transAxes,
                 ha="center", va="bottom", fontsize=6.0, linespacing=1.05)
        p = pc.loc[short, "mw_p"]
        # Vertical p-label centred in the clear headroom band above the violins.
        axb.text(0.5, 0.985, fmt_p(p), transform=axb.transAxes,
                 ha="center", va="top", fontsize=5.5, color="#333", rotation=90)
    panel_label(axBs[0], "b", x=-0.62, y=1.18)

    # ============================================================
    # Panel C — per-cohort L2 AUROC bars + mean
    # ============================================================
    aurocs = classifier.loc[order, "auroc_l2"].values.astype(float)
    mean_auc = float(np.mean(classifier["auroc_l2"]))
    colors = [DISEASE_COLOR[COHORT_DISEASE[c]] for c in order]
    x = np.arange(n)
    axC.bar(x, aurocs, color=colors, edgecolor="black", linewidth=0.5, width=0.72)
    axC.axhline(mean_auc, color="#444", ls="--", lw=0.8)
    axC.text(n - 0.5, mean_auc + 0.012, f"mean = {mean_auc:.3f}",
             ha="right", va="bottom", fontsize=6.8, color="#444")
    axC.axhline(0.5, color="#ccc", lw=0.5, zorder=0)
    for xi, a in zip(x, aurocs):
        axC.text(xi, a + 0.012, f"{a:.2f}", ha="center", va="bottom",
                 fontsize=6.0, color="#222")
    axC.set_xticks(x)
    # COHORT_SHORT already embeds the disease -> no duplicated disease here.
    axC.set_xticklabels([COHORT_SHORT[c] for c in order],
                        fontsize=6.6, rotation=22, ha="right")
    axC.set_ylim(0.45, 1.03)
    axC.set_ylabel("AUROC, 18-species nucleus\n(L2 logistic regression)", fontsize=7.2)
    panel_label(axC, "c", x=-0.085, y=1.04)

    out = MAIN_DIR / "main_fig3_hero_nucleus"
    save(fig, out)
    print(f"Main Fig 3 -> {out}.pdf/.png  (full-pool g={fp_pool['pooled_g']:.3f}, "
          f"LOCO-CV g={loco_pool['pooled_g']:.3f}, mean AUROC={mean_auc:.3f})")


if __name__ == "__main__":
    main()
