"""Supp Fig S9 (v17) — Robustness and benchmarking (nine cohorts, 18-sp nucleus).

(a) Replication-threshold ladder: pooled g + CI for nucleus definitions
    requiring >=3 / >=4 / >=5 / >=6 of 9 cohorts of replication.
    (threshold_ladder_k10.tsv)
(b) Full-panel leave-one-cohort-out (drop-one) DL forest of the pooled
    nucleus-score g vs the full-panel pool reference (one-sided depletion).
    (fullpanel_loco_pool_k10.tsv)
(c) Per-sample nucleus score vs Shannon diversity, coloured by case/control;
    Shannon-residualised pooled g annotation. (load_partial_k18 + downstream_summary_k18)
(d) Per-cohort discrimination AUROC, nucleus vs GMHI, paired bars.
    (gmhi_vs_nucleus_k18.tsv + downstream_summary_k18.json)
(e) Out-of-sample LOCO-CV per-cohort effects, one-sided depletion (the held-out
    nucleus is re-derived excluding each cohort, then projected back in).
    (loco_cv_percohort_k10.tsv)

v17: Class-A. Imports the _v14_common shim (-> _v18_common): unified study
labels (Surname et al. (DISEASE)), stage_v18 output, numbers locked from v16.
Mosaic decluttered: 2x3 -> 3-up / 2-up gridspec (no empty cell); panels b & e
converted to one-sided depletion axes; panel-d title/annotation collision fixed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v14_common import (  # noqa: E402
    set_style, save, panel_label, PANEL_WIDTH_FULL,
    COHORT_SHORT, COHORT_DISEASE, DISEASE_COLOR,
    STAGE_V14, per_sample_score_df, DISPLAY_ORDER,
)

C_CASE = "#D55E00"
C_CTRL = "#0072B2"
C_NUC = "#0072B2"
C_GMHI = "#999999"
C_REF = "#D55E00"
DEPLETE_SHADE = "#EAF2F8"  # light blue depletion region

SUMMARY = json.load(open(STAGE_V14 / "downstream_summary_k18.json"))
MASTER = json.load(open(STAGE_V14 / "MASTER_ten_cohort_panel.json"))
FULL_POOL_G = MASTER["full_panel_pool"]["pooled_g"]


def short(c):
    return COHORT_SHORT.get(c, c)


# ---------------------------------------------------------------- panel a
def panel_a(ax):
    df = pd.read_csv(STAGE_V14 / "threshold_ladder_k10.tsv", sep="\t")
    df = df.sort_values("threshold").reset_index(drop=True)
    x = np.arange(len(df))
    # all value labels share one row just under g = 0 so they line up cleanly
    # and never collide (the upper CI caps sit at uneven heights); the axis
    # title already names the quantity, so the labels are numeric-only
    label_y = 0.06 * df["ci_lo"].min()  # small fraction below the zero line
    for xi, (_, r) in zip(x, df.iterrows()):
        sig = r["p"] < 0.05
        col = C_NUC if sig else C_REF
        ax.plot([xi, xi], [r["ci_lo"], r["ci_hi"]], color="#333", lw=1.0,
                solid_capstyle="round", zorder=2)
        ax.plot(xi, r["pooled_g"], "o", color=col, ms=6.0,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.text(xi, label_y, f"{r['pooled_g']:.2f}", ha="center",
                va="center", fontsize=6.2)
        if not sig:
            ax.text(xi, r["ci_hi"] + 0.05, "n.s.", ha="center", va="bottom",
                    fontsize=6.5, color=C_REF, fontweight="bold")
    ax.text(-0.74, label_y, "$g$ =", ha="left", va="center", fontsize=6.0,
            color="#333")
    ax.axhline(0, color="#999", lw=0.6, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{t}\n({n} sp.)" for t, n in zip(df["threshold"], df["n_species"])],
        fontsize=6.0, linespacing=0.95)
    ax.set_xlim(-0.78, len(df) - 0.5 + 0.65)
    ax.set_ylabel("Pooled Hedges' $g$")
    ax.set_title("Replication-threshold ladder", pad=4)


# ---------------------------------------------------------------- panel b
def panel_b(ax):
    df = pd.read_csv(STAGE_V14 / "fullpanel_loco_pool_k10.tsv", sep="\t")
    df = df.sort_values("pooled_g").reset_index(drop=True)
    y = np.arange(len(df))[::-1]
    # one-sided depletion axis: span only the populated (negative) range + small margin
    x_lo = df["ci_lo"].min() - 0.06
    x_hi = 0.10
    ax.axvspan(x_lo, 0, color=DEPLETE_SHADE, zorder=0)
    for yi, (_, r) in zip(y, df.iterrows()):
        ax.plot([r["ci_lo"], r["ci_hi"]], [yi, yi], color="#333", lw=1.0,
                solid_capstyle="round", zorder=2)
        ax.plot(r["pooled_g"], yi, "o", color=C_NUC, ms=4.5,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        if r["sig_05"]:
            ax.text(r["ci_hi"] + 0.025, yi, "*", ha="left", va="center",
                    fontsize=8, color="#333")
    ax.axvline(FULL_POOL_G, color=C_REF, lw=1.0, ls="--", zorder=1)
    ax.axvline(0, color="#999", lw=0.6, zorder=1)
    ax.annotate(f"full-panel pool\n$g$ = {FULL_POOL_G:.2f}",
                xy=(FULL_POOL_G, len(df) - 0.5),
                xytext=(FULL_POOL_G - 0.04, len(df) - 0.7),
                ha="right", va="top", fontsize=6.0, color=C_REF, linespacing=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([f"– {short(c)}" for c in df["left_out"]], fontsize=5.6)
    ax.set_xlabel("Leave-one-out pooled Hedges' $g$")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(-0.7, len(df) - 0.1 + 0.4)
    ax.set_title("Full-panel drop-one stability ($k$ = 9)", pad=4)
    ax.text(0.02, 0.985, "← depleted", transform=ax.transAxes,
            ha="left", va="top", fontsize=5.6, color="#5a7a99",
            style="italic")
    ax.text(0.985, 0.985, "all $p$ < 0.05", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.0, color="#555")


# ---------------------------------------------------------------- panel c
def panel_c(ax):
    # Recompute per-sample nucleus score + Shannon across all nine cohorts.
    rows = []
    for short_c in DISPLAY_ORDER:
        df, _ = per_sample_score_df(short_c)
        if df is None:
            continue
        # Shannon recomputed from same abundance table.
        from _v14_common import COHORTS_CFG, load_case_ctrl
        from _v16_common import load_abund  # not re-exported by the shim
        info = COHORTS_CFG[short_c]
        sp, scols = load_abund(str(info["abund"]))
        sp.columns = sp.columns.astype(str)
        case, ctrl = load_case_ctrl(short_c, info, scols)
        samples = case + ctrl
        M = sp[samples].astype(float)
        frac = (M / M.sum(axis=0)).fillna(0.0)
        sh = {}
        for s in samples:
            v = frac[s].values
            v = v[v > 0]
            sh[s] = float(-(v * np.log(v)).sum()) if v.size else 0.0
        sh = pd.Series(sh)
        d = df.copy()
        d["shannon"] = d["sample"].map(sh).values
        rows.append(d)
    allp = pd.concat(rows, ignore_index=True)
    case = allp[allp["group"] == "case"]
    ctrl = allp[allp["group"] == "control"]
    ax.scatter(ctrl["shannon"], ctrl["score"], s=4, c=C_CTRL, alpha=0.40,
               linewidths=0, label="control", zorder=2)
    ax.scatter(case["shannon"], case["score"], s=4, c=C_CASE, alpha=0.40,
               linewidths=0, label="case", zorder=2)
    sl, ic, r, p, se = stats.linregress(allp["shannon"], allp["score"])
    xs = np.linspace(allp["shannon"].min(), allp["shannon"].max(), 50)
    ax.plot(xs, ic + sl * xs, color="#333", lw=1.1, zorder=3)
    ax.set_xlabel("Shannon diversity")
    ax.set_ylabel("Per-sample nucleus score")
    ax.set_title("Nucleus score vs diversity", pad=4)
    rho = SUMMARY["rho_score_shannon_pool"][0]
    ax.text(0.03, 0.97, f"pooled $\\rho$ = {rho:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.6)
    ax.legend(loc="lower right", fontsize=6.0, frameon=False,
              handletextpad=0.3, markerscale=2.0, borderpad=0.2)
    g_raw = SUMMARY["pool_raw_clr_g"]["g"]
    g_res = SUMMARY["pool_resid_shannon_g"]["g"]
    p_res = SUMMARY["pool_resid_shannon_g"]["p"]
    txt = ("Shannon-residualised\n"
           f"pooled $g$: {g_raw:.2f} → {g_res:.2f}\n"
           f"($p$ = {p_res:.1e})")
    ax.text(0.03, 0.24, txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=6.0, linespacing=1.05,
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFF7EC", ec="#D55E00", lw=0.7))


# ---------------------------------------------------------------- panel d
def panel_d(ax):
    per = pd.read_csv(STAGE_V14 / "gmhi_vs_nucleus_k18.tsv", sep="\t")
    per = per.sort_values("auroc_nucleus", ascending=False).reset_index(drop=True)
    x = np.arange(len(per))
    w = 0.38
    ax.bar(x - w / 2, per["auroc_nucleus"], w, color=C_NUC,
           edgecolor="black", linewidth=0.4, label="Nucleus score")
    ax.bar(x + w / 2, per["auroc_gmhi"], w, color=C_GMHI,
           edgecolor="black", linewidth=0.4, label="GMHI")
    ax.axhline(0.5, color="#999", lw=0.6, ls=":", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([short(c) for c in per["cohort"]], rotation=32,
                       ha="right", fontsize=5.4)
    ax.set_ylabel("AUROC (case vs control)")
    ax.set_ylim(0.3, 1.02)
    ax.legend(loc="upper right", fontsize=6.0, frameon=False,
              handlelength=1.1, handletextpad=0.4)
    nuc_m = SUMMARY["auroc_nucleus_mean"]
    gm_m = SUMMARY["auroc_gmhi_mean"]
    wins = SUMMARY["nucleus_wins_vs_gmhi"]
    rho = SUMMARY["rho_nucleus_gmhi_pool"][0]
    # Title carries the headline contrast; annotation sits inside the panel
    # (top-left, above the bars) so there is no title/annotation collision.
    ax.set_title(f"Discrimination: nucleus {nuc_m:.3f}  vs  GMHI {gm_m:.3f}", pad=4)
    ann = f"nucleus wins {wins}/{len(per)}   ·   per-sample $\\rho$ = {rho:.2f}"
    ax.text(0.02, 0.97, ann, transform=ax.transAxes, ha="left", va="top",
            fontsize=5.8, color="#333")


# ---------------------------------------------------------------- panel e
def panel_e(ax):
    df = pd.read_csv(STAGE_V14 / "loco_cv_percohort_k10.tsv", sep="\t")
    pool = MASTER["loco_cv_pool"]
    df = df.set_index("cohort").loc[DISPLAY_ORDER].reset_index()
    df = df.sort_values("hedges_g").reset_index(drop=True)
    y = np.arange(len(df))[::-1]
    pg, plo, phi = pool["pooled_g"], pool["ci_lo"], pool["ci_hi"]
    yd = -1.1
    dh = 0.30
    # one-sided depletion axis: span the populated negative range + a small
    # margin past 0 (CIs for IBS/MS legitimately graze/cross 0; we only remove
    # the empty case-enriched expanse).
    x_lo = min(df["ci_lo"].min(), plo) - 0.10
    x_hi = max(df["ci_hi"].max(), phi, 0.0) + 0.10
    ax.axvspan(x_lo, 0, color=DEPLETE_SHADE, zorder=0)
    for yi, (_, r) in zip(y, df.iterrows()):
        col = DISEASE_COLOR[COHORT_DISEASE[r["cohort"]]]
        ax.hlines(yi, r["ci_lo"], r["ci_hi"], colors=col, lw=1.1, zorder=2)
        ax.vlines([r["ci_lo"], r["ci_hi"]], yi - 0.12, yi + 0.12, colors=col,
                  lw=0.9, zorder=2)
        ax.scatter([r["hedges_g"]], [yi], marker="s", s=26, c=col,
                   edgecolors="black", linewidths=0.4, zorder=3)
    # pooled diamond
    ax.fill([plo, pg, phi, pg], [yd, yd + dh, yd, yd - dh], color="#1a1a1a", zorder=4)
    ax.axvline(0, color="#777", ls="--", lw=0.7, zorder=1)
    ax.set_yticks(list(y) + [yd])
    ax.set_yticklabels([f"{short(c)}" for c in df["cohort"]]
                       + [f"LOCO-CV pool ($k$ = {pool['k']})"], fontsize=5.6)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(yd - 0.75, len(df) - 0.4)
    ax.set_xlabel("Out-of-sample Hedges' $g$")
    ax.set_title("Out-of-sample LOCO-CV per cohort", pad=4)
    # "depleted" inside the shaded region, lower-left (clear of rows, ticks,
    # and the pooled annotation)
    ax.text(0.03, 0.30, "← depleted", transform=ax.transAxes,
            ha="left", va="center", fontsize=5.6, color="#5a7a99",
            style="italic")
    # pooled annotation left-anchored at the left CI so it does not run into
    # the depletion label / zero line on the right
    ax.text(plo - 0.05, yd, f"$g$ = {pg:+.2f} [{plo:+.2f}, {phi:+.2f}]",
            ha="right", va="center", fontsize=6.0, fontweight="bold",
            color="#111")
    ax.text(phi + 0.05, yd, f"$p$ = {pool['p']:.1e}",
            ha="left", va="center", fontsize=6.0, fontweight="bold",
            color="#111")


def main():
    set_style()
    fig_w = PANEL_WIDTH_FULL
    fig_h = 200 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))
    # 3-up top row (a, b, c) + 2-up bottom row (d, e) on a 6-column grid,
    # so there is no awkward empty cell.
    gs = fig.add_gridspec(
        2, 6,
        left=0.085, right=0.975, top=0.93, bottom=0.085,
        hspace=0.62, wspace=1.65,
    )
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[0, 4:6])
    ax_d = fig.add_subplot(gs[1, 0:3])
    ax_e = fig.add_subplot(gs[1, 3:6])

    panel_a(ax_a)
    panel_b(ax_b)
    panel_c(ax_c)
    panel_d(ax_d)
    panel_e(ax_e)

    panel_label(ax_a, "a", x=-0.26, y=1.08)
    panel_label(ax_b, "b", x=-0.42, y=1.08)
    panel_label(ax_c, "c", x=-0.26, y=1.08)
    panel_label(ax_d, "d", x=-0.13, y=1.08)
    panel_label(ax_e, "e", x=-0.40, y=1.08)

    out = (Path(__file__).resolve().parents[1] / "supp"
           / "supp_fig_s9_robustness_benchmarking")
    save(fig, out)
    print(f"Supp Fig S9 -> {out}.pdf/.png")


if __name__ == "__main__":
    main()
