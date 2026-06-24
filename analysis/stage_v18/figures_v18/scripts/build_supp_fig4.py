"""Supp Fig S4 (v11) — DIABLO loadings + per-cohort AUROCs vs null.

Two-panel:
  A. Yachida CRC DIABLO comp-1 loadings: top microbes + top metabolites.
  B. Bar of DIABLO comp-1 AUROC vs null median (+ 95% CI) across cohorts:
        Yachida CRC:  0.556 (null 0.566; perm p = 0.71)
        Franzosa IBD: 0.759 (null 0.635; p < 0.01)
        Wang ESRD:    0.688 (null 0.608; p < 0.01)

Source:
  analysis/stage9_diablo/<cohort>/selected_features.tsv  (panel A)
  analysis/stage9_diablo/<cohort>/summary.tsv            (panel B)

If selected_features.tsv missing for Yachida, falls back to Panel B only.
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
    PANEL_WIDTH_FULL, STAGE9_DIABLO,
    DISEASE_COLOR, COHORT_DISEASE,
)
# v17 override: unified study-naming labels + repoint output to stage_v18.
from _v18_common import COHORT_SHORT, MAIN_DIR, SUPP_DIR  # noqa: E402,F401


DIABLO_COHORTS = ["YACHIDA_CRC_2019", "FRANZOSA_IBD_2019", "WANG_ESRD_2020"]


def _load_summaries():
    rows = []
    for c in DIABLO_COHORTS:
        p = STAGE9_DIABLO / c / "summary.tsv"
        if p.exists():
            df = pd.read_csv(p, sep="\t")
            df = df[df["comp"] == 1]
            if len(df):
                r = df.iloc[0].to_dict()
                rows.append(r)
    return pd.DataFrame(rows)


def _clean_feature(f, block):
    s = str(f)
    # Strip "T__" / "M__" prefixes
    if s.startswith("T__"):
        s = s[3:]
    elif s.startswith("M__"):
        s = s[3:]
        # Strip "YAC_CXXXXX_" KEGG ID prefixes
        parts = s.split("_", 2)
        if len(parts) >= 3 and parts[0] in ("YAC", "FRA", "WAN", "IHMP", "ERA",
                                            "MARS") and parts[1].startswith("C"):
            s = parts[2]
    return s.replace("_", " ")


def _panel_a_loadings(ax):
    """Yachida CRC comp-1 loadings: microbes (left) + metabolites (right)."""
    p = STAGE9_DIABLO / "YACHIDA_CRC_2019" / "selected_features.tsv"
    df = pd.read_csv(p, sep="\t")
    df = df[df["comp"] == 1].copy()
    df["abs_load"] = df["loading"].abs()

    microbes = df[df["block"] == "microbe"].sort_values(
        "abs_load", ascending=False).head(10).iloc[::-1]
    metabos = df[df["block"] == "metabolite"].sort_values(
        "abs_load", ascending=False).head(10).iloc[::-1]

    n = max(len(microbes), len(metabos))
    y = np.arange(n)

    # Microbes (left, italicised)
    for i, (_, row) in enumerate(microbes.reset_index(drop=True).iterrows()):
        name = _clean_feature(row["feature"], "microbe")
        load = row["loading"]
        col = "#0072B2" if load < 0 else "#D55E00"
        ax.barh(i - 0.18, -abs(load), color=col, edgecolor="black",
                linewidth=0.3, height=0.32)
        ax.text(-abs(load) - 0.02, i - 0.18,
                italic_species(name),
                ha="right", va="center", fontsize=5.8)

    # Metabolites (right)
    for i, (_, row) in enumerate(metabos.reset_index(drop=True).iterrows()):
        name = _clean_feature(row["feature"], "metabolite")
        load = row["loading"]
        col = "#0072B2" if load < 0 else "#D55E00"
        ax.barh(i + 0.18, abs(load), color=col, edgecolor="black",
                linewidth=0.3, height=0.32)
        ax.text(abs(load) + 0.02, i + 0.18, name,
                ha="left", va="center", fontsize=5.8)

    ax.axvline(0, color="black", linewidth=0.6)
    # Restore the zero-line y ticks (one short tick per feature row, sitting on
    # the central zero axis) so the divergence axis is anchored visually.
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels([])
    ax.tick_params(axis="y", which="major", length=2.5, width=0.5,
                   color="#444", left=True)
    ax.spines["left"].set_position(("data", 0.0))
    ax.spines["left"].set_linewidth(0.6)
    ax.set_xlabel("DIABLO comp-1 loading magnitude")
    xmax = max(microbes["abs_load"].max(), metabos["abs_load"].max())
    # Symmetric divergent axis: show |loading| growing outward from zero on both
    # sides (microbes left, metabolites right), so suppress the misleading
    # negative tick labels and label both half-axes as magnitude.
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _pos: f"{abs(v):.1f}"))
    ax.set_xlim(-xmax * 2.2, xmax * 2.2)
    ax.set_ylim(-0.7, n - 0.3)
    # "microbes" / "metabolites" header tags
    ax.text(-xmax * 1.1, n + 0.15, "microbes",
            ha="center", va="bottom", fontsize=6.5,
            fontweight="bold", color="#444")
    ax.text(xmax * 1.1, n + 0.15, "metabolites",
            ha="center", va="bottom", fontsize=6.5,
            fontweight="bold", color="#444")


def _panel_b_auroc(ax, sums):
    """Bar of CV AUROC vs null median + 95% CI per cohort."""
    cohorts = sums["cohort"].tolist()
    n = len(cohorts)
    x = np.arange(n)
    w = 0.34

    cv = sums["cv_auc"].values
    nm = sums["null_median"].values
    nlo = sums["null_ci_lo"].values
    nhi = sums["null_ci_hi"].values
    pp = sums["perm_p"].values

    colors_cv = [DISEASE_COLOR[COHORT_DISEASE[c]] for c in cohorts]
    ax.bar(x - w / 2, cv, w, color=colors_cv,
           edgecolor="black", linewidth=0.4, label="CV AUROC")
    ax.bar(x + w / 2, nm, w, color="#bbbbbb",
           edgecolor="black", linewidth=0.4, label="Null median")
    # Null CI error bars
    err = np.vstack([nm - nlo, nhi - nm])
    ax.errorbar(x + w / 2, nm, yerr=err, fmt="none",
                ecolor="#444", elinewidth=0.6, capsize=2)

    for xi, p_ in zip(x, pp):
        lbl = f"p={p_:.2g}" if p_ > 0 else "p<0.01"
        ax.text(xi, max(cv) + 0.05, lbl, ha="center", va="bottom",
                fontsize=6.5)

    ax.axhline(0.5, color="#666", linestyle="--", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([COHORT_SHORT[c] for c in cohorts], rotation=15)
    ax.set_ylabel("AUROC (comp-1, 5-fold CV)")
    ax.set_ylim(0.45, 0.95)
    ax.legend(loc="upper left", fontsize=6)


def main():
    set_style()
    sums = _load_summaries()

    yac_feat = STAGE9_DIABLO / "YACHIDA_CRC_2019" / "selected_features.tsv"
    has_loadings = yac_feat.exists()

    fig_w = PANEL_WIDTH_FULL
    fig_h = 90 / 25.4
    fig = plt.figure(figsize=(fig_w, fig_h))

    if has_loadings:
        gs = fig.add_gridspec(
            1, 2, width_ratios=[0.55, 0.45],
            wspace=0.45, left=0.06, right=0.97, top=0.82, bottom=0.16,
        )
        axA = fig.add_subplot(gs[0, 0])
        axB = fig.add_subplot(gs[0, 1])
        _panel_a_loadings(axA)
        _panel_b_auroc(axB, sums)
        panel_label(axA, "a", x=-0.06, y=1.04)
        panel_label(axB, "b", x=-0.18, y=1.04)
    else:
        print("[supp_fig_s4] WARN: Yachida selected_features.tsv missing "
              "-> Panel B only fallback.")
        gs = fig.add_gridspec(
            1, 1, left=0.10, right=0.97, top=0.88, bottom=0.16,
        )
        axB = fig.add_subplot(gs[0, 0])
        _panel_b_auroc(axB, sums)
        panel_label(axB, "a", x=-0.10, y=1.04)

    out = SUPP_DIR / "supp_fig_s4_diablo"
    save(fig, out)
    print(f"Supp Fig S4 written to {out}; has_loadings={has_loadings}")


if __name__ == "__main__":
    main()
