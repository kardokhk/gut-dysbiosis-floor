"""Supp Fig S1 (v11) — PERMANOVA pre/post MMUPHin.

Two-panel bar plot, 88mm x 70mm:
  A. R^2 (Cohort): pre vs post-MMUPHin, with -4.8% compression arrow.
  B. R^2 (Case-Ctrl | strata = Cohort): pre vs post (identical, preserving disease).
All p_perm = 0.001 annotated.

Source:
  analysis/stage_v9_batch/permanova_pooled.json
  analysis/stage_v9_batch/permanova_postcorrection.json
If files are missing, falls back to hard-coded spine values.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v11_common import (
    set_style, save, panel_label,
    PANEL_WIDTH_HALF, SUPP_DIR, STAGE_V9_BATCH,
)


# Hard-coded fallback values from spine.
FALLBACK_PRE = {
    "Cohort": 0.10373735882342512,
    "CaseCtrl_strata_Cohort": 0.023986935646316043,
}
FALLBACK_POST = {
    "Cohort": 0.09879076338568112,
    "CaseCtrl_strata_Cohort": 0.023802563188855933,
}


def _load_permanova():
    pre_path = STAGE_V9_BATCH / "permanova_pooled.json"
    post_path = STAGE_V9_BATCH / "permanova_postcorrection.json"
    used_fallback = False
    pre, post = {}, {}
    if pre_path.exists() and post_path.exists():
        with open(pre_path) as f:
            pre_j = json.load(f)
        with open(post_path) as f:
            post_j = json.load(f)
        pre = {r["term"]: r["R2"] for r in pre_j["rows"]}
        post = {r["term"]: r["R2"] for r in post_j["rows"]}
    else:
        pre = FALLBACK_PRE
        post = FALLBACK_POST
        used_fallback = True
    return pre, post, used_fallback


def _panel(ax, term, pre, post, ylabel, title, show_arrow=True):
    pre_v = pre[term]
    post_v = post[term]
    xs = np.array([0, 1])
    bars = ax.bar(
        xs, [pre_v, post_v],
        color=["#7570b3", "#1b9e77"],
        edgecolor="black", linewidth=0.5, width=0.55,
    )
    for x, v in zip(xs, [pre_v, post_v]):
        ax.text(x, v + 0.003, f"R$^2$={v:.3f}",
                ha="center", va="bottom", fontsize=6.5)

    if show_arrow:
        pct = (post_v - pre_v) / pre_v * 100.0
        ymid = max(pre_v, post_v) * 1.15
        ax.annotate(
            "",
            xy=(1, ymid), xytext=(0, ymid),
            arrowprops=dict(arrowstyle="->", lw=0.7, color="#444"),
        )
        ax.text(0.5, ymid * 1.05, f"{pct:+.1f}%",
                ha="center", va="bottom", fontsize=6.5, color="#444",
                fontweight="bold")

    ax.set_xticks(xs)
    ax.set_xticklabels(["pre", "post-\nMMUPHin"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, max(pre_v, post_v) * 1.45)
    ax.set_ylabel(ylabel)
    # title removed (caption-driven in paper)


def main():
    set_style()
    pre, post, used_fallback = _load_permanova()
    if used_fallback:
        print("[supp_fig_s1] WARN: PERMANOVA JSONs missing -> used spine fallback.")

    fig_w = PANEL_WIDTH_HALF
    fig_h = 70 / 25.4

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        1, 2, wspace=0.55,
        left=0.16, right=0.97, top=0.84, bottom=0.18,
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])

    _panel(axA, "Cohort", pre, post,
           ylabel="PERMANOVA R$^2$",
           title="Cohort effect",
           show_arrow=True)
    _panel(axB, "CaseCtrl_strata_Cohort", pre, post,
           ylabel="PERMANOVA R$^2$",
           title="Case vs Ctrl\n(strata = Cohort)",
           show_arrow=False)

    panel_label(axA, "a", x=-0.30, y=1.04)
    panel_label(axB, "b", x=-0.30, y=1.04)

    fig.text(0.5, 0.02, "all comparisons p$_{perm}$ = 0.001 (999 permutations)",
             ha="center", va="bottom", fontsize=6.2, color="#555")

    out = SUPP_DIR / "supp_fig_s1_permanova"
    save(fig, out)
    print(f"Supp Fig S1 written to {out}")


if __name__ == "__main__":
    main()
