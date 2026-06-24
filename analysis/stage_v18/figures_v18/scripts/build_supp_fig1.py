"""Supp Fig S1 (v17) — PERMANOVA variance partition, pre/post MMUPHin.

Single informative grouped bar (replaces the old near-content-free 2-panel
layout where panel B was two equal 0.024 bars):
  - R^2 [Cohort]: pre vs post-MMUPHin, with the -4.8% compression annotation.
  - R^2 [Case vs Ctrl | strata = Cohort]: the variance explained by case/control
    GIVEN cohort strata, value + permutation p shown prominently. This is the
    biologically interesting quantity (the disease signal that survives the
    cohort batch structure); it is ~4.3x smaller than the cohort effect and is
    essentially unchanged by MMUPHin (0.024 -> 0.024).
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
    PANEL_WIDTH_HALF, STAGE_V9_BATCH,
)
from _v18_common import COHORT_SHORT, MAIN_DIR, SUPP_DIR  # noqa: F401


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


def main():
    set_style()
    pre, post, used_fallback = _load_permanova()
    if used_fallback:
        print("[supp_fig_s1] WARN: PERMANOVA JSONs missing -> used spine fallback.")

    coh_pre, coh_post = pre["Cohort"], post["Cohort"]
    cc_pre, cc_post = (pre["CaseCtrl_strata_Cohort"],
                       post["CaseCtrl_strata_Cohort"])

    fig_w = PANEL_WIDTH_HALF
    fig_h = 72 / 25.4

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        1, 1, left=0.17, right=0.97, top=0.86, bottom=0.20,
    )
    ax = fig.add_subplot(gs[0, 0])

    # Two term groups (Cohort, Case|Cohort) x (pre, post) grouped bars.
    groups = [
        ("R$^2$ [Cohort]", coh_pre, coh_post),
        ("R$^2$ [Case vs Ctrl\n| strata = Cohort]", cc_pre, cc_post),
    ]
    bw = 0.34
    centres = np.array([0.0, 1.15])
    pre_col, post_col = "#7570b3", "#1b9e77"

    for gi, (_, pv, qv) in enumerate(groups):
        xp = centres[gi] - bw / 2
        xq = centres[gi] + bw / 2
        ax.bar(xp, pv, width=bw, color=pre_col,
               edgecolor="black", linewidth=0.5,
               label="pre-correction" if gi == 0 else None)
        ax.bar(xq, qv, width=bw, color=post_col,
               edgecolor="black", linewidth=0.5,
               label="post-MMUPHin" if gi == 0 else None)
        for x, v in zip((xp, xq), (pv, qv)):
            ax.text(x, v + 0.0018, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=6.2)

    # -4.8% compression annotation on the Cohort group (preserved from old A).
    pct = (coh_post - coh_pre) / coh_pre * 100.0
    ymid = max(coh_pre, coh_post) * 1.18
    ax.annotate(
        "", xy=(centres[0] + bw / 2, ymid),
        xytext=(centres[0] - bw / 2, ymid),
        arrowprops=dict(arrowstyle="->", lw=0.7, color="#444"),
    )
    ax.text(centres[0], ymid * 1.04, f"{pct:+.1f}%",
            ha="center", va="bottom", fontsize=6.5, color="#444",
            fontweight="bold")

    # Prominent call-out of the biologically interesting Case|Cohort R^2 + p,
    # centred in the open space above the short Case|Cohort bars so it stays
    # clear of the right figure edge.
    ax.annotate(
        f"case/control signal\nsurviving cohort strata:\n"
        f"R$^2$ = {cc_post:.3f},  p$_{{perm}}$ = 0.001",
        xy=(centres[1] + bw / 2, cc_post),
        xytext=(centres[1] + 0.15, max(coh_pre, coh_post) * 0.72),
        ha="center", va="center", fontsize=6.2, color="#1b5e44",
        arrowprops=dict(arrowstyle="->", lw=0.6, color="#1b5e44"),
    )

    ax.set_xticks(centres)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.6)
    ax.set_xlim(-0.45, 1.95)
    ax.set_ylim(0, max(coh_pre, coh_post) * 1.45)
    ax.set_ylabel("PERMANOVA R$^2$ (variance explained)")
    ax.legend(loc="upper right", fontsize=6.2, frameon=False)

    fig.text(0.5, 0.02,
             "all comparisons p$_{perm}$ = 0.001 (999 permutations); "
             "N = 2,604 samples",
             ha="center", va="bottom", fontsize=6.0, color="#555")

    out = SUPP_DIR / "supp_fig_s1_permanova"
    save(fig, out)
    print(f"Supp Fig S1 written to {out}")
    print(f"  R2[Cohort] pre={coh_pre:.4f} post={coh_post:.4f} ({pct:+.1f}%)")
    print(f"  R2[Case|Cohort] pre={cc_pre:.4f} post={cc_post:.4f}")


if __name__ == "__main__":
    main()
