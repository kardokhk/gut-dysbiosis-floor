"""Supp Fig S5 (v17) — Pooled-vs-stratified edge audit.

Stacked bar per discovery cohort showing the three POPULATED categories:
  - in_both (shared)
  - pooled_only (spurious / Simpson-prone)
  - stratum_only (masked by pooling)

The always-empty "sign-flipped" category (structurally 0 across every cohort)
is REMOVED from both the legend and the stack (dead encoding). The zero-sign-flip
fact lives in the caption, not as an empty bar segment.

Totals annotated:
  1,803 pooled-only / 2,029 stratum-only across 6 cohorts (0 sign-flipped).

Source:
  analysis/stage_v10/pooled_vs_stratified_v10.tsv
  analysis/stage_v10/pooled_vs_stratified_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v11_common import (
    set_style, save, panel_label,
    PANEL_WIDTH_FULL, STAGE_V10,
    DISCOVERY_COHORTS,
)
from _v17_common import COHORT_SHORT, MAIN_DIR, SUPP_DIR  # noqa: F401


CAT_COLORS = {
    "in_both":      "#4daf4a",   # green
    "pooled_only":  "#e41a1c",   # red
    "stratum_only": "#377eb8",   # blue
}


def main():
    set_style()

    tsv = STAGE_V10 / "pooled_vs_stratified_v10.tsv"
    js = STAGE_V10 / "pooled_vs_stratified_summary.json"
    df = pd.read_csv(tsv, sep="\t")
    with open(js) as f:
        summary = json.load(f)
    totals = {
        "pooled_only": summary["total_pooled_only"],
        "stratum_only": summary["total_stratum_only"],
        "sign_flipped": summary["total_sign_flipped"],
    }

    # Sort to match DISCOVERY_COHORTS order
    df = df.set_index("cohort").reindex(DISCOVERY_COHORTS).reset_index()

    fig_w = PANEL_WIDTH_HALF = PANEL_WIDTH_FULL  # full width for legibility
    fig_w = PANEL_WIDTH_FULL
    fig_h = 90 / 25.4

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        1, 1, left=0.10, right=0.78, top=0.84, bottom=0.18,
    )
    ax = fig.add_subplot(gs[0, 0])

    x = np.arange(len(df))
    in_both = df["in_both"].values
    p_only = df["pooled_only"].values
    s_only = df["stratum_only"].values

    ax.bar(x, in_both, color=CAT_COLORS["in_both"],
           edgecolor="black", linewidth=0.4, label="in both")
    ax.bar(x, p_only, bottom=in_both,
           color=CAT_COLORS["pooled_only"],
           edgecolor="black", linewidth=0.4, label="pooled-only")
    ax.bar(x, s_only, bottom=in_both + p_only,
           color=CAT_COLORS["stratum_only"],
           edgecolor="black", linewidth=0.4, label="stratum-only")
    # NOTE: the "sign_flipped" category is structurally 0 across every cohort,
    # so it is intentionally NOT drawn (dead encoding). See caption.

    # Per-bar totals
    tops = in_both + p_only + s_only
    for xi, t in zip(x, tops):
        ax.text(xi, t + max(tops) * 0.012, f"n={int(t)}",
                ha="center", va="bottom", fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels([COHORT_SHORT[c] for c in df["cohort"]],
                       rotation=20, ha="right")
    ax.set_ylabel("Edge count (FDR-passing primary)")

    handles = [
        Patch(facecolor=CAT_COLORS["in_both"], edgecolor="black",
              linewidth=0.4, label="in both"),
        Patch(facecolor=CAT_COLORS["pooled_only"], edgecolor="black",
              linewidth=0.4, label="pooled-only (Simpson)"),
        Patch(facecolor=CAT_COLORS["stratum_only"], edgecolor="black",
              linewidth=0.4, label="stratum-only (masked)"),
    ]
    ax.legend(handles=handles, loc="center left",
              bbox_to_anchor=(1.02, 0.5),
              fontsize=6.5, frameon=False)

    # Totals annotation block (sign-flipped = 0 reported as a fact, not a bar).
    total_txt = (
        f"6-cohort totals:\n"
        f"  pooled-only : {totals['pooled_only']:,}\n"
        f"  stratum-only: {totals['stratum_only']:,}\n"
        f"  sign-flipped: {totals['sign_flipped']:,} (none)"
    )
    ax.text(1.02, 0.10, total_txt, transform=ax.transAxes,
            fontsize=6.2, va="bottom", ha="left",
            family="monospace", color="#333")

    panel_label(ax, "a", x=-0.08, y=1.04)

    out = SUPP_DIR / "supp_fig_s5_pooled_vs_stratified"
    save(fig, out)
    print(f"Supp Fig S5 written to {out}")


if __name__ == "__main__":
    main()
