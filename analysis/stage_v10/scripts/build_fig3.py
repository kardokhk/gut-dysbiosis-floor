"""Fig 3 — Forest plot of named depleted commensals from the discovery core."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v10_common import set_style, save, FIG_DIR, STAGE_V10, italic_species


def main():
    set_style()

    df = pd.read_csv(STAGE_V10 / "discovery_core.tsv", sep="\t")
    # All discovery_core entries are case-depleted (coef < 0); take top 20 named
    df["abs_coef"] = df["coef"].abs()
    named = df[~df["species"].str.contains(
        "unclassified|SGB|bacterium", case=False, regex=True)].copy()
    top = named.sort_values("abs_coef", ascending=False).head(20).copy()
    top = top.sort_values("coef", ascending=True).reset_index(drop=True)
    # 95% CI
    top["lo"] = top["coef"] - 1.96 * top["stderr"]
    top["hi"] = top["coef"] + 1.96 * top["stderr"]

    fig, (ax, ax_side) = plt.subplots(
        1, 2, figsize=(11, 8),
        gridspec_kw={"width_ratios": [3.2, 1.3], "wspace": 0.02},
    )

    y = np.arange(len(top))
    ax.errorbar(top["coef"], y, xerr=[top["coef"] - top["lo"],
                                      top["hi"] - top["coef"]],
                fmt="o", color="#2166ac", ecolor="#2166ac",
                markersize=6, capsize=2, linewidth=1.0, markeredgecolor="black",
                markeredgewidth=0.4)
    ax.axvline(0, color="#888", linestyle=":", linewidth=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([italic_species(s) for s in top["species"]], fontsize=8.5)
    ax.set_xlabel("MaAsLin2 disease coefficient (CLR; 95% CI)")
    ax.set_title("Fig 3 — Top 20 named case-depleted commensals "
                 "of the discovery core",
                 fontweight="bold", loc="left")
    ax.set_xlim(min(top["lo"]) - 0.1, 0.1)

    # Side panel: k (n_studies prevalence proxy), prevalence, q
    ax_side.set_xlim(0, 1)
    ax_side.set_ylim(-0.5, len(top) - 0.5)
    ax_side.set_yticks([])
    ax_side.set_xticks([])
    for sp in ax_side.spines.values():
        sp.set_visible(False)
    # header
    ax_side.text(0.0, len(top) - 0.5 + 0.4, "prev.",
                 fontsize=8, fontweight="bold", ha="left")
    ax_side.text(0.45, len(top) - 0.5 + 0.4, "N",
                 fontsize=8, fontweight="bold", ha="left")
    ax_side.text(0.75, len(top) - 0.5 + 0.4, "q",
                 fontsize=8, fontweight="bold", ha="left")
    for i, r in top.iterrows():
        q = r["q"]
        q_str = f"{q:.1e}" if q < 1e-3 else f"{q:.3f}"
        ax_side.text(0.0, i, f"{r['prevalence_overall']*100:.1f}%",
                     fontsize=8, va="center")
        ax_side.text(0.45, i, f"{int(r['n_studies'])}",
                     fontsize=8, va="center")
        ax_side.text(0.75, i, q_str, fontsize=8, va="center")

    fig.text(0.02, 0.02,
             "Mixed-effects MaAsLin2 on MMUPHin-adjusted CLR, "
             "6 discovery cohorts pooled (n = 1,649 samples; "
             "named species shown — unclassified taxa and SGB-only "
             "entries omitted for label legibility).",
             fontsize=7, color="#555")
    save(fig, FIG_DIR / "fig3_discovery_forest")
    print("Fig 3 written.")


if __name__ == "__main__":
    main()
