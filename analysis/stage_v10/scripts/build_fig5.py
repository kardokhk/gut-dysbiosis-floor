"""Fig 5 — Cross-cohort edge concordance for the polyamine + choline + lysine cluster."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v10_common import (
    set_style, save, FIG_DIR, STAGE_V10, COHORT_COLOR, COHORT_SHORT,
    italic_species,
)


HIGHLIGHT = {
    ("Mediterraneibacter_faecis", "Putrescine"),
    ("Veillonella_atypica", "N-Acetylputrescine"),
    ("Streptococcus_mitis", "Choline"),
    ("Blautia_wexlerae", "L-Lysine"),
    ("Mogibacterium_diversum", "Dodecanedioic acid"),
}


def main():
    set_style()
    df = pd.read_csv(STAGE_V10 / "cross_cohort_edge_meta.tsv", sep="\t")
    df = df.copy()
    # Sort: highlights first, then by |rho_mean|
    df["is_highlight"] = df.apply(
        lambda r: (r["species_leaf"], r["CanonicalName"]) in HIGHLIGHT, axis=1)
    df["abs_rho"] = df["rho_mean"].abs()
    df = df.sort_values(["is_highlight", "abs_rho"],
                        ascending=[False, False]).reset_index(drop=True)

    n = len(df)
    fig, (ax, ax_q) = plt.subplots(
        1, 2, figsize=(13, 0.55 * n + 2.0),
        gridspec_kw={"width_ratios": [3.4, 1.0], "wspace": 0.02},
    )

    y_positions = np.arange(n)[::-1]
    ax.axvline(0, color="#888", linestyle=":", linewidth=0.7)

    labels = []
    for yi, (_, r) in zip(y_positions, df.iterrows()):
        cohorts = r["cohorts"].split(",")
        rhos = [float(x) for x in r["rhos"].split(",")]
        for c, rho in zip(cohorts, rhos):
            col = COHORT_COLOR.get(c, "#777")
            ax.scatter(rho, yi, s=90, color=col, edgecolor="black",
                       linewidth=0.5, zorder=3, alpha=0.95)
        # pooled mean as a black bar
        ax.scatter(r["rho_mean"], yi, marker="|", s=300, color="black",
                   linewidth=2.0, zorder=4)
        # connecting line
        ax.plot([min(rhos), max(rhos)], [yi, yi],
                color="#bbb", linewidth=0.8, zorder=1)
        label = f"{italic_species(r['species_leaf'])} × {r['CanonicalName']}"
        if r["is_highlight"]:
            label = "▶ " + label
        labels.append(label)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("per-cohort Spearman ρ  (•) and rho_mean (|)")
    ax.set_title("Fig 5 — Cross-cohort edges with concordant ρ in ≥ 2 cohorts",
                 fontweight="bold", loc="left")

    cohort_handles = []
    seen = set()
    for s in df["cohorts"]:
        for c in s.split(","):
            if c not in seen:
                seen.add(c)
                cohort_handles.append(Patch(facecolor=COHORT_COLOR.get(c, "#777"),
                                            edgecolor="black", label=COHORT_SHORT.get(c, c)))
    cohort_handles.append(Patch(facecolor="black", label="rho_mean"))
    ax.legend(handles=cohort_handles, loc="lower left",
              bbox_to_anchor=(0.0, -0.18), ncol=len(cohort_handles),
              fontsize=8, frameon=False)
    ax.set_xlim(df[["rho_mean"]].min().min() - 0.2,
                df[["rho_mean"]].max().max() + 0.2)

    # ---- DL pooled q column ----
    ax_q.set_xlim(0, 1)
    ax_q.set_ylim(ax.get_ylim())
    ax_q.set_yticks([])
    for sp in ax_q.spines.values():
        sp.set_visible(False)
    ax_q.set_xticks([])
    ax_q.text(0.0, max(y_positions) + 0.6, "n_cohorts",
              fontsize=8, fontweight="bold", ha="left")
    ax_q.text(0.35, max(y_positions) + 0.6, "DL pooled q",
              fontsize=8, fontweight="bold", ha="left")
    ax_q.text(0.75, max(y_positions) + 0.6, "sign concord.",
              fontsize=8, fontweight="bold", ha="left")
    for yi, (_, r) in zip(y_positions, df.iterrows()):
        q = r["dl_q"]
        qstr = f"{q:.1e}" if q < 1e-3 else f"{q:.3g}"
        ax_q.text(0.0, yi, f"{int(r['n_cohorts'])}", va="center", fontsize=8)
        ax_q.text(0.35, yi, qstr, va="center", fontsize=8)
        ax_q.text(0.75, yi, f"{r['sign_concordance']:.0%}",
                  va="center", fontsize=8)

    fig.text(0.02, 0.01,
             "10 species×metabolite edges reproducible in ≥ 2 cohorts (sign-concordant); "
             "DL random-effects q ≤ 0.05 for all 10. Cohort palette matches Fig 1.",
             fontsize=7, color="#555")
    save(fig, FIG_DIR / "fig5_cross_cohort_edge_concordance")
    print("Fig 5 written.")


if __name__ == "__main__":
    main()
