"""Fig 2 — Volcano of the 142-species discovery core."""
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

    df = pd.read_csv(STAGE_V10 / "discovery_maaslin" / "all_results.tsv", sep="\t")
    df = df[df["value"] == "Case"].copy()
    df["nlogq"] = -np.log10(df["qval"].clip(lower=1e-30))

    q_cutoff = 0.05
    sig = df["qval"] <= q_cutoff
    case_dep = sig & (df["coef"] < 0)
    case_enr = sig & (df["coef"] > 0)
    ns = ~sig

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(df.loc[ns, "coef"], df.loc[ns, "nlogq"], s=14,
               color="#cccccc", edgecolor="none", alpha=0.7, label="ns")
    ax.scatter(df.loc[case_enr, "coef"], df.loc[case_enr, "nlogq"], s=22,
               color="#d6604d", edgecolor="black", linewidth=0.3,
               label=f"case-enriched (q ≤ 0.05, n={int(case_enr.sum())})")
    ax.scatter(df.loc[case_dep, "coef"], df.loc[case_dep, "nlogq"], s=22,
               color="#2166ac", edgecolor="black", linewidth=0.3,
               label=f"case-depleted (q ≤ 0.05, n={int(case_dep.sum())})")

    ax.axhline(-np.log10(q_cutoff), ls="--", color="#444", linewidth=0.8)
    ax.text(ax.get_xlim()[1], -np.log10(q_cutoff) + 0.15,
            "BH q = 0.05", fontsize=7, ha="right", color="#444")
    ax.axvline(0, ls=":", color="#999", linewidth=0.6)

    # Label top ~15 named case-depleted species by |coef|, excluding
    # cryptic SGB / unclassified placeholders for legibility
    dep = df[case_dep].copy()
    dep["abs_coef"] = dep["coef"].abs()
    named = dep[~dep["feature"].str.contains("unclassified|SGB|bacterium",
                                             case=False, regex=True)]
    label_top = named.sort_values("abs_coef", ascending=False).head(15)

    for _, r in label_top.iterrows():
        ax.annotate(
            italic_species(r["feature"]),
            xy=(r["coef"], r["nlogq"]),
            xytext=(r["coef"] - 0.15, r["nlogq"] + 0.5),
            fontsize=7, ha="right",
            arrowprops=dict(arrowstyle="-", color="#444", linewidth=0.4),
        )

    ax.set_xlabel("MaAsLin2 disease coefficient (CLR; negative = case-depleted)")
    ax.set_ylabel("−log10(BH q)")
    ax.set_title("Fig 2 — 142-species discovery core volcano",
                 fontweight="bold", loc="left")
    ax.legend(loc="upper right", fontsize=8)
    ax.text(
        0.02, 0.98,
        "142 species at BH-q ≤ 0.05, all case-depleted\n"
        "MaAsLin2 mixed model on MMUPHin-adjusted CLR\n"
        "6 discovery cohorts pooled (n = 1,649 samples)",
        transform=ax.transAxes, va="top", ha="left", fontsize=8,
        bbox=dict(facecolor="white", edgecolor="#bbb", boxstyle="round,pad=0.4"),
    )

    save(fig, FIG_DIR / "fig2_discovery_volcano")
    print("Fig 2 written.")


if __name__ == "__main__":
    main()
