"""Fig 8 — DIABLO selected features per cohort (Yachida CRC, Franzosa IBD, Wang ESRD)."""
from __future__ import annotations

import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v10_common import (
    set_style, save, FIG_DIR, STAGE9_DIABLO, italic_species,
)

PANELS = [
    ("YACHIDA_CRC_2019",  "Yachida CRC"),
    ("FRANZOSA_IBD_2019", "Franzosa IBD"),
    ("WANG_ESRD_2020",    "Wang ESRD"),
]


def clean_metabolite(name: str) -> str:
    n = re.sub(r"^M__[A-Z]+_", "", name)
    n = n.replace("_", " ")
    return n


def clean_microbe(name: str) -> str:
    n = re.sub(r"^T__", "", name)
    return n


def main():
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 8),
                             gridspec_kw={"wspace": 0.55})

    for ax, (cohort, short) in zip(axes, PANELS):
        feats = pd.read_csv(STAGE9_DIABLO / cohort / "selected_features.tsv",
                            sep="\t")
        summary = pd.read_csv(STAGE9_DIABLO / cohort / "summary.tsv",
                              sep="\t")
        # Component 1 only
        f1 = feats[feats["comp"] == 1].copy()
        f1 = f1.sort_values("loading", ascending=True).reset_index(drop=True)

        y = np.arange(len(f1))
        # color by block
        colors = ["#1f77b4" if b == "microbe" else "#d62728" for b in f1["block"]]
        ax.barh(y, f1["loading"], color=colors, edgecolor="black", linewidth=0.4)
        ax.axvline(0, color="#888", linewidth=0.7)
        labels = []
        for _, r in f1.iterrows():
            if r["block"] == "microbe":
                labels.append(italic_species(clean_microbe(r["feature"])))
            else:
                labels.append(clean_metabolite(r["feature"]))
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_xlabel("DIABLO loading (component 1)")
        # AUROC + perm p annotation
        c1 = summary[summary["comp"] == 1].iloc[0]
        ax.set_title(
            f"{short}\nCV-AUROC = {c1['cv_auc']:.3f}  "
            f"(perm p = {c1['perm_p']:.2g}, n_perm = {int(c1['n_perm_used'])})",
            fontweight="bold", loc="left",
        )

    # legend
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#1f77b4", label="microbe"),
               Patch(facecolor="#d62728", label="metabolite")]
    axes[-1].legend(handles=handles, loc="lower right", fontsize=8)

    fig.suptitle("Fig 8 — DIABLO-selected microbiome × metabolite features (component 1)",
                 x=0.06, ha="left", fontsize=12, fontweight="bold")
    save(fig, FIG_DIR / "fig8_diablo_features")
    print("Fig 8 written.")


if __name__ == "__main__":
    main()
