"""S4 (v4) — DIABLO selected-features heatmap per cohort.

For each cohort: heatmap (microbe + metabolite features) x component, coloured
by loading sign and magnitude. ncomp=2 fits; show comp 1 here.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    STAGE9_DIABLO, SUPP, set_style, save, read_tsv, panel_label,
    italic, COHORT_SHORT, COHORT_COLOR, cohort_label,
)

COHORTS_DIABLO = ["YACHIDA_CRC_2019", "FRANZOSA_IBD_2019", "WANG_ESRD_2020"]


def clean_metab(name: str) -> str:
    n = name.split("__", 1)[-1]
    for s in ["YAC_", "WAN_", "FRA_"]:
        n = n.replace(s, "")
    parts = n.split("_", 1)
    if parts[0].startswith("C") and parts[0][1:].isdigit() and len(parts) > 1:
        n = parts[1]
    return n.replace("_", " ")


def main():
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 7.5))
    for ax, c in zip(axes, COHORTS_DIABLO):
        df = read_tsv(STAGE9_DIABLO / c / "selected_features.tsv")
        df = df[df["comp"] == 1].copy()
        # microbe & metabolite features
        microbes = df[df["block"] == "microbe"].copy()
        metabs = df[df["block"] == "metabolite"].copy()
        # display labels (truncate long names)
        microbes["label"] = microbes["feature"].str.replace("^T__", "", regex=True).str[:40]
        metabs["label"] = metabs["feature"].apply(clean_metab).str[:40]

        labels = list(microbes["label"]) + list(metabs["label"])
        vals = list(microbes["loading"]) + list(metabs["loading"])
        kinds = ["m"] * len(microbes) + ["x"] * len(metabs)

        # plot horizontally
        order = np.argsort(vals)[::-1]
        labels = [labels[i] for i in order]
        vals = [vals[i] for i in order]
        kinds = [kinds[i] for i in order]

        y = np.arange(len(labels))
        colors = ["#1F6F8B" if v < 0 else "#E25822" for v in vals]
        ax.barh(y, vals, color=colors, edgecolor="black", lw=0.3)
        ax.axvline(0, color="black", lw=0.5)
        ax.set_yticks(y)
        # italicise microbes
        ytlabels = []
        for lab, kind in zip(labels, kinds):
            disp = lab.replace("_", " ")
            if kind == "m":
                ytlabels.append(italic(disp))
            else:
                ytlabels.append(disp)
        ax.set_yticklabels(ytlabels, fontsize=6.5)
        ax.invert_yaxis()
        ax.set_title(cohort_label(c), fontsize=10,
                     color=COHORT_COLOR[c], loc="left", fontweight="bold")
        ax.set_xlabel("Loading (comp 1)")
    fig.suptitle("DIABLO selected features (10 microbe + 10 metabolite per cohort, ncomp = 2 fit, comp = 1 shown)",
                 fontsize=10, y=1.01)
    fig.tight_layout()
    save(fig, SUPP / "figS4_diablo_features_heatmap")


if __name__ == "__main__":
    main()
