"""S4 — MintTea module AUROCs: true module(s) vs shuffled-label null distribution."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import COHORT_SHORT, STAGE9, SUPP, log_done, read_tsv, save, set_style


COHORTS = ["YACHIDA_CRC_2019", "FRANZOSA_IBD_2019", "WANG_ESRD_2020"]


def main():
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, cohort in zip(axes, COHORTS):
        df = read_tsv(STAGE9 / "minttea" / cohort / "summary_module_aucs.tsv")
        true_v = df[df["run"] == "true"]["mean_module_auc"].to_numpy()
        shuf_v = df[df["run"] != "true"]["mean_module_auc"].to_numpy()
        ax.hist(shuf_v, bins=20, color="lightgrey", edgecolor="black", linewidth=0.3,
                label="Shuffled labels (n=100)")
        for v in true_v:
            ax.axvline(v, color="#d62728", lw=2.0, label="True module" if v == true_v[0] else None)
        ax.set_xlabel("Mean module AUROC")
        if cohort == "YACHIDA_CRC_2019":
            ax.set_ylabel("Count")
        ax.set_title(COHORT_SHORT[cohort], fontweight="bold")
        ax.legend(fontsize=7, loc="upper left")
        # annotate empirical p
        for v in true_v:
            emp_p = ((shuf_v >= v).sum() + 1) / (len(shuf_v) + 1)
            ax.text(v, ax.get_ylim()[1] * 0.85,
                    f"AUC={v:.3f}\np={emp_p:.3f}",
                    color="#d62728", fontsize=7, ha="left",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.6))

    fig.suptitle("Supplementary Fig S4 | MintTea cross-view module AUROC vs shuffled-label null",
                 fontsize=11, fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, SUPP / "figS4_minttea_aucs")
    log_done("figS4_minttea_aucs", "ok")


if __name__ == "__main__":
    main()
