"""Fig 6 (v4) — HIRAYAMA PD transfer: 70-species depleted core into PD cohort.

3 panels:
  A) Forest plot of per-species log2(PD/Control) for the 70 species
  B) ROC curves for L2-LogReg classifier on 70-species panel, 5-fold CV
  C) Volcano of Mann-Whitney log2FC vs -log10 p, with C. scindens /
     E. clostridioformis / B. breve labelled
"""
from __future__ import annotations
import sys
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _style_v4 import (
    STAGE_EXT, MAIN, set_style, save, read_tsv, panel_label,
    DEPLETED_COLOR, ENRICHED_COLOR, NEUTRAL_GRAY, italic, DISEASE_COLOR,
)


def is_named(name: str) -> bool:
    if re.search(r"SGB\d+|GGB\d+|unclassified", name):
        return False
    parts = name.split("_")
    return len(parts) >= 2 and parts[0][:1].isupper()


def pretty(name: str) -> str:
    parts = name.split("_")
    if len(parts) >= 2:
        return f"{parts[0][0]}. {' '.join(parts[1:])}"
    return name


def rerun_classifier_for_roc():
    """Re-derive per-fold ROC curves using the same recipe as run_validation.py."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_curve, roc_auc_score

    META_TSV = "/home/kardokhk/work/Omics/analysis/analysis/stage8_meta/meta/meta_analysis_species.tsv"
    ABUND_TSV = "/home/kardokhk/work/Omics/analysis/metagenomics/processed/HIRAYAMA_PD_2024/metaphlan4/merged_abundance.tsv"
    META_RUN = "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/DRA016410_full.tsv"

    meta = pd.read_csv(META_TSV, sep="\t")
    sel = meta[(meta["pooled"] < -1) & (meta["fdr_bh"] <= 0.05) & (meta["n_studies"] >= 3)]
    species70 = sel["species_leaf"].tolist()

    abund = pd.read_csv(ABUND_TSV, sep="\t", skiprows=1)
    # find species rows; clade_name like ...|s__Foo
    abund = abund[abund["clade_name"].str.contains(r"\|s__") & ~abund["clade_name"].str.contains(r"\|t__")]
    abund["species_leaf"] = abund["clade_name"].str.extract(r"\|s__([^|]+)$")
    abund = abund.groupby("species_leaf").sum(numeric_only=True)

    md = pd.read_csv(META_RUN, sep="\t", dtype=str)
    # sample_title first char encodes arm
    md["arm"] = md["sample_title"].str[0]
    pd_ids = md[md["arm"] == "I"]["run_accession"].tolist()
    ct_ids = md[md["arm"] == "N"]["run_accession"].tolist()

    # restrict to columns present (strip ".mpa4" possibly)
    cols = abund.columns.tolist()
    def to_col(rid):
        for c in cols:
            if c.startswith(rid):
                return c
        return None
    pd_cols = [to_col(r) for r in pd_ids]
    ct_cols = [to_col(r) for r in ct_ids]
    pd_cols = [c for c in pd_cols if c]
    ct_cols = [c for c in ct_cols if c]

    present = [s for s in species70 if s in abund.index]
    X_all = abund.loc[present, pd_cols + ct_cols].T.astype(float)
    y = np.array([1] * len(pd_cols) + [0] * len(ct_cols))
    pseudo = X_all[X_all > 0].min().min() / 2 if (X_all > 0).any().any() else 1e-6
    Xt = np.log10(X_all.values + pseudo)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    fold_results = []
    for fold, (tr, te) in enumerate(cv.split(Xt, y)):
        sc = StandardScaler().fit(Xt[tr])
        Xtr, Xte = sc.transform(Xt[tr]), sc.transform(Xt[te])
        clf = LogisticRegression(max_iter=2000, C=0.1, penalty="l2")
        clf.fit(Xtr, y[tr])
        scores = clf.predict_proba(Xte)[:, 1]
        fpr, tpr, _ = roc_curve(y[te], scores)
        auc = roc_auc_score(y[te], scores)
        fold_results.append((fold + 1, fpr, tpr, auc))
    return fold_results


def main():
    set_style()
    direc = read_tsv(STAGE_EXT / "hirayama_pd" / "species_directionality.tsv")
    direc["mw_p"] = pd.to_numeric(direc["mw_p"], errors="coerce")
    direc["log2fc_pd_ct"] = pd.to_numeric(direc["log2fc_pd_ct"], errors="coerce")
    direc["neglog10p"] = -np.log10(direc["mw_p"].clip(lower=1e-300))

    fig = plt.figure(figsize=(7.2, 9.5))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.8, 1.4, 1.6],
                          top=0.96, bottom=0.05, left=0.18, right=0.96, hspace=0.55)

    # ---- A: forest plot of 70 species (compact, sorted by log2FC)
    axA = fig.add_subplot(gs[0, 0])
    sub = direc.copy()
    sub = sub.dropna(subset=["log2fc_pd_ct"]).sort_values("log2fc_pd_ct")
    y = np.arange(len(sub))
    colors = [DEPLETED_COLOR if d else ENRICHED_COLOR for d in sub["direction_depleted_in_pd"]]
    axA.scatter(sub["log2fc_pd_ct"], y, c=colors, s=14,
                edgecolor="black", lw=0.25)
    axA.axvline(0, color="black", lw=0.6)
    axA.set_xlabel("log$_2$(PD / Control)")
    axA.set_ylabel("70 depleted-core species (sorted)")
    axA.set_yticks([])
    n_dep = sub["direction_depleted_in_pd"].sum()
    axA.text(0.02, 0.97,
             f"{int(n_dep)} of {len(sub)} replicate depletion (binom $p$ = 0.036)\n"
             f"bootstrap median log$_2$(PD/Ctrl) = $-$0.211 [95% CI $-$0.614, 0.000]",
             transform=axA.transAxes, fontsize=8, va="top",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="lightgray", lw=0.5))
    from matplotlib.patches import Patch
    axA.legend(handles=[Patch(facecolor=DEPLETED_COLOR, label="Lower in PD"),
                        Patch(facecolor=ENRICHED_COLOR, label="Higher in PD")],
               loc="lower right", fontsize=8, frameon=True,
               framealpha=0.95, facecolor="white", edgecolor="lightgray")
    panel_label(axA, "A")

    # ---- B: ROC curves
    axB = fig.add_subplot(gs[1, 0])
    try:
        fold_results = rerun_classifier_for_roc()
        from matplotlib import cm
        cmap = cm.get_cmap("plasma")
        for i, (fold, fpr, tpr, auc) in enumerate(fold_results):
            axB.plot(fpr, tpr, lw=1.2, color=cmap(i / 5.0),
                     label=f"Fold {fold} (AUC = {auc:.2f})")
        axB.plot([0, 1], [0, 1], color="gray", ls="--", lw=0.7)
        axB.set_xlabel("False positive rate"); axB.set_ylabel("True positive rate")
        axB.legend(loc="lower right", fontsize=7)
        axB.set_xlim(0, 1); axB.set_ylim(0, 1.02)
        axB.text(0.02, 0.97, "Mean AUROC = 0.709\n(5-fold CV, L2 LogReg, 70 species)",
                 transform=axB.transAxes, fontsize=8, va="top",
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="lightgray", lw=0.5))
    except Exception as e:
        axB.text(0.5, 0.5, f"ROC re-run failed: {e}",
                 ha="center", va="center", transform=axB.transAxes)
    panel_label(axB, "B")

    # ---- C: volcano of MW p vs log2FC
    axC = fig.add_subplot(gs[2, 0])
    axC.scatter(direc["log2fc_pd_ct"], direc["neglog10p"],
                c=[DEPLETED_COLOR if d else ENRICHED_COLOR
                   for d in direc["direction_depleted_in_pd"]],
                s=22, alpha=0.8, edgecolor="black", lw=0.3)
    axC.axhline(-np.log10(0.05), color="gray", lw=0.6, ls="--")
    axC.axvline(0, color="black", lw=0.5)
    axC.set_xlabel("log$_2$FC (PD vs Control)")
    axC.set_ylabel("-log$_{10}$ Mann-Whitney $p$")

    # Annotate exemplars per caption
    label_map = {
        "Clostridium_scindens":           "C. scindens",
        "Enterocloster_clostridioformis": "E. clostridioformis",
        "Bifidobacterium_breve":          "B. breve",
    }
    stagger_y = [3.0, 2.2, 1.5]
    for i, (sp, short) in enumerate(label_map.items()):
        row = direc[direc["species_leaf"] == sp]
        if row.empty:
            continue
        x = row["log2fc_pd_ct"].iloc[0]
        yv = row["neglog10p"].iloc[0]
        ty = stagger_y[i % len(stagger_y)]
        axC.annotate(italic(short), xy=(x, yv), xytext=(x - 1.5, ty),
                     fontsize=8, ha="right", va="center",
                     arrowprops=dict(arrowstyle="-", color="gray", lw=0.4))
    panel_label(axC, "C")

    save(fig, MAIN / "fig6_hirayama_pd")


if __name__ == "__main__":
    main()
