#!/usr/bin/env python
"""For each of the 7 validation cohorts, emit:
  per_species_stats.tsv  (renamed/extended species_directionality.tsv with BH-FDR)
  classifier_results.tsv (AUROC + per-fold)
  sum_depletion_score.tsv (per-sample sum-depletion score)
  summary.json (results.json)
  1-page PDF: volcano + AUROC bar + sum-depletion violin

Reuses results.json + species_directionality.tsv already written by run_validation.
For HIRAYAMA cohort, adapts column names (mean_pd/mean_ct -> mean_case/mean_ctrl).
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import false_discovery_control
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import load_species70, load_abund

STAGE = "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation"

COHORTS = [
    # (short_dir, display, disease_color, abund_path, metadata_loader)
    ("hirayama_pd", "Hirayama (PD)",   "#4363d8", "HIRAYAMA_PD_2024"),
    ("zeller_crc",  "Zeller (CRC)",    "#e6194b", "ZELLER_CRC_2014"),
    ("wallen_pd",   "Wallen (PD)",     "#4363d8", "WALLEN_PD_2022"),
    ("karlsson_t2d","Karlsson (T2D)",  "#f58231", "KARLSSON_T2D_2013"),
    ("heq_cd",      "HeQ (pCD)",       "#3cb44b", "HEQ_CD_2017"),
    ("imsms_ms",    "iMSMS (MS)",      "#911eb4", "IMSMS_MS_2022"),
    ("zhuf_scz",    "ZhuF (SCZ)",      "#46f0f0", "ZHUF_SCZ_2020"),
]


def get_case_ctrl_ids(short_dir):
    if short_dir == "hirayama_pd":
        md = pd.read_csv("/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/DRA016410_full.tsv",
                         sep="\t", dtype=str)
        def g(t):
            if t.startswith("I-"): return "case"
            if t.startswith("N-"): return "ctrl"
            return "other"
        md["g"] = md["sample_title"].map(g)
        return (md.loc[md["g"]=="case","run_accession"].astype(str).tolist(),
                md.loc[md["g"]=="ctrl","run_accession"].astype(str).tolist())
    if short_dir == "zeller_crc":
        md = pd.read_csv("/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/ZELLER_CRC_2014/ZELLER_CRC_2014_metadata.tsv", sep="\t", dtype=str)
        return (md.loc[md["Study.Group"]=="CRC","run_accession"].astype(str).tolist(),
                md.loc[md["Study.Group"]=="Control","run_accession"].astype(str).tolist())
    if short_dir == "wallen_pd":
        md = pd.read_csv("/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/WALLEN_PD_2022/WALLEN_PD_2022_metadata.tsv", sep="\t", dtype=str)
        return (md.loc[md["Study.Group"]=="PD","run_accession"].astype(str).tolist(),
                md.loc[md["Study.Group"]=="Control","run_accession"].astype(str).tolist())
    if short_dir == "karlsson_t2d":
        md = pd.read_csv("/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/KARLSSON_T2D_2013/KARLSSON_T2D_2013_metadata.tsv", sep="\t", dtype=str)
        return (md.loc[md["Study.Group"]=="T2D","run_accession"].astype(str).tolist(),
                md.loc[md["Study.Group"]=="Control","run_accession"].astype(str).tolist())
    if short_dir == "heq_cd":
        md = pd.read_csv("/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/HEQ_CD_2017/metadata.tsv", sep="\t", dtype={"Sample":str})
        return (md.loc[md["Study_Group"]=="CD","run_accession"].astype(str).tolist(),
                md.loc[md["Study_Group"]=="Control","run_accession"].astype(str).tolist())
    if short_dir == "imsms_ms":
        md = pd.read_csv("/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/IMSMS_MS_2022/metadata.tsv", sep="\t", dtype={"Sample":str})
        return (md.loc[md["Study_Group"]=="MS","run_accession"].astype(str).tolist(),
                md.loc[md["Study_Group"]=="Control","run_accession"].astype(str).tolist())
    if short_dir == "zhuf_scz":
        md = pd.read_csv("/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/ZHUF_SCZ_2020/metadata.tsv", sep="\t", dtype={"Sample":str})
        return (md.loc[md["Study_Group"]=="SCZ","run_accession"].astype(str).tolist(),
                md.loc[md["Study_Group"]=="Control","run_accession"].astype(str).tolist())
    raise ValueError(short_dir)


def load_directionality_normalized(short_dir):
    p = os.path.join(STAGE, short_dir, "species_directionality.tsv")
    df = pd.read_csv(p, sep="\t")
    if "direction_depleted_in_pd" in df.columns:
        df = df.rename(columns={
            "direction_depleted_in_pd": "direction_depleted_in_case",
            "in_hirayama": "in_cohort",
            "mean_pd": "mean_case", "mean_ct": "mean_ctrl",
            "median_pd": "median_case", "median_ct": "median_ctrl",
            "prev_pd": "prev_case", "prev_ct": "prev_ctrl",
            "log2fc_pd_ct": "log2fc_case_ctrl",
        })
    return df


species70 = load_species70()
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
                     "font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


for short_dir, display, color, processed_dir in COHORTS:
    outdir = os.path.join(STAGE, short_dir)
    abund_path = f"/home/kardokhk/work/Omics/analysis/metagenomics/processed/{processed_dir}/metaphlan4/merged_abundance.tsv"
    print(f"\n=== {display} ({short_dir}) ===", flush=True)

    # 1. per_species_stats.tsv: directionality + BH-FDR on mw_p (within cohort, observed species only)
    direc = load_directionality_normalized(short_dir)
    obs_mask = direc["in_cohort"].astype(bool) & ((direc["mean_case"].fillna(0) + direc["mean_ctrl"].fillna(0)) > 0) & direc["mw_p"].notna()
    direc["mw_fdr_bh"] = np.nan
    if obs_mask.sum() > 0:
        direc.loc[obs_mask, "mw_fdr_bh"] = false_discovery_control(direc.loc[obs_mask, "mw_p"].values, method="bh")
    direc["cohort"] = short_dir
    direc.to_csv(os.path.join(outdir, "per_species_stats.tsv"), sep="\t", index=False)

    # 2. load abundance for AUROC + sum-depletion-score
    sp_rows, _ = load_abund(abund_path)
    case_ids, ctrl_ids = get_case_ctrl_ids(short_dir)
    case_ids = [s for s in case_ids if s in sp_rows.columns]
    ctrl_ids = [s for s in ctrl_ids if s in sp_rows.columns]
    X_cols = [s for s in species70 if s in sp_rows.index]
    X = sp_rows.loc[X_cols, case_ids + ctrl_ids].T.astype(float)
    y = np.array([1]*len(case_ids) + [0]*len(ctrl_ids))
    pseudo = X.values[X.values > 0].min() / 2 if (X.values > 0).any() else 1e-6
    Xt = np.log10(X.values + pseudo)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    aucs_full, aucs_score = [], []
    for tr, te in cv.split(Xt, y):
        sc = StandardScaler().fit(Xt[tr])
        Xtr, Xte = sc.transform(Xt[tr]), sc.transform(Xt[te])
        clf = LogisticRegression(max_iter=2000, C=0.1, penalty="l2").fit(Xtr, y[tr])
        aucs_full.append(roc_auc_score(y[te], clf.predict_proba(Xte)[:,1]))
        aucs_score.append(roc_auc_score(y[te], -Xte.sum(axis=1)))

    pd.DataFrame({
        "fold": list(range(1,6)) + ["mean"],
        "auroc_l2_lr": aucs_full + [float(np.mean(aucs_full))],
        "auroc_sum_depletion": aucs_score + [float(np.mean(aucs_score))],
    }).to_csv(os.path.join(outdir, "classifier_results.tsv"), sep="\t", index=False)

    # 3. sum_depletion_score.tsv: per-sample z-sum-depletion score (lower = more depleted)
    sc_full = StandardScaler().fit(Xt)
    Xz = sc_full.transform(Xt)
    score = -Xz.sum(axis=1)
    samples = case_ids + ctrl_ids
    labels = ["case"]*len(case_ids) + ["ctrl"]*len(ctrl_ids)
    sds = pd.DataFrame({"Sample": samples, "group": labels, "sum_depletion_score": score})
    sds.to_csv(os.path.join(outdir, "sum_depletion_score.tsv"), sep="\t", index=False)

    # 4. summary.json (copy results.json)
    with open(os.path.join(outdir, "results.json")) as fh:
        r = json.load(fh)
    # normalize hirayama
    if "n_pd" in r:
        r = {**r,
             "cohort": "HIRAYAMA_PD_2024", "disease": "PD",
             "case_label": "PD", "ctrl_label": "Control",
             "n_case": r["n_pd"], "n_control": r["n_control"],
             "k_directionally_consistent": r["n_directionally_depleted_in_pd"],
             "binomial_one_sided_p_gt_0.5": r["binom_one_sided_p_gt_0.5"],
             "bootstrap_median_log2fc": r["median_log2_pd_over_ct"],
             "bootstrap_ci_lo": r["ci95_lo"], "bootstrap_ci_hi": r["ci95_hi"],
             "bootstrap_p_median_lfc_vs_0": r["bootstrap_p_median_lfc_vs_0"],
             "classifier_auroc_l2_lr_cv5": r["auroc_l2_lr_cv5"],
             "sum_score_auroc_cv5": r["auroc_sign_constrained_cv5"],
             "classifier_auroc_per_fold": ";".join(f"{a:.4f}" for a in aucs_full),
             "sum_score_auroc_per_fold": ";".join(f"{a:.4f}" for a in aucs_score),
        }
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump(r, fh, indent=2, default=float)

    # 5. 1-page PDF: volcano (lfc vs -log10 p) + AUROC bar + sum-depletion violin
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    # volcano (only observed species)
    obs = direc[obs_mask].copy()
    ax = axes[0]
    x = obs["log2fc_case_ctrl"].values
    yv = -np.log10(obs["mw_p"].clip(lower=1e-30).values)
    sig = obs["mw_fdr_bh"] < 0.10
    ax.scatter(x[~sig.values], yv[~sig.values], s=14, color="#cccccc", edgecolor="none", alpha=0.7)
    ax.scatter(x[sig.values],  yv[sig.values],  s=22, color=color, edgecolor="black", linewidth=0.4)
    ax.axvline(0, color="grey", linestyle="--", linewidth=0.6)
    ax.set_xlabel("log2(case / control)"); ax.set_ylabel("-log10(MW p)")
    ax.set_title(f"A. Volcano ({len(obs)} obs of 70)")

    # AUROC bar
    ax = axes[1]
    ax.bar([0,1], [float(np.mean(aucs_full)), float(np.mean(aucs_score))],
           color=[color, "#888888"], edgecolor="black", linewidth=0.6)
    for i, vec in enumerate([aucs_full, aucs_score]):
        ax.scatter([i]*5, vec, color="black", s=14, zorder=5)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.6)
    ax.set_xticks([0,1]); ax.set_xticklabels(["L2 LR (70sp)", "sum-depl"])
    ax.set_ylabel("AUROC (5-fold CV)"); ax.set_ylim(0, 1.05)
    ax.set_title(f"B. AUROC")

    # sum-depletion violin
    ax = axes[2]
    case_scores = score[:len(case_ids)]
    ctrl_scores = score[len(case_ids):]
    parts = ax.violinplot([ctrl_scores, case_scores], showmedians=True, widths=0.7)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(["#888888", color][i]); pc.set_alpha(0.75); pc.set_edgecolor("black")
    ax.set_xticks([1,2]); ax.set_xticklabels(["Control", r["case_label"]])
    ax.set_ylabel("Sum-depletion score (higher = more depleted)")
    ax.set_title("C. Sum-depletion score")

    fig.suptitle(f"{display}  n_case={len(case_ids)}  n_ctrl={len(ctrl_ids)}", fontsize=10, y=1.03)
    fig.tight_layout()
    out_stem = os.path.join(outdir, f"validation_{short_dir}")
    fig.savefig(out_stem + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_stem}.pdf  AUROC_L2={np.mean(aucs_full):.3f}  AUROC_sumdep={np.mean(aucs_score):.3f}")
