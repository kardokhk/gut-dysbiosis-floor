#!/usr/bin/env python
"""v8 scoping analyses to strengthen positive findings.

(A) 5-species nucleus L2 classifier per held-out cohort, 5-fold CV
(C) Per-sample 5-species CLR-mean nucleus score Mann-Whitney per cohort
(F) Direction-of-effect concordance for the 5-species nucleus (count of
    nucleus-depleted-in-case across 7 held-out cohorts)
(E) Discovery-cohort log2FC for the 5-species nucleus (already in
    core_consortium_revised consortium.tsv; report concisely)
"""
import os, json, sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, combine_pvalues
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import load_abund

OUT = "/home/kardokhk/work/Omics/analysis/analysis/stage_v8_scoping"
os.makedirs(OUT, exist_ok=True)

NUCLEUS = [
    "Pilosibacter_fragilis",
    "Waltera_acetigignens",
    "Roseburia_inulinivorans",
    "Blautia_massiliensis_ex_Durand_et_al_2017",
    "Clostridium_sp_AT4",
]

COHORTS = {
    "hirayama_pd": dict(
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/HIRAYAMA_PD_2024/metaphlan4/merged_abundance.tsv",
        meta_kind="hirayama"),
    "zeller_crc": dict(
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/ZELLER_CRC_2014/metaphlan4/merged_abundance.tsv",
        meta="/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/ZELLER_CRC_2014/ZELLER_CRC_2014_metadata.tsv",
        case_col="Study.Group", case_val="CRC", ctrl_val="Control"),
    "wallen_pd": dict(
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/WALLEN_PD_2022/metaphlan4/merged_abundance.tsv",
        meta="/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/WALLEN_PD_2022/WALLEN_PD_2022_metadata.tsv",
        case_col="Study.Group", case_val="PD", ctrl_val="Control"),
    "karlsson_t2d": dict(
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/KARLSSON_T2D_2013/metaphlan4/merged_abundance.tsv",
        meta="/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/KARLSSON_T2D_2013/KARLSSON_T2D_2013_metadata.tsv",
        case_col="Study.Group", case_val="T2D", ctrl_val="Control"),
    "heq_cd": dict(
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/HEQ_CD_2017/metaphlan4/merged_abundance.tsv",
        meta="/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/HEQ_CD_2017/metadata.tsv",
        case_col="Study_Group", case_val="CD", ctrl_val="Control"),
    "imsms_ms": dict(
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/IMSMS_MS_2022/metaphlan4/merged_abundance.tsv",
        meta="/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/IMSMS_MS_2022/metadata.tsv",
        case_col="Study_Group", case_val="MS", ctrl_val="Control"),
    "zhuf_scz": dict(
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/ZHUF_SCZ_2020/metaphlan4/merged_abundance.tsv",
        meta="/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/ZHUF_SCZ_2020/metadata.tsv",
        case_col="Study_Group", case_val="SCZ", ctrl_val="Control"),
}


def load_case_ctrl(cohort, info):
    if info.get("meta_kind") == "hirayama":
        md = pd.read_csv("/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/DRA016410_full.tsv",
                        sep="\t", dtype=str)
        md["g"] = md["sample_title"].map(lambda t: "PD" if t.startswith("I-") else ("Control" if t.startswith("N-") else "Other"))
        case = md.loc[md["g"] == "PD", "run_accession"].astype(str).tolist()
        ctrl = md.loc[md["g"] == "Control", "run_accession"].astype(str).tolist()
        return case, ctrl
    md = pd.read_csv(info["meta"], sep="\t", dtype=str)
    case = md.loc[md[info["case_col"]] == info["case_val"], "run_accession"].astype(str).tolist()
    ctrl = md.loc[md[info["case_col"]] == info["ctrl_val"], "run_accession"].astype(str).tolist()
    return case, ctrl


rows_classifier = []
rows_mw = []
rows_concordance = []
per_species_log2fc = {}

for cohort, info in COHORTS.items():
    print(f"\n=== {cohort} ===", flush=True)
    sp, samples = load_abund(info["abund"])
    case_ids, ctrl_ids = load_case_ctrl(cohort, info)
    case_ids = [s for s in case_ids if s in sp.columns]
    ctrl_ids = [s for s in ctrl_ids if s in sp.columns]
    print(f"  case={len(case_ids)}  ctrl={len(ctrl_ids)}", flush=True)

    present = [s for s in NUCLEUS if s in sp.index]
    print(f"  nucleus present: {len(present)}/5 -> {present}", flush=True)

    # Direction-of-effect per nucleus species (raw mean comparison)
    log2fcs = {}
    for s in NUCLEUS:
        if s not in sp.index:
            log2fcs[s] = np.nan
            continue
        a_c = sp.loc[s, case_ids].astype(float).values
        a_n = sp.loc[s, ctrl_ids].astype(float).values
        eps = 1e-6
        lfc = float(np.log2((a_c.mean() + eps) / (a_n.mean() + eps)))
        log2fcs[s] = lfc
    per_species_log2fc[cohort] = log2fcs

    # (A) L2 LR on the 5-species nucleus, 5-fold CV
    Xall = sp.loc[present, case_ids + ctrl_ids].T.astype(float)
    y = np.array([1] * len(case_ids) + [0] * len(ctrl_ids))
    pseudo = (Xall[Xall > 0].min().min() / 2) if (Xall > 0).any().any() else 1e-6
    Xt = np.log10(Xall.values + pseudo)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    aucs = []
    for tr, te in cv.split(Xt, y):
        sc = StandardScaler().fit(Xt[tr])
        Xtr, Xte = sc.transform(Xt[tr]), sc.transform(Xt[te])
        clf = LogisticRegression(max_iter=2000, C=0.1, penalty="l2")
        clf.fit(Xtr, y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(Xte)[:, 1]))
    auc5 = float(np.mean(aucs))

    # (C) Per-sample CLR-mean nucleus score (log10(x+pseudo) mean across present species)
    score = pd.Series(Xt.mean(axis=1), index=case_ids + ctrl_ids)
    s_case = score.iloc[: len(case_ids)].values
    s_ctrl = score.iloc[len(case_ids):].values
    # Disease should LOWER nucleus -> case < ctrl
    U, p_less = mannwhitneyu(s_case, s_ctrl, alternative="less")
    U2, p_two = mannwhitneyu(s_case, s_ctrl, alternative="two-sided")
    auroc_score = 1 - (U / (len(s_case) * len(s_ctrl)))  # AUROC of "lower score => case"
    rows_classifier.append(dict(cohort=cohort, n_case=len(case_ids), n_ctrl=len(ctrl_ids),
                                n_nucleus_present=len(present),
                                auroc_l2lr_5species_cv5=auc5,
                                fold_aucs=";".join(f"{a:.3f}" for a in aucs)))
    rows_mw.append(dict(cohort=cohort,
                        nucleus_score_mean_case=float(s_case.mean()),
                        nucleus_score_mean_ctrl=float(s_ctrl.mean()),
                        mw_p_one_sided_case_lt_ctrl=float(p_less),
                        mw_p_two_sided=float(p_two),
                        auroc_lower_eq_case=float(auroc_score),
                        n_species_in_score=len(present)))
    rows_concordance.append(dict(cohort=cohort,
                                 **{f"log2fc_{s}": log2fcs[s] for s in NUCLEUS},
                                 n_depleted_5=sum(1 for s in NUCLEUS if not np.isnan(log2fcs[s]) and log2fcs[s] < 0)))

df_clf = pd.DataFrame(rows_classifier)
df_mw = pd.DataFrame(rows_mw)
df_conc = pd.DataFrame(rows_concordance)

df_clf.to_csv(os.path.join(OUT, "nucleus5_classifier.tsv"), sep="\t", index=False)
df_mw.to_csv(os.path.join(OUT, "nucleus5_sample_score_mw.tsv"), sep="\t", index=False)
df_conc.to_csv(os.path.join(OUT, "nucleus5_concordance.tsv"), sep="\t", index=False)

# Per-species: in how many of 7 cohorts is each depleted (log2fc<0)?
per_sp_summary = []
for s in NUCLEUS:
    vals = [per_species_log2fc[c].get(s, np.nan) for c in COHORTS]
    n_dep = sum(1 for v in vals if not np.isnan(v) and v < 0)
    per_sp_summary.append(dict(species=s, n_cohorts_observed=sum(1 for v in vals if not np.isnan(v)),
                               n_cohorts_depleted=n_dep,
                               median_log2fc=float(np.nanmedian(vals)),
                               cohorts_log2fc=";".join(f"{c}:{per_species_log2fc[c].get(s, float('nan')):+.2f}" for c in COHORTS)))
pd.DataFrame(per_sp_summary).to_csv(os.path.join(OUT, "nucleus5_per_species_concordance.tsv"), sep="\t", index=False)

# Pooled summary statistic across nucleus: how many of 5 species deplete in >=5/7 cohorts?
# also: in how many cohorts do >=3/5 nucleus species deplete?
n_cohorts_with_majority_dep = sum(1 for r in rows_concordance if r["n_depleted_5"] >= 3)

summary = dict(
    n_cohorts=len(COHORTS),
    nucleus_size=5,
    classifier_AUROC_per_cohort={r["cohort"]: r["auroc_l2lr_5species_cv5"] for r in rows_classifier},
    classifier_mean_AUROC=float(df_clf["auroc_l2lr_5species_cv5"].mean()),
    classifier_n_cohorts_AUROC_gt_0p70=int((df_clf["auroc_l2lr_5species_cv5"] > 0.70).sum()),
    classifier_n_cohorts_AUROC_gt_0p60=int((df_clf["auroc_l2lr_5species_cv5"] > 0.60).sum()),
    mw_n_cohorts_p_one_sided_lt_0p05=int((df_mw["mw_p_one_sided_case_lt_ctrl"] < 0.05).sum()),
    mw_n_cohorts_p_two_sided_lt_0p05=int((df_mw["mw_p_two_sided"] < 0.05).sum()),
    n_cohorts_with_majority_nucleus_depletion=n_cohorts_with_majority_dep,
    per_species_n_cohorts_depleted={r["species"]: r["n_cohorts_depleted"] for r in per_sp_summary},
)
with open(os.path.join(OUT, "summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2, default=float)

print("\n=== CLASSIFIER ===\n", df_clf.to_string(index=False))
print("\n=== MW PER-SAMPLE SCORE ===\n", df_mw.to_string(index=False))
print("\n=== CONCORDANCE (log2FC of each nucleus species per cohort) ===\n", df_conc.to_string(index=False))
print("\n=== PER-SPECIES CONCORDANCE ===\n", pd.DataFrame(per_sp_summary).to_string(index=False))
print("\n=== SUMMARY ===\n", json.dumps(summary, indent=2, default=float))
print("\nWrote outputs to", OUT, flush=True)
