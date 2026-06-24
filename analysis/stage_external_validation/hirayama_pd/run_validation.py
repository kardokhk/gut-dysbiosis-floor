#!/usr/bin/env python
"""External validation of 70 cross-cohort depleted keystone species in HIRAYAMA_PD_2024.

Tests whether species depleted in disease vs control across our 6 training cohorts
are also depleted in PD vs Control in the held-out HIRAYAMA cohort (167 samples).
"""
import os, json, sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

OUTDIR = "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation/hirayama_pd"
META_TSV = "/home/kardokhk/work/Omics/analysis/analysis/stage8_meta/meta/meta_analysis_species.tsv"
ABUND_TSV = "/home/kardokhk/work/Omics/analysis/metagenomics/processed/HIRAYAMA_PD_2024/metaphlan4/merged_abundance.tsv"
META_RUN = "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/DRA016410_full.tsv"

os.makedirs(OUTDIR, exist_ok=True)
rng = np.random.default_rng(0)

# ---- 1. load 70-species list (cross-cohort depleted keystones) ----
meta = pd.read_csv(META_TSV, sep="\t", dtype={"species_leaf": str})
sel = meta[(meta["n_studies"] >= 3) & (meta["pooled"] < -1) & (meta["fdr_bh"] <= 0.05)].copy()
sel = sel.sort_values("pooled")
print(f"Loaded {len(sel)} cross-cohort depleted species (expect 70).", flush=True)
species70 = sel["species_leaf"].tolist()

# ---- 2. load HIRAYAMA abundance, restrict to species rows ----
abund = pd.read_csv(ABUND_TSV, sep="\t", skiprows=1, dtype={"clade_name": str})
abund.columns = [c.replace(".mpa4", "") for c in abund.columns]
sp_rows = abund[abund["clade_name"].str.contains(r"\|s__", regex=True) &
                ~abund["clade_name"].str.contains(r"\|t__", regex=True)].copy()
# Make a "species_leaf" key matching meta_analysis_species.tsv (leaf after s__)
sp_rows["species_leaf"] = sp_rows["clade_name"].str.extract(r"\|s__([^|]+)$")[0]
# Drop duplicates by leaf (keep row with highest sum abundance)
sample_cols = [c for c in sp_rows.columns if c.startswith("DRR")]
sp_rows["_sum"] = sp_rows[sample_cols].sum(axis=1)
sp_rows = sp_rows.sort_values("_sum", ascending=False).drop_duplicates("species_leaf")
sp_rows = sp_rows.set_index("species_leaf")[sample_cols]
print(f"HIRAYAMA: {sp_rows.shape[0]} species x {sp_rows.shape[1]} samples.", flush=True)

# ---- 3. load metadata, derive PD vs Control ----
md = pd.read_csv(META_RUN, sep="\t", dtype=str)
def grp(title):
    if title.startswith("I-"): return "PD"
    if title.startswith("N-"): return "Control"
    return "Other"
md["group"] = md["sample_title"].map(grp)
md = md.set_index("run_accession")[["sample_title", "group"]]
print(md["group"].value_counts().to_string(), flush=True)

# align
common = [s for s in sample_cols if s in md.index]
pd_ids = [s for s in common if md.loc[s, "group"] == "PD"]
ct_ids = [s for s in common if md.loc[s, "group"] == "Control"]
print(f"PD={len(pd_ids)}  Control={len(ct_ids)}  (Other excluded)", flush=True)

# ---- 4. per-species Mann-Whitney + log2FC for the 70 ----
rows = []
for sp in species70:
    if sp not in sp_rows.index:
        rows.append({"species_leaf": sp, "in_hirayama": False, "prev_pd": 0, "prev_ct": 0,
                     "median_pd": np.nan, "median_ct": np.nan,
                     "mean_pd": np.nan, "mean_ct": np.nan,
                     "log2fc_pd_ct": np.nan, "mw_U": np.nan, "mw_p": np.nan,
                     "direction_depleted_in_pd": np.nan})
        continue
    a_pd = sp_rows.loc[sp, pd_ids].astype(float).values
    a_ct = sp_rows.loc[sp, ct_ids].astype(float).values
    prev_pd = float((a_pd > 0).mean()); prev_ct = float((a_ct > 0).mean())
    med_pd = float(np.median(a_pd));    med_ct = float(np.median(a_ct))
    mean_pd = float(a_pd.mean());        mean_ct = float(a_ct.mean())
    # log2((mean_pd+eps)/(mean_ct+eps))  -- eps relative to nonzero floor
    eps = 1e-6
    lfc = float(np.log2((mean_pd + eps) / (mean_ct + eps)))
    if (a_pd.sum() == 0) and (a_ct.sum() == 0):
        U, p = np.nan, np.nan
    else:
        try:
            U, p = mannwhitneyu(a_pd, a_ct, alternative="two-sided")
        except ValueError:
            U, p = np.nan, np.nan
    rows.append({"species_leaf": sp, "in_hirayama": True,
                 "prev_pd": prev_pd, "prev_ct": prev_ct,
                 "median_pd": med_pd, "median_ct": med_ct,
                 "mean_pd": mean_pd, "mean_ct": mean_ct,
                 "log2fc_pd_ct": lfc, "mw_U": U, "mw_p": p,
                 "direction_depleted_in_pd": bool(mean_pd < mean_ct)})
direc = pd.DataFrame(rows)
direc.to_csv(os.path.join(OUTDIR, "species_directionality.tsv"), sep="\t", index=False)

n_present = int(direc["in_hirayama"].sum())
# observed in either arm (mean>0)
observed = direc[direc["in_hirayama"] & ((direc["mean_pd"] + direc["mean_ct"]) > 0)].copy()
n_obs = len(observed)
n_dep = int(observed["direction_depleted_in_pd"].sum())
binom = binomtest(n_dep, n_obs, p=0.5, alternative="greater") if n_obs > 0 else None
binom_p = binom.pvalue if binom is not None else np.nan
print(f"\nSpecies of 70 present in HIRAYAMA: {n_present}", flush=True)
print(f"Species of 70 with nonzero abundance in either arm: {n_obs}", flush=True)
print(f"Directionally depleted (mean_PD < mean_Control): {n_dep}/{n_obs}  binom one-sided p = {binom_p:.4g}", flush=True)

# ---- 5. bootstrap median log2FC across the observed 70 ----
lfcs = observed["log2fc_pd_ct"].dropna().values
def boot_median(x, B=10000):
    n = len(x)
    if n == 0: return (np.nan, np.nan, np.nan)
    idx = rng.integers(0, n, size=(B, n))
    meds = np.median(x[idx], axis=1)
    return float(np.median(x)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))
med_lfc, lo, hi = boot_median(lfcs)
# bootstrap p-value for median != 0 (two-sided): fraction of bootstrap medians with opposite sign
B = 10000
idx = rng.integers(0, len(lfcs), size=(B, len(lfcs)))
boot_meds = np.median(lfcs[idx], axis=1)
p_lfc = 2 * min((boot_meds >= 0).mean(), (boot_meds <= 0).mean())
print(f"Median log2(PD/Control) across {len(lfcs)} observed species = {med_lfc:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  bootstrap p = {p_lfc:.4g}", flush=True)

# ---- 6. AUROC classifier (PD vs Control) using 70 species as features ----
X_cols = [sp for sp in species70 if sp in sp_rows.index]
X_all = sp_rows.loc[X_cols, pd_ids + ct_ids].T.astype(float)
y = np.array([1] * len(pd_ids) + [0] * len(ct_ids))
# CLR-ish: log10(x + pseudocount)
pseudo = X_all[X_all > 0].min().min() / 2 if (X_all > 0).any().any() else 1e-6
Xt = np.log10(X_all.values + pseudo)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
aucs_full, aucs_score = [], []
for fold, (tr, te) in enumerate(cv.split(Xt, y)):
    sc = StandardScaler().fit(Xt[tr])
    Xtr, Xte = sc.transform(Xt[tr]), sc.transform(Xt[te])
    clf = LogisticRegression(max_iter=2000, C=0.1, penalty="l2")
    clf.fit(Xtr, y[tr])
    aucs_full.append(roc_auc_score(y[te], clf.predict_proba(Xte)[:, 1]))
    # sign-constrained: simple unweighted "depletion score" = -sum(z(X)) (lower = more depleted)
    # Higher score for PD ⇒ disease (since we expect depletion in PD → negative sum)
    # So PD prob proxy = -Xte.sum(axis=1)
    aucs_score.append(roc_auc_score(y[te], -Xte.sum(axis=1)))
auc_full = float(np.mean(aucs_full)); auc_score = float(np.mean(aucs_score))
print(f"\nAUROC PD-vs-Control, 70 species, 5-fold CV:", flush=True)
print(f"  L2 LogisticRegression           : {auc_full:.3f}  (folds={['%.3f'%a for a in aucs_full]})", flush=True)
print(f"  sign-constrained sum-depletion  : {auc_score:.3f}  (folds={['%.3f'%a for a in aucs_score]})", flush=True)

# permutation null for unweighted score AUROC (label shuffle, 1000 iters)
B = 1000
null_aucs = []
for _ in range(B):
    yp = rng.permutation(y)
    fold_aucs = []
    for tr, te in cv.split(Xt, yp):
        sc = StandardScaler().fit(Xt[tr])
        Xte = sc.transform(Xt[te])
        fold_aucs.append(roc_auc_score(yp[te], -Xte.sum(axis=1)))
    null_aucs.append(np.mean(fold_aucs))
null_aucs = np.array(null_aucs)
perm_p = float(((null_aucs >= auc_score).sum() + 1) / (B + 1))
print(f"  permutation p (sign-constrained, label shuffle, 1000): {perm_p:.4g}", flush=True)

# ---- 7. save results.tsv ----
results = pd.DataFrame([{
    "n_species_target": len(species70),
    "n_species_in_hirayama": n_present,
    "n_species_observed_either_arm": n_obs,
    "n_directionally_depleted_in_pd": n_dep,
    "binom_one_sided_p_gt_0.5": binom_p,
    "median_log2_pd_over_ct": med_lfc,
    "ci95_lo": lo, "ci95_hi": hi,
    "bootstrap_p_median_lfc_vs_0": p_lfc,
    "auroc_l2_lr_cv5": auc_full,
    "auroc_sign_constrained_cv5": auc_score,
    "perm_p_sign_constrained": perm_p,
    "n_pd": len(pd_ids), "n_control": len(ct_ids),
}])
results.to_csv(os.path.join(OUTDIR, "results.tsv"), sep="\t", index=False)
with open(os.path.join(OUTDIR, "results.json"), "w") as fh:
    json.dump(results.iloc[0].to_dict(), fh, indent=2, default=float)
print("\nWrote:", os.path.join(OUTDIR, "results.tsv"), flush=True)
