#!/usr/bin/env python
"""v7 scoping: 13-cohort x species log2FC matrix clustering.

Tests whether the gut/cardiometabolic vs neuropsychiatric/pediatric (Wave D vs F)
class boundary is recovered as the dominant axis in cohort-cohort similarity.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform, pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path("/home/kardokhk/work/Omics/analysis/analysis")
OUT = ROOT / "stage_v7_scoping"
OUT.mkdir(exist_ok=True, parents=True)

# ---------------------------------------------------------------
# 1. Define depleted-core species list (FDR<=0.05 & pooled_log2FC<-3 ~ 76 sp)
# ---------------------------------------------------------------
# Use the v6 70-species panel as defined by the validation per_species_stats files
# (this is the canonical depleted-core panel actually carried into the 7-cohort validation).
panel_df = pd.read_csv(ROOT / "stage_external_validation/heq_cd/per_species_stats.tsv", sep="\t")
core_species = panel_df["species_leaf"].drop_duplicates().tolist()
print(f"Depleted core (v6 70-species panel): {len(core_species)} species")

# ---------------------------------------------------------------
# 2. Cohort classification (Wave D vs Wave F)
# ---------------------------------------------------------------
COHORTS = {
    # Wave D (gut & cardiometabolic) - 10
    "YACHIDA_CRC":          {"class": "gut_cm", "type": "discovery",  "dir": "YACHIDA_CRC_2019",         "case": ["Stage_0","Stage_I_II","Stage_III_IV","MP","HS"], "ctrl": ["Healthy"]},
    "ERAWIJANTARI_GASTRIC": {"class": "gut_cm", "type": "discovery",  "dir": "ERAWIJANTARI_GASTRIC_CANCER_2020", "case": ["Gastrectomy"], "ctrl": ["Healthy"]},
    "FRANZOSA_IBD":         {"class": "gut_cm", "type": "discovery",  "dir": "FRANZOSA_IBD_2019",        "case": ["CD","UC"], "ctrl": ["Control"]},
    "iHMP_IBDMDB":          {"class": "gut_cm", "type": "discovery",  "dir": "iHMP_IBDMDB_2019",         "case": ["CD","UC"], "ctrl": ["nonIBD"]},
    "MARS_IBS":             {"class": "gut_cm", "type": "discovery",  "dir": "MARS_IBS_2020",            "case": ["C","D"], "ctrl": ["H"]},
    "WANG_ESRD":            {"class": "gut_cm", "type": "discovery",  "dir": "WANG_ESRD_2020",           "case": ["ESRD"], "ctrl": ["Control"]},
    "HIRAYAMA_PD":          {"class": "gut_cm", "type": "validation", "dir": "hirayama_pd"},
    "ZELLER_CRC":           {"class": "gut_cm", "type": "validation", "dir": "zeller_crc"},
    "WALLEN_PD":            {"class": "gut_cm", "type": "validation", "dir": "wallen_pd"},
    "KARLSSON_T2D":         {"class": "gut_cm", "type": "validation", "dir": "karlsson_t2d"},
    # Wave F (neuropsychiatric / pediatric) - 3
    "HEQ_CD":               {"class": "neuro_ped", "type": "validation", "dir": "heq_cd"},
    "IMSMS_MS":             {"class": "neuro_ped", "type": "validation", "dir": "imsms_ms"},
    "ZHUF_SCZ":             {"class": "neuro_ped", "type": "validation", "dir": "zhuf_scz"},
}

EPS = 1e-6

# Strip taxonomy prefix to get species_leaf
def leaf_from_col(c):
    return c.rsplit("|", 1)[-1].replace("s__", "")

# ---------------------------------------------------------------
# 3. Compute per-cohort log2FC for each core species
# ---------------------------------------------------------------
def discovery_log2fc(info):
    cdir = ROOT / "stage4_features" / info["dir"] / "raw_paired"
    abund = pd.read_csv(cdir / "species.tsv", sep="\t", index_col=0)
    abund.index = abund.index.astype(str)
    meta_s = pd.read_csv(cdir / "paired_samples.tsv", sep="\t")
    meta_s["sample_id"] = meta_s["sample_id"].astype(str)
    # Rename columns to species_leaf
    abund.columns = [leaf_from_col(c) for c in abund.columns]
    # Average duplicate leaves
    abund = abund.groupby(abund.columns, axis=1).sum()
    case_ids = meta_s.loc[meta_s["study_group"].isin(info["case"]), "sample_id"].tolist()
    ctrl_ids = meta_s.loc[meta_s["study_group"].isin(info["ctrl"]), "sample_id"].tolist()
    case_ids = [s for s in case_ids if s in abund.index]
    ctrl_ids = [s for s in ctrl_ids if s in abund.index]
    case_mean = abund.loc[case_ids].mean(axis=0)
    ctrl_mean = abund.loc[ctrl_ids].mean(axis=0)
    lfc = np.log2((case_mean + EPS) / (ctrl_mean + EPS))
    return lfc, len(case_ids), len(ctrl_ids)

def validation_log2fc(info):
    vdir = ROOT / "stage_external_validation" / info["dir"]
    df = pd.read_csv(vdir / "per_species_stats.tsv", sep="\t")
    df["log2fc_case_ctrl"] = pd.to_numeric(df["log2fc_case_ctrl"], errors="coerce")
    # NaN where species not in cohort
    return df.set_index("species_leaf")["log2fc_case_ctrl"]

rows = {}
cohort_n = {}
for name, info in COHORTS.items():
    if info["type"] == "discovery":
        lfc, nc, nk = discovery_log2fc(info)
        cohort_n[name] = (nc, nk)
    else:
        lfc = validation_log2fc(info)
        cohort_n[name] = (None, None)
    rows[name] = lfc

# Build matrix on core species (rows = cohorts, cols = species)
M = pd.DataFrame(index=list(COHORTS.keys()), columns=core_species, dtype=float)
for name, lfc in rows.items():
    for sp in core_species:
        v = lfc.get(sp, np.nan)
        if isinstance(v, pd.Series):  # in case of dup index
            v = v.iloc[0]
        M.loc[name, sp] = v

# Cap extreme values (log2FC bounded for stability)
M_capped = M.clip(-10, 10)
# For PCA / Euclidean: mean-impute by species (column), then row-standardise
col_means = M_capped.mean(axis=0)
M_filled = M_capped.fillna(col_means).fillna(0.0)

# Annotations
ann = pd.DataFrame({
    "class": [COHORTS[c]["class"] for c in M.index],
    "type":  [COHORTS[c]["type"] for c in M.index],
}, index=M.index)

# Save matrix
out_matrix = M.copy()
out_matrix.insert(0, "type",  ann["type"])
out_matrix.insert(0, "class", ann["class"])
out_matrix.to_csv(OUT / "cohort_species_log2fc.tsv", sep="\t")
print(f"Matrix saved: {M.shape[0]} cohorts x {M.shape[1]} species")
print(f"Missing (NaN) fraction: {M.isna().sum().sum() / M.size:.2%}")

# ---------------------------------------------------------------
# 4. Cohort-cohort similarity
# ---------------------------------------------------------------
X = M_filled.values

# Spearman correlation matrix: pairwise complete species per pair (NaN-safe)
n = X.shape[0]
spear = np.zeros((n, n))
Mraw = M_capped.values  # may contain NaN
for i in range(n):
    for j in range(n):
        a, b = Mraw[i], Mraw[j]
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() < 3:
            spear[i, j] = np.nan
        else:
            rho, _ = spearmanr(a[mask], b[mask])
            spear[i, j] = rho if np.isfinite(rho) else np.nan
# Replace remaining NaN with 0 for visualisation but record fraction
n_nan_pairs = int(np.isnan(spear).sum())
spear_for_vis = np.where(np.isnan(spear), 0.0, spear)
spear_df = pd.DataFrame(spear_for_vis, index=M.index, columns=M.index)

# Euclidean after row-standardisation
Xs = StandardScaler().fit_transform(X)
eucl = squareform(pdist(Xs, metric="euclidean"))
eucl_df = pd.DataFrame(eucl, index=M.index, columns=M.index)

# Hierarchical clustering
Z_ward = linkage(Xs, method="ward")
Z_corr = linkage(squareform(1 - spear_for_vis, checks=False), method="complete")

def purity_at_k2(Z, labels):
    cl = fcluster(Z, t=2, criterion="maxclust")
    # Assign each cluster its majority class, compute purity
    correct = 0
    for c in np.unique(cl):
        members = [labels[i] for i in range(len(labels)) if cl[i] == c]
        # majority
        from collections import Counter
        maj = Counter(members).most_common(1)[0][1]
        correct += maj
    return correct / len(labels), cl

labels = ann["class"].tolist()
pur_ward, cl_ward = purity_at_k2(Z_ward, labels)
pur_corr, cl_corr = purity_at_k2(Z_corr, labels)
print(f"Ward (Euclid)   2-cut purity: {pur_ward:.3f}  clusters: {dict(zip(M.index, cl_ward))}")
print(f"Complete (1-Sp) 2-cut purity: {pur_corr:.3f}  clusters: {dict(zip(M.index, cl_corr))}")

# PCA
pca = PCA(n_components=3)
PCs = pca.fit_transform(Xs)
print(f"PCA variance explained: PC1={pca.explained_variance_ratio_[0]:.3f}  "
      f"PC2={pca.explained_variance_ratio_[1]:.3f}  PC3={pca.explained_variance_ratio_[2]:.3f}")

# Test: does PC1 separate classes?
from scipy.stats import mannwhitneyu
pc1_d = PCs[ann["class"].values == "gut_cm", 0]
pc1_f = PCs[ann["class"].values == "neuro_ped", 0]
pc2_d = PCs[ann["class"].values == "gut_cm", 1]
pc2_f = PCs[ann["class"].values == "neuro_ped", 1]
try:
    u1, p1 = mannwhitneyu(pc1_d, pc1_f, alternative="two-sided")
except Exception:
    u1, p1 = (np.nan, np.nan)
try:
    u2, p2 = mannwhitneyu(pc2_d, pc2_f, alternative="two-sided")
except Exception:
    u2, p2 = (np.nan, np.nan)
print(f"Mann-Whitney class separation: PC1 p={p1:.4g}  PC2 p={p2:.4g}")
print(f"PC1 gut_cm mean={pc1_d.mean():.2f}  neuro_ped mean={pc1_f.mean():.2f}")

# ---------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------
CLASS_COL = {"gut_cm": "#1f77b4", "neuro_ped": "#d62728"}

# (a) Correlation heatmap with row dendrogram
from scipy.cluster.hierarchy import leaves_list
order = leaves_list(Z_corr)
ordered = M.index[order]
hm = spear_df.loc[ordered, ordered]

fig, ax = plt.subplots(1, 1, figsize=(8.5, 7.5))
im = ax.imshow(hm.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(n)); ax.set_yticks(range(n))
ax.set_xticklabels(ordered, rotation=90, fontsize=8)
ax.set_yticklabels(ordered, fontsize=8)
# colour ticks by class
for tl in ax.get_yticklabels():
    tl.set_color(CLASS_COL[COHORTS[tl.get_text()]["class"]])
for tl in ax.get_xticklabels():
    tl.set_color(CLASS_COL[COHORTS[tl.get_text()]["class"]])
cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Spearman ρ (log2FC profile)")
ax.set_title(f"Cohort-cohort similarity over {len(core_species)} depleted-core species\n"
             f"(blue=gut/cardiometabolic, red=neuropsych/pediatric)")
patches = [mpatches.Patch(color=CLASS_COL["gut_cm"], label="Gut/cardiometabolic (10)"),
           mpatches.Patch(color=CLASS_COL["neuro_ped"], label="Neuropsych/pediatric (3)")]
ax.legend(handles=patches, loc="lower right", fontsize=8, framealpha=0.9)
plt.tight_layout()
plt.savefig(OUT / "cohort_corr_heatmap.pdf", dpi=300)
plt.savefig(OUT / "cohort_corr_heatmap.png", dpi=300)
plt.close()

# (b) Dendrogram (Ward Euclid) coloured by class
fig, ax = plt.subplots(figsize=(9, 4.5))
ddata = dendrogram(Z_ward, labels=list(M.index), ax=ax, color_threshold=0,
                   above_threshold_color="gray")
ax.set_title(f"Hierarchical clustering of 13 cohorts (Ward, Euclidean, row-Z) — "
             f"2-cluster class purity = {pur_ward:.2f}")
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
for tl in ax.get_xticklabels():
    tl.set_color(CLASS_COL[COHORTS[tl.get_text()]["class"]])
plt.tight_layout()
plt.savefig(OUT / "cohort_dendrogram_ward.pdf", dpi=300)
plt.savefig(OUT / "cohort_dendrogram_ward.png", dpi=300)
plt.close()

# (c) PCA scatter
fig, ax = plt.subplots(figsize=(7, 6))
for cl, col in CLASS_COL.items():
    mask = ann["class"].values == cl
    ax.scatter(PCs[mask, 0], PCs[mask, 1], c=col, s=120, edgecolor="black",
               label={"gut_cm":"Gut/cardiometabolic", "neuro_ped":"Neuropsych/pediatric"}[cl])
for i, name in enumerate(M.index):
    ax.annotate(name, (PCs[i, 0], PCs[i, 1]), fontsize=8,
                xytext=(5, 5), textcoords="offset points")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
ax.set_title(f"PCA on cohort log2FC profiles over {len(core_species)} depleted-core species\n"
             f"(MW PC1 p={p1:.3g}, PC2 p={p2:.3g})")
ax.axhline(0, color="lightgray", linewidth=0.5)
ax.axvline(0, color="lightgray", linewidth=0.5)
ax.legend(loc="best", fontsize=9)
plt.tight_layout()
plt.savefig(OUT / "cohort_pca.pdf", dpi=300)
plt.savefig(OUT / "cohort_pca.png", dpi=300)
plt.close()

# (d) Clustered full heatmap: cohorts (rows) x species (cols), Ward both axes
# Reorder species by similarity too
sp_link = linkage(Xs.T, method="ward")
sp_order = leaves_list(sp_link)
co_order = leaves_list(Z_ward)
M_show = M_filled.iloc[co_order, sp_order]
fig, ax = plt.subplots(figsize=(14, 5))
im = ax.imshow(M_show.values, cmap="RdBu_r", vmin=-6, vmax=6, aspect="auto")
ax.set_yticks(range(n))
ax.set_yticklabels(M_show.index, fontsize=9)
for tl in ax.get_yticklabels():
    tl.set_color(CLASS_COL[COHORTS[tl.get_text()]["class"]])
ax.set_xticks([])
ax.set_xlabel(f"{len(core_species)} depleted-core species (Ward-ordered)")
cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
cbar.set_label("log2(case/ctrl)")
ax.set_title("13-cohort × depleted-core species log2FC (clustered both axes)")
plt.tight_layout()
plt.savefig(OUT / "cohort_species_heatmap.pdf", dpi=300)
plt.savefig(OUT / "cohort_species_heatmap.png", dpi=300)
plt.close()

# ---------------------------------------------------------------
# 6. Persist numeric summary
# ---------------------------------------------------------------
summary = {
    "n_core_species": len(core_species),
    "n_cohorts": int(n),
    "core_thresholds": {"fdr_bh<=": 0.05, "pooled_log2FC<": -3},
    "missing_fraction": float(M.isna().sum().sum() / M.size),
    "ward_2cut_purity": float(pur_ward),
    "ward_cluster_assignment": {c: int(v) for c, v in zip(M.index, cl_ward)},
    "complete_corr_2cut_purity": float(pur_corr),
    "corr_cluster_assignment": {c: int(v) for c, v in zip(M.index, cl_corr)},
    "pca_var_ratio": pca.explained_variance_ratio_.tolist(),
    "mw_pc1_p": float(p1) if np.isfinite(p1) else None,
    "mw_pc2_p": float(p2) if np.isfinite(p2) else None,
    "pc1_mean_gut_cm": float(pc1_d.mean()),
    "pc1_mean_neuro_ped": float(pc1_f.mean()),
    "pc2_mean_gut_cm": float(pc2_d.mean()),
    "pc2_mean_neuro_ped": float(pc2_f.mean()),
    "discovery_cohort_n": {c: cohort_n[c] for c in cohort_n if cohort_n[c][0] is not None},
}
with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# Inter-class vs intra-class Spearman summary
mask_d = ann["class"].values == "gut_cm"
mask_f = ann["class"].values == "neuro_ped"
sp_arr = spear  # may contain NaN
intra_d_full = sp_arr[np.ix_(mask_d, mask_d)][np.triu_indices(mask_d.sum(), k=1)]
intra_f_full = sp_arr[np.ix_(mask_f, mask_f)][np.triu_indices(mask_f.sum(), k=1)]
inter_full   = sp_arr[np.ix_(mask_d, mask_f)].flatten()
intra_d = intra_d_full[np.isfinite(intra_d_full)]
intra_f = intra_f_full[np.isfinite(intra_f_full)]
inter   = inter_full[np.isfinite(inter_full)]
print(f"Spearman intra-(gut_cm): mean={intra_d.mean():.3f}  median={np.median(intra_d):.3f}")
print(f"Spearman intra-(neuro_ped): mean={intra_f.mean():.3f}  median={np.median(intra_f):.3f}")
print(f"Spearman inter-class:      mean={inter.mean():.3f}  median={np.median(inter):.3f}")

print("DONE")
