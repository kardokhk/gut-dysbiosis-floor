#!/usr/bin/env python
"""Build Wave-E core-consortium artifacts (Tasks 1-3 + 5):
  - core8_10cohort_log2fc.tsv (Task 1) + heatmap pdf/png
  - core8_prevalence_per_cohort.tsv (Task 2)
  - core8_replication_summary.tsv (Task 3) + forest plots pdf/png
  - master report STAGE_CORE_CONSORTIUM_REPORT.md (Task 5)
Biological annotation (Task 4) is written separately by hand to core8_biological_annotation.md.
"""
import os, json
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

ROOT = "/home/kardokhk/work/Omics/analysis"
OUTDIR = f"{ROOT}/analysis/stage_external_validation/core_consortium"
os.makedirs(OUTDIR, exist_ok=True)

CORE8 = [
    "Faecalimonas_umbilicata",
    "Waltera_acetigignens",
    "Clostridium_saudiense",
    "Longicatena_caecimuris",
    "Monoglobus_pectinilyticus",
    "Bifidobacterium_breve",
    "Pilosibacter_fragilis",
    "Parasutterella_excrementihominis",
]

# Pretty/short cohort labels for plots
COHORT_ORDER = [
    "YACHIDA_CRC_2019", "ERAWIJANTARI_GASTRIC_CANCER_2020", "FRANZOSA_IBD_2019",
    "iHMP_IBDMDB_2019", "MARS_IBS_2020", "WANG_ESRD_2020",
    "HIRAYAMA_PD_2024", "ZELLER_CRC_2014", "WALLEN_PD_2022", "KARLSSON_T2D_2013",
]
SHORT_LABEL = {
    "YACHIDA_CRC_2019": "YACHIDA",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "ERAWIJ.",
    "FRANZOSA_IBD_2019": "FRANZ.",
    "iHMP_IBDMDB_2019": "iHMP",
    "MARS_IBS_2020": "MARS",
    "WANG_ESRD_2020": "WANG",
    "HIRAYAMA_PD_2024": "HIRAYAMA",
    "ZELLER_CRC_2014": "ZELLER",
    "WALLEN_PD_2022": "WALLEN",
    "KARLSSON_T2D_2013": "KARLSSON",
}

# 1) Load discovery log2fc (already computed)
disc = pd.read_csv(f"{OUTDIR}/discovery_log2fc.tsv", sep="\t")

# 2) Load validation per-cohort directionality tables
VAL = {
    "HIRAYAMA_PD_2024": f"{ROOT}/analysis/stage_external_validation/hirayama_pd/species_directionality.tsv",
    "ZELLER_CRC_2014":  f"{ROOT}/analysis/stage_external_validation/zeller_crc/species_directionality.tsv",
    "WALLEN_PD_2022":   f"{ROOT}/analysis/stage_external_validation/wallen_pd/species_directionality.tsv",
    "KARLSSON_T2D_2013":f"{ROOT}/analysis/stage_external_validation/karlsson_t2d/species_directionality.tsv",
}

# normalise validation table schema -> common: species_leaf, in_cohort, prev_case, prev_ctrl,
# log2fc_case_ctrl, mw_p, n_case, n_ctrl
def load_val(p, cohort):
    df = pd.read_csv(p, sep="\t")
    # detect columns
    if "in_hirayama" in df.columns:
        df = df.rename(columns={"in_hirayama": "in_cohort", "prev_pd": "prev_case", "prev_ct": "prev_ctrl",
                                "median_pd": "median_case", "median_ct": "median_ctrl",
                                "mean_pd": "mean_case", "mean_ct": "mean_ctrl",
                                "log2fc_pd_ct": "log2fc_case_ctrl",
                                "direction_depleted_in_pd": "direction_depleted_in_case"})
    elif "in_cohort" in df.columns:
        pass
    else:
        raise ValueError(f"unknown validation schema for {cohort}: cols={list(df.columns)}")
    df["cohort"] = cohort
    return df

val_dfs = []
for cohort, p in VAL.items():
    val_dfs.append(load_val(p, cohort))
val = pd.concat(val_dfs, ignore_index=True)

# Filter to core 8 in both
disc_c = disc[disc["species_leaf"].isin(CORE8)].copy()
val_c = val[val["species_leaf"].isin(CORE8)].copy()

# 3) Task 1 — 10-cohort log2FC matrix
keep_cols = ["cohort", "species_leaf", "log2fc_case_ctrl", "mw_p", "prev_case", "prev_ctrl",
             "n_case", "n_ctrl", "in_cohort", "direction_depleted_in_case"]
for c in keep_cols:
    if c not in disc_c.columns: disc_c[c] = np.nan
    if c not in val_c.columns: val_c[c] = np.nan

all_long = pd.concat([disc_c[keep_cols], val_c[keep_cols]], ignore_index=True)

# Add pooled discovery log2FC + FDR + I2 from meta table (Stage 8)
meta = pd.read_csv(f"{ROOT}/analysis/stage8_meta/meta/meta_analysis_species.tsv", sep="\t")
meta_c = meta[meta["species_leaf"].isin(CORE8)][[
    "species_leaf","pooled","ci_lo","ci_hi","fdr_bh","I2","n_studies","n_comparisons","any_full_taxonomy"
]].set_index("species_leaf")

# Build wide log2FC matrix
mat = all_long.pivot(index="species_leaf", columns="cohort", values="log2fc_case_ctrl").reindex(index=CORE8, columns=COHORT_ORDER)
pmat = all_long.pivot(index="species_leaf", columns="cohort", values="mw_p").reindex(index=CORE8, columns=COHORT_ORDER)

# n cohorts depleted (lfc < 0)
n_depleted = (mat < 0).sum(axis=1)

wide_out = mat.copy()
wide_out.columns = [f"{SHORT_LABEL[c]}_log2FC" for c in wide_out.columns]
wide_out["Discovery_pooled_log2FC_DL"] = meta_c.reindex(wide_out.index)["pooled"]
wide_out["Discovery_FDR"] = meta_c.reindex(wide_out.index)["fdr_bh"]
wide_out["n_cohorts_depleted_of_10"] = n_depleted
wide_out.index.name = "species_leaf"
wide_out.to_csv(f"{OUTDIR}/core8_10cohort_log2fc.tsv", sep="\t")
print("Wrote core8_10cohort_log2fc.tsv")

# Heatmap
fig, ax = plt.subplots(figsize=(11, 4.5))
data = mat.values
# clip extreme values for color scale only
vmax = 4
im = ax.imshow(data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(range(len(COHORT_ORDER)))
ax.set_xticklabels([SHORT_LABEL[c] for c in COHORT_ORDER], rotation=40, ha="right", fontsize=9)
ax.set_yticks(range(len(CORE8)))
ax.set_yticklabels([s.replace("_", " ") for s in CORE8], fontstyle="italic", fontsize=9)
# annotate p<0.05 with *, p<0.01 with **
for i, sp in enumerate(CORE8):
    for j, c in enumerate(COHORT_ORDER):
        v = mat.loc[sp, c]
        p = pmat.loc[sp, c]
        if np.isnan(v): continue
        txt = f"{v:.2f}"
        if not np.isnan(p):
            if p < 0.01: txt += "**"
            elif p < 0.05: txt += "*"
        color = "white" if abs(v) > 2.5 else "black"
        ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=7)
# vertical line separating discovery vs validation
ax.axvline(5.5, color="black", linewidth=1.2)
ax.text(2.5, -0.9, "Discovery (n=6)", ha="center", fontsize=9, fontweight="bold")
ax.text(7.5, -0.9, "Held-out validation (n=4)", ha="center", fontsize=9, fontweight="bold")
cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
cbar.set_label("log2FC (case vs control)", fontsize=9)
plt.title("Core-consortium 8 species — abundance log2FC across 10 cohorts (*p<0.05, **p<0.01)", fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUTDIR}/core8_10cohort_log2fc_heatmap.pdf", dpi=300, bbox_inches="tight")
plt.savefig(f"{OUTDIR}/core8_10cohort_log2fc_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()
print("Wrote heatmap pdf/png")

# 4) Task 2 — prevalence per cohort
prev_long = all_long[["cohort","species_leaf","prev_case","prev_ctrl","n_case","n_ctrl","in_cohort"]].copy()
prev_long["prev_overall"] = (prev_long["prev_case"]*prev_long["n_case"] + prev_long["prev_ctrl"]*prev_long["n_ctrl"]) / (prev_long["n_case"]+prev_long["n_ctrl"])
prev_long.to_csv(f"{OUTDIR}/core8_prevalence_per_cohort.tsv", sep="\t", index=False)
print("Wrote core8_prevalence_per_cohort.tsv")

# 5) Task 3 — Stouffer combined + replication summary
# Stouffer: combine signed z = sign(lfc) * norm.isf(p/2) for each cohort where in_cohort
def stouffer(lfcs, ps):
    zs = []
    for l, p in zip(lfcs, ps):
        if np.isnan(l) or np.isnan(p) or p == 0:
            # p=0 -> cap at 1e-300
            if not np.isnan(p) and p == 0: p = 1e-300
            else: continue
        z_one_sided = norm.isf(p/2.0)  # two-sided p -> |z|
        zs.append(np.sign(-l) * z_one_sided)  # sign +ve when depleted (lfc<0)
    if not zs: return np.nan, np.nan
    z_comb = np.sum(zs) / np.sqrt(len(zs))
    # one-sided p for "depleted-in-case"
    p_comb = norm.sf(z_comb)
    return z_comb, p_comb

# Per-species median log2FC + 95% non-parametric CI via bootstrap (10000 resamples) over cohorts where present
rng = np.random.default_rng(0)
summary_rows = []
for sp in CORE8:
    sub = all_long[(all_long["species_leaf"]==sp) & (all_long["in_cohort"]==True)]
    lfcs = sub["log2fc_case_ctrl"].dropna().values
    pres_cohorts = sub.shape[0]
    # n_depleted_when_present
    n_dep_present = int((sub["log2fc_case_ctrl"] < 0).sum())
    z_c, p_c = stouffer(sub["log2fc_case_ctrl"].values, sub["mw_p"].values)
    # validation-only Stouffer (the headline subset)
    val_sub = sub[sub["cohort"].isin(["HIRAYAMA_PD_2024","ZELLER_CRC_2014","WALLEN_PD_2022","KARLSSON_T2D_2013"])]
    z_v, p_v = stouffer(val_sub["log2fc_case_ctrl"].values, val_sub["mw_p"].values)
    # discovery-excluding-FRANZOSA Stouffer (FRANZOSA known to have inverted networks per Stage 8)
    disc_nofz = sub[sub["cohort"].isin(["YACHIDA_CRC_2019","ERAWIJANTARI_GASTRIC_CANCER_2020","iHMP_IBDMDB_2019","MARS_IBS_2020","WANG_ESRD_2020"])]
    z_d, p_d = stouffer(disc_nofz["log2fc_case_ctrl"].values, disc_nofz["mw_p"].values)
    n_dep_val = int((val_sub["log2fc_case_ctrl"] < 0).sum())
    n_dep_disc_nofz = int((disc_nofz["log2fc_case_ctrl"] < 0).sum())
    # bootstrap median CI
    if len(lfcs) >= 2:
        meds = [np.median(rng.choice(lfcs, len(lfcs), replace=True)) for _ in range(10000)]
        ci_lo, ci_hi = np.percentile(meds, [2.5, 97.5])
        med = float(np.median(lfcs))
    else:
        med = float(lfcs[0]) if len(lfcs) else np.nan
        ci_lo = ci_hi = np.nan
    meta_row = meta_c.loc[sp] if sp in meta_c.index else None
    summary_rows.append({
        "species_leaf": sp,
        "taxonomy": meta_row["any_full_taxonomy"] if meta_row is not None else "",
        "n_cohorts_present": int(pres_cohorts),
        "n_depleted_when_present": n_dep_present,
        "stouffer_z_all10": z_c,
        "stouffer_p_all10_one_sided_depleted": p_c,
        "stouffer_z_val4": z_v,
        "stouffer_p_val4_one_sided_depleted": p_v,
        "n_depleted_val4": n_dep_val,
        "stouffer_z_disc5_no_franzosa": z_d,
        "stouffer_p_disc5_no_franzosa_one_sided_depleted": p_d,
        "n_depleted_disc5_no_franzosa": n_dep_disc_nofz,
        "median_log2fc": med,
        "median_log2fc_ci_lo": ci_lo,
        "median_log2fc_ci_hi": ci_hi,
        "discovery_pooled_log2fc_DL": meta_row["pooled"] if meta_row is not None else np.nan,
        "discovery_fdr": meta_row["fdr_bh"] if meta_row is not None else np.nan,
        "discovery_I2": meta_row["I2"] if meta_row is not None else np.nan,
        "discovery_n_studies": int(meta_row["n_studies"]) if meta_row is not None else np.nan,
    })
summary = pd.DataFrame(summary_rows)
summary.to_csv(f"{OUTDIR}/core8_replication_summary.tsv", sep="\t", index=False)
print("Wrote core8_replication_summary.tsv")

# Forest plots: 8 small multiples; per species, 10 cohort rows + pooled diamond
fig, axes = plt.subplots(2, 4, figsize=(15, 9), sharex=False)
for ax, sp in zip(axes.flat, CORE8):
    sub = all_long[(all_long["species_leaf"]==sp)].set_index("cohort").reindex(COHORT_ORDER)
    y = np.arange(len(COHORT_ORDER))[::-1]
    lfc = sub["log2fc_case_ctrl"].values
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.axvline(2, color="lightgrey", linewidth=0.4, linestyle="--")
    ax.axvline(-2, color="lightgrey", linewidth=0.4, linestyle="--")
    for yi, l, p, present in zip(y, lfc, sub["mw_p"].values, sub["in_cohort"].values):
        col = "tab:blue" if (not np.isnan(l) and l < 0) else "tab:red"
        if not present or np.isnan(l):
            ax.plot(0, yi, "x", color="lightgrey", markersize=6)
            continue
        marker = "o"
        if not np.isnan(p) and p < 0.05:
            marker = "D"
        ax.plot(l, yi, marker, color=col, markersize=6)
    # pooled diamond — use discovery pooled (DL) at the bottom
    sr = summary[summary["species_leaf"]==sp].iloc[0]
    pooled = sr["discovery_pooled_log2fc_DL"]
    if not np.isnan(pooled):
        ax.plot(pooled, -1, marker="D", color="black", markersize=9)
        ax.text(pooled, -1.5, f"DL pooled {pooled:.2f}\nFDR={sr['discovery_fdr']:.2g}", ha="center", fontsize=7)
    ax.set_yticks(list(y) + [-1])
    ax.set_yticklabels([SHORT_LABEL[c] for c in COHORT_ORDER] + ["pooled"], fontsize=7)
    ax.set_xlim(-7, 5)
    ax.set_title(sp.replace("_"," "), fontstyle="italic", fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    ax.text(0.02, 0.98, f"val4 Z={sr['stouffer_z_val4']:.2f}\nval4 p={sr['stouffer_p_val4_one_sided_depleted']:.2g}",
            transform=ax.transAxes, va="top", fontsize=7,
            bbox=dict(facecolor="white", edgecolor="lightgrey", boxstyle="round,pad=0.2"))
fig.suptitle("Core-consortium forest plots — log2FC (case vs control) across 10 cohorts", fontsize=12)
fig.text(0.5, 0.02, "log2FC (case vs control)", ha="center", fontsize=10)
plt.tight_layout(rect=[0,0.03,1,0.97])
plt.savefig(f"{OUTDIR}/core8_forest_plots.pdf", dpi=300, bbox_inches="tight")
plt.savefig(f"{OUTDIR}/core8_forest_plots.png", dpi=300, bbox_inches="tight")
plt.close()
print("Wrote forest plots pdf/png")

# Print final summary
print("\n=== FINAL SUMMARY ===")
for _, r in summary.iterrows():
    print(f"  {r['species_leaf']}: present {r['n_cohorts_present']}/10  dep10={r['n_depleted_when_present']}  dep_val={r['n_depleted_val4']}/4  dep_disc5(no_FZ)={r['n_depleted_disc5_no_franzosa']}/5  "
          f"medianL2FC={r['median_log2fc']:.2f}  Z_val4={r['stouffer_z_val4']:.2f}(p={r['stouffer_p_val4_one_sided_depleted']:.2g})  "
          f"Z_disc5={r['stouffer_z_disc5_no_franzosa']:.2f}(p={r['stouffer_p_disc5_no_franzosa_one_sided_depleted']:.2g})")
