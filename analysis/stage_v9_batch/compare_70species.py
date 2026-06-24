#!/usr/bin/env python
"""Compare v8 (uncorrected) Stage-8 meta-analysis to MMUPHin lm_meta
(batch-adjusted) on the 70 depleted-core species.

v8 source: analysis/stage8_meta/meta/meta_analysis_species.tsv
v9 source: analysis/stage_v9_batch/lm_meta_all_features.tsv
"""
import os, json
import numpy as np
import pandas as pd

OUT = "/home/kardokhk/work/Omics/analysis/analysis/stage_v9_batch"
V8 = "/home/kardokhk/work/Omics/analysis/analysis/stage8_meta/meta/meta_analysis_species.tsv"

NUCLEUS = [
    "Pilosibacter_fragilis", "Waltera_acetigignens",
    "Roseburia_inulinivorans", "Blautia_massiliensis_ex_Durand_et_al_2017",
    "Clostridium_sp_AT4",
]

v8 = pd.read_csv(V8, sep="\t", dtype={"species_leaf": str})
core70 = v8[(v8["n_studies"] >= 3) & (v8["pooled"] < -1) & (v8["fdr_bh"] <= 0.05)].copy()
core70 = core70.sort_values("pooled")
print(f"v8 core species count: {len(core70)}")

lm = pd.read_csv(os.path.join(OUT, "lm_meta_all_features.tsv"), sep="\t",
                 dtype={"feature": str})
lm = lm[lm["coef"].notna() & lm["pval"].notna()].copy()
# FDR on full lm_meta feature set already in qval.fdr (BH on all features)

# Restrict to v8 core 70 species, join
lm_sub = lm[["feature","coef","stderr","pval","qval.fdr","k","I2"]].rename(
    columns={"k":"mm_k", "I2":"mm_I2"})
join = core70.merge(lm_sub, left_on="species_leaf", right_on="feature", how="left")
join = join.rename(columns={"pooled": "v8_pooled_log2fc", "se": "v8_se",
                            "fdr_bh": "v8_fdr",
                            "coef": "mmuphin_coef", "stderr": "mmuphin_se",
                            "pval": "mmuphin_p", "qval.fdr": "mmuphin_qval_global_fdr"})

# Compute a restricted-set FDR (BH on the 70 features only) using mmuphin_p
from scipy.stats import false_discovery_control as fdrc
mask = join["mmuphin_p"].notna().values
restricted_fdr = np.full(len(join), np.nan)
restricted_fdr[mask] = fdrc(join.loc[mask, "mmuphin_p"].values, method="bh")
join["mmuphin_fdr_within_70"] = restricted_fdr

# Direction-of-effect: v8 pooled is log2FC ctrl→case (negative = depleted in case)
# MMUPHin lm_meta exposure=is_case (1=case): negative coef = depleted in case (same sign)
join["v8_depleted_in_case"] = join["v8_pooled_log2fc"] < 0
join["mmuphin_depleted_in_case"] = join["mmuphin_coef"] < 0

# Retention flags (FDR ≤ 0.05 case-side depleted)
join["v8_FDR05_depleted"] = (join["v8_fdr"] <= 0.05) & join["v8_depleted_in_case"]
join["mmuphin_FDR05_globalBH_depleted"] = (
    (join["mmuphin_qval_global_fdr"] <= 0.05) & join["mmuphin_depleted_in_case"]
)
join["mmuphin_FDR05_within70_depleted"] = (
    (join["mmuphin_fdr_within_70"] <= 0.05) & join["mmuphin_depleted_in_case"]
)

cols = ["species_leaf","n_studies","v8_pooled_log2fc","v8_se","v8_fdr",
        "v8_FDR05_depleted",
        "mmuphin_coef","mmuphin_se","mmuphin_p","mmuphin_qval_global_fdr",
        "mmuphin_fdr_within_70","mmuphin_depleted_in_case",
        "mmuphin_FDR05_globalBH_depleted","mmuphin_FDR05_within70_depleted","mm_k","mm_I2"]
out = join[cols].sort_values("v8_pooled_log2fc")
out.to_csv(os.path.join(OUT, "stage8_70species_batchadjusted.tsv"), sep="\t", index=False)

n_total = len(out)
n_v8 = int(out["v8_FDR05_depleted"].sum())
n_mm_global = int(out["mmuphin_FDR05_globalBH_depleted"].sum())
n_mm_within = int(out["mmuphin_FDR05_within70_depleted"].sum())
n_dir_same = int((join["v8_depleted_in_case"] == join["mmuphin_depleted_in_case"]).sum())

# nucleus retention
nuc = out[out["species_leaf"].isin(NUCLEUS)].copy()
print("\nNucleus species retention table:")
print(nuc[["species_leaf","v8_pooled_log2fc","v8_fdr",
           "mmuphin_coef","mmuphin_p","mmuphin_qval_global_fdr",
           "mmuphin_fdr_within_70"]].to_string(index=False))

summary = dict(
    n_v8_core = n_total,
    n_v8_FDR05_depleted = n_v8,
    n_mmuphin_FDR05_globalBH_depleted = n_mm_global,
    n_mmuphin_FDR05_within70_depleted = n_mm_within,
    n_direction_concordant_v8_vs_mmuphin = n_dir_same,
    retention_global = n_mm_global / max(1, n_v8),
    retention_within70 = n_mm_within / max(1, n_v8),
    nucleus_within_70 = [s for s in NUCLEUS if s in out["species_leaf"].values],
    nucleus_mmuphin_FDR_globalBH = {
        s: float(out.loc[out["species_leaf"]==s, "mmuphin_qval_global_fdr"].values[0])
        if s in out["species_leaf"].values else None for s in NUCLEUS},
    nucleus_mmuphin_FDR_within70 = {
        s: float(out.loc[out["species_leaf"]==s, "mmuphin_fdr_within_70"].values[0])
        if s in out["species_leaf"].values else None for s in NUCLEUS},
    nucleus_mmuphin_coef = {
        s: float(out.loc[out["species_leaf"]==s, "mmuphin_coef"].values[0])
        if s in out["species_leaf"].values else None for s in NUCLEUS},
)
with open(os.path.join(OUT, "stage8_70species_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2, default=float)
print("\nSummary:", json.dumps(summary, indent=2, default=float))
