#!/usr/bin/env python3
"""Pooled-vs-stratified audit, recomputed on gated (v9) edge sets.

Per cohort:
  - pooled-only: edges in pooled but in NO stratum
  - stratum-only: edges in >=1 stratum but NOT in pooled
  - sign-flipped: edges in BOTH pooled and >=1 stratum with opposite-sign rho
A v8-baseline computation is also done from the unconstrained edges_fdr05
for the "before vs after" comparison.

Outputs:
  stage_v9_cooccurrence/pooled_vs_stratified_v8.tsv
  stage_v9_cooccurrence/pooled_vs_stratified_gated.tsv
  stage_v9_cooccurrence/pooled_vs_stratified_summary.json
"""
import os, json
import pandas as pd
import numpy as np

ROOT = "/home/kardokhk/work/Omics/analysis/analysis"
V9   = os.path.join(ROOT, "stage_v9_cooccurrence")

COHORT_STRATA = {
    "YACHIDA_CRC_2019":               ["Healthy","HS","MP","Stage_I_II","Stage_III_IV"],
    "ERAWIJANTARI_GASTRIC_CANCER_2020":["Healthy"],
    "FRANZOSA_IBD_2019":              ["Control","CD","UC"],
    "iHMP_IBDMDB_2019":               ["nonIBD","CD","UC"],
    "MARS_IBS_2020":                  ["H","C","D"],
    "WANG_ESRD_2020":                 ["Control","ESRD"],
}

def load_v8(cohort, stratum):
    p = f"{ROOT}/stage6_networks/{cohort}/spearman/{stratum}/edges_fdr05.tsv"
    if not os.path.exists(p): return pd.DataFrame(columns=["species","metabolite","rho"])
    return pd.read_csv(p, sep="\t")[["species","metabolite","rho"]]

def load_v9(cohort, stratum):
    p = f"{V9}/{cohort}/{stratum}/edges_gated_fdr05.tsv"
    if not os.path.exists(p): return pd.DataFrame(columns=["species","metabolite","rho_jp"])
    e = pd.read_csv(p, sep="\t")
    if len(e) == 0:
        return pd.DataFrame(columns=["species","metabolite","rho_jp"])
    return e[["species","metabolite","rho_jp"]].rename(columns={"rho_jp":"rho"})

def audit(loader, label):
    rows = []
    total_pooled = 0
    total_pooled_only = 0
    total_strat = 0
    total_strat_only = 0
    total_sign_flipped = 0
    sign_flipped_by_cohort = {}
    for cohort, strata in COHORT_STRATA.items():
        pooled = loader(cohort, "pooled")
        pooled_keys = set(zip(pooled["species"], pooled["metabolite"]))
        pooled_signs = {(s,m): np.sign(r) for s,m,r in pooled[["species","metabolite","rho"]].itertuples(index=False)}

        # Union of stratum edges
        strat_dfs = [loader(cohort, s) for s in strata]
        strat_union = set()
        strat_signs = {}
        for s, df in zip(strata, strat_dfs):
            for sp, mt, r in df[["species","metabolite","rho"]].itertuples(index=False):
                strat_union.add((sp, mt))
                strat_signs.setdefault((sp,mt), []).append(np.sign(r))

        # pooled-only
        pooled_only = pooled_keys - strat_union
        # stratum-only
        stratum_only = strat_union - pooled_keys
        # sign-flipped: edges in both, where pooled sign != any stratum sign
        both = pooled_keys & strat_union
        sign_flipped = 0
        for k in both:
            ps = pooled_signs[k]
            ss = strat_signs[k]
            # flag if any stratum sign differs from pooled sign (excluding zero)
            if ps != 0 and any(s != 0 and s != ps for s in ss):
                sign_flipped += 1

        rows.append({
            "cohort": cohort,
            "n_pooled": len(pooled_keys),
            "n_stratum_union": len(strat_union),
            "n_pooled_only": len(pooled_only),
            "n_stratum_only": len(stratum_only),
            "n_in_both": len(both),
            "n_sign_flipped": int(sign_flipped),
            "frac_pooled_only": len(pooled_only)/max(1,len(pooled_keys)),
            "frac_stratum_only": len(stratum_only)/max(1,len(strat_union)),
        })
        total_pooled += len(pooled_keys)
        total_pooled_only += len(pooled_only)
        total_strat += len(strat_union)
        total_strat_only += len(stratum_only)
        total_sign_flipped += sign_flipped
        sign_flipped_by_cohort[cohort] = int(sign_flipped)

    df = pd.DataFrame(rows)
    df.to_csv(f"{V9}/pooled_vs_stratified_{label}.tsv", sep="\t", index=False)
    summary = {
        f"{label}_total_pooled": int(total_pooled),
        f"{label}_total_stratum_union": int(total_strat),
        f"{label}_pooled_only_count": int(total_pooled_only),
        f"{label}_pooled_only_frac": total_pooled_only/max(1,total_pooled),
        f"{label}_stratum_only_count": int(total_strat_only),
        f"{label}_stratum_only_frac": total_strat_only/max(1,total_strat),
        f"{label}_sign_flipped_count": int(total_sign_flipped),
        f"{label}_sign_flipped_by_cohort": sign_flipped_by_cohort,
    }
    print(f"\n=== {label.upper()} ===")
    print(df.to_string(index=False))
    print("\nSummary:", json.dumps(summary, indent=2))
    return summary

s_v8 = audit(load_v8, "v8")
s_v9 = audit(load_v9, "gated")

with open(f"{V9}/pooled_vs_stratified_summary.json","w") as f:
    json.dump({**s_v8, **s_v9}, f, indent=2)
print("\n[done]")
