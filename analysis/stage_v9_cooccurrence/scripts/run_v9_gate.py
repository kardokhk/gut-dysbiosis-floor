#!/usr/bin/env python3
"""
Stage v9: Co-occurrence-gated bipartite microbe-metabolite edges.

Primary gate: prev_species>=0.30 AND prev_metabolite>=0.30 AND
              joint_prevalence>=0.20 AND joint_nonzero_count>=10
Re-compute Spearman rho on joint-presence subset using CLR species and
z-scored metabolites; BH-FDR within stratum; retain |rho|>=0.3 and FDR<=0.05.
"""
import os, sys, json, glob, math
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = "/home/kardokhk/work/Omics/analysis/analysis"
OUT_ROOT = os.path.join(ROOT, "stage_v9_cooccurrence")

COHORTS = {
    "YACHIDA_CRC_2019":               ["Healthy","HS","MP","Stage_I_II","Stage_III_IV","pooled"],
    "ERAWIJANTARI_GASTRIC_CANCER_2020":["Healthy","Gastrectomy","pooled"],   # we keep Healthy + Gastrectomy + pooled (no GastricCancer in metadata; user spec mismatch resolved by data)
    "FRANZOSA_IBD_2019":              ["Control","CD","UC","pooled"],
    "iHMP_IBDMDB_2019":               ["nonIBD","CD","UC","pooled"],
    "MARS_IBS_2020":                  ["H","C","D","pooled"],
    "WANG_ESRD_2020":                 ["Control","ESRD","pooled"],
}
# But user explicitly listed: ERAWIJANTARI: Healthy, GastricCancer (skip Gastrectomy)
# The Stage6 strata list shows only Healthy, Gastrectomy, pooled (Gastrectomy is the case arm).
# Stage6 reports 0 edges for Gastrectomy spearman -> skip per user rule. So ERAWIJANTARI: Healthy + pooled.
COHORTS["ERAWIJANTARI_GASTRIC_CANCER_2020"] = ["Healthy","pooled"]
# Note: YACHIDA "CRC" stratum does not exist as a single label in the metadata
# (CRC = HS + MP + Stage_*). The Stage6 strata are HS/MP/Stage_0/I_II/III_IV.
# Skip Stage_0 (0 edges). Final list: Healthy, HS, MP, Stage_I_II, Stage_III_IV, pooled.

LOD_QUANTILE = 0.10  # for cohorts with no zeros (WANG, MARS) treat lowest decile as "below LOD"

def load_metadata(cohort):
    p = f"{ROOT}/stage4_features/{cohort}/4d_ancom/inputs/metadata.tsv"
    md = pd.read_csv(p, sep="\t", dtype={"sample_id": str})
    md["sample_id"] = md["sample_id"].astype(str)
    return md

def load_features(cohort):
    sp_raw  = pd.read_csv(f"{ROOT}/stage4_features/{cohort}/final/species.tsv",
                          sep="\t", dtype={"Sample": str}).set_index("Sample")
    met_raw = pd.read_csv(f"{ROOT}/stage4_features/{cohort}/final/metabolites.tsv",
                          sep="\t", dtype={"Sample": str}).set_index("Sample")
    sp_clr  = pd.read_csv(f"{ROOT}/stage5_transformed/{cohort}/species_clr.tsv",
                          sep="\t", dtype={"Sample": str}).set_index("Sample")
    met_z   = pd.read_csv(f"{ROOT}/stage5_transformed/{cohort}/metabolites_knn_zscore.tsv",
                          sep="\t", dtype={"Sample": str}).set_index("Sample")
    sp_raw.index  = sp_raw.index.astype(str)
    met_raw.index = met_raw.index.astype(str)
    sp_clr.index  = sp_clr.index.astype(str)
    met_z.index   = met_z.index.astype(str)
    return sp_raw, met_raw, sp_clr, met_z

def metabolite_detection_mask(met_raw_stratum):
    """Return Boolean DataFrame: True = detected/non-missing."""
    arr = met_raw_stratum.values.astype(float)
    nan_frac = np.isnan(arr).mean()
    zero_frac = ((arr == 0) & ~np.isnan(arr)).mean()
    if zero_frac < 1e-4:
        # No zeros: use LOD quantile floor per metabolite (across stratum samples).
        # Below-decile -> not detected.  NaN -> not detected.
        floor = np.nanquantile(arr, LOD_QUANTILE, axis=0, keepdims=True)
        det = (arr > floor) & ~np.isnan(arr)
        proxy = "lod_q10"
    else:
        # Use explicit zero/NaN as not-detected
        det = (arr > 0) & ~np.isnan(arr)
        proxy = "explicit_zero"
    return pd.DataFrame(det, index=met_raw_stratum.index, columns=met_raw_stratum.columns), proxy

def species_present_mask(sp_raw_stratum):
    arr = sp_raw_stratum.values.astype(float)
    det = (arr > 0) & ~np.isnan(arr)
    return pd.DataFrame(det, index=sp_raw_stratum.index, columns=sp_raw_stratum.columns)

def process_stratum(cohort, stratum):
    """Process one (cohort, stratum, spearman) and write outputs."""
    out_dir = os.path.join(OUT_ROOT, cohort, stratum)
    os.makedirs(out_dir, exist_ok=True)

    md = load_metadata(cohort)
    if stratum == "pooled":
        samples = md["sample_id"].astype(str).tolist()
    else:
        samples = md.loc[md["Study.Group"] == stratum, "sample_id"].astype(str).tolist()

    sp_raw, met_raw, sp_clr, met_z = load_features(cohort)

    # restrict to samples in stratum that also exist across all four matrices
    keep = [s for s in samples if s in sp_raw.index and s in met_raw.index
            and s in sp_clr.index and s in met_z.index]
    n = len(keep)
    if n == 0:
        return {"cohort": cohort, "stratum": stratum, "n_samples": 0,
                "n_v8_edges": 0, "n_passed_coprev_gate": 0, "n_v9_gated_edges": 0,
                "retention_rate": np.nan, "fraction_negative_edges_v8": np.nan,
                "fraction_negative_edges_v9": np.nan,
                "metabolite_detection_proxy": "n/a", "error": "no samples"}

    sp_raw_s  = sp_raw.loc[keep]
    met_raw_s = met_raw.loc[keep]
    sp_clr_s  = sp_clr.loc[keep]
    met_z_s   = met_z.loc[keep]

    sp_present = species_present_mask(sp_raw_s)
    met_detect, met_proxy = metabolite_detection_mask(met_raw_s)

    # Load v8 edges (bipartite already, but enforce)
    v8_path = f"{ROOT}/stage6_networks/{cohort}/spearman/{stratum}/edges_fdr05.tsv"
    if not os.path.exists(v8_path):
        return {"cohort": cohort, "stratum": stratum, "n_samples": n,
                "n_v8_edges": 0, "n_passed_coprev_gate": 0, "n_v9_gated_edges": 0,
                "retention_rate": np.nan, "fraction_negative_edges_v8": np.nan,
                "fraction_negative_edges_v9": np.nan,
                "metabolite_detection_proxy": met_proxy, "error": "no v8 edges file"}
    v8 = pd.read_csv(v8_path, sep="\t")
    # Bipartite filter: species column starts with k__ and metabolite column is in met_z columns
    sp_cols_set = set(sp_clr_s.columns)
    met_cols_set = set(met_z_s.columns)
    v8_bip = v8[v8["species"].isin(sp_cols_set) & v8["metabolite"].isin(met_cols_set)].copy()
    n_v8 = len(v8_bip)
    if n_v8 == 0:
        return {"cohort": cohort, "stratum": stratum, "n_samples": n,
                "n_v8_edges": 0, "n_passed_coprev_gate": 0, "n_v9_gated_edges": 0,
                "retention_rate": np.nan, "fraction_negative_edges_v8": np.nan,
                "fraction_negative_edges_v9": np.nan,
                "metabolite_detection_proxy": met_proxy, "error": "no bipartite v8 edges"}
    frac_neg_v8 = float((v8_bip["rho"] < 0).mean())

    # Pre-compute marginal prevalences
    prev_sp  = sp_present.mean(axis=0)   # Series indexed by species
    prev_met = met_detect.mean(axis=0)   # Series indexed by metabolite

    # Compute gate stats per v8 edge (operate on V8 edges only - efficient and meets spec)
    sps = v8_bip["species"].values
    mts = v8_bip["metabolite"].values

    # Build matrices: species_present and met_detect aligned over the same sample order
    sp_arr_present  = sp_present.reindex(columns=v8_bip["species"].unique()).values  # (n_samples, n_sp_unique)
    met_arr_detect  = met_detect.reindex(columns=v8_bip["metabolite"].unique()).values
    sp_idx = {c:i for i,c in enumerate(v8_bip["species"].unique())}
    met_idx = {c:i for i,c in enumerate(v8_bip["metabolite"].unique())}

    # Joint nonzero count per edge
    joint_cnt = np.empty(n_v8, dtype=np.int64)
    for i in range(n_v8):
        joint_cnt[i] = int((sp_arr_present[:, sp_idx[sps[i]]] & met_arr_detect[:, met_idx[mts[i]]]).sum())

    prev_sp_arr  = prev_sp.reindex(sps).values
    prev_met_arr = prev_met.reindex(mts).values
    joint_prev   = joint_cnt / float(n)

    gate = (prev_sp_arr >= 0.30) & (prev_met_arr >= 0.30) & \
           (joint_prev >= 0.20) & (joint_cnt >= 10)

    v8_bip = v8_bip.assign(prev_species=prev_sp_arr,
                           prev_metabolite=prev_met_arr,
                           joint_nonzero_count=joint_cnt,
                           joint_prevalence=joint_prev,
                           passed_gate=gate)

    gated = v8_bip[gate].copy()
    n_pass = len(gated)
    if n_pass == 0:
        gated.to_csv(os.path.join(out_dir, "edges_with_coprev.tsv"), sep="\t", index=False)
        pd.DataFrame(columns=list(gated.columns)+["rho_jp","pval_jp","qval_jp"]).to_csv(
            os.path.join(out_dir, "edges_gated_fdr05.tsv"), sep="\t", index=False)
        return {"cohort": cohort, "stratum": stratum, "n_samples": n,
                "n_v8_edges": int(n_v8), "n_passed_coprev_gate": 0, "n_v9_gated_edges": 0,
                "retention_rate": 0.0, "fraction_negative_edges_v8": frac_neg_v8,
                "fraction_negative_edges_v9": np.nan,
                "metabolite_detection_proxy": met_proxy}

    # Re-compute Spearman rho on joint-presence subset using CLR species + z-met
    sp_clr_arr = sp_clr_s.values
    met_z_arr  = met_z_s.values
    sp_col_lookup  = {c:i for i,c in enumerate(sp_clr_s.columns)}
    met_col_lookup = {c:i for i,c in enumerate(met_z_s.columns)}
    sp_pres_arr2  = sp_present[gated["species"].unique()].values
    met_det_arr2  = met_detect[gated["metabolite"].unique()].values
    sp_u_idx = {c:i for i,c in enumerate(gated["species"].unique())}
    met_u_idx = {c:i for i,c in enumerate(gated["metabolite"].unique())}

    rho_jp  = np.empty(n_pass)
    pval_jp = np.empty(n_pass)
    n_jp    = np.empty(n_pass, dtype=np.int64)
    sps_g = gated["species"].values
    mts_g = gated["metabolite"].values
    for i in range(n_pass):
        si = sp_col_lookup[sps_g[i]]
        mi = met_col_lookup[mts_g[i]]
        joint_mask = sp_pres_arr2[:, sp_u_idx[sps_g[i]]] & met_det_arr2[:, met_u_idx[mts_g[i]]]
        # also drop any NaN in CLR/z (shouldn't exist post-imputation, but safe)
        x = sp_clr_arr[joint_mask, si]
        y = met_z_arr[joint_mask, mi]
        finite = np.isfinite(x) & np.isfinite(y)
        x = x[finite]; y = y[finite]
        n_jp[i] = len(x)
        if len(x) < 3:
            rho_jp[i] = np.nan; pval_jp[i] = np.nan
        else:
            r, p = stats.spearmanr(x, y)
            rho_jp[i] = r if np.isfinite(r) else np.nan
            pval_jp[i] = p if np.isfinite(p) else 1.0

    # BH-FDR over valid pvals
    valid = np.isfinite(pval_jp)
    qval_jp = np.full(n_pass, np.nan)
    if valid.any():
        _, q_v, _, _ = multipletests(pval_jp[valid], method="fdr_bh")
        qval_jp[valid] = q_v
    gated = gated.assign(rho_jp=rho_jp, pval_jp=pval_jp, qval_jp=qval_jp, n_joint=n_jp)

    # Write coprev-pass table
    gated.to_csv(os.path.join(out_dir, "edges_with_coprev.tsv"), sep="\t", index=False)

    keep_mask = (gated["qval_jp"] <= 0.05) & (gated["rho_jp"].abs() >= 0.3)
    v9 = gated[keep_mask].copy()
    v9.to_csv(os.path.join(out_dir, "edges_gated_fdr05.tsv"), sep="\t", index=False)

    n_v9 = len(v9)
    frac_neg_v9 = float((v9["rho_jp"] < 0).mean()) if n_v9 > 0 else np.nan
    retention = n_v9 / float(n_v8) if n_v8 > 0 else np.nan

    return {"cohort": cohort, "stratum": stratum, "n_samples": n,
            "n_v8_edges": int(n_v8),
            "n_passed_coprev_gate": int(n_pass),
            "n_v9_gated_edges": int(n_v9),
            "retention_rate": float(retention),
            "fraction_negative_edges_v8": frac_neg_v8,
            "fraction_negative_edges_v9": frac_neg_v9,
            "metabolite_detection_proxy": met_proxy}


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    tasks = [(c,s) for c, strata in COHORTS.items() for s in strata]
    rows = []
    # Parallelize with workers <=30
    with ProcessPoolExecutor(max_workers=min(20, len(tasks))) as ex:
        futs = {ex.submit(process_stratum, c, s): (c,s) for c,s in tasks}
        for f in as_completed(futs):
            c, s = futs[f]
            try:
                r = f.result()
                print(f"[done] {c}/{s}: v8={r.get('n_v8_edges')} pass_gate={r.get('n_passed_coprev_gate')} v9={r.get('n_v9_gated_edges')} ret={r.get('retention_rate')}")
                rows.append(r)
            except Exception as e:
                print(f"[ERROR] {c}/{s}: {e}")
                rows.append({"cohort": c, "stratum": s, "error": str(e)})
    df = pd.DataFrame(rows)
    cols = ["cohort","stratum","n_samples","n_v8_edges","n_passed_coprev_gate",
            "n_v9_gated_edges","retention_rate",
            "fraction_negative_edges_v8","fraction_negative_edges_v9",
            "metabolite_detection_proxy"]
    df = df[[c for c in cols if c in df.columns]]
    df.to_csv(os.path.join(OUT_ROOT, "retention_summary.tsv"), sep="\t", index=False)
    print("[summary] written.")

if __name__ == "__main__":
    main()
