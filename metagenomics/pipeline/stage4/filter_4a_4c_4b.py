#!/usr/bin/env python3
"""Stage 4 steps 4a → (4c if untargeted) → 4b for each cohort.

Order of operations:
  Microbiome (species + species_sgb): 4a quality → 4b redundancy (Spearman ρ>0.99)
  Metabolites:
     - targeted cohorts: 4a quality → 4b redundancy
     - untargeted cohorts: 4a quality → 4c CV top-N → 4b redundancy

Outputs per cohort under analysis/stage4_features/<STUDY>/:
  4a_quality/{species, species_sgb, metabolites}.tsv + filter_log.tsv
  4c_cv_top/metabolites.tsv + cv_ranking.tsv  [untargeted only]
  4b_redundancy/{species, species_sgb, metabolites}.tsv + redundancy_log.tsv
  final/{species, species_sgb, metabolites}.tsv  [convenience copies of last stage]
"""
from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from cohort_config4 import (
    CV_TOP_N,
    META_MISS_MAX,
    META_PREV_TARGETED,
    META_PREV_UNTARGETED,
    ORDER,
    OUT_BASE,
    REDUNDANCY_RHO,
    SPECIES_MEAN_ABUND_MIN,
    SPECIES_PREV_MIN,
    TARGETED,
    UNTARGETED,
    out_dir,
)


def read_matrix(path):
    """Return DataFrame (samples × features) with first col 'Sample' as index."""
    df = pd.read_csv(path, sep="\t", index_col=0, dtype=str, keep_default_na=False)
    # Convert to numeric, '' → NaN
    df = df.replace({"": np.nan})
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


def write_matrix(df, path):
    df.to_csv(path, sep="\t", index=True, index_label="Sample", na_rep="")


def filter_4a_microbiome(df_mpa, source_label, log_rows):
    """Drop constant + low-prevalence + low-abundance species.

    MPA4 abundances are in percent (0–100); apply mean threshold on the
    fraction scale: feature_mean / 100 ≥ SPECIES_MEAN_ABUND_MIN.
    """
    n_in = df_mpa.shape[1]

    # NaN → 0 for prevalence / abundance computation (MPA4 missing = absent)
    M = df_mpa.fillna(0.0)

    prev = (M > 0).mean(axis=0)
    mean_abund_frac = (M.mean(axis=0)) / 100.0

    keep = (prev >= SPECIES_PREV_MIN) & (mean_abund_frac >= SPECIES_MEAN_ABUND_MIN)
    # constant detection
    nonconst = M.nunique(axis=0) > 1
    keep = keep & nonconst

    df_out = df_mpa.loc[:, keep]
    log_rows.append({
        "step": "4a_microbiome",
        "matrix": source_label,
        "n_in": n_in,
        "n_out": int(keep.sum()),
        "dropped_low_prevalence": int(((prev < SPECIES_PREV_MIN)).sum()),
        "dropped_low_abundance": int(((mean_abund_frac < SPECIES_MEAN_ABUND_MIN)).sum()),
        "dropped_constant": int((~nonconst).sum()),
        "dropped_total": n_in - int(keep.sum()),
    })
    return df_out


def filter_4a_metabolites(df_mtb, prev_min, log_rows, label="metabolites"):
    n_in = df_mtb.shape[1]

    # Treat NaN AND zero as "absent" for prevalence; treat NaN alone as "missing".
    miss_frac = df_mtb.isna().mean(axis=0)
    nonmissing_keep = miss_frac < META_MISS_MAX

    M = df_mtb.fillna(0.0)
    prev = (M > 0).mean(axis=0)
    nonconst = M.nunique(axis=0) > 1

    prev_keep = prev >= prev_min
    keep = nonmissing_keep & prev_keep & nonconst

    df_out = df_mtb.loc[:, keep]
    log_rows.append({
        "step": "4a_metabolites",
        "matrix": label,
        "n_in": n_in,
        "n_out": int(keep.sum()),
        "dropped_high_missing": int((~nonmissing_keep).sum()),
        "dropped_low_prevalence": int((~prev_keep & nonmissing_keep).sum()),
        "dropped_constant": int((~nonconst & nonmissing_keep & prev_keep).sum()),
        "dropped_total": n_in - int(keep.sum()),
    })
    return df_out


def filter_4c_cv_top(df_mtb, top_n, log_rows):
    """Keep top N metabolites by CV (sd / |mean|) on non-missing values.

    Imputation for ranking: zeros for missing (consistent with prevalence treatment).
    Returns trimmed df_mtb plus a CV ranking table.
    """
    n_in = df_mtb.shape[1]
    if n_in <= top_n:
        log_rows.append({
            "step": "4c_cv_top",
            "matrix": "metabolites",
            "n_in": n_in,
            "n_out": n_in,
            "kept_threshold_cv": "",
            "dropped_total": 0,
        })
        return df_mtb, None

    M = df_mtb.fillna(0.0)
    means = M.mean(axis=0)
    sds = M.std(axis=0, ddof=1)
    # CV undefined where mean == 0; for those features set CV = 0 (already filtered for prev>=50%)
    cv = pd.Series(np.where(means.abs() > 0, sds / means.abs(), 0.0), index=M.columns)
    cv_sorted = cv.sort_values(ascending=False)
    keep_features = cv_sorted.head(top_n).index
    threshold_cv = float(cv_sorted.iloc[top_n - 1])

    log_rows.append({
        "step": "4c_cv_top",
        "matrix": "metabolites",
        "n_in": n_in,
        "n_out": top_n,
        "kept_threshold_cv": f"{threshold_cv:.6g}",
        "dropped_total": n_in - top_n,
    })
    ranking = pd.DataFrame({
        "feature": cv_sorted.index,
        "cv": cv_sorted.values,
        "mean": means.reindex(cv_sorted.index).values,
        "sd": sds.reindex(cv_sorted.index).values,
        "kept": [f in set(keep_features) for f in cv_sorted.index],
    })
    return df_mtb.loc[:, keep_features], ranking


def filter_4b_redundancy(df, label, log_rows, drop_pairs_log):
    """Spearman ρ > REDUNDANCY_RHO; drop the lower-mean-abundance member.

    Spearman on the rank of each column (NaN → 0). Heuristic: build full rho
    matrix only when feature count is small (<= 1500); otherwise use a
    chunked approach.
    """
    n_in = df.shape[1]
    if n_in <= 1:
        log_rows.append({
            "step": "4b_redundancy",
            "matrix": label,
            "n_in": n_in,
            "n_out": n_in,
            "dropped_redundant": 0,
        })
        return df

    M = df.fillna(0.0)
    means = M.mean(axis=0)

    # Spearman = Pearson on ranks
    R = M.rank(axis=0, method="average")
    # Standardize rank columns
    Rc = R - R.mean(axis=0)
    Rs = Rc / Rc.std(axis=0, ddof=1).replace(0, np.nan)
    Rs = Rs.fillna(0.0)
    n = Rs.shape[0]

    # Compute ρ matrix (features × features)
    # ρ_ij = (1/(n-1)) * Σ Z_i * Z_j
    Zarr = Rs.values
    Cmat = (Zarr.T @ Zarr) / (n - 1)
    # numerical safety
    np.fill_diagonal(Cmat, 1.0)
    np.clip(Cmat, -1.0, 1.0, out=Cmat)

    feat = list(M.columns)
    means_arr = means.values
    drop = set()

    # Iterate upper triangle
    nfeat = len(feat)
    for i in range(nfeat):
        if i in drop:
            continue
        # Find j>i where |rho|>thr; drop the lower-mean of {i, j}
        row = Cmat[i, i + 1:]
        idxs = np.where(np.abs(row) > REDUNDANCY_RHO)[0]
        for off in idxs:
            j = i + 1 + off
            if j in drop:
                continue
            if means_arr[i] >= means_arr[j]:
                drop.add(j)
                drop_pairs_log.append({
                    "matrix": label,
                    "kept": feat[i],
                    "dropped": feat[j],
                    "rho": float(Cmat[i, j]),
                    "kept_mean": float(means_arr[i]),
                    "dropped_mean": float(means_arr[j]),
                })
            else:
                drop.add(i)
                drop_pairs_log.append({
                    "matrix": label,
                    "kept": feat[j],
                    "dropped": feat[i],
                    "rho": float(Cmat[i, j]),
                    "kept_mean": float(means_arr[j]),
                    "dropped_mean": float(means_arr[i]),
                })
                break  # i is dropped; move on
    keep_idx = [k for k in range(nfeat) if k not in drop]
    df_out = df.iloc[:, keep_idx]
    log_rows.append({
        "step": "4b_redundancy",
        "matrix": label,
        "n_in": n_in,
        "n_out": df_out.shape[1],
        "dropped_redundant": n_in - df_out.shape[1],
    })
    return df_out


def process_cohort(study, summary_rows):
    od = out_dir(study)
    rp = f"{od}/raw_paired"
    q = f"{od}/4a_quality"
    cvd = f"{od}/4c_cv_top"
    rd = f"{od}/4b_redundancy"
    fd = f"{od}/final"
    for d in [q, cvd, rd, fd]:
        os.makedirs(d, exist_ok=True)

    log_rows = []
    drop_pairs = []

    # ------------------- microbiome --------------------
    df_sp = read_matrix(f"{rp}/species.tsv")
    df_sgb = read_matrix(f"{rp}/species_sgb.tsv")

    df_sp_q = filter_4a_microbiome(df_sp, "species", log_rows)
    df_sgb_q = filter_4a_microbiome(df_sgb, "species_sgb", log_rows)
    write_matrix(df_sp_q, f"{q}/species.tsv")
    write_matrix(df_sgb_q, f"{q}/species_sgb.tsv")

    df_sp_r = filter_4b_redundancy(df_sp_q, "species", log_rows, drop_pairs)
    df_sgb_r = filter_4b_redundancy(df_sgb_q, "species_sgb", log_rows, drop_pairs)
    write_matrix(df_sp_r, f"{rd}/species.tsv")
    write_matrix(df_sgb_r, f"{rd}/species_sgb.tsv")

    # ------------------- metabolites --------------------
    df_m = read_matrix(f"{rp}/metabolites.tsv")
    is_untargeted = study in UNTARGETED
    prev_min = META_PREV_UNTARGETED if is_untargeted else META_PREV_TARGETED
    df_m_q = filter_4a_metabolites(df_m, prev_min, log_rows)
    write_matrix(df_m_q, f"{q}/metabolites.tsv")

    if is_untargeted:
        df_m_cv, ranking = filter_4c_cv_top(df_m_q, CV_TOP_N, log_rows)
        if ranking is not None:
            ranking.to_csv(f"{cvd}/cv_ranking.tsv", sep="\t", index=False)
        write_matrix(df_m_cv, f"{cvd}/metabolites.tsv")
        df_m_in_for_redun = df_m_cv
    else:
        df_m_in_for_redun = df_m_q

    df_m_r = filter_4b_redundancy(df_m_in_for_redun, "metabolites", log_rows, drop_pairs)
    write_matrix(df_m_r, f"{rd}/metabolites.tsv")

    # ------------------- final convenience copies --------------------
    write_matrix(df_sp_r, f"{fd}/species.tsv")
    write_matrix(df_sgb_r, f"{fd}/species_sgb.tsv")
    write_matrix(df_m_r, f"{fd}/metabolites.tsv")

    # ------------------- per-cohort logs --------------------
    log_path_step = f"{od}/filter_log.tsv"
    log_keys = sorted({k for r in log_rows for k in r.keys()}, key=lambda x: (
        # stable order
        ["step", "matrix", "n_in", "n_out",
         "dropped_total",
         "dropped_low_prevalence", "dropped_low_abundance",
         "dropped_high_missing", "dropped_constant",
         "dropped_redundant", "kept_threshold_cv"].index(x)
        if x in [
            "step", "matrix", "n_in", "n_out", "dropped_total",
            "dropped_low_prevalence", "dropped_low_abundance",
            "dropped_high_missing", "dropped_constant",
            "dropped_redundant", "kept_threshold_cv"
        ] else 99,
    ))
    with open(log_path_step, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=log_keys)
        w.writeheader()
        for r in log_rows:
            w.writerow({k: r.get(k, "") for k in log_keys})

    if drop_pairs:
        with open(f"{od}/redundancy_pairs.tsv", "w", newline="", encoding="utf-8") as fh:
            cols = ["matrix", "kept", "dropped", "rho", "kept_mean", "dropped_mean"]
            w = csv.DictWriter(fh, delimiter="\t", fieldnames=cols)
            w.writeheader()
            for r in drop_pairs:
                w.writerow(r)

    summary_rows.append({
        "cohort": study,
        "platform": "untargeted" if is_untargeted else "targeted",
        "n_paired": df_sp.shape[0],
        "species_in": df_sp.shape[1],
        "species_4a": df_sp_q.shape[1],
        "species_final": df_sp_r.shape[1],
        "species_sgb_in": df_sgb.shape[1],
        "species_sgb_final": df_sgb_r.shape[1],
        "metabolites_in": df_m.shape[1],
        "metabolites_4a": df_m_q.shape[1],
        "metabolites_final": df_m_r.shape[1],
        "n_redundant_pairs_dropped": len(drop_pairs),
    })

    print(
        f"[{study}] paired={df_sp.shape[0]}  "
        f"species: {df_sp.shape[1]}→{df_sp_q.shape[1]}→{df_sp_r.shape[1]}  "
        f"sgb: {df_sgb.shape[1]}→{df_sgb_q.shape[1]}→{df_sgb_r.shape[1]}  "
        f"metabolites: {df_m.shape[1]}→{df_m_q.shape[1]}"
        + (f"→{df_m_in_for_redun.shape[1]}" if is_untargeted else "")
        + f"→{df_m_r.shape[1]}",
        flush=True,
    )


def main():
    print("Stage 4 — quality + CV + redundancy filters", flush=True)
    summary = []
    for s in ORDER:
        process_cohort(s, summary)
    sum_path = f"{OUT_BASE}/stage4_summary.tsv"
    cols = list(summary[0].keys())
    with open(sum_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=cols)
        w.writeheader()
        for r in summary:
            w.writerow(r)
    print(f"Roll-up: {sum_path}", flush=True)


if __name__ == "__main__":
    main()
