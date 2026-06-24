#!/usr/bin/env python
"""Stage 5 — Transformations.

Microbiome (species, species_sgb): CLR with pseudocount 1e-6, stratified by Study.Group.
Metabolome (filtered): KNN imputation (k=5) + z-score, stratified by Study.Group.

Inputs  : analysis/stage4_features/<STUDY>/final/{species,species_sgb,metabolites}.tsv
        + metabolomics/harmonised/<STUDY>/metabolites_metadata.tsv (Sample, Study.Group)
Outputs : analysis/stage5_transformed/<STUDY>/{species_clr,species_sgb_clr,metabolites_knn_zscore}.tsv
        + transformation_log.tsv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

REPO_ROOT = Path(__file__).resolve().parents[3]
PSEUDOCOUNT = 1e-6
KNN_K = 5


def load_groups(study: str) -> pd.Series:
    meta = pd.read_csv(
        REPO_ROOT / "metabolomics" / "harmonised" / study / "metabolites_metadata.tsv",
        sep="\t",
        dtype={"Sample": str},
    )
    if "Study.Group" not in meta.columns or "Sample" not in meta.columns:
        raise SystemExit(f"[{study}] metadata missing Sample / Study.Group")
    return meta.set_index("Sample")["Study.Group"]


def clr_stratified(df: pd.DataFrame, groups: pd.Series, log_rows: list, label: str) -> pd.DataFrame:
    """CLR per sample within strata. df: samples × features (MPA4 percent units)."""
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    sample_groups = groups.reindex(df.index)
    if sample_groups.isna().any():
        missing = sample_groups[sample_groups.isna()].index.tolist()
        raise SystemExit(f"[{label}] {len(missing)} samples lack Study.Group: {missing[:5]}...")

    for grp, idx in sample_groups.groupby(sample_groups).groups.items():
        sub = df.loc[idx].astype(float)
        # Renormalise to relative abundance per sample (defensive: MPA4 rows ≈ 100 but feature filtering may have dropped some).
        row_sums = sub.sum(axis=1).replace(0, np.nan)
        rel = sub.div(row_sums, axis=0).fillna(0.0)
        rel = rel + PSEUDOCOUNT
        log_rel = np.log(rel)
        clr = log_rel.sub(log_rel.mean(axis=1), axis=0)
        out.loc[idx] = clr
        log_rows.append(
            {
                "matrix": label,
                "stratum": grp,
                "n_samples": int(len(idx)),
                "n_features": int(df.shape[1]),
                "n_imputed_cells": 0,
                "n_constant_features_zeroed": 0,
                "note": f"CLR pseudocount={PSEUDOCOUNT:g}",
            }
        )
    return out.astype(float)


def knn_zscore_stratified(
    df: pd.DataFrame, groups: pd.Series, log_rows: list, label: str
) -> pd.DataFrame:
    """Per-stratum KNN imputation (k=5) then z-score per feature."""
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    sample_groups = groups.reindex(df.index)
    if sample_groups.isna().any():
        missing = sample_groups[sample_groups.isna()].index.tolist()
        raise SystemExit(f"[{label}] {len(missing)} samples lack Study.Group: {missing[:5]}...")

    for grp, idx in sample_groups.groupby(sample_groups).groups.items():
        sub = df.loc[idx].astype(float).copy()
        # Treat both NaN and explicit zeros from upstream as already-quantified;
        # only NaNs are imputed (Stage 4 quality already enforces low-missing thresholds).
        n_missing_before = int(sub.isna().sum().sum())

        k = min(KNN_K, max(1, len(idx) - 1))
        imputer = KNNImputer(n_neighbors=k, weights="uniform")
        imputed = pd.DataFrame(
            imputer.fit_transform(sub.values),
            index=sub.index,
            columns=sub.columns,
        )

        means = imputed.mean(axis=0)
        sds = imputed.std(axis=0, ddof=1)
        constant_mask = (sds == 0) | sds.isna()
        n_constant = int(constant_mask.sum())
        # Avoid div-by-zero: replace 0/NaN sd with 1, then zero those features post hoc.
        sds_safe = sds.where(~constant_mask, 1.0)
        z = (imputed - means) / sds_safe
        if n_constant:
            z.loc[:, constant_mask] = 0.0
        out.loc[idx] = z
        log_rows.append(
            {
                "matrix": label,
                "stratum": grp,
                "n_samples": int(len(idx)),
                "n_features": int(df.shape[1]),
                "n_imputed_cells": n_missing_before,
                "n_constant_features_zeroed": n_constant,
                "note": f"KNN k={k}; z-score ddof=1",
            }
        )
    return out.astype(float)


def transform_cohort(study: str) -> dict:
    in_dir = REPO_ROOT / "analysis" / "stage4_features" / study / "final"
    out_dir = REPO_ROOT / "analysis" / "stage5_transformed" / study
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = load_groups(study)
    log_rows: list = []

    species = pd.read_csv(in_dir / "species.tsv", sep="\t", index_col=0)
    species.index = species.index.astype(str)
    sgb = pd.read_csv(in_dir / "species_sgb.tsv", sep="\t", index_col=0)
    sgb.index = sgb.index.astype(str)
    metab = pd.read_csv(in_dir / "metabolites.tsv", sep="\t", index_col=0)
    metab.index = metab.index.astype(str)

    species_clr = clr_stratified(species, groups, log_rows, "species")
    sgb_clr = clr_stratified(sgb, groups, log_rows, "species_sgb")
    metab_z = knn_zscore_stratified(metab, groups, log_rows, "metabolites")

    species_clr.to_csv(out_dir / "species_clr.tsv", sep="\t")
    sgb_clr.to_csv(out_dir / "species_sgb_clr.tsv", sep="\t")
    metab_z.to_csv(out_dir / "metabolites_knn_zscore.tsv", sep="\t")

    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(out_dir / "transformation_log.tsv", sep="\t", index=False)

    return {
        "study": study,
        "n_samples": int(species_clr.shape[0]),
        "n_strata": int(groups.reindex(species_clr.index).nunique()),
        "n_species": int(species_clr.shape[1]),
        "n_species_sgb": int(sgb_clr.shape[1]),
        "n_metabolites": int(metab_z.shape[1]),
        "n_metab_imputed_cells": int(
            log_df.loc[log_df["matrix"] == "metabolites", "n_imputed_cells"].sum()
        ),
        "n_metab_constant_zeroed": int(
            log_df.loc[log_df["matrix"] == "metabolites", "n_constant_features_zeroed"].sum()
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    args = ap.parse_args()
    summary = transform_cohort(args.study)
    print(
        f"[{summary['study']}] n={summary['n_samples']} strata={summary['n_strata']} "
        f"species={summary['n_species']} sgb={summary['n_species_sgb']} "
        f"metab={summary['n_metabolites']} imputed={summary['n_metab_imputed_cells']} "
        f"const0={summary['n_metab_constant_zeroed']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
