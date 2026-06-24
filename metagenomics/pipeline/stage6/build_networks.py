#!/usr/bin/env python
"""Stage 6 — Network construction.

Per-cohort, stratified by Study.Group (and a 'pooled' all-samples network):

  * Primary  : Spearman ρ on (species_clr, metabolites_knn_zscore), BH-FDR within stratum.
  * Sensitivity: partial Spearman adjusting for available covariates (Age, Sex, BMI, Antibiotics).
  * Sidecar  : primary Spearman repeated on species_sgb_clr (SGB-resolution sensitivity track).

Edge filter: |ρ| ≥ 0.3 AND q ≤ {0.05 (headline), 0.10 (discovery supplement)}.

Inputs
------
analysis/stage5_transformed/<STUDY>/{species_clr,species_sgb_clr,metabolites_knn_zscore}.tsv
analysis/stage4_features/<STUDY>/4d_ancom/inputs/metadata.tsv  (Sample, Study.Group, Age, Sex, BMI, Antibiotics)

Outputs
-------
analysis/stage6_networks/<STUDY>/{spearman, partial_spearman, spearman_sgb}/<stratum_or_pooled>/{all_pairs,edges_fdr05,edges_fdr10}.tsv
analysis/stage6_networks/<STUDY>/{covariates_used.tsv, network_summary.tsv}
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t

try:
    from scipy.stats import false_discovery_control
except ImportError:  # pragma: no cover  (scipy <1.11)
    false_discovery_control = None

REPO_ROOT = Path(__file__).resolve().parents[3]
RHO_MIN = 0.3
FDR_HEADLINE = 0.05
FDR_DISCOVERY = 0.10
COVAR_NUMERIC = ["Age", "BMI"]
COVAR_CATEGORICAL = ["Sex", "Antibiotics"]


# ---------- helpers ----------

def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    if false_discovery_control is not None:
        return false_discovery_control(pvals, method="bh")
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q_sorted = np.minimum(q_sorted, 1.0)
    out = np.empty_like(q_sorted)
    out[order] = q_sorted
    return out


def rank_columns(arr: np.ndarray) -> np.ndarray:
    """Per-column rank with average ties; arr: n_rows × n_cols."""
    return np.apply_along_axis(rankdata, 0, arr)


def spearman_pq(rs: np.ndarray, rm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spearman ρ + two-sided p (t-distribution) between every column of rs and rm.

    rs: n × p (already rank-transformed); rm: n × q (already rank-transformed).
    Returns (rho, pval), both p × q. NaN where degenerate.
    """
    n = rs.shape[0]
    rsc = rs - rs.mean(axis=0, keepdims=True)
    rmc = rm - rm.mean(axis=0, keepdims=True)
    sd_s = np.sqrt((rsc ** 2).sum(axis=0))
    sd_m = np.sqrt((rmc ** 2).sum(axis=0))
    denom = np.outer(sd_s, sd_m)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = (rsc.T @ rmc) / denom
    rho = np.where(denom == 0, np.nan, rho)
    rho_clipped = np.clip(rho, -0.9999999, 0.9999999)
    df = max(n - 2, 1)
    t_stat = rho_clipped * np.sqrt(df / (1.0 - rho_clipped ** 2))
    pval = 2.0 * student_t.sf(np.abs(t_stat), df=df)
    pval = np.where(np.isnan(rho), np.nan, pval)
    return rho, pval


def partial_spearman_pq(
    rs: np.ndarray, rm: np.ndarray, C: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Partial Spearman: residualise rank columns on covariates, then Pearson on residuals.

    rs: n × p (ranks); rm: n × q (ranks); C: n × k design matrix (with intercept).
    Returns (rho_partial, pval), both p × q. df = n - 2 - k_eff.
    """
    n = rs.shape[0]
    # Hat matrix: H = C (CᵀC)⁻¹ Cᵀ via pinv (handles rank-deficient C, e.g., from one-hot collinearity).
    Cpinv = np.linalg.pinv(C)
    H = C @ Cpinv
    res_s = rs - H @ rs
    res_m = rm - H @ rm
    sd_s = np.sqrt((res_s ** 2).sum(axis=0))
    sd_m = np.sqrt((res_m ** 2).sum(axis=0))
    denom = np.outer(sd_s, sd_m)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = (res_s.T @ res_m) / denom
    rho = np.where(denom == 0, np.nan, rho)
    rho_clipped = np.clip(rho, -0.9999999, 0.9999999)
    k_eff = np.linalg.matrix_rank(C)
    df = max(n - 2 - (k_eff - 1), 1)  # subtract 1 to exclude intercept from k_eff
    t_stat = rho_clipped * np.sqrt(df / (1.0 - rho_clipped ** 2))
    pval = 2.0 * student_t.sf(np.abs(t_stat), df=df)
    pval = np.where(np.isnan(rho), np.nan, pval)
    return rho, pval


def build_design_matrix(meta_sub: pd.DataFrame, available: dict) -> tuple[np.ndarray, list]:
    """Return (n × k design matrix with intercept, list of column names)."""
    cols = []
    arrays = [np.ones(len(meta_sub))]  # intercept
    names = ["(intercept)"]
    for c in COVAR_NUMERIC:
        if available.get(c):
            v = pd.to_numeric(meta_sub[c], errors="coerce").to_numpy()
            arrays.append(v)
            names.append(c)
    for c in COVAR_CATEGORICAL:
        if available.get(c):
            v = meta_sub[c].astype(str).str.strip()
            v = v.replace({"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan, "-": np.nan})
            dummies = pd.get_dummies(v, prefix=c, dummy_na=False, drop_first=True).astype(float)
            for col in dummies.columns:
                arrays.append(dummies[col].to_numpy())
                names.append(col)
    C = np.column_stack(arrays).astype(float)
    return C, names


def detect_covariate_availability(meta: pd.DataFrame) -> dict:
    """A covariate is 'available' if at least 80% of paired samples have a non-empty value."""
    avail = {}
    for c in COVAR_NUMERIC + COVAR_CATEGORICAL:
        if c not in meta.columns:
            avail[c] = False
            continue
        col = meta[c]
        if col.dtype == object:
            non_empty = col.astype(str).str.strip().replace({"": np.nan, "nan": np.nan, "-": np.nan})
            present = non_empty.notna().mean()
        else:
            present = pd.to_numeric(col, errors="coerce").notna().mean()
        avail[c] = present >= 0.8
    return avail


def stratum_iter(samples: pd.Index, groups: pd.Series) -> dict:
    """Yield strata + a 'pooled' group at the end."""
    out = {}
    g = groups.reindex(samples)
    for grp in sorted(g.dropna().unique()):
        out[str(grp)] = samples[g == grp]
    out["pooled"] = samples
    return out


# ---------- main per-method workhorse ----------

def run_method(
    species: pd.DataFrame,
    metab: pd.DataFrame,
    meta: pd.DataFrame,
    out_root: Path,
    method: str,  # "spearman" or "partial_spearman"
    available: dict,
    summary_rows: list,
) -> None:
    sample_index = species.index  # already aligned with metab
    strata = stratum_iter(sample_index, meta["Study.Group"])

    sp_cols = species.columns.to_numpy()
    mb_cols = metab.columns.to_numpy()

    for stratum, idx in strata.items():
        sub_s = species.loc[idx]
        sub_m = metab.loc[idx]
        n_s = len(idx)

        if method == "partial_spearman":
            # Drop samples with any required covariate missing
            req_cols = [c for c in COVAR_NUMERIC if available.get(c)] + [
                c for c in COVAR_CATEGORICAL if available.get(c)
            ]
            if not req_cols:
                # No covariates available → skip partial Spearman (would equal plain Spearman)
                continue
            meta_sub = meta.loc[idx, req_cols].copy()
            for c in COVAR_NUMERIC:
                if c in meta_sub.columns:
                    meta_sub[c] = pd.to_numeric(meta_sub[c], errors="coerce")
            for c in COVAR_CATEGORICAL:
                if c in meta_sub.columns:
                    meta_sub[c] = (
                        meta_sub[c].astype(str).str.strip()
                        .replace({"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan, "-": np.nan})
                    )
            keep_mask = meta_sub.notna().all(axis=1).values
            kept_idx = idx[keep_mask]
            n_dropped = int((~keep_mask).sum())
            if len(kept_idx) < 5:
                continue
            sub_s = species.loc[kept_idx]
            sub_m = metab.loc[kept_idx]
            meta_sub = meta_sub.loc[kept_idx]
            C, design_names = build_design_matrix(meta_sub, available)
            rs = rank_columns(sub_s.to_numpy(dtype=float))
            rm = rank_columns(sub_m.to_numpy(dtype=float))
            # Rank-transform numerical covariates
            C_eff = C.copy()
            for j, name in enumerate(design_names):
                if name in COVAR_NUMERIC:
                    C_eff[:, j] = rankdata(C[:, j])
            rho, pval = partial_spearman_pq(rs, rm, C_eff)
            n_eff = len(kept_idx)
        else:
            rs = rank_columns(sub_s.to_numpy(dtype=float))
            rm = rank_columns(sub_m.to_numpy(dtype=float))
            rho, pval = spearman_pq(rs, rm)
            n_eff = n_s
            n_dropped = 0

        # Flatten to long table
        flat_rho = rho.ravel()
        flat_p = pval.ravel()
        valid = ~np.isnan(flat_rho) & ~np.isnan(flat_p)
        if not valid.any():
            continue
        # Build (species, metab) names via meshgrid
        sp_grid, mb_grid = np.meshgrid(sp_cols, mb_cols, indexing="ij")
        df_long = pd.DataFrame(
            {
                "species": sp_grid.ravel()[valid],
                "metabolite": mb_grid.ravel()[valid],
                "rho": flat_rho[valid],
                "pval": flat_p[valid],
            }
        )
        df_long["qval"] = bh_fdr(df_long["pval"].to_numpy())

        out_dir = out_root / method / stratum
        out_dir.mkdir(parents=True, exist_ok=True)
        df_long.to_csv(out_dir / "all_pairs.tsv", sep="\t", index=False)

        for fdr_thr, suffix in [(FDR_HEADLINE, "fdr05"), (FDR_DISCOVERY, "fdr10")]:
            edges = df_long[(df_long["rho"].abs() >= RHO_MIN) & (df_long["qval"] <= fdr_thr)]
            edges = edges.sort_values(["qval", "rho"], key=lambda c: c if c.name == "qval" else c.abs(), ascending=[True, False])
            edges.to_csv(out_dir / f"edges_{suffix}.tsv", sep="\t", index=False)

        n_pos05 = int(((df_long["rho"] >= RHO_MIN) & (df_long["qval"] <= FDR_HEADLINE)).sum())
        n_neg05 = int(((df_long["rho"] <= -RHO_MIN) & (df_long["qval"] <= FDR_HEADLINE)).sum())
        n_pos10 = int(((df_long["rho"] >= RHO_MIN) & (df_long["qval"] <= FDR_DISCOVERY)).sum())
        n_neg10 = int(((df_long["rho"] <= -RHO_MIN) & (df_long["qval"] <= FDR_DISCOVERY)).sum())

        summary_rows.append(
            {
                "method": method,
                "stratum": stratum,
                "n_samples_input": n_s,
                "n_samples_used": n_eff,
                "n_dropped_covar_missing": n_dropped,
                "n_species": species.shape[1],
                "n_metabolites": metab.shape[1],
                "n_pairs_tested": int(valid.sum()),
                "edges_pos_fdr05": n_pos05,
                "edges_neg_fdr05": n_neg05,
                "edges_pos_fdr10": n_pos10,
                "edges_neg_fdr10": n_neg10,
            }
        )


# ---------- per-cohort entry point ----------

def run_cohort(study: str) -> dict:
    s5 = REPO_ROOT / "analysis" / "stage5_transformed" / study
    s4_meta = REPO_ROOT / "analysis" / "stage4_features" / study / "4d_ancom" / "inputs" / "metadata.tsv"
    out_root = REPO_ROOT / "analysis" / "stage6_networks" / study
    out_root.mkdir(parents=True, exist_ok=True)

    species = pd.read_csv(s5 / "species_clr.tsv", sep="\t", index_col=0)
    species.index = species.index.astype(str)
    sgb = pd.read_csv(s5 / "species_sgb_clr.tsv", sep="\t", index_col=0)
    sgb.index = sgb.index.astype(str)
    metab = pd.read_csv(s5 / "metabolites_knn_zscore.tsv", sep="\t", index_col=0)
    metab.index = metab.index.astype(str)

    meta = pd.read_csv(s4_meta, sep="\t", dtype={"sample_id": str})
    meta = meta.set_index("sample_id")
    meta = meta.reindex(species.index)
    if meta["Study.Group"].isna().any():
        bad = meta.index[meta["Study.Group"].isna()].tolist()
        raise SystemExit(f"[{study}] samples missing Study.Group in 4d metadata: {bad[:5]}...")

    available = detect_covariate_availability(meta)
    cov_df = pd.DataFrame(
        {"covariate": list(available.keys()), "available": list(available.values())}
    )
    cov_df.to_csv(out_root / "covariates_used.tsv", sep="\t", index=False)

    summary_rows: list = []
    # Primary Spearman (species)
    run_method(species, metab, meta, out_root, "spearman", available, summary_rows)
    # Sensitivity partial Spearman (species)
    run_method(species, metab, meta, out_root, "partial_spearman", available, summary_rows)
    # Sidecar SGB Spearman
    sgb_summary: list = []
    run_method(sgb, metab, meta, out_root, "spearman_sgb", available, sgb_summary)
    summary_rows.extend(sgb_summary)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.insert(0, "study", study)
    summary_df.to_csv(out_root / "network_summary.tsv", sep="\t", index=False)

    # Top-level cohort one-liner stats
    primary_pooled = next(
        (r for r in summary_rows if r["method"] == "spearman" and r["stratum"] == "pooled"),
        None,
    )
    return {
        "study": study,
        "n_strata": int((meta["Study.Group"]).nunique()),
        "covariates_available": ",".join([k for k, v in available.items() if v]) or "none",
        "primary_pooled_edges_fdr05": primary_pooled["edges_pos_fdr05"] + primary_pooled["edges_neg_fdr05"]
        if primary_pooled
        else 0,
        "primary_pooled_edges_fdr10": primary_pooled["edges_pos_fdr10"] + primary_pooled["edges_neg_fdr10"]
        if primary_pooled
        else 0,
        "n_pairs_tested_pooled": primary_pooled["n_pairs_tested"] if primary_pooled else 0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("study")
    args = ap.parse_args()
    s = run_cohort(args.study)
    print(
        f"[{s['study']}] strata={s['n_strata']} covars=[{s['covariates_available']}] "
        f"pooled_pairs={s['n_pairs_tested_pooled']:,} edges_fdr05={s['primary_pooled_edges_fdr05']:,} "
        f"edges_fdr10={s['primary_pooled_edges_fdr10']:,}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
