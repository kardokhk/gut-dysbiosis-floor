"""Stage 8c — Random-effects meta-analysis (DerSimonian-Laird) with I^2.

Inputs: per-comparison log2FC TSVs from Stage 8a.
Strategy:
  - Group by species_leaf across the 11 disease-vs-control comparisons.
  - Require >=3 cohort-arm comparisons per species (after dedup to one record
    per (study, disease_arm)).
  - Random-effects DerSimonian-Laird estimator on (y_i, v_i) with v_i = SE^2.
  - Report: pooled effect, SE, 95% CI, Wald p, BH-FDR; Q, I^2, tau^2; n_comp,
    n_studies.

We use SE = sqrt(1/(d_d+1) + 1/(d_c+1)) / ln(2), the delta-method SE on
log-counts. This is conservative for highly connected hubs but yields a
proper variance for the random-effects model.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2

sys.path.insert(0, str(Path(__file__).parent))
from stage8_common import HEADLINE_TRACK, STAGE8

LOG_DIR = STAGE8 / "log2fc"
OUT = STAGE8 / "meta"
OUT.mkdir(parents=True, exist_ok=True)


def dl_meta(y: np.ndarray, v: np.ndarray) -> dict:
    """DerSimonian-Laird random-effects meta-analysis."""
    y = np.asarray(y, float)
    v = np.asarray(v, float)
    k = len(y)
    if k < 2:
        return {"k": k, "pooled": float(y[0]) if k else np.nan,
                "se": float(np.sqrt(v[0])) if k else np.nan,
                "ci_lo": np.nan, "ci_hi": np.nan, "z": np.nan, "p": np.nan,
                "Q": np.nan, "df": 0, "I2": np.nan, "tau2": 0.0,
                "p_Q": np.nan}
    w_fe = 1.0 / v
    y_fe = np.sum(w_fe * y) / np.sum(w_fe)
    Q = float(np.sum(w_fe * (y - y_fe) ** 2))
    df = k - 1
    c = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (Q - df) / c) if c > 0 else 0.0
    w_re = 1.0 / (v + tau2)
    pooled = float(np.sum(w_re * y) / np.sum(w_re))
    se = float(np.sqrt(1.0 / np.sum(w_re)))
    z = pooled / se if se > 0 else np.nan
    p = float(2 * (1 - norm.cdf(abs(z)))) if np.isfinite(z) else np.nan
    I2 = float(max(0.0, (Q - df) / Q) * 100) if Q > 0 else 0.0
    p_Q = float(1 - chi2.cdf(Q, df)) if df > 0 else np.nan
    return {"k": k, "pooled": pooled, "se": se,
            "ci_lo": pooled - 1.96 * se, "ci_hi": pooled + 1.96 * se,
            "z": z, "p": p,
            "Q": Q, "df": df, "I2": I2, "tau2": tau2, "p_Q": p_Q}


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0, 1)
    return out


def main():
    files = sorted(LOG_DIR.glob(f"*__{HEADLINE_TRACK}__*_vs_*.tsv"))
    frames = []
    for fp in files:
        df = pd.read_csv(fp, sep="\t", dtype={"name": str, "species_leaf": str})
        frames.append(df)
    if not frames:
        print("no log2fc inputs found")
        return
    big = pd.concat(frames, ignore_index=True)
    # Use species-level only (drop metabolites for the species meta)
    sp = big[big["type"] == "species"].copy()
    sp = sp[sp["species_leaf"].notna() & sp["species_leaf"].astype(str).str.len().gt(0)]
    # Drop rows where both degrees are 0 (species absent on both sides) — they
    # contribute no information
    sp = sp[(sp["degree_dis"] + sp["degree_ctrl"]) > 0]
    # If a species appears in multiple full lineages within the same
    # (study, disease_stratum), pick the row with the largest combined degree
    sp["combined_d"] = sp["degree_dis"] + sp["degree_ctrl"]
    sp = sp.sort_values("combined_d", ascending=False).drop_duplicates(
        subset=["species_leaf", "study", "disease_stratum"], keep="first"
    )

    results = []
    for sl, g in sp.groupby("species_leaf"):
        if g["se_log2fc_degree"].le(0).any() or g["se_log2fc_degree"].isna().any():
            # Replace zero/NaN SE with a tiny floor (shouldn't happen by
            # construction, but defensive)
            g = g.copy()
            g["se_log2fc_degree"] = g["se_log2fc_degree"].replace(0, np.nan)
            g["se_log2fc_degree"] = g["se_log2fc_degree"].fillna(g["se_log2fc_degree"].median())
            if g["se_log2fc_degree"].isna().any():
                continue
        if len(g) < 3:
            continue
        y = g["log2fc_degree"].to_numpy()
        v = g["se_log2fc_degree"].to_numpy() ** 2
        meta = dl_meta(y, v)
        meta["species_leaf"] = sl
        meta["n_studies"] = g["study"].nunique()
        meta["n_comparisons"] = len(g)
        meta["studies"] = ",".join(sorted(g["study"].unique()))
        meta["arms"] = ",".join(sorted((g["study"] + ":" + g["disease_stratum"]).unique()))
        meta["mean_y"] = float(np.mean(y))
        meta["median_y"] = float(np.median(y))
        # how often does this species hit the keystone flag on either side
        meta["n_keystone_dis_arms"] = int(g["is_keystone_species_dis"].sum())
        meta["n_keystone_ctrl_arms"] = int(g["is_keystone_species_ctrl"].sum())
        meta["any_full_taxonomy"] = sorted(set(g["name"]))[0]
        results.append(meta)
    res = pd.DataFrame(results)
    if not res.empty:
        res["fdr_bh"] = bh_fdr(res["p"].to_numpy())
        res = res.sort_values(["p", "n_studies"], ascending=[True, False])
        cols = ["species_leaf", "n_studies", "n_comparisons", "k",
                "pooled", "se", "ci_lo", "ci_hi", "z", "p", "fdr_bh",
                "Q", "df", "p_Q", "I2", "tau2",
                "n_keystone_dis_arms", "n_keystone_ctrl_arms",
                "mean_y", "median_y", "studies", "arms", "any_full_taxonomy"]
        res = res[cols]
    out_path = OUT / "meta_analysis_species.tsv"
    res.to_csv(out_path, sep="\t", index=False)
    print(f"meta: {len(res)} species with >=3 comparisons")
    if len(res) > 0:
        print("top 15 most depleted (smallest pooled, FDR<=0.10):")
        d = res[(res["fdr_bh"] <= 0.10) & (res["pooled"] < 0)].head(15)
        print(d[["species_leaf", "n_studies", "n_comparisons",
                 "pooled", "se", "p", "fdr_bh", "I2", "tau2"]].to_string(index=False))
        print("\ntop 15 most enriched (largest pooled, FDR<=0.10):")
        u = res[(res["fdr_bh"] <= 0.10) & (res["pooled"] > 0)] \
            .sort_values("pooled", ascending=False).head(15)
        print(u[["species_leaf", "n_studies", "n_comparisons",
                 "pooled", "se", "p", "fdr_bh", "I2", "tau2"]].to_string(index=False))


if __name__ == "__main__":
    main()
