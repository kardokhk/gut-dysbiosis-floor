#!/usr/bin/env python
"""13-cohort joint random-effects meta-analysis on species abundance log2(case/ctrl).

Scoping test for manuscript v7. Computes per-cohort log2FC on raw relative
abundance for 5 anchor species across 6 discovery + 7 validation cohorts,
then runs a DerSimonian-Laird random-effects meta-analysis per species.

Pooling rule for discovery cohorts: pool ALL non-control strata as 'case'
vs the cohort's healthy/control stratum (Hirayama-style disease pooling).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm
from statsmodels.stats.multitest import multipletests

ROOT = Path("/home/kardokhk/work/Omics/analysis/analysis")
OUT = ROOT / "stage_v7_scoping"
OUT.mkdir(exist_ok=True)

ANCHORS = [
    "Pilosibacter_fragilis",
    "Waltera_acetigignens",
    "Roseburia_inulinivorans",
    "Faecalibacterium_prausnitzii",
    "Blautia_massiliensis_ex_Durand_et_al_2017",
]

# Discovery cohorts: (folder, control_label)
DISCOVERY = {
    "FRANZOSA_IBD_2019": "Control",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "Healthy",
    "iHMP_IBDMDB_2019": "nonIBD",
    "MARS_IBS_2020": "H",
    "WANG_ESRD_2020": "Control",
    "YACHIDA_CRC_2019": "Healthy",
}

# Validation cohorts already have species_directionality.tsv with log2fc_case_ctrl
VALIDATION = [
    "heq_cd", "hirayama_pd", "imsms_ms", "karlsson_t2d",
    "wallen_pd", "zeller_crc", "zhuf_scz",
]


def species_col(species_leaf, cols):
    """Find full taxonomy column ending in s__<species_leaf>."""
    target = f"s__{species_leaf}"
    for c in cols:
        if c.endswith(target):
            return c
    return None


def compute_discovery_log2fc(cohort, ctrl_label, species_leaf):
    """log2((mean_case+eps)/(mean_ctrl+eps)) on raw relative abundance.
    Case = all non-ctrl rows pooled. Also return Mann-Whitney p and n_case, n_ctrl."""
    sp_path = ROOT / "stage4_features" / cohort / "final" / "species.tsv"
    md_path = ROOT / "stage4_features" / cohort / "4d_ancom" / "inputs" / "metadata.tsv"
    sp = pd.read_csv(sp_path, sep="\t", dtype={"Sample": str})
    md = pd.read_csv(md_path, sep="\t", dtype={"sample_id": str})
    md = md.rename(columns={"sample_id": "Sample"})
    df = sp.merge(md[["Sample", "Study.Group"]], on="Sample", how="inner")
    col = species_col(species_leaf, sp.columns)
    if col is None:
        return None
    df["group"] = np.where(df["Study.Group"] == ctrl_label, "ctrl", "case")
    case = df.loc[df["group"] == "case", col].astype(float).values
    ctrl = df.loc[df["group"] == "ctrl", col].astype(float).values
    if len(case) < 3 or len(ctrl) < 3:
        return None
    eps = 1e-6
    mean_case = case.mean()
    mean_ctrl = ctrl.mean()
    log2fc = np.log2((mean_case + eps) / (mean_ctrl + eps))
    try:
        U, p = mannwhitneyu(case, ctrl, alternative="two-sided")
    except ValueError:
        p = 1.0
    # SE proxy from a hedges-like construction on log-transformed data
    a = np.log2(case + eps)
    b = np.log2(ctrl + eps)
    s = np.sqrt(((a.var(ddof=1) * (len(a)-1)) + (b.var(ddof=1) * (len(b)-1))) /
                (len(a) + len(b) - 2))
    se = s * np.sqrt(1/len(a) + 1/len(b))
    if not np.isfinite(se) or se <= 0:
        se = np.nan
    return dict(cohort=cohort, log2fc=log2fc, se=se, mw_p=p,
                n_case=len(case), n_ctrl=len(ctrl))


def get_validation_log2fc(cohort, species_leaf):
    p = ROOT / "stage_external_validation" / cohort / "species_directionality.tsv"
    d = pd.read_csv(p, sep="\t")
    # column name harmonization (hirayama_pd uses _pd_ct suffix)
    rename_map = {
        "in_hirayama": "in_cohort",
        "log2fc_pd_ct": "log2fc_case_ctrl",
    }
    d = d.rename(columns=rename_map)
    row = d[d["species_leaf"] == species_leaf]
    if row.empty or not bool(row.iloc[0]["in_cohort"]):
        return None
    log2fc = float(row.iloc[0]["log2fc_case_ctrl"])
    n_case = float(row.iloc[0].get("prev_case", np.nan))  # placeholder
    # SE: borrow from MW p-value -> z -> se via |log2fc|/|z|
    mw_p = float(row.iloc[0]["mw_p"])
    if not np.isfinite(log2fc):
        return None
    if mw_p <= 0 or mw_p >= 1 or not np.isfinite(mw_p):
        se = abs(log2fc) / 1.96 if log2fc != 0 else 1.0
    else:
        z = abs(norm.ppf(mw_p / 2))
        se = abs(log2fc) / z if z > 0 else 1.0
    if not np.isfinite(se) or se <= 0:
        se = 1.0
    return dict(cohort=cohort, log2fc=log2fc, se=se, mw_p=mw_p)


def dl_meta(yi, vi):
    """DerSimonian-Laird random-effects meta-analysis."""
    yi = np.asarray(yi, float)
    vi = np.asarray(vi, float)
    k = len(yi)
    wi_fe = 1 / vi
    y_fe = np.sum(wi_fe * yi) / np.sum(wi_fe)
    Q = np.sum(wi_fe * (yi - y_fe) ** 2)
    df = k - 1
    c = np.sum(wi_fe) - np.sum(wi_fe ** 2) / np.sum(wi_fe)
    tau2 = max(0.0, (Q - df) / c) if c > 0 else 0.0
    wi = 1 / (vi + tau2)
    pooled = np.sum(wi * yi) / np.sum(wi)
    se = np.sqrt(1 / np.sum(wi))
    z = pooled / se
    p = 2 * (1 - norm.cdf(abs(z)))
    I2 = max(0.0, (Q - df) / Q * 100) if Q > 0 else 0.0
    return dict(pooled=pooled, se=se, ci_lo=pooled - 1.96 * se,
                ci_hi=pooled + 1.96 * se, z=z, p=p, Q=Q, df=df, I2=I2, tau2=tau2, k=k)


def main():
    all_rows = []
    summary = []
    for sp in ANCHORS:
        rows = []
        for c, ctrl in DISCOVERY.items():
            r = compute_discovery_log2fc(c, ctrl, sp)
            if r is None:
                continue
            r["layer"] = "discovery"
            r["species"] = sp
            rows.append(r)
        for c in VALIDATION:
            r = get_validation_log2fc(c, sp)
            if r is None:
                continue
            r["layer"] = "validation"
            r["species"] = sp
            rows.append(r)
        df = pd.DataFrame(rows)
        # drop rows with non-finite se
        df_meta = df[np.isfinite(df["se"]) & (df["se"] > 0)].copy()
        df_meta["vi"] = df_meta["se"] ** 2
        if len(df_meta) >= 2:
            meta = dl_meta(df_meta["log2fc"].values, df_meta["vi"].values)
        else:
            meta = dict(pooled=np.nan, se=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                        z=np.nan, p=np.nan, Q=np.nan, df=np.nan, I2=np.nan,
                        tau2=np.nan, k=len(df_meta))
        summary.append({"species": sp, **meta,
                        "n_cohorts": len(df_meta),
                        "vec_log2fc": df.set_index("cohort")["log2fc"].round(3).to_dict()})
        all_rows.append(df)
    full = pd.concat(all_rows, ignore_index=True)
    full.to_csv(OUT / "per_cohort_log2fc.tsv", sep="\t", index=False)
    sm = pd.DataFrame(summary)
    sm["fdr"] = multipletests(sm["p"].fillna(1.0).values, method="fdr_bh")[1]
    sm.to_csv(OUT / "joint_meta_summary.tsv", sep="\t", index=False)
    print("=" * 90)
    print("13-COHORT JOINT RANDOM-EFFECTS META (species rel-abundance log2(case/ctrl))")
    print("=" * 90)
    for s in summary:
        print(f"\n[{s['species']}] k={s['k']} cohorts")
        print(f"  pooled log2FC = {s['pooled']:+.3f}  95% CI [{s['ci_lo']:+.3f}, {s['ci_hi']:+.3f}]"
              f"  p={s['p']:.2e}  I2={s['I2']:.1f}%  tau2={s['tau2']:.3f}")
        for c, v in s["vec_log2fc"].items():
            print(f"    {c:35s} {v:+.3f}")
    fdrs = sm[["species", "p", "fdr"]].to_dict("records")
    print("\nFDR (BH across 5 species):")
    for r in fdrs:
        print(f"  {r['species']:50s} p={r['p']:.2e}  fdr={r['fdr']:.2e}")
    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)


if __name__ == "__main__":
    main()
