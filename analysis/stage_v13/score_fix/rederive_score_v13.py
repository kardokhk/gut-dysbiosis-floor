#!/usr/bin/env python
"""Stage v13 -- clean re-derivation of the per-sample nucleus score.

BUG FIXED: stage_v10/scripts/build_nucleus_and_score.py per_cohort_score()
CLR-transforms ACROSS the nucleus rows only (subtract per-sample mean over the
12 nucleus species), then takes the MEAN over those same 12 centred values.
By construction that mean is ~0 for every sample -> degenerate null
(heldout_pooled_effect_primary.json = g=+0.061, p=0.358, I2=0).

CLEAN PRIMARY (this script): full-table CLR. For each sample, the CLR
reference is the geometric mean over ALL species in that cohort's MetaPhlAn4
relative-abundance profile (not just the 12). Then restrict to the nucleus
species and average. The reference is the whole community, so the mean of the
restricted 12 CLR values is NOT identically zero -> non-degenerate.

We reuse, EXACTLY from the v10 script:
  - per-cohort held-out data loading (load_abund + load_case_ctrl)
  - hedges_g()
  - dl_pool() (DerSimonian-Laird)
so numbers are method-consistent.

Cross-check: we ALSO reproduce the v10 "sensitivity" log10-mean score to
confirm we recover the published g=-0.752 / p=0.013 before trusting the
clean-CLR figure.
"""
import os, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import load_abund

ROOT = Path("/home/kardokhk/work/Omics/analysis")
V10 = ROOT / "analysis/stage_v10"
OUT = ROOT / "analysis/stage_v13/score_fix"
OUT.mkdir(parents=True, exist_ok=True)

REP_TSV = V10 / "replication_per_species_per_cohort.tsv"
NUC_LOG = V10 / "nucleus_selection_log.json"

PSEUDO = 1e-6  # same pseudocount as the v10 script

# ---- Per-cohort raw MetaPhlAn4 emission tables (held-out), copied from v10 ----
COHORTS = {
    "hirayama_pd": dict(
        abund=str(ROOT / "metagenomics/processed/HIRAYAMA_PD_2024/metaphlan4/merged_abundance.tsv"),
        meta_kind="hirayama"),
    "zeller_crc": dict(
        abund=str(ROOT / "metagenomics/processed/ZELLER_CRC_2014/metaphlan4/merged_abundance.tsv"),
        meta=str(ROOT / "metagenomics/raw_metagenomics/metadata/ZELLER_CRC_2014/ZELLER_CRC_2014_metadata.tsv"),
        case_col="Study.Group", case_val="CRC", ctrl_val="Control"),
    "wallen_pd": dict(
        abund=str(ROOT / "metagenomics/processed/WALLEN_PD_2022/metaphlan4/merged_abundance.tsv"),
        meta=str(ROOT / "metagenomics/raw_metagenomics/metadata/WALLEN_PD_2022/WALLEN_PD_2022_metadata.tsv"),
        case_col="Study.Group", case_val="PD", ctrl_val="Control"),
    "karlsson_t2d": dict(
        abund=str(ROOT / "metagenomics/processed/KARLSSON_T2D_2013/metaphlan4/merged_abundance.tsv"),
        meta=str(ROOT / "metagenomics/raw_metagenomics/metadata/KARLSSON_T2D_2013/KARLSSON_T2D_2013_metadata.tsv"),
        case_col="Study.Group", case_val="T2D", ctrl_val="Control"),
    "heq_cd": dict(
        abund=str(ROOT / "metagenomics/processed/HEQ_CD_2017/metaphlan4/merged_abundance.tsv"),
        meta=str(ROOT / "metagenomics/raw_metagenomics/metadata/HEQ_CD_2017/metadata.tsv"),
        case_col="Study_Group", case_val="CD", ctrl_val="Control"),
    "imsms_ms": dict(
        abund=str(ROOT / "metagenomics/processed/IMSMS_MS_2022/metaphlan4/merged_abundance.tsv"),
        meta=str(ROOT / "metagenomics/raw_metagenomics/metadata/IMSMS_MS_2022/metadata.tsv"),
        case_col="Study_Group", case_val="MS", ctrl_val="Control"),
    "zhuf_scz": dict(
        abund=str(ROOT / "metagenomics/processed/ZHUF_SCZ_2020/metaphlan4/merged_abundance.tsv"),
        meta=str(ROOT / "metagenomics/raw_metagenomics/metadata/ZHUF_SCZ_2020/metadata.tsv"),
        case_col="Study_Group", case_val="SCZ", ctrl_val="Control"),
}
ORDER = list(COHORTS.keys())


def load_case_ctrl(cohort, info):
    if info.get("meta_kind") == "hirayama":
        md = pd.read_csv(ROOT / "metagenomics/raw_metagenomics/metadata/DRA016410_full.tsv",
                         sep="\t", dtype=str)
        md["g"] = md["sample_title"].map(
            lambda t: "PD" if str(t).startswith("I-")
            else ("Control" if str(t).startswith("N-") else "Other"))
        case = md.loc[md["g"] == "PD", "run_accession"].astype(str).tolist()
        ctrl = md.loc[md["g"] == "Control", "run_accession"].astype(str).tolist()
        return case, ctrl
    md = pd.read_csv(info["meta"], sep="\t", dtype=str)
    case = md.loc[md[info["case_col"]] == info["case_val"], "run_accession"].astype(str).tolist()
    ctrl = md.loc[md[info["case_col"]] == info["ctrl_val"], "run_accession"].astype(str).tolist()
    return case, ctrl


# ---- hedges_g + dl_pool reused EXACTLY from the v10 script ----
def hedges_g(case_vals, ctrl_vals):
    case_vals = np.asarray(case_vals, float); ctrl_vals = np.asarray(ctrl_vals, float)
    nc, nn = len(case_vals), len(ctrl_vals)
    if nc < 2 or nn < 2: return np.nan, np.nan, np.nan
    mc, mn = case_vals.mean(), ctrl_vals.mean()
    sc, sn = case_vals.std(ddof=1), ctrl_vals.std(ddof=1)
    sp = np.sqrt(((nc-1)*sc**2 + (nn-1)*sn**2) / (nc + nn - 2))
    if sp == 0: return 0.0, np.nan, np.nan
    d = (mc - mn) / sp
    J = 1 - 3.0/(4.0*(nc+nn) - 9.0)
    g = J * d
    var_g = ((nc+nn)/(nc*nn) + g**2/(2.0*(nc+nn))) * (J**2)
    se = np.sqrt(var_g)
    return float(g), float(se), float(var_g)


def dl_pool(gs, vs):
    gs = np.asarray(gs, float); vs = np.asarray(vs, float)
    keep = ~(np.isnan(gs) | np.isnan(vs)) & (vs > 0)
    gs, vs = gs[keep], vs[keep]
    if len(gs) == 0:
        return dict(pooled_g=np.nan, se=np.nan, p=np.nan, ci_lo=np.nan,
                    ci_hi=np.nan, Q=np.nan, I2=np.nan, tau2=np.nan, k=0)
    w = 1.0 / vs
    g_fe = (w * gs).sum() / w.sum()
    Q = (w * (gs - g_fe)**2).sum()
    k = len(gs); df = k - 1
    C = w.sum() - (w**2).sum() / w.sum()
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w_re = 1.0 / (vs + tau2)
    g_re = (w_re * gs).sum() / w_re.sum()
    se_re = np.sqrt(1.0 / w_re.sum())
    z = g_re / se_re if se_re > 0 else np.nan
    p = 2*(1 - stats.norm.cdf(abs(z))) if np.isfinite(z) else np.nan
    ci_lo, ci_hi = g_re - 1.96*se_re, g_re + 1.96*se_re
    I2 = max(0.0, (Q - df) / Q) * 100 if Q > 0 else 0.0
    return dict(pooled_g=float(g_re), se=float(se_re), p=float(p),
                ci_lo=float(ci_lo), ci_hi=float(ci_hi), Q=float(Q),
                I2=float(I2), tau2=float(tau2), k=int(k))


def auroc_case_lt(s_case, s_ctrl):
    """AUROC under 'lower score => case' (matches v10 reporting)."""
    U_less, _ = stats.mannwhitneyu(s_case, s_ctrl, alternative="less")
    return float(U_less / (len(s_case) * len(s_ctrl)))


# ---- score functions ----
def full_table_clr_score(sp, species_set, case_ids, ctrl_ids):
    """CLEAN PRIMARY: full-table CLR over ALL species in each sample's profile,
    then restrict to species_set and average. sp = species x sample rel-abund."""
    ids = case_ids + ctrl_ids
    M = sp[ids].values.astype(float)        # rows = ALL species, cols = samples
    M = np.where(M < 0, 0.0, M)
    L = np.log(M + PSEUDO)
    clr = L - L.mean(axis=0, keepdims=True)  # reference = whole community, per sample
    clr_df = pd.DataFrame(clr, index=sp.index, columns=ids)
    present = [s for s in species_set if s in sp.index]
    if len(present) == 0:
        return None, present
    score = clr_df.loc[present, :].mean(axis=0)  # mean over nucleus of full-table CLR
    return score, present


def log10_mean_score(sp, species_set, case_ids, ctrl_ids):
    """v10 SENSITIVITY: log10(relabund + pseudo) mean over nucleus species."""
    ids = case_ids + ctrl_ids
    present = [s for s in species_set if s in sp.index]
    if len(present) == 0:
        return None, present
    sub = sp.loc[present, ids].values.astype(float)
    Xt = np.log10(sub + PSEUDO)
    score = pd.Series(Xt.mean(axis=0), index=ids)
    return score, present


# ---- nucleus + threshold sets ----
nuc_log = json.load(open(NUC_LOG))
NUCLEUS = nuc_log["nucleus_species"]   # 12 species, >=4/7
assert len(NUCLEUS) == 12

rep = pd.read_csv(REP_TSV, sep="\t", dtype={"species": str})
npass = rep.groupby("species")["pass_joint"].sum().astype(int)
SET_GE3 = sorted(npass[npass >= 3].index.tolist())
SET_GE4 = sorted(npass[npass >= 4].index.tolist())
SET_GE5 = sorted(npass[npass >= 5].index.tolist())
assert set(SET_GE4) == set(NUCLEUS), "ge4 set should equal the 12-sp nucleus"

print(f"nucleus k=12; ge3={len(SET_GE3)} ge4={len(SET_GE4)} ge5={len(SET_GE5)}", flush=True)


# ---- load per-cohort data ----
per_cohort = {}
for short, info in COHORTS.items():
    sp, _ = load_abund(info["abund"])
    sp.columns = sp.columns.astype(str)
    sp.index = sp.index.astype(str)
    case_ids, ctrl_ids = load_case_ctrl(short, info)
    case_ids = [s for s in case_ids if s in sp.columns]
    ctrl_ids = [s for s in ctrl_ids if s in sp.columns]
    per_cohort[short] = dict(sp=sp, case_ids=case_ids, ctrl_ids=ctrl_ids)
    print(f"  {short}: {sp.shape[0]} species  case={len(case_ids)} ctrl={len(ctrl_ids)}", flush=True)


# ---- per-cohort stats for a given species set + score function ----
def per_cohort_stats(species_set, score_fn):
    rows = []
    sample_records = []
    for short in ORDER:
        d = per_cohort[short]
        sp, case_ids, ctrl_ids = d["sp"], d["case_ids"], d["ctrl_ids"]
        score, present = score_fn(sp, species_set, case_ids, ctrl_ids)
        if score is None or len(case_ids) < 2 or len(ctrl_ids) < 2:
            rows.append(dict(cohort=short, n_case=len(case_ids), n_ctrl=len(ctrl_ids),
                             n_sp_in_cohort=len(present), mw_p=np.nan, hedges_g=np.nan,
                             hedges_g_se=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                             auroc=np.nan, mean_case=np.nan, mean_ctrl=np.nan, var=np.nan))
            continue
        s_case = score.loc[case_ids].values
        s_ctrl = score.loc[ctrl_ids].values
        _, p_two = stats.mannwhitneyu(s_case, s_ctrl, alternative="two-sided")
        g, se, var = hedges_g(s_case, s_ctrl)
        auc = auroc_case_lt(s_case, s_ctrl)
        rows.append(dict(cohort=short, n_case=len(case_ids), n_ctrl=len(ctrl_ids),
                         n_sp_in_cohort=len(present), mw_p=float(p_two),
                         hedges_g=g, hedges_g_se=se,
                         ci_lo=g-1.96*se if not np.isnan(se) else np.nan,
                         ci_hi=g+1.96*se if not np.isnan(se) else np.nan,
                         auroc=auc, mean_case=float(s_case.mean()),
                         mean_ctrl=float(s_ctrl.mean()), var=var))
        for sid, val in score.loc[case_ids].items():
            sample_records.append(dict(cohort=short, sample=str(sid), group="Case", score=float(val)))
        for sid, val in score.loc[ctrl_ids].items():
            sample_records.append(dict(cohort=short, sample=str(sid), group="Control", score=float(val)))
    return pd.DataFrame(rows), pd.DataFrame(sample_records)


# ===== CROSS-CHECK FIRST: reproduce v10 log10 sensitivity (must hit -0.752) =====
log10_df, _ = per_cohort_stats(NUCLEUS, log10_mean_score)
log10_pool = dl_pool(log10_df["hedges_g"].values, log10_df["var"].values)
print("\n=== CROSS-CHECK log10-mean (v10 sensitivity) ===")
print(f"  pooled g={log10_pool['pooled_g']:.4f} p={log10_pool['p']:.4f} I2={log10_pool['I2']:.1f}")
print("  (v10 published: g=-0.7521  p=0.01302  I2=94.68)")


# ===== CLEAN PRIMARY: full-table CLR =====
clr_df, clr_samples = per_cohort_stats(NUCLEUS, full_table_clr_score)
clr_pool = dl_pool(clr_df["hedges_g"].values, clr_df["var"].values)
print("\n=== CLEAN PRIMARY full-table CLR ===")
print(f"  pooled g={clr_pool['pooled_g']:.4f} p={clr_pool['p']:.4f} I2={clr_pool['I2']:.1f}")

# write per-sample scores (clean primary) + cohort + case/ctrl
clr_samples = clr_samples.sort_values(["cohort", "group", "sample"]).reset_index(drop=True)
clr_samples.rename(columns={"score": "clean_primary_clr_score"}).to_csv(
    OUT / "heldout_nucleus_score_v13.tsv", sep="\t", index=False)

# write per-cohort table: clean primary + log10 comparison side by side
merged = clr_df.merge(
    log10_df[["cohort", "mw_p", "hedges_g", "hedges_g_se", "auroc",
              "mean_case", "mean_ctrl"]].rename(columns={
        "mw_p": "log10_mw_p", "hedges_g": "log10_g", "hedges_g_se": "log10_g_se",
        "auroc": "log10_auroc", "mean_case": "log10_mean_case",
        "mean_ctrl": "log10_mean_ctrl"}),
    on="cohort", how="left")
merged = merged.rename(columns={
    "mw_p": "clean_mw_p", "hedges_g": "clean_g", "hedges_g_se": "clean_g_se",
    "ci_lo": "clean_ci_lo", "ci_hi": "clean_ci_hi", "auroc": "clean_auroc",
    "mean_case": "clean_mean_case", "mean_ctrl": "clean_mean_ctrl"})
merged.drop(columns=["var"]).to_csv(OUT / "heldout_percohort_v13.tsv", sep="\t", index=False)

# write clean primary DL pool json
pool_out = dict(clr_pool)
pool_out["method"] = "full_table_CLR_mean_over_12_nucleus_species"
pool_out["pseudocount"] = PSEUDO
pool_out["per_cohort_g"] = {r["cohort"]: r["hedges_g"] for _, r in clr_df.iterrows()}
pool_out["per_cohort_var"] = {r["cohort"]: r["var"] for _, r in clr_df.iterrows()}
pool_out["crosscheck_log10_pool"] = log10_pool
json.dump(pool_out, open(OUT / "heldout_pooled_v13.json", "w"), indent=2, default=float)


# ===== SENSITIVITY 5a: Leave-one-cohort-out on clean primary =====
loco_rows = []
gs_all = clr_df.set_index("cohort")["hedges_g"]
vs_all = clr_df.set_index("cohort")["var"]
for drop in ORDER:
    keep = [c for c in ORDER if c != drop]
    pool = dl_pool(gs_all.loc[keep].values, vs_all.loc[keep].values)
    loco_rows.append(dict(left_out=drop, k=pool["k"], pooled_g=pool["pooled_g"],
                          ci_lo=pool["ci_lo"], ci_hi=pool["ci_hi"], p=pool["p"],
                          I2=pool["I2"], tau2=pool["tau2"], sig_05=bool(pool["p"] < 0.05)))
loco = pd.DataFrame(loco_rows)
loco.to_csv(OUT / "loco_v13.tsv", sep="\t", index=False)
print("\n=== LOCO (clean primary) ===")
for _, r in loco.iterrows():
    print(f"  drop {r['left_out']:13s} g={r['pooled_g']:+.3f} p={r['p']:.4f} I2={r['I2']:.1f} sig={r['sig_05']}")


# ===== SENSITIVITY 5b: threshold robustness on clean primary =====
thr_rows = []
for label, sset in [("ge3_33sp", SET_GE3), ("ge4_12sp", SET_GE4), ("ge5_1sp", SET_GE5)]:
    df_t, _ = per_cohort_stats(sset, full_table_clr_score)
    pool = dl_pool(df_t["hedges_g"].values, df_t["var"].values)
    thr_rows.append(dict(set=label, n_species=len(sset), pooled_g=pool["pooled_g"],
                         ci_lo=pool["ci_lo"], ci_hi=pool["ci_hi"], p=pool["p"],
                         I2=pool["I2"], tau2=pool["tau2"], Q=pool["Q"], k=pool["k"]))
    df_t.to_csv(OUT / f"threshold_percohort_{label}_v13.tsv", sep="\t", index=False)
thr = pd.DataFrame(thr_rows)
thr.to_csv(OUT / "threshold_v13.tsv", sep="\t", index=False)
print("\n=== THRESHOLD (clean primary) ===")
for _, r in thr.iterrows():
    print(f"  {r['set']:10s} ({r['n_species']:2d}sp) g={r['pooled_g']:+.3f} p={r['p']:.4f} I2={r['I2']:.1f}")


# ===== SENSITIVITY 5c: influence / Baujat contribution on clean primary =====
g_re = clr_pool["pooled_g"]; tau2 = clr_pool["tau2"]
w_re = 1.0 / (vs_all.values + tau2)
# fixed-effect mean for Q decomposition
w_fe = 1.0 / vs_all.values
g_fe = (w_fe * gs_all.values).sum() / w_fe.sum()
infl_rows = []
for i, c in enumerate(ORDER):
    q_contrib = w_fe[i] * (gs_all.iloc[i] - g_fe)**2          # contribution to Q
    # influence on pooled estimate: pooled g leaving this cohort out (RE)
    keep_idx = [j for j in range(len(ORDER)) if j != i]
    pl = dl_pool(gs_all.iloc[keep_idx].values, vs_all.iloc[keep_idx].values)
    infl_rows.append(dict(cohort=c, hedges_g=gs_all.iloc[i], se=clr_df.set_index("cohort").loc[c, "hedges_g_se"],
                          weight_re=w_re[i], weight_re_pct=100*w_re[i]/w_re.sum(),
                          Q_contribution=q_contrib, Q_contribution_pct=100*q_contrib/clr_pool["Q"] if clr_pool["Q"]>0 else np.nan,
                          pooled_g_without=pl["pooled_g"],
                          delta_pooled_g=pl["pooled_g"] - g_re))
infl = pd.DataFrame(infl_rows)
infl.to_csv(OUT / "influence_baujat_v13.tsv", sep="\t", index=False)
print("\n=== INFLUENCE / Baujat (clean primary) ===")
for _, r in infl.iterrows():
    print(f"  {r['cohort']:13s} g={r['hedges_g']:+.3f} w%={r['weight_re_pct']:5.1f} Q%={r['Q_contribution_pct']:5.1f} dPool={r['delta_pooled_g']:+.3f}")

print("\nDone -> outputs at", OUT)
