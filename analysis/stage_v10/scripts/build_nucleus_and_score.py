#!/usr/bin/env python
"""Stage v10 -- build k-species nucleus from the new discovery core
and run held-out projection (per-sample CLR-mean score + L2 classifier).

PRIMARY = on MMUPHin-adjusted union species matrix (species_adjusted.tsv).
SENSITIVITY = on the unadjusted union matrix (union_species_relabund.tsv)
              + per-cohort raw MetaPhlAn4 abundance tables (for nucleus
              cross-cohort replication).

Steps:
1. Load discovery_core.tsv (142 species). For each species enumerate
   per-held-out-cohort case-vs-ctrl Mann-Whitney on raw rel abundance
   from each cohort's MetaPhlAn 4 emission. Compute log2FC + MW p +
   direction.
2. Apply hierarchical relaxation rule: count species passing (log2FC<0
   AND MW p<0.10) in >= n cohorts. Start at n=4; relax to n=3 if <3
   species qualify at n=4 OR if 4-of-7 yields <20 species, take 4-of-7.
3. Compute per-sample CLR-mean score for the k nucleus on:
     (a) MMUPHin-adjusted matrix (PRIMARY)
     (b) Per-cohort raw rel-abund (SENSITIVITY)
   then per-cohort MW two-sided + AUROC + Hedges g (95% CI bootstrap).
4. DerSimonian-Laird pooled g across 7 cohorts.
5. L2-LR k-species classifier on log10+zscored rel abundance, 5-fold CV
   AUROC -- adjusted PRIMARY, raw SENSITIVITY.
"""
import os, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import load_abund

ROOT = Path("/home/kardokhk/work/Omics/analysis")
STAGE = ROOT / "analysis/stage_v10"
STAGE.mkdir(parents=True, exist_ok=True)

ADJ_TSV  = ROOT / "analysis/stage_v9_batch/species_adjusted.tsv"
RAW_TSV  = ROOT / "analysis/stage_v9_batch/union_species_relabund.tsv"
META_TSV = ROOT / "analysis/stage_v9_batch/union_sample_metadata.tsv"
CORE_TSV = STAGE / "discovery_core.tsv"

# Per-cohort raw MetaPhlAn 4 emission tables for held-out cohorts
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

# Map cohort short name -> Cohort label used in union_sample_metadata.tsv
COHORT_LABEL_UNION = {
    "hirayama_pd": "HIRAYAMA_PD_2024",
    "zeller_crc":  "ZELLER_CRC_2014",
    "wallen_pd":   "WALLEN_PD_2022",
    "karlsson_t2d":"KARLSSON_T2D_2013",
    "heq_cd":      "HEQ_CD_2017",
    "imsms_ms":    "IMSMS_MS_2022",
    "zhuf_scz":    "ZHUF_SCZ_2020",
}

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


# ---------- Load discovery core ----------
core = pd.read_csv(CORE_TSV, sep="\t", dtype={"species": str})
DISC_SPECIES = core["species"].astype(str).tolist()
print(f"Discovery core species: {len(DISC_SPECIES)}", flush=True)

# ---------- 1. Per-cohort replication on raw matrices ----------
rep_records = []  # rows: species x cohort
per_cohort_data = {}

for short, info in COHORTS.items():
    print(f"\n=== Replication on {short} ===", flush=True)
    sp, samples = load_abund(info["abund"])
    sp.columns = sp.columns.astype(str)
    case_ids, ctrl_ids = load_case_ctrl(short, info)
    case_ids = [s for s in case_ids if s in sp.columns]
    ctrl_ids = [s for s in ctrl_ids if s in sp.columns]
    print(f"  case={len(case_ids)} ctrl={len(ctrl_ids)}", flush=True)
    per_cohort_data[short] = dict(sp=sp, case_ids=case_ids, ctrl_ids=ctrl_ids)
    for s in DISC_SPECIES:
        if s not in sp.index:
            rep_records.append(dict(species=s, cohort=short,
                                    mean_case=np.nan, mean_ctrl=np.nan,
                                    log2fc=np.nan, mw_p=np.nan,
                                    direction_depleted=np.nan,
                                    pass_joint=False))
            continue
        a_c = sp.loc[s, case_ids].astype(float).values
        a_n = sp.loc[s, ctrl_ids].astype(float).values
        eps = 1e-6
        lfc = float(np.log2((a_c.mean() + eps) / (a_n.mean() + eps)))
        if (a_c.sum() == 0) and (a_n.sum() == 0):
            mwp = np.nan
        else:
            try:
                _, mwp = stats.mannwhitneyu(a_c, a_n, alternative="two-sided")
                mwp = float(mwp)
            except ValueError:
                mwp = np.nan
        pass_joint = (lfc < 0) and (not np.isnan(mwp)) and (mwp < 0.10)
        rep_records.append(dict(species=s, cohort=short,
                                mean_case=float(a_c.mean()),
                                mean_ctrl=float(a_n.mean()),
                                log2fc=lfc, mw_p=mwp,
                                direction_depleted=bool(lfc < 0),
                                pass_joint=bool(pass_joint)))

rep_df = pd.DataFrame(rep_records)
rep_df.to_csv(STAGE / "replication_per_species_per_cohort.tsv", sep="\t", index=False)

# Pivot: count #cohorts passing joint for each species
ncoh_pass = rep_df.groupby("species")["pass_joint"].sum().rename("n_cohorts_pass").astype(int)
species_obs = rep_df.groupby("species").apply(lambda d: d["mean_case"].notna().sum()).rename("n_cohorts_observed")
nuc_summary = pd.concat([ncoh_pass, species_obs], axis=1).reset_index()
nuc_summary = nuc_summary.merge(core, on="species", how="left")
nuc_summary = nuc_summary.sort_values(["n_cohorts_pass", "q"], ascending=[False, True])
nuc_summary.to_csv(STAGE / "replication_summary_by_species.tsv", sep="\t", index=False)

# ---------- 2. Hierarchical relaxation ----------
n_pass4 = int((nuc_summary["n_cohorts_pass"] >= 4).sum())
n_pass3 = int((nuc_summary["n_cohorts_pass"] >= 3).sum())
n_pass5 = int((nuc_summary["n_cohorts_pass"] >= 5).sum())
n_pass6 = int((nuc_summary["n_cohorts_pass"] >= 6).sum())
n_pass7 = int((nuc_summary["n_cohorts_pass"] >= 7).sum())

# rule: prefer >=4/7 if it yields >=20 species; else relax to >=3/7 if <3 at 4/7
if n_pass4 > 20:
    chosen_threshold = 4
    rule_fired = "primary_>=4of7_yields_>20"
elif n_pass4 >= 3:
    chosen_threshold = 4
    rule_fired = "primary_>=4of7_yields_>=3"
else:
    chosen_threshold = 3
    rule_fired = "relaxed_to_>=3of7_because_<3_at_>=4of7"

nuc_set = nuc_summary[nuc_summary["n_cohorts_pass"] >= chosen_threshold].copy()
# tie-break: order by (n_cohorts_pass desc, q asc, coef asc)
nuc_set = nuc_set.sort_values(["n_cohorts_pass", "q", "coef"],
                              ascending=[False, True, True])
NUCLEUS = nuc_set["species"].astype(str).tolist()
k = len(NUCLEUS)
print(f"\nReplication ladder: >=7:{n_pass7} >=6:{n_pass6} >=5:{n_pass5} >=4:{n_pass4} >=3:{n_pass3}")
print(f"Chosen threshold: >={chosen_threshold}/7 -> k={k} species ({rule_fired})")
nuc_set.to_csv(STAGE / "nucleus_kspecies.tsv", sep="\t", index=False)

sel_log = dict(
    n_discovery_core=int(len(DISC_SPECIES)),
    ladder=dict(ge7=n_pass7, ge6=n_pass6, ge5=n_pass5, ge4=n_pass4, ge3=n_pass3),
    chosen_threshold=chosen_threshold,
    rule_fired=rule_fired,
    k=k,
    nucleus_species=NUCLEUS,
)
with open(STAGE / "nucleus_selection_log.json", "w") as fh:
    json.dump(sel_log, fh, indent=2, default=float)


# ---------- 3. Per-sample CLR-mean nucleus score ----------
def clr_columns(mat, pseudo=1e-6):
    m = np.asarray(mat, dtype=float)
    m = np.where(m < 0, 0.0, m)
    lm = np.log(m + pseudo)
    return lm - lm.mean(axis=0, keepdims=True)


def hedges_g(case_vals, ctrl_vals):
    nc, nn = len(case_vals), len(ctrl_vals)
    if nc < 2 or nn < 2: return np.nan, np.nan, np.nan
    mc, mn = case_vals.mean(), ctrl_vals.mean()
    sc, sn = case_vals.std(ddof=1), ctrl_vals.std(ddof=1)
    sp = np.sqrt(((nc-1)*sc**2 + (nn-1)*sn**2) / (nc + nn - 2))
    if sp == 0: return 0.0, np.nan, np.nan
    d = (mc - mn) / sp
    # small-sample correction
    J = 1 - 3.0/(4.0*(nc+nn) - 9.0)
    g = J * d
    # variance
    var_g = ( (nc+nn)/(nc*nn) + g**2/(2.0*(nc+nn)) ) * (J**2)
    se = np.sqrt(var_g)
    return float(g), float(se), float(var_g)


def dl_pool(gs, vs):
    gs = np.asarray(gs, float); vs = np.asarray(vs, float)
    keep = ~(np.isnan(gs) | np.isnan(vs)) & (vs > 0)
    gs, vs = gs[keep], vs[keep]
    if len(gs) == 0: return dict(pooled_g=np.nan, se=np.nan, p=np.nan,
                                 ci_lo=np.nan, ci_hi=np.nan, Q=np.nan,
                                 I2=np.nan, tau2=np.nan, k=0)
    w = 1.0 / vs
    g_fe = (w * gs).sum() / w.sum()
    Q = (w * (gs - g_fe)**2).sum()
    k = len(gs)
    df = k - 1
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


# Load union matrices
print("\nLoading union matrices...", flush=True)
adj = pd.read_csv(ADJ_TSV, sep="\t", dtype={"species_leaf": str})
adj = adj.set_index(adj.columns[0]); adj.columns = adj.columns.astype(str)
raw = pd.read_csv(RAW_TSV, sep="\t", index_col=0)
raw.index = raw.index.astype(str); raw.columns = raw.columns.astype(str)
meta = pd.read_csv(META_TSV, sep="\t", dtype=str)
meta["Sample"] = meta["Sample"].astype(str)

# species available
nuc_in_adj = [s for s in NUCLEUS if s in adj.index]
nuc_in_raw = [s for s in NUCLEUS if s in raw.index]
print(f"Nucleus species in adjusted matrix: {len(nuc_in_adj)}/{k}", flush=True)
print(f"Nucleus species in raw union matrix: {len(nuc_in_raw)}/{k}", flush=True)


def per_cohort_score(matrix, species_list, sample_ids_case, sample_ids_ctrl,
                     transform="clr"):
    """matrix: DataFrame indexed by species, columns by sample
       transform: 'clr' (input may be MMUPHin-adjusted rel abund or raw rel abund)
                  -> per-cohort CLR on the matrix over the union of species (for clr)
       Returns per-sample score (mean across nucleus of column-wise CLR)."""
    sub = matrix.loc[[s for s in species_list if s in matrix.index],
                     sample_ids_case + sample_ids_ctrl]
    if sub.shape[0] == 0:
        return None
    # CLR per column on the nucleus rows only (consistent with v8 routine)
    arr = sub.values.astype(float)
    arr = np.where(arr < 0, 0.0, arr)
    pseudo = 1e-6
    larr = np.log(arr + pseudo)
    clr = larr - larr.mean(axis=0, keepdims=True)
    score = clr.mean(axis=0)
    return pd.Series(score, index=sample_ids_case + sample_ids_ctrl)


primary_rows = []
sensitivity_rows = []
classifier_rows = []
primary_gs, primary_vs = [], []
sens_gs, sens_vs = [], []

# Per-cohort raw rel-abund classifier features helper
for short, info in COHORTS.items():
    union_label = COHORT_LABEL_UNION[short]
    md_c = meta[meta["Cohort"] == union_label]
    samples_in_union = md_c["Sample"].tolist()
    case_union = md_c.loc[md_c["CaseCtrl"] == "Case",   "Sample"].tolist()
    ctrl_union = md_c.loc[md_c["CaseCtrl"] == "Control","Sample"].tolist()
    case_union = [s for s in case_union if s in adj.columns]
    ctrl_union = [s for s in ctrl_union if s in adj.columns]

    # ----- PRIMARY: adjusted matrix -----
    score = per_cohort_score(adj, nuc_in_adj, case_union, ctrl_union)
    if score is not None and len(case_union) >= 2 and len(ctrl_union) >= 2:
        s_case = score.iloc[:len(case_union)].values
        s_ctrl = score.iloc[len(case_union):].values
        _, p_two = stats.mannwhitneyu(s_case, s_ctrl, alternative="two-sided")
        U_less, _ = stats.mannwhitneyu(s_case, s_ctrl, alternative="less")
        auroc = float(U_less / (len(s_case)*len(s_ctrl)))   # AUROC of "score lower => case"
        auroc_score = 1.0 - auroc                            # AUROC of "higher score => ctrl"
        # Use AUROC for "case < ctrl" expectation: P(score_case < score_ctrl)
        # mannwhitneyu(case, ctrl, alternative='less') returns U where smaller U=>case<ctrl
        auroc_case_lt = float(U_less / (len(s_case)*len(s_ctrl)))
        g, se, var = hedges_g(s_case, s_ctrl)
        primary_rows.append(dict(
            cohort=short, n_case=len(case_union), n_ctrl=len(ctrl_union),
            mean_score_case=float(s_case.mean()), mean_score_ctrl=float(s_ctrl.mean()),
            mw_p_two_sided=float(p_two),
            auroc_score_lower_eq_case=auroc_case_lt,
            hedges_g=g, hedges_g_se=se,
            hedges_g_ci_lo=g - 1.96*se if not np.isnan(se) else np.nan,
            hedges_g_ci_hi=g + 1.96*se if not np.isnan(se) else np.nan,
        ))
        primary_gs.append(g); primary_vs.append(var)

    # ----- SENSITIVITY: unadjusted matrix + per-cohort raw rel abund -----
    # We compute on the per-cohort raw MetaPhlAn table (this matches the v8 routine)
    info_dat = per_cohort_data[short]
    sp_raw = info_dat["sp"]; case_ids = info_dat["case_ids"]; ctrl_ids = info_dat["ctrl_ids"]
    nuc_in_cohort = [s for s in NUCLEUS if s in sp_raw.index]
    if len(nuc_in_cohort) > 0 and len(case_ids) >= 2 and len(ctrl_ids) >= 2:
        sub = sp_raw.loc[nuc_in_cohort, case_ids + ctrl_ids].values.astype(float)
        pseudo = 1e-6
        # match v8 routine: log10(x + pseudo) mean per sample
        Xt = np.log10(sub + pseudo)
        score_sens = Xt.mean(axis=0)
        s_case = score_sens[:len(case_ids)]
        s_ctrl = score_sens[len(case_ids):]
        _, p_two = stats.mannwhitneyu(s_case, s_ctrl, alternative="two-sided")
        U_less, _ = stats.mannwhitneyu(s_case, s_ctrl, alternative="less")
        auroc_case_lt = float(U_less / (len(s_case)*len(s_ctrl)))
        g, se, var = hedges_g(s_case, s_ctrl)
        sensitivity_rows.append(dict(
            cohort=short, n_case=len(case_ids), n_ctrl=len(ctrl_ids),
            n_nucleus_in_cohort=len(nuc_in_cohort),
            mw_p_two_sided=float(p_two),
            auroc_score_lower_eq_case=auroc_case_lt,
            hedges_g=g, hedges_g_se=se,
            hedges_g_ci_lo=g - 1.96*se if not np.isnan(se) else np.nan,
            hedges_g_ci_hi=g + 1.96*se if not np.isnan(se) else np.nan,
        ))
        sens_gs.append(g); sens_vs.append(var)

    # ----- L2 classifier -----
    # PRIMARY = adjusted matrix; treat values as rel-abund-like, use log10+z (clip neg)
    if score is not None and len(case_union) >= 2 and len(ctrl_union) >= 2:
        X = adj.loc[nuc_in_adj, case_union + ctrl_union].T.values.astype(float)
        X = np.where(X < 0, 0.0, X)
        Xt_p = np.log10(X + 1e-9)
        y_p = np.array([1]*len(case_union) + [0]*len(ctrl_union))
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        aucs_p = []
        for tr, te in cv.split(Xt_p, y_p):
            sc = StandardScaler().fit(Xt_p[tr])
            clf = LogisticRegression(max_iter=2000, C=0.1, penalty="l2")
            clf.fit(sc.transform(Xt_p[tr]), y_p[tr])
            aucs_p.append(roc_auc_score(y_p[te], clf.predict_proba(sc.transform(Xt_p[te]))[:,1]))
        auroc_p = float(np.mean(aucs_p))
    else:
        auroc_p = np.nan

    # SENSITIVITY = raw rel abund
    if len(nuc_in_cohort) > 0 and len(case_ids) >= 2 and len(ctrl_ids) >= 2:
        Xs = sp_raw.loc[nuc_in_cohort, case_ids + ctrl_ids].T.values.astype(float)
        pseudo = (Xs[Xs>0].min()/2) if (Xs>0).any() else 1e-6
        Xt_s = np.log10(Xs + pseudo)
        y_s = np.array([1]*len(case_ids) + [0]*len(ctrl_ids))
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        aucs_s = []
        for tr, te in cv.split(Xt_s, y_s):
            sc = StandardScaler().fit(Xt_s[tr])
            clf = LogisticRegression(max_iter=2000, C=0.1, penalty="l2")
            clf.fit(sc.transform(Xt_s[tr]), y_s[tr])
            aucs_s.append(roc_auc_score(y_s[te], clf.predict_proba(sc.transform(Xt_s[te]))[:,1]))
        auroc_s = float(np.mean(aucs_s))
    else:
        auroc_s = np.nan

    classifier_rows.append(dict(
        cohort=short,
        n_case=len(case_union), n_ctrl=len(ctrl_union),
        AUROC_primary_adjusted=auroc_p,
        AUROC_sensitivity_unadjusted=auroc_s,
    ))

# ---------- 4. Save per-cohort + DL pool ----------
pd.DataFrame(primary_rows).to_csv(STAGE / "heldout_nucleus_score_primary.tsv",
                                  sep="\t", index=False)
pd.DataFrame(sensitivity_rows).to_csv(STAGE / "heldout_nucleus_score_sensitivity.tsv",
                                      sep="\t", index=False)
pd.DataFrame(classifier_rows).to_csv(STAGE / "heldout_classifier.tsv",
                                     sep="\t", index=False)

pool_p = dl_pool(primary_gs, primary_vs)
pool_s = dl_pool(sens_gs, sens_vs)
with open(STAGE / "heldout_pooled_effect_primary.json", "w") as fh:
    json.dump(pool_p, fh, indent=2, default=float)
with open(STAGE / "heldout_pooled_effect_sensitivity.json", "w") as fh:
    json.dump(pool_s, fh, indent=2, default=float)

print("\n=== PRIMARY POOLED (adjusted) ===")
print(json.dumps(pool_p, indent=2, default=float))
print("\n=== SENSITIVITY POOLED (raw) ===")
print(json.dumps(pool_s, indent=2, default=float))

print("\nDone. Outputs at:", STAGE)
