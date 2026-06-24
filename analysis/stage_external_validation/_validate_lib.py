#!/usr/bin/env python
"""Shared validator: applies the 70 cross-cohort depleted-keystone signature
to one external-validation cohort. Mirrors the HIRAYAMA run_validation.py logic
(see analysis/stage_external_validation/hirayama_pd/run_validation.py)."""
import os, json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

META_TSV = "/home/kardokhk/work/Omics/analysis/analysis/stage8_meta/meta/meta_analysis_species.tsv"


def load_species70():
    meta = pd.read_csv(META_TSV, sep="\t", dtype={"species_leaf": str})
    sel = meta[(meta["n_studies"] >= 3) & (meta["pooled"] < -1) & (meta["fdr_bh"] <= 0.05)].copy()
    sel = sel.sort_values("pooled")
    return sel["species_leaf"].tolist()


def load_abund(abund_tsv, sample_prefix_filter=None):
    """Load merged MetaPhlAn4 abundance table, return species-leaf-indexed DataFrame
    (rows = species, columns = sample run accessions as strings)."""
    abund = pd.read_csv(abund_tsv, sep="\t", skiprows=1, dtype={"clade_name": str})
    abund.columns = [c.replace(".mpa4", "") for c in abund.columns]
    sp = abund[abund["clade_name"].str.contains(r"\|s__", regex=True) &
               ~abund["clade_name"].str.contains(r"\|t__", regex=True)].copy()
    sp["species_leaf"] = sp["clade_name"].str.extract(r"\|s__([^|]+)$")[0]
    sample_cols = [c for c in sp.columns if c not in ("clade_name", "species_leaf")]
    sp["_sum"] = sp[sample_cols].sum(axis=1)
    sp = sp.sort_values("_sum", ascending=False).drop_duplicates("species_leaf")
    sp = sp.set_index("species_leaf")[sample_cols]
    return sp, sample_cols


def per_species_table(sp_rows, species70, case_ids, ctrl_ids, case_label, ctrl_label):
    rows = []
    for s in species70:
        if s not in sp_rows.index:
            rows.append({"species_leaf": s, "in_cohort": False, "prev_case": 0, "prev_ctrl": 0,
                         "median_case": np.nan, "median_ctrl": np.nan,
                         "mean_case": np.nan, "mean_ctrl": np.nan,
                         "log2fc_case_ctrl": np.nan, "mw_U": np.nan, "mw_p": np.nan,
                         "direction_depleted_in_case": np.nan})
            continue
        a_c = sp_rows.loc[s, case_ids].astype(float).values
        a_n = sp_rows.loc[s, ctrl_ids].astype(float).values
        eps = 1e-6
        lfc = float(np.log2((a_c.mean() + eps) / (a_n.mean() + eps)))
        if (a_c.sum() == 0) and (a_n.sum() == 0):
            U, p = np.nan, np.nan
        else:
            try:
                U, p = mannwhitneyu(a_c, a_n, alternative="two-sided")
            except ValueError:
                U, p = np.nan, np.nan
        rows.append({"species_leaf": s, "in_cohort": True,
                     "prev_case": float((a_c > 0).mean()),
                     "prev_ctrl": float((a_n > 0).mean()),
                     "median_case": float(np.median(a_c)),
                     "median_ctrl": float(np.median(a_n)),
                     "mean_case": float(a_c.mean()),
                     "mean_ctrl": float(a_n.mean()),
                     "log2fc_case_ctrl": lfc, "mw_U": U, "mw_p": p,
                     "direction_depleted_in_case": bool(a_c.mean() < a_n.mean())})
    df = pd.DataFrame(rows)
    df["case_label"] = case_label
    df["ctrl_label"] = ctrl_label
    return df


def boot_median_ci(x, B=10000, rng=None):
    if rng is None: rng = np.random.default_rng(0)
    n = len(x)
    if n == 0: return (np.nan, np.nan, np.nan, np.nan)
    idx = rng.integers(0, n, size=(B, n))
    boot_meds = np.median(x[idx], axis=1)
    med = float(np.median(x))
    lo, hi = float(np.quantile(boot_meds, 0.025)), float(np.quantile(boot_meds, 0.975))
    p = float(2 * min((boot_meds >= 0).mean(), (boot_meds <= 0).mean()))
    return med, lo, hi, p


def auroc_panel(sp_rows, species70, case_ids, ctrl_ids, rng=None):
    if rng is None: rng = np.random.default_rng(0)
    X_cols = [s for s in species70 if s in sp_rows.index]
    X_all = sp_rows.loc[X_cols, case_ids + ctrl_ids].T.astype(float)
    y = np.array([1] * len(case_ids) + [0] * len(ctrl_ids))
    pseudo = X_all[X_all > 0].min().min() / 2 if (X_all > 0).any().any() else 1e-6
    Xt = np.log10(X_all.values + pseudo)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    aucs_full, aucs_score = [], []
    for tr, te in cv.split(Xt, y):
        sc = StandardScaler().fit(Xt[tr])
        Xtr, Xte = sc.transform(Xt[tr]), sc.transform(Xt[te])
        clf = LogisticRegression(max_iter=2000, C=0.1, penalty="l2")
        clf.fit(Xtr, y[tr])
        aucs_full.append(roc_auc_score(y[te], clf.predict_proba(Xte)[:, 1]))
        aucs_score.append(roc_auc_score(y[te], -Xte.sum(axis=1)))
    return float(np.mean(aucs_full)), aucs_full, float(np.mean(aucs_score)), aucs_score


def run_cohort(outdir, abund_tsv, case_ids, ctrl_ids, case_label, ctrl_label,
               cohort_short, disease, sample_filter_fn=None):
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(0)
    species70 = load_species70()
    print(f"[{cohort_short}] target species: {len(species70)}", flush=True)
    sp_rows, sample_cols = load_abund(abund_tsv)
    print(f"[{cohort_short}] abund table: {sp_rows.shape[0]} species x {sp_rows.shape[1]} samples", flush=True)

    case_ids = [s for s in case_ids if s in sp_rows.columns]
    ctrl_ids = [s for s in ctrl_ids if s in sp_rows.columns]
    print(f"[{cohort_short}] {case_label}={len(case_ids)}  {ctrl_label}={len(ctrl_ids)}", flush=True)

    direc = per_species_table(sp_rows, species70, case_ids, ctrl_ids, case_label, ctrl_label)
    direc.to_csv(os.path.join(outdir, "species_directionality.tsv"), sep="\t", index=False)

    n_present = int(direc["in_cohort"].sum())
    observed = direc[direc["in_cohort"] & ((direc["mean_case"] + direc["mean_ctrl"]) > 0)].copy()
    n_obs = len(observed)
    n_dep = int(observed["direction_depleted_in_case"].sum())
    binom = binomtest(n_dep, n_obs, p=0.5, alternative="greater")
    binom_p = float(binom.pvalue)
    nominal = observed[observed["mw_p"] < 0.05]
    n_nom_dep = int(nominal["direction_depleted_in_case"].sum())
    n_nom_enr = int((~nominal["direction_depleted_in_case"].astype(bool)).sum())

    lfcs = observed["log2fc_case_ctrl"].dropna().values
    med_lfc, lo, hi, p_lfc = boot_median_ci(lfcs, B=10000, rng=rng)

    auc_full, aucs_full, auc_score, aucs_score = auroc_panel(sp_rows, species70, case_ids, ctrl_ids, rng=rng)
    print(f"[{cohort_short}] dep {n_dep}/{n_obs}  binom_p={binom_p:.4g}  AUROC_L2={auc_full:.3f}  AUROC_sumdep={auc_score:.3f}", flush=True)

    res = {
        "cohort": cohort_short, "disease": disease,
        "case_label": case_label, "ctrl_label": ctrl_label,
        "n_case": len(case_ids), "n_control": len(ctrl_ids),
        "n_species_target": len(species70),
        "n_species_in_cohort": n_present,
        "n_species_observed_either_arm": n_obs,
        "k_directionally_consistent": n_dep,
        "binomial_one_sided_p_gt_0.5": binom_p,
        "n_nominal_sig_mw_p_lt_0.05": int(len(nominal)),
        "n_nominal_sig_depleted": n_nom_dep,
        "n_nominal_sig_enriched": n_nom_enr,
        "bootstrap_median_log2fc": med_lfc,
        "bootstrap_ci_lo": lo, "bootstrap_ci_hi": hi,
        "bootstrap_p_median_lfc_vs_0": p_lfc,
        "classifier_auroc_l2_lr_cv5": auc_full,
        "classifier_auroc_per_fold": ";".join(f"{a:.4f}" for a in aucs_full),
        "sum_score_auroc_cv5": auc_score,
        "sum_score_auroc_per_fold": ";".join(f"{a:.4f}" for a in aucs_score),
    }
    pd.DataFrame([res]).to_csv(os.path.join(outdir, "results.tsv"), sep="\t", index=False)
    with open(os.path.join(outdir, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    return res
