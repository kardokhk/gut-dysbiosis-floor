#!/usr/bin/env python
"""Project the 12-species microbiome nucleus onto Li et al. 2023 ESRD (Shanghai arm)
as an independent held-out ESRD cohort.

PRIMARY = v13 FULL-TABLE-CLR routine:
  per sample: L = log(relabund + 1e-6)  [natural log]
              clr = L - mean over ALL species of L
              nucleus score = mean of clr over the 12 nucleus species
SENSITIVITY = log10-mean routine (mirrors build_nucleus_and_score.py):
  per sample: score = mean over nucleus species of log10(relabund + 1e-6)

ESRD = case (expected CASE-DEPLETED, negative g), HC = control.
CKD-intermediate samples are EXCLUDED from the case/control test (kept in merged table).
Reports two-sided Mann-Whitney p, Hedges g + SE + 95% CI, AUROC, direction, for both methods.
"""
import json, sys, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import load_abund

COH = Path("/home/kardokhk/work/Omics/analysis/analysis/stage_v13/new_cohorts/LI_ESRD_2023")
NUC_TSV = Path("/home/kardokhk/work/Omics/analysis/analysis/stage_v10/nucleus_kspecies.tsv")
ABUND = COH / "merged_abundance.tsv"
META = COH / "sample_metadata.tsv"
ARM = "Shanghai"
OVERLAP_VERDICT = ("NO OVERLAP with Wang 2020 ESRD discovery cohort (PRJNA449784): "
                   "0 shared BioSamples (SAMEA* vs SAMN*), 0 shared run accessions, "
                   "distinct bioprojects. PRJEB65297 ENA deposit = Shanghai arm only "
                   "(Beijing arm not deposited here). No restriction beyond CKD exclusion needed.")


def norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower().replace("_", " "))


def hedges_g(case_vals, ctrl_vals):
    nc, nn = len(case_vals), len(ctrl_vals)
    if nc < 2 or nn < 2:
        return np.nan, np.nan, np.nan
    mc, mn = case_vals.mean(), ctrl_vals.mean()
    sc, sn = case_vals.std(ddof=1), ctrl_vals.std(ddof=1)
    sp = np.sqrt(((nc - 1) * sc ** 2 + (nn - 1) * sn ** 2) / (nc + nn - 2))
    if sp == 0:
        return 0.0, np.nan, np.nan
    d = (mc - mn) / sp
    J = 1 - 3.0 / (4.0 * (nc + nn) - 9.0)
    g = J * d
    var_g = ((nc + nn) / (nc * nn) + g ** 2 / (2.0 * (nc + nn))) * (J ** 2)
    return float(g), float(np.sqrt(var_g)), float(var_g)


def stat_block(s_case, s_ctrl):
    _, p_two = stats.mannwhitneyu(s_case, s_ctrl, alternative="two-sided")
    U_less, _ = stats.mannwhitneyu(s_case, s_ctrl, alternative="less")
    auroc_case_lt = float(U_less / (len(s_case) * len(s_ctrl)))  # P(score_case < score_ctrl)
    g, se, var = hedges_g(s_case, s_ctrl)
    return dict(
        mean_score_case=float(s_case.mean()),
        mean_score_ctrl=float(s_ctrl.mean()),
        mw_p_two_sided=float(p_two),
        auroc_score_lower_eq_case=auroc_case_lt,
        auroc_lower_score_predicts_case=float(1 - auroc_case_lt),
        hedges_g=g,
        hedges_g_se=se,
        hedges_g_var=var,
        hedges_g_ci_lo=(g - 1.96 * se) if not np.isnan(se) else None,
        hedges_g_ci_hi=(g + 1.96 * se) if not np.isnan(se) else None,
        nucleus_case_depleted=bool(g < 0),
    )


def main():
    nuc = pd.read_csv(NUC_TSV, sep="\t")
    NUCLEUS = nuc["species"].astype(str).tolist()
    nuc_norm = {norm(s): s for s in NUCLEUS}
    print(f"Nucleus species: {len(NUCLEUS)}")

    sp, sample_cols = load_abund(str(ABUND))
    sp.columns = sp.columns.astype(str)
    # normalized species index for matching
    idx_norm = {norm(s): s for s in sp.index}

    md = pd.read_csv(META, sep="\t", dtype=str)
    case_ids = md.loc[md["CaseCtrl"] == "Case", "run_accession"].astype(str).tolist()
    ctrl_ids = md.loc[md["CaseCtrl"] == "Control", "run_accession"].astype(str).tolist()
    case_ids = [s for s in case_ids if s in sp.columns]
    ctrl_ids = [s for s in ctrl_ids if s in sp.columns]
    print(f"n samples in abundance table: {len(sample_cols)}")
    print(f"case (ESRD) n={len(case_ids)}  ctrl (HC) n={len(ctrl_ids)}")

    # match nucleus species to cohort species by normalized name
    matched, missing = {}, []
    for nn, orig in nuc_norm.items():
        if nn in idx_norm:
            matched[orig] = idx_norm[nn]
        else:
            missing.append(orig)
    nuc_rows = list(matched.values())
    print(f"nucleus species detected in cohort: {len(nuc_rows)}/{len(NUCLEUS)}")
    if missing:
        print(f"  missing: {missing}")

    cols = case_ids + ctrl_ids
    X_all = sp[cols].values.astype(float)  # all species x samples

    # ---- PRIMARY: FULL-TABLE-CLR (natural log) ----
    L = np.log(X_all + 1e-6)               # species x samples
    clr = L - L.mean(axis=0, keepdims=True)  # subtract per-sample mean over ALL species
    clr_df = pd.DataFrame(clr, index=sp.index, columns=cols)
    clr_score = clr_df.loc[nuc_rows, cols].values.mean(axis=0)
    clr_case = clr_score[:len(case_ids)]
    clr_ctrl = clr_score[len(case_ids):]
    primary = stat_block(clr_case, clr_ctrl)

    # ---- SENSITIVITY: log10-mean over nucleus ----
    sub = sp.loc[nuc_rows, cols].values.astype(float)
    Xt = np.log10(sub + 1e-6)
    log10_score = Xt.mean(axis=0)
    s10_case = log10_score[:len(case_ids)]
    s10_ctrl = log10_score[len(case_ids):]
    sens = stat_block(s10_case, s10_ctrl)

    result = dict(
        cohort="LI_ESRD_2023",
        disease="ESRD",
        arm=ARM,
        bioproject="PRJEB65297",
        overlap_check=OVERLAP_VERDICT,
        ckd_intermediate_excluded=int((md["CaseCtrl"] == "Exclude").sum()),
        n_case=len(case_ids),
        n_ctrl=len(ctrl_ids),
        nucleus_k=len(NUCLEUS),
        nucleus_detected_in_cohort=len(nuc_rows),
        nucleus_missing=missing,
        primary_method="FULL-TABLE-CLR: clr = log(relabund+1e-6) - mean_over_all_species(log); nucleus score = mean clr over 12 nucleus species (v13 primary)",
        primary=primary,
        sensitivity_method="mean log10(relabund+1e-6) over nucleus species (build_nucleus_and_score.py sensitivity routine)",
        sensitivity=sens,
        headline="CLR-primary",
        direction_note="AUROC reported as P(score_case < score_ctrl); >0.5 means lower nucleus score predicts ESRD case (case-depleted, expected/consistent direction).",
    )
    with open(COH / "nucleus_projection.json", "w") as fh:
        json.dump(result, fh, indent=2, default=float)

    # per-sample scores table (both methods)
    pss = pd.DataFrame(dict(
        run_accession=cols,
        group=["ESRD"] * len(case_ids) + ["HC"] * len(ctrl_ids),
        nucleus_score_clr=clr_score,
        nucleus_score_log10=log10_score,
    ))
    pss.to_csv(COH / "nucleus_per_sample_scores.tsv", sep="\t", index=False)

    print("\n=== NUCLEUS PROJECTION (Li ESRD Shanghai) ===")
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
