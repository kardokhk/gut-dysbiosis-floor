#!/usr/bin/env python
"""Project the 12-species microbiome nucleus onto the Vervier IBS 2021 baseline cohort.

Mirrors the held-out SENSITIVITY routine in
analysis/stage_v10/scripts/build_nucleus_and_score.py:
  per-sample score = mean over nucleus species of log10(rel_abund + 1e-6)
  case vs control: two-sided Mann-Whitney p, Hedges g + SE,
  AUROC for "lower score => case" (P(score_case < score_ctrl)).
Nucleus is expected CASE-DEPLETED (negative g), consistent with the 7 held-out cohorts.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import load_abund

COH = Path("/home/kardokhk/work/Omics/analysis/analysis/stage_v13/new_cohorts/VERVIER_IBS_2021")
NUC_TSV = Path("/home/kardokhk/work/Omics/analysis/analysis/stage_v10/nucleus_kspecies.tsv")
ABUND = COH / "merged_abundance.tsv"
META = COH / "sample_metadata.tsv"


def hedges_g(case_vals, ctrl_vals):
    nc, nn = len(case_vals), len(ctrl_vals)
    if nc < 2 or nn < 2:
        return np.nan, np.nan, np.nan
    mc, mn = case_vals.mean(), ctrl_vals.mean()
    sc, sn = case_vals.std(ddof=1), ctrl_vals.std(ddof=1)
    sp = np.sqrt(((nc-1)*sc**2 + (nn-1)*sn**2) / (nc + nn - 2))
    if sp == 0:
        return 0.0, np.nan, np.nan
    d = (mc - mn) / sp
    J = 1 - 3.0/(4.0*(nc+nn) - 9.0)
    g = J * d
    var_g = ((nc+nn)/(nc*nn) + g**2/(2.0*(nc+nn))) * (J**2)
    return float(g), float(np.sqrt(var_g)), float(var_g)


def main():
    nuc = pd.read_csv(NUC_TSV, sep="\t")
    NUCLEUS = nuc["species"].astype(str).tolist()
    print(f"Nucleus species: {len(NUCLEUS)}")

    sp, sample_cols = load_abund(str(ABUND))
    sp.columns = sp.columns.astype(str)

    md = pd.read_csv(META, sep="\t", dtype=str)
    case_ids = md.loc[md["CaseCtrl"] == "Case", "run_accession"].astype(str).tolist()
    ctrl_ids = md.loc[md["CaseCtrl"] == "Control", "run_accession"].astype(str).tolist()
    case_ids = [s for s in case_ids if s in sp.columns]
    ctrl_ids = [s for s in ctrl_ids if s in sp.columns]
    print(f"n samples in abundance table: {len(sample_cols)}")
    print(f"case (IBS) n={len(case_ids)}  ctrl n={len(ctrl_ids)}")

    nuc_in_cohort = [s for s in NUCLEUS if s in sp.index]
    nuc_missing = [s for s in NUCLEUS if s not in sp.index]
    print(f"nucleus species detected in cohort: {len(nuc_in_cohort)}/{len(NUCLEUS)}")
    if nuc_missing:
        print(f"  missing: {nuc_missing}")

    # SENSITIVITY routine: log10(rel_abund + 1e-6) mean across nucleus per sample
    sub = sp.loc[nuc_in_cohort, case_ids + ctrl_ids].values.astype(float)
    pseudo = 1e-6
    Xt = np.log10(sub + pseudo)
    score = Xt.mean(axis=0)
    s_case = score[:len(case_ids)]
    s_ctrl = score[len(case_ids):]

    _, p_two = stats.mannwhitneyu(s_case, s_ctrl, alternative="two-sided")
    U_less, _ = stats.mannwhitneyu(s_case, s_ctrl, alternative="less")
    auroc_case_lt = float(U_less / (len(s_case) * len(s_ctrl)))  # P(score_case < score_ctrl)
    g, se, var = hedges_g(s_case, s_ctrl)

    result = dict(
        cohort="VERVIER_IBS_2021",
        disease="IBS",
        n_case=len(case_ids),
        n_ctrl=len(ctrl_ids),
        nucleus_k=len(NUCLEUS),
        nucleus_detected_in_cohort=len(nuc_in_cohort),
        nucleus_missing=nuc_missing,
        mean_score_case=float(s_case.mean()),
        mean_score_ctrl=float(s_ctrl.mean()),
        mw_p_two_sided=float(p_two),
        auroc_score_lower_eq_case=auroc_case_lt,
        hedges_g=g,
        hedges_g_se=se,
        hedges_g_var=var,
        hedges_g_ci_lo=g - 1.96*se if not np.isnan(se) else None,
        hedges_g_ci_hi=g + 1.96*se if not np.isnan(se) else None,
        nucleus_case_depleted=bool(g < 0),
        score_method="mean log10(relabund+1e-6) over nucleus species; SENSITIVITY routine of build_nucleus_and_score.py",
        note="AUROC is P(score_case < score_ctrl): >0.5 means lower nucleus score predicts IBS case (case-depleted, consistent direction).",
    )
    with open(COH / "nucleus_projection.json", "w") as fh:
        json.dump(result, fh, indent=2, default=float)

    # per-sample scores table
    pss = pd.DataFrame(dict(
        run_accession=case_ids + ctrl_ids,
        group=["IBS"]*len(case_ids) + ["Control"]*len(ctrl_ids),
        nucleus_score=score,
    ))
    pss.to_csv(COH / "nucleus_per_sample_scores.tsv", sep="\t", index=False)

    print("\n=== NUCLEUS PROJECTION (Vervier IBS) ===")
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
