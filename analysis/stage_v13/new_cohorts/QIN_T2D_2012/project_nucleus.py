#!/usr/bin/env python
"""Project the 12-species microbiome nucleus onto the Qin J 2012 Chinese T2D cohort
(curatedMetagenomicData QinJ_2012 curation; PRJNA422434 / SRR runs).

PRIMARY method = v13 FULL-TABLE-CLR (as specified in the task brief):
  per sample:  L = log(relabund + 1e-6) over ALL species rows;
               clr = L - mean_over_all_species(L);
               nucleus score = mean of clr over the 12 nucleus species.
SECONDARY (sensitivity, for comparison) = mean over nucleus species of
  log10(relabund + 1e-6) per sample (the held-out routine used for the other cohorts).

For each: case (T2D) vs control: two-sided Mann-Whitney p, Hedges g + SE + 95% CI, AUROC.
Nucleus is expected CASE-DEPLETED (negative g), consistent with Karlsson T2D & the 7 held-out cohorts.
AUROC reported as P(score_case < score_ctrl): >0.5 means a lower nucleus score predicts T2D.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import load_abund

COH = Path("/home/kardokhk/work/Omics/analysis/analysis/stage_v13/new_cohorts/QIN_T2D_2012")
NUC_TSV = Path("/home/kardokhk/work/Omics/analysis/analysis/stage_v10/nucleus_kspecies.tsv")
ABUND = COH / "merged_abundance.tsv"
META = COH / "sample_metadata.tsv"


def _norm(s):
    return str(s).lower().replace("_", " ").strip()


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


def stats_block(s_case, s_ctrl):
    _, p_two = stats.mannwhitneyu(s_case, s_ctrl, alternative="two-sided")
    U_less, _ = stats.mannwhitneyu(s_case, s_ctrl, alternative="less")
    auroc_case_lt = float(U_less / (len(s_case) * len(s_ctrl)))  # P(score_case < score_ctrl)
    g, se, var = hedges_g(s_case, s_ctrl)
    return dict(
        mean_score_case=float(s_case.mean()),
        mean_score_ctrl=float(s_ctrl.mean()),
        mw_p_two_sided=float(p_two),
        auroc_score_lower_eq_case=auroc_case_lt,
        hedges_g=g,
        hedges_g_se=se,
        hedges_g_var=var,
        hedges_g_ci_lo=(g - 1.96 * se) if not np.isnan(se) else None,
        hedges_g_ci_hi=(g + 1.96 * se) if not np.isnan(se) else None,
        nucleus_case_depleted=bool(g < 0) if not np.isnan(g) else None,
    )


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
    print(f"case (T2D) n={len(case_ids)}  ctrl n={len(ctrl_ids)}")

    # Map nucleus -> cohort species rows by case-insensitive, _<->space normalised name.
    idx_norm = {_norm(s): s for s in sp.index}
    nuc_map = {}
    for s in NUCLEUS:
        key = _norm(s)
        if key in idx_norm:
            nuc_map[s] = idx_norm[key]
    nuc_in_cohort = list(nuc_map.values())
    nuc_missing = [s for s in NUCLEUS if s not in nuc_map]
    print(f"nucleus species detected in cohort: {len(nuc_in_cohort)}/{len(NUCLEUS)}")
    if nuc_missing:
        print(f"  missing: {nuc_missing}")

    all_ids = case_ids + ctrl_ids
    nC = len(case_ids)

    # ---- PRIMARY: full-table CLR ----
    full = sp.loc[:, all_ids].values.astype(float)  # rows = ALL species, cols = samples
    L = np.log(full + 1e-6)
    clr = L - L.mean(axis=0, keepdims=True)          # per-sample CLR over ALL species
    clr_df = pd.DataFrame(clr, index=sp.index, columns=all_ids)
    nuc_clr = clr_df.loc[nuc_in_cohort, :].mean(axis=0).values  # mean CLR over nucleus
    clr_case, clr_ctrl = nuc_clr[:nC], nuc_clr[nC:]
    clr_res = stats_block(clr_case, clr_ctrl)

    # ---- SECONDARY: log10 mean over nucleus (held-out sensitivity routine) ----
    sub = sp.loc[nuc_in_cohort, all_ids].values.astype(float)
    log10_score = np.log10(sub + 1e-6).mean(axis=0)
    l_case, l_ctrl = log10_score[:nC], log10_score[nC:]
    log10_res = stats_block(l_case, l_ctrl)

    result = dict(
        cohort="QIN_T2D_2012",
        disease="T2D",
        data_source="curatedMetagenomicData QinJ_2012 curation (PRJNA422434 / SRR runs); labels from cMD target_condition/control fields",
        n_case=nC,
        n_ctrl=len(ctrl_ids),
        nucleus_k=len(NUCLEUS),
        nucleus_detected_in_cohort=len(nuc_in_cohort),
        nucleus_missing=nuc_missing,
        primary_method="full_table_CLR",
        primary=dict(
            score_method="per-sample CLR over ALL species [L=log(relabund+1e-6); clr=L-mean_all(L)]; nucleus score = mean clr over 12 nucleus species",
            **clr_res,
        ),
        sensitivity_log10=dict(
            score_method="mean log10(relabund+1e-6) over nucleus species (held-out SENSITIVITY routine)",
            **log10_res,
        ),
        note="AUROC is P(score_case < score_ctrl): >0.5 means lower nucleus score predicts T2D (case-depleted, consistent with Karlsson T2D & the held-out cohorts). HEADLINE = primary full-table CLR.",
    )
    with open(COH / "nucleus_projection.json", "w") as fh:
        json.dump(result, fh, indent=2, default=float)

    pss = pd.DataFrame(dict(
        run_accession=all_ids,
        group=["T2D"] * nC + ["Control"] * len(ctrl_ids),
        nucleus_clr_score=nuc_clr,
        nucleus_log10_score=log10_score,
    ))
    pss.to_csv(COH / "nucleus_per_sample_scores.tsv", sep="\t", index=False)

    print("\n=== NUCLEUS PROJECTION (Qin T2D 2012) ===")
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
