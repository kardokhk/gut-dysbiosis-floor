#!/usr/bin/env python
"""Recompute the 5-species nucleus CLR-mean per-sample score on the
MMUPHin-adjusted relative-abundance matrix for each of the 7 held-out cohorts.

Replicates the logic in run_v8_scoping.py (per-cohort log10 transform with
half-min pseudo, mean across present nucleus species, Mann-Whitney two-sided,
AUROC lower=case, Hedges g with bias correction).
"""
import os, json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

OUT = "/home/kardokhk/work/Omics/analysis/analysis/stage_v9_batch"

NUCLEUS = [
    "Pilosibacter_fragilis",
    "Waltera_acetigignens",
    "Roseburia_inulinivorans",
    "Blautia_massiliensis_ex_Durand_et_al_2017",
    "Clostridium_sp_AT4",
]

HELDOUT = ["HIRAYAMA_PD_2024","ZELLER_CRC_2014","WALLEN_PD_2022","KARLSSON_T2D_2013",
           "HEQ_CD_2017","IMSMS_MS_2022","ZHUF_SCZ_2020"]
COHORT_SHORT = {"HIRAYAMA_PD_2024":"hirayama_pd","ZELLER_CRC_2014":"zeller_crc",
                "WALLEN_PD_2022":"wallen_pd","KARLSSON_T2D_2013":"karlsson_t2d",
                "HEQ_CD_2017":"heq_cd","IMSMS_MS_2022":"imsms_ms",
                "ZHUF_SCZ_2020":"zhuf_scz"}


def hedges_g(case, ctrl):
    nc, nn = len(case), len(ctrl)
    mc, mn = np.mean(case), np.mean(ctrl)
    sc, sn = np.var(case, ddof=1), np.var(ctrl, ddof=1)
    sp = np.sqrt(((nc - 1) * sc + (nn - 1) * sn) / (nc + nn - 2))
    d = (mc - mn) / sp if sp > 0 else 0.0
    J = 1 - 3.0 / (4 * (nc + nn) - 9)
    g = J * d
    se = np.sqrt((nc + nn) / (nc * nn) + g ** 2 / (2 * (nc + nn)))
    return float(g), float(se)


def compute_per_cohort(mat_path, suffix):
    mat = pd.read_csv(mat_path, sep="\t", index_col=0)
    mat.columns = mat.columns.astype(str)
    meta = pd.read_csv(os.path.join(OUT, "union_sample_metadata.tsv"), sep="\t",
                       dtype={"Sample": str})
    rows = []
    for cohort in HELDOUT:
        sub = meta[meta["Cohort"] == cohort]
        case_ids = sub.loc[sub["CaseCtrl"] == "Case", "Sample"].astype(str).tolist()
        ctrl_ids = sub.loc[sub["CaseCtrl"] == "Control", "Sample"].astype(str).tolist()
        case_ids = [s for s in case_ids if s in mat.columns]
        ctrl_ids = [s for s in ctrl_ids if s in mat.columns]
        present = [s for s in NUCLEUS if s in mat.index]
        Xall = mat.loc[present, case_ids + ctrl_ids].T.astype(float).values
        # adjust_batch returns rel-abundances; mirror v8 by log10(x + pseudo) with per-cohort half-min
        nz = Xall[Xall > 0]
        pseudo = nz.min() / 2 if nz.size else 1e-8
        Xt = np.log10(Xall + pseudo)
        score = Xt.mean(axis=1)
        s_case = score[:len(case_ids)]
        s_ctrl = score[len(case_ids):]
        U, p_two = mannwhitneyu(s_case, s_ctrl, alternative="two-sided")
        auroc_lower = 1 - (U / (len(s_case) * len(s_ctrl)))
        g, se = hedges_g(s_case, s_ctrl)
        g_lo, g_hi = g - 1.96 * se, g + 1.96 * se
        rows.append(dict(
            Cohort=COHORT_SHORT[cohort],
            n_case=len(case_ids), n_ctrl=len(ctrl_ids),
            mean_case=float(np.mean(s_case)),
            mean_ctrl=float(np.mean(s_ctrl)),
            MW_p=float(p_two),
            AUROC_lower_case=float(auroc_lower),
            Hedges_g=float(g),
            Hedges_g_se=float(se),
            Hedges_g_lo=float(g_lo),
            Hedges_g_hi=float(g_hi),
            n_nucleus_present=len(present),
        ))

    df = pd.DataFrame(rows)
    out_tsv = os.path.join(OUT, f"nucleus5_{suffix}_sample_score_mw.tsv")
    df.to_csv(out_tsv, sep="\t", index=False)
    print(f"\n[{suffix}]")
    print(df.to_string(index=False))

    # DL meta
    g = df["Hedges_g"].values
    se = df["Hedges_g_se"].values
    v = se ** 2
    w_fe = 1 / v
    g_fe = (w_fe * g).sum() / w_fe.sum()
    Q = (w_fe * (g - g_fe) ** 2).sum()
    k = len(g)
    df_q = k - 1
    C = w_fe.sum() - (w_fe ** 2).sum() / w_fe.sum()
    tau2 = max(0.0, (Q - df_q) / C) if C > 0 else 0.0
    w_re = 1 / (v + tau2)
    g_re = (w_re * g).sum() / w_re.sum()
    se_re = np.sqrt(1 / w_re.sum())
    z = g_re / se_re
    from scipy.stats import norm
    p = 2 * (1 - norm.cdf(abs(z)))
    I2 = max(0.0, (Q - df_q) / Q) if Q > 0 else 0.0
    pooled = dict(pooled_g=float(g_re), se=float(se_re), z=float(z), p=float(p),
                  ci_lo=float(g_re - 1.96 * se_re), ci_hi=float(g_re + 1.96 * se_re),
                  I2=float(I2), tau2=float(tau2), Q=float(Q), k=int(k))
    out_json = os.path.join(OUT, f"nucleus5_{suffix}_pooled_effect.json")
    with open(out_json, "w") as fh:
        json.dump(pooled, fh, indent=2, default=float)
    print(f"\n[{suffix}] Pooled:", json.dumps(pooled, indent=2, default=float))
    return df, pooled


if __name__ == "__main__":
    # Uncorrected baseline (using the same union_species_relabund.tsv to be exactly
    # apples-to-apples with the adjusted run, since v8 used per-cohort metaphlan
    # tables directly — values match)
    compute_per_cohort(os.path.join(OUT, "union_species_relabund.tsv"), "uncorrected")
    compute_per_cohort(os.path.join(OUT, "species_adjusted.tsv"), "adjusted")
