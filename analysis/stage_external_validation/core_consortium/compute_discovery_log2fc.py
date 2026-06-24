#!/usr/bin/env python
"""Compute per-cohort abundance log2FC + MW p for the 8 core consortium species in the 6 discovery cohorts.

Uses the same abundance log2FC convention as the 4 validation cohorts (mean+eps ratio, MW on raw abundances).
For multi-stratum disease cohorts, pools all disease samples into one case group; we also keep stratum
splits in a secondary "_per_stratum" output for transparency.

Inputs: stage4_features/<cohort>/raw_paired/paired_samples.tsv (run_accession <-> study_group)
        metagenomics/processed/<cohort>/metaphlan4/merged_abundance.tsv

Outputs:
  discovery_log2fc.tsv      one row per (cohort, species) with disease pooled vs control
  discovery_log2fc_per_stratum.tsv  one row per (cohort, stratum, species)
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

OUTDIR = "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation/core_consortium"
os.makedirs(OUTDIR, exist_ok=True)

CORE8 = [
    "Faecalimonas_umbilicata",
    "Waltera_acetigignens",
    "Clostridium_saudiense",
    "Longicatena_caecimuris",
    "Monoglobus_pectinilyticus",
    "Bifidobacterium_breve",
    "Pilosibacter_fragilis",
    "Parasutterella_excrementihominis",
]

# (study_dir, ctrl_labels, case_labels)
COHORTS = [
    ("YACHIDA_CRC_2019", ["Healthy"], ["HS","MP","Stage_I_II","Stage_III_IV"]),
    ("ERAWIJANTARI_GASTRIC_CANCER_2020", ["Healthy"], ["Gastrectomy"]),
    ("FRANZOSA_IBD_2019", ["Control"], ["CD","UC"]),
    ("iHMP_IBDMDB_2019", ["nonIBD"], ["CD","UC"]),
    ("MARS_IBS_2020", ["H"], ["C","D"]),
    ("WANG_ESRD_2020", ["Control"], ["ESRD"]),
]

PAIR = "/home/kardokhk/work/Omics/analysis/analysis/stage4_features/{c}/raw_paired/paired_samples.tsv"
ABUND = "/home/kardokhk/work/Omics/analysis/metagenomics/processed/{c}/metaphlan4/merged_abundance.tsv"

EPS = 1e-6


def load_abund(c):
    df = pd.read_csv(ABUND.format(c=c), sep="\t", skiprows=1, dtype={"clade_name": str})
    df.columns = [x.replace(".mpa4", "") for x in df.columns]
    sp = df[df["clade_name"].str.contains(r"\|s__", regex=True) &
            ~df["clade_name"].str.contains(r"\|t__", regex=True)].copy()
    sp["species_leaf"] = sp["clade_name"].str.extract(r"\|s__([^|]+)$")[0]
    cols = [x for x in sp.columns if x not in ("clade_name", "species_leaf")]
    sp["_sum"] = sp[cols].sum(axis=1)
    sp = sp.sort_values("_sum", ascending=False).drop_duplicates("species_leaf")
    return sp.set_index("species_leaf")[cols].astype(float)


def species_stats(a_case, a_ctrl):
    pc = float((a_case > 0).mean()) if len(a_case) else 0.0
    pu = float((a_ctrl > 0).mean()) if len(a_ctrl) else 0.0
    mc = float(np.mean(a_case)) if len(a_case) else np.nan
    mu = float(np.mean(a_ctrl)) if len(a_ctrl) else np.nan
    mdc = float(np.median(a_case)) if len(a_case) else np.nan
    mdu = float(np.median(a_ctrl)) if len(a_ctrl) else np.nan
    lfc = float(np.log2((mc + EPS) / (mu + EPS))) if (len(a_case) and len(a_ctrl)) else np.nan
    try:
        if (np.all(a_case == 0) and np.all(a_ctrl == 0)) or len(a_case) == 0 or len(a_ctrl) == 0:
            U, p = np.nan, np.nan
        else:
            U, p = mannwhitneyu(a_case, a_ctrl, alternative="two-sided")
    except ValueError:
        U, p = np.nan, np.nan
    return pc, pu, mc, mu, mdc, mdu, lfc, U, p


def main():
    pooled_rows = []
    strat_rows = []
    for c, ctrls, cases in COHORTS:
        print(f"=== {c} ===", flush=True)
        pair = pd.read_csv(PAIR.format(c=c), sep="\t", dtype=str)
        abund = load_abund(c)
        pair = pair[pair["run_accession"].isin(abund.columns)].copy()
        case_pair = pair[pair["study_group"].isin(cases)]
        ctrl_pair = pair[pair["study_group"].isin(ctrls)]
        case_ids = case_pair["run_accession"].tolist()
        ctrl_ids = ctrl_pair["run_accession"].tolist()
        print(f"  matched: case={len(case_ids)} ctrl={len(ctrl_ids)} (abund samples={abund.shape[1]})", flush=True)
        if not case_ids or not ctrl_ids:
            continue
        for sp in CORE8:
            if sp not in abund.index:
                pooled_rows.append({"cohort": c, "species_leaf": sp, "in_cohort": False,
                                    "prev_case": 0.0, "prev_ctrl": 0.0,
                                    "mean_case": np.nan, "mean_ctrl": np.nan,
                                    "median_case": np.nan, "median_ctrl": np.nan,
                                    "log2fc_case_ctrl": np.nan, "mw_U": np.nan, "mw_p": np.nan,
                                    "direction_depleted_in_case": np.nan,
                                    "n_case": len(case_ids), "n_ctrl": len(ctrl_ids)})
                continue
            a_case = abund.loc[sp, case_ids].values.astype(float)
            a_ctrl = abund.loc[sp, ctrl_ids].values.astype(float)
            pc, pu, mc, mu, mdc, mdu, lfc, U, p = species_stats(a_case, a_ctrl)
            pooled_rows.append({"cohort": c, "species_leaf": sp, "in_cohort": True,
                                "prev_case": pc, "prev_ctrl": pu,
                                "mean_case": mc, "mean_ctrl": mu,
                                "median_case": mdc, "median_ctrl": mdu,
                                "log2fc_case_ctrl": lfc, "mw_U": U, "mw_p": p,
                                "direction_depleted_in_case": (lfc < 0) if not np.isnan(lfc) else np.nan,
                                "n_case": len(case_ids), "n_ctrl": len(ctrl_ids)})
            # per stratum
            for stratum in cases:
                sids = pair.loc[pair["study_group"] == stratum, "run_accession"].tolist()
                if not sids:
                    continue
                a_s = abund.loc[sp, sids].values.astype(float)
                pc_s, _, mc_s, _, mdc_s, _, lfc_s, U_s, p_s = species_stats(a_s, a_ctrl)
                strat_rows.append({"cohort": c, "stratum": stratum, "species_leaf": sp,
                                   "prev_case": pc_s, "mean_case": mc_s, "median_case": mdc_s,
                                   "log2fc_case_ctrl": lfc_s, "mw_U": U_s, "mw_p": p_s,
                                   "n_case": len(sids), "n_ctrl": len(ctrl_ids)})

    out = pd.DataFrame(pooled_rows)
    out.to_csv(os.path.join(OUTDIR, "discovery_log2fc.tsv"), sep="\t", index=False)
    pd.DataFrame(strat_rows).to_csv(os.path.join(OUTDIR, "discovery_log2fc_per_stratum.tsv"), sep="\t", index=False)
    print(f"Wrote discovery_log2fc.tsv ({len(out)} rows) + per_stratum", flush=True)


if __name__ == "__main__":
    main()
