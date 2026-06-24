#!/usr/bin/env python3
"""Stage 4 step 4d — write inputs for ANCOM-BC2 sensitivity analysis.

Per cohort, write under analysis/stage4_features/<STUDY>/4d_ancom/inputs/:
  counts.tsv   features × samples (integer counts; we approximate by multiplying
               MPA4 percent abundances by total read pairs from QC summary).
               If total reads not available, write the relative abundance and
               flag accordingly.
  metadata.tsv sample_id, Study.Group, Age, Gender, BMI, Antibiotic
               (only columns present in the cohort's metadata; absent ones are blank).

Then write a stub `run_ancom_bc2.R` that the user can invoke once R/ANCOMBC are
installed. We do NOT install or run it here — the install pulls Bioconductor.
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from cohort_config4 import ORDER, OUT_BASE, REPO, alignment_path, metadata_path, out_dir


# Map cohort → metadata column name for each canonical covariate. None means
# the cohort doesn't have that covariate.
COVARIATE_MAP = {
    "YACHIDA_CRC_2019":              {"age": "Age", "sex": "Gender", "bmi": "BMI", "antibiotics": None},
    "ERAWIJANTARI_GASTRIC_CANCER_2020": {"age": "Age", "sex": "Gender", "bmi": "BMI", "antibiotics": None},
    "FRANZOSA_IBD_2019":             {"age": "Age", "sex": None,      "bmi": None,  "antibiotics": "antibiotic"},
    "iHMP_IBDMDB_2019":              {"age": "consent_age", "sex": "Gender", "bmi": "BMI_at_baseline", "antibiotics": "Antibiotics"},
    "MARS_IBS_2020":                 {"age": "Age", "sex": "Gender", "bmi": "BMI", "antibiotics": "Antibiotics"},
    "WANG_ESRD_2020":                {"age": "Age", "sex": "Gender", "bmi": "BMI", "antibiotics": None},
}


def read_qc_total_reads(study):
    """Look up total reads per sample from study_qc_summary.tsv if present.

    Returns dict run_accession -> int total reads, or {} if not parseable.
    """
    p = f"{REPO}/metagenomics/processed/{study}/qc/study_qc_summary.tsv"
    if not os.path.exists(p):
        return {}
    out = {}
    with open(p, "r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        # likely columns include sample, raw_reads, post_fastp_reads, host_pct, k2_pct
        # we want post-host read count — best proxy for "depth" used in counts construction
        cols = rdr.fieldnames or []
        sample_col = "sample" if "sample" in cols else cols[0]
        for r in rdr:
            try:
                bt2 = float(r.get("bt2_total", "") or 0)
                pct_host = float(r.get("pct_host", "") or 0)
                if bt2 > 0:
                    out[r[sample_col]] = int(round(bt2 * (1.0 - pct_host / 100.0)))
                else:
                    pf = float(r.get("post_fastp_reads", "") or 0)
                    if pf > 0:
                        out[r[sample_col]] = int(pf)
            except (ValueError, KeyError):
                continue
    return out


def write_cohort(study):
    out = out_dir(study, "4d_ancom/inputs")
    os.makedirs(out, exist_ok=True)

    # Read filtered species (the ANCOM-BC2 input is the same matrix Stage 4 retains)
    species = pd.read_csv(f"{out_dir(study)}/final/species.tsv",
                          sep="\t", dtype=str, keep_default_na=False)
    species["Sample"] = species["Sample"].astype(str)
    species = species.set_index("Sample")
    species = species.replace({"": np.nan}).apply(pd.to_numeric, errors="coerce").fillna(0.0)

    # Pseudo-count construction: rel-abund (%) × depth / 100.
    paired = pd.read_csv(f"{out_dir(study)}/raw_paired/paired_samples.tsv",
                         sep="\t", dtype=str, keep_default_na=False)
    paired["sample_id"] = paired["sample_id"].astype(str)
    sample_to_run = dict(zip(paired["sample_id"], paired["run_accession"]))

    depths = read_qc_total_reads(study)
    depth_basis = "post_host_reads"
    if not depths:
        depth_basis = "uniform_1e6"

    counts = species.copy()
    counts_basis_col = []
    for s in counts.index:
        d = depths.get(sample_to_run.get(s, ""), None)
        if d is None or d <= 0:
            d = 1_000_000  # uniform fallback so ANCOM-BC2 still runs
            counts_basis_col.append("uniform_1e6")
        else:
            counts_basis_col.append(str(d))
        counts.loc[s] = (species.loc[s] * d / 100.0).round().astype(int)

    # ANCOM-BC2 expects features × samples (taxa rows × sample cols)
    counts_t = counts.T
    counts_t.to_csv(f"{out}/counts.tsv", sep="\t", index=True, index_label="taxon")

    # Metadata
    md = pd.read_csv(metadata_path(study), sep="\t", dtype=str, keep_default_na=False)
    md["Sample"] = md["Sample"].astype(str)
    md = md[md["Sample"].isin(set(species.index))]
    cov = COVARIATE_MAP[study]
    out_md = pd.DataFrame({
        "sample_id": md["Sample"].values,
        "Study.Group": md["Study.Group"].values,
        "Age": md[cov["age"]].values if cov["age"] else "",
        "Sex": md[cov["sex"]].values if cov["sex"] else "",
        "BMI": md[cov["bmi"]].values if cov["bmi"] else "",
        "Antibiotics": md[cov["antibiotics"]].values if cov["antibiotics"] else "",
        "depth_basis": [counts_basis_col[list(counts.index).index(s)] for s in md["Sample"].values],
    })
    # Ensure metadata is in the same sample order as counts columns
    out_md = out_md.set_index("sample_id").loc[list(counts_t.columns)].reset_index()
    out_md.to_csv(f"{out}/metadata.tsv", sep="\t", index=False)

    # Manifest of what's in / not in this cohort's covariate set
    info = {
        "cohort": study,
        "n_paired": len(species.index),
        "n_species": len(species.columns),
        "depth_source": "post_host_reads from qc/study_qc_summary.tsv" if depths else "missing — used uniform_1e6 fallback",
        "covariates_present": ",".join(k for k, v in cov.items() if v) or "none",
        "covariates_missing": ",".join(k for k, v in cov.items() if not v) or "none",
    }
    with open(f"{out}/info.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=list(info.keys()))
        w.writeheader()
        w.writerow(info)

    print(f"[{study}] counts {counts_t.shape}  metadata {out_md.shape}  "
          f"depth={info['depth_source']}  covars={info['covariates_present']}",
          flush=True)


R_STUB = r"""# ANCOM-BC2 sensitivity pre-filter — Stage 4d
#
# Run inside an R env with: BiocManager::install(c('ANCOMBC','phyloseq','TreeSummarizedExperiment'))
#
# Usage:
#   Rscript run_ancom_bc2.R <COHORT_DIR>
# where <COHORT_DIR> is e.g. analysis/stage4_features/YACHIDA_CRC_2019/4d_ancom
#
# Reads inputs/{counts.tsv, metadata.tsv}; writes results/{ancombc2_results.tsv,
# log.txt}.
suppressPackageStartupMessages({
  library(ANCOMBC)
  library(phyloseq)
  library(TreeSummarizedExperiment)
})

args <- commandArgs(trailingOnly = TRUE)
cohort_dir <- args[1]
in_dir <- file.path(cohort_dir, 'inputs')
out_dir <- file.path(cohort_dir, 'results')
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

counts <- read.table(file.path(in_dir, 'counts.tsv'), header=TRUE, sep='\t',
                     row.names=1, check.names=FALSE)
metad  <- read.table(file.path(in_dir, 'metadata.tsv'), header=TRUE, sep='\t',
                     check.names=FALSE)
rownames(metad) <- metad$sample_id
metad <- metad[colnames(counts), , drop=FALSE]

# Build covariate formula from columns that have variation
fix_terms <- 'Study.Group'
for (c in c('Age','Sex','BMI','Antibiotics')) {
  vals <- metad[[c]]
  if (is.null(vals) || all(vals == '') || length(unique(na.omit(vals))) < 2) next
  fix_terms <- c(fix_terms, c)
}
fix_formula <- paste(fix_terms, collapse=' + ')
cat('Formula: ', fix_formula, '\n', file=file.path(out_dir, 'log.txt'))

tse <- TreeSummarizedExperiment(
  assays = list(counts = as.matrix(counts)),
  colData = metad
)

res <- ancombc2(
  data = tse,
  assay_name = 'counts',
  fix_formula = fix_formula,
  rand_formula = NULL,
  group = 'Study.Group',
  struc_zero = TRUE,
  neg_lb = TRUE,
  alpha = 0.05,
  global = TRUE,
  pairwise = TRUE,
  pseudo_sens = TRUE
)

write.table(res$res, file.path(out_dir, 'ancombc2_results.tsv'),
            sep='\t', quote=FALSE, row.names=FALSE)
cat('Wrote: ', file.path(out_dir, 'ancombc2_results.tsv'), '\n',
    append=TRUE, file=file.path(out_dir, 'log.txt'))
"""


def main():
    print("Stage 4 step 4d — scaffold ANCOM-BC2 inputs", flush=True)
    for s in ORDER:
        write_cohort(s)
    # Common R stub at stage level (single file, takes <COHORT_DIR> arg)
    stub_path = f"{OUT_BASE}/run_ancom_bc2.R"
    with open(stub_path, "w", encoding="utf-8") as fh:
        fh.write(R_STUB)
    print(f"R stub: {stub_path}", flush=True)
    print(
        "NOTE: ANCOM-BC2 not run. Install with:\n"
        "  conda create -n ancombc r-base bioconductor-ancombc\n"
        "Then for each cohort:\n"
        "  Rscript analysis/stage4_features/run_ancom_bc2.R "
        "analysis/stage4_features/<STUDY>/4d_ancom",
        flush=True,
    )


if __name__ == "__main__":
    main()
