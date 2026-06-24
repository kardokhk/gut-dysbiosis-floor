#!/usr/bin/env python
"""External validation of the 70 cross-cohort depleted-keystone signature in
HEQ_CD_2017 (pediatric Crohn disease, China; Wave F)."""
import os, sys
import pandas as pd
sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import run_cohort

OUTDIR = "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation/heq_cd"
ABUND = "/home/kardokhk/work/Omics/analysis/metagenomics/processed/HEQ_CD_2017/metaphlan4/merged_abundance.tsv"
META = "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/HEQ_CD_2017/metadata.tsv"

md = pd.read_csv(META, sep="\t", dtype={"Sample": str})
case_ids = md.loc[md["Study_Group"] == "CD", "run_accession"].astype(str).tolist()
ctrl_ids = md.loc[md["Study_Group"] == "Control", "run_accession"].astype(str).tolist()

res = run_cohort(OUTDIR, ABUND, case_ids, ctrl_ids, "pCD", "Control",
                 cohort_short="HEQ_CD_2017", disease="pCD")
print("RESULT:", res)
