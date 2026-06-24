#!/usr/bin/env python
"""External validation of the 70 cross-cohort depleted-keystone signature in
IMSMS_MS_2022 (Multiple Sclerosis, UK baseline; Wave F)."""
import os, sys
import pandas as pd
sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import run_cohort

OUTDIR = "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation/imsms_ms"
ABUND = "/home/kardokhk/work/Omics/analysis/metagenomics/processed/IMSMS_MS_2022/metaphlan4/merged_abundance.tsv"
META = "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/IMSMS_MS_2022/metadata.tsv"

md = pd.read_csv(META, sep="\t", dtype={"Sample": str})
case_ids = md.loc[md["Study_Group"] == "MS", "run_accession"].astype(str).tolist()
ctrl_ids = md.loc[md["Study_Group"] == "Control", "run_accession"].astype(str).tolist()

res = run_cohort(OUTDIR, ABUND, case_ids, ctrl_ids, "MS", "Control",
                 cohort_short="IMSMS_MS_2022", disease="MS")
print("RESULT:", res)
