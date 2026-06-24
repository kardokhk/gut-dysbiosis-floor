#!/usr/bin/env python
"""External validation of the 70 cross-cohort depleted-keystone signature in
WALLEN_PD_2022 (independent PD replication of HIRAYAMA; addresses W9 cohort artefact concern)."""
import os, sys
import pandas as pd
sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import run_cohort

OUTDIR = "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation/wallen_pd"
ABUND = "/home/kardokhk/work/Omics/analysis/metagenomics/processed/WALLEN_PD_2022/metaphlan4/merged_abundance.tsv"
META = "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/WALLEN_PD_2022/WALLEN_PD_2022_metadata.tsv"

md = pd.read_csv(META, sep="\t", dtype=str)
case_ids = md.loc[md["Study.Group"] == "PD", "run_accession"].astype(str).tolist()
ctrl_ids = md.loc[md["Study.Group"] == "Control", "run_accession"].astype(str).tolist()

res = run_cohort(OUTDIR, ABUND, case_ids, ctrl_ids, "PD", "Control",
                 cohort_short="WALLEN_PD_2022", disease="PD")
print("RESULT:", res)
