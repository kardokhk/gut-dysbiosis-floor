#!/usr/bin/env python
"""External validation of the 70 cross-cohort depleted-keystone signature in
ZELLER_CRC_2014 (disease-matched CRC validation; addresses CRITIQUE R10/W9)."""
import os, sys
import pandas as pd
sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import run_cohort

OUTDIR = "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation/zeller_crc"
ABUND = "/home/kardokhk/work/Omics/analysis/metagenomics/processed/ZELLER_CRC_2014/metaphlan4/merged_abundance.tsv"
META = "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/ZELLER_CRC_2014/ZELLER_CRC_2014_metadata.tsv"

md = pd.read_csv(META, sep="\t", dtype=str)
case_ids = md.loc[md["Study.Group"] == "CRC", "run_accession"].astype(str).tolist()
ctrl_ids = md.loc[md["Study.Group"] == "Control", "run_accession"].astype(str).tolist()

res = run_cohort(OUTDIR, ABUND, case_ids, ctrl_ids, "CRC", "Control",
                 cohort_short="ZELLER_CRC_2014", disease="CRC")
print("RESULT:", res)
