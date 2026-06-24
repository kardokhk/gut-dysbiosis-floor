#!/usr/bin/env python
"""External validation of the 70 cross-cohort depleted-keystone signature in
KARLSSON_T2D_2013 (novel disease context: T2D, not in discovery set)."""
import os, sys
import pandas as pd
sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import run_cohort

OUTDIR = "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation/karlsson_t2d"
ABUND = "/home/kardokhk/work/Omics/analysis/metagenomics/processed/KARLSSON_T2D_2013/metaphlan4/merged_abundance.tsv"
META = "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/KARLSSON_T2D_2013/KARLSSON_T2D_2013_metadata.tsv"

md = pd.read_csv(META, sep="\t", dtype=str)
case_ids = md.loc[md["Study.Group"] == "T2D", "run_accession"].astype(str).tolist()
ctrl_ids = md.loc[md["Study.Group"] == "Control", "run_accession"].astype(str).tolist()

res = run_cohort(OUTDIR, ABUND, case_ids, ctrl_ids, "T2D", "Control",
                 cohort_short="KARLSSON_T2D_2013", disease="T2D")
print("RESULT:", res)
