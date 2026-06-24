"""Stage 4 wiring: target paths and the targeted/untargeted classification."""
from __future__ import annotations

REPO = "/home/kardokhk/work/Omics/analysis"

ORDER = [
    "YACHIDA_CRC_2019",
    "ERAWIJANTARI_GASTRIC_CANCER_2020",
    "FRANZOSA_IBD_2019",
    "iHMP_IBDMDB_2019",
    "MARS_IBS_2020",
    "WANG_ESRD_2020",
]

# Metabolome platform classification
TARGETED = {"YACHIDA_CRC_2019", "ERAWIJANTARI_GASTRIC_CANCER_2020", "MARS_IBS_2020"}
UNTARGETED = {"FRANZOSA_IBD_2019", "iHMP_IBDMDB_2019", "WANG_ESRD_2020"}

OUT_BASE = f"{REPO}/analysis/stage4_features"

# Stage 4 filter thresholds (per pipeline doc Stage 4)
SPECIES_PREV_MIN = 0.05            # 5%
SPECIES_MEAN_ABUND_MIN = 1e-5      # MPA4 reports rel-abund as %, so this is 1e-5 % = 1e-7 fraction
                                   # Doc reads as fraction; we apply on the same scale as MPA4 (i.e. % by default).
                                   # Actual application: feature mean / 100 ≥ 1e-5 (fraction). Implemented in code.
META_PREV_TARGETED = 0.05
META_PREV_UNTARGETED = 0.50
META_MISS_MAX = 0.40
REDUNDANCY_RHO = 0.99
CV_TOP_N = 400


def metaphlan_path(study):
    return f"{REPO}/metagenomics/processed/{study}/metaphlan4/merged_abundance.tsv"


def metabolite_abund_path(study):
    return f"{REPO}/metabolomics/harmonised/{study}/metabolites_abundance.tsv"


def alignment_path(study):
    return f"{REPO}/metabolomics/harmonised/{study}/sample_alignment.tsv"


def metadata_path(study):
    return f"{REPO}/metabolomics/harmonised/{study}/metabolites_metadata.tsv"


def out_dir(study, sub=""):
    p = f"{OUT_BASE}/{study}"
    if sub:
        p = f"{p}/{sub}"
    return p
