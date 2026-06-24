"""Stage 8 common config: comparisons + helpers."""
from __future__ import annotations
import re
from pathlib import Path

ROOT = Path("/home/kardokhk/work/Omics/analysis")
STAGE7 = ROOT / "analysis/stage7_keystones"
STAGE6 = ROOT / "analysis/stage6_networks"
STAGE8 = ROOT / "analysis/stage8_meta"

HEADLINE_TRACK = "spearman"

# Disease-vs-control comparisons. Key: (study, control_stratum, disease_stratum).
# Skipped per instructions: YACHIDA Stage_0 (0 edges), ERAWIJANTARI Gastrectomy (0 edges).
COMPARISONS = [
    # YACHIDA: Healthy vs each disease arm
    ("YACHIDA_CRC_2019", "Healthy", "HS"),
    ("YACHIDA_CRC_2019", "Healthy", "MP"),
    ("YACHIDA_CRC_2019", "Healthy", "Stage_I_II"),
    ("YACHIDA_CRC_2019", "Healthy", "Stage_III_IV"),
    # FRANZOSA: Control vs CD/UC
    ("FRANZOSA_IBD_2019", "Control", "CD"),
    ("FRANZOSA_IBD_2019", "Control", "UC"),
    # iHMP: nonIBD vs CD/UC
    ("iHMP_IBDMDB_2019", "nonIBD", "CD"),
    ("iHMP_IBDMDB_2019", "nonIBD", "UC"),
    # MARS: H vs C/D
    ("MARS_IBS_2020", "H", "C"),
    ("MARS_IBS_2020", "H", "D"),
    # WANG: Control vs ESRD
    ("WANG_ESRD_2020", "Control", "ESRD"),
]

# All disease strata (for conservation)
DISEASE_STRATA = {
    "YACHIDA_CRC_2019": ["HS", "MP", "Stage_I_II", "Stage_III_IV"],
    "ERAWIJANTARI_GASTRIC_CANCER_2020": [],   # Gastrectomy 0 edges -> skip
    "FRANZOSA_IBD_2019": ["CD", "UC"],
    "iHMP_IBDMDB_2019": ["CD", "UC"],
    "MARS_IBS_2020": ["C", "D"],
    "WANG_ESRD_2020": ["ESRD"],
}
CONTROL_STRATA = {
    "YACHIDA_CRC_2019": "Healthy",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "Healthy",
    "FRANZOSA_IBD_2019": "Control",
    "iHMP_IBDMDB_2019": "nonIBD",
    "MARS_IBS_2020": "H",
    "WANG_ESRD_2020": "Control",
}

# Pooled-vs-stratified showcase
POOLED_VS_STRATIFIED_COHORTS = [
    "FRANZOSA_IBD_2019",
    "YACHIDA_CRC_2019",
    "WANG_ESRD_2020",
]


_S_TOKEN = re.compile(r"\bs__([^|;]+)$")


def species_leaf(taxonomy: str) -> str | None:
    """Return s__leaf token from a full lineage string. None if not species-level."""
    if not isinstance(taxonomy, str):
        return None
    m = _S_TOKEN.search(taxonomy.strip())
    if not m:
        return None
    leaf = m.group(1).strip()
    return leaf or None


def nodes_path(study: str, track: str, stratum: str) -> Path:
    return STAGE7 / study / track / stratum / "nodes.tsv"


def edges_path(study: str, track: str, stratum: str, fdr: str = "05") -> Path:
    return STAGE6 / study / track / stratum / f"edges_fdr{fdr}.tsv"
