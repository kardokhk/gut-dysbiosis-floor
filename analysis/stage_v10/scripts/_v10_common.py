"""Shared style + cohort metadata for v10 main figures."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/kardokhk/work/Omics/analysis")
ANALYSIS = ROOT / "analysis"
STAGE_V10 = ANALYSIS / "stage_v10"
FIG_DIR = STAGE_V10 / "figures"
STAGE4 = ANALYSIS / "stage4_features"
STAGE_EXT = ANALYSIS / "stage_external_validation"
STAGE9_DIABLO = ANALYSIS / "stage9_diablo"

DISCOVERY_COHORTS = [
    "YACHIDA_CRC_2019",
    "ERAWIJANTARI_GASTRIC_CANCER_2020",
    "FRANZOSA_IBD_2019",
    "iHMP_IBDMDB_2019",
    "MARS_IBS_2020",
    "WANG_ESRD_2020",
]

HELDOUT_COHORTS = [
    "hirayama_pd",
    "heq_cd",
    "zeller_crc",
    "wallen_pd",
    "karlsson_t2d",
    "imsms_ms",
    "zhuf_scz",
]

COHORT_SHORT = {
    "YACHIDA_CRC_2019": "Yachida CRC",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "Erawijantari Gastric",
    "FRANZOSA_IBD_2019": "Franzosa IBD",
    "iHMP_IBDMDB_2019": "iHMP IBDMDB",
    "MARS_IBS_2020": "MARS IBS",
    "WANG_ESRD_2020": "Wang ESRD",
    "hirayama_pd": "Hirayama PD",
    "heq_cd": "He Q. pCD",
    "zeller_crc": "Zeller CRC",
    "wallen_pd": "Wallen PD",
    "karlsson_t2d": "Karlsson T2D",
    "imsms_ms": "iMSMS MS",
    "zhuf_scz": "Zhu F. SCZ",
}

COHORT_DISEASE = {
    "YACHIDA_CRC_2019": "CRC",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "Gastric",
    "FRANZOSA_IBD_2019": "IBD",
    "iHMP_IBDMDB_2019": "IBD",
    "MARS_IBS_2020": "IBS",
    "WANG_ESRD_2020": "ESRD",
    "hirayama_pd": "PD",
    "heq_cd": "pCD",
    "zeller_crc": "CRC",
    "wallen_pd": "PD",
    "karlsson_t2d": "T2D",
    "imsms_ms": "MS",
    "zhuf_scz": "SCZ",
}

DISEASE_COLOR = {
    "CRC": "#e6194b",
    "Gastric": "#f58231",
    "IBD": "#4363d8",
    "IBS": "#3cb44b",
    "ESRD": "#911eb4",
    "PD": "#469990",
    "pCD": "#9A6324",
    "T2D": "#808000",
    "MS": "#000075",
    "SCZ": "#a9a9a9",
}

# Per-prompt platform mapping (used in Fig 1B + Fig 5 cohort palette)
COHORT_METABO_PLATFORM = {
    "YACHIDA_CRC_2019": "CE-TOF",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "CE-TOF",
    "MARS_IBS_2020": "NMR + tgt LC-MS",
    "FRANZOSA_IBD_2019": "Untargeted LC-MS",
    "iHMP_IBDMDB_2019": "Untargeted LC-MS",
    "WANG_ESRD_2020": "Untargeted GC/LC-MS",
}

PLATFORM_COLOR = {
    "CE-TOF": "#1b9e77",
    "NMR + tgt LC-MS": "#d95f02",
    "Untargeted LC-MS": "#7570b3",
    "Untargeted GC/LC-MS": "#e7298a",
}

# Cohort palette used in Fig 5 (shared with Fig 1's discovery cohort colours)
COHORT_COLOR = {
    "YACHIDA_CRC_2019": "#e6194b",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "#f58231",
    "FRANZOSA_IBD_2019": "#4363d8",
    "iHMP_IBDMDB_2019": "#42d4f4",
    "MARS_IBS_2020": "#3cb44b",
    "WANG_ESRD_2020": "#911eb4",
    "hirayama_pd": "#469990",
    "heq_cd": "#9A6324",
    "zeller_crc": "#e6194b",
    "wallen_pd": "#469990",
    "karlsson_t2d": "#808000",
    "imsms_ms": "#000075",
    "zhuf_scz": "#a9a9a9",
}

ROLE_COLOR = {"discovery": "#444444", "held-out": "#cccccc"}


def set_style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })


def save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(stem) + ".pdf")
    fig.savefig(str(stem) + ".png", dpi=300)
    plt.close(fig)


def italic_species(name: str) -> str:
    """Return a matplotlib-italic-ready string for a 'Genus_species' label."""
    s = str(name).replace("_", " ")
    spaced = s.replace(" ", r"\ ")
    return r"$\mathit{" + spaced + r"}$"
