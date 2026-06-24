"""Shared style + IO helpers for Stage 10 figures."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path("/home/kardokhk/work/Omics/analysis")
ANALYSIS = ROOT / "analysis"
STAGE10 = ANALYSIS / "stage10_figures"
MAIN = STAGE10 / "main"
SUPP = STAGE10 / "supplementary"
LOGS = STAGE10 / "logs"

STAGE4 = ANALYSIS / "stage4_features"
STAGE6 = ANALYSIS / "stage6_networks"
STAGE7 = ANALYSIS / "stage7_keystones"
STAGE8 = ANALYSIS / "stage8_meta"
STAGE9 = ANALYSIS / "stage9_mechanism"

COHORTS = [
    "YACHIDA_CRC_2019",
    "ERAWIJANTARI_GASTRIC_CANCER_2020",
    "FRANZOSA_IBD_2019",
    "iHMP_IBDMDB_2019",
    "MARS_IBS_2020",
    "WANG_ESRD_2020",
]

COHORT_SHORT = {
    "YACHIDA_CRC_2019": "Yachida CRC",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "Erawijantari Gastric",
    "FRANZOSA_IBD_2019": "Franzosa IBD",
    "iHMP_IBDMDB_2019": "iHMP IBDMDB",
    "MARS_IBS_2020": "MARS IBS",
    "WANG_ESRD_2020": "Wang ESRD",
}

COHORT_DISEASE = {
    "YACHIDA_CRC_2019": "CRC",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "GASTRIC",
    "FRANZOSA_IBD_2019": "IBD",
    "iHMP_IBDMDB_2019": "IBD",
    "MARS_IBS_2020": "IBS",
    "WANG_ESRD_2020": "ESRD",
}

COHORT_PLATFORM = {
    "YACHIDA_CRC_2019": "targeted",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "targeted",
    "FRANZOSA_IBD_2019": "untargeted",
    "iHMP_IBDMDB_2019": "untargeted",
    "MARS_IBS_2020": "targeted",
    "WANG_ESRD_2020": "untargeted",
}

COHORT_COLOR = {
    "YACHIDA_CRC_2019": "#e6194b",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "#f58231",
    "FRANZOSA_IBD_2019": "#4363d8",
    "iHMP_IBDMDB_2019": "#42d4f4",
    "MARS_IBS_2020": "#3cb44b",
    "WANG_ESRD_2020": "#911eb4",
}

DISEASE_COLOR = {
    "CRC": "#e6194b",
    "GASTRIC": "#f58231",
    "IBD-CD": "#4363d8",
    "IBD-UC": "#42d4f4",
    "IBS": "#3cb44b",
    "ESRD": "#911eb4",
}

VIEW_COLOR = {
    "T": "#1f77b4",   # taxa
    "M": "#d62728",   # metabolites
}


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


def save(fig, out_stem: Path):
    """Save figure as .pdf + .png at 300 DPI."""
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_stem) + ".pdf")
    fig.savefig(str(out_stem) + ".png", dpi=300)
    plt.close(fig)


def read_tsv(path, **kw):
    """pandas read_tsv with sample_id always string."""
    kw.setdefault("sep", "\t")
    kw.setdefault("dtype", {"sample_id": str, "Sample": str, "subject": str})
    return pd.read_csv(path, **kw)


def log_done(script_name: str, msg: str = "OK"):
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / f"{script_name}.log", "w") as fh:
        fh.write(msg + "\n")
