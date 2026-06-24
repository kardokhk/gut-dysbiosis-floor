"""Shared v14 cohort config + scoring + style for the ten-cohort 18-species panel.

Wraps the v11 style helper (_v11_common.set_style/save/panel_label/italic_species)
and adds the v14 ten-cohort metadata, disease palette, and the full-table CLR
nucleus score recompute (identical to stage_v14/downstream_benchmark_k18.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/kardokhk/work/Omics/analysis")
STAGE_V14 = ROOT / "analysis/stage_v14"
PROC = ROOT / "metagenomics/processed"
META = ROOT / "metagenomics/raw_metagenomics/metadata"
NEW = ROOT / "analysis/stage_v13/new_cohorts"
PSEUDO = 1e-6

V11_SCRIPTS = ROOT / "analysis/stage_v10/figures_v11/scripts"
sys.path.insert(0, str(V11_SCRIPTS))
from _v11_common import (  # noqa: E402,F401
    set_style, save, panel_label, italic_species,
    PANEL_WIDTH_FULL, PANEL_WIDTH_HALF, MM,
)

sys.path.insert(0, str(ROOT / "analysis/stage_external_validation"))
from _validate_lib import load_abund  # noqa: E402

FIG_V14 = STAGE_V14 / "figures_v14"
MAIN_DIR = FIG_V14 / "main"
SUPP_DIR = FIG_V14 / "supp"

NUCLEUS = json.load(open(STAGE_V14 / "nucleus_selection_k10.json"))["nucleus_species"]

# Ten held-out cohorts (display short labels + disease + continent).
COHORT_SHORT = {
    "hirayama_pd": "Nishiwaki PD",
    "zeller_crc": "Zeller CRC",
    "wallen_pd": "Wallen PD",
    "karlsson_t2d": "Karlsson T2D",
    "heq_cd": "He pCD",
    "imsms_ms": "iMSMS MS",
    "zhuf_scz": "Zhu SCZ",
    "vervier_ibs": "Vervier IBS",
    "qin_t2d": "Qin T2D",
    "li_esrd": "Zhang ESRD",
}

COHORT_DISEASE = {
    "hirayama_pd": "PD", "zeller_crc": "CRC", "wallen_pd": "PD",
    "karlsson_t2d": "T2D", "heq_cd": "pCD", "imsms_ms": "MS",
    "zhuf_scz": "SCZ", "vervier_ibs": "IBS", "qin_t2d": "T2D",
    "li_esrd": "ESRD",
}

COHORT_CONTINENT = {
    "hirayama_pd": "Asia", "zeller_crc": "Europe", "wallen_pd": "Americas",
    "karlsson_t2d": "Europe", "heq_cd": "Asia", "imsms_ms": "Europe",
    "zhuf_scz": "Asia", "vervier_ibs": "Europe", "qin_t2d": "Asia",
    "li_esrd": "Asia",
}

DISEASE_COLOR = {
    "CRC":     "#D55E00",
    "Gastric": "#E69F00",
    "IBD":     "#0072B2",
    "IBS":     "#009E73",
    "ESRD":    "#CC79A7",
    "PD":      "#56B4E9",
    "pCD":     "#8C564B",
    "T2D":     "#BCBD22",
    "MS":      "#17BECF",
    "SCZ":     "#7F7F7F",
}

# Suggested display order (strongest depletion to weakest, inverter last).
DISPLAY_ORDER = [
    "heq_cd", "li_esrd", "zeller_crc", "karlsson_t2d", "qin_t2d",
    "wallen_pd", "zhuf_scz", "imsms_ms", "vervier_ibs", "hirayama_pd",
]

# abundance path + label loader spec (mirrors downstream_benchmark_k18.py COHORTS)
COHORTS_CFG = {
    "hirayama_pd": dict(abund=PROC/"HIRAYAMA_PD_2024/metaphlan4/merged_abundance.tsv",
                        meta=None, spec=None, kind="hirayama"),
    "zeller_crc":  dict(abund=PROC/"ZELLER_CRC_2014/metaphlan4/merged_abundance.tsv",
                        meta=META/"ZELLER_CRC_2014/ZELLER_CRC_2014_metadata.tsv",
                        spec=("Study.Group","CRC","Control","run_accession")),
    "wallen_pd":   dict(abund=PROC/"WALLEN_PD_2022/metaphlan4/merged_abundance.tsv",
                        meta=META/"WALLEN_PD_2022/WALLEN_PD_2022_metadata.tsv",
                        spec=("Study.Group","PD","Control","run_accession")),
    "karlsson_t2d":dict(abund=PROC/"KARLSSON_T2D_2013/metaphlan4/merged_abundance.tsv",
                        meta=META/"KARLSSON_T2D_2013/KARLSSON_T2D_2013_metadata.tsv",
                        spec=("Study.Group","T2D","Control","run_accession")),
    "heq_cd":      dict(abund=PROC/"HEQ_CD_2017/metaphlan4/merged_abundance.tsv",
                        meta=META/"HEQ_CD_2017/metadata.tsv",
                        spec=("Study_Group","CD","Control","run_accession")),
    "imsms_ms":    dict(abund=PROC/"IMSMS_MS_2022/metaphlan4/merged_abundance.tsv",
                        meta=META/"IMSMS_MS_2022/metadata.tsv",
                        spec=("Study_Group","MS","Control","run_accession")),
    "zhuf_scz":    dict(abund=PROC/"ZHUF_SCZ_2020/metaphlan4/merged_abundance.tsv",
                        meta=META/"ZHUF_SCZ_2020/metadata.tsv",
                        spec=("Study_Group","SCZ","Control","run_accession")),
    "vervier_ibs": dict(abund=NEW/"VERVIER_IBS_2021/merged_abundance.tsv",
                        meta=NEW/"VERVIER_IBS_2021/sample_metadata.tsv",
                        spec=("CaseCtrl","Case","Control","run_accession")),
    "qin_t2d":     dict(abund=NEW/"QIN_T2D_2012/merged_abundance.tsv",
                        meta=NEW/"QIN_T2D_2012/sample_metadata.tsv",
                        spec=("CaseCtrl","Case","Control","run_accession")),
    "li_esrd":     dict(abund=NEW/"LI_ESRD_2023/merged_abundance.tsv",
                        meta=NEW/"LI_ESRD_2023/sample_metadata.tsv",
                        spec=("CaseCtrl","Case","Control","run_accession")),
}


def load_case_ctrl(short, info, sample_cols):
    if info.get("kind") == "hirayama":
        md = pd.read_csv(META/"DRA016410_full.tsv", sep="\t", dtype=str)
        md["g"] = md["sample_title"].map(
            lambda t: "PD" if str(t).startswith("I-")
            else ("Control" if str(t).startswith("N-") else "X"))
        case = md.loc[md.g == "PD", "run_accession"].astype(str).tolist()
        ctrl = md.loc[md.g == "Control", "run_accession"].astype(str).tolist()
    else:
        col, cv, ctv, idc = info["spec"]
        md = pd.read_csv(info["meta"], sep="\t", dtype=str)
        case = md.loc[md[col] == cv, idc].astype(str).tolist()
        ctrl = md.loc[md[col] == ctv, idc].astype(str).tolist()
    sc = set(sample_cols)
    return [s for s in case if s in sc], [s for s in ctrl if s in sc]


def full_table_clr_score(sp, samples):
    """Full-table CLR, then mean over the present nucleus species.

    Identical to downstream_benchmark_k18.full_table_clr (the headline score).
    """
    M = sp[samples].values.astype(float)
    M = np.where(M < 0, 0.0, M)
    L = np.log(M + PSEUDO)
    clr = L - L.mean(axis=0, keepdims=True)
    clr_df = pd.DataFrame(clr, index=sp.index, columns=samples)
    present = [s for s in NUCLEUS if s in sp.index]
    return clr_df.loc[present, :].mean(axis=0), len(present)


def per_sample_score_df(short):
    """Return DataFrame(sample, group, score) for one cohort, or None."""
    info = COHORTS_CFG[short]
    sp, scols = load_abund(str(info["abund"]))
    sp.columns = sp.columns.astype(str)
    sp.index = sp.index.astype(str)
    case, ctrl = load_case_ctrl(short, info, scols)
    if len(case) < 2 or len(ctrl) < 2:
        return None, 0
    samples = case + ctrl
    score, npres = full_table_clr_score(sp, samples)
    df = pd.DataFrame({
        "sample": samples,
        "group": ["case"] * len(case) + ["control"] * len(ctrl),
        "score": score[samples].values,
    })
    return df, npres
