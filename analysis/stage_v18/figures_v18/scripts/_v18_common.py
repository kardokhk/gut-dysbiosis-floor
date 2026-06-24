"""Shared v18 cohort config + scoring + style.

v18 is a FIGURE-POLISH revision of v17. The SCIENCE, NUMBERS, and PLOT-TYPE
ENCODINGS are locked from v17: this module reuses the v16 nine-cohort held-out
machinery (scoring, COHORTS_CFG, NUCLEUS) and the v11 style helpers UNCHANGED;
it only (a) repoints figure OUTPUT dirs to stage_v18/figures_v18 and (b) supplies
the unified study-naming labels ("Surname *et al.* (DISEASE)", with *et al.*
rendered in matplotlib mathtext italic) for every cohort, plus consortium labels
for iHMP and iMSMS (no "et al.").

Data are read from the SAME locations as v16/v17 (stage_v16 TSV/JSON, stage_v10
discovery tables); only the rendered PNG/PDF labels and output paths change.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Reuse all v16 held-out machinery (scoring, COHORTS_CFG, NUCLEUS, palette,
# DISPLAY_ORDER, COHORT_DISEASE/CONTINENT) + the wrapped v11 style helpers.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from _v16_common import (  # noqa: E402,F401
    ROOT, STAGE_V14, STAGE_V16, PROC, META, NEW, PSEUDO,
    set_style, save, panel_label, italic_species,
    PANEL_WIDTH_FULL, PANEL_WIDTH_HALF, MM,
    NUCLEUS, COHORT_DISEASE, COHORT_CONTINENT, DISEASE_COLOR, DISPLAY_ORDER,
    COHORTS_CFG, load_case_ctrl, full_table_clr_score, per_sample_score_df,
)

# v18 output dirs (figures regenerated here; data still read from stage_v16/v10).
FIG_V18 = ROOT / "analysis/stage_v18/figures_v18"
MAIN_DIR = FIG_V18 / "main"
SUPP_DIR = FIG_V18 / "supp"
# Back-compat aliases so copied scripts that reference the older names still write
# into the v18 tree.
FIG_V14 = FIG_V18
FIG_V16 = FIG_V18
FIG_V17 = FIG_V18


# ---------------------------------------------------------------------------
# Unified study-naming labels (locked from v17).
#   * 13 single-lab studies  -> "Surname <mathtext italic et al.> (DISEASE)"
#   * 2 consortia (iHMP, iMSMS) -> "iHMP (IBD)" / "iMSMS (MS)" (no et al.)
# The mathtext span italicises only "et al." (surname + disease stay upright),
# rendering correctly in matplotlib tick labels / legends / annotations.
# ---------------------------------------------------------------------------
def etal(surname: str, disease: str) -> str:
    """Surname et al. (DISEASE) with *et al.* in mathtext italic."""
    return f"{surname} $\\mathit{{et\\ al.}}$ ({disease})"


# Plain-text equivalents (no mathtext) for any non-matplotlib use.
def etal_plain(surname: str, disease: str) -> str:
    return f"{surname} et al. ({disease})"


CONSORTIUM = {"imsms_ms", "iHMP_IBDMDB_2019"}

# Unified label map keyed by BOTH the v16 lower-case keys and the v11 upper-case
# discovery keys, so every figure script resolves the same display string.
COHORT_SHORT = {
    # --- held-out nine (v16 keys) ---
    "zeller_crc":   etal("Zeller", "CRC"),
    "wallen_pd":    etal("Wallen", "PD"),
    "karlsson_t2d": etal("Karlsson", "T2D"),
    "heq_cd":       etal("He", "pCD"),
    "imsms_ms":     "iMSMS (MS)",                 # consortium
    "zhuf_scz":     etal("Zhu", "SCZ"),
    "vervier_ibs":  etal("Vervier", "IBS"),
    "qin_t2d":      etal("Qin", "T2D"),
    "li_esrd":      etal("Zhang", "ESRD"),
    # --- six discovery (v11 keys) ---
    "YACHIDA_CRC_2019":                 etal("Yachida", "CRC"),
    "ERAWIJANTARI_GASTRIC_CANCER_2020": etal("Erawijantari", "gc"),
    "FRANZOSA_IBD_2019":                etal("Franzosa", "IBD"),
    "iHMP_IBDMDB_2019":                 "iHMP (IBD)",   # consortium
    "MARS_IBS_2020":                    etal("Mars", "IBS"),
    "WANG_ESRD_2020":                   etal("Wang", "ESRD"),
}

# Plain-text variant (same keys) for filenames / non-mathtext contexts.
COHORT_SHORT_PLAIN = {
    "zeller_crc":   etal_plain("Zeller", "CRC"),
    "wallen_pd":    etal_plain("Wallen", "PD"),
    "karlsson_t2d": etal_plain("Karlsson", "T2D"),
    "heq_cd":       etal_plain("He", "pCD"),
    "imsms_ms":     "iMSMS (MS)",
    "zhuf_scz":     etal_plain("Zhu", "SCZ"),
    "vervier_ibs":  etal_plain("Vervier", "IBS"),
    "qin_t2d":      etal_plain("Qin", "T2D"),
    "li_esrd":      etal_plain("Zhang", "ESRD"),
    "YACHIDA_CRC_2019":                 etal_plain("Yachida", "CRC"),
    "ERAWIJANTARI_GASTRIC_CANCER_2020": etal_plain("Erawijantari", "gc"),
    "FRANZOSA_IBD_2019":                etal_plain("Franzosa", "IBD"),
    "iHMP_IBDMDB_2019":                 "iHMP (IBD)",
    "MARS_IBS_2020":                    etal_plain("Mars", "IBS"),
    "WANG_ESRD_2020":                   etal_plain("Wang", "ESRD"),
}
