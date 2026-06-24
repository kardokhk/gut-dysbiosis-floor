"""Shared style + cohort metadata for v11 main + supplementary figures.

Nature/Cell publication style:
- Sans-serif (Helvetica-equivalent via DejaVu / Arial fallback)
- 7pt tick labels, 8pt axis labels, 9pt panel labels
- Vector PDF (Type-42 fonts) + 600 dpi PNG
- 180mm full width, 88mm single-column
- Perceptually uniform colormap (viridis / cividis) for continuous data
- Discrete categorical palette (Okabe-Ito + Wong palettes)
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/home/kardokhk/work/Omics/analysis")
ANALYSIS = ROOT / "analysis"
STAGE_V10 = ANALYSIS / "stage_v10"
STAGE_V9_BATCH = ANALYSIS / "stage_v9_batch"
STAGE_EXT = ANALYSIS / "stage_external_validation"
STAGE9_DIABLO = ANALYSIS / "stage9_diablo"
STAGE4 = ANALYSIS / "stage4_features"

FIG_V11_DIR = STAGE_V10 / "figures_v11"
MAIN_DIR = FIG_V11_DIR / "main"
SUPP_DIR = FIG_V11_DIR / "supp"

DISCOVERY_COHORTS = [
    "YACHIDA_CRC_2019",
    "ERAWIJANTARI_GASTRIC_CANCER_2020",
    "FRANZOSA_IBD_2019",
    "iHMP_IBDMDB_2019",
    "MARS_IBS_2020",
    "WANG_ESRD_2020",
]

HELDOUT_COHORTS = [
    "heq_cd",
    "karlsson_t2d",
    "zeller_crc",
    "wallen_pd",
    "zhuf_scz",
    "hirayama_pd",
    "imsms_ms",
]

COHORT_SHORT = {
    "YACHIDA_CRC_2019": "Yachida CRC",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "Erawijantari Gastric",
    "FRANZOSA_IBD_2019": "Franzosa IBD",
    "iHMP_IBDMDB_2019": "iHMP IBDMDB",
    "MARS_IBS_2020": "MARS IBS",
    "WANG_ESRD_2020": "Wang ESRD",
    "hirayama_pd": "Hirayama PD",
    "heq_cd": "He pCD",
    "zeller_crc": "Zeller CRC",
    "wallen_pd": "Wallen PD",
    "karlsson_t2d": "Karlsson T2D",
    "imsms_ms": "iMSMS MS",
    "zhuf_scz": "Zhu SCZ",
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

# Per-cohort sample counts (Table S1 verbatim).
# Discovery cohorts are multi-arm — we store totals and a "case-like" tally for plotting,
# computed from the arm breakdown in Table S1 (case-like = non-healthy / non-control arms).
# Held-out cohorts are simple case/ctrl.
# Format: (case_or_disease_arms, ctrl_or_healthy_arms, total_paired_or_heldout, role)
COHORT_N = {
    # discovery — case_arms / ctrl_arms / total / role
    # YACHIDA: HS / MP / Stage_0 / Stage_I_II / Stage_III_IV = case (215);
    # Healthy = ctrl (127); 342 total. Arm counts from metadata.tsv;
    # case/ctrl mapping per stage_v10/scripts/build_fig7.py DISCOVERY_CASE_GROUPS.
    "YACHIDA_CRC_2019": (215, 127, 342, "paired"),
    "ERAWIJANTARI_GASTRIC_CANCER_2020": (42, 54, 96, "paired"),
    "FRANZOSA_IBD_2019": (121, 56, 177, "paired"),     # 68 CD + 53 UC vs 56 Control
    "iHMP_IBDMDB_2019": (228, 89, 317, "paired"),       # 143 CD + 85 UC vs 89 nonIBD
    "MARS_IBS_2020": (292, 138, 430, "paired"),          # 125 C + 167 D vs 138 H
    "WANG_ESRD_2020": (67, 220, 287, "paired"),          # 67 ESRD vs 220 Control
    # held-out — case / ctrl / total / role
    "hirayama_pd":   (46, 111, 157, "heldout"),
    "heq_cd":        (49,  52, 101, "heldout"),
    "zeller_crc":    (53,  61, 114, "heldout"),
    "wallen_pd":     (80,  80, 160, "heldout"),
    "karlsson_t2d":  (53,  43,  96, "heldout"),
    "imsms_ms":      (65,  81, 146, "heldout"),
    "zhuf_scz":      (90,  81, 171, "heldout"),
}

COHORT_CONTINENT = {
    "YACHIDA_CRC_2019": "Asia",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "Asia",
    "FRANZOSA_IBD_2019": "Americas",
    "iHMP_IBDMDB_2019": "Americas",
    "MARS_IBS_2020": "Americas",
    "WANG_ESRD_2020": "Asia",
    "hirayama_pd": "Asia",
    "heq_cd": "Asia",
    "zeller_crc": "Europe",
    "wallen_pd": "Americas",
    "karlsson_t2d": "Europe",
    "imsms_ms": "Europe",
    "zhuf_scz": "Asia",
}

# Disease palette — Wong/Okabe-Ito-inspired, accessible
DISEASE_COLOR = {
    "CRC":     "#D55E00",   # vermillion
    "Gastric": "#E69F00",   # orange
    "IBD":     "#0072B2",   # blue
    "IBS":     "#009E73",   # bluish green
    "ESRD":    "#CC79A7",   # reddish purple
    "PD":      "#56B4E9",   # sky blue
    "pCD":     "#8C564B",   # brown
    "T2D":     "#BCBD22",   # olive
    "MS":      "#17BECF",   # teal
    "SCZ":     "#7F7F7F",   # grey
}

COHORT_METABO_PLATFORM = {
    "YACHIDA_CRC_2019": "CE-TOF",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "CE-TOF",
    "MARS_IBS_2020": "NMR + tgt LC-MS",
    "FRANZOSA_IBD_2019": "Untargeted LC-MS",
    "iHMP_IBDMDB_2019": "Untargeted LC-MS",
    "WANG_ESRD_2020": "Untargeted GC/LC-MS",
}

PLATFORM_COLOR = {
    "CE-TOF":              "#1b9e77",
    "NMR + tgt LC-MS":     "#d95f02",
    "Untargeted LC-MS":    "#7570b3",
    "Untargeted GC/LC-MS": "#e7298a",
}

CONTINENT_MARKER = {
    "Asia":     "o",
    "Europe":   "s",
    "Americas": "^",
}

# v11 unified canvas widths (millimetres → inches conversion)
MM = 1 / 25.4
PANEL_WIDTH_FULL = 180 * MM   # ~7.09"
PANEL_WIDTH_HALF = 88 * MM    # ~3.46"

def set_style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 0.8,
        "lines.markersize": 4,
        "patch.linewidth": 0.5,
    })


def save(fig, stem):
    """Save fig to <stem>.pdf and <stem>.png (600 dpi)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(stem) + ".pdf")
    fig.savefig(str(stem) + ".png", dpi=600)
    plt.close(fig)


def italic_species(name: str) -> str:
    """Return a matplotlib-italic-ready string for a 'Genus_species' label."""
    s = str(name).replace("_", " ").strip()
    # Handle multi-word names by underscoring spaces for mathtext
    spaced = s.replace(" ", r"\ ")
    return r"$\mathit{" + spaced + r"}$"


def panel_label(ax, label, x=-0.10, y=1.05, weight="bold", size=10):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=size, fontweight=weight, va="bottom", ha="left")
