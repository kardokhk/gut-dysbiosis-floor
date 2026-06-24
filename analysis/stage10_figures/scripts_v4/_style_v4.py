"""Shared style + IO helpers for Stage 10 v4 figures.

Unified visual language for the manuscript v4 figure set. All v4 scripts
import from this module so palettes, fonts, and save paths stay consistent.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# -- paths --
ROOT = Path("/home/kardokhk/work/Omics/analysis")
ANALYSIS = ROOT / "analysis"
STAGE10 = ANALYSIS / "stage10_figures"
MAIN = STAGE10 / "main_v4"
SUPP = STAGE10 / "supplementary_v4"
LOGS = STAGE10 / "logs_v4"

STAGE4 = ANALYSIS / "stage4_features"
STAGE6 = ANALYSIS / "stage6_networks"
STAGE7 = ANALYSIS / "stage7_keystones"
STAGE8 = ANALYSIS / "stage8_meta"
STAGE9 = ANALYSIS / "stage9_mechanism"
STAGE9_DIABLO = ANALYSIS / "stage9_diablo"
STAGE_EXT = ANALYSIS / "stage_external_validation"

# -- cohorts --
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

# -- Unified Option-2 display labels: "Author et al. (Year)" --
# Per PI directive (2026-05-18), all human-rendered cohort labels (figure
# axes, legends, annotations, manuscript prose) use this convention.
# "et al." rendered in italics via mathtext for matplotlib output; the
# year stays plain in parentheses. On-disk study IDs are UNCHANGED.
# The Hirayama PD validation cohort displays its publication year (2021),
# not the internal processing-date flag (HIRAYAMA_PD_2024).
_ETAL = r"$\it{et\ al.}$"
DISPLAY_LABEL = {
    # canonical on-disk IDs
    "YACHIDA_CRC_2019":                  f"Yachida {_ETAL} (2019)",
    "ERAWIJANTARI_GASTRIC_CANCER_2020":  f"Erawijantari {_ETAL} (2020)",
    "ERAWIJANTARI_GASTRIC_2019":         f"Erawijantari {_ETAL} (2020)",
    "FRANZOSA_IBD_2019":                 f"Franzosa {_ETAL} (2019)",
    "iHMP_IBDMDB_2019":                  f"Lloyd-Price {_ETAL} (2019)",
    "IHMP_IBDMDB_2019":                  f"Lloyd-Price {_ETAL} (2019)",
    "iHMP_IBD":                          f"Lloyd-Price {_ETAL} (2019)",
    "MARS_IBS_2020":                     f"Mars {_ETAL} (2020)",
    "WANG_ESRD_2020":                    f"Wang {_ETAL} (2020)",
    "HIRAYAMA_PD_2024":                  f"Hirayama {_ETAL} (2021)",
    # bare-author forms
    "YACHIDA":         f"Yachida {_ETAL} (2019)",
    "YACHIDA_CRC":     f"Yachida {_ETAL} (2019)",
    "ERAWIJANTARI":    f"Erawijantari {_ETAL} (2020)",
    "ERAWIJANTARI_GASTRIC": f"Erawijantari {_ETAL} (2020)",
    "FRANZOSA":        f"Franzosa {_ETAL} (2019)",
    "FRANZOSA_IBD":    f"Franzosa {_ETAL} (2019)",
    "iHMP":            f"Lloyd-Price {_ETAL} (2019)",
    "IHMP":            f"Lloyd-Price {_ETAL} (2019)",
    "iHMP-IBD":        f"Lloyd-Price {_ETAL} (2019)",
    "MARS":            f"Mars {_ETAL} (2020)",
    "MARS_IBS":        f"Mars {_ETAL} (2020)",
    "WANG":            f"Wang {_ETAL} (2020)",
    "WANG_ESRD":       f"Wang {_ETAL} (2020)",
    "HIRAYAMA":        f"Hirayama {_ETAL} (2021)",
    "HIRAYAMA_PD":     f"Hirayama {_ETAL} (2021)",
    # short forms the older code used
    "Yachida CRC":         f"Yachida {_ETAL} (2019)",
    "Yachida-CRC":         f"Yachida {_ETAL} (2019)",
    "Erawijantari Gastric": f"Erawijantari {_ETAL} (2020)",
    "Erawijantari gastric": f"Erawijantari {_ETAL} (2020)",
    "Franzosa IBD":        f"Franzosa {_ETAL} (2019)",
    "iHMP IBDMDB":         f"Lloyd-Price {_ETAL} (2019)",
    "MARS IBS":            f"Mars {_ETAL} (2020)",
    "Wang ESRD":           f"Wang {_ETAL} (2020)",
    "Hirayama PD":         f"Hirayama {_ETAL} (2021)",
    # CamelCase forms
    "Yachida2019":        f"Yachida {_ETAL} (2019)",
    "Erawijantari2020":   f"Erawijantari {_ETAL} (2020)",
    "Franzosa2019":       f"Franzosa {_ETAL} (2019)",
    "LloydPrice2019":     f"Lloyd-Price {_ETAL} (2019)",
    "Lloyd-Price2019":    f"Lloyd-Price {_ETAL} (2019)",
    "Mars2020":           f"Mars {_ETAL} (2020)",
    "Wang2020":           f"Wang {_ETAL} (2020)",
    "Hirayama2021":       f"Hirayama {_ETAL} (2021)",
}

# Two-line variants (newline between author and year-paren) for axis tick
# labels where horizontal space is tight.
DISPLAY_LABEL_2LINE = {
    k: v.replace(") ", ")\n").replace(_ETAL + " (", _ETAL + "\n(")
    for k, v in DISPLAY_LABEL.items()
}


def cohort_label(old_id: str, two_line: bool = False) -> str:
    """Return the unified "Author *et al.* (Year)" display label.

    Maps any of the historical cohort identifier forms (on-disk study ID,
    bare author, short form, CamelCase) to the locked Option-2 string with
    "et al." rendered in matplotlib mathtext italics. Unknown IDs are
    returned unchanged so the caller still sees something rather than
    crashing.

    Parameters
    ----------
    old_id : str
        Any historical cohort identifier (e.g. ``"YACHIDA_CRC_2019"``,
        ``"Yachida CRC"``, ``"Yachida2019"``).
    two_line : bool, default False
        If True, return a wrapped two-line variant suitable for narrow
        axis tick labels (``"Yachida $\\it{et\\ al.}$\n(2019)"``).
    """
    table = DISPLAY_LABEL_2LINE if two_line else DISPLAY_LABEL
    if old_id in table:
        return table[old_id]
    # case-insensitive fallback
    for k, v in table.items():
        if k.lower() == str(old_id).lower():
            return v
    return str(old_id)

COHORT_DISEASE = {
    "YACHIDA_CRC_2019": "CRC",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "GASTRIC",
    "FRANZOSA_IBD_2019": "CD",  # mixed CD/UC arms; treat as CD-leading
    "iHMP_IBDMDB_2019": "CD",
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

# -- modern palette (MetBrewer "Archambault"-inspired, muted Nature-style) --
DISEASE_COLOR = {
    "CRC":      "#AB3329",   # brick rust
    "GASTRIC":  "#E78429",   # burnt amber
    "CD":       "#381A61",   # deep violet
    "IBD-CD":   "#381A61",
    "UC":       "#7C4B73",   # dusty mauve
    "IBD-UC":   "#7C4B73",
    "IBS":      "#88A0DC",   # soft periwinkle
    "ESRD":     "#3D5941",   # forest green
    "PD":       "#6E6E6E",   # neutral gray (validation cohort)
}

COHORT_COLOR = {
    "YACHIDA_CRC_2019":               DISEASE_COLOR["CRC"],
    "ERAWIJANTARI_GASTRIC_CANCER_2020": DISEASE_COLOR["GASTRIC"],
    "FRANZOSA_IBD_2019":              DISEASE_COLOR["CD"],
    "iHMP_IBDMDB_2019":               DISEASE_COLOR["UC"],
    "MARS_IBS_2020":                  DISEASE_COLOR["IBS"],
    "WANG_ESRD_2020":                 DISEASE_COLOR["ESRD"],
    "HIRAYAMA_PD_2024":               DISEASE_COLOR["PD"],
}

# -- depleted vs enriched (Fig 3, 4, 6) --
DEPLETED_COLOR = "#1F6F8B"  # deep blue-teal
ENRICHED_COLOR = "#E25822"  # warm orange-red
NEUTRAL_GRAY   = "#B0B0B0"

# -- view colours (microbe vs metabolite) --
VIEW_COLOR = {
    "microbe":    "#1F6F8B",
    "metabolite": "#E25822",
    "T":          "#1F6F8B",
    "M":          "#E25822",
}

# -- track markers/colors (network inference tracks) --
TRACK_COLOR = {
    "spearman":         "#333333",
    "partial_spearman": "#C45AB1",
    "spearman_sgb":     "#5DA5DA",
    "sgb":              "#5DA5DA",
}
TRACK_MARKER = {
    "spearman":         "o",
    "partial_spearman": "s",
    "spearman_sgb":     "^",
    "sgb":              "^",
}


def set_style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 500,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })


def panel_label(ax, label, x=-0.10, y=1.04, fontsize=14):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=fontsize, fontweight="bold", va="bottom", ha="left")


def italic(name: str) -> str:
    """Render a species/genus name in italic mathtext (escapes spaces)."""
    safe = name.replace(" ", r"\ ").replace("_", r"\_")
    return rf"$\it{{{safe}}}$"


def save(fig, out_stem):
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_stem) + ".pdf")
    fig.savefig(str(out_stem) + ".png", dpi=500)
    plt.close(fig)


def read_tsv(path, **kw):
    kw.setdefault("sep", "\t")
    kw.setdefault("dtype", {"sample_id": str, "Sample": str, "subject": str})
    return pd.read_csv(path, **kw)
