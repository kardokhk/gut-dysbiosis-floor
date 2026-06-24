"""Fig 7 — 12-species cross-disease nucleus heatmap across 13 cohorts."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v10_common import (
    set_style, save, FIG_DIR, STAGE_V10, STAGE4,
    DISCOVERY_COHORTS, HELDOUT_COHORTS, COHORT_SHORT, COHORT_DISEASE,
    DISEASE_COLOR, italic_species,
)

EPS = 1e-6

# Best-effort guild flags for the 12 nucleus species — all of these are
# Lachnospiraceae / Ruminococcaceae fibre-fermenting SCFA producers.
GUILD_FLAGS = {
    "Faecalicatena_fissicatena":              {"SCFA": True,  "mucin": False, "bile": False},
    "Ruminococcaceae_bacterium_AM53_2BH":     {"SCFA": True,  "mucin": False, "bile": False},
    "Anthropogastromicrobium_aceti":          {"SCFA": True,  "mucin": False, "bile": False},
    "Lachnospira_hominis_ex_Liu_et_al_2021":  {"SCFA": True,  "mucin": True,  "bile": False},
    "Ruminococcus_lactaris":                  {"SCFA": True,  "mucin": False, "bile": False},
    "Fusicatenibacter_saccharivorans":        {"SCFA": True,  "mucin": False, "bile": False},
    "Faecalibacillus_intestinalis":           {"SCFA": True,  "mucin": False, "bile": False},
    "Blautia_massiliensis_ex_Durand_et_al_2017": {"SCFA": True, "mucin": False, "bile": True},
    "Blautia_faecis":                         {"SCFA": True,  "mucin": False, "bile": True},
    "Clostridium_sp_AF36_4":                  {"SCFA": True,  "mucin": False, "bile": False},
    "Agathobacter_rectalis":                  {"SCFA": True,  "mucin": False, "bile": False},  # ex-E. rectale
    "Blautia_wexlerae":                       {"SCFA": True,  "mucin": False, "bile": True},
}

DISCOVERY_CASE_GROUPS = {
    "YACHIDA_CRC_2019":           ("Healthy", {"HS", "MP", "Stage_0", "Stage_I_II", "Stage_III_IV"}),
    "ERAWIJANTARI_GASTRIC_CANCER_2020": ("Healthy", {"Gastrectomy"}),
    "FRANZOSA_IBD_2019":          ("Control", {"CD", "UC"}),
    "iHMP_IBDMDB_2019":           ("nonIBD", {"CD", "UC"}),
    "MARS_IBS_2020":              ("H", {"C", "D"}),
    "WANG_ESRD_2020":             ("Control", {"ESRD"}),
}


def discovery_log2fc(cohort, nucleus):
    """log2((mean rel-abund in case-strata + eps) / (mean in ctrl + eps))."""
    sp = pd.read_csv(STAGE4 / cohort / "final" / "species.tsv",
                     sep="\t", dtype={"Sample": str})
    sp = sp.set_index("Sample")
    sp.columns = [c.split("|s__")[-1] for c in sp.columns]
    meta = pd.read_csv(STAGE4 / cohort / "4d_ancom" / "inputs" / "metadata.tsv",
                       sep="\t", dtype={"sample_id": str})
    ctrl_label, case_labels = DISCOVERY_CASE_GROUPS[cohort]
    ctrl_ids = meta.loc[meta["Study.Group"] == ctrl_label, "sample_id"].tolist()
    case_ids = meta.loc[meta["Study.Group"].isin(case_labels), "sample_id"].tolist()
    ctrl_ids = [s for s in ctrl_ids if s in sp.index]
    case_ids = [s for s in case_ids if s in sp.index]
    out = {}
    for s in nucleus:
        if s not in sp.columns:
            out[s] = np.nan
            continue
        m_c = sp.loc[case_ids, s].astype(float).mean()
        m_n = sp.loc[ctrl_ids, s].astype(float).mean()
        out[s] = float(np.log2((m_c + EPS) / (m_n + EPS)))
    return out


def heldout_log2fc(cohort, nucleus):
    df = pd.read_csv(STAGE_V10 / "replication_per_species_per_cohort.tsv",
                     sep="\t")
    sub = df[(df["cohort"] == cohort) & df["species"].isin(nucleus)]
    out = {}
    for s in nucleus:
        row = sub[sub["species"] == s]
        if row.empty or pd.isna(row.iloc[0]["log2fc"]):
            out[s] = np.nan
        else:
            out[s] = float(row.iloc[0]["log2fc"])
    return out


def main():
    set_style()
    nucleus = pd.read_csv(STAGE_V10 / "nucleus_kspecies.tsv",
                          sep="\t")["species"].astype(str).tolist()

    all_cohorts = DISCOVERY_COHORTS + HELDOUT_COHORTS
    mat = pd.DataFrame(index=all_cohorts, columns=nucleus, dtype=float)
    for c in DISCOVERY_COHORTS:
        for sp, lfc in discovery_log2fc(c, nucleus).items():
            mat.loc[c, sp] = lfc
    for c in HELDOUT_COHORTS:
        for sp, lfc in heldout_log2fc(c, nucleus).items():
            mat.loc[c, sp] = lfc

    # cap
    mat_cap = mat.clip(-2, 2)

    fig = plt.figure(figsize=(13.5, 7.5))
    # left: row annotations (role + disease); main: heatmap; bottom: column guild
    gs = fig.add_gridspec(
        2, 3,
        width_ratios=[0.6, 10, 0.4],
        height_ratios=[10, 0.6],
        wspace=0.05, hspace=0.05,
    )
    ax_row = fig.add_subplot(gs[0, 0])
    ax_h = fig.add_subplot(gs[0, 1])
    ax_cbar = fig.add_subplot(gs[0, 2])
    ax_col = fig.add_subplot(gs[1, 1])

    cmap = plt.get_cmap("RdBu_r")
    im = ax_h.imshow(mat_cap.values, cmap=cmap, vmin=-2, vmax=2,
                     aspect="auto", interpolation="nearest")
    # dots for missing
    for i, c in enumerate(all_cohorts):
        for j, sp in enumerate(nucleus):
            if pd.isna(mat.loc[c, sp]):
                ax_h.plot(j, i, marker="o", markersize=4,
                          markerfacecolor="white", markeredgecolor="#666",
                          markeredgewidth=0.6)
            else:
                ax_h.text(j, i, f"{mat.loc[c, sp]:+.1f}",
                          ha="center", va="center", fontsize=6.5,
                          color="black" if abs(mat_cap.loc[c, sp]) < 1.2 else "white")

    ax_h.set_xticks(range(len(nucleus)))
    ax_h.set_xticklabels([italic_species(s) for s in nucleus],
                         rotation=35, ha="right", fontsize=8)
    ax_h.set_yticks(range(len(all_cohorts)))
    ax_h.set_yticklabels([COHORT_SHORT[c] for c in all_cohorts], fontsize=8.5)
    ax_h.set_title(
        "Fig 7 — Case-vs-control log2 fold-change for the 12-species "
        "nucleus across 13 cohorts",
        loc="left", fontweight="bold",
    )

    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.set_label("log2(mean case / mean ctrl), capped ±2", fontsize=8)

    # Row annotation: role + disease
    ax_row.set_xlim(0, 2)
    ax_row.set_ylim(len(all_cohorts) - 0.5, -0.5)
    for i, c in enumerate(all_cohorts):
        role = "discovery" if c in DISCOVERY_COHORTS else "held-out"
        rcol = "#444444" if role == "discovery" else "#bbbbbb"
        ax_row.add_patch(plt.Rectangle((0.0, i - 0.45), 0.9, 0.9, color=rcol))
        ax_row.add_patch(plt.Rectangle((1.0, i - 0.45), 0.9, 0.9,
                                       color=DISEASE_COLOR[COHORT_DISEASE[c]]))
    ax_row.set_xticks([0.45, 1.45])
    ax_row.set_xticklabels(["role", "disease"], rotation=90, fontsize=7)
    ax_row.set_yticks([])
    for s in ax_row.spines.values():
        s.set_visible(False)

    # Column annotation: guild
    guild_colors = {"SCFA": "#1b9e77", "mucin": "#d95f02", "bile": "#7570b3"}
    ax_col.set_xlim(-0.5, len(nucleus) - 0.5)
    ax_col.set_ylim(0, 3)
    for j, sp in enumerate(nucleus):
        flags = GUILD_FLAGS[sp]
        for k, name in enumerate(["SCFA", "mucin", "bile"]):
            if flags[name]:
                ax_col.add_patch(plt.Rectangle((j - 0.45, 2 - k), 0.9, 0.9,
                                               color=guild_colors[name]))
            else:
                ax_col.add_patch(plt.Rectangle((j - 0.45, 2 - k), 0.9, 0.9,
                                               color="#eee"))
    ax_col.set_yticks([2.5, 1.5, 0.5])
    ax_col.set_yticklabels(["SCFA", "mucin", "bile"], fontsize=7)
    ax_col.set_xticks([])
    for s in ax_col.spines.values():
        s.set_visible(False)

    # Legends
    role_handles = [
        Patch(facecolor="#444444", label="discovery"),
        Patch(facecolor="#bbbbbb", label="held-out"),
    ]
    disease_handles = [Patch(facecolor=col, label=d)
                       for d, col in DISEASE_COLOR.items()
                       if d in [COHORT_DISEASE[c] for c in all_cohorts]]
    guild_handles = [Patch(facecolor=guild_colors[k], label=k)
                     for k in ["SCFA", "mucin", "bile"]]
    fig.legend(handles=role_handles, title="role",
               loc="lower left", bbox_to_anchor=(0.02, 0.02),
               fontsize=7, ncol=2, frameon=False)
    fig.legend(handles=disease_handles, title="disease",
               loc="lower left", bbox_to_anchor=(0.18, 0.02),
               fontsize=7, ncol=6, frameon=False)
    fig.legend(handles=guild_handles, title="guild",
               loc="lower left", bbox_to_anchor=(0.65, 0.02),
               fontsize=7, ncol=3, frameon=False)

    save(fig, FIG_DIR / "fig7_nucleus_heatmap")
    print("Fig 7 written.")


if __name__ == "__main__":
    main()
