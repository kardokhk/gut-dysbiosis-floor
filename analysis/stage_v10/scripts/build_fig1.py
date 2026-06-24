"""Fig 1 — 13-cohort multi-platform overview (v10 reframe)."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v10_common import (
    set_style, save, FIG_DIR, STAGE4, STAGE_V10,
    DISCOVERY_COHORTS, HELDOUT_COHORTS, COHORT_SHORT, COHORT_DISEASE,
    DISEASE_COLOR, COHORT_METABO_PLATFORM, PLATFORM_COLOR, ROLE_COLOR,
)


def discovery_strata(cohort: str) -> dict[str, int]:
    """Return ordered dict of Study.Group -> n for a discovery cohort."""
    meta = pd.read_csv(
        STAGE4 / cohort / "4d_ancom" / "inputs" / "metadata.tsv",
        sep="\t", dtype={"sample_id": str},
    )
    return meta["Study.Group"].value_counts().to_dict()


# Group-to-disease colour assignments per cohort
def group_color(cohort: str, group: str) -> str:
    if cohort == "YACHIDA_CRC_2019":
        if group == "Healthy":
            return "#dddddd"
        return DISEASE_COLOR["CRC"]
    if cohort == "ERAWIJANTARI_GASTRIC_CANCER_2020":
        if group == "Healthy":
            return "#dddddd"
        return DISEASE_COLOR["Gastric"]
    if cohort == "FRANZOSA_IBD_2019":
        if group == "Control":
            return "#dddddd"
        return DISEASE_COLOR["IBD"]
    if cohort == "iHMP_IBDMDB_2019":
        if group == "nonIBD":
            return "#dddddd"
        return DISEASE_COLOR["IBD"]
    if cohort == "MARS_IBS_2020":
        if group == "H":
            return "#dddddd"
        return DISEASE_COLOR["IBS"]
    if cohort == "WANG_ESRD_2020":
        if group == "Control":
            return "#dddddd"
        return DISEASE_COLOR["ESRD"]
    return "#888888"


def heldout_ncase_nctrl(cohort: str) -> tuple[int, int]:
    df = pd.read_csv(STAGE_V10 / "heldout_nucleus_score_sensitivity.tsv", sep="\t")
    row = df[df["cohort"] == cohort].iloc[0]
    return int(row["n_case"]), int(row["n_ctrl"])


def main():
    set_style()

    # --- Sample counts ---
    discovery_rows = []
    for c in DISCOVERY_COHORTS:
        strata = discovery_strata(c)
        for g, n in strata.items():
            discovery_rows.append({
                "cohort": c, "role": "discovery",
                "group": g, "n": int(n), "color": group_color(c, g),
            })
    discovery_df = pd.DataFrame(discovery_rows)

    heldout_rows = []
    for c in HELDOUT_COHORTS:
        nc, nctrl = heldout_ncase_nctrl(c)
        dcol = DISEASE_COLOR[COHORT_DISEASE[c]]
        heldout_rows.append({"cohort": c, "role": "held-out",
                             "group": "control", "n": nctrl, "color": "#dddddd"})
        heldout_rows.append({"cohort": c, "role": "held-out",
                             "group": "case", "n": nc, "color": dcol})
    heldout_df = pd.DataFrame(heldout_rows)

    all_cohorts = DISCOVERY_COHORTS + HELDOUT_COHORTS
    n_total = len(all_cohorts)

    # --- Feature counts (Panel C) ---
    s4 = pd.read_csv(STAGE4 / "stage4_summary.tsv", sep="\t")
    s4 = s4.set_index("cohort")
    discovery_feats = {c: (int(s4.loc[c, "species_final"]),
                           int(s4.loc[c, "metabolites_final"]))
                       for c in DISCOVERY_COHORTS}

    # For held-out cohorts, the v10 pipeline keeps a fixed nucleus-projection
    # species panel; per-cohort retained species == n_nucleus_in_cohort.
    ns = pd.read_csv(STAGE_V10 / "heldout_nucleus_score_sensitivity.tsv", sep="\t")
    ns_map = dict(zip(ns["cohort"], ns["n_nucleus_in_cohort"]))
    heldout_feats = {c: (int(ns_map[c]), 0) for c in HELDOUT_COHORTS}

    # --- Figure ---
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 0.35, 2.2], hspace=0.35)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1], sharex=axA)
    axC = fig.add_subplot(gs[2], sharex=axA)

    # Panel A — stacked bars
    x = np.arange(n_total)
    bottoms = np.zeros(n_total)
    # build per-cohort ordered list of (group, n, color)
    cohort_stacks = []
    for c in all_cohorts:
        if c in DISCOVERY_COHORTS:
            rows = discovery_df[discovery_df["cohort"] == c]
        else:
            rows = heldout_df[heldout_df["cohort"] == c]
        # control first (light), then disease groups
        ctrl = rows[rows["color"] == "#dddddd"]
        dis = rows[rows["color"] != "#dddddd"]
        cohort_stacks.append(pd.concat([ctrl, dis], ignore_index=True))

    max_height = max(s["n"].sum() for s in cohort_stacks)
    for i, stack in enumerate(cohort_stacks):
        bot = 0
        for _, row in stack.iterrows():
            axA.bar(i, row["n"], bottom=bot, color=row["color"],
                    edgecolor="black", linewidth=0.4, width=0.7)
            # label inside bar if tall enough
            if row["n"] >= 30:
                axA.text(i, bot + row["n"] / 2, f"{row['group']}\n{int(row['n'])}",
                         ha="center", va="center", fontsize=6.5,
                         color="black" if row["color"] == "#dddddd" else "white")
            bot += row["n"]
        axA.text(i, bot + max_height * 0.015, str(int(bot)),
                 ha="center", va="bottom", fontsize=7, fontweight="bold")

    axA.set_xticks(x)
    axA.set_xticklabels([COHORT_SHORT[c] for c in all_cohorts],
                        rotation=35, ha="right")
    axA.set_ylabel("samples per cohort")
    axA.set_title("A  Sample composition across 13 cohorts "
                  "(6 discovery + 7 held-out projection)", loc="left", fontsize=11)
    axA.set_ylim(0, max_height * 1.12)

    # role strip (under panel A)
    for i, c in enumerate(all_cohorts):
        role = "discovery" if c in DISCOVERY_COHORTS else "held-out"
        axA.add_patch(plt.Rectangle((i - 0.35, -max_height * 0.06),
                                    0.7, max_height * 0.035,
                                    color=ROLE_COLOR[role], clip_on=False))
    axA.text(-0.7, -max_height * 0.045, "role",
             ha="right", va="center", fontsize=8)

    # legend for diseases
    handles = [Patch(facecolor=col, edgecolor="black", linewidth=0.4, label=d)
               for d, col in DISEASE_COLOR.items()]
    handles.append(Patch(facecolor="#dddddd", edgecolor="black",
                         linewidth=0.4, label="control"))
    handles.append(Patch(facecolor=ROLE_COLOR["discovery"], label="discovery"))
    handles.append(Patch(facecolor=ROLE_COLOR["held-out"], label="held-out"))
    axA.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.005, 1.0),
               fontsize=7, frameon=False, ncol=1)

    # Panel B — metabolomics platform colour band (discovery only)
    axB.set_ylim(0, 1)
    for i, c in enumerate(all_cohorts):
        if c in DISCOVERY_COHORTS:
            plat = COHORT_METABO_PLATFORM[c]
            axB.add_patch(plt.Rectangle((i - 0.35, 0.1), 0.7, 0.8,
                                        color=PLATFORM_COLOR[plat],
                                        edgecolor="black", linewidth=0.4))
            axB.text(i, 0.5, plat, ha="center", va="center",
                     fontsize=6.5, color="white", fontweight="bold")
        else:
            axB.text(i, 0.5, "no paired\nmetabolomics", ha="center", va="center",
                     fontsize=6.5, color="#666", style="italic")
    axB.set_yticks([])
    axB.set_xticks([])
    axB.set_title("B  Metabolomics platform per discovery cohort",
                  loc="left", fontsize=11)
    for spine in axB.spines.values():
        spine.set_visible(False)
    plat_handles = [Patch(facecolor=col, label=lab)
                    for lab, col in PLATFORM_COLOR.items()]
    axB.legend(handles=plat_handles, loc="upper left",
               bbox_to_anchor=(1.005, 1.5), fontsize=7, frameon=False)

    # Panel C — species + metabolite feature counts
    species_counts = [discovery_feats[c][0] if c in DISCOVERY_COHORTS
                      else heldout_feats[c][0] for c in all_cohorts]
    metab_counts = [discovery_feats[c][1] if c in DISCOVERY_COHORTS
                    else 0 for c in all_cohorts]

    w = 0.4
    axC.bar(x - w/2, species_counts, width=w, color="#2c7fb8",
            edgecolor="black", linewidth=0.4, label="retained species")
    axC.bar(x + w/2, metab_counts, width=w, color="#d95f0e",
            edgecolor="black", linewidth=0.4, label="retained metabolites")
    for xi, sv, mv in zip(x, species_counts, metab_counts):
        axC.text(xi - w/2, sv + max(species_counts) * 0.02, str(sv),
                 ha="center", va="bottom", fontsize=6.5)
        if mv > 0:
            axC.text(xi + w/2, mv + max(species_counts) * 0.02, str(mv),
                     ha="center", va="bottom", fontsize=6.5)
    axC.set_xticks(x)
    axC.set_xticklabels([COHORT_SHORT[c] for c in all_cohorts],
                        rotation=35, ha="right")
    axC.set_ylabel("# features after Stage 4 filtering")
    axC.set_title("C  Retained species and metabolite feature counts per cohort",
                  loc="left", fontsize=11)
    axC.legend(loc="upper right", fontsize=8)
    axC.set_ylim(0, max(species_counts + metab_counts) * 1.15)

    # held-out cohorts use a fixed 12-species nucleus projection
    axC.text(len(DISCOVERY_COHORTS) - 0.5, max(species_counts + metab_counts) * 1.05,
             "← Stage 4 retained features          held-out: 12-species nucleus projection →",
             ha="center", fontsize=7, color="#555", style="italic")

    fig.suptitle(
        "Fig 1 — 13-cohort multi-platform overview",
        fontsize=12, fontweight="bold", x=0.06, ha="left",
    )
    save(fig, FIG_DIR / "fig1_cohort_overview")
    print("Fig 1 written.")


if __name__ == "__main__":
    main()
