"""Fig 4 — Per-sample 12-species nucleus CLR-mean score across 7 held-out cohorts.

The v10 PRIMARY (per REFRAME_PLAN §G) is the sensitivity track, computed on
per-cohort raw rel abundance as the per-sample mean of log10(rel abund + 1e-6)
across the 12-species nucleus. We re-run the per-sample score here from the
same raw MetaPhlAn 4 tables used by build_nucleus_and_score.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v10_common import set_style, save, FIG_DIR, STAGE_V10, COHORT_SHORT, COHORT_DISEASE

ROOT = Path("/home/kardokhk/work/Omics/analysis")
sys.path.insert(0, str(ROOT / "analysis/stage_external_validation"))
from _validate_lib import load_abund  # noqa: E402

# Mirror cohort config from build_nucleus_and_score.py
COHORTS = {
    "hirayama_pd": dict(
        abund=str(ROOT / "metagenomics/processed/HIRAYAMA_PD_2024/metaphlan4/merged_abundance.tsv"),
        meta_kind="hirayama"),
    "zeller_crc": dict(
        abund=str(ROOT / "metagenomics/processed/ZELLER_CRC_2014/metaphlan4/merged_abundance.tsv"),
        meta=str(ROOT / "metagenomics/raw_metagenomics/metadata/ZELLER_CRC_2014/ZELLER_CRC_2014_metadata.tsv"),
        case_col="Study.Group", case_val="CRC", ctrl_val="Control"),
    "wallen_pd": dict(
        abund=str(ROOT / "metagenomics/processed/WALLEN_PD_2022/metaphlan4/merged_abundance.tsv"),
        meta=str(ROOT / "metagenomics/raw_metagenomics/metadata/WALLEN_PD_2022/WALLEN_PD_2022_metadata.tsv"),
        case_col="Study.Group", case_val="PD", ctrl_val="Control"),
    "karlsson_t2d": dict(
        abund=str(ROOT / "metagenomics/processed/KARLSSON_T2D_2013/metaphlan4/merged_abundance.tsv"),
        meta=str(ROOT / "metagenomics/raw_metagenomics/metadata/KARLSSON_T2D_2013/KARLSSON_T2D_2013_metadata.tsv"),
        case_col="Study.Group", case_val="T2D", ctrl_val="Control"),
    "heq_cd": dict(
        abund=str(ROOT / "metagenomics/processed/HEQ_CD_2017/metaphlan4/merged_abundance.tsv"),
        meta=str(ROOT / "metagenomics/raw_metagenomics/metadata/HEQ_CD_2017/metadata.tsv"),
        case_col="Study_Group", case_val="CD", ctrl_val="Control"),
    "imsms_ms": dict(
        abund=str(ROOT / "metagenomics/processed/IMSMS_MS_2022/metaphlan4/merged_abundance.tsv"),
        meta=str(ROOT / "metagenomics/raw_metagenomics/metadata/IMSMS_MS_2022/metadata.tsv"),
        case_col="Study_Group", case_val="MS", ctrl_val="Control"),
    "zhuf_scz": dict(
        abund=str(ROOT / "metagenomics/processed/ZHUF_SCZ_2020/metaphlan4/merged_abundance.tsv"),
        meta=str(ROOT / "metagenomics/raw_metagenomics/metadata/ZHUF_SCZ_2020/metadata.tsv"),
        case_col="Study_Group", case_val="SCZ", ctrl_val="Control"),
}


def load_case_ctrl(cohort, info):
    if info.get("meta_kind") == "hirayama":
        md = pd.read_csv(ROOT / "metagenomics/raw_metagenomics/metadata/DRA016410_full.tsv",
                         sep="\t", dtype=str)
        md["g"] = md["sample_title"].map(
            lambda t: "PD" if str(t).startswith("I-")
            else ("Control" if str(t).startswith("N-") else "Other"))
        case = md.loc[md["g"] == "PD", "run_accession"].astype(str).tolist()
        ctrl = md.loc[md["g"] == "Control", "run_accession"].astype(str).tolist()
        return case, ctrl
    md = pd.read_csv(info["meta"], sep="\t", dtype=str)
    case = md.loc[md[info["case_col"]] == info["case_val"], "run_accession"].astype(str).tolist()
    ctrl = md.loc[md[info["case_col"]] == info["ctrl_val"], "run_accession"].astype(str).tolist()
    return case, ctrl


def per_sample_sensitivity_score(short, info, nucleus):
    sp, _ = load_abund(info["abund"])
    sp.columns = sp.columns.astype(str)
    case_ids, ctrl_ids = load_case_ctrl(short, info)
    case_ids = [s for s in case_ids if s in sp.columns]
    ctrl_ids = [s for s in ctrl_ids if s in sp.columns]
    nuc_in = [s for s in nucleus if s in sp.index]
    if not nuc_in or len(case_ids) < 2 or len(ctrl_ids) < 2:
        return None
    sub = sp.loc[nuc_in, case_ids + ctrl_ids].values.astype(float)
    Xt = np.log10(sub + 1e-6)
    score = Xt.mean(axis=0)
    df = pd.DataFrame({
        "sample": case_ids + ctrl_ids,
        "group": ["case"] * len(case_ids) + ["control"] * len(ctrl_ids),
        "score": score,
    })
    return df, len(nuc_in)


def main():
    set_style()

    nucleus = pd.read_csv(STAGE_V10 / "nucleus_kspecies.tsv",
                          sep="\t")["species"].astype(str).tolist()
    summary = pd.read_csv(STAGE_V10 / "heldout_nucleus_score_sensitivity.tsv",
                          sep="\t").set_index("cohort")
    classifier = pd.read_csv(STAGE_V10 / "heldout_classifier.tsv",
                             sep="\t").set_index("cohort")
    with open(STAGE_V10 / "heldout_pooled_effect_sensitivity.json") as fh:
        pooled = json.load(fh)

    # Order: Hirayama first (case>ctrl), then by Hedges g ascending (most negative first)
    order = ["hirayama_pd"] + (
        summary.drop("hirayama_pd")
               .sort_values("hedges_g", ascending=True).index.tolist()
    )

    # Compute per-sample scores
    per_sample = {}
    for short in order:
        df, n_nuc = per_sample_sensitivity_score(short, COHORTS[short], nucleus)
        per_sample[short] = df
        print(f"  {short}: n_nuc={n_nuc}, n_samples={len(df)}", flush=True)

    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.3, 1.0], wspace=0.25)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])

    # ---- Panel A: violin/strip per cohort ----
    rng = np.random.default_rng(0)
    x_positions = []
    x_labels = []
    for i, short in enumerate(order):
        df = per_sample[short]
        s_case = df.loc[df["group"] == "case", "score"].values
        s_ctrl = df.loc[df["group"] == "control", "score"].values
        # violins
        for j, (vals, color) in enumerate(zip([s_ctrl, s_case],
                                              ["#cccccc", "#d6604d"])):
            xc = i * 2.5 + j * 0.85
            parts = axA.violinplot([vals], positions=[xc], widths=0.7,
                                   showmeans=False, showextrema=False)
            for pc in parts["bodies"]:
                pc.set_facecolor(color)
                pc.set_edgecolor("black")
                pc.set_linewidth(0.4)
                pc.set_alpha(0.7)
            # jittered strip
            jx = xc + (rng.uniform(-0.15, 0.15, size=len(vals)))
            axA.scatter(jx, vals, s=6, color=color,
                        edgecolor="black", linewidth=0.2, alpha=0.85)
            # median line
            axA.hlines(np.median(vals), xc - 0.3, xc + 0.3,
                       color="black", linewidth=1.0)
        x_positions.append(i * 2.5 + 0.425)
        # MW p + AUROC annotation
        row = summary.loc[short]
        auroc = classifier.loc[short, "AUROC_sensitivity_unadjusted"]
        annot = (f"MW p = {row['mw_p_two_sided']:.2g}\n"
                 f"g = {row['hedges_g']:+.2f}\n"
                 f"AUROC = {auroc:.2f}")
        ymax = max(per_sample[short]["score"].max() for short in order)
        ymin = min(per_sample[short]["score"].min() for short in order)
        axA.text(i * 2.5 + 0.425, ymax + (ymax - ymin) * 0.04,
                 annot, ha="center", va="bottom", fontsize=7)
        x_labels.append(
            f"{COHORT_SHORT[short]}\n({COHORT_DISEASE[short]}; "
            f"n_case={int(row['n_case'])}, n_ctrl={int(row['n_ctrl'])})"
        )

    axA.set_xticks(x_positions)
    axA.set_xticklabels(x_labels, fontsize=7.5)
    axA.set_ylabel("per-sample CLR-mean nucleus score\n"
                   "(mean log10(rel abund + 1e-6) over 12 species)")
    axA.set_title(
        "A  Per-sample 12-species nucleus score across 7 held-out cohorts",
        loc="left", fontweight="bold",
    )
    # legend
    axA.scatter([], [], color="#cccccc", edgecolor="black", label="control")
    axA.scatter([], [], color="#d6604d", edgecolor="black", label="case")
    axA.legend(loc="lower right", fontsize=8)

    # Annotate the Hirayama direction caveat honestly
    axA.text(
        x_positions[0], axA.get_ylim()[0] - (axA.get_ylim()[1] - axA.get_ylim()[0]) * 0.06,
        "PD > Control direction\n(opposite to other cohorts)",
        ha="center", va="top", fontsize=7, color="#a83232",
        style="italic", fontweight="bold",
    )

    # ---- Panel B: forest of per-cohort Hedges g + DL diamond ----
    y = np.arange(len(order))[::-1]
    gvals = summary.loc[order, "hedges_g"].values
    lo = summary.loc[order, "hedges_g_ci_lo"].values
    hi = summary.loc[order, "hedges_g_ci_hi"].values
    axB.errorbar(gvals, y, xerr=[gvals - lo, hi - gvals],
                 fmt="s", color="#2166ac", ecolor="#2166ac",
                 markersize=7, capsize=2, linewidth=1.0,
                 markeredgecolor="black", markeredgewidth=0.4)
    for yi, g, l, h in zip(y, gvals, lo, hi):
        axB.text(h + 0.07, yi, f"{g:+.2f} [{l:+.2f}, {h:+.2f}]",
                 va="center", fontsize=7)
    axB.axvline(0, color="#888", linestyle=":", linewidth=0.7)

    # DL pooled diamond
    pg = pooled["pooled_g"]
    plo = pooled["ci_lo"]
    phi = pooled["ci_hi"]
    y_diamond = -1.2
    axB.fill(
        [plo, pg, phi, pg],
        [y_diamond, y_diamond + 0.35, y_diamond, y_diamond - 0.35],
        color="#b2182b", edgecolor="black", linewidth=0.6,
    )
    axB.text(phi + 0.07, y_diamond,
             f"DL pooled g = {pg:+.3f} [{plo:+.2f}, {phi:+.2f}], "
             f"p = {pooled['p']:.3f}, I² = {pooled['I2']:.1f}%, k = {pooled['k']}",
             va="center", fontsize=8, fontweight="bold")

    axB.set_yticks(list(y) + [y_diamond])
    axB.set_yticklabels([COHORT_SHORT[s] for s in order] + ["DL pooled"],
                        fontsize=8)
    axB.set_xlabel("Hedges g (case − control), 95% CI")
    axB.set_title("B  Per-cohort effect sizes and DL random-effects pool",
                  loc="left", fontweight="bold")
    axB.set_ylim(y_diamond - 0.8, max(y) + 0.7)
    axB.set_xlim(min(lo.min(), plo) - 0.3, max(hi.max(), phi) + 1.6)

    fig.suptitle("Fig 4 — Held-out projection of the 12-species nucleus",
                 x=0.06, ha="left", fontsize=12, fontweight="bold")
    save(fig, FIG_DIR / "fig4_heldout_nucleus_score")
    print("Fig 4 written.")


if __name__ == "__main__":
    main()
