"""Main Fig 3 (v11 HERO) — Held-out 12-species pan-disease nucleus projection.

Three vertically-stacked panels on a 180 mm full-width canvas:

  A  Random-effects (DerSimonian-Laird) forest plot of per-cohort Hedges g
     for the 12-species nucleus CLR-mean score (case - control), ordered
     by descending effect magnitude, with the pooled diamond beneath.
  B  Per-sample case vs control score distributions for each cohort
     (1 x 7 mini-violin grid, same cohort order).
  C  Per-cohort L2 logistic classifier AUROCs (bar chart, same order)
     with the cross-cohort mean reference line.

Numerical truth flows from:
  * analysis/stage_v10/heldout_nucleus_score_sensitivity.tsv  (g, CI, MW p)
  * analysis/stage_v10/heldout_pooled_effect_sensitivity.json (DL pooled g, CI, p, I^2)
  * analysis/stage_v10/heldout_classifier.tsv                 (per-cohort AUROC)

Per-sample CLR-mean scores in Panel B are recomputed from raw MetaPhlAn 4
abundances exactly as in stage_v10/scripts/build_fig4.py (mean over the
12-species nucleus of log10(rel_abund + 1e-6)).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v11_common import (  # noqa: E402
    set_style,
    save,
    panel_label,
    italic_species,
    HELDOUT_COHORTS,
    COHORT_DISEASE,
    DISEASE_COLOR,
    COHORT_SHORT,
    PANEL_WIDTH_FULL,
    MAIN_DIR,
    STAGE_V10,
)

ROOT = Path("/home/kardokhk/work/Omics/analysis")
sys.path.insert(0, str(ROOT / "analysis/stage_external_validation"))
from _validate_lib import load_abund  # noqa: E402

# ----------------------------------------------------------------------
# Cohort configuration (mirrors stage_v10/scripts/build_fig4.py)
# ----------------------------------------------------------------------
COHORTS_CFG = {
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
    """Return (case_ids, ctrl_ids) for one held-out cohort."""
    if info.get("meta_kind") == "hirayama":
        md = pd.read_csv(
            ROOT / "metagenomics/raw_metagenomics/metadata/DRA016410_full.tsv",
            sep="\t", dtype=str,
        )
        md["g"] = md["sample_title"].map(
            lambda t: "PD" if str(t).startswith("I-")
            else ("Control" if str(t).startswith("N-") else "Other"))
        case = md.loc[md["g"] == "PD", "run_accession"].astype(str).tolist()
        ctrl = md.loc[md["g"] == "Control", "run_accession"].astype(str).tolist()
        return case, ctrl
    md = pd.read_csv(info["meta"], sep="\t", dtype=str)
    case = md.loc[md[info["case_col"]] == info["case_val"],
                  "run_accession"].astype(str).tolist()
    ctrl = md.loc[md[info["case_col"]] == info["ctrl_val"],
                  "run_accession"].astype(str).tolist()
    return case, ctrl


def per_sample_score(cohort, info, nucleus):
    """Recompute per-sample 12-species CLR-mean score from raw MetaPhlAn 4.

    Score = mean over the nucleus of log10(rel_abund + 1e-6).
    Matches build_fig4.per_sample_sensitivity_score exactly.
    """
    sp, _ = load_abund(info["abund"])
    sp.columns = sp.columns.astype(str)
    case_ids, ctrl_ids = load_case_ctrl(cohort, info)
    case_ids = [s for s in case_ids if s in sp.columns]
    ctrl_ids = [s for s in ctrl_ids if s in sp.columns]
    nuc_in = [s for s in nucleus if s in sp.index]
    if not nuc_in or len(case_ids) < 2 or len(ctrl_ids) < 2:
        return None, 0
    sub = sp.loc[nuc_in, case_ids + ctrl_ids].values.astype(float)
    Xt = np.log10(sub + 1e-6)
    score = Xt.mean(axis=0)
    df = pd.DataFrame({
        "sample": case_ids + ctrl_ids,
        "group": ["case"] * len(case_ids) + ["control"] * len(ctrl_ids),
        "score": score,
    })
    return df, len(nuc_in)


# ----------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------
def fmt_p(p):
    """Format a p-value for prose annotation."""
    if p is None or not np.isfinite(p):
        return "n.s."
    if p >= 0.01:
        return f"p = {p:.2f}"
    if p >= 1e-3:
        return f"p = {p:.3f}"
    # scientific notation with unicode superscript
    exp = int(np.floor(np.log10(p)))
    mant = p / (10 ** exp)
    sup = str(exp).translate(str.maketrans("-0123456789",
                                           "⁻⁰¹²³"
                                           "⁴⁵⁶⁷⁸⁹"))
    return f"p = {mant:.1f} × 10{sup}"


# ----------------------------------------------------------------------
# Main builder
# ----------------------------------------------------------------------
def main():
    set_style()

    # ---- Load numerical spine ----
    summary = pd.read_csv(
        STAGE_V10 / "heldout_nucleus_score_sensitivity.tsv", sep="\t"
    ).set_index("cohort")
    classifier = pd.read_csv(
        STAGE_V10 / "heldout_classifier.tsv", sep="\t"
    ).set_index("cohort")
    with open(STAGE_V10 / "heldout_pooled_effect_sensitivity.json") as fh:
        pooled = json.load(fh)
    nucleus = pd.read_csv(
        STAGE_V10 / "nucleus_kspecies.tsv", sep="\t"
    )["species"].astype(str).tolist()

    # ---- Cohort order: by descending effect magnitude on the case-depletion axis ----
    # Most negative g at the TOP (HEQ pCD); HIRAYAMA PD (positive g) at the BOTTOM.
    order = (
        summary.sort_values("hedges_g", ascending=True)
               .index.tolist()
    )

    # ---- Per-sample scores for Panel B ----
    per_sample = {}
    for short in order:
        df, n_nuc = per_sample_score(short, COHORTS_CFG[short], nucleus)
        per_sample[short] = df
        print(f"  {short}: n_nuc_in_cohort={n_nuc}, "
              f"n_samples={0 if df is None else len(df)}",
              flush=True)

    # ============================================================
    # Figure layout — 2 panels:
    #   Panel a (violins): per-cohort case-vs-control distributions
    #   Panel b (heatmap): 12 nucleus species x 7 cohorts log2FC
    # The DL-pooled forest that previously sat at the top is now Supp Fig S8.
    # ============================================================
    fig = plt.figure(figsize=(PANEL_WIDTH_FULL, 175 / 25.4))
    gs = fig.add_gridspec(
        nrows=2, ncols=1,
        height_ratios=[0.30, 0.65],
        hspace=0.32,
        left=0.18, right=0.96, top=0.97, bottom=0.06,
    )

    gsB = gs[0].subgridspec(nrows=1, ncols=7, wspace=0.18)
    axBs = [fig.add_subplot(gsB[0, j]) for j in range(7)]
    axC = fig.add_subplot(gs[1])

    # NOTE: variables `axA`, `n`, `y_positions`, gvals/se/lo/hi/pvals are
    # computed below but the Panel A (forest) drawing is skipped — they
    # remain for compatibility with the original code structure.
    n = len(order)
    y_positions = np.arange(n)[::-1].astype(float)
    # (Panel A — DL forest — has been moved to Supp Fig S8 per author request.)

    # ============================================================
    # Panel B — Per-sample score distributions (1 x 7 mini-grid)
    # ============================================================
    # Establish a common y-range so the eye can compare cohort offsets.
    all_scores = []
    for s in order:
        df = per_sample[s]
        if df is not None:
            all_scores.append(df["score"].values)
    if all_scores:
        cat = np.concatenate(all_scores)
        ymin_B, ymax_B = np.nanmin(cat), np.nanmax(cat)
        pad = (ymax_B - ymin_B) * 0.08
        ymin_B -= pad
        ymax_B += pad * 2.2  # extra room above for the per-panel p annotation
    else:
        ymin_B, ymax_B = -6, 0

    for j, short in enumerate(order):
        axb = axBs[j]
        df = per_sample[short]
        disease = COHORT_DISEASE[short]
        case_color = DISEASE_COLOR[disease]
        ctrl_color = "#BFBFBF"

        if df is None or df.empty:
            axb.text(0.5, 0.5, "no data", transform=axb.transAxes,
                     ha="center", va="center", fontsize=7, color="#888")
        else:
            s_case = df.loc[df["group"] == "case", "score"].values
            s_ctrl = df.loc[df["group"] == "control", "score"].values

            for k, (vals, color, label_x) in enumerate([
                (s_case, case_color, 0),
                (s_ctrl, ctrl_color, 1),
            ]):
                if len(vals) < 2:
                    continue
                parts = axb.violinplot(
                    [vals], positions=[label_x], widths=0.78,
                    showmeans=False, showmedians=False, showextrema=False,
                )
                for pc in parts["bodies"]:
                    pc.set_facecolor(color)
                    pc.set_edgecolor("black")
                    pc.set_linewidth(0.35)
                    pc.set_alpha(0.78)
                # box overlay (IQR + median)
                q1, med, q3 = np.percentile(vals, [25, 50, 75])
                axb.add_patch(Rectangle(
                    (label_x - 0.075, q1), 0.15, q3 - q1,
                    facecolor="white", edgecolor="black", linewidth=0.5,
                    zorder=4,
                ))
                axb.hlines(med, label_x - 0.075, label_x + 0.075,
                           color="black", linewidth=0.9, zorder=5)
                # 5/95 whiskers
                lo_w, hi_w = np.percentile(vals, [5, 95])
                axb.vlines(label_x, lo_w, hi_w,
                           color="black", linewidth=0.45, zorder=3)

        axb.set_xlim(-0.65, 1.65)
        axb.set_ylim(ymin_B, ymax_B)
        axb.set_xticks([0, 1])
        axb.set_xticklabels(["case", "ctrl"], fontsize=6.5)
        axb.tick_params(axis="x", length=0, pad=2)
        if j == 0:
            axb.set_ylabel("12-species CLR-mean score", fontsize=7.5)
        else:
            axb.set_yticklabels([])
            axb.tick_params(axis="y", length=0)
            axb.spines["left"].set_visible(False)

        # Per-panel header text (NOT set_title): compact cohort + MW p
        p = summary.loc[short, "mw_p_two_sided"]
        axb.text(0.5, 1.04, COHORT_SHORT[short],
                 transform=axb.transAxes, ha="center", va="bottom",
                 fontsize=7, fontweight="normal")
        axb.text(0.5, 0.965, fmt_p(p),
                 transform=axb.transAxes, ha="center", va="top",
                 fontsize=6.2, color="#333")

        # (HIRAYAMA's direction-discordance is described in the caption,
        # not in the figure itself.)

    # Panel a label (violins are now the top panel)
    panel_label(axBs[0], "a", x=-0.55, y=1.18)

    # ============================================================
    # Panel C — 12-species × 7-cohort nucleus log2FC heatmap
    # (moved here from Supp Fig S3; replaces v11-round-1 AUROC bars,
    # which are now Supp Fig S3.)
    # ============================================================
    rep_path = STAGE_V10 / "replication_per_species_per_cohort.tsv"
    rep_all = pd.read_csv(rep_path, sep="\t")
    nucleus_species = pd.read_csv(
        STAGE_V10 / "nucleus_kspecies.tsv", sep="\t"
    )["species"].astype(str).tolist()
    rep = rep_all[rep_all["species"].isin(nucleus_species)].copy()
    pivot_lfc = (
        rep.pivot(index="species", columns="cohort", values="log2fc")
        .reindex(index=nucleus_species, columns=order)
    )
    pivot_p = (
        rep.pivot(index="species", columns="cohort", values="mw_p")
        .reindex(index=nucleus_species, columns=order)
    )
    n_sp_C = len(nucleus_species)
    n_co_C = len(order)
    mat_C = pivot_lfc.values.astype(float)
    vmax_C = float(np.nanmax(np.abs(mat_C)))
    vmax_C = min(max(vmax_C, 1.0), 3.5)
    im_C = axC.imshow(
        mat_C, aspect="auto", cmap="RdBu_r",
        vmin=-vmax_C, vmax=vmax_C, interpolation="nearest",
    )
    # Cell-text and significance star
    for i in range(n_sp_C):
        for j in range(n_co_C):
            v = mat_C[i, j]
            if np.isfinite(v):
                txt_color = "white" if abs(v) > 0.6 * vmax_C else "#111"
                p_ij = pivot_p.values[i, j]
                star = "*" if (pd.notna(p_ij) and float(p_ij) <= 0.10) else ""
                axC.text(j, i, f"{v:+.2f}{star}",
                         ha="center", va="center",
                         fontsize=5.8, color=txt_color)
    for j in range(n_co_C - 1):
        axC.axvline(j + 0.5, color="white", linewidth=0.8)
    for i in range(n_sp_C - 1):
        axC.axhline(i + 0.5, color="white", linewidth=0.4)
    axC.set_yticks(range(n_sp_C))
    axC.set_yticklabels([italic_species(s) for s in nucleus_species],
                        fontsize=6.5)
    axC.tick_params(axis="y", length=0, pad=1)
    axC.set_xticks(range(n_co_C))
    axC.set_xticklabels([COHORT_SHORT[c] for c in order],
                        fontsize=7, rotation=0)
    axC.tick_params(axis="x", length=2)

    cb_C = plt.colorbar(im_C, ax=axC, fraction=0.018, pad=0.012)
    cb_C.set_label(r"log$_2$(case / ctrl)", fontsize=6.5)
    cb_C.ax.tick_params(labelsize=6)

    panel_label(axC, "b", x=-0.085, y=1.04)

    # ============================================================
    # Save
    # ============================================================
    out_stem = MAIN_DIR / "main_fig3_hero_nucleus"
    save(fig, out_stem)
    print(f"Main Fig 3 written -> {out_stem}.pdf / .png")


if __name__ == "__main__":
    main()
