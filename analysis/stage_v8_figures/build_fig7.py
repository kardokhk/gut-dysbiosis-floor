#!/usr/bin/env python
"""Build manuscript v8 headline figure (Fig 7):
Panel A — per-cohort violin/strip plots of per-sample 5-species nucleus CLR-mean
          score, case vs control, for the 7 held-out cohorts.
Panel B — forest plot of per-cohort Hedges g + DL random-effects pooled estimate.

Idempotent: re-running overwrites PDF/PNG.
"""
from __future__ import annotations
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import load_abund  # noqa: E402

ROOT = Path("/home/kardokhk/work/Omics/analysis/analysis")
SCOPING = ROOT / "stage_v8_scoping"
OUT = ROOT / "stage_v8_figures"
OUT.mkdir(parents=True, exist_ok=True)

NUCLEUS = [
    "Pilosibacter_fragilis",
    "Waltera_acetigignens",
    "Roseburia_inulinivorans",
    "Blautia_massiliensis_ex_Durand_et_al_2017",
    "Clostridium_sp_AT4",
]

COHORTS = {
    "hirayama_pd": dict(
        label="Hirayama 2021 (PD)",
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/HIRAYAMA_PD_2024/metaphlan4/merged_abundance.tsv",
        meta_kind="hirayama"),
    "zeller_crc": dict(
        label="Zeller 2014 (CRC)",
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/ZELLER_CRC_2014/metaphlan4/merged_abundance.tsv",
        meta="/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/ZELLER_CRC_2014/ZELLER_CRC_2014_metadata.tsv",
        case_col="Study.Group", case_val="CRC", ctrl_val="Control"),
    "wallen_pd": dict(
        label="Wallen 2022 (PD)",
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/WALLEN_PD_2022/metaphlan4/merged_abundance.tsv",
        meta="/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/WALLEN_PD_2022/WALLEN_PD_2022_metadata.tsv",
        case_col="Study.Group", case_val="PD", ctrl_val="Control"),
    "karlsson_t2d": dict(
        label="Karlsson 2013 (T2D)",
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/KARLSSON_T2D_2013/metaphlan4/merged_abundance.tsv",
        meta="/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/KARLSSON_T2D_2013/KARLSSON_T2D_2013_metadata.tsv",
        case_col="Study.Group", case_val="T2D", ctrl_val="Control"),
    "heq_cd": dict(
        label="He 2017 (paed. CD)",
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/HEQ_CD_2017/metaphlan4/merged_abundance.tsv",
        meta="/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/HEQ_CD_2017/metadata.tsv",
        case_col="Study_Group", case_val="CD", ctrl_val="Control"),
    "imsms_ms": dict(
        label="iMSMS 2022 (MS)",
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/IMSMS_MS_2022/metaphlan4/merged_abundance.tsv",
        meta="/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/IMSMS_MS_2022/metadata.tsv",
        case_col="Study_Group", case_val="MS", ctrl_val="Control"),
    "zhuf_scz": dict(
        label="Zhu 2020 (SCZ)",
        abund="/home/kardokhk/work/Omics/analysis/metagenomics/processed/ZHUF_SCZ_2020/metaphlan4/merged_abundance.tsv",
        meta="/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/ZHUF_SCZ_2020/metadata.tsv",
        case_col="Study_Group", case_val="SCZ", ctrl_val="Control"),
}

CASE_COLOR = "#c0392b"   # red-ish for "case"
CTRL_COLOR = "#2c7fb8"   # blue-ish for "control"
STAR_BG    = "#fff4cc"   # pale yellow for starred (sig) cohorts


def load_case_ctrl(cohort, info):
    if info.get("meta_kind") == "hirayama":
        md = pd.read_csv(
            "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/DRA016410_full.tsv",
            sep="\t", dtype=str)
        md["g"] = md["sample_title"].map(
            lambda t: "PD" if t.startswith("I-") else ("Control" if t.startswith("N-") else "Other"))
        case = md.loc[md["g"] == "PD", "run_accession"].astype(str).tolist()
        ctrl = md.loc[md["g"] == "Control", "run_accession"].astype(str).tolist()
        return case, ctrl
    md = pd.read_csv(info["meta"], sep="\t", dtype=str)
    case = md.loc[md[info["case_col"]] == info["case_val"], "run_accession"].astype(str).tolist()
    ctrl = md.loc[md[info["case_col"]] == info["ctrl_val"], "run_accession"].astype(str).tolist()
    return case, ctrl


def compute_per_sample_scores():
    """Returns {cohort_key: {'case': np.array, 'ctrl': np.array}} of nucleus CLR-mean scores."""
    scores = {}
    for cohort, info in COHORTS.items():
        sp, _ = load_abund(info["abund"])
        case_ids, ctrl_ids = load_case_ctrl(cohort, info)
        case_ids = [s for s in case_ids if s in sp.columns]
        ctrl_ids = [s for s in ctrl_ids if s in sp.columns]
        present = [s for s in NUCLEUS if s in sp.index]
        Xall = sp.loc[present, case_ids + ctrl_ids].T.astype(float)
        pseudo = (Xall[Xall > 0].min().min() / 2) if (Xall > 0).any().any() else 1e-6
        Xt = np.log10(Xall.values + pseudo)
        score = Xt.mean(axis=1)
        scores[cohort] = dict(
            case=score[: len(case_ids)],
            ctrl=score[len(case_ids):],
            n_case=len(case_ids), n_ctrl=len(ctrl_ids),
        )
        print(f"  {cohort}: case n={len(case_ids)}, ctrl n={len(ctrl_ids)}, "
              f"nucleus_present={len(present)}/5", flush=True)
    return scores


def fmt_p(p):
    if p < 1e-3:
        return f"p = {p:.1e}"
    return f"p = {p:.3f}"


def fmt_g(g, lo, hi):
    return f"{g:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.dpi": 120,
    })

    mw = pd.read_csv(SCOPING / "nucleus5_sample_score_mw.tsv", sep="\t")
    pe = pd.read_csv(SCOPING / "nucleus5_pooled_effect.tsv", sep="\t")
    with open(SCOPING / "nucleus5_pooled_effect.json") as fh:
        pooled = json.load(fh)

    # merge by cohort
    df = mw.merge(pe, on="cohort", how="inner")
    # 95% CI per cohort
    df["se"] = np.sqrt(df["var"])
    df["ci_lo"] = df["g"] - 1.96 * df["se"]
    df["ci_hi"] = df["g"] + 1.96 * df["se"]
    df["sig"] = df["mw_p_two_sided"] <= 0.05
    df["label"] = df["cohort"].map(lambda c: COHORTS[c]["label"])

    # Order: significant first by Hedges g (most negative -> least), then non-sig at bottom
    df_sig = df[df["sig"]].sort_values("g", ascending=True)
    df_nsig = df[~df["sig"]].sort_values("g", ascending=True)
    df_ord = pd.concat([df_sig, df_nsig], ignore_index=True)
    cohort_order = df_ord["cohort"].tolist()

    print("\nCohort order (top to bottom):")
    for c in cohort_order:
        r = df_ord[df_ord.cohort == c].iloc[0]
        print(f"  {c:14s}  sig={r['sig']}  g={r['g']:+.2f}  p={r['mw_p_two_sided']:.3g}")

    # Per-sample scores
    print("\nComputing per-sample nucleus CLR-mean scores...", flush=True)
    scores = compute_per_sample_scores()

    # ---------------- Figure layout ----------------
    fig = plt.figure(figsize=(13.5, 7.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1.0], wspace=0.30,
                          left=0.06, right=0.985, top=0.88, bottom=0.10)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])

    # ---------------- Panel A: per-cohort violin/strip ----------------
    # We use violinplot + jittered scatter, one cohort per x-position with split case/ctrl.
    n = len(cohort_order)
    xs = np.arange(n)
    half_w = 0.36
    rng = np.random.default_rng(0)

    for i, c in enumerate(cohort_order):
        s = scores[c]
        row = df_ord[df_ord.cohort == c].iloc[0]
        is_sig = bool(row["sig"])

        # background shading for starred cohorts
        if is_sig:
            axA.axvspan(i - 0.5, i + 0.5, color=STAR_BG, alpha=0.55, zorder=0)

        # Violin: case on LEFT, ctrl on RIGHT of cohort tick
        for arr, side, color in [(s["case"], "left", CASE_COLOR),
                                 (s["ctrl"], "right", CTRL_COLOR)]:
            if len(arr) < 2:
                continue
            parts = axA.violinplot([arr], positions=[i], widths=0.85,
                                   showmeans=False, showmedians=False, showextrema=False)
            for b in parts["bodies"]:
                # clip to half
                m = i
                pts = b.get_paths()[0].vertices
                if side == "left":
                    pts[:, 0] = np.clip(pts[:, 0], -np.inf, m)
                else:
                    pts[:, 0] = np.clip(pts[:, 0], m, np.inf)
                b.set_facecolor(color)
                b.set_edgecolor("none")
                b.set_alpha(0.55)

        # Strip overlay
        for arr, side, color in [(s["case"], -1, CASE_COLOR),
                                 (s["ctrl"], +1, CTRL_COLOR)]:
            jitter = rng.uniform(0.05, half_w - 0.03, size=len(arr)) * side
            axA.scatter(np.full(len(arr), i) + jitter, arr, s=5,
                        color=color, alpha=0.55, linewidths=0, zorder=3)

        # Medians as horizontal ticks
        for arr, side, color in [(s["case"], -1, CASE_COLOR),
                                 (s["ctrl"], +1, CTRL_COLOR)]:
            if len(arr) == 0:
                continue
            m = np.median(arr)
            axA.plot([i + side * 0.04, i + side * (half_w - 0.02)],
                     [m, m], color="black", lw=1.4, zorder=4, solid_capstyle="round")

        # Annotation: star + p + AUROC
        ymax_local = max(np.max(s["case"]), np.max(s["ctrl"]))
        ann = ""
        if is_sig:
            ann = "★  "
        ann += f"{fmt_p(row['mw_p_two_sided'])}\nAUROC = {row['auroc_lower_eq_case']:.2f}"
        axA.text(i, 0.02, ann, transform=axA.get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=7.5,
                 fontweight="bold" if is_sig else "normal")

    axA.set_xticks(xs)
    axA.set_xticklabels([df_ord[df_ord.cohort == c].iloc[0]["label"] for c in cohort_order],
                       rotation=22, ha="right")
    axA.set_xlim(-0.6, n - 0.4)
    axA.set_ylabel(r"Per-sample 5-species nucleus CLR-mean score  ($\log_{10}$ scale)")
    axA.set_title("A  Per-sample nucleus score, case vs control (7 held-out cohorts)", loc="left",
                  fontweight="bold")

    legend_handles = [
        Patch(facecolor=CASE_COLOR, alpha=0.7, label="Case"),
        Patch(facecolor=CTRL_COLOR, alpha=0.7, label="Control"),
        Patch(facecolor=STAR_BG, alpha=0.9, label="★  MW two-sided p ≤ 0.05"),
    ]
    axA.legend(handles=legend_handles, loc="upper right", fontsize=7.5,
               frameon=True, framealpha=0.85)

    # ---------------- Panel B: forest plot ----------------
    # Plot rows top-to-bottom = cohort_order; pooled below with rule
    y_positions = np.arange(len(cohort_order))[::-1]  # so first cohort is at top
    # Add pooled row at y = -1
    pooled_y = -1.2

    x_lo, x_hi = -3.6, 1.0
    axB.set_xlim(x_lo, x_hi)
    axB.set_ylim(pooled_y - 0.8, len(cohort_order) - 0.4)
    axB.axvline(0, color="grey", lw=0.8, linestyle="--", zorder=1)

    for y, c in zip(y_positions, cohort_order):
        row = df_ord[df_ord.cohort == c].iloc[0]
        g, lo, hi = row["g"], row["ci_lo"], row["ci_hi"]
        color = CASE_COLOR if row["sig"] else "#555555"
        # whiskers
        axB.plot([lo, hi], [y, y], color=color, lw=1.4, zorder=3)
        axB.plot([lo, lo], [y - 0.15, y + 0.15], color=color, lw=1.4, zorder=3)
        axB.plot([hi, hi], [y - 0.15, y + 0.15], color=color, lw=1.4, zorder=3)
        # point
        axB.scatter([g], [y], s=70, marker="s", color=color, edgecolor="black",
                    linewidths=0.6, zorder=4)
        # left label: cohort
        axB.text(x_lo - 0.05, y, row["label"], ha="right", va="center", fontsize=8.5,
                 fontweight="bold" if row["sig"] else "normal",
                 color="black" if row["sig"] else "#444444")
        # right label: g[CI], p, star
        star = "★ " if row["sig"] else "  "
        axB.text(x_hi + 0.05, y,
                 f"{star}g={fmt_g(g, lo, hi)}    {fmt_p(row['mw_p_two_sided'])}",
                 ha="left", va="center", fontsize=7.5,
                 fontweight="bold" if row["sig"] else "normal")

    # Horizontal rule above pooled
    axB.axhline(pooled_y + 0.55, color="black", lw=0.7)

    # Pooled diamond
    pg = pooled["pooled_g"]
    pse = pooled["se"]
    plo = pg - 1.96 * pse
    phi = pg + 1.96 * pse
    diamond_x = [plo, pg, phi, pg, plo]
    diamond_y = [pooled_y, pooled_y + 0.25, pooled_y, pooled_y - 0.25, pooled_y]
    axB.fill(diamond_x, diamond_y, facecolor="#222222", edgecolor="black", lw=0.8, zorder=4)
    axB.text(x_lo - 0.05, pooled_y, "DL random-effects pooled", ha="right", va="center",
             fontsize=8.5, fontweight="bold")
    axB.text(x_hi + 0.05, pooled_y,
             f"g={fmt_g(pg, plo, phi)}    {fmt_p(pooled['p'])}    "
             f"I² = {pooled['I2']*100:.0f}%,  τ² = {pooled['tau2']:.2f},  k = {pooled['k']}",
             ha="left", va="center", fontsize=7.5, fontweight="bold")

    axB.set_yticks([])
    axB.set_xlabel("Hedges g  (case vs control, nucleus score)")
    axB.set_title("B  Random-effects meta-analysis (Hedges g)", loc="left", fontweight="bold")
    # remove left spine and add small ticks
    axB.spines["left"].set_visible(False)
    for sp in ("top", "right"):
        axB.spines[sp].set_visible(False)

    # ---------------- Title + footer ----------------
    fig.suptitle(
        "The five-species commensal-depletion nucleus is a transferable disease marker\n"
        "across seven held-out cohorts.",
        fontsize=12.5, fontweight="bold", y=0.985)

    fig.text(0.5, 0.005,
             "Per-sample CLR-mean nucleus score is significantly lower in cases in 5/7 held-out cohorts "
             "(Mann–Whitney two-sided p ≤ 0.046); DL random-effects pooled Hedges g = −0.61 "
             "[−1.19, −0.03], p = 0.038 across n = 945 metagenomes spanning PD, CRC, T2D, "
             "paediatric CD, MS, and schizophrenia.",
             ha="center", va="bottom", fontsize=8.0, style="italic", wrap=True)

    out_stem = OUT / "fig7_nucleus_score_panel"
    fig.savefig(str(out_stem) + ".pdf")
    fig.savefig(str(out_stem) + ".png", dpi=300)
    plt.close(fig)
    print(f"\nWrote: {out_stem}.pdf  +  {out_stem}.png", flush=True)

    # Sanity totals
    total_n = sum(scores[c]["n_case"] + scores[c]["n_ctrl"] for c in cohort_order)
    print(f"Total n across 7 cohorts: {total_n}")


if __name__ == "__main__":
    main()
