"""Main Fig 2 (v14) — Discovery 142-species depleted-commensal core.

The discovery 142-core is UNCHANGED from v11; only the nucleus-membership
annotation is updated to the v14 EIGHTEEN-species ten-cohort nucleus. There is
no cross-cohort log2FC matrix in this figure, so no held-out columns are added.

Two-panel composition:
  A. Volcano of all species tested by MaAsLin2 on MMUPHin-adjusted CLR;
     points coloured by significance + direction. The 18-species nucleus is
     annotated; F. prausnitzii (butyrate positive control) is flagged.
  B. Forest plot of the top 20 case-depleted species by BH-q, point size
     proportional to overall prevalence.

Data sources:
  - stage_v10/discovery_maaslin/all_results.tsv (full volcano universe)
  - stage_v10/discovery_core.tsv (142-species depleted core; for top-20 forest)
  - Nucleus: _v18_common.NUCLEUS (18 species, identical to v14/v16)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_v10/figures_v11/scripts")
from _v11_common import (
    set_style, save, panel_label, italic_species,
    PANEL_WIDTH_FULL, STAGE_V10,
)
from _v18_common import NUCLEUS, MAIN_DIR, COHORT_SHORT  # noqa: F401

# Positive-control / catalogue-overlap species annotated separately.
# (R. inulinivorans is now part of the 18-species nucleus, so it is removed here.)
HACK_2 = [
    "Faecalibacterium_prausnitzii",
]


def _find_feature(df: pd.DataFrame, target: str, column: str) -> str | None:
    """Return the feature/species id in df matching target (relaxed match)."""
    if target in df[column].values:
        return target
    # Try a relaxed match: collapse underscores/spaces and case
    norm = (df[column].astype(str)
            .str.lower()
            .str.replace(r"[\s_\.-]+", "_", regex=True))
    tnorm = target.lower().replace(" ", "_")
    tnorm = tnorm.replace(".", "_").replace("-", "_")
    while "__" in tnorm:
        tnorm = tnorm.replace("__", "_")
    match = df[norm == tnorm]
    if len(match):
        return match[column].iloc[0]
    # Last-resort substring match on first 2 tokens (Genus_species)
    toks = target.split("_")
    if len(toks) >= 2:
        head = (toks[0] + "_" + toks[1]).lower()
        cand = df[norm.str.startswith(head)]
        if len(cand):
            return cand[column].iloc[0]
    return None


def _label_overlap_score(ax, texts, anchors=None, marker_disp=None):
    """Composite layout-quality score (display px); lower is better.

    Combines (1) pairwise label-label bbox-overlap area, (2) overlap of each
    label box with the highlighted markers, and (3) a mild leader-length
    penalty that prefers compact layouts (shorter, non-crossing leaders).
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer=renderer) for t in texts]

    total = 0.0
    # (1) label-label overlap area
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > 0 and dy > 0:
                total += dx * dy

    # (2) label-over-marker penalty (markers must stay visible)
    if marker_disp is not None:
        r = 6.0  # ~marker radius in display px
        for bx in boxes:
            for mx, my in marker_disp:
                if (bx.x0 - r) <= mx <= (bx.x1 + r) and \
                   (bx.y0 - r) <= my <= (bx.y1 + r):
                    total += 250.0  # flat penalty per covered marker

    # (3) leader-length penalty (prefer compact placement)
    if anchors is not None:
        for t, (ax_d, ay_d) in zip(texts, anchors):
            tx, ty = t.get_window_extent(renderer=renderer).p0
            d = ((tx - ax_d) ** 2 + (ty - ay_d) ** 2) ** 0.5
            total += 0.20 * d
    return total


def _decollide_labels(ax, label_texts, all_x, all_y):
    """Run adjustText over a seed sweep; keep the lowest-overlap layout."""
    try:
        from adjustText import adjust_text
    except Exception as exc:  # pragma: no cover
        print(f"  [warn] adjustText unavailable: {exc}")
        return

    # anchor = each label's original data point (its marker)
    anchors = [t.get_position() for t in label_texts]
    # display-coord anchors (markers) for the marker-overlap + leader penalties
    ax.figure.canvas.draw()
    anchors_disp = [tuple(ax.transData.transform(a)) for a in anchors]
    best_score = None
    best_pos = None
    for seed in range(40):
        # reset to anchor positions before each trial
        for t, p in zip(label_texts, anchors):
            t.set_position(p)
        np.random.seed(seed)
        try:
            adjust_text(
                label_texts, x=all_x, y=all_y, ax=ax,
                expand_text=(1.3, 1.6),
                expand_points=(1.15, 1.3),
                force_text=(1.1, 1.7),
                force_points=(0.3, 0.55),
                only_move={"text": "xy", "points": "xy"},
                lim=700, precision=0.003,
            )
        except Exception as exc:  # pragma: no cover
            print(f"  [warn] adjust_text failed (seed {seed}): {exc}")
            return
        score = _label_overlap_score(ax, label_texts,
                                     anchors=anchors_disp,
                                     marker_disp=anchors_disp)
        if best_score is None or score < best_score:
            best_score = score
            best_pos = [t.get_position() for t in label_texts]
        if score == 0:
            break

    # apply the best layout and draw a clean leader from each moved label to
    # its anchor marker (skip leaders for labels still sitting on their point)
    if best_pos is not None:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        thr_x = 0.03 * abs(x1 - x0)
        thr_y = 0.03 * abs(y1 - y0)
        for t, p, (ax_, ay_) in zip(label_texts, best_pos, anchors):
            t.set_position(p)
            lx, ly = p
            if abs(lx - ax_) > thr_x or abs(ly - ay_) > thr_y:
                ax.annotate(
                    "", xy=(ax_, ay_), xytext=(lx, ly),
                    arrowprops=dict(arrowstyle="-", color="#999",
                                    lw=0.35, shrinkA=3, shrinkB=4),
                    zorder=3,
                )
    print(f"  [info] label de-collision best overlap score = {best_score:.1f}")


def _panel_a_volcano(ax, all_df: pd.DataFrame):
    df = all_df.copy()
    df["nlogq"] = -np.log10(df["qval"].clip(lower=1e-30))

    q_cutoff = 0.05
    sig = df["qval"] <= q_cutoff
    case_dep = sig & (df["coef"] < 0)
    case_enr = sig & (df["coef"] > 0)
    ns = ~sig

    ax.scatter(df.loc[ns, "coef"], df.loc[ns, "nlogq"],
               s=8, color="#cccccc", edgecolor="none", alpha=0.65,
               label=f"ns (q > 0.05, n={int(ns.sum())})", zorder=1)
    ax.scatter(df.loc[case_enr, "coef"], df.loc[case_enr, "nlogq"],
               s=14, color="#E5826E", edgecolor="black", linewidth=0.25,
               label=f"case-enriched (q ≤ 0.05, n={int(case_enr.sum())})",
               zorder=2)
    ax.scatter(df.loc[case_dep, "coef"], df.loc[case_dep, "nlogq"],
               s=14, color="#1f3a6b", edgecolor="black", linewidth=0.25,
               label=f"case-depleted (q ≤ 0.05, n={int(case_dep.sum())})",
               zorder=2)

    ax.axhline(-np.log10(q_cutoff), ls="--", color="#444", linewidth=0.6)
    xlim = ax.get_xlim()
    # threshold annotation tucked just BELOW the dashed line at the right edge,
    # in the empty ns-only band, so it never collides with species labels.
    ax.text(xlim[1], -np.log10(q_cutoff) - 0.45,
            "BH q = 0.05", fontsize=6.5, ha="right", va="top", color="#444")
    ax.axvline(0, ls=":", color="#999", linewidth=0.5)

    # ---- Annotate the 18 nucleus species (filled markers) ----
    nucleus_ids = []
    nucleus_rows = []
    for tgt in NUCLEUS:
        fid = _find_feature(df, tgt, "feature")
        if fid is None:
            print(f"  [warn] nucleus species not found in maaslin table: {tgt}")
            continue
        row = df[df["feature"] == fid].iloc[0]
        nucleus_ids.append(fid)
        nucleus_rows.append(row)

    label_texts = []
    if nucleus_rows:
        nx = [r["coef"] for r in nucleus_rows]
        ny = [r["nlogq"] for r in nucleus_rows]
        ax.scatter(nx, ny, s=42, facecolor="#fdbb2d", edgecolor="black",
                   linewidth=0.5, zorder=4,
                   label=f"18-species nucleus (annotated)")
        for r in nucleus_rows:
            label_texts.append(
                ax.text(r["coef"], r["nlogq"], italic_species(r["feature"]),
                        fontsize=6, color="#222", zorder=5, ha="center")
            )

    # ---- Annotate the 2 HACK overlap species (distinct colour) ----
    hack_rows = []
    for tgt in HACK_2:
        fid = _find_feature(df, tgt, "feature")
        if fid is None:
            print(f"  [warn] HACK species not in maaslin table: {tgt}")
            continue
        row = df[df["feature"] == fid].iloc[0]
        hack_rows.append(row)

    if hack_rows:
        hx = [r["coef"] for r in hack_rows]
        hy = [r["nlogq"] for r in hack_rows]
        ax.scatter(hx, hy, s=42, marker="D",
                   facecolor="#16a085", edgecolor="black", linewidth=0.5,
                   zorder=4,
                   label=f"butyrate positive control (n={len(hack_rows)})")
        for r in hack_rows:
            label_texts.append(
                ax.text(r["coef"], r["nlogq"], italic_species(r["feature"]),
                        fontsize=6, color="#0e6b56", zorder=5, ha="center")
            )

    ax.set_xlabel(
        "MaAsLin2 disease coefficient (CLR; negative = case-depleted)")
    ax.set_ylabel(r"$-\log_{10}$(BH q)")
    # Legend OUTSIDE the panel below (horizontal, 5 columns) so it never
    # collides with species annotations or volcano points.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=3, fontsize=6, handlelength=1.2,
              borderpad=0.3, columnspacing=1.2, labelspacing=0.3,
              frameon=False)

    # Resolve overlaps for the highlighted-species labels. adjustText is run
    # over a small deterministic seed sweep and the layout with the least
    # residual label-overlap is kept (the per-run result is sensitive to the
    # random init, so we pick the cleanest). Labels are repelled off both the
    # text set and the full point cloud so names land in empty regions with
    # short, non-crossing leaders.
    if label_texts:
        _decollide_labels(ax, label_texts,
                          all_x=df["coef"].to_numpy(),
                          all_y=df["nlogq"].to_numpy())


def _panel_b_forest(ax, core_df: pd.DataFrame):
    """One-sided ranked depletion lollipop of the top 20 depleted species.

    Every one of the top-20 species is case-depleted (coef < 0), so the
    x-axis spans only the populated depletion range (min CI to just past 0).
    There is no enriched half. Dot size is proportional to overall prevalence;
    species are ordered by effect (most depleted at the bottom).
    """
    df = core_df.sort_values("q", ascending=True).head(20).copy()
    df["lo"] = df["coef"] - 1.96 * df["stderr"]
    df["hi"] = df["coef"] + 1.96 * df["stderr"]
    # Order by effect: most depleted (most negative coef) at the bottom,
    # least depleted at the top.
    df = df.sort_values("coef", ascending=True).reset_index(drop=True)

    y = np.arange(len(df))

    # Size proportional to prevalence_overall (clipped for legibility)
    prev = df["prevalence_overall"].clip(0.02, 1.0).values
    sizes = 18 + prev * 110  # 18..128 pt^2 across [0..1] prevalence

    # Lollipop stems from the dashed zero reference to each effect estimate,
    # plus the 95% CI whisker.
    ax.hlines(y, df["coef"], 0.0,
              colors="#9bb0d0", linewidth=0.8, zorder=1)
    ax.hlines(y, df["lo"], df["hi"],
              colors="#1f3a6b", linewidth=1.0, zorder=2)
    ax.scatter(df["coef"], y, s=sizes, color="#1f3a6b",
               edgecolor="black", linewidth=0.4, zorder=3)

    ax.axvline(0, color="#888", linestyle="--", linewidth=0.6, zorder=1)

    ax.set_yticks(y)
    ax.set_yticklabels([italic_species(s) for s in df["species"]])
    ax.set_xlabel("MaAsLin2 disease coefficient (CLR, 95% CI)")
    ax.set_ylim(-0.9, len(df) - 0.3)

    # ONE-SIDED depletion axis: span only the populated (negative) range
    # plus a small margin past zero. No empty case-enriched expanse.
    xlo = float(min(df["lo"])) - 0.10
    xhi = 0.10
    ax.set_xlim(xlo, xhi)

    # Lightly shade the depletion region and label it once (no enriched arrow).
    ax.axvspan(xlo, 0.0, color="#1f3a6b", alpha=0.04, zorder=0)
    ax.text(xlo + 0.05, -0.7, "case-depleted",
            ha="left", va="center", fontsize=6.5, color="#1f3a6b")

    # Size legend (prevalence) — upper-left, in the depleted region where the
    # top rows' whiskers sit nearer zero (clear of the longest bottom whiskers
    # and of the species labels on the right).
    leg_prevs = [0.10, 0.40, 0.80]
    handles = [
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor="#1f3a6b", markeredgecolor="black",
               markeredgewidth=0.4,
               markersize=np.sqrt(18 + p * 110),
               label=f"{int(p * 100)}%")
        for p in leg_prevs
    ]
    ax.legend(handles=handles, loc="upper left",
              title="prevalence", title_fontsize=6.5,
              fontsize=6, handlelength=1.0, labelspacing=0.6,
              borderpad=0.4,
              framealpha=0.9, edgecolor="#bbb")


def main():
    set_style()

    all_df = pd.read_csv(
        STAGE_V10 / "discovery_maaslin" / "all_results.tsv", sep="\t")
    all_df = all_df[all_df["value"] == "Case"].copy()

    core_df = pd.read_csv(STAGE_V10 / "discovery_core.tsv", sep="\t")

    fig_w = PANEL_WIDTH_FULL * 1.20                # ~216 mm (wider than 180 mm)
    fig_h = 130 / 25.4                             # ~130 mm

    fig = plt.figure(figsize=(fig_w, fig_h))
    # Panel A (volcano) wider than Panel B (forest); larger wspace so the
    # forest's species labels do not collide with the volcano's annotations.
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.30, 1.0],
        wspace=0.85,
        left=0.04, right=0.985, top=0.94, bottom=0.20,
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])

    _panel_a_volcano(axA, all_df)
    _panel_b_forest(axB, core_df)

    panel_label(axA, "a", x=-0.10, y=1.02)
    panel_label(axB, "b", x=-0.36, y=1.02)

    save(fig, MAIN_DIR / "main_fig2_discovery_core")
    print("Main Fig 2 written to", MAIN_DIR / "main_fig2_discovery_core")


if __name__ == "__main__":
    main()
