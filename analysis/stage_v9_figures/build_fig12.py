"""Fig 12 — Co-occurrence-gated edge audit (v9 revision).

Panels:
  A: Per-stratum retention (% v8 edges that survive the v9 joint-prevalence gate).
  B: Pooled-vs-stratified audit before/after gating: pooled-only %, stratum-only %,
     sign-flipped count.  Headline: 118 -> 0 sign-flipped edges.
  C: Headline-edge survival across the three claims that drive the v8 narrative.
  D: Negative-edge fraction per stratum, v8 vs v9 (violin / strip).

All numbers come from stage_v9_cooccurrence TSV/JSON inputs. Idempotent.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/kardokhk/work/Omics/analysis/analysis")
COOC = ROOT / "stage_v9_cooccurrence"
OUT = ROOT / "stage_v9_figures"
OUT.mkdir(parents=True, exist_ok=True)

COHORT_COLOR = {
    "YACHIDA_CRC_2019": "#e6194b",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "#f58231",
    "FRANZOSA_IBD_2019": "#4363d8",
    "iHMP_IBDMDB_2019": "#42d4f4",
    "MARS_IBS_2020": "#3cb44b",
    "WANG_ESRD_2020": "#911eb4",
}
COHORT_SHORT = {
    "YACHIDA_CRC_2019": "Yachida CRC",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "Erawijantari Gastric",
    "FRANZOSA_IBD_2019": "Franzosa IBD",
    "iHMP_IBDMDB_2019": "iHMP IBDMDB",
    "MARS_IBS_2020": "MARS IBS",
    "WANG_ESRD_2020": "Wang ESRD",
}

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})

# Inputs
ret = pd.read_csv(COOC / "retention_summary.tsv", sep="\t")
with open(COOC / "headline_audit_summary.json") as fh:
    head = json.load(fh)
with open(COOC / "pooled_vs_stratified_summary.json") as fh:
    pvs = json.load(fh)

# Sort retention rows by cohort then descending retention; cohort order = COHORT order
cohort_order = [c for c in COHORT_COLOR.keys() if c in ret["cohort"].unique()]
ret_sorted = []
for c in cohort_order:
    sub = ret[ret["cohort"] == c].copy()
    sub = sub.sort_values("retention_rate", ascending=False)
    ret_sorted.append(sub)
ret_sorted = pd.concat(ret_sorted, ignore_index=True)

# ---------- Build figure ----------
fig = plt.figure(figsize=(13.5, 10))
gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.30,
                      width_ratios=[1.25, 1], height_ratios=[1, 1])
axA = fig.add_subplot(gs[0, 0])
axB = fig.add_subplot(gs[0, 1])
axC = fig.add_subplot(gs[1, 0])
axD = fig.add_subplot(gs[1, 1])

# ---------- Panel A: per-stratum retention ----------
n = len(ret_sorted)
xs = np.arange(n)
colors = [COHORT_COLOR[c] for c in ret_sorted["cohort"]]
pct = 100.0 * ret_sorted["retention_rate"].values
bars = axA.bar(xs, pct, color=colors, edgecolor="black")
axA.set_yscale("log")
axA.set_xticks(xs)
axA.set_xticklabels([f"{COHORT_SHORT[r.cohort].split()[0]}|{r.stratum}"
                     for r in ret_sorted.itertuples()],
                    rotation=80, ha="right", fontsize=7)
axA.set_ylabel("Retention rate (%), log scale")

# total retention from pooled_vs_stratified_summary: gated_total_stratum_union / v8_total_stratum_union
total_retention = 100.0 * pvs["gated_total_stratum_union"] / pvs["v8_total_stratum_union"]
median_ret = float(np.median(pct))
mean_ret = float(np.mean(pct))
axA.axhline(total_retention, ls="--", color="black", lw=0.8)
axA.text(n-0.5, total_retention*1.05, f"global = {total_retention:.2f}%",
         fontsize=7, ha="right")
axA.text(0.01, 0.97,
         f"23 strata across 6 cohorts\nmedian = {median_ret:.1f}%, mean = {mean_ret:.1f}%\n"
         f"global retention = {total_retention:.2f}%",
         transform=axA.transAxes, va="top", fontsize=8,
         bbox=dict(facecolor="#f5f5f5", edgecolor="#888", boxstyle="round,pad=0.4"))

# legend (cohort patches)
import matplotlib.patches as mpatches
patches = [mpatches.Patch(facecolor=COHORT_COLOR[c], edgecolor="black",
                          label=COHORT_SHORT[c]) for c in cohort_order]
axA.legend(handles=patches, loc="upper right", fontsize=7, ncol=1)
axA.set_title("A. Per-stratum edge retention after co-occurrence gating", loc="left")

# ---------- Panel B: pooled-vs-stratified summary ----------
cats = ["pooled-only %", "stratum-only %", "sign-flipped\n(count)"]
v8_b = [100*pvs["v8_pooled_only_frac"],
        100*pvs["v8_stratum_only_frac"],
        pvs["v8_sign_flipped_count"]]
v9_b = [100*pvs["gated_pooled_only_frac"],
        100*pvs["gated_stratum_only_frac"],
        pvs["gated_sign_flipped_count"]]

# Sign-flipped is a count, plot on twin y-axis for readability
x = np.arange(2)
w = 0.36
ax_left = axB
ax_right = axB.twinx()
b1 = ax_left.bar(x - w/2, v8_b[:2], w, color="#bdbdbd", edgecolor="black",
                 label="v8 (ungated)")
b2 = ax_left.bar(x + w/2, v9_b[:2], w, color="#4363d8", edgecolor="black",
                 label="v9 (gated)")
for rect, v in zip(b1, v8_b[:2]):
    ax_left.text(rect.get_x()+rect.get_width()/2, v+1, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=7)
for rect, v in zip(b2, v9_b[:2]):
    ax_left.text(rect.get_x()+rect.get_width()/2, v+1, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=7)

# sign-flipped on right axis at x=2
sx = np.array([2.0])
sb1 = ax_right.bar(sx - w/2, [v8_b[2]], w, color="#e6194b", edgecolor="black",
                   label="sign-flipped v8")
sb2 = ax_right.bar(sx + w/2, [v9_b[2]], w, color="#2a7a2a", edgecolor="black",
                   label="sign-flipped v9")
for rect, v in zip(sb1, [v8_b[2]]):
    ax_right.text(rect.get_x()+rect.get_width()/2, v+2, f"{int(v)}",
                  ha="center", va="bottom", fontsize=8, fontweight="bold")
for rect, v in zip(sb2, [v9_b[2]]):
    ax_right.text(rect.get_x()+rect.get_width()/2, v+2, f"{int(v)}",
                  ha="center", va="bottom", fontsize=8, fontweight="bold")

ax_left.set_xticks(np.arange(3))
ax_left.set_xticklabels(cats)
ax_left.set_ylabel("Fraction of edges (%)")
ax_right.set_ylabel("Sign-flipped edge count", color="#b00020")
ax_right.tick_params(axis="y", labelcolor="#b00020")
ax_left.set_ylim(0, 110)
ax_right.set_ylim(0, max(v8_b[2]*1.3, 5))

# Legends
h1, l1 = ax_left.get_legend_handles_labels()
h2, l2 = ax_right.get_legend_handles_labels()
ax_left.legend(h1+h2, l1+l2, loc="upper left", fontsize=7)

flipped_by = pvs["v8_sign_flipped_by_cohort"]
flipped_franzosa = flipped_by.get("FRANZOSA_IBD_2019", 0)
axB.set_title("B. Pooled-vs-stratified audit: gating eliminates sign flips", loc="left")
axB.text(0.5, -0.28,
         f"Sign-flipped: {int(v8_b[2])} → {int(v9_b[2])}  "
         f"(all {flipped_franzosa} v8 flips in FRANZOSA)",
         transform=axB.transAxes, ha="center", fontsize=10, fontweight="bold",
         color="#b00020",
         bbox=dict(facecolor="#fff5f5", edgecolor="#b00020", boxstyle="round,pad=0.4"))

# ---------- Panel C: headline-edge survival ----------
tot = head["totals"]
cats_c = ["CRC × Bile acid\n(YAC+WANG)",
          "WANG ESRD ×\nButyrate",
          "FRANZOSA Lach ×\nHILIC (CD+UC)"]
v8_c = [tot["CRC_bile_acid_v8_total"],
        tot["WANG_butyrate_ESRD_v8"],
        tot["FRANZOSA_Lach_HILIC_v8_CD_UC"]]
v9_c = [tot["CRC_bile_acid_v9_total"],
        tot["WANG_butyrate_ESRD_v9"],
        tot["FRANZOSA_Lach_HILIC_v9_CD_UC"]]

x = np.arange(len(cats_c))
w = 0.36
# Replace zero with 0.5 for log-scale visibility, annotate true value
def _logsafe(v):
    return v if v > 0 else 0.5

b1 = axC.bar(x - w/2, [_logsafe(v) for v in v8_c], w, color="#bdbdbd",
             edgecolor="black", label="v8 (ungated)")
b2 = axC.bar(x + w/2, [_logsafe(v) for v in v9_c], w, color="#4363d8",
             edgecolor="black", label="v9 (gated)")
axC.set_yscale("log")
axC.set_xticks(x)
axC.set_xticklabels(cats_c)
axC.set_ylabel("Edge count (log scale)")
for rect, v in zip(b1, v8_c):
    axC.text(rect.get_x()+rect.get_width()/2, _logsafe(v)*1.10, f"{v}",
             ha="center", va="bottom", fontsize=8, fontweight="bold")
for rect, v in zip(b2, v9_c):
    axC.text(rect.get_x()+rect.get_width()/2, _logsafe(v)*1.10, f"{v}",
             ha="center", va="bottom", fontsize=8, fontweight="bold",
             color=("#2a7a2a" if v > 0 else "#b00020"))
axC.set_title("C. Headline-edge survival across three v8 claims", loc="left")
axC.legend(loc="upper right")
axC.set_ylim(0.3, max(max(v8_c), 1)*3)

# Arrow annotations of % drop
for i, (a, b) in enumerate(zip(v8_c, v9_c)):
    drop = 0 if a == 0 else 100*(a-b)/a
    axC.text(i, 0.45, f"−{drop:.0f}%", ha="center", fontsize=8, color="#b00020")

# ---------- Panel D: negative-edge fraction ----------
neg_v8 = ret["fraction_negative_edges_v8"].values
neg_v9 = ret["fraction_negative_edges_v9"].values

bp = axD.boxplot([neg_v8, neg_v9], positions=[1, 2], widths=0.5,
                 patch_artist=True, showfliers=False)
for patch, col in zip(bp["boxes"], ["#bdbdbd", "#4363d8"]):
    patch.set_facecolor(col); patch.set_edgecolor("black")
for med in bp["medians"]:
    med.set_color("black")

# strips
rng = np.random.default_rng(0)
for i, v in enumerate([neg_v8, neg_v9]):
    jitter = rng.uniform(-0.10, 0.10, size=len(v))
    axD.scatter(np.full(len(v), i+1) + jitter, v, s=25,
                color="black", alpha=0.55, edgecolor="white", linewidth=0.4, zorder=3)

# panel-weighted means: weight by edge count (n_v8_edges for v8;
# n_v9_gated_edges for v9), matching the spine + COOCC_REPORT 0.6295 -> 0.5935.
w_v8 = ret["n_v8_edges"].astype(float).values
w_v9 = ret["n_v9_gated_edges"].astype(float).values
wmean_v8 = float(np.sum(neg_v8 * w_v8) / np.sum(w_v8))
wmean_v9 = float(np.sum(neg_v9 * w_v9) / np.sum(w_v9))
axD.set_xticks([1, 2])
axD.set_xticklabels(["v8 (ungated)", "v9 (gated)"])
axD.set_ylabel("Fraction of negative edges per stratum")
axD.set_title("D. Negative-edge fraction across 23 strata", loc="left")
axD.text(0.5, -0.20,
         f"edge-weighted panel mean: {wmean_v8:.4f} → {wmean_v9:.4f}",
         transform=axD.transAxes, ha="center", fontsize=9, fontweight="bold",
         bbox=dict(facecolor="#f5f5f5", edgecolor="#888", boxstyle="round,pad=0.4"))
axD.set_ylim(0, 1.05)

fig.suptitle("Figure 12 — Co-occurrence-gated edge audit eliminates sign-flipped and false-positive edges",
             fontsize=12, fontweight="bold", y=1.00)

out_stem = OUT / "fig12_cooccurrence_audit"
fig.savefig(str(out_stem) + ".pdf")
fig.savefig(str(out_stem) + ".png", dpi=300)
plt.close(fig)
print(f"Wrote {out_stem}.pdf and .png")
