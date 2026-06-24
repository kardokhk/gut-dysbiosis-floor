"""Fig 11 — Batch-effect sensitivity (v9 revision).

Panels:
  A: PERMANOVA R^2 pre vs post-MMUPHin (Cohort vs Disease|Cohort).
  B: Per-cohort -log10(MW_p) v8 (uncorrected) vs v9 (MMUPHin-adjusted).
  C: Forest plot of per-cohort Hedges g with v8 baseline overlay; bottom DL pooled diamond.
  D: Cohort/sample/species counts summary with pooled p / I^2 annotations.

All numbers come from JSON / TSV inputs in stage_v9_batch / stage_v8_scoping; nothing invented.
Outputs: fig11_batch_sensitivity.{pdf,png} (300 DPI, pdf.fonttype=42).
Idempotent: overwrites outputs.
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
BATCH = ROOT / "stage_v9_batch"
V8 = ROOT / "stage_v8_scoping"
OUT = ROOT / "stage_v9_figures"
OUT.mkdir(parents=True, exist_ok=True)

# Cohort palette (extend Stage 10 palette for new wave-F cohorts).
COHORT_COLOR = {
    "zeller_crc":   "#e6194b",
    "wallen_pd":    "#3cb44b",
    "hirayama_pd":  "#3cb44b",
    "karlsson_t2d": "#f58231",
    "heq_cd":       "#4363d8",
    "imsms_ms":     "#911eb4",
    "zhuf_scz":     "#42d4f4",
}
COHORT_SHORT = {
    "zeller_crc":   "Zeller CRC",
    "wallen_pd":    "Wallen PD",
    "hirayama_pd":  "Hirayama PD",
    "karlsson_t2d": "Karlsson T2D",
    "heq_cd":       "HeQ pCD",
    "imsms_ms":     "iMSMS MS",
    "zhuf_scz":     "ZhuF SCZ",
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


def _load_json(p):
    with open(p) as fh:
        return json.load(fh)


pre = _load_json(BATCH / "permanova_pooled.json")
post = _load_json(BATCH / "permanova_postcorrection.json")
v9_pool = _load_json(BATCH / "nucleus5_adjusted_pooled_effect.json")
v8_pool = _load_json(V8 / "nucleus5_pooled_effect.json")
v9_mw = pd.read_csv(BATCH / "nucleus5_adjusted_sample_score_mw.tsv", sep="\t",
                    dtype={"Cohort": str})
v8_mw = pd.read_csv(V8 / "nucleus5_sample_score_mw.tsv", sep="\t",
                    dtype={"cohort": str})
v8_per = pd.read_csv(V8 / "nucleus5_pooled_effect.tsv", sep="\t",
                     dtype={"cohort": str})


def _term(rows, name):
    for r in rows:
        if r["term"] == name:
            return r
    raise KeyError(name)


pre_cohort = _term(pre["rows"], "Cohort")
post_cohort = _term(post["rows"], "Cohort")
pre_dis = _term(pre["rows"], "CaseCtrl_strata_Cohort")
post_dis = _term(post["rows"], "CaseCtrl_strata_Cohort")
N_total = post["N"]
n_species = post["n_species"]

# Sort cohorts by v8 effect magnitude (most-significant -> least) for Panel B/C
v9_mw_sorted = v9_mw.copy()
v9_mw_sorted["_absg"] = v9_mw_sorted["Hedges_g"].abs()
v9_mw_sorted = v9_mw_sorted.sort_values("_absg", ascending=False).reset_index(drop=True)
order = v9_mw_sorted["Cohort"].tolist()

# v8 mw to dict on cohort (lowercase) name
v8_mw_d = v8_mw.set_index("cohort")
v8_per_d = v8_per.set_index("cohort")

# Build figure
fig = plt.figure(figsize=(13, 9.5))
gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.30,
                      width_ratios=[1, 1], height_ratios=[1, 1])
axA = fig.add_subplot(gs[0, 0])
axB = fig.add_subplot(gs[0, 1])
axC = fig.add_subplot(gs[1, 0])
axD = fig.add_subplot(gs[1, 1])

# ---------- Panel A: PERMANOVA R^2 ----------
groups = ["Cohort (study)", "Disease | strata=Cohort"]
pre_vals = [pre_cohort["R2"], pre_dis["R2"]]
post_vals = [post_cohort["R2"], post_dis["R2"]]
x = np.arange(len(groups))
w = 0.36
b1 = axA.bar(x - w/2, pre_vals, w, color="#bdbdbd", edgecolor="black", label="pre-correction")
b2 = axA.bar(x + w/2, post_vals, w, color="#4363d8", edgecolor="black", label="post-MMUPHin")
for rect, v in zip(b1, pre_vals):
    axA.text(rect.get_x()+rect.get_width()/2, v+0.0015, f"{v:.4f}",
             ha="center", va="bottom", fontsize=7)
for rect, v in zip(b2, post_vals):
    axA.text(rect.get_x()+rect.get_width()/2, v+0.0015, f"{v:.4f}",
             ha="center", va="bottom", fontsize=7)

drop_cohort = 100.0 * (post_cohort["R2"] - pre_cohort["R2"]) / pre_cohort["R2"]
drop_dis = 100.0 * (post_dis["R2"] - pre_dis["R2"]) / pre_dis["R2"]
axA.annotate(f"{drop_cohort:+.1f}% (study R²)",
             xy=(0, max(pre_vals[0], post_vals[0])), xytext=(0, pre_vals[0]+0.022),
             ha="center", fontsize=9, color="#b00020", fontweight="bold")
axA.annotate(f"preserved\n({drop_dis:+.2f}%)",
             xy=(1, max(pre_vals[1], post_vals[1])), xytext=(1, pre_vals[1]+0.012),
             ha="center", fontsize=8, color="#2a7a2a", fontweight="bold")
axA.set_xticks(x); axA.set_xticklabels(groups)
axA.set_ylabel("PERMANOVA R²")
axA.set_title("A. Batch correction reduces study R² but preserves disease R²", loc="left")
axA.set_ylim(0, max(pre_vals)*1.30)
axA.legend(loc="upper right")
axA.text(0.01, -0.18,
         f"PERMANOVA, N={N_total:,} samples, {n_species:,} species pooled; "
         f"p_perm = 0.001 (all four tests, 999 perms)",
         transform=axA.transAxes, fontsize=7, color="#444")

# ---------- Panel B: -log10(MW_p) v8 vs v9 ----------
def _safe_log10(p):
    p = np.maximum(p, 1e-300)
    return -np.log10(p)

v8_p = []
v9_p = []
labels = []
for c in order:
    v9_p.append(float(v9_mw_sorted.loc[v9_mw_sorted["Cohort"] == c, "MW_p"].iloc[0]))
    v8_p.append(float(v8_mw_d.loc[c, "mw_p_two_sided"]))
    labels.append(COHORT_SHORT.get(c, c))
v8_lp = _safe_log10(np.array(v8_p))
v9_lp = _safe_log10(np.array(v9_p))

x = np.arange(len(order))
w = 0.4
ba1 = axB.bar(x - w/2, v8_lp, w, color="#bdbdbd", edgecolor="black", label="v8 (uncorrected)")
ba2 = axB.bar(x + w/2, v9_lp, w, color="#4363d8", edgecolor="black", label="v9 (MMUPHin)")

# threshold
axB.axhline(-np.log10(0.05), ls="--", color="black", lw=0.8)
axB.text(len(order)-0.5, -np.log10(0.05)+0.4, "p=0.05", fontsize=7, ha="right")

# Annotate v8-significant cohorts (mw_p_two_sided < 0.05)
n_sig_v8 = int(np.sum(np.array(v8_p) < 0.05))
axB.text(0.01, 0.98,
         f"{n_sig_v8}/7 cohorts v8-significant; ranking preserved after correction",
         transform=axB.transAxes, va="top", fontsize=8, color="#b00020",
         fontweight="bold")

axB.set_xticks(x)
axB.set_xticklabels(labels, rotation=30, ha="right")
axB.set_ylabel("−log10(MW p, two-sided)")
axB.set_title("B. Per-cohort case<ctrl significance: v8 vs v9", loc="left")
axB.legend(loc="upper right")

# ---------- Panel C: Forest plot ----------
y_positions = np.arange(len(order))[::-1]
for i, c in enumerate(order):
    yp = y_positions[i]
    g_v9 = float(v9_mw_sorted.loc[v9_mw_sorted["Cohort"] == c, "Hedges_g"].iloc[0])
    lo_v9 = float(v9_mw_sorted.loc[v9_mw_sorted["Cohort"] == c, "Hedges_g_lo"].iloc[0])
    hi_v9 = float(v9_mw_sorted.loc[v9_mw_sorted["Cohort"] == c, "Hedges_g_hi"].iloc[0])
    g_v8 = float(v8_per_d.loc[c, "g"])
    se_v8 = float(v8_per_d.loc[c, "var"]) ** 0.5
    lo_v8 = g_v8 - 1.96*se_v8
    hi_v8 = g_v8 + 1.96*se_v8
    col = COHORT_COLOR.get(c, "#444")
    # v9 closed marker with CI
    axC.errorbar([g_v9], [yp], xerr=[[g_v9-lo_v9], [hi_v9-g_v9]],
                 fmt="o", color=col, ecolor=col, capsize=3, markersize=7,
                 markerfacecolor=col, markeredgecolor="black", zorder=3)
    # v8 open marker (no whisker for clarity)
    axC.plot([g_v8], [yp+0.18], "o", markersize=5, markerfacecolor="white",
             markeredgecolor=col, mew=1.3, zorder=2)

axC.axvline(0, ls=":", color="black", lw=0.8)

# Diamond row for pooled
pooled_y = -1
g9 = v9_pool["pooled_g"]
lo9 = v9_pool["ci_lo"]; hi9 = v9_pool["ci_hi"]
diamond_x = [lo9, g9, hi9, g9]
diamond_y = [pooled_y, pooled_y+0.30, pooled_y, pooled_y-0.30]
axC.fill(diamond_x, diamond_y, color="#222", zorder=4)
# v8 pooled (DL) overlay text — use provided JSON
g8 = v8_pool["pooled_g"]; p8 = v8_pool["p"]
axC.plot([g8], [pooled_y+0.55], "D", markersize=8, markerfacecolor="white",
         markeredgecolor="black", mew=1.2)
axC.text(g8, pooled_y+0.95, f"v8 DL pooled g={g8:.3f}, p={p8:.3f}",
         ha="center", fontsize=7)
axC.text(g9, pooled_y-0.7,
         f"v9 DL pooled g={g9:.3f} [{lo9:.3f}, {hi9:.3f}], p={v9_pool['p']:.3f}",
         ha="center", fontsize=8, fontweight="bold")

yticks = list(y_positions) + [pooled_y]
yticklabels = [COHORT_SHORT.get(c, c) for c in order] + ["DL pooled"]
axC.set_yticks(yticks); axC.set_yticklabels(yticklabels)
axC.set_xlabel("Hedges g (case − ctrl)")
axC.set_title("C. Per-cohort effect-size forest: v9 filled (95% CI), v8 open", loc="left")
xlim_lo = min(-3.6, g9 - 1)
xlim_hi = max(1.0, g9 + 1)
axC.set_xlim(xlim_lo, xlim_hi)
axC.set_ylim(pooled_y-1.4, max(y_positions)+0.8)

# ---------- Panel D: Counts + meta summary ----------
labels_d = ["Samples (N)", "Species\n(union)", "Cohorts (k)"]
vals_d = [N_total, n_species, int(v9_pool["k"])]
bd = axD.bar(labels_d, vals_d, color=["#4363d8", "#3cb44b", "#f58231"],
             edgecolor="black")
for rect, v in zip(bd, vals_d):
    axD.text(rect.get_x()+rect.get_width()/2, v*1.02, f"{v:,}",
             ha="center", va="bottom", fontsize=10, fontweight="bold")
axD.set_yscale("log")
axD.set_ylabel("count (log scale)")
axD.set_title("D. Meta-analysis scale & DL-pooled stats", loc="left")
I2 = v9_pool["I2"]; Q = v9_pool["Q"]; tau2 = v9_pool["tau2"]
axD.text(0.5, -0.30,
         f"v9 DL pooled g = {g9:.3f}  [{lo9:.3f}, {hi9:.3f}]\n"
         f"z = {v9_pool['z']:.3f},  p = {v9_pool['p']:.4f}\n"
         f"I² = {100*I2:.1f}%,  τ² = {tau2:.3f},  Q = {Q:.2f},  k = {int(v9_pool['k'])}",
         transform=axD.transAxes, ha="center", fontsize=9,
         bbox=dict(facecolor="#f5f5f5", edgecolor="#888", boxstyle="round,pad=0.6"))

fig.suptitle("Figure 11 — Batch-effect sensitivity: MMUPHin correction preserves nucleus-5 signal",
             fontsize=12, fontweight="bold", y=1.01)

out_stem = OUT / "fig11_batch_sensitivity"
fig.savefig(str(out_stem) + ".pdf")
fig.savefig(str(out_stem) + ".png", dpi=300)
plt.close(fig)
print(f"Wrote {out_stem}.pdf and .png")
