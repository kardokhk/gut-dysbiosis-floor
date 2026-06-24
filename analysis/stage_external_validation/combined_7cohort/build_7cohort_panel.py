#!/usr/bin/env python
"""Combined 7-cohort external-validation meta-analysis.

Outputs:
  stouffer.tsv             per-species Stouffer combined Z + p (one-sided depletion)
  sum_depletion_panel.tsv  per-sample sum-depletion scores across 7 cohorts (long form)
  replication_hist.tsv     histogram of (n cohorts where depleted) over 70 species
  fig_external_validation_7cohort.pdf/.png
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import load_species70

STAGE = "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation"
OUT = os.path.join(STAGE, "combined_7cohort")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
                     "font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

COHORTS = [
    ("hirayama_pd",  "Hirayama (PD)",  "#4363d8", "PD"),
    ("zeller_crc",   "Zeller (CRC)",   "#e6194b", "CRC"),
    ("wallen_pd",    "Wallen (PD)",    "#5599ff", "PD"),
    ("karlsson_t2d", "Karlsson (T2D)", "#f58231", "T2D"),
    ("heq_cd",       "HeQ (pCD)",      "#3cb44b", "pCD"),
    ("imsms_ms",     "iMSMS (MS)",     "#911eb4", "MS"),
    ("zhuf_scz",     "ZhuF (SCZ)",     "#46f0f0", "SCZ"),
]

species70 = load_species70()

# ---- 1. Stouffer combined Z per species (one-sided: smaller p for depleted case mean < ctrl) ----
def signed_pvalue_one_sided_depletion(row):
    """Convert two-sided MW p to one-sided p for depletion (lower in case).
       p_one_sided_dep = p/2 if depleted else 1-p/2.
    """
    p = row["mw_p"]
    if pd.isna(p): return np.nan
    if bool(row["direction_depleted_in_case"]):
        return p / 2.0
    return 1.0 - p / 2.0

# Load per-cohort directionality (normalized)
per_cohort = {}
for short, disp, color, dis in COHORTS:
    df = pd.read_csv(os.path.join(STAGE, short, "per_species_stats.tsv"), sep="\t")
    df["p_one_sided_dep"] = df.apply(signed_pvalue_one_sided_depletion, axis=1)
    per_cohort[short] = df.set_index("species_leaf")

stouffer_rows = []
sample_size_proxy = {short: 1.0 for short, *_ in COHORTS}  # equal weights
for sp in species70:
    zs, ws, lfcs, dep_flags, p_obs = [], [], [], [], 0
    for short, *_ in COHORTS:
        df = per_cohort[short]
        if sp not in df.index: continue
        row = df.loc[sp]
        if pd.isna(row["mw_p"]) or pd.isna(row["log2fc_case_ctrl"]):
            continue
        p = float(np.clip(row["p_one_sided_dep"], 1e-300, 1 - 1e-16))
        zs.append(norm.isf(p))   # smaller p (more depleted) -> larger +z
        ws.append(1.0)            # equal weights
        lfcs.append(float(row["log2fc_case_ctrl"]))
        if bool(row["direction_depleted_in_case"]):
            dep_flags.append(short)
        p_obs += 1
    if len(zs) == 0:
        stouffer_rows.append({"species_leaf": sp, "n_cohorts_obs": 0,
                              "stouffer_z": np.nan, "stouffer_p_one_sided_dep": np.nan,
                              "n_depleted_cohorts": 0, "median_log2fc": np.nan})
        continue
    z_st = (np.array(ws) * np.array(zs)).sum() / np.sqrt((np.array(ws)**2).sum())
    p_st = float(norm.sf(z_st))
    stouffer_rows.append({"species_leaf": sp, "n_cohorts_obs": p_obs,
                          "stouffer_z": float(z_st), "stouffer_p_one_sided_dep": p_st,
                          "n_depleted_cohorts": len(dep_flags),
                          "depleted_in": ";".join(dep_flags),
                          "median_log2fc": float(np.median(lfcs))})

stouffer = pd.DataFrame(stouffer_rows).sort_values("stouffer_z", ascending=False)
# BH-FDR on the species with valid stouffer p
from scipy.stats import false_discovery_control
mask = stouffer["stouffer_p_one_sided_dep"].notna()
stouffer["stouffer_fdr_bh"] = np.nan
stouffer.loc[mask, "stouffer_fdr_bh"] = false_discovery_control(stouffer.loc[mask, "stouffer_p_one_sided_dep"].values, method="bh")
stouffer.to_csv(os.path.join(OUT, "stouffer.tsv"), sep="\t", index=False)
print(f"Stouffer: top species z={stouffer.iloc[0]['species_leaf']} z={stouffer.iloc[0]['stouffer_z']:.2f} p={stouffer.iloc[0]['stouffer_p_one_sided_dep']:.2e}")
print(f"Species with Stouffer FDR <= 0.10: {(stouffer['stouffer_fdr_bh'] <= 0.10).sum()}")
print(f"Species with Stouffer FDR <= 0.05: {(stouffer['stouffer_fdr_bh'] <= 0.05).sum()}")

# ---- 2. replication histogram ----
hist = stouffer["n_depleted_cohorts"].value_counts().reindex(range(0,8), fill_value=0).sort_index()
hist_df = pd.DataFrame({"n_depleted_cohorts": hist.index, "n_species": hist.values})
hist_df.to_csv(os.path.join(OUT, "replication_hist.tsv"), sep="\t", index=False)
print("\nReplication histogram (out of 7 cohorts):")
print(hist_df.to_string(index=False))
peak = int(hist_df.iloc[hist_df["n_species"].values.argmax()]["n_depleted_cohorts"])
print(f"Peak bucket: {peak}/7")

# ---- 3. sum-depletion-score panel ----
panel_rows = []
for short, disp, color, dis in COHORTS:
    sds = pd.read_csv(os.path.join(STAGE, short, "sum_depletion_score.tsv"), sep="\t", dtype={"Sample": str})
    sds["cohort"] = short
    sds["cohort_display"] = disp
    sds["disease"] = dis
    panel_rows.append(sds)
panel = pd.concat(panel_rows, ignore_index=True)
panel.to_csv(os.path.join(OUT, "sum_depletion_panel.tsv"), sep="\t", index=False)

# ---- 4. Figure: 3 panels (Stouffer manhattan-ish; sum-depletion violins; replication histogram) ----
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.4, wspace=0.25)

# Panel A: per-cohort sum-depletion violin (7 side-by-side)
ax = fig.add_subplot(gs[0, :])
pos = 0
labels, label_pos = [], []
for short, disp, color, dis in COHORTS:
    sub = panel[panel["cohort"] == short]
    ctrl = sub[sub["group"]=="ctrl"]["sum_depletion_score"].values
    case = sub[sub["group"]=="case"]["sum_depletion_score"].values
    p1 = ax.violinplot([ctrl], positions=[pos], widths=0.7, showmedians=True)
    for b in p1["bodies"]: b.set_facecolor("#bbbbbb"); b.set_alpha(0.7); b.set_edgecolor("black")
    p2 = ax.violinplot([case], positions=[pos+0.9], widths=0.7, showmedians=True)
    for b in p2["bodies"]: b.set_facecolor(color); b.set_alpha(0.85); b.set_edgecolor("black")
    labels.append(disp); label_pos.append(pos + 0.45)
    pos += 2.4
ax.set_xticks(label_pos); ax.set_xticklabels(labels, rotation=20, ha="right")
ax.set_ylabel("Sum-depletion score\n(higher = more depleted)")
ax.set_title("A. Per-cohort sum-depletion score (Control = grey, Case = colored)")

# Panel B: replication histogram
ax = fig.add_subplot(gs[1, 0])
ax.bar(hist_df["n_depleted_cohorts"], hist_df["n_species"], color="#555555",
       edgecolor="black", linewidth=0.6, alpha=0.85)
for x, c in zip(hist_df["n_depleted_cohorts"], hist_df["n_species"]):
    ax.text(x, c + 0.5, str(int(c)), ha="center", fontsize=8)
ax.set_xlabel("# cohorts (of 7) where species is depleted")
ax.set_ylabel("# species (of 70)")
ax.set_title(f"B. Per-species replication (peak = {peak}/7)")
ax.set_xticks(range(0,8))

# Panel C: Stouffer Z volcano (z vs -log10 p)
ax = fig.add_subplot(gs[1, 1])
sx = stouffer.dropna(subset=["stouffer_z", "stouffer_p_one_sided_dep"])
ax.scatter(sx["stouffer_z"], -np.log10(sx["stouffer_p_one_sided_dep"].clip(lower=1e-30)),
           s=18, c=sx["n_depleted_cohorts"], cmap="viridis", edgecolor="black", linewidth=0.3)
cb = plt.colorbar(ax.collections[0], ax=ax, shrink=0.8, label="# cohorts depleted")
ax.axvline(0, color="grey", linestyle="--", linewidth=0.6)
ax.axhline(-np.log10(0.05), color="red", linestyle=":", linewidth=0.6, alpha=0.6)
ax.set_xlabel("Stouffer combined Z (depletion)")
ax.set_ylabel("-log10(one-sided p)")
ax.set_title("C. Stouffer combined depletion across 7 cohorts")

fig.suptitle("External validation of 70-species depleted-keystone signature in 7 held-out cohorts",
             fontsize=12, y=0.995)
out_stem = os.path.join(OUT, "fig_external_validation_7cohort")
fig.savefig(out_stem + ".pdf", bbox_inches="tight")
fig.savefig(out_stem + ".png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\nWrote: {out_stem}.pdf/.png")

# also dump panel-level summary JSON
overall_z = float(stouffer["stouffer_z"].mean()) if stouffer["stouffer_z"].notna().any() else np.nan
# Whole-panel Stouffer across (species x cohorts) - report median z and number of species with positive z
n_pos_z = int((stouffer["stouffer_z"] > 0).sum())
median_z = float(stouffer["stouffer_z"].median())
print(f"Species with positive Stouffer Z (depleted in panel): {n_pos_z}/70")
print(f"Median Stouffer Z across 70 species: {median_z:.3f}")

# Panel-level Stouffer combining one-sided binomial p's across cohorts (depletion direction)
panel_z = []
panel_w = []
panel_sum = []
for short, disp, color, dis in COHORTS:
    with open(os.path.join(STAGE, short, "summary.json")) as fh:
        r = json.load(fh)
    p = float(np.clip(r.get("binomial_one_sided_p_gt_0.5") or r.get("binom_one_sided_p_gt_0.5"),
                      1e-300, 1 - 1e-16))
    n = int(r.get("n_species_observed_either_arm") or r.get("n_species_observed_either_arm", 0))
    panel_z.append(norm.isf(p))
    panel_w.append(np.sqrt(n))
    panel_sum.append({"cohort": short, "binomial_p": p, "n_obs": n, "z": float(norm.isf(p))})
panel_z = np.array(panel_z); panel_w = np.array(panel_w)
z_panel = float((panel_w * panel_z).sum() / np.sqrt((panel_w**2).sum()))
p_panel = float(norm.sf(z_panel))
print(f"\nPanel-level Stouffer (cohort-level binomial direction tests, n-weighted): z={z_panel:.3f}  p_one_sided={p_panel:.4g}")

summary = {
    "n_cohorts": 7,
    "cohorts": [c[0] for c in COHORTS],
    "panel_stouffer_z_cohort_binomial": z_panel,
    "panel_stouffer_p_cohort_binomial_one_sided": p_panel,
    "per_cohort_binomial": panel_sum,
    "n_species_positive_stouffer_z": n_pos_z,
    "median_stouffer_z_70species": median_z,
    "n_species_fdr10": int((stouffer["stouffer_fdr_bh"] <= 0.10).sum()),
    "n_species_fdr05": int((stouffer["stouffer_fdr_bh"] <= 0.05).sum()),
    "replication_histogram": hist_df.set_index("n_depleted_cohorts")["n_species"].to_dict(),
    "peak_bucket_n_depleted_cohorts": peak,
}
with open(os.path.join(OUT, "summary_7cohort.json"), "w") as fh:
    json.dump(summary, fh, indent=2, default=float)
print("Wrote summary_7cohort.json")
