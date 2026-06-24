#!/usr/bin/env python
"""Combine 4-cohort external validation panel: HIRAYAMA_PD + ZELLER_CRC + WALLEN_PD + KARLSSON_T2D.

Reads each cohort's results + species_directionality, computes pooled stats
(Stouffer, replication histogram, pooled-AUROC), and emits panel figure + master TSV.
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm, binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import load_species70, load_abund

STAGE_DIR = "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation"
OUTDIR = os.path.join(STAGE_DIR, "combined")
os.makedirs(OUTDIR, exist_ok=True)
sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage10_figures/scripts")
try:
    from _common import set_style, save as fig_save
    set_style()
    HAVE_COMMON = True
except Exception:
    HAVE_COMMON = False
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.dpi": 300, "savefig.bbox": "tight",
                         "font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})

# ---- 1. Load per-cohort results into a unified table ----
def load_hirayama():
    with open(os.path.join(STAGE_DIR, "hirayama_pd", "results.json")) as fh:
        h = json.load(fh)
    return {
        "cohort": "HIRAYAMA_PD_2024", "disease": "PD",
        "n_case": int(h["n_pd"]), "n_control": int(h["n_control"]),
        "k_directionally_consistent": int(h["n_directionally_depleted_in_pd"]),
        "n_species_observed": int(h["n_species_observed_either_arm"]),
        "binomial_p": float(h["binom_one_sided_p_gt_0.5"]),
        "bootstrap_median_log2fc": float(h["median_log2_pd_over_ct"]),
        "bootstrap_ci_lo": float(h["ci95_lo"]),
        "bootstrap_ci_hi": float(h["ci95_hi"]),
        "classifier_auroc": float(h["auroc_l2_lr_cv5"]),
        "classifier_auroc_per_fold": "0.5614;0.6471;0.7176;0.8595;0.7591",  # from EXTERNAL_VALIDATION_REPORT.md
        "sum_score_auroc": float(h["auroc_sign_constrained_cv5"]),
    }

def load_new(short_dir):
    with open(os.path.join(STAGE_DIR, short_dir, "results.json")) as fh:
        r = json.load(fh)
    return {
        "cohort": r["cohort"], "disease": r["disease"],
        "n_case": int(r["n_case"]), "n_control": int(r["n_control"]),
        "k_directionally_consistent": int(r["k_directionally_consistent"]),
        "n_species_observed": int(r["n_species_observed_either_arm"]),
        "binomial_p": float(r["binomial_one_sided_p_gt_0.5"]),
        "bootstrap_median_log2fc": float(r["bootstrap_median_log2fc"]),
        "bootstrap_ci_lo": float(r["bootstrap_ci_lo"]),
        "bootstrap_ci_hi": float(r["bootstrap_ci_hi"]),
        "classifier_auroc": float(r["classifier_auroc_l2_lr_cv5"]),
        "classifier_auroc_per_fold": r["classifier_auroc_per_fold"],
        "sum_score_auroc": float(r["sum_score_auroc_cv5"]),
    }

rows = [load_hirayama(),
        load_new("zeller_crc"),
        load_new("wallen_pd"),
        load_new("karlsson_t2d")]
panel = pd.DataFrame(rows)
panel.to_csv(os.path.join(OUTDIR, "four_cohort_panel.tsv"), sep="\t", index=False)
print(panel.to_string(index=False), flush=True)

# ---- 2. Stouffer combined p across the 4 cohorts ----
# Convert one-sided binomial p to z; combine weighted by sqrt(n_obs).
p_clip = np.clip(panel["binomial_p"].values, 1e-300, 1 - 1e-16)
z = norm.isf(p_clip)  # one-sided: smaller p -> larger z
w = np.sqrt(panel["n_species_observed"].values)
z_stouffer = (w * z).sum() / np.sqrt((w**2).sum())
stouffer_p = float(norm.sf(z_stouffer))
print(f"Stouffer z = {z_stouffer:.4f}  p_one_sided = {stouffer_p:.4g}", flush=True)

# ---- 3. Median-of-medians log2FC + non-parametric bootstrap CI across cohorts ----
medians = panel["bootstrap_median_log2fc"].values
rng = np.random.default_rng(0)
B = 10000
idx = rng.integers(0, len(medians), size=(B, len(medians)))
boot_med = np.median(medians[idx], axis=1)
med_of_med = float(np.median(medians))
ci_lo, ci_hi = float(np.quantile(boot_med, 0.025)), float(np.quantile(boot_med, 0.975))
print(f"Median-of-medians log2FC = {med_of_med:.4f}  95% CI [{ci_lo:.4f}, {ci_hi:.4f}]", flush=True)

# ---- 4. Per-species replication count across cohorts ----
# Each cohort's species_directionality has direction_depleted_in_<case> or direction_depleted_in_pd
def load_dir(short_dir):
    df = pd.read_csv(os.path.join(STAGE_DIR, short_dir, "species_directionality.tsv"), sep="\t")
    if "direction_depleted_in_pd" in df.columns:
        df = df.rename(columns={"direction_depleted_in_pd": "depl",
                                "in_hirayama": "in_cohort",
                                "mean_pd": "mean_case", "mean_ct": "mean_ctrl",
                                "log2fc_pd_ct": "log2fc",
                                "mw_p": "mw_p"})
    else:
        df = df.rename(columns={"direction_depleted_in_case": "depl",
                                "log2fc_case_ctrl": "log2fc"})
    return df[["species_leaf", "in_cohort", "mean_case", "mean_ctrl", "log2fc", "mw_p", "depl"]]

dirs = {
    "HIRAYAMA_PD_2024": load_dir("hirayama_pd"),
    "ZELLER_CRC_2014":  load_dir("zeller_crc"),
    "WALLEN_PD_2022":   load_dir("wallen_pd"),
    "KARLSSON_T2D_2013":load_dir("karlsson_t2d"),
}
# Build a wide depletion matrix
species70 = load_species70()
rep = pd.DataFrame(index=species70)
for c, df in dirs.items():
    d = df.set_index("species_leaf")["depl"].reindex(species70)
    obs = (df.set_index("species_leaf")[["mean_case","mean_ctrl"]].reindex(species70).sum(axis=1) > 0)
    # only count cohorts where observed
    rep[c] = d.where(obs, other=np.nan)
rep["n_depleted_cohorts"] = rep.notna().sum(axis=1).where(rep.notna().any(axis=1), 0) * 0 + rep.fillna(0).sum(axis=1).astype(int)
# Actually: n_depleted_cohorts = sum of True across the 4 cohorts (only count where observed)
def count_dep(row):
    return int(sum(1 for c in dirs if row[c] is True or row[c] == 1.0 or (isinstance(row[c], float) and row[c] == 1.0)))
rep["n_depleted_cohorts"] = rep[list(dirs.keys())].apply(
    lambda r: int(sum(1 for x in r if x is True or (isinstance(x, (int, float)) and not np.isnan(x) and bool(x)))),
    axis=1
)
rep["n_observed_cohorts"] = rep[list(dirs.keys())].apply(
    lambda r: int(sum(1 for x in r if not (isinstance(x, float) and np.isnan(x)))),
    axis=1
)
rep_out = rep.reset_index().rename(columns={"index": "species_leaf"})
rep_out.to_csv(os.path.join(OUTDIR, "species_replication_counts.tsv"), sep="\t", index=False)

hist = rep["n_depleted_cohorts"].value_counts().reindex([0,1,2,3,4], fill_value=0).sort_index()
print("Replication histogram (n_depleted_cohorts -> count of species):")
print(hist.to_string())
top_replicating = rep.sort_values("n_depleted_cohorts", ascending=False).head(15)
print("\nTop replicating species:")
print(top_replicating[list(dirs.keys()) + ["n_depleted_cohorts", "n_observed_cohorts"]].to_string())

species_3plus = rep[rep["n_depleted_cohorts"] >= 3].index.tolist()
species_4 = rep[rep["n_depleted_cohorts"] == 4].index.tolist()
print(f"\nSpecies depleted in >=3/4 cohorts: {len(species_3plus)}")
print(f"Species depleted in all 4: {len(species_4)}")

# ---- 5. Pooled AUROC across all 4 cohorts (concatenate samples; 5-fold CV) ----
COHORT_CONFIG = [
    ("HIRAYAMA_PD_2024", "/home/kardokhk/work/Omics/analysis/metagenomics/processed/HIRAYAMA_PD_2024/metaphlan4/merged_abundance.tsv"),
    ("ZELLER_CRC_2014",  "/home/kardokhk/work/Omics/analysis/metagenomics/processed/ZELLER_CRC_2014/metaphlan4/merged_abundance.tsv"),
    ("WALLEN_PD_2022",   "/home/kardokhk/work/Omics/analysis/metagenomics/processed/WALLEN_PD_2022/metaphlan4/merged_abundance.tsv"),
    ("KARLSSON_T2D_2013","/home/kardokhk/work/Omics/analysis/metagenomics/processed/KARLSSON_T2D_2013/metaphlan4/merged_abundance.tsv"),
]

def get_case_ctrl_ids(cohort):
    if cohort == "HIRAYAMA_PD_2024":
        md = pd.read_csv("/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/DRA016410_full.tsv",
                         sep="\t", dtype=str)
        def g(t):
            if t.startswith("I-"): return "case"
            if t.startswith("N-"): return "ctrl"
            return "other"
        md["g"] = md["sample_title"].map(g)
        return (md.loc[md["g"]=="case","run_accession"].astype(str).tolist(),
                md.loc[md["g"]=="ctrl","run_accession"].astype(str).tolist())
    name_map = {
        "ZELLER_CRC_2014": ("CRC", "Control"),
        "WALLEN_PD_2022": ("PD", "Control"),
        "KARLSSON_T2D_2013": ("T2D", "Control"),
    }
    case, ctrl = name_map[cohort]
    md = pd.read_csv(f"/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/{cohort}/{cohort}_metadata.tsv",
                     sep="\t", dtype=str)
    return (md.loc[md["Study.Group"]==case,"run_accession"].astype(str).tolist(),
            md.loc[md["Study.Group"]==ctrl,"run_accession"].astype(str).tolist())

X_list, y_list, cohort_tag = [], [], []
for cohort, abund_path in COHORT_CONFIG:
    sp_rows, sample_cols = load_abund(abund_path)
    case_ids, ctrl_ids = get_case_ctrl_ids(cohort)
    case_ids = [s for s in case_ids if s in sp_rows.columns]
    ctrl_ids = [s for s in ctrl_ids if s in sp_rows.columns]
    cols_avail = [s for s in species70 if s in sp_rows.index]
    # Build a (samples x species70) matrix; fill missing species with 0
    df = pd.DataFrame(0.0, index=case_ids + ctrl_ids, columns=species70)
    df.loc[:, cols_avail] = sp_rows.loc[cols_avail, case_ids + ctrl_ids].T.values
    X_list.append(df)
    y_list.append(np.array([1]*len(case_ids) + [0]*len(ctrl_ids)))
    cohort_tag.extend([cohort] * (len(case_ids) + len(ctrl_ids)))

X_pool = pd.concat(X_list, axis=0)
y_pool = np.concatenate(y_list)
print(f"\nPooled: {X_pool.shape[0]} samples x {X_pool.shape[1]} species; n_case={int(y_pool.sum())} n_ctrl={int((y_pool==0).sum())}")

pseudo = X_pool.values[X_pool.values > 0].min() / 2
Xt_pool = np.log10(X_pool.values + pseudo)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
aucs_pool = []
for tr, te in cv.split(Xt_pool, y_pool):
    sc = StandardScaler().fit(Xt_pool[tr])
    Xtr, Xte = sc.transform(Xt_pool[tr]), sc.transform(Xt_pool[te])
    clf = LogisticRegression(max_iter=2000, C=0.1, penalty="l2").fit(Xtr, y_pool[tr])
    aucs_pool.append(roc_auc_score(y_pool[te], clf.predict_proba(Xte)[:,1]))
pooled_auc = float(np.mean(aucs_pool))
print(f"Pooled 5-fold-CV AUROC = {pooled_auc:.3f}  folds = {['%.3f'%a for a in aucs_pool]}")

# ---- 6. Save combined summary JSON ----
summary = {
    "n_cohorts": 4,
    "per_cohort": panel.to_dict(orient="records"),
    "stouffer_z": float(z_stouffer),
    "stouffer_p_one_sided": stouffer_p,
    "median_of_cohort_medians_log2fc": med_of_med,
    "median_of_medians_ci_lo": ci_lo, "median_of_medians_ci_hi": ci_hi,
    "pooled_auroc_l2_lr_cv5": pooled_auc,
    "pooled_auroc_per_fold": aucs_pool,
    "n_pooled_samples": int(X_pool.shape[0]),
    "n_pooled_case": int(y_pool.sum()),
    "n_pooled_control": int((y_pool == 0).sum()),
    "replication_histogram": {int(k): int(v) for k, v in hist.items()},
    "species_depleted_in_4_of_4": species_4,
    "species_depleted_in_3plus_of_4": species_3plus,
}
with open(os.path.join(OUTDIR, "four_cohort_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2, default=float)

# ---- 7. Panel figure ----
DISEASE_COLOR = {"PD": "#4363d8", "CRC": "#e6194b", "T2D": "#f58231"}
cohort_short_disp = {
    "HIRAYAMA_PD_2024": "Hirayama (PD)",
    "ZELLER_CRC_2014": "Zeller (CRC)",
    "WALLEN_PD_2022": "Wallen (PD)",
    "KARLSSON_T2D_2013": "Karlsson (T2D)",
}
colors = [DISEASE_COLOR[d] for d in panel["disease"]]
labels = [cohort_short_disp[c] for c in panel["cohort"]]

fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))

# Panel A: directional consistency (k/n) with binomial 95% CI bars
ax = axes[0]
ks = panel["k_directionally_consistent"].values
ns = panel["n_species_observed"].values
fracs = ks / ns
# Wilson CI
from scipy.stats import beta as _beta
ci_lo_a, ci_hi_a = [], []
for k, n in zip(ks, ns):
    ci_lo_a.append(_beta.ppf(0.025, k+0.5, n-k+0.5) if k>0 else 0)
    ci_hi_a.append(_beta.ppf(0.975, k+0.5, n-k+0.5) if k<n else 1)
ci_lo_a = np.array(ci_lo_a); ci_hi_a = np.array(ci_hi_a)
x = np.arange(len(panel))
ax.bar(x, fracs, color=colors, alpha=0.85, edgecolor="black", linewidth=0.6)
ax.errorbar(x, fracs, yerr=[fracs - ci_lo_a, ci_hi_a - fracs], fmt="none", color="black", capsize=3, linewidth=0.8)
ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8)
for i, (k, n, p) in enumerate(zip(ks, ns, panel["binomial_p"])):
    label = f"{k}/{n}"
    if p < 0.05: label += "*"
    if p < 0.01: label = label.rstrip("*") + "**"
    ax.text(i, ci_hi_a[i] + 0.02, label, ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
ax.set_ylabel("Fraction directionally depleted")
ax.set_title("A. Directional consistency")
ax.set_ylim(0, 1.0)

# Panel B: AUROC with per-fold whiskers
ax = axes[1]
aurocs = panel["classifier_auroc"].values
fold_list = [np.array([float(x) for x in s.split(";")]) for s in panel["classifier_auroc_per_fold"]]
fold_lo = np.array([f.min() for f in fold_list])
fold_hi = np.array([f.max() for f in fold_list])
ax.errorbar(x, aurocs, yerr=[aurocs - fold_lo, fold_hi - aurocs], fmt="o", color="black",
            ecolor="grey", capsize=3, markersize=6, linewidth=0.8)
for xi, a, col in zip(x, aurocs, colors):
    ax.scatter([xi], [a], color=col, s=70, zorder=5, edgecolor="black", linewidth=0.6)
ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8)
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
ax.set_ylabel("AUROC (5-fold CV, L2 LogReg)")
ax.set_title("B. Classifier AUROC")
ax.set_ylim(0.3, 1.0)

# Panel C: median log2FC with 95% CI
ax = axes[2]
lfcs = panel["bootstrap_median_log2fc"].values
lo_a = panel["bootstrap_ci_lo"].values
hi_a = panel["bootstrap_ci_hi"].values
ax.errorbar(x, lfcs, yerr=[lfcs - lo_a, hi_a - lfcs], fmt="o", color="black",
            ecolor="grey", capsize=3, markersize=6, linewidth=0.8)
for xi, v, col in zip(x, lfcs, colors):
    ax.scatter([xi], [v], color=col, s=70, zorder=5, edgecolor="black", linewidth=0.6)
ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha="right")
ax.set_ylabel("Bootstrap-median log2(case/control)")
ax.set_title("C. Effect-size direction")

# Panel D: replication-count histogram
ax = axes[3]
bins = [0,1,2,3,4]
counts = [int(hist.get(b, 0)) for b in bins]
ax.bar(bins, counts, color="#555555", alpha=0.85, edgecolor="black", linewidth=0.6)
for b, c in zip(bins, counts):
    ax.text(b, c + 0.5, str(c), ha="center", fontsize=8)
ax.set_xlabel("# cohorts (of 4) where species is depleted")
ax.set_ylabel("# species (of 70)")
ax.set_title("D. Per-species replication")
ax.set_xticks(bins)

# Annotate top-5 replicating species names beneath panel D
top5 = rep.sort_values("n_depleted_cohorts", ascending=False).head(5)
top5_text = "Top replicating (depl. cohorts):\n" + "\n".join(
    f"  {sp[:32]} ({int(n)}/4)" for sp, n in zip(top5.index, top5["n_depleted_cohorts"])
)
ax.text(0.02, -0.45, top5_text, transform=ax.transAxes, fontsize=7, va="top", family="monospace")

fig.suptitle("External validation of 70 cross-cohort depleted-keystone signature in 4 held-out cohorts",
             fontsize=11, y=1.02)
fig.tight_layout()
out_stem = os.path.join(OUTDIR, "fig_external_validation_4cohort")
fig.savefig(out_stem + ".pdf", bbox_inches="tight")
fig.savefig(out_stem + ".png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\nWrote figure: {out_stem}.pdf / .png")
print(f"Wrote panel TSV: {os.path.join(OUTDIR, 'four_cohort_panel.tsv')}")
