#!/usr/bin/env python
"""Revised core consortium (>=4/7 validation cohorts) — Wave G.

Inputs:
  per_species_stats.tsv (7 cohorts, BH-FDR added)
  analysis/stage_external_validation/core_consortium/discovery_log2fc.tsv (6 discovery)
  analysis/stage_external_validation/core_consortium/core8_replication_summary.tsv (v5 consortium)
  analysis/stage8_meta/hack/hack_reference.tsv

Outputs:
  consortium.tsv             selected species + per-cohort log2fc + counts + HACK flag
  transitions_from_v5.tsv    survived/new/dropped vs v5 8-species
  hack_overlap.tsv           HACK intersection
  core_consortium_revised_heatmap.{pdf,png}   13-col heatmap (6 discovery + 7 validation)
  core_consortium_revised_forest.{pdf,png}    DerSimonian-Laird pooled across 7 validation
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
OUT = os.path.join(STAGE, "core_consortium_revised")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
                     "font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

# Validation cohorts (7) - column order for the heatmap
VAL_COHORTS = [
    ("hirayama_pd",  "Hirayama (PD)"),
    ("zeller_crc",   "Zeller (CRC)"),
    ("wallen_pd",    "Wallen (PD)"),
    ("karlsson_t2d", "Karlsson (T2D)"),
    ("heq_cd",       "HeQ (pCD)"),
    ("imsms_ms",     "iMSMS (MS)"),
    ("zhuf_scz",     "ZhuF (SCZ)"),
]
# Discovery cohorts (6) - from discovery_log2fc.tsv
DISC_DISPLAY = {
    "YACHIDA_CRC_2019": "Yachida (CRC)",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "Erawijantari (Gastric)",
    "FRANZOSA_IBD_2019": "Franzosa (IBD)",
    "iHMP_IBDMDB_2019": "iHMP (IBD)",
    "MARS_IBS_2020": "MARS (IBS)",
    "WANG_ESRD_2020": "Wang (ESRD)",
}
DISC_ORDER = list(DISC_DISPLAY.keys())

species70 = load_species70()

# ---- Load per-cohort validation stats ----
val_stats = {}
for short, disp in VAL_COHORTS:
    df = pd.read_csv(os.path.join(STAGE, short, "per_species_stats.tsv"), sep="\t")
    val_stats[short] = df.set_index("species_leaf")

# ---- Load discovery log2fc (6 cohorts) ----
disc_path = os.path.join(STAGE, "core_consortium", "discovery_log2fc.tsv")
disc = pd.read_csv(disc_path, sep="\t")
# Build wide: species x discovery_cohort -> log2fc
disc_wide = disc.pivot_table(index="species_leaf", columns="cohort", values="log2fc_case_ctrl", aggfunc="first")
disc_wide = disc_wide.reindex(columns=DISC_ORDER)

# ---- Count cohorts where: negative log2fc AND MW p < 0.10 ----
def count_dep_p10(sp):
    n = 0
    for short, disp in VAL_COHORTS:
        df = val_stats[short]
        if sp not in df.index: continue
        row = df.loc[sp]
        lfc = row.get("log2fc_case_ctrl", np.nan)
        p = row.get("mw_p", np.nan)
        if pd.notna(lfc) and pd.notna(p) and lfc < 0 and p < 0.10:
            n += 1
    return n

def count_dep_direction(sp):
    n = 0
    obs = 0
    for short, disp in VAL_COHORTS:
        df = val_stats[short]
        if sp not in df.index: continue
        row = df.loc[sp]
        lfc = row.get("log2fc_case_ctrl", np.nan)
        case = row.get("mean_case", np.nan); ctrl = row.get("mean_ctrl", np.nan)
        if pd.notna(lfc) and (pd.notna(case) and pd.notna(ctrl) and (case + ctrl) > 0):
            obs += 1
            if lfc < 0: n += 1
    return n, obs

rows = []
for sp in species70:
    n_dep_p10 = count_dep_p10(sp)
    n_dep_dir, n_obs = count_dep_direction(sp)
    rows.append({"species_leaf": sp, "n_dep_p10": n_dep_p10,
                 "n_dep_direction": n_dep_dir, "n_observed": n_obs})
ct = pd.DataFrame(rows)
print("Distribution of n_dep_p10 (depleted AND MW p<0.10):")
print(ct["n_dep_p10"].value_counts().sort_index().to_string())

# Threshold selection (per brief)
n_at_4 = int((ct["n_dep_p10"] >= 4).sum())
print(f"N species with n_dep_p10 >= 4: {n_at_4}")
n_at_5 = int((ct["n_dep_p10"] >= 5).sum())
n_at_3 = int((ct["n_dep_p10"] >= 3).sum())
if n_at_4 > 20:
    THRESH = 5; rationale = f"n>=4 yielded {n_at_4} (>20); tightened to >=5/7."
elif n_at_4 < 3:
    THRESH = 3; rationale = f"n>=4 yielded {n_at_4} (<3); relaxed to >=3/7."
else:
    THRESH = 4; rationale = f"n>=4 yielded {n_at_4} (in 3-20 range); using >=4/7."
print(rationale)
print(f"At n>=3: {n_at_3}; at n>=4: {n_at_4}; at n>=5: {n_at_5}")

consortium_sp = ct[ct["n_dep_p10"] >= THRESH]["species_leaf"].tolist()
if len(consortium_sp) == 0:
    # extreme fallback: take >= max bucket
    max_b = int(ct["n_dep_p10"].max())
    consortium_sp = ct[ct["n_dep_p10"] >= max_b]["species_leaf"].tolist()
    rationale += f" Fallback to n>={max_b}."
print(f"Consortium ({THRESH}/7): N = {len(consortium_sp)}")
for s in consortium_sp:
    print(f"   {s}  (n_dep_p10={int(ct.loc[ct.species_leaf==s,'n_dep_p10'].iloc[0])}, n_dep_direction={int(ct.loc[ct.species_leaf==s,'n_dep_direction'].iloc[0])}/{int(ct.loc[ct.species_leaf==s,'n_observed'].iloc[0])})")

# ---- Build full consortium table ----
cons = ct[ct["species_leaf"].isin(consortium_sp)].copy().reset_index(drop=True)
# add per-cohort log2fc
for short, disp in VAL_COHORTS:
    df = val_stats[short]
    cons[f"log2fc_{short}"] = cons["species_leaf"].map(
        lambda s: float(df.loc[s, "log2fc_case_ctrl"]) if s in df.index and pd.notna(df.loc[s, "log2fc_case_ctrl"]) else np.nan
    )
    cons[f"mw_p_{short}"] = cons["species_leaf"].map(
        lambda s: float(df.loc[s, "mw_p"]) if s in df.index and pd.notna(df.loc[s, "mw_p"]) else np.nan
    )
    cons[f"mw_fdr_{short}"] = cons["species_leaf"].map(
        lambda s: float(df.loc[s, "mw_fdr_bh"]) if s in df.index and pd.notna(df.loc[s, "mw_fdr_bh"]) else np.nan
    )
# add discovery log2fcs
for c in DISC_ORDER:
    cons[f"log2fc_DISC_{c}"] = cons["species_leaf"].map(lambda s: disc_wide.loc[s, c] if s in disc_wide.index else np.nan)
# HACK overlap
hack_ref = pd.read_csv("/home/kardokhk/work/Omics/analysis/analysis/stage8_meta/hack/hack_reference.tsv", sep="\t")
hack_set = set(hack_ref["species_leaf"].tolist())
cons["in_HACK"] = cons["species_leaf"].isin(hack_set)
cons["consortium_threshold"] = THRESH
cons["consortium_rationale"] = rationale
cons.to_csv(os.path.join(OUT, "consortium.tsv"), sep="\t", index=False)

# ---- Transitions vs v5 (Wave E core 8 species) ----
v5_path = os.path.join(STAGE, "core_consortium", "core8_replication_summary.tsv")
v5 = pd.read_csv(v5_path, sep="\t")
v5_sp = set(v5["species_leaf"].tolist())
new_set = set(consortium_sp)
survived = sorted(v5_sp & new_set)
dropped  = sorted(v5_sp - new_set)
added    = sorted(new_set - v5_sp)
trans = []
for s in sorted(v5_sp | new_set):
    trans.append({"species_leaf": s,
                  "in_v5_core8": s in v5_sp,
                  "in_revised": s in new_set,
                  "status": ("survived" if s in v5_sp and s in new_set
                             else "dropped" if s in v5_sp else "new")})
pd.DataFrame(trans).to_csv(os.path.join(OUT, "transitions_from_v5.tsv"), sep="\t", index=False)
print(f"\nv5 core 8: {len(v5_sp)}; revised: {len(new_set)}")
print(f"  survived: {len(survived)}: {survived}")
print(f"  dropped : {len(dropped)}: {dropped}")
print(f"  new     : {len(added)}: {added}")

# ---- HACK overlap ----
hack_overlap_rows = []
for s in sorted(new_set):
    row = {"species_leaf": s, "in_HACK": s in hack_set}
    if s in hack_set:
        hr = hack_ref[hack_ref["species_leaf"] == s].iloc[0]
        row.update({"hack_source": hr.get("source", ""), "hack_tier": hr.get("tier", ""),
                    "hack_notes": hr.get("notes", "")})
    hack_overlap_rows.append(row)
ho = pd.DataFrame(hack_overlap_rows)
ho.to_csv(os.path.join(OUT, "hack_overlap.tsv"), sep="\t", index=False)
n_hack = int(ho["in_HACK"].sum())
print(f"HACK overlap: {n_hack}/{len(new_set)}")

# ---- HEATMAP: rows = consortium species, cols = 6 discovery + 7 validation = 13, cells = log2fc capped +-2, asterisks at FDR<=0.10 ----
# order rows by total negative direction count (n_dep_direction descending) then mean log2fc ascending
def sort_key(s):
    n_d, n_o = count_dep_direction(s)
    return (-n_d, np.nanmean([cons.loc[cons.species_leaf==s, f"log2fc_{c[0]}"].iloc[0] for c in VAL_COHORTS]))
row_order = sorted(consortium_sp, key=sort_key)

col_short = []  # column display names
col_short.extend([DISC_DISPLAY[c] for c in DISC_ORDER])
col_short.extend([disp for _, disp in VAL_COHORTS])

mat = np.full((len(row_order), len(col_short)), np.nan)
star = np.full(mat.shape, "", dtype=object)
for i, sp in enumerate(row_order):
    for j, c in enumerate(DISC_ORDER):
        v = disc_wide.loc[sp, c] if sp in disc_wide.index else np.nan
        mat[i, j] = v
    for j, (short, disp) in enumerate(VAL_COHORTS):
        df = val_stats[short]
        if sp in df.index:
            r = df.loc[sp]
            mat[i, len(DISC_ORDER) + j] = r["log2fc_case_ctrl"] if pd.notna(r["log2fc_case_ctrl"]) else np.nan
            if pd.notna(r.get("mw_fdr_bh", np.nan)) and r["mw_fdr_bh"] <= 0.10:
                star[i, len(DISC_ORDER) + j] = "*"

cap = 2.0
mat_c = np.clip(mat, -cap, cap)
fig, ax = plt.subplots(figsize=(max(8, 0.7*len(col_short)+2), max(3, 0.32*len(row_order)+1.6)))
im = ax.imshow(mat_c, cmap="RdBu_r", vmin=-cap, vmax=cap, aspect="auto")
ax.set_xticks(range(len(col_short)))
ax.set_xticklabels(col_short, rotation=30, ha="right")
ax.set_yticks(range(len(row_order)))
ax.set_yticklabels(row_order, fontsize=7.5)
# separator between discovery and validation
ax.axvline(len(DISC_ORDER) - 0.5, color="black", linewidth=1.2)
# asterisks
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        if star[i, j]:
            ax.text(j, i, "*", ha="center", va="center", fontsize=9, color="black")
        elif np.isnan(mat[i, j]):
            ax.text(j, i, "·", ha="center", va="center", fontsize=8, color="grey")
cb = plt.colorbar(im, ax=ax, shrink=0.8)
cb.set_label("log2(case/control), capped ±2")
ax.set_title(f"Revised core consortium ({THRESH}/7) — log2FC across 6 discovery + 7 validation cohorts\n* = within-cohort BH FDR ≤ 0.10")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "core_consortium_revised_heatmap.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "core_consortium_revised_heatmap.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Wrote heatmap.")

# ---- FOREST: DerSimonian-Laird random-effects pool across 7 validation per species ----
def dl_pool(yi, vi):
    yi = np.asarray(yi); vi = np.asarray(vi)
    m = np.isfinite(yi) & np.isfinite(vi) & (vi > 0)
    yi, vi = yi[m], vi[m]
    k = len(yi)
    if k == 0: return np.nan, np.nan, np.nan, np.nan, k
    w_fe = 1 / vi
    y_fe = (w_fe * yi).sum() / w_fe.sum()
    Q = (w_fe * (yi - y_fe)**2).sum()
    df = k - 1
    C = w_fe.sum() - (w_fe**2).sum() / w_fe.sum()
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w_re = 1 / (vi + tau2)
    y_re = (w_re * yi).sum() / w_re.sum()
    se_re = np.sqrt(1 / w_re.sum())
    return float(y_re), float(y_re - 1.96*se_re), float(y_re + 1.96*se_re), float(tau2), int(k)

# Approximate variance per cohort log2fc via MW-derived SE proxy: SE ~ |log2fc| / |z|, with z from p
def lfc_var(p, lfc):
    if not (pd.notna(p) and pd.notna(lfc) and 0 < p < 1): return np.nan
    z = norm.isf(p / 2)
    if z <= 0 or np.isclose(z, 0): return np.nan
    # avoid div by zero when lfc is tiny by clipping a minimum SE
    se = abs(lfc) / z if abs(lfc) > 1e-6 else 0.5
    se = max(se, 0.1)  # floor to keep variance reasonable
    return float(se**2)

forest_rows = []
for sp in row_order:
    yi, vi, labs = [], [], []
    for short, disp in VAL_COHORTS:
        df = val_stats[short]
        if sp not in df.index: continue
        r = df.loc[sp]
        lfc = r.get("log2fc_case_ctrl", np.nan); p = r.get("mw_p", np.nan)
        v = lfc_var(p, lfc)
        if pd.notna(lfc) and pd.notna(v):
            yi.append(lfc); vi.append(v); labs.append((disp, lfc, v))
    pooled, lo, hi, tau2, k = dl_pool(yi, vi)
    forest_rows.append({"species_leaf": sp, "pooled_log2fc_DL": pooled,
                        "ci_lo": lo, "ci_hi": hi, "tau2": tau2, "k_cohorts": k,
                        "per_cohort_lfc": ";".join(f"{d}={l:.2f}" for d, l, _ in labs)})
fr = pd.DataFrame(forest_rows)
fr.to_csv(os.path.join(OUT, "forest_pooled.tsv"), sep="\t", index=False)

# draw forest
n = len(fr)
fig, ax = plt.subplots(figsize=(7, max(2.5, 0.35*n + 1.2)))
y = np.arange(n)
ax.errorbar(fr["pooled_log2fc_DL"], y, xerr=[fr["pooled_log2fc_DL"] - fr["ci_lo"],
                                              fr["ci_hi"] - fr["pooled_log2fc_DL"]],
            fmt="s", color="#222222", ecolor="grey", capsize=2, markersize=6)
ax.axvline(0, color="grey", linestyle="--", linewidth=0.7)
ax.set_yticks(y); ax.set_yticklabels(fr["species_leaf"], fontsize=7.5)
ax.invert_yaxis()
ax.set_xlabel("Pooled log2(case/control), DerSimonian-Laird (95% CI)")
ax.set_title(f"Revised consortium forest plot ({THRESH}/7 criterion, n={n} species)")
for i, k in enumerate(fr["k_cohorts"]):
    ax.text(ax.get_xlim()[1], i, f"  k={int(k)}", va="center", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "core_consortium_revised_forest.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "core_consortium_revised_forest.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Wrote forest.")

# JSON summary
with open(os.path.join(OUT, "summary_revised.json"), "w") as fh:
    json.dump({
        "threshold": THRESH, "rationale": rationale,
        "n_consortium": len(consortium_sp),
        "consortium_species": consortium_sp,
        "v5_n": len(v5_sp), "survived": survived, "dropped": dropped, "added": added,
        "hack_overlap_n": n_hack,
        "hack_overlap_species": [r["species_leaf"] for r in hack_overlap_rows if r["in_HACK"]],
    }, fh, indent=2, default=float)
print("Done.")
