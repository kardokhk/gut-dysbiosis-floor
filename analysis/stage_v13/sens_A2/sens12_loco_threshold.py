#!/usr/bin/env python
"""Stage v13 sens_A2 -- Sensitivities 1 & 2.

Faithfully reproduces the v10 *spine headline* nucleus score, which is the
SENSITIVITY routine in build_nucleus_and_score.py:
  per-cohort raw MetaPhlAn4 rel-abund -> score = mean_over_nucleus(log10(x+1e-6))
  per-cohort Hedges g (with small-sample J) -> DerSimonian-Laird pooled g.
(The 'primary' adjusted-CLR pool collapses to g=+0.06, p=0.36; the headline
 g=-0.752/p=0.013/I2=94.7 is the per-cohort raw pool. We reproduce THAT.)

S1: leave-one-cohort-out DL pool over the 12-species nucleus.
S2: rebuild score for >=3/7 (33 sp), >=5/7 (1 sp = F. fissicatena),
    and F. fissicatena single-species; recompute per-cohort g + DL pool.
"""
import os, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import load_abund

ROOT  = Path("/home/kardokhk/work/Omics/analysis")
STAGE = ROOT / "analysis/stage_v10"
OUT   = ROOT / "analysis/stage_v13/sens_A2"
OUT.mkdir(parents=True, exist_ok=True)

# ---- cohort config (verbatim from build_nucleus_and_score.py) ----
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

def hedges_g(case_vals, ctrl_vals):
    nc, nn = len(case_vals), len(ctrl_vals)
    if nc < 2 or nn < 2: return np.nan, np.nan, np.nan
    mc, mn = case_vals.mean(), ctrl_vals.mean()
    sc, sn = case_vals.std(ddof=1), ctrl_vals.std(ddof=1)
    sp = np.sqrt(((nc-1)*sc**2 + (nn-1)*sn**2) / (nc + nn - 2))
    if sp == 0: return 0.0, np.nan, np.nan
    d = (mc - mn) / sp
    J = 1 - 3.0/(4.0*(nc+nn) - 9.0)
    g = J * d
    var_g = ( (nc+nn)/(nc*nn) + g**2/(2.0*(nc+nn)) ) * (J**2)
    se = np.sqrt(var_g)
    return float(g), float(se), float(var_g)

def dl_pool(gs, vs):
    gs = np.asarray(gs, float); vs = np.asarray(vs, float)
    keep = ~(np.isnan(gs) | np.isnan(vs)) & (vs > 0)
    gs, vs = gs[keep], vs[keep]
    if len(gs) == 0: return dict(pooled_g=np.nan, se=np.nan, p=np.nan, ci_lo=np.nan,
                                 ci_hi=np.nan, Q=np.nan, I2=np.nan, tau2=np.nan, k=0)
    w = 1.0 / vs
    g_fe = (w * gs).sum() / w.sum()
    Q = (w * (gs - g_fe)**2).sum()
    k = len(gs); df = k - 1
    C = w.sum() - (w**2).sum() / w.sum()
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w_re = 1.0 / (vs + tau2)
    g_re = (w_re * gs).sum() / w_re.sum()
    se_re = np.sqrt(1.0 / w_re.sum())
    z = g_re / se_re if se_re > 0 else np.nan
    p = 2*(1 - stats.norm.cdf(abs(z))) if np.isfinite(z) else np.nan
    ci_lo, ci_hi = g_re - 1.96*se_re, g_re + 1.96*se_re
    I2 = max(0.0, (Q - df) / Q) * 100 if Q > 0 else 0.0
    return dict(pooled_g=float(g_re), se=float(se_re), p=float(p), ci_lo=float(ci_lo),
                ci_hi=float(ci_hi), Q=float(Q), I2=float(I2), tau2=float(tau2), k=int(k))

# ---- define species sets from replication file (S2 membership) ----
rep = pd.read_csv(STAGE / "replication_per_species_per_cohort.tsv", sep="\t",
                  dtype={"species": str})
ncoh_pass = rep.groupby("species")["pass_joint"].sum().astype(int)
SET_3of7 = sorted(ncoh_pass[ncoh_pass >= 3].index.tolist())
SET_4of7 = sorted(ncoh_pass[ncoh_pass >= 4].index.tolist())  # the 12-sp nucleus
SET_5of7 = sorted(ncoh_pass[ncoh_pass >= 5].index.tolist())  # 1 species
FFISS    = ["Faecalicatena_fissicatena"]
print(f"Set sizes: 3/7={len(SET_3of7)} 4/7={len(SET_4of7)} 5/7={len(SET_5of7)}")
assert len(SET_4of7) == 12, f"expected 12 nucleus, got {len(SET_4of7)}"
assert SET_5of7 == FFISS, f"5/7 set = {SET_5of7}"

# ---- preload per-cohort data once ----
per_cohort = {}
for short, info in COHORTS.items():
    sp, _ = load_abund(info["abund"]); sp.columns = sp.columns.astype(str)
    case_ids, ctrl_ids = load_case_ctrl(short, info)
    case_ids = [s for s in case_ids if s in sp.columns]
    ctrl_ids = [s for s in ctrl_ids if s in sp.columns]
    per_cohort[short] = dict(sp=sp, case_ids=case_ids, ctrl_ids=ctrl_ids)

def per_cohort_g_table(species_list):
    """Reproduce SENSITIVITY routine: score=mean(log10(x+1e-6)) over species."""
    rows = []
    for short in COHORTS:
        d = per_cohort[short]
        sp = d["sp"]; case_ids = d["case_ids"]; ctrl_ids = d["ctrl_ids"]
        present = [s for s in species_list if s in sp.index]
        if len(present) == 0 or len(case_ids) < 2 or len(ctrl_ids) < 2:
            rows.append(dict(cohort=short, n_case=len(case_ids), n_ctrl=len(ctrl_ids),
                             n_species_present=len(present), hedges_g=np.nan,
                             hedges_g_se=np.nan, hedges_g_var=np.nan)); continue
        sub = sp.loc[present, case_ids + ctrl_ids].values.astype(float)
        Xt = np.log10(sub + 1e-6)
        score = Xt.mean(axis=0) if Xt.ndim == 2 else Xt
        s_case = score[:len(case_ids)]; s_ctrl = score[len(case_ids):]
        g, se, var = hedges_g(s_case, s_ctrl)
        rows.append(dict(cohort=short, n_case=len(case_ids), n_ctrl=len(ctrl_ids),
                         n_species_present=len(present), hedges_g=g,
                         hedges_g_se=se, hedges_g_var=var))
    return pd.DataFrame(rows)

# ================= SANITY: reproduce spine 12-sp pool =================
nuc_tab = per_cohort_g_table(SET_4of7)
nuc_pool = dl_pool(nuc_tab["hedges_g"].values, nuc_tab["hedges_g_var"].values)
print("\n=== SANITY 12-sp nucleus per-cohort g ===")
print(nuc_tab[["cohort","n_case","n_ctrl","hedges_g"]].to_string(index=False))
print("=== SANITY pooled ===", json.dumps(nuc_pool, indent=2))
nuc_tab.to_csv(OUT / "nucleus12_per_cohort_g_repro.tsv", sep="\t", index=False)

# ================= S1: LOCO =================
loco_rows = []
# full pool first
full = dict(left_out="(none/full)", **nuc_pool)
loco_rows.append(full)
for drop in COHORTS:
    sub = nuc_tab[nuc_tab["cohort"] != drop]
    p = dl_pool(sub["hedges_g"].values, sub["hedges_g_var"].values)
    loco_rows.append(dict(left_out=drop, **p))
loco_df = pd.DataFrame(loco_rows)
loco_df.to_csv(OUT / "s1_loco_pool.tsv", sep="\t", index=False)
print("\n=== S1 LOCO ===")
print(loco_df[["left_out","pooled_g","ci_lo","ci_hi","p","I2","tau2","k"]].to_string(index=False))

# ================= S2: threshold robustness =================
s2_results = {}
for name, sl in [("ge3_33sp", SET_3of7), ("ge4_12sp_nucleus", SET_4of7),
                 ("ge5_1sp", SET_5of7), ("ffissicatena_alone", FFISS)]:
    tab = per_cohort_g_table(sl)
    pool = dl_pool(tab["hedges_g"].values, tab["hedges_g_var"].values)
    tab.to_csv(OUT / f"s2_{name}_per_cohort_g.tsv", sep="\t", index=False)
    s2_results[name] = dict(n_species=len(sl), pool=pool,
                            per_cohort=tab[["cohort","hedges_g"]].to_dict("records"))
    print(f"\n=== S2 {name} (n_sp={len(sl)}) ===")
    print(json.dumps({k: round(v,4) if isinstance(v,float) else v
                      for k,v in pool.items()}, indent=2))

with open(OUT / "s2_threshold_pools.json", "w") as fh:
    json.dump(s2_results, fh, indent=2, default=float)

with open(OUT / "s1_loco_pool.json", "w") as fh:
    json.dump(loco_df.to_dict("records"), fh, indent=2, default=float)

print("\nDONE sens 1+2")
