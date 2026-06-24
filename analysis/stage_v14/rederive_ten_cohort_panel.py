#!/usr/bin/env python
"""Stage v14 -- UNIFIED ten-cohort held-out projection panel (Option A).

Re-derives the pan-disease nucleus across ALL TEN held-out shotgun cohorts as
one planned projection panel, using the SAME hierarchical replication logic the
original 7-cohort rule used:
  a core species REPLICATES in a cohort if  log2(case/control) < 0  AND  raw
  Mann-Whitney two-sided p < 0.10  (identical to build_nucleus_and_score.py).

Discovery is unchanged: the 142-species depleted core (discovery_core.tsv) is
derived from the 6 paired discovery cohorts only and is NOT touched here.

We then:
  1. Build the full replication ladder across the ten held-out cohorts.
  2. Select the nucleus at a chosen threshold (default the proportional analogue
     of >=4/7, i.e. >=6/10; report ladder + chosen threshold transparently).
  3. Full-panel evaluation: per-sample full-table CLR nucleus score, per-cohort
     Hedges g + AUROC, DerSimonian-Laird pool, I^2, LOCO re-pool.  (DESCRIPTIVE,
     since all ten cohorts informed selection.)
  4. LEAVE-ONE-COHORT-OUT CROSS-VALIDATION of the WHOLE pipeline: for each
     held-out cohort i, RE-SELECT the nucleus from the OTHER NINE cohorts
     (proportional threshold), then compute cohort i's per-sample score, Hedges
     g and AUROC from that out-of-sample nucleus.  Pool the ten out-of-sample
     effects by DerSimonian-Laird.  (The OUT-OF-SAMPLE estimate, immune to
     "selected on what you validated on".)

Sanity check: restricting selection + scoring to the original 7 cohorts with
the locked 12-species nucleus must reproduce the v13 headline g=-0.768.
"""
import json, sys, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage_external_validation")
from _validate_lib import load_abund

ROOT = Path("/home/kardokhk/work/Omics/analysis")
V10 = ROOT / "analysis/stage_v10"
NEW = ROOT / "analysis/stage_v13/new_cohorts"
OUT = ROOT / "analysis/stage_v14"
OUT.mkdir(parents=True, exist_ok=True)

CORE_TSV = V10 / "discovery_core.tsv"
PSEUDO = 1e-6
P_REP = 0.10          # raw MW p threshold for replication (unchanged)
# NUCLEUS RULE (PI decision 2026-06-16): a core species enters the nucleus if it
# replicates in AT LEAST HALF of the panel's held-out cohorts, i.e. >= ceil(n/2):
# >=5/10 on the full panel, >=5/9 in each leave-one-cohort-out fold.  This is the
# clean, uniform proportional analogue of the original >=4/7 rule that preserves
# the established nucleus + functional layer (see DECISION_LOG_v14).

# ---------------------------------------------------------------------------
# Ten held-out cohorts.  meta_kind drives label loading.
# ---------------------------------------------------------------------------
P = "metagenomics/processed"
M = "metagenomics/raw_metagenomics/metadata"
COHORTS = {
    "hirayama_pd": dict(abund=ROOT/f"{P}/HIRAYAMA_PD_2024/metaphlan4/merged_abundance.tsv",
                        meta_kind="hirayama", disease="PD"),
    "zeller_crc": dict(abund=ROOT/f"{P}/ZELLER_CRC_2014/metaphlan4/merged_abundance.tsv",
                       meta=ROOT/f"{M}/ZELLER_CRC_2014/ZELLER_CRC_2014_metadata.tsv",
                       case_col="Study.Group", case_val="CRC", ctrl_val="Control", disease="CRC"),
    "wallen_pd": dict(abund=ROOT/f"{P}/WALLEN_PD_2022/metaphlan4/merged_abundance.tsv",
                      meta=ROOT/f"{M}/WALLEN_PD_2022/WALLEN_PD_2022_metadata.tsv",
                      case_col="Study.Group", case_val="PD", ctrl_val="Control", disease="PD"),
    "karlsson_t2d": dict(abund=ROOT/f"{P}/KARLSSON_T2D_2013/metaphlan4/merged_abundance.tsv",
                         meta=ROOT/f"{M}/KARLSSON_T2D_2013/KARLSSON_T2D_2013_metadata.tsv",
                         case_col="Study.Group", case_val="T2D", ctrl_val="Control", disease="T2D"),
    "heq_cd": dict(abund=ROOT/f"{P}/HEQ_CD_2017/metaphlan4/merged_abundance.tsv",
                   meta=ROOT/f"{M}/HEQ_CD_2017/metadata.tsv",
                   case_col="Study_Group", case_val="CD", ctrl_val="Control", disease="pCD"),
    "imsms_ms": dict(abund=ROOT/f"{P}/IMSMS_MS_2022/metaphlan4/merged_abundance.tsv",
                     meta=ROOT/f"{M}/IMSMS_MS_2022/metadata.tsv",
                     case_col="Study_Group", case_val="MS", ctrl_val="Control", disease="MS"),
    "zhuf_scz": dict(abund=ROOT/f"{P}/ZHUF_SCZ_2020/metaphlan4/merged_abundance.tsv",
                     meta=ROOT/f"{M}/ZHUF_SCZ_2020/metadata.tsv",
                     case_col="Study_Group", case_val="SCZ", ctrl_val="Control", disease="SCZ"),
    "vervier_ibs": dict(abund=NEW/"VERVIER_IBS_2021/merged_abundance.tsv",
                        meta=NEW/"VERVIER_IBS_2021/sample_metadata.tsv",
                        case_col="CaseCtrl", case_val="Case", ctrl_val="Control", disease="IBS"),
    "qin_t2d": dict(abund=NEW/"QIN_T2D_2012/merged_abundance.tsv",
                    meta=NEW/"QIN_T2D_2012/sample_metadata.tsv",
                    case_col="CaseCtrl", case_val="Case", ctrl_val="Control", disease="T2D"),
    "li_esrd": dict(abund=NEW/"LI_ESRD_2023/merged_abundance.tsv",
                    meta=NEW/"LI_ESRD_2023/sample_metadata.tsv",
                    case_col="CaseCtrl", case_val="Case", ctrl_val="Control", disease="ESRD"),
}
ORDER = list(COHORTS.keys())
ORIG7 = ORDER[:7]


def load_case_ctrl(short, info):
    if info.get("meta_kind") == "hirayama":
        md = pd.read_csv(ROOT/f"{M}/DRA016410_full.tsv", sep="\t", dtype=str)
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


# ---- stats helpers (identical to v10/v13) ----
def hedges_g(case_vals, ctrl_vals):
    case_vals = np.asarray(case_vals, float); ctrl_vals = np.asarray(ctrl_vals, float)
    nc, nn = len(case_vals), len(ctrl_vals)
    if nc < 2 or nn < 2: return np.nan, np.nan, np.nan
    mc, mn = case_vals.mean(), ctrl_vals.mean()
    sc, sn = case_vals.std(ddof=1), ctrl_vals.std(ddof=1)
    sp = np.sqrt(((nc-1)*sc**2 + (nn-1)*sn**2) / (nc + nn - 2))
    if sp == 0: return 0.0, np.nan, np.nan
    d = (mc - mn) / sp
    J = 1 - 3.0/(4.0*(nc+nn) - 9.0)
    g = J * d
    var_g = ((nc+nn)/(nc*nn) + g**2/(2.0*(nc+nn))) * (J**2)
    return float(g), float(np.sqrt(var_g)), float(var_g)


def dl_pool(gs, vs):
    gs = np.asarray(gs, float); vs = np.asarray(vs, float)
    keep = ~(np.isnan(gs) | np.isnan(vs)) & (vs > 0)
    gs, vs = gs[keep], vs[keep]
    if len(gs) == 0:
        return dict(pooled_g=np.nan, se=np.nan, p=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                    Q=np.nan, I2=np.nan, tau2=np.nan, k=0)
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
    I2 = max(0.0, (Q - df) / Q) * 100 if Q > 0 else 0.0
    return dict(pooled_g=float(g_re), se=float(se_re), p=float(p),
                ci_lo=float(g_re-1.96*se_re), ci_hi=float(g_re+1.96*se_re),
                Q=float(Q), I2=float(I2), tau2=float(tau2), k=int(k))


def auroc_case_lt(s_case, s_ctrl):
    U_less, _ = stats.mannwhitneyu(s_case, s_ctrl, alternative="less")
    return float(U_less / (len(s_case) * len(s_ctrl)))


def full_table_clr_score(sp, species_set, ids):
    """Full-table CLR over ALL species per sample, restrict to species_set, average."""
    M = sp[ids].values.astype(float)
    M = np.where(M < 0, 0.0, M)
    L = np.log(M + PSEUDO)
    clr = L - L.mean(axis=0, keepdims=True)
    clr_df = pd.DataFrame(clr, index=sp.index, columns=ids)
    present = [s for s in species_set if s in sp.index]
    if not present:
        return None, present
    return clr_df.loc[present, :].mean(axis=0), present


# ---------------------------------------------------------------------------
# Load discovery core + per-cohort data
# ---------------------------------------------------------------------------
core = pd.read_csv(CORE_TSV, sep="\t", dtype={"species": str})
DISC = core["species"].astype(str).tolist()
print(f"Discovery core: {len(DISC)} species", flush=True)

V13_NUC = json.load(open(V10/"nucleus_selection_log.json"))["nucleus_species"]

per_cohort = {}
for short, info in COHORTS.items():
    sp, _ = load_abund(str(info["abund"]))
    sp.columns = sp.columns.astype(str); sp.index = sp.index.astype(str)
    case_ids, ctrl_ids = load_case_ctrl(short, info)
    case_ids = [s for s in case_ids if s in sp.columns]
    ctrl_ids = [s for s in ctrl_ids if s in sp.columns]
    n_core = sum(s in sp.index for s in DISC)
    n_v13nuc = sum(s in sp.index for s in V13_NUC)
    per_cohort[short] = dict(sp=sp, case=case_ids, ctrl=ctrl_ids)
    print(f"  {short:13s} case={len(case_ids):3d} ctrl={len(ctrl_ids):3d} "
          f"| core found {n_core}/142 | v13-nucleus found {n_v13nuc}/12", flush=True)


# ---------------------------------------------------------------------------
# Per-species replication across cohorts (joint rule)
# ---------------------------------------------------------------------------
def replication_for_cohorts(cohort_list):
    """Return DataFrame species x {n_pass} counting joint-rule passes over cohort_list."""
    passes = {s: 0 for s in DISC}
    observed = {s: 0 for s in DISC}
    for short in cohort_list:
        d = per_cohort[short]
        sp, case_ids, ctrl_ids = d["sp"], d["case"], d["ctrl"]
        for s in DISC:
            if s not in sp.index:
                continue
            a_c = sp.loc[s, case_ids].astype(float).values
            a_n = sp.loc[s, ctrl_ids].astype(float).values
            if a_c.sum() == 0 and a_n.sum() == 0:
                continue
            observed[s] += 1
            lfc = np.log2((a_c.mean()+PSEUDO)/(a_n.mean()+PSEUDO))
            try:
                _, mwp = stats.mannwhitneyu(a_c, a_n, alternative="two-sided")
            except ValueError:
                continue
            if lfc < 0 and mwp < P_REP:
                passes[s] += 1
    return pd.DataFrame({"species": DISC,
                         "n_pass": [passes[s] for s in DISC],
                         "n_obs": [observed[s] for s in DISC]})


rep10 = replication_for_cohorts(ORDER)
rep10 = rep10.merge(core[["species", "coef", "q"]], on="species", how="left")
rep10 = rep10.sort_values(["n_pass", "q"], ascending=[False, True])
rep10.to_csv(OUT/"replication_per_species_k10.tsv", sep="\t", index=False)

# full ladder
ladder = {f"ge{t}": int((rep10["n_pass"] >= t).sum()) for t in range(1, 11)}
print("\n=== REPLICATION LADDER (ten held-out cohorts) ===")
for t in range(10, 0, -1):
    print(f"  >= {t:2d}/10 : {ladder[f'ge{t}']:3d} species")

# ---------------------------------------------------------------------------
# Threshold selection: proportional analogue of >=4/7 with same hierarchical rule
#   default >=6/10 ; tighten if >20 qualify ; relax if <3 qualify
# ---------------------------------------------------------------------------
def choose_threshold(ladder_dict, npanel):
    """At-least-half rule: default >= ceil(npanel/2), with the original
    hierarchical guards (tighten if >20 qualify, relax if <3)."""
    default_t = math.ceil(npanel / 2)
    n_def = ladder_dict[f"ge{default_t}"]
    if n_def > 20:
        t = default_t
        while t < npanel and ladder_dict[f"ge{t}"] > 20:
            t += 1
        return t, f"tightened_from_{default_t}_because_>20"
    if n_def < 3:
        t = default_t
        while t > 1 and ladder_dict[f"ge{t}"] < 3:
            t -= 1
        return t, f"relaxed_from_{default_t}_because_<3"
    return default_t, f"at_least_half_>={default_t}of{npanel}"


chosen_t, rule = choose_threshold(ladder, 10)
NUCLEUS = rep10.loc[rep10["n_pass"] >= chosen_t, "species"].tolist()
print(f"\nChosen threshold: >= {chosen_t}/10  (rule: {rule})  -> k = {len(NUCLEUS)} species")
for s in NUCLEUS:
    npass = int(rep10.loc[rep10.species == s, "n_pass"].iloc[0])
    print(f"    {npass}/10  {s}")

sel_log = dict(panel="ten_held_out_cohorts", cohorts=ORDER, ladder=ladder,
               rule="at_least_half_ceil_n_over_2", chosen_threshold=chosen_t, rule_fired=rule,
               k=len(NUCLEUS), nucleus_species=NUCLEUS,
               v13_nucleus=V13_NUC,
               added_vs_v13=[s for s in NUCLEUS if s not in V13_NUC],
               dropped_vs_v13=[s for s in V13_NUC if s not in NUCLEUS])
json.dump(sel_log, open(OUT/"nucleus_selection_k10.json", "w"), indent=2, default=float)


# ---------------------------------------------------------------------------
# Per-cohort score/g/AUROC for a given nucleus over a given cohort
# ---------------------------------------------------------------------------
def cohort_effect(short, nucleus):
    d = per_cohort[short]
    sp, case_ids, ctrl_ids = d["sp"], d["case"], d["ctrl"]
    score, present = full_table_clr_score(sp, nucleus, case_ids + ctrl_ids)
    if score is None or len(case_ids) < 2 or len(ctrl_ids) < 2:
        return None
    s_case = score.loc[case_ids].values
    s_ctrl = score.loc[ctrl_ids].values
    _, p_two = stats.mannwhitneyu(s_case, s_ctrl, alternative="two-sided")
    g, se, var = hedges_g(s_case, s_ctrl)
    return dict(cohort=short, disease=COHORTS[short]["disease"],
                n_case=len(case_ids), n_ctrl=len(ctrl_ids), k_nuc_present=len(present),
                mw_p=float(p_two), hedges_g=g, se=se, var=var,
                ci_lo=g-1.96*se, ci_hi=g+1.96*se, auroc=auroc_case_lt(s_case, s_ctrl),
                mean_case=float(s_case.mean()), mean_ctrl=float(s_ctrl.mean()))


# ===== FULL-PANEL evaluation at chosen nucleus (descriptive) =====
fp_rows = [cohort_effect(c, NUCLEUS) for c in ORDER]
fp = pd.DataFrame(fp_rows)
fp.to_csv(OUT/"fullpanel_percohort_k10.tsv", sep="\t", index=False)
fp_pool = dl_pool(fp["hedges_g"].values, fp["var"].values)
fp_pool["n_case_depleted"] = int((fp["hedges_g"] < 0).sum())
print("\n=== FULL-PANEL pooled (descriptive, k=10, nucleus selected on all ten) ===")
print(f"  g={fp_pool['pooled_g']:+.4f} [{fp_pool['ci_lo']:.3f},{fp_pool['ci_hi']:.3f}] "
      f"p={fp_pool['p']:.5f} I2={fp_pool['I2']:.1f} Q={fp_pool['Q']:.1f} "
      f"depleted={fp_pool['n_case_depleted']}/10")

# Full-panel LOCO re-pool (drop each cohort from the POOL only; nucleus fixed)
loco_pool_rows = []
g_all = fp.set_index("cohort")["hedges_g"]; v_all = fp.set_index("cohort")["var"]
for drop in ORDER:
    keep = [c for c in ORDER if c != drop]
    pl = dl_pool(g_all.loc[keep].values, v_all.loc[keep].values)
    loco_pool_rows.append(dict(left_out=drop, **{k: pl[k] for k in ("pooled_g","ci_lo","ci_hi","p","I2","k")},
                               sig_05=bool(pl["p"] < 0.05)))
pd.DataFrame(loco_pool_rows).to_csv(OUT/"fullpanel_loco_pool_k10.tsv", sep="\t", index=False)


# ===== LOCO-CV of the WHOLE pipeline (out-of-sample) =====
# For each cohort i: re-select nucleus from the OTHER NINE, score cohort i on it.
loco_cv_rows = []
loco_cv_nuclei = {}
for i in ORDER:
    others = [c for c in ORDER if c != i]
    rep9 = replication_for_cohorts(others)
    ladder9 = {f"ge{t}": int((rep9["n_pass"] >= t).sum()) for t in range(1, 10)}
    t9, rule9 = choose_threshold(ladder9, 9)
    nuc9 = rep9.loc[rep9["n_pass"] >= t9, "species"].tolist()
    loco_cv_nuclei[i] = dict(threshold=t9, rule=rule9, k=len(nuc9), nucleus=nuc9,
                             ladder=ladder9)
    eff = cohort_effect(i, nuc9)
    eff["loco_threshold"] = t9
    eff["loco_k"] = len(nuc9)
    eff["nuc_overlap_with_full"] = len(set(nuc9) & set(NUCLEUS))
    loco_cv_rows.append(eff)
    print(f"  LOCO-CV drop {i:13s}: nucleus k={len(nuc9):2d} (>= {t9}/9) "
          f"g={eff['hedges_g']:+.3f} p={eff['mw_p']:.4f}")

loco_cv = pd.DataFrame(loco_cv_rows)
loco_cv.to_csv(OUT/"loco_cv_percohort_k10.tsv", sep="\t", index=False)
loco_cv_pool = dl_pool(loco_cv["hedges_g"].values, loco_cv["var"].values)
loco_cv_pool["n_case_depleted"] = int((loco_cv["hedges_g"] < 0).sum())
json.dump(loco_cv_nuclei, open(OUT/"loco_cv_nuclei.json", "w"), indent=2, default=float)
print("\n=== LOCO-CV pooled (OUT-OF-SAMPLE, k=10) ===")
print(f"  g={loco_cv_pool['pooled_g']:+.4f} [{loco_cv_pool['ci_lo']:.3f},{loco_cv_pool['ci_hi']:.3f}] "
      f"p={loco_cv_pool['p']:.5f} I2={loco_cv_pool['I2']:.1f} "
      f"depleted={loco_cv_pool['n_case_depleted']}/10")


# ===== SANITY: original 7 cohorts + locked v13 nucleus must give g=-0.768 =====
s7 = pd.DataFrame([cohort_effect(c, V13_NUC) for c in ORIG7])
pool7 = dl_pool(s7["hedges_g"].values, s7["var"].values)
print("\n=== SANITY: orig-7 cohorts, locked 12-sp v13 nucleus ===")
print(f"  g={pool7['pooled_g']:+.4f} p={pool7['p']:.4f} I2={pool7['I2']:.1f}  (v13 expects g=-0.768 p=0.011)")


# ---------------------------------------------------------------------------
# Threshold robustness of the full panel at the chosen nucleus + neighbours
# ---------------------------------------------------------------------------
thr_rows = []
for t in range(max(1, chosen_t-2), min(10, chosen_t+2)+1):
    sset = rep10.loc[rep10["n_pass"] >= t, "species"].tolist()
    if not sset:
        continue
    dft = pd.DataFrame([cohort_effect(c, sset) for c in ORDER])
    pl = dl_pool(dft["hedges_g"].values, dft["var"].values)
    thr_rows.append(dict(threshold=f">={t}/10", n_species=len(sset),
                         pooled_g=pl["pooled_g"], ci_lo=pl["ci_lo"], ci_hi=pl["ci_hi"],
                         p=pl["p"], I2=pl["I2"]))
pd.DataFrame(thr_rows).to_csv(OUT/"threshold_ladder_k10.tsv", sep="\t", index=False)
print("\n=== THRESHOLD ROBUSTNESS (full panel) ===")
for r in thr_rows:
    print(f"  {r['threshold']:7s} ({r['n_species']:2d}sp) g={r['pooled_g']:+.3f} p={r['p']:.4f} I2={r['I2']:.1f}")

# ---------------------------------------------------------------------------
# master JSON
# ---------------------------------------------------------------------------
master = dict(
    nucleus_selection=sel_log,
    full_panel_pool=fp_pool,
    full_panel_per_cohort={r["cohort"]: dict(disease=r["disease"], g=r["hedges_g"],
                                             var=r["var"], mw_p=r["mw_p"], auroc=r["auroc"],
                                             n_case=r["n_case"], n_ctrl=r["n_ctrl"])
                           for r in fp_rows if r},
    loco_cv_pool=loco_cv_pool,
    loco_cv_per_cohort={r["cohort"]: dict(g=r["hedges_g"], var=r["var"], mw_p=r["mw_p"],
                                          loco_k=r["loco_k"], loco_threshold=r["loco_threshold"],
                                          overlap=r["nuc_overlap_with_full"])
                        for r in loco_cv_rows if r},
    sanity_orig7_v13nucleus=dict(pooled_g=pool7["pooled_g"], p=pool7["p"], I2=pool7["I2"]),
)
json.dump(master, open(OUT/"MASTER_ten_cohort_panel.json", "w"), indent=2, default=float)
print("\nDone -> outputs at", OUT)
