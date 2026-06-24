#!/usr/bin/env python
"""
stage_v13 load_benchmark: two reviewer-demanded robustness checks on the
12-species nucleus depletion score across 7 held-out shotgun cohorts.

CHECK 1 - microbial-load / richness confounding (Nishijima 2025).
CHECK 2 - benchmark vs GMHI (Gupta 2020 Gut Microbiome Health Index).

Reads Sample columns as string. MetaPhlAn4 relative-abundance tables.
"""
import os, re, json, glob
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = "/home/kardokhk/work/Omics/analysis"
OUTDIR = os.path.join(ROOT, "analysis/stage_v13/load_benchmark")
os.makedirs(OUTDIR, exist_ok=True)

NUCLEUS_TSV = os.path.join(ROOT, "analysis/stage_v10/nucleus_kspecies.tsv")

# ---- per-cohort config: (short, abund_tsv, metadata_tsv, group_col, case_val, ctrl_val, id_col, sample_prefix) ----
COHORTS = [
    ("hirayama_pd", "HIRAYAMA_PD_2024", None, None, None, None, None, "DRR"),  # special metadata handling
    ("zeller_crc",  "ZELLER_CRC_2014",  "ZELLER_CRC_2014/ZELLER_CRC_2014_metadata.tsv", "Study.Group", "CRC", "Control", "run_accession", None),
    ("wallen_pd",   "WALLEN_PD_2022",   "WALLEN_PD_2022/WALLEN_PD_2022_metadata.tsv",   "Study.Group", "PD",  "Control", "run_accession", None),
    ("karlsson_t2d","KARLSSON_T2D_2013","KARLSSON_T2D_2013/KARLSSON_T2D_2013_metadata.tsv","Study.Group","T2D","Control", "run_accession", None),
    ("heq_cd",      "HEQ_CD_2017",      "HEQ_CD_2017/metadata.tsv",   "Study_Group", "CD",  "Control", "run_accession", None),
    ("imsms_ms",    "IMSMS_MS_2022",    "IMSMS_MS_2022/metadata.tsv", "Study_Group", "MS",  "Control", "run_accession", None),
    ("zhuf_scz",    "ZHUF_SCZ_2020",    "ZHUF_SCZ_2020/metadata.tsv", "Study_Group", "SCZ", "Control", "run_accession", None),
]
META_DIR = os.path.join(ROOT, "metagenomics/raw_metagenomics/metadata")
PROC_DIR = os.path.join(ROOT, "metagenomics/processed")


def abund_path(study):
    return os.path.join(PROC_DIR, study, "metaphlan4", "merged_abundance.tsv")


def load_abund(study):
    """Return species-leaf-indexed DataFrame (species x sample), columns = run accessions (str)."""
    p = abund_path(study)
    ab = pd.read_csv(p, sep="\t", skiprows=1, dtype={"clade_name": str})
    ab.columns = [str(c).replace(".mpa4", "") for c in ab.columns]
    sp = ab[ab["clade_name"].str.contains(r"\|s__", regex=True) &
            ~ab["clade_name"].str.contains(r"\|t__", regex=True)].copy()
    sp["species_leaf"] = sp["clade_name"].str.extract(r"\|s__([^|]+)$")[0]
    sample_cols = [c for c in sp.columns if c not in ("clade_name", "species_leaf")]
    sp["_sum"] = sp[sample_cols].sum(axis=1)
    sp = sp.sort_values("_sum", ascending=False).drop_duplicates("species_leaf")
    sp = sp.set_index("species_leaf")[sample_cols].astype(float)
    return sp, sample_cols


def get_case_ctrl(short, study, meta_rel, group_col, case_val, ctrl_val, id_col, sample_cols):
    if short == "hirayama_pd":
        mr = os.path.join(META_DIR, "DRA016410_full.tsv")
        md = pd.read_csv(mr, sep="\t", dtype=str)
        def grp(t):
            t = str(t)
            if t.startswith("I-"): return "PD"
            if t.startswith("N-"): return "Control"
            return "Other"
        md["group"] = md["sample_title"].map(grp)
        md = md.set_index("run_accession")["group"]
        case_ids = [s for s in sample_cols if s in md.index and md[s] == "PD"]
        ctrl_ids = [s for s in sample_cols if s in md.index and md[s] == "Control"]
        return case_ids, ctrl_ids
    md = pd.read_csv(os.path.join(META_DIR, meta_rel), sep="\t", dtype=str)
    case_ids = md.loc[md[group_col] == case_val, id_col].astype(str).tolist()
    ctrl_ids = md.loc[md[group_col] == ctrl_val, id_col].astype(str).tolist()
    case_ids = [s for s in case_ids if s in sample_cols]
    ctrl_ids = [s for s in ctrl_ids if s in sample_cols]
    return case_ids, ctrl_ids


def read_depth(study, sample):
    """Parse '#NNN reads processed' from the per-sample mpa4 tsv header."""
    p = os.path.join(PROC_DIR, study, "metaphlan4", f"{sample}.mpa4.tsv")
    if not os.path.exists(p):
        return np.nan
    try:
        with open(p) as fh:
            for _ in range(8):
                line = fh.readline()
                if not line:
                    break
                m = re.match(r"#(\d+)\s+reads processed", line)
                if m:
                    return float(m.group(1))
    except Exception:
        return np.nan
    return np.nan


# ---------------- nucleus score ----------------
nuc = pd.read_csv(NUCLEUS_TSV, sep="\t", dtype={"species": str})
NUC_SPECIES = nuc["species"].tolist()
assert len(NUC_SPECIES) == 12, len(NUC_SPECIES)


def nucleus_score(sp, samples):
    """log10-mean-of-nucleus score: mean over the 12 nucleus species of
    log10(relabund_fraction + pseudo) per sample.  Higher rel-abund -> higher
    score; disease depletes nucleus -> lower score in cases."""
    present = [s for s in NUC_SPECIES if s in sp.index]
    M = sp.loc[present, samples].astype(float)  # rows species, cols samples (percent 0-100)
    Mfrac = M / 100.0
    pos = Mfrac.values[Mfrac.values > 0]
    pseudo = (pos.min() / 2.0) if pos.size else 1e-6
    L = np.log10(Mfrac.values + pseudo)            # species x sample
    score = L.mean(axis=0)                          # mean over species per sample
    return pd.Series(score, index=samples), len(present)


# ---------------- alpha diversity ----------------
def shannon_richness(sp, samples):
    M = sp[samples].astype(float)  # species x sample, percent
    frac = M / M.sum(axis=0)       # renormalise per sample to proportions
    frac = frac.fillna(0.0)
    sh = {}
    rich = {}
    for s in samples:
        v = frac[s].values
        v = v[v > 0]
        sh[s] = float(-(v * np.log(v)).sum()) if v.size else 0.0
        rich[s] = int((M[s].values > 0).sum())
    return pd.Series(sh), pd.Series(rich)


# ---------------- GMHI ----------------
GMHI_MH = [  # health-prevalent (7)
    "Alistipes_senegalensis", "Bacteroidales_bacterium_ph8",
    "Bifidobacterium_adolescentis", "Bifidobacterium_angulatum",
    "Bifidobacterium_catenulatum", "Lachnospiraceae_bacterium_8_1_57FAA",
    "Sutterella_wadsworthensis",
]
GMHI_MN = [  # health-scarce (43)
    "Anaerotruncus_colihominis", "Atopobium_parvulum", "Bifidobacterium_dentium",
    "Blautia_producta", "candidate_division_TM7_single_cell_isolate_TM7c",
    "Clostridiales_bacterium_1_7_47FAA", "Clostridium_asparagiforme",
    "Clostridium_bolteae", "Clostridium_citroniae", "Clostridium_clostridioforme",
    "Clostridium_hathewayi", "Clostridium_nexile", "Clostridium_ramosum",
    "Clostridium_symbiosum", "Eggerthella_lenta",
    "Erysipelotrichaceae_bacterium_2_2_44A", "Flavonifractor_plautii",
    "Fusobacterium_nucleatum", "Gemella_morbillorum", "Gemella_sanguinis",
    "Granulicatella_adiacens", "Holdemania_filiformis", "Klebsiella_pneumoniae",
    "Lachnospiraceae_bacterium_1_4_56FAA", "Lachnospiraceae_bacterium_2_1_58FAA",
    "Lachnospiraceae_bacterium_3_1_57FAA_CT1", "Lachnospiraceae_bacterium_5_1_57FAA",
    "Lachnospiraceae_bacterium_9_1_43BFAA", "Lactobacillus_salivarius",
    "Peptostreptococcus_stomatis", "Ruminococcaceae_bacterium_D16",
    "Ruminococcus_gnavus", "Solobacterium_moorei", "Streptococcus_anginosus",
    "Streptococcus_australis", "Streptococcus_gordonii", "Streptococcus_infantis",
    "Streptococcus_mitis_oralis_pneumoniae", "Streptococcus_sanguinis",
    "Streptococcus_vestibularis", "Subdoligranulum_sp_4_3_54A2FAA",
    "Subdoligranulum_variabile", "Veillonella_atypica",
]

# Curated rename map: GMHI original name -> MetaPhlAn4 leaf name (vJan25 CHOCOPhlAnSGB).
# Built by auditing epithet matches against the cohort species universe.
GMHI_RENAME = {
    "Clostridium_bolteae": "Enterocloster_bolteae",
    "Clostridium_citroniae": "Enterocloster_citroniae",
    "Clostridium_clostridioforme": "Enterocloster_clostridioformis",
    "Clostridium_hathewayi": "Hungatella_hathewayi",
    "Clostridium_symbiosum": "Clostridium_symbiosum",
    "Clostridium_asparagiforme": "Enterocloster_asparagiformis",
    "Ruminococcus_gnavus": "Mediterraneibacter_gnavus",
    "Lactobacillus_salivarius": "Ligilactobacillus_salivarius",
    "Atopobium_parvulum": "Lancefieldella_parvula",
    "Streptococcus_mitis_oralis_pneumoniae": "Streptococcus_mitis",
}


def build_gmhi_map(universe):
    """Map each GMHI species to an MPA4 leaf present in `universe`.
    Strategy: (1) exact name; (2) curated rename; (3) genus_epithet exact;
    (4) unique epithet match across universe. Return dict + match log."""
    uni = set(universe)
    # epithet index: epithet -> list of full leaves
    epi = {}
    for u in universe:
        parts = u.split("_")
        if len(parts) >= 2:
            epi.setdefault(parts[-1].lower(), []).append(u)

    def match_one(name):
        if name in uni:
            return name, "exact"
        if name in GMHI_RENAME and GMHI_RENAME[name] in uni:
            return GMHI_RENAME[name], "rename"
        # NOTE: a loose epithet-only fallback was tested but produced a
        # taxonomically false match (Subdoligranulum_variabile ->
        # Isoptericola_variabilis, an unrelated actinobacterium), so it is
        # disabled. Only exact names + a hand-curated genus-rename table count.
        return None, "unmatched"

    mapping = {}
    log = []
    for name in GMHI_MH + GMHI_MN:
        m, how = match_one(name)
        log.append((name, m, how))
        if m is not None:
            mapping[name] = m
    return mapping, log


def gmhi_score(sp, samples, mapping):
    """GMHI = log10( (mean rel-abund frac over matched MH) / (mean over matched MN) )
    Following Gupta 2020: use only species present (>0) per sample for the
    Shannon-weighted version is the full formula, but the published simplified
    health index uses the ratio of (sum/N) terms. We compute the (sum/N) ratio."""
    mh = [mapping[s] for s in GMHI_MH if s in mapping and mapping[s] in sp.index]
    mn = [mapping[s] for s in GMHI_MN if s in mapping and mapping[s] in sp.index]
    M = sp[samples].astype(float) / 100.0  # fractions
    eps = 1e-5
    n_mh, n_mn = max(len(mh), 1), max(len(mn), 1)
    sum_mh = M.loc[mh, samples].sum(axis=0) if mh else pd.Series(0.0, index=samples)
    sum_mn = M.loc[mn, samples].sum(axis=0) if mn else pd.Series(0.0, index=samples)
    psi_mh = sum_mh / n_mh
    psi_mn = sum_mn / n_mn
    g = np.log10((psi_mh + eps) / (psi_mn + eps))
    return pd.Series(g.values, index=samples), len(mh), len(mn)


# ---------------- stats helpers ----------------
def hedges_g(x_case, x_ctrl):
    x_case = np.asarray(x_case, float); x_ctrl = np.asarray(x_ctrl, float)
    n1, n2 = len(x_case), len(x_ctrl)
    s1, s2 = x_case.std(ddof=1), x_ctrl.std(ddof=1)
    sp = np.sqrt(((n1-1)*s1**2 + (n2-1)*s2**2) / (n1+n2-2))
    if sp == 0:
        return 0.0, 0.0
    d = (x_case.mean() - x_ctrl.mean()) / sp
    J = 1 - 3/(4*(n1+n2)-9)
    g = J*d
    se = np.sqrt((n1+n2)/(n1*n2) + g**2/(2*(n1+n2)))
    return float(g), float(se)


def dl_pool(gs, ses):
    gs = np.asarray(gs, float); ses = np.asarray(ses, float)
    w = 1/ses**2
    g_fixed = (w*gs).sum()/w.sum()
    Q = (w*(gs-g_fixed)**2).sum()
    k = len(gs)
    C = w.sum() - (w**2).sum()/w.sum()
    tau2 = max(0.0, (Q-(k-1))/C) if C > 0 else 0.0
    w_r = 1/(ses**2+tau2)
    g_dl = (w_r*gs).sum()/w_r.sum()
    se_dl = np.sqrt(1/w_r.sum())
    from scipy.stats import norm
    p = 2*(1-norm.cdf(abs(g_dl/se_dl)))
    return float(g_dl), float(se_dl), float(g_dl-1.96*se_dl), float(g_dl+1.96*se_dl), float(p), float(tau2)


def auroc_case(score_case, score_ctrl, depleted_in_case=True):
    """AUROC with label=case. Nucleus & GMHI are LOWER in cases, so score
    discriminates with sign flipped (use -score as the predictor of case)."""
    y = np.r_[np.ones(len(score_case)), np.zeros(len(score_ctrl))]
    s = np.r_[score_case, score_ctrl]
    pred = -s if depleted_in_case else s
    return float(roc_auc_score(y, pred))


# ============================ MAIN ============================
per_sample_rows = []
partial_rows = []
gmhi_rows = []
corr_rows = []
pooled_raw_g, pooled_raw_se = [], []
pooled_res_g, pooled_res_se = [], []
pooled_gmhi_g, pooled_gmhi_se = [], []

# spearman accumulators (pooled across all samples)
pooled_score, pooled_shannon, pooled_rich, pooled_depth, pooled_gmhi_vals = [], [], [], [], []

gmhi_map_log_printed = False
gmhi_mapping = None
gmhi_match_log = None

for (short, study, meta_rel, gcol, cval, ctrlv, idcol, _pref) in COHORTS:
    sp, sample_cols = load_abund(study)
    case_ids, ctrl_ids = get_case_ctrl(short, study, meta_rel, gcol, cval, ctrlv, idcol, sample_cols)
    samples = case_ids + ctrl_ids
    labels = ["case"]*len(case_ids) + ["control"]*len(ctrl_ids)

    # build GMHI map once (universe = union, but per-cohort presence applied in gmhi_score)
    if gmhi_mapping is None:
        # universe = species seen anywhere in this first cohort + all others combined is ideal;
        # use this cohort's universe to seed, then refine below after loading all.
        pass

    score, n_nuc_present = nucleus_score(sp, samples)
    shannon, richness = shannon_richness(sp, samples)
    depth = pd.Series({s: read_depth(study, s) for s in samples})

    # GMHI mapping built against THIS cohort's species universe (taxonomy identical across cohorts)
    mapping, mlog = build_gmhi_map(list(sp.index))
    if not gmhi_map_log_printed:
        gmhi_mapping = mapping
        gmhi_match_log = mlog
        gmhi_map_log_printed = True
    gmhi, n_mh, n_mn = gmhi_score(sp, samples, mapping)

    for s in samples:
        grp = "case" if s in set(case_ids) else "control"
        per_sample_rows.append({
            "cohort": short, "Sample": s, "group": grp,
            "nucleus_score": score[s], "shannon": shannon[s],
            "richness": richness[s], "depth_reads": depth[s], "gmhi": gmhi[s],
        })

    # accumulate pooled spearman material
    pooled_score += list(score[samples].values)
    pooled_shannon += list(shannon[samples].values)
    pooled_rich += list(richness[samples].values)
    pooled_depth += list(depth[samples].values)
    pooled_gmhi_vals += list(gmhi[samples].values)

    # ---- CHECK1 spearman per cohort ----
    rho_sh, p_sh = spearmanr(score[samples].values, shannon[samples].values)
    rho_ri, p_ri = spearmanr(score[samples].values, richness[samples].values)
    dvals = depth[samples].values.astype(float)
    if np.isfinite(dvals).sum() > 5:
        rho_dp, p_dp = spearmanr(score[samples].values, dvals, nan_policy="omit")
    else:
        rho_dp, p_dp = np.nan, np.nan

    # ---- raw case/ctrl g on nucleus score ----
    g_raw, se_raw = hedges_g(score[case_ids].values, score[ctrl_ids].values)
    U, p_raw = mannwhitneyu(score[case_ids].values, score[ctrl_ids].values, alternative="two-sided")

    # ---- residualise out shannon (and richness) via OLS, MW on residuals ----
    import numpy.linalg as la
    def residualise(y, covars):
        Xc = np.column_stack([np.ones(len(y))] + covars)
        beta, *_ = la.lstsq(Xc, y, rcond=None)
        return y - Xc @ beta
    yv = score[samples].values
    shv = shannon[samples].values
    riv = richness[samples].values.astype(float)
    res_sh = residualise(yv, [shv])
    res_shri = residualise(yv, [shv, riv])
    res_sh = pd.Series(res_sh, index=samples)
    res_shri = pd.Series(res_shri, index=samples)
    g_res_sh, se_res_sh = hedges_g(res_sh[case_ids].values, res_sh[ctrl_ids].values)
    U2, p_res_sh = mannwhitneyu(res_sh[case_ids].values, res_sh[ctrl_ids].values, alternative="two-sided")
    g_res_shri, se_res_shri = hedges_g(res_shri[case_ids].values, res_shri[ctrl_ids].values)
    U3, p_res_shri = mannwhitneyu(res_shri[case_ids].values, res_shri[ctrl_ids].values, alternative="two-sided")

    pooled_raw_g.append(g_raw); pooled_raw_se.append(se_raw)
    pooled_res_g.append(g_res_sh); pooled_res_se.append(se_res_sh)

    partial_rows.append({
        "cohort": short, "n_case": len(case_ids), "n_ctrl": len(ctrl_ids),
        "n_nucleus_present": n_nuc_present,
        "rho_score_shannon": rho_sh, "p_score_shannon": p_sh,
        "rho_score_richness": rho_ri, "p_score_richness": p_ri,
        "rho_score_depth": rho_dp, "p_score_depth": p_dp,
        "g_raw": g_raw, "g_raw_se": se_raw, "p_raw": p_raw,
        "g_resid_shannon": g_res_sh, "g_resid_shannon_se": se_res_sh, "p_resid_shannon": p_res_sh,
        "g_resid_shannon_richness": g_res_shri, "g_resid_shannon_richness_se": se_res_shri,
        "p_resid_shannon_richness": p_res_shri,
    })

    # ---- CHECK2 GMHI ----
    auroc_nuc = auroc_case(score[case_ids].values, score[ctrl_ids].values, depleted_in_case=True)
    auroc_gmhi = auroc_case(gmhi[case_ids].values, gmhi[ctrl_ids].values, depleted_in_case=True)
    g_gmhi, se_gmhi = hedges_g(gmhi[case_ids].values, gmhi[ctrl_ids].values)
    Ug, p_gmhi = mannwhitneyu(gmhi[case_ids].values, gmhi[ctrl_ids].values, alternative="two-sided")
    pooled_gmhi_g.append(g_gmhi); pooled_gmhi_se.append(se_gmhi)
    rho_ng, p_ng = spearmanr(score[samples].values, gmhi[samples].values)

    gmhi_rows.append({
        "cohort": short, "n_case": len(case_ids), "n_ctrl": len(ctrl_ids),
        "gmhi_n_MH_matched": n_mh, "gmhi_n_MN_matched": n_mn,
        "auroc_nucleus": auroc_nuc, "auroc_gmhi": auroc_gmhi,
        "g_nucleus": g_raw, "g_nucleus_se": se_raw,
        "g_gmhi": g_gmhi, "g_gmhi_se": se_gmhi, "p_gmhi": p_gmhi,
        "rho_nucleus_gmhi": rho_ng, "p_nucleus_gmhi": p_ng,
    })
    print(f"[{short}] nuc_present={n_nuc_present} GMHI MH={n_mh}/7 MN={n_mn}/43 | "
          f"rho_sh={rho_sh:.3f} g_raw={g_raw:.3f} g_res_sh={g_res_sh:.3f} | "
          f"AUROC nuc={auroc_nuc:.3f} gmhi={auroc_gmhi:.3f} rho_nuc_gmhi={rho_ng:.3f}", flush=True)

# ---- pooled spearman ----
def pooled_spear(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[m], b[m])

rho_sh_pool, p_sh_pool = pooled_spear(pooled_score, pooled_shannon)
rho_ri_pool, p_ri_pool = pooled_spear(pooled_score, pooled_rich)
rho_dp_pool, p_dp_pool = pooled_spear(pooled_score, pooled_depth)
rho_ng_pool, p_ng_pool = pooled_spear(pooled_score, pooled_gmhi_vals)

# ---- DL pools ----
pool_raw = dl_pool(pooled_raw_g, pooled_raw_se)
pool_res = dl_pool(pooled_res_g, pooled_res_se)
pool_gmhi = dl_pool(pooled_gmhi_g, pooled_gmhi_se)

# ---- write outputs ----
ps = pd.DataFrame(per_sample_rows)
ps.to_csv(os.path.join(OUTDIR, "load_richness_v13.tsv"), sep="\t", index=False)

pr = pd.DataFrame(partial_rows)
# append pooled rows
pr_pool = pd.DataFrame([{
    "cohort": "POOLED_DL", "n_case": int(pr["n_case"].sum()), "n_ctrl": int(pr["n_ctrl"].sum()),
    "n_nucleus_present": np.nan,
    "rho_score_shannon": rho_sh_pool, "p_score_shannon": p_sh_pool,
    "rho_score_richness": rho_ri_pool, "p_score_richness": p_ri_pool,
    "rho_score_depth": rho_dp_pool, "p_score_depth": p_dp_pool,
    "g_raw": pool_raw[0], "g_raw_se": pool_raw[1], "p_raw": pool_raw[4],
    "g_resid_shannon": pool_res[0], "g_resid_shannon_se": pool_res[1], "p_resid_shannon": pool_res[4],
    "g_resid_shannon_richness": np.nan, "g_resid_shannon_richness_se": np.nan,
    "p_resid_shannon_richness": np.nan,
}])
pr_all = pd.concat([pr, pr_pool], ignore_index=True)
pr_all.to_csv(os.path.join(OUTDIR, "load_partial_results.tsv"), sep="\t", index=False)

gr = pd.DataFrame(gmhi_rows)
gr_pool = pd.DataFrame([{
    "cohort": "POOLED_DL", "n_case": int(gr["n_case"].sum()), "n_ctrl": int(gr["n_ctrl"].sum()),
    "gmhi_n_MH_matched": gr["gmhi_n_MH_matched"].iloc[0], "gmhi_n_MN_matched": gr["gmhi_n_MN_matched"].iloc[0],
    "auroc_nucleus": gr["auroc_nucleus"].mean(), "auroc_gmhi": gr["auroc_gmhi"].mean(),
    "g_nucleus": pool_raw[0], "g_nucleus_se": pool_raw[1],
    "g_gmhi": pool_gmhi[0], "g_gmhi_se": pool_gmhi[1], "p_gmhi": pool_gmhi[4],
    "rho_nucleus_gmhi": rho_ng_pool, "p_nucleus_gmhi": p_ng_pool,
}])
gr_all = pd.concat([gr, gr_pool], ignore_index=True)
gr_all.to_csv(os.path.join(OUTDIR, "gmhi_vs_nucleus.tsv"), sep="\t", index=False)

# ---- GMHI mapping audit ----
audit = pd.DataFrame(gmhi_match_log, columns=["gmhi_species", "mpa4_leaf", "match_type"])
audit["list"] = ["MH" if x in GMHI_MH else "MN" for x in audit["gmhi_species"]]
audit.to_csv(os.path.join(OUTDIR, "gmhi_species_map_audit.tsv"), sep="\t", index=False)

summary = {
    "pool_raw_g": pool_raw, "pool_resid_shannon_g": pool_res, "pool_gmhi_g": pool_gmhi,
    "rho_score_shannon_pool": [rho_sh_pool, p_sh_pool],
    "rho_score_richness_pool": [rho_ri_pool, p_ri_pool],
    "rho_score_depth_pool": [rho_dp_pool, p_dp_pool],
    "rho_nucleus_gmhi_pool": [rho_ng_pool, p_ng_pool],
    "auroc_nucleus_mean": float(gr["auroc_nucleus"].mean()),
    "auroc_gmhi_mean": float(gr["auroc_gmhi"].mean()),
    "gmhi_MH_matched": int(gr["gmhi_n_MH_matched"].iloc[0]),
    "gmhi_MN_matched": int(gr["gmhi_n_MN_matched"].iloc[0]),
    "gmhi_MH_total": 7, "gmhi_MN_total": 43,
}
with open(os.path.join(OUTDIR, "summary.json"), "w") as fh:
    json.dump(summary, fh, indent=2, default=float)

print("\n==== POOLED ====")
print(f"rho score-shannon pooled = {rho_sh_pool:.3f} (p={p_sh_pool:.2e})")
print(f"rho score-richness pooled = {rho_ri_pool:.3f} (p={p_ri_pool:.2e})")
print(f"rho score-depth pooled = {rho_dp_pool:.3f} (p={p_dp_pool:.2e})")
print(f"DL g raw            = {pool_raw[0]:.3f} [{pool_raw[2]:.3f},{pool_raw[3]:.3f}] p={pool_raw[4]:.2e}")
print(f"DL g resid-shannon  = {pool_res[0]:.3f} [{pool_res[2]:.3f},{pool_res[3]:.3f}] p={pool_res[4]:.2e}")
print(f"DL g GMHI           = {pool_gmhi[0]:.3f} [{pool_gmhi[2]:.3f},{pool_gmhi[3]:.3f}] p={pool_gmhi[4]:.2e}")
print(f"AUROC nucleus mean={gr['auroc_nucleus'].mean():.3f}  GMHI mean={gr['auroc_gmhi'].mean():.3f}")
print(f"rho nucleus-GMHI pooled = {rho_ng_pool:.3f} (p={p_ng_pool:.2e})")
print(f"GMHI matched MH={gr['gmhi_n_MH_matched'].iloc[0]}/7  MN={gr['gmhi_n_MN_matched'].iloc[0]}/43")
print("DONE")
