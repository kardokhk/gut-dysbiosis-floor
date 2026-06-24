#!/usr/bin/env python
"""Stage v14 downstream recompute at the 18-species nucleus across TEN held-out cohorts.

Recomputes, headline-consistent (full-table CLR nucleus score, the same score
used for the pooled g):
  1. Per-cohort L2-penalised logistic-regression classifier AUROC (18 species) +
     one-feature score AUROC.
  2. Microbial-load / alpha-diversity sensitivity: Spearman of the score vs
     Shannon, richness, read depth; Hedges g after residualising Shannon; DL pools.
  3. GMHI (Gupta 2020) benchmark: per-cohort case/control AUROC + pooled DL g +
     score correlation, nucleus vs GMHI.

Ten cohorts: 7 original (metagenomics/processed/<STUDY>/metaphlan4) + 3 new
(stage_v13/new_cohorts/<X>/merged_abundance.tsv).
"""
import os, re, json, sys
from pathlib import Path
import numpy as np
import numpy.linalg as la
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path("/home/kardokhk/work/Omics/analysis")
OUT = ROOT / "analysis/stage_v14"
PROC = ROOT / "metagenomics/processed"
META = ROOT / "metagenomics/raw_metagenomics/metadata"
NEW = ROOT / "analysis/stage_v13/new_cohorts"
PSEUDO = 1e-6

sys.path.insert(0, str(ROOT / "analysis/stage_external_validation"))
from _validate_lib import load_abund

NUCLEUS = json.load(open(OUT / "nucleus_selection_k10.json"))["nucleus_species"]
print(f"Nucleus k = {len(NUCLEUS)}")

# ---- ten cohorts: abundance path + label loader ----
COHORTS = [
    ("hirayama_pd", "PD",   PROC/"HIRAYAMA_PD_2024/metaphlan4/merged_abundance.tsv", "hirayama", None),
    ("zeller_crc",  "CRC",  PROC/"ZELLER_CRC_2014/metaphlan4/merged_abundance.tsv",
        META/"ZELLER_CRC_2014/ZELLER_CRC_2014_metadata.tsv", ("Study.Group","CRC","Control","run_accession")),
    ("wallen_pd",   "PD",   PROC/"WALLEN_PD_2022/metaphlan4/merged_abundance.tsv",
        META/"WALLEN_PD_2022/WALLEN_PD_2022_metadata.tsv", ("Study.Group","PD","Control","run_accession")),
    ("karlsson_t2d","T2D",  PROC/"KARLSSON_T2D_2013/metaphlan4/merged_abundance.tsv",
        META/"KARLSSON_T2D_2013/KARLSSON_T2D_2013_metadata.tsv", ("Study.Group","T2D","Control","run_accession")),
    ("heq_cd",      "pCD",  PROC/"HEQ_CD_2017/metaphlan4/merged_abundance.tsv",
        META/"HEQ_CD_2017/metadata.tsv", ("Study_Group","CD","Control","run_accession")),
    ("imsms_ms",    "MS",   PROC/"IMSMS_MS_2022/metaphlan4/merged_abundance.tsv",
        META/"IMSMS_MS_2022/metadata.tsv", ("Study_Group","MS","Control","run_accession")),
    ("zhuf_scz",    "SCZ",  PROC/"ZHUF_SCZ_2020/metaphlan4/merged_abundance.tsv",
        META/"ZHUF_SCZ_2020/metadata.tsv", ("Study_Group","SCZ","Control","run_accession")),
    ("vervier_ibs", "IBS",  NEW/"VERVIER_IBS_2021/merged_abundance.tsv",
        NEW/"VERVIER_IBS_2021/sample_metadata.tsv", ("CaseCtrl","Case","Control","run_accession")),
    ("qin_t2d",     "T2D",  NEW/"QIN_T2D_2012/merged_abundance.tsv",
        NEW/"QIN_T2D_2012/sample_metadata.tsv", ("CaseCtrl","Case","Control","run_accession")),
    ("li_esrd",     "ESRD", NEW/"LI_ESRD_2023/merged_abundance.tsv",
        NEW/"LI_ESRD_2023/sample_metadata.tsv", ("CaseCtrl","Case","Control","run_accession")),
]


def load_case_ctrl(short, meta, spec, sample_cols):
    if short == "hirayama_pd":
        md = pd.read_csv(META/"DRA016410_full.tsv", sep="\t", dtype=str)
        md["g"] = md["sample_title"].map(lambda t: "PD" if str(t).startswith("I-")
                                         else ("Control" if str(t).startswith("N-") else "X"))
        case = md.loc[md.g=="PD","run_accession"].astype(str).tolist()
        ctrl = md.loc[md.g=="Control","run_accession"].astype(str).tolist()
    else:
        col, cv, ctv, idc = spec
        md = pd.read_csv(meta, sep="\t", dtype=str)
        case = md.loc[md[col]==cv, idc].astype(str).tolist()
        ctrl = md.loc[md[col]==ctv, idc].astype(str).tolist()
    return [s for s in case if s in sample_cols], [s for s in ctrl if s in sample_cols]


def full_table_clr(sp, samples):
    M = sp[samples].values.astype(float); M = np.where(M<0,0.0,M)
    L = np.log(M + PSEUDO); clr = L - L.mean(axis=0, keepdims=True)
    clr_df = pd.DataFrame(clr, index=sp.index, columns=samples)
    present = [s for s in NUCLEUS if s in sp.index]
    return clr_df.loc[present,:].mean(axis=0), len(present)


def shannon_richness(sp, samples):
    M = sp[samples].astype(float); frac = (M/M.sum(axis=0)).fillna(0.0)
    sh, rich = {}, {}
    for s in samples:
        v = frac[s].values; v = v[v>0]
        sh[s] = float(-(v*np.log(v)).sum()) if v.size else 0.0
        rich[s] = int((M[s].values>0).sum())
    return pd.Series(sh), pd.Series(rich)


def read_depth(short, study_dir, sample):
    p = study_dir / f"{sample}.mpa4.tsv"
    if not p.exists(): return np.nan
    try:
        with open(p) as fh:
            for _ in range(8):
                line = fh.readline()
                if not line: break
                m = re.match(r"#(\d+)\s+reads processed", line)
                if m: return float(m.group(1))
    except Exception:
        return np.nan
    return np.nan


def hedges_g(xc, xn):
    xc=np.asarray(xc,float); xn=np.asarray(xn,float); n1,n2=len(xc),len(xn)
    s1,s2=xc.std(ddof=1),xn.std(ddof=1)
    sp=np.sqrt(((n1-1)*s1**2+(n2-1)*s2**2)/(n1+n2-2))
    if sp==0: return 0.0,0.0
    d=(xc.mean()-xn.mean())/sp; J=1-3/(4*(n1+n2)-9); g=J*d
    se=np.sqrt((n1+n2)/(n1*n2)+g**2/(2*(n1+n2)))
    return float(g),float(se)


def dl_pool(gs, ses):
    gs=np.asarray(gs,float); ses=np.asarray(ses,float); w=1/ses**2
    gf=(w*gs).sum()/w.sum(); Q=(w*(gs-gf)**2).sum(); k=len(gs)
    C=w.sum()-(w**2).sum()/w.sum(); tau2=max(0.0,(Q-(k-1))/C) if C>0 else 0.0
    wr=1/(ses**2+tau2); gd=(wr*gs).sum()/wr.sum(); se=np.sqrt(1/wr.sum())
    p=2*(1-norm.cdf(abs(gd/se)))
    return dict(g=float(gd), se=float(se), lo=float(gd-1.96*se), hi=float(gd+1.96*se),
                p=float(p), tau2=float(tau2), Q=float(Q), I2=float(max(0,(Q-(k-1))/Q)*100 if Q>0 else 0), k=k)


def auroc_case(sc, sn, depleted=True):
    y=np.r_[np.ones(len(sc)),np.zeros(len(sn))]; s=np.r_[sc,sn]
    return float(roc_auc_score(y, -s if depleted else s))


# ---- GMHI (unchanged from v13 engine) ----
GMHI_MH = ["Alistipes_senegalensis","Bacteroidales_bacterium_ph8","Bifidobacterium_adolescentis",
    "Bifidobacterium_angulatum","Bifidobacterium_catenulatum","Lachnospiraceae_bacterium_8_1_57FAA",
    "Sutterella_wadsworthensis"]
GMHI_MN = ["Anaerotruncus_colihominis","Atopobium_parvulum","Bifidobacterium_dentium","Blautia_producta",
    "candidate_division_TM7_single_cell_isolate_TM7c","Clostridiales_bacterium_1_7_47FAA",
    "Clostridium_asparagiforme","Clostridium_bolteae","Clostridium_citroniae","Clostridium_clostridioforme",
    "Clostridium_hathewayi","Clostridium_nexile","Clostridium_ramosum","Clostridium_symbiosum",
    "Eggerthella_lenta","Erysipelotrichaceae_bacterium_2_2_44A","Flavonifractor_plautii",
    "Fusobacterium_nucleatum","Gemella_morbillorum","Gemella_sanguinis","Granulicatella_adiacens",
    "Holdemania_filiformis","Klebsiella_pneumoniae","Lachnospiraceae_bacterium_1_4_56FAA",
    "Lachnospiraceae_bacterium_2_1_58FAA","Lachnospiraceae_bacterium_3_1_57FAA_CT1",
    "Lachnospiraceae_bacterium_5_1_57FAA","Lachnospiraceae_bacterium_9_1_43BFAA","Lactobacillus_salivarius",
    "Peptostreptococcus_stomatis","Ruminococcaceae_bacterium_D16","Ruminococcus_gnavus","Solobacterium_moorei",
    "Streptococcus_anginosus","Streptococcus_australis","Streptococcus_gordonii","Streptococcus_infantis",
    "Streptococcus_mitis_oralis_pneumoniae","Streptococcus_sanguinis","Streptococcus_vestibularis",
    "Subdoligranulum_sp_4_3_54A2FAA","Subdoligranulum_variabile","Veillonella_atypica"]
GMHI_RENAME = {"Clostridium_bolteae":"Enterocloster_bolteae","Clostridium_citroniae":"Enterocloster_citroniae",
    "Clostridium_clostridioforme":"Enterocloster_clostridioformis","Clostridium_hathewayi":"Hungatella_hathewayi",
    "Clostridium_symbiosum":"Clostridium_symbiosum","Clostridium_asparagiforme":"Enterocloster_asparagiformis",
    "Ruminococcus_gnavus":"Mediterraneibacter_gnavus","Lactobacillus_salivarius":"Ligilactobacillus_salivarius",
    "Atopobium_parvulum":"Lancefieldella_parvula","Streptococcus_mitis_oralis_pneumoniae":"Streptococcus_mitis"}

def gmhi_map(universe):
    uni=set(universe); mp={}
    for name in GMHI_MH+GMHI_MN:
        if name in uni: mp[name]=name
        elif name in GMHI_RENAME and GMHI_RENAME[name] in uni: mp[name]=GMHI_RENAME[name]
    return mp

def gmhi_score(sp, samples, mp):
    mh=[mp[s] for s in GMHI_MH if s in mp and mp[s] in sp.index]
    mn=[mp[s] for s in GMHI_MN if s in mp and mp[s] in sp.index]
    M=sp[samples].astype(float)/100.0; eps=1e-5
    sum_mh=M.loc[mh,samples].sum(axis=0) if mh else pd.Series(0.0,index=samples)
    sum_mn=M.loc[mn,samples].sum(axis=0) if mn else pd.Series(0.0,index=samples)
    g=np.log10((sum_mh/max(len(mh),1)+eps)/(sum_mn/max(len(mn),1)+eps))
    return pd.Series(g.values,index=samples), len(mh), len(mn)


# ============================ MAIN ============================
clf_rows, load_rows, gmhi_rows = [], [], []
poolc_g, poolc_se = [], []      # raw nucleus g (clr score)
poolr_g, poolr_se = [], []      # shannon-residualised g
poolg_g, poolg_se = [], []      # gmhi g
P_score=[]; P_sh=[]; P_ri=[]; P_dp=[]; P_gm=[]

def residualise(y, covars):
    Xc=np.column_stack([np.ones(len(y))]+covars); beta,*_=la.lstsq(Xc,y,rcond=None)
    return y-Xc@beta

for short, disease, abund, meta, spec in COHORTS:
    sp, scols = load_abund(str(abund)); sp.columns=sp.columns.astype(str); sp.index=sp.index.astype(str)
    case, ctrl = load_case_ctrl(short, meta, spec, scols)
    samples = case+ctrl
    study_dir = abund.parent
    score, npres = full_table_clr(sp, samples)
    sh, rich = shannon_richness(sp, samples)
    depth = pd.Series({s: read_depth(short, study_dir, s) for s in samples})
    mp = gmhi_map(list(sp.index)); gm, n_mh, n_mn = gmhi_score(sp, samples, mp)

    # ---- classifier ----
    present=[s for s in NUCLEUS if s in sp.index]
    X=sp.loc[present, samples].T.values.astype(float); X=np.where(X<0,0,X)
    Xt=np.log10(X+1e-9); y=np.array([1]*len(case)+[0]*len(ctrl))
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=0); aucs=[]
    for tr,te in cv.split(Xt,y):
        scl=StandardScaler().fit(Xt[tr]); clf=LogisticRegression(max_iter=2000,C=0.1,penalty="l2")
        clf.fit(scl.transform(Xt[tr]),y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(scl.transform(Xt[te]))[:,1]))
    auroc_l2=float(np.mean(aucs))
    auroc_score=auroc_case(score[case].values, score[ctrl].values, depleted=True)
    clf_rows.append(dict(cohort=short, disease=disease, n_case=len(case), n_ctrl=len(ctrl),
                         k_present=npres, auroc_l2=auroc_l2, auroc_one_feature=auroc_score))

    # ---- load / residualisation ----
    g_raw,se_raw=hedges_g(score[case].values, score[ctrl].values)
    _,p_raw=mannwhitneyu(score[case].values, score[ctrl].values, alternative="two-sided")
    yv=score[samples].values; shv=sh[samples].values; riv=rich[samples].values.astype(float)
    res_sh=pd.Series(residualise(yv,[shv]),index=samples)
    g_rsh,se_rsh=hedges_g(res_sh[case].values,res_sh[ctrl].values)
    _,p_rsh=mannwhitneyu(res_sh[case].values,res_sh[ctrl].values,alternative="two-sided")
    rho_sh,_=spearmanr(yv,shv); rho_ri,_=spearmanr(yv,riv)
    dv=depth[samples].values.astype(float)
    rho_dp=spearmanr(yv,dv,nan_policy="omit")[0] if np.isfinite(dv).sum()>5 else np.nan
    load_rows.append(dict(cohort=short, disease=disease, n_case=len(case), n_ctrl=len(ctrl),
                          rho_shannon=rho_sh, rho_richness=rho_ri, rho_depth=rho_dp,
                          g_raw=g_raw, g_raw_se=se_raw, p_raw=p_raw,
                          g_resid_shannon=g_rsh, g_resid_shannon_se=se_rsh, p_resid_shannon=p_rsh))
    poolc_g.append(g_raw); poolc_se.append(se_raw); poolr_g.append(g_rsh); poolr_se.append(se_rsh)

    # ---- GMHI ----
    auroc_nuc=auroc_case(score[case].values,score[ctrl].values,depleted=True)
    auroc_gm=auroc_case(gm[case].values,gm[ctrl].values,depleted=True)
    g_gm,se_gm=hedges_g(gm[case].values,gm[ctrl].values)
    rho_ng=spearmanr(yv, gm[samples].values)[0]
    poolg_g.append(g_gm); poolg_se.append(se_gm)
    gmhi_rows.append(dict(cohort=short, disease=disease, n_case=len(case), n_ctrl=len(ctrl),
                          gmhi_MH=n_mh, gmhi_MN=n_mn, auroc_nucleus=auroc_nuc, auroc_gmhi=auroc_gm,
                          g_nucleus=g_raw, g_gmhi=g_gm, g_gmhi_se=se_gm, rho_nucleus_gmhi=rho_ng))
    P_score+=list(yv); P_sh+=list(shv); P_ri+=list(riv); P_dp+=list(dv); P_gm+=list(gm[samples].values)
    print(f"[{short:13s}] k={npres} AUROC_L2={auroc_l2:.3f} AUROC_score={auroc_score:.3f} "
          f"g_raw={g_raw:+.3f} g_resSh={g_rsh:+.3f} | GMHI MH{n_mh}/MN{n_mn} AUROC_gmhi={auroc_gm:.3f} g_gmhi={g_gm:+.3f}", flush=True)

def psp(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float); m=np.isfinite(a)&np.isfinite(b)
    return spearmanr(a[m],b[m])

rho_sh_p=psp(P_score,P_sh); rho_ri_p=psp(P_score,P_ri); rho_dp_p=psp(P_score,P_dp); rho_ng_p=psp(P_score,P_gm)
pool_raw=dl_pool(poolc_g,poolc_se); pool_res=dl_pool(poolr_g,poolr_se); pool_gm=dl_pool(poolg_g,poolg_se)

clf=pd.DataFrame(clf_rows); clf.to_csv(OUT/"classifier_auroc_k18.tsv",sep="\t",index=False)
pd.DataFrame(load_rows).to_csv(OUT/"load_partial_k18.tsv",sep="\t",index=False)
pd.DataFrame(gmhi_rows).to_csv(OUT/"gmhi_vs_nucleus_k18.tsv",sep="\t",index=False)

summary=dict(
    nucleus_k=len(NUCLEUS),
    classifier_auroc_l2_mean=float(clf["auroc_l2"].mean()),
    one_feature_score_auroc_mean=float(clf["auroc_one_feature"].mean()),
    pool_raw_clr_g=pool_raw, pool_resid_shannon_g=pool_res, pool_gmhi_g=pool_gm,
    rho_score_shannon_pool=[rho_sh_p[0],rho_sh_p[1]], rho_score_richness_pool=[rho_ri_p[0],rho_ri_p[1]],
    rho_score_depth_pool=[rho_dp_p[0],rho_dp_p[1]], rho_nucleus_gmhi_pool=[rho_ng_p[0],rho_ng_p[1]],
    auroc_nucleus_mean=float(pd.DataFrame(gmhi_rows)["auroc_nucleus"].mean()),
    auroc_gmhi_mean=float(pd.DataFrame(gmhi_rows)["auroc_gmhi"].mean()),
    nucleus_wins_vs_gmhi=int((pd.DataFrame(gmhi_rows)["auroc_nucleus"]>pd.DataFrame(gmhi_rows)["auroc_gmhi"]).sum()),
    gmhi_MH_matched=int(gmhi_rows[0]["gmhi_MH"]), gmhi_MN_matched=int(gmhi_rows[0]["gmhi_MN"]),
)
json.dump(summary, open(OUT/"downstream_summary_k18.json","w"), indent=2, default=float)

print("\n==== POOLED (k=18, full-table CLR score, ten cohorts) ====")
print(f"classifier AUROC_L2 mean = {summary['classifier_auroc_l2_mean']:.3f}")
print(f"one-feature score AUROC mean = {summary['one_feature_score_auroc_mean']:.3f}")
print(f"DL g raw (clr)       = {pool_raw['g']:.3f} [{pool_raw['lo']:.3f},{pool_raw['hi']:.3f}] p={pool_raw['p']:.4f}")
print(f"DL g resid-shannon   = {pool_res['g']:.3f} [{pool_res['lo']:.3f},{pool_res['hi']:.3f}] p={pool_res['p']:.4f}")
print(f"DL g GMHI            = {pool_gm['g']:.3f} [{pool_gm['lo']:.3f},{pool_gm['hi']:.3f}] p={pool_gm['p']:.4f}")
print(f"rho score-shannon pooled = {rho_sh_p[0]:.3f}  richness {rho_ri_p[0]:.3f}  depth {rho_dp_p[0]:.3f}")
print(f"AUROC nucleus mean={summary['auroc_nucleus_mean']:.3f} GMHI mean={summary['auroc_gmhi_mean']:.3f} "
      f"nucleus_wins={summary['nucleus_wins_vs_gmhi']}/10")
print(f"rho nucleus-GMHI pooled = {rho_ng_p[0]:.3f}   GMHI matched MH={summary['gmhi_MH_matched']}/7 MN={summary['gmhi_MN_matched']}/43")
print("DONE ->", OUT)
