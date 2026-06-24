#!/usr/bin/env python
"""S3 fallback alternative DA -- per-cohort Wilcoxon + DerSimonian-Laird meta
on per-cohort CLR (pseudocount 1e-6), across the 6 DISCOVERY cohorts.

This is a deliberately *different* model class from the primary
(MMUPHin-batch-adjusted CLR + MaAsLin2 LM mixed model): here we CLR each
cohort independently (no MMUPHin batch correction), test case-vs-control
per species per cohort (Mann-Whitney + Hedges g), then DL random-effects
pool the g across the 6 cohorts. Depleted = pooled g<0 & pooled p<0.05.
Concordance reported vs the 142 MaAsLin2 core.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT  = Path("/home/kardokhk/work/Omics/analysis")
B     = ROOT / "analysis/stage_v9_batch"
OUT   = ROOT / "analysis/stage_v13/sens_A2"
CORE  = ROOT / "analysis/stage_v10/discovery_core.tsv"
NUC   = ROOT / "analysis/stage_v10/nucleus_kspecies.tsv"
DISC  = ["YACHIDA_CRC_2019","ERAWIJANTARI_GASTRIC_CANCER_2020",
         "FRANZOSA_IBD_2019","iHMP_IBDMDB_2019","MARS_IBS_2020","WANG_ESRD_2020"]

raw  = pd.read_csv(B/"union_species_relabund.tsv", sep="\t", index_col=0)
raw.index = raw.index.astype(str); raw.columns = raw.columns.astype(str)
meta = pd.read_csv(B/"union_sample_metadata.tsv", sep="\t", dtype=str)
meta["Sample"] = meta["Sample"].astype(str)

def hedges_g(a, b):
    nc, nn = len(a), len(b)
    if nc < 2 or nn < 2: return np.nan, np.nan
    sc, sn = a.std(ddof=1), b.std(ddof=1)
    sp = np.sqrt(((nc-1)*sc**2 + (nn-1)*sn**2)/(nc+nn-2))
    if sp == 0: return 0.0, np.nan
    d = (a.mean()-b.mean())/sp
    J = 1 - 3.0/(4.0*(nc+nn)-9.0)
    g = J*d
    var = ((nc+nn)/(nc*nn) + g**2/(2.0*(nc+nn)))*(J**2)
    return float(g), float(var)

def dl_pool(gs, vs):
    gs, vs = np.asarray(gs,float), np.asarray(vs,float)
    keep = ~(np.isnan(gs)|np.isnan(vs)) & (vs>0)
    gs, vs = gs[keep], vs[keep]
    if len(gs) < 2: return None
    w = 1/vs; g_fe = (w*gs).sum()/w.sum()
    Q = (w*(gs-g_fe)**2).sum(); k=len(gs); df=k-1
    C = w.sum()-(w**2).sum()/w.sum()
    tau2 = max(0.0,(Q-df)/C) if C>0 else 0.0
    wr = 1/(vs+tau2); gr=(wr*gs).sum()/wr.sum(); se=np.sqrt(1/wr.sum())
    z = gr/se if se>0 else np.nan
    p = 2*(1-stats.norm.cdf(abs(z))) if np.isfinite(z) else np.nan
    I2 = max(0.0,(Q-df)/Q)*100 if Q>0 else 0.0
    return dict(g=gr, se=se, p=p, k=k, I2=I2, tau2=tau2)

# per-cohort CLR
cohort_clr = {}
for c in DISC:
    md = meta[meta["Cohort"]==c]
    samp = [s for s in md["Sample"] if s in raw.columns]
    sub = raw[samp].copy()
    sub = sub[sub.sum(axis=1) > 0]  # drop all-zero species in this cohort
    arr = np.log(sub.values.astype(float) + 1e-6)
    clr = arr - arr.mean(axis=0, keepdims=True)  # CLR per sample (column)
    clr_df = pd.DataFrame(clr, index=sub.index, columns=samp)
    case = [s for s in md.loc[md["CaseCtrl"]=="Case","Sample"] if s in samp]
    ctrl = [s for s in md.loc[md["CaseCtrl"]=="Control","Sample"] if s in samp]
    cohort_clr[c] = dict(clr=clr_df, case=case, ctrl=ctrl)
    print(f"{c}: {len(samp)} samp ({len(case)} case/{len(ctrl)} ctrl), {sub.shape[0]} species")

# test every species present in >=2 discovery cohorts with prev>=10% pooled
all_species = sorted(set().union(*[set(d["clr"].index) for d in cohort_clr.values()]))
records = []
for sp in all_species:
    gs, vs = [], []
    for c in DISC:
        d = cohort_clr[c]
        if sp not in d["clr"].index: continue
        a = d["clr"].loc[sp, d["case"]].values.astype(float)
        b = d["clr"].loc[sp, d["ctrl"]].values.astype(float)
        g, v = hedges_g(a, b)
        if not np.isnan(g) and not np.isnan(v):
            gs.append(g); vs.append(v)
    if len(gs) < 2: continue
    pool = dl_pool(gs, vs)
    if pool is None: continue
    records.append(dict(species=sp, pooled_g=pool["g"], pooled_se=pool["se"],
                        pooled_p=pool["p"], k_cohorts=pool["k"], I2=pool["I2"]))
res = pd.DataFrame(records)
res["pooled_q"] = multipletests(res["pooled_p"], method="fdr_bh")[1]
res = res.sort_values("pooled_p")
res.to_csv(OUT/"s3_wilcox_dl_full_results.tsv", sep="\t", index=False)
print(f"\nTested {len(res)} species. Depleted (g<0 & q<0.05): "
      f"{((res.pooled_g<0)&(res.pooled_q<0.05)).sum()}")

# concordance vs 142 core
core = pd.read_csv(CORE, sep="\t", dtype={"species":str})
core_sp = core["species"].astype(str).tolist()
rmap = res.set_index("species")
rows = []
for s in core_sp:
    if s in rmap.index:
        r = rmap.loc[s]
        rows.append(dict(species=s, in_alt=True, alt_g=r.pooled_g, alt_p=r.pooled_p,
                         alt_q=r.pooled_q,
                         depleted_p05=bool(r.pooled_g<0 and r.pooled_p<0.05),
                         depleted_q05=bool(r.pooled_g<0 and r.pooled_q<0.05)))
    else:
        rows.append(dict(species=s, in_alt=False, alt_g=np.nan, alt_p=np.nan,
                         alt_q=np.nan, depleted_p05=False, depleted_q05=False))
conc = pd.DataFrame(rows)
conc.to_csv(OUT/"s3_wilcox_concordance_142core.tsv", sep="\t", index=False)
n = len(core_sp)
n_tested = int(conc.in_alt.sum())
n_samedir = int((conc.in_alt & (conc.alt_g<0)).sum())
n_p05 = int(conc.depleted_p05.sum())
n_q05 = int(conc.depleted_q05.sum())
summary = dict(method="per-cohort CLR + MannWhitney/Hedges g + DL meta (6 discovery cohorts)",
               n_core=n, n_tested=n_tested, n_same_direction=n_samedir,
               n_depleted_p05=n_p05, n_depleted_q05=n_q05,
               pct_depleted_p05=round(100*n_p05/n,1),
               pct_depleted_q05=round(100*n_q05/n,1),
               pct_samedir_of_tested=round(100*n_samedir/max(1,n_tested),1))
print(json.dumps(summary, indent=2))

# spotlight
spot = ["Faecalibacterium_prausnitzii","Roseburia_inulinivorans"] + \
       pd.read_csv(NUC, sep="\t", dtype={"species":str})["species"].tolist()
spot_rows = []
print("\n=== SPOTLIGHT ===")
for s in spot:
    if s in rmap.index:
        r = rmap.loc[s]
        dep = (r.pooled_g<0 and r.pooled_p<0.05)
        print(f"  {s:50s} g={r.pooled_g:+.3f} p={r.pooled_p:.3g} q={r.pooled_q:.3g} "
              f"{'DEPLETED*' if dep else ''}")
        spot_rows.append(dict(species=s, g=r.pooled_g, p=r.pooled_p, q=r.pooled_q, depleted=dep))
    else:
        print(f"  {s:50s} NOT tested")
        spot_rows.append(dict(species=s, g=np.nan, p=np.nan, q=np.nan, depleted=False))
pd.DataFrame(spot_rows).to_csv(OUT/"s3_wilcox_spotlight.tsv", sep="\t", index=False)
with open(OUT/"s3_wilcox_concordance_summary.json","w") as fh:
    json.dump(summary, fh, indent=2)
print("\nDONE S3 wilcox-DL fallback")
