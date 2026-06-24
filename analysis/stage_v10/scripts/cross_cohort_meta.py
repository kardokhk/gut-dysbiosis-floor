#!/usr/bin/env python3
"""
Discovery-side cross-cohort edge meta on the new primary edges.

For each (species_leaf, HMDB_compound) pair appearing in >=2 cohorts at FDR<=0.05,
compute:
  - per-cohort rho values
  - sign-concordance
  - random-effects DerSimonian-Laird meta on Fisher-z of rho
  - DL pooled z, DL p, n_cohorts
"""
import os, sys, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path('/home/kardokhk/work/Omics/analysis/analysis')
OUT = ROOT / 'stage_v10'
MASTER = pd.read_csv('/home/kardokhk/work/Omics/analysis/metabolomics/harmonised/master/master_compound_index.tsv', sep='\t', dtype=str)

COHORTS = ['YACHIDA_CRC_2019','ERAWIJANTARI_GASTRIC_CANCER_2020','FRANZOSA_IBD_2019','iHMP_IBDMDB_2019','MARS_IBS_2020','WANG_ESRD_2020']

# Build map: cohort_compound_uid -> HMDB / KEGG / canonical
# Master has column Cohort.Compound.UIDs like 'YACHIDA_CRC_2019:YAC__C00163_Propionate;...'
compound_map = {}  # (cohort, raw_metab_id) -> dict with HMDB,KEGG,Canonical.Key,Canonical.Name,super class
for _, row in MASTER.iterrows():
    uids = row.get('Cohort.Compound.UIDs','')
    if pd.isna(uids) or not uids: continue
    info = {'HMDB':row['HMDB'], 'KEGG':row['KEGG'], 'CanonicalKey':row['Canonical.Key'],
            'CanonicalName':row['Canonical.Name'],
            'HMDB.Super.Class':row.get('HMDB.Super.Class',''),
            'HMDB.Class':row.get('HMDB.Class',''),
            'HMDB.Sub.Class':row.get('HMDB.Sub.Class','')}
    for uid in uids.split(';'):
        if ':' in uid:
            c, mid = uid.split(':',1)
            compound_map[(c, mid)] = info


def leaf_name(full_lineage):
    parts = str(full_lineage).split('|')
    for tok in reversed(parts):
        if tok.startswith('s__'):
            return tok[3:]
    return parts[-1]


def fisher_z(r):
    r = np.clip(r, -0.999999, 0.999999)
    return 0.5 * np.log((1+r)/(1-r))


def dl_meta(zs, ns):
    """DerSimonian-Laird random-effects on Fisher-z values."""
    zs = np.asarray(zs, float)
    ns = np.asarray(ns, float)
    se2 = 1.0/(ns-3)  # variance of Fisher-z is 1/(n-3)
    w_fe = 1.0/se2
    z_fe = (w_fe*zs).sum()/w_fe.sum()
    Q = (w_fe*(zs - z_fe)**2).sum()
    k = len(zs)
    if k < 2:
        return z_fe, np.sqrt(1/w_fe.sum()), 0.0
    c = w_fe.sum() - (w_fe**2).sum()/w_fe.sum()
    tau2 = max(0.0, (Q - (k-1))/c) if c>0 else 0.0
    w_re = 1.0/(se2 + tau2)
    z_pool = (w_re*zs).sum()/w_re.sum()
    se_pool = np.sqrt(1.0/w_re.sum())
    return z_pool, se_pool, tau2


def main():
    # collect edges across cohorts; only retain those with FDR<=0.05 per primary
    # primary already encodes FDR<=0.05 & |rho|>=0.3
    all_edges = []
    for cohort in COHORTS:
        cdir = OUT / cohort
        if not cdir.exists(): continue
        for strat_dir in cdir.iterdir():
            if not strat_dir.is_dir(): continue
            stratum = strat_dir.name
            if stratum != 'pooled':  # use pooled for cross-cohort meta to avoid double counting
                continue
            f = strat_dir / 'edges_primary.tsv'
            if not f.exists() or f.stat().st_size == 0: continue
            try:
                df = pd.read_csv(f, sep='\t')
            except pd.errors.EmptyDataError:
                continue
            if not len(df): continue
            df['cohort'] = cohort
            df['stratum'] = stratum
            df['species_leaf'] = df['species'].apply(leaf_name)
            # join to HMDB via master_compound_index
            df['HMDB'] = df['metabolite'].apply(lambda m: compound_map.get((cohort,m),{}).get('HMDB',''))
            df['KEGG'] = df['metabolite'].apply(lambda m: compound_map.get((cohort,m),{}).get('KEGG',''))
            df['CanonicalKey'] = df['metabolite'].apply(lambda m: compound_map.get((cohort,m),{}).get('CanonicalKey',''))
            df['CanonicalName'] = df['metabolite'].apply(lambda m: compound_map.get((cohort,m),{}).get('CanonicalName',''))
            all_edges.append(df)
    if not all_edges:
        print('No edges across cohorts')
        pd.DataFrame().to_csv(OUT/'cross_cohort_edge_meta.tsv', sep='\t', index=False)
        return
    AE = pd.concat(all_edges, ignore_index=True)
    AE.to_csv(OUT/'all_primary_edges_pooled.tsv', sep='\t', index=False)
    # join key: species_leaf + CanonicalKey (fall back to HMDB)
    AE['join_key'] = AE['CanonicalKey'].where(AE['CanonicalKey'].astype(str).str.len() > 0, AE['HMDB'])
    AE = AE[AE['join_key'].astype(str).str.len() > 0]

    # group by (species_leaf, join_key)
    out_rows = []
    for (sp, mb), g in AE.groupby(['species_leaf','join_key']):
        cohorts = g['cohort'].tolist()
        if len(set(cohorts)) < 2:
            continue
        # one rho per cohort (if duplicates, take max abs)
        per = g.loc[g.groupby('cohort')['rho'].apply(lambda x: x.abs().idxmax())]
        rhos = per['rho'].values
        ns = per['n_samples_used'].values
        zs = fisher_z(rhos)
        z_pool, se_pool, tau2 = dl_meta(zs, ns)
        # p value
        from scipy.stats import norm
        z_stat = z_pool / se_pool if se_pool>0 else 0
        p = 2*(1 - norm.cdf(abs(z_stat)))
        sign_concord = float((rhos > 0).all() or (rhos < 0).all())
        row = {
            'species_leaf': sp, 'join_key': mb,
            'CanonicalName': g['CanonicalName'].iloc[0],
            'HMDB': g['HMDB'].iloc[0], 'KEGG': g['KEGG'].iloc[0],
            'n_cohorts': len(per),
            'cohorts': ','.join(per['cohort'].tolist()),
            'rhos': ','.join(f'{r:.4f}' for r in rhos),
            'rho_mean': float(np.mean(rhos)),
            'sign_concordance': sign_concord,
            'fisher_z_pool': float(z_pool),
            'dl_se': float(se_pool),
            'dl_tau2': float(tau2),
            'dl_z': float(z_stat),
            'dl_p': float(p),
        }
        out_rows.append(row)
    if not out_rows:
        pd.DataFrame().to_csv(OUT/'cross_cohort_edge_meta.tsv', sep='\t', index=False)
        print('No multi-cohort edges')
        return
    df = pd.DataFrame(out_rows)
    df['dl_q'] = multipletests(df['dl_p'], method='fdr_bh')[1]
    df = df.sort_values('dl_p')
    df.to_csv(OUT/'cross_cohort_edge_meta.tsv', sep='\t', index=False)
    n_ge2 = len(df)
    n_ge3 = (df['n_cohorts']>=3).sum()
    n_ge2_fdr = ((df['dl_q']<=0.05) & (df['n_cohorts']>=2)).sum()
    n_ge3_fdr = ((df['dl_q']<=0.05) & (df['n_cohorts']>=3)).sum()
    n_concord = int(df['sign_concordance'].sum())
    summary = {
        'n_edges_in_>=2_cohorts': int(n_ge2),
        'n_edges_in_>=3_cohorts': int(n_ge3),
        'n_edges_fdr05_>=2_cohorts': int(n_ge2_fdr),
        'n_edges_fdr05_>=3_cohorts': int(n_ge3_fdr),
        'n_edges_sign_concordant': n_concord,
    }
    with open(OUT/'cross_cohort_edge_meta_summary.json','w') as f:
        json.dump(summary, f, indent=2)
    print('CROSS-COHORT META SUMMARY', summary)

if __name__ == '__main__':
    main()
