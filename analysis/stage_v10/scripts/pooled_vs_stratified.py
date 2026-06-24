#!/usr/bin/env python3
"""
Pooled-vs-stratified audit on the new platform-matched primary edge set.

For each cohort:
  pooled edges (from cohort/pooled/edges_primary.tsv)
  stratum edges (union of all non-pooled strata)
  metrics:
    pooled_only_count          (in pooled, not in any stratum)
    stratum_only_count         (in any stratum, not in pooled)
    in_both_count
    sign_flipped_count         (in both but sign(rho) disagrees with pooled)
    pooled_only_spurious_pct   = pooled_only / pooled_total
    stratum_only_masked_pct    = stratum_only / stratum_union_total
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path('/home/kardokhk/work/Omics/analysis/analysis')
OUT = ROOT / 'stage_v10'

COHORTS = ['YACHIDA_CRC_2019','ERAWIJANTARI_GASTRIC_CANCER_2020','FRANZOSA_IBD_2019','iHMP_IBDMDB_2019','MARS_IBS_2020','WANG_ESRD_2020']

def load(d):
    f = d/'edges_primary.tsv'
    if not f.exists() or f.stat().st_size == 0: return pd.DataFrame()
    try:
        return pd.read_csv(f, sep='\t')
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

rows = []
for c in COHORTS:
    cdir = OUT/c
    if not cdir.exists(): continue
    pooled = load(cdir/'pooled')
    stratum_dfs = []
    for s in cdir.iterdir():
        if not s.is_dir() or s.name == 'pooled': continue
        df = load(s)
        if len(df):
            df['stratum'] = s.name
            stratum_dfs.append(df)
    strat_union = pd.concat(stratum_dfs, ignore_index=True) if stratum_dfs else pd.DataFrame()
    p_keys = set(zip(pooled.get('species', []), pooled.get('metabolite', []))) if len(pooled) else set()
    s_keys = set(zip(strat_union.get('species', []), strat_union.get('metabolite', []))) if len(strat_union) else set()
    in_both = p_keys & s_keys
    pooled_only = p_keys - s_keys
    strat_only = s_keys - p_keys
    flipped = 0
    if in_both and len(pooled) and len(strat_union):
        p_signs = dict(zip(zip(pooled['species'], pooled['metabolite']),
                            (pooled['rho']>0).astype(int)))
        # pick any one stratum row per key for comparison (sign-flip = at least one stratum disagrees)
        s_by_key = strat_union.groupby(['species','metabolite'])['rho'].apply(list)
        for k in in_both:
            p_sign = p_signs[k]
            s_signs = [1 if r>0 else 0 for r in s_by_key.loc[k]]
            if any(s != p_sign for s in s_signs):
                flipped += 1
    p_tot = len(p_keys); s_tot = len(s_keys)
    rows.append({
        'cohort': c,
        'pooled_n_edges': p_tot,
        'stratum_union_n_edges': s_tot,
        'in_both': len(in_both),
        'pooled_only': len(pooled_only),
        'stratum_only': len(strat_only),
        'sign_flipped': flipped,
        'pooled_only_spurious_pct': (len(pooled_only)/p_tot*100) if p_tot else 0.0,
        'stratum_only_masked_pct': (len(strat_only)/s_tot*100) if s_tot else 0.0,
    })

df = pd.DataFrame(rows)
df.to_csv(OUT/'pooled_vs_stratified_v10.tsv', sep='\t', index=False)
summary = {
    'cohorts': df.to_dict('records'),
    'total_pooled_only': int(df['pooled_only'].sum()),
    'total_stratum_only': int(df['stratum_only'].sum()),
    'total_sign_flipped': int(df['sign_flipped'].sum()),
    'mean_pooled_only_spurious_pct': float(df['pooled_only_spurious_pct'].mean()),
    'mean_stratum_only_masked_pct': float(df['stratum_only_masked_pct'].mean()),
}
with open(OUT/'pooled_vs_stratified_summary.json','w') as f:
    json.dump(summary, f, indent=2)
print(df.to_string(index=False))
print(json.dumps(summary, indent=2))
