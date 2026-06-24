#!/usr/bin/env python3
"""Build master edges_summary.tsv across all 23 strata (6 cohorts).
Reads edges_primary.tsv + edges_all_tested.tsv for each cohort/stratum.
"""
from pathlib import Path
import pandas as pd

ROOT = Path('/home/kardokhk/work/Omics/analysis/analysis')
OUT = ROOT / 'stage_v10'

PLATFORM = {
    'YACHIDA_CRC_2019':                  'CE-TOF',
    'ERAWIJANTARI_GASTRIC_CANCER_2020':  'CE-TOF',
    'FRANZOSA_IBD_2019':                 'untargeted_LCMS',
    'iHMP_IBDMDB_2019':                  'untargeted_LCMS',
    'MARS_IBS_2020':                     'NMR+tgt',
    'WANG_ESRD_2020':                    'untargeted_GCLCMS',
}
GATE = {
    'YACHIDA_CRC_2019':                  'B4',
    'ERAWIJANTARI_GASTRIC_CANCER_2020':  'B4',
    'FRANZOSA_IBD_2019':                 'B4',
    'iHMP_IBDMDB_2019':                  'B4',
    'MARS_IBS_2020':                     'B4',
    'WANG_ESRD_2020':                    'B2',
}

# Stratum order per cohort
STRATA = {
    'YACHIDA_CRC_2019':                  ['Healthy','HS','MP','Stage_I_II','Stage_III_IV','pooled'],
    'ERAWIJANTARI_GASTRIC_CANCER_2020':  ['Healthy','pooled'],
    'FRANZOSA_IBD_2019':                 ['Control','CD','UC','pooled'],
    'iHMP_IBDMDB_2019':                  ['nonIBD','CD','UC','pooled'],
    'MARS_IBS_2020':                     ['H','C','D','pooled'],
    'WANG_ESRD_2020':                    ['Control','ESRD','pooled'],
}

def safe_read(p):
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(p, sep='\t')
    except pd.errors.EmptyDataError:
        return pd.DataFrame()

rows = []
for cohort, strata in STRATA.items():
    for s in strata:
        d = OUT / cohort / s
        pri = safe_read(d/'edges_primary.tsv')
        allt = safe_read(d/'edges_all_tested.tsv')
        if 'rho' in pri.columns and len(pri):
            neg = float((pri['rho'] < 0).mean())
        else:
            neg = 0.0
        n_edges_primary = len(pri)
        n_edges_negative = int((pri['rho'] < 0).sum()) if 'rho' in pri.columns and len(pri) else 0
        n_pairs_tested = len(allt)
        # passed_gate: in B4 = number of rows in edges_all_tested (those that passed the gate
        # and got a rho); in B2 = same as tested (no metab gate)
        n_pairs_passed_gate = len(allt) if GATE[cohort] == 'B4' else len(allt)
        # n_samples: pull from the all_tested or primary 'n_samples_used' column (max)
        n_samples = 0
        if 'n_samples_used' in allt.columns and len(allt):
            n_samples = int(allt['n_samples_used'].max())
        elif 'n_samples_used' in pri.columns and len(pri):
            n_samples = int(pri['n_samples_used'].max())
        rows.append({
            'cohort': cohort,
            'stratum': s,
            'platform': PLATFORM[cohort],
            'gate_path': GATE[cohort],
            'n_samples': n_samples,
            'n_pairs_tested': n_pairs_tested,
            'n_pairs_passed_gate': n_pairs_passed_gate if GATE[cohort] == 'B4' else 'N/A',
            'n_edges_primary': n_edges_primary,
            'n_edges_negative': n_edges_negative,
            'neg_edge_fraction': round(neg, 4),
        })

df = pd.DataFrame(rows)
df.to_csv(OUT/'edges_summary.tsv', sep='\t', index=False)
print(df.to_string(index=False))
print()
print('TOTAL primary edges across all 23 strata:', df['n_edges_primary'].sum())
print('Per platform:')
print(df.groupby('platform')['n_edges_primary'].sum())
