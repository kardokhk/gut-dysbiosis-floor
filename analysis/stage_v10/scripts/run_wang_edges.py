#!/usr/bin/env python3
"""WANG-only B.2 edge runner. Uses logic from run_edges.py but only WANG cohort."""
import sys
sys.path.insert(0, '/home/kardokhk/work/Omics/analysis/analysis/stage_v10/scripts')
from pathlib import Path
import json
import numpy as np
import pandas as pd
from run_edges import load_cohort, run_b2, OUT, COHORTS, FDR_THRESH, RHO_THRESH

cohort = 'WANG_ESRD_2020'
cfg = COHORTS[cohort]
print(f'[{cohort}] loading...', flush=True)
sp_raw, mb_raw, sp_clr, mb_z, md = load_cohort(cohort, cfg['nan_to_zero'])
all_samples = list(set(sp_raw.index) & set(mb_raw.index) & set(sp_clr.index) & set(mb_z.index) & set(md.index))
print(f'  common samples = {len(all_samples)}', flush=True)
strata = list(cfg['strata']) + ['pooled']
results = {}
for stratum in strata:
    if stratum == 'pooled':
        samples = [s for s in all_samples if s in md.index]
    else:
        sel = md[md['Study.Group'] == stratum].index
        samples = [s for s in all_samples if s in sel]
    outdir = OUT / cohort / stratum
    outdir.mkdir(parents=True, exist_ok=True)
    print(f'  [{stratum}] n_samples={len(samples)}', flush=True)
    res = run_b2(cohort, stratum, sp_raw, mb_raw, sp_clr, mb_z, samples)
    primary, info, all_df, sens = res
    if primary is None:
        primary = pd.DataFrame(); all_df = pd.DataFrame(); sens = pd.DataFrame()
    primary.to_csv(outdir/'edges_primary.tsv', sep='\t', index=False)
    if all_df is not None and len(all_df):
        all_df.to_csv(outdir/'edges_all_tested.tsv', sep='\t', index=False)
    if sens is not None and len(sens):
        sens.to_csv(outdir/'edges_sensitivity.tsv', sep='\t', index=False)
    results[stratum] = {
        'n_samples': len(samples),
        'n_pairs_tested': info['n_pairs_tested'],
        'n_pairs_passed_gate': info['n_pairs_passed_gate'],
        'n_edges_primary': info['n_edges_primary'],
        'n_edges_sensitivity': int(len(sens)) if sens is not None else 0,
    }
    print(f'    -> primary={info["n_edges_primary"]}, sensitivity={results[stratum]["n_edges_sensitivity"]}', flush=True)

with open(OUT/'wang_b2_log.json','w') as f:
    json.dump(results, f, indent=2)
print('WANG DONE')
print(json.dumps(results, indent=2))
