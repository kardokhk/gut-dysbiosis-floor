#!/usr/bin/env python3
"""
Stage v10 platform-matched edge re-derivation.

B.4 prevalence-gate path (5 cohorts): YACHIDA, ERAWIJANTARI, FRANZOSA, iHMP, MARS
  - iHMP and MARS: NaN -> 0 on metabolites BEFORE gate
  - species prev >= 0.30
  - metab prev >= 0.35
  - joint prev >= 0.25 AND joint_nonzero >= 15
  - Spearman on joint-present subset; CLR(species) x z(metab)
  - |rho| >= 0.3, BH-FDR <= 0.05 within stratum

B.2 quantitative (1 cohort): WANG_ESRD only
  - species prev >= 0.30
  - no metab prev gate
  - Spearman on FULL stratum; |rho| >= 0.3, BH-FDR <= 0.05
  - sensitivity: species-present-only Spearman
"""
import os, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

ROOT = Path('/home/kardokhk/work/Omics/analysis/analysis')
OUT = ROOT / 'stage_v10'
OUT.mkdir(parents=True, exist_ok=True)

COHORTS = {
    'YACHIDA_CRC_2019':            {'path':'B4', 'nan_to_zero':False, 'strata':['Healthy','HS','MP','Stage_I_II','Stage_III_IV']},
    'ERAWIJANTARI_GASTRIC_CANCER_2020': {'path':'B4', 'nan_to_zero':False, 'strata':['Healthy']},
    'FRANZOSA_IBD_2019':            {'path':'B4', 'nan_to_zero':False, 'strata':['Control','CD','UC']},
    'iHMP_IBDMDB_2019':             {'path':'B4', 'nan_to_zero':True,  'strata':['nonIBD','CD','UC']},
    'MARS_IBS_2020':                {'path':'B4', 'nan_to_zero':True,  'strata':['H','C','D']},
    'WANG_ESRD_2020':               {'path':'B2', 'nan_to_zero':False, 'strata':['Control','ESRD']},
}

SP_PREV = 0.30
MB_PREV = 0.35
JOINT_PREV = 0.25
JOINT_FLOOR = 15
RHO_THRESH = 0.30
FDR_THRESH = 0.05


def leaf_name(full_lineage: str) -> str:
    """Extract last s__ token; fallback to last segment."""
    parts = str(full_lineage).split('|')
    for tok in reversed(parts):
        if tok.startswith('s__'):
            return tok[3:]
    return parts[-1]


def load_cohort(cohort, nan_to_zero):
    base = ROOT / 'stage4_features' / cohort / 'final'
    # raw species (rel abund) for prevalence
    sp_raw = pd.read_csv(base/'species.tsv', sep='\t', dtype={'Sample':str})
    sp_raw = sp_raw.set_index('Sample')
    # raw metabolites for prevalence
    mb_raw = pd.read_csv(base/'metabolites.tsv', sep='\t', dtype={'Sample':str})
    mb_raw = mb_raw.set_index('Sample')
    if nan_to_zero:
        mb_raw = mb_raw.fillna(0.0)
    # stage5 CLR species
    sp_clr = pd.read_csv(ROOT/'stage5_transformed'/cohort/'species_clr.tsv', sep='\t', dtype={'Sample':str})
    sp_clr = sp_clr.set_index('Sample')
    # stage5 z-scored metabolites (knn imputed then z)
    mb_z = pd.read_csv(ROOT/'stage5_transformed'/cohort/'metabolites_knn_zscore.tsv', sep='\t', dtype={'Sample':str})
    mb_z = mb_z.set_index('Sample')
    # metadata
    md = pd.read_csv(f'/home/kardokhk/work/Omics/analysis/metabolomics/processed_data/{cohort}/metadata.tsv', sep='\t', dtype={'Sample':str})
    md = md.set_index('Sample')
    return sp_raw, mb_raw, sp_clr, mb_z, md


def run_b4(cohort, stratum, sp_raw, mb_raw, sp_clr, mb_z, samples):
    """Prevalence-gate path."""
    samples = [s for s in samples if s in sp_raw.index and s in mb_raw.index and s in sp_clr.index and s in mb_z.index]
    if len(samples) < JOINT_FLOOR:
        return None, {'n_pairs_tested':0,'n_pairs_passed_gate':0,'n_edges_primary':0}
    spR = sp_raw.loc[samples]
    mbR = mb_raw.loc[samples]
    n = len(samples)
    sp_prev_v = (spR > 0).mean(axis=0)
    mb_prev_v = (mbR > 0).mean(axis=0)
    sp_keep = sp_prev_v[sp_prev_v >= SP_PREV].index.tolist()
    mb_keep = mb_prev_v[mb_prev_v >= MB_PREV].index.tolist()
    # need intersection with stage5 indices
    sp_keep = [s for s in sp_keep if s in sp_clr.columns]
    mb_keep = [m for m in mb_keep if m in mb_z.columns]
    if not sp_keep or not mb_keep:
        return None, {'n_pairs_tested':0,'n_pairs_passed_gate':0,'n_edges_primary':0}
    spR_keep = spR[sp_keep] > 0
    mbR_keep = mbR[mb_keep] > 0
    sp_clr_sub = sp_clr.loc[samples, sp_keep]
    mb_z_sub = mb_z.loc[samples, mb_keep]

    rows = []
    n_pairs_tested = 0
    n_pairs_passed_gate = 0
    for sp in sp_keep:
        sp_pres = spR_keep[sp].values  # bool len n
        sp_clr_v = sp_clr_sub[sp].values
        sp_prev = sp_prev_v[sp]
        for mb in mb_keep:
            mb_pres = mbR_keep[mb].values
            joint_mask = sp_pres & mb_pres
            joint_n = int(joint_mask.sum())
            joint_p = joint_n / n
            n_pairs_tested += 1
            if joint_p < JOINT_PREV or joint_n < JOINT_FLOOR:
                continue
            n_pairs_passed_gate += 1
            x = sp_clr_v[joint_mask]
            y = mb_z_sub[mb].values[joint_mask]
            # both vectors finite
            valid = np.isfinite(x) & np.isfinite(y)
            if valid.sum() < JOINT_FLOOR:
                continue
            r, p = spearmanr(x[valid], y[valid])
            if not np.isfinite(r):
                continue
            rows.append({
                'species': sp, 'metabolite': mb, 'rho': float(r), 'p': float(p),
                'n_samples_used': int(valid.sum()),
                'prev_species': float(sp_prev), 'prev_metabolite': float(mb_prev_v[mb]),
                'joint_prevalence': float(joint_p), 'joint_nonzero': joint_n,
            })
    if not rows:
        return pd.DataFrame(columns=['species','metabolite','rho','p','q','n_samples_used','prev_species','prev_metabolite','joint_prevalence','joint_nonzero']), {
            'n_pairs_tested':n_pairs_tested,'n_pairs_passed_gate':n_pairs_passed_gate,'n_edges_primary':0
        }
    df = pd.DataFrame(rows)
    df['q'] = multipletests(df['p'], method='fdr_bh')[1]
    primary = df[(df['q'] <= FDR_THRESH) & (df['rho'].abs() >= RHO_THRESH)].copy()
    df = df[['species','metabolite','rho','p','q','n_samples_used','prev_species','prev_metabolite','joint_prevalence','joint_nonzero']]
    primary = primary[['species','metabolite','rho','p','q','n_samples_used','prev_species','prev_metabolite','joint_prevalence','joint_nonzero']]
    return primary, {'n_pairs_tested':n_pairs_tested,'n_pairs_passed_gate':n_pairs_passed_gate,'n_edges_primary':int(len(primary))}, df


def run_b2(cohort, stratum, sp_raw, mb_raw, sp_clr, mb_z, samples):
    """Quantitative path (WANG)."""
    samples = [s for s in samples if s in sp_raw.index and s in mb_raw.index and s in sp_clr.index and s in mb_z.index]
    if len(samples) < JOINT_FLOOR:
        return None, {'n_pairs_tested':0,'n_pairs_passed_gate':0,'n_edges_primary':0}, None, None
    spR = sp_raw.loc[samples]
    mbR = mb_raw.loc[samples]
    n = len(samples)
    sp_prev_v = (spR > 0).mean(axis=0)
    sp_keep = sp_prev_v[sp_prev_v >= SP_PREV].index.tolist()
    sp_keep = [s for s in sp_keep if s in sp_clr.columns]
    mb_keep = list(mb_z.columns)  # no prevalence gate
    if not sp_keep or not mb_keep:
        return None, {'n_pairs_tested':0,'n_pairs_passed_gate':0,'n_edges_primary':0}, None, None
    sp_clr_sub = sp_clr.loc[samples, sp_keep]
    mb_z_sub = mb_z.loc[samples, mb_keep]
    spR_keep = spR[sp_keep] > 0

    rows = []; sens_rows = []
    n_pairs_tested = 0
    for sp in sp_keep:
        sp_clr_v = sp_clr_sub[sp].values
        sp_pres = spR_keep[sp].values
        for mb in mb_keep:
            n_pairs_tested += 1
            y = mb_z_sub[mb].values
            valid = np.isfinite(sp_clr_v) & np.isfinite(y)
            if valid.sum() < JOINT_FLOOR:
                continue
            r, p = spearmanr(sp_clr_v[valid], y[valid])
            if not np.isfinite(r):
                continue
            rows.append({
                'species': sp, 'metabolite': mb, 'rho': float(r), 'p': float(p),
                'n_samples_used': int(valid.sum()),
                'prev_species': float(sp_prev_v[sp]), 'prev_metabolite': float((mbR[mb] > 0).mean() if mb in mbR.columns else np.nan),
                'joint_prevalence': float((sp_pres & (mbR[mb].values > 0)).sum()/n) if mb in mbR.columns else np.nan,
                'joint_nonzero': int((sp_pres & (mbR[mb].values > 0)).sum()) if mb in mbR.columns else 0,
            })
            # sensitivity: species-present-only
            mask = sp_pres & valid
            if mask.sum() >= JOINT_FLOOR:
                rs, ps = spearmanr(sp_clr_v[mask], y[mask])
                if np.isfinite(rs):
                    sens_rows.append({'species':sp,'metabolite':mb,'rho':float(rs),'p':float(ps),'n_samples_used':int(mask.sum())})
    if not rows:
        return pd.DataFrame(), {'n_pairs_tested':n_pairs_tested,'n_pairs_passed_gate':0,'n_edges_primary':0}, pd.DataFrame(), pd.DataFrame()
    df = pd.DataFrame(rows)
    df['q'] = multipletests(df['p'], method='fdr_bh')[1]
    primary = df[(df['q'] <= FDR_THRESH) & (df['rho'].abs() >= RHO_THRESH)].copy()
    cols = ['species','metabolite','rho','p','q','n_samples_used','prev_species','prev_metabolite','joint_prevalence','joint_nonzero']
    primary = primary[cols]
    df = df[cols]
    sens_df = pd.DataFrame(sens_rows)
    if len(sens_df):
        sens_df['q'] = multipletests(sens_df['p'], method='fdr_bh')[1]
    n_passed = int(len(df))  # in B2 all tested pairs "pass gate"
    return primary, {'n_pairs_tested':n_pairs_tested,'n_pairs_passed_gate':n_passed,'n_edges_primary':int(len(primary))}, df, sens_df


def main():
    summary_rows = []
    for cohort, cfg in COHORTS.items():
        print(f'[{cohort}] loading...', flush=True)
        sp_raw, mb_raw, sp_clr, mb_z, md = load_cohort(cohort, cfg['nan_to_zero'])
        all_samples = list(set(sp_raw.index) & set(mb_raw.index) & set(sp_clr.index) & set(mb_z.index) & set(md.index))
        strata = list(cfg['strata']) + ['pooled']
        for stratum in strata:
            if stratum == 'pooled':
                samples = [s for s in all_samples if s in md.index]
            else:
                sel = md[md['Study.Group'] == stratum].index
                samples = [s for s in all_samples if s in sel]
            outdir = OUT / cohort / stratum
            outdir.mkdir(parents=True, exist_ok=True)
            print(f'  [{stratum}] n={len(samples)}', flush=True)
            if cfg['path'] == 'B4':
                res = run_b4(cohort, stratum, sp_raw, mb_raw, sp_clr, mb_z, samples)
                if res[0] is None:
                    primary = pd.DataFrame()
                    info = res[1]; all_df = pd.DataFrame()
                else:
                    primary, info, all_df = res
                primary.to_csv(outdir/'edges_primary.tsv', sep='\t', index=False)
                if len(all_df):
                    all_df.to_csv(outdir/'edges_all_tested.tsv', sep='\t', index=False)
                platform = 'B4'; gate = 'B4'
            else:
                res = run_b2(cohort, stratum, sp_raw, mb_raw, sp_clr, mb_z, samples)
                if res[0] is None:
                    primary = pd.DataFrame(); info = res[1]; all_df = pd.DataFrame(); sens = pd.DataFrame()
                else:
                    primary, info, all_df, sens = res
                primary.to_csv(outdir/'edges_primary.tsv', sep='\t', index=False)
                if len(all_df):
                    all_df.to_csv(outdir/'edges_all_tested.tsv', sep='\t', index=False)
                if sens is not None and len(sens):
                    sens.to_csv(outdir/'edges_sensitivity.tsv', sep='\t', index=False)
                platform = 'B2'; gate = 'B2'
            neg_frac = float((primary['rho'] < 0).mean()) if len(primary) else 0.0
            summary_rows.append({
                'cohort':cohort,'stratum':stratum,'platform':platform,'gate_path':gate,
                'n_samples_used': len(samples),
                'n_pairs_tested':info['n_pairs_tested'],'n_pairs_passed_gate':info['n_pairs_passed_gate'],
                'n_edges_primary':info['n_edges_primary'],'neg_edge_fraction':neg_frac,
            })
    pd.DataFrame(summary_rows).to_csv(OUT/'edges_summary.tsv', sep='\t', index=False)
    print('DONE')

if __name__ == '__main__':
    main()
