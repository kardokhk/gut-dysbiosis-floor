#!/usr/bin/env python3
"""
HMDB super-class / class / sub-class + KEGG pathway enrichment on platform-matched primary edges.

Foreground per disease: metabolites edge-partnered (FDR<=0.05 in primary) with any of the
"discovery core" species. Discovery core fallback: v8 70-species core.
Background: full metabolite universe in the same disease (pooled across that disease's strata).

One-sided Fisher exact; BH-FDR within (disease, term-set). Exclude KEGG umbrella maps.
"""
import os, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

ROOT = Path('/home/kardokhk/work/Omics/analysis/analysis')
OUT = ROOT / 'stage_v10'
ENR = OUT / 'enrichment'
ENR.mkdir(parents=True, exist_ok=True)

MASTER = pd.read_csv('/home/kardokhk/work/Omics/analysis/metabolomics/harmonised/master/master_compound_index.tsv', sep='\t', dtype=str)
KEGG_LIST = pd.read_csv('/home/kardokhk/work/Omics/analysis/metabolomics/harmonised/reference/kegg/kegg_pathway_list.tsv', sep='\t', header=None, names=['map','name'])
KEGG_CPD = pd.read_csv('/home/kardokhk/work/Omics/analysis/metabolomics/harmonised/reference/kegg/kegg_pathway_cpd.tsv', sep='\t', header=None, names=['path','cpd'])
KEGG_CPD['path'] = KEGG_CPD['path'].str.replace('path:','')
KEGG_CPD['cpd'] = KEGG_CPD['cpd'].str.replace('cpd:','')
KEGG_LIST['map'] = KEGG_LIST['map'].astype(str)
KEGG_NAMES = dict(zip(KEGG_LIST['map'], KEGG_LIST['name']))
UMBRELLA = {'map01100','map01110','map01120'}

# compound_map: (cohort, metab_id_in_cohort) -> dict
compound_map = {}
canonkey_info = {}
for _, row in MASTER.iterrows():
    uids = row.get('Cohort.Compound.UIDs','')
    info = {'HMDB':row['HMDB'], 'KEGG':row['KEGG'], 'CanonicalKey':row['Canonical.Key'],
            'CanonicalName':row['Canonical.Name'],
            'Super':row.get('HMDB.Super.Class',''),
            'Class':row.get('HMDB.Class',''),
            'Sub':row.get('HMDB.Sub.Class','')}
    canonkey_info[row['Canonical.Key']] = info
    if pd.isna(uids) or not uids: continue
    for uid in uids.split(';'):
        if ':' in uid:
            c, mid = uid.split(':',1)
            compound_map[(c, mid)] = info


def leaf_name(full):
    parts = str(full).split('|')
    for tok in reversed(parts):
        if tok.startswith('s__'):
            return tok[3:]
    return parts[-1]


# disease assignment per cohort × stratum
DISEASE_MAP = {
    ('YACHIDA_CRC_2019','HS'): 'CRC',
    ('YACHIDA_CRC_2019','MP'): 'CRC',
    ('YACHIDA_CRC_2019','Stage_I_II'): 'CRC',
    ('YACHIDA_CRC_2019','Stage_III_IV'): 'CRC',
    ('YACHIDA_CRC_2019','pooled'): 'CRC',
    ('ERAWIJANTARI_GASTRIC_CANCER_2020','pooled'): 'Gastric',
    ('FRANZOSA_IBD_2019','CD'): 'CD',
    ('FRANZOSA_IBD_2019','UC'): 'UC',
    ('FRANZOSA_IBD_2019','pooled'): 'IBD',
    ('iHMP_IBDMDB_2019','CD'): 'CD',
    ('iHMP_IBDMDB_2019','UC'): 'UC',
    ('iHMP_IBDMDB_2019','pooled'): 'IBD',
    ('MARS_IBS_2020','C'): 'IBS',
    ('MARS_IBS_2020','D'): 'IBS',
    ('MARS_IBS_2020','pooled'): 'IBS',
    ('WANG_ESRD_2020','ESRD'): 'ESRD',
    ('WANG_ESRD_2020','pooled'): 'ESRD',
}

# Load discovery core: prefer sister discovery_core.tsv; fallback v8 70-species
core_file = OUT / 'discovery_core.tsv'
if core_file.exists():
    core = pd.read_csv(core_file, sep='\t', dtype=str)
    # try to find species column
    col = None
    for c in ['species_leaf','species','feature','leaf']:
        if c in core.columns: col = c; break
    core_set = set(core[col].astype(str).tolist())
    core_source = 'discovery_core.tsv'
else:
    v8 = pd.read_csv(ROOT/'stage_v9_batch'/'stage8_70species_batchadjusted.tsv', sep='\t')
    core_set = set(v8['species_leaf'].astype(str).tolist())
    core_source = 'v8_70species_fallback'
print(f'CORE SOURCE: {core_source}; n={len(core_set)}')


COHORTS_PATHS = {}
for csd in (OUT).iterdir():
    if not csd.is_dir(): continue
    if csd.name in {'scripts','enrichment','figures','discovery_maaslin'}: continue
    COHORTS_PATHS[csd.name] = csd

# Aggregate by disease
disease_fg = defaultdict(set)  # disease -> set of canonical keys (foreground)
disease_bg = defaultdict(set)  # disease -> set of canonical keys (background)
disease_cohort_strata = defaultdict(list)
for cohort, cdir in COHORTS_PATHS.items():
    for strat in cdir.iterdir():
        if not strat.is_dir(): continue
        stratum = strat.name
        dis = DISEASE_MAP.get((cohort, stratum))
        if dis is None: continue
        f_pri = strat/'edges_primary.tsv'
        if not f_pri.exists() or f_pri.stat().st_size==0: continue
        try:
            edges = pd.read_csv(f_pri, sep='\t')
        except pd.errors.EmptyDataError:
            continue
        if not len(edges): continue
        edges['species_leaf'] = edges['species'].apply(leaf_name)
        # foreground: metabolites partnering with any core species
        fg_metab = edges.loc[edges['species_leaf'].isin(core_set), 'metabolite'].unique()
        # background: all metabolites tested (use edges_all_tested if exists, else primary)
        bg_file = strat/'edges_all_tested.tsv'
        if bg_file.exists() and bg_file.stat().st_size>0:
            try:
                bg_edges = pd.read_csv(bg_file, sep='\t')
                bg_metab = bg_edges['metabolite'].unique()
            except pd.errors.EmptyDataError:
                bg_metab = edges['metabolite'].unique()
        else:
            bg_metab = edges['metabolite'].unique()
        for m in fg_metab:
            info = compound_map.get((cohort,m))
            if info and info['CanonicalKey']:
                disease_fg[dis].add(info['CanonicalKey'])
        for m in bg_metab:
            info = compound_map.get((cohort,m))
            if info and info['CanonicalKey']:
                disease_bg[dis].add(info['CanonicalKey'])
        disease_cohort_strata[dis].append((cohort, stratum))

# Build term -> compound sets
super_to_cpds = defaultdict(set)
class_to_cpds = defaultdict(set)
sub_to_cpds = defaultdict(set)
def _clean(v):
    s = str(v).strip() if v is not None else ''
    return s if s and s.lower() not in {'nan','none'} else ''
for k, info in canonkey_info.items():
    sup = _clean(info['Super']); cl = _clean(info['Class']); sb = _clean(info['Sub'])
    if sup: super_to_cpds[sup].add(k)
    if cl: class_to_cpds[cl].add(k)
    if sb: sub_to_cpds[sb].add(k)

# KEGG pathways: map canonical key -> KEGG cpd via master, then to path
kegg_path_to_cpd_canon = defaultdict(set)
canon_to_kegg = {}
for k, info in canonkey_info.items():
    if info['KEGG'] and not str(info['KEGG']).startswith('nan'):
        canon_to_kegg[k] = info['KEGG']
# for each path/cpd in KEGG cpd map, find canonical keys
kegg_cpd_to_canon = defaultdict(set)
for k, v in canon_to_kegg.items():
    kegg_cpd_to_canon[v].add(k)
for _, row in KEGG_CPD.iterrows():
    p = row['path']
    if p in UMBRELLA: continue
    for canon in kegg_cpd_to_canon.get(row['cpd'], []):
        kegg_path_to_cpd_canon[p].add(canon)


def fisher_enrichment(fg, bg, term_to_cpds, term_label_fn=None, min_term_size=3):
    """One-sided Fisher exact, fg subset of bg."""
    fg = set(fg); bg = set(bg) | fg
    rows = []
    for term, cpds in term_to_cpds.items():
        # restrict to background universe
        in_term_bg = cpds & bg
        if len(in_term_bg) < min_term_size: continue
        a = len(fg & in_term_bg)         # FG in term
        b = len(fg) - a                  # FG not in term
        c = len(in_term_bg) - a          # non-FG in term (within bg)
        d = (len(bg) - len(fg)) - c      # non-FG not in term
        if a + b == 0 or c + d == 0: continue
        odds, p = fisher_exact([[a,c],[b,d]], alternative='greater')
        label = term_label_fn(term) if term_label_fn else term
        rows.append({'term':term,'name':label,'a_fg_in_term':a,'b_fg_not_in_term':b,
                     'c_term_not_in_fg':c,'d_outside':d,'fg_size':len(fg),'bg_size':len(bg),
                     'term_size_bg':len(in_term_bg),'odds_ratio':float(odds),'p':float(p)})
    if not rows: return pd.DataFrame()
    df = pd.DataFrame(rows)
    df['q'] = multipletests(df['p'], method='fdr_bh')[1]
    df = df.sort_values('p')
    return df


top_rows = []
union_rows = []
for dis, fg in disease_fg.items():
    bg = disease_bg[dis]
    if not fg or not bg: continue
    for term_set, t2c, fn in [
        ('HMDB_SuperClass', super_to_cpds, None),
        ('HMDB_Class', class_to_cpds, None),
        ('HMDB_SubClass', sub_to_cpds, None),
        ('KEGG_pathway', kegg_path_to_cpd_canon, lambda t: KEGG_NAMES.get(t,t)),
    ]:
        df = fisher_enrichment(fg, bg, t2c, term_label_fn=fn)
        if not len(df): continue
        df.insert(0, 'disease', dis)
        df.insert(1, 'term_set', term_set)
        df.to_csv(ENR / f'{dis}__{term_set}.tsv', sep='\t', index=False)
        # top 3 per (disease,term_set)
        for _, r in df.head(5).iterrows():
            top_rows.append(r.to_dict())
        union_rows.append(df)

if union_rows:
    union = pd.concat(union_rows, ignore_index=True)
    union.to_csv(ENR/'cross_disease_union.tsv', sep='\t', index=False)

if top_rows:
    pd.DataFrame(top_rows).to_csv(OUT/'enrichment_top_results.tsv', sep='\t', index=False)

with open(OUT/'enrichment_summary.json','w') as f:
    json.dump({
        'core_source': core_source,
        'n_core_species': len(core_set),
        'diseases': {d: {'fg_n':len(disease_fg[d]), 'bg_n':len(disease_bg[d])} for d in disease_fg}
    }, f, indent=2)
print('Enrichment done')
