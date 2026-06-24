#!/usr/bin/env python3
"""Filter WANG sensitivity track to FDR<=0.05 & |rho|>=0.3, mirroring primary thresholds.
Save the unfiltered all-tested as edges_sensitivity_all_tested.tsv for traceability."""
from pathlib import Path
import pandas as pd
OUT = Path('/home/kardokhk/work/Omics/analysis/analysis/stage_v10/WANG_ESRD_2020')
for s in ['Control','ESRD','pooled']:
    f = OUT/s/'edges_sensitivity.tsv'
    if not f.exists(): continue
    df = pd.read_csv(f, sep='\t')
    df.to_csv(OUT/s/'edges_sensitivity_all_tested.tsv', sep='\t', index=False)
    pri = df[(df['q'] <= 0.05) & (df['rho'].abs() >= 0.3)].copy()
    pri.to_csv(f, sep='\t', index=False)
    print(s, 'sensitivity all_tested=', len(df), 'filtered=', len(pri))
