"""Regenerate every Stage 10 figure (main + supplementary). Should run in <60 s."""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MODULES = [
    "fig1_cohort_overview",
    "fig2_topology",
    "fig3_differential_keystones",
    "fig4_cross_study",
    "fig5_disease_networks",
    "fig6_pooled_vs_stratified",
    "fig7_enrichment",
    "figS1_all_volcanos",
    "figS2_topology_per_track",
    "figS3_keystone_heatmap",
    "figS4_minttea_aucs",
    "figS5_cross_cohort_relaxed",
    "figS6_hmdb_subclass",
]


def main():
    t0 = time.time()
    for m in MODULES:
        ts = time.time()
        mod = importlib.import_module(m)
        mod.main()
        print(f"{m}: {time.time() - ts:.1f}s")
    print(f"TOTAL: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
