"""Run all v4 figure scripts."""
from __future__ import annotations
import importlib
import sys
import traceback
from pathlib import Path

SCRIPTS = [
    "fig1_cohort_overview",
    "fig2_topology",
    "fig3_differential_keystones",
    "fig4_forest",
    "fig5_mechanism",
    "fig6_hirayama_pd",
    "fig7_pooled_vs_stratified",
    # fig8 folded into fig7 as Panel D (script retained for reference only)
    "figS1_all_volcanos",
    "figS2_topology_per_track",
    "figS3_keystone_heatmap",
    "figS4_diablo_features_heatmap",
    "figS5_diablo_perf_ncomp",
    "figS6_hmdb_subclass",
]

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    for s in SCRIPTS:
        print(f"\n=== {s} ===")
        try:
            mod = importlib.import_module(s)
            mod.main()
            print(f"OK {s}")
        except Exception:
            traceback.print_exc()
            print(f"FAIL {s}")


if __name__ == "__main__":
    main()
