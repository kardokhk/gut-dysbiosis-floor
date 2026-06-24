#!/usr/bin/env python3
"""Stage 9 — MintTea sensitivity: extract cross-view (T<->M) edges from feat_pairs at relaxed thresholds.

The official MintTea consensus modules (edge_threshold=0.8) yielded only single-view
modules in all three cohorts. To show the integration angle MintTea was designed to
surface, we extract per-pair co-occurrence counts (out of n_repeats*n_folds=50)
from feat_pairs.tsv and report the cross-view pairs at threshold 0.5/0.6/0.7.

Outputs:
  analysis/stage9_mechanism/minttea/<COHORT>/cross_view_edges_relaxed.tsv
  analysis/stage9_mechanism/minttea/cross_cohort_relaxed_edges.tsv
"""
from pathlib import Path
import pandas as pd
import re

MT = Path("/home/kardokhk/work/Omics/analysis/analysis/stage9_mechanism/minttea")
COHORTS = ["YACHIDA_CRC_2019", "FRANZOSA_IBD_2019", "WANG_ESRD_2020"]
TOTAL_FOLDS = 50  # n_repeats=10 × n_folds=5

# Stage 8 depleted keystones, sanitised same as Stage 9 prep
import sys
sys.path.insert(0, "/home/kardokhk/work/Omics/analysis/analysis/stage9_mechanism/scripts")


def _san(s: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_.]", "_", str(s))).strip("_")


def _depleted_keystones() -> set[str]:
    m = pd.read_csv("/home/kardokhk/work/Omics/analysis/analysis/stage8_meta/meta/meta_analysis_species.tsv", sep="\t")
    sel = m[(m["fdr_bh"] <= 0.05) & (m["pooled"] < -1.0) & (m["n_studies"] >= 3)]
    return set(_san(s) for s in sel["species_leaf"].astype(str))


def view(feat: str) -> str:
    if feat.startswith("T__"):
        return "T"
    if feat.startswith("M__"):
        return "M"
    return "?"


def main():
    keystones = _depleted_keystones()
    all_edges = []
    for c in COHORTS:
        fp = pd.read_csv(MT / c / "feat_pairs.tsv", sep="\t")
        fp["edge_weight"] = fp["N"] / TOTAL_FOLDS
        fp["view.x"] = fp["feature.x"].map(view)
        fp["view.y"] = fp["feature.y"].map(view)
        # Pair_type: dedup undirected
        fp["pair_type"] = fp.apply(lambda r: "".join(sorted([r["view.x"], r["view.y"]])), axis=1)
        # Cross-view
        cross = fp[fp["pair_type"] == "MT"].copy()
        # Mark depleted keystone involvement
        def _is_keystone(row):
            for col in ("feature.x", "feature.y"):
                if row[col].startswith("T__"):
                    leaf = row[col][len("T__"):]
                    if leaf in keystones:
                        return True
            return False
        cross["touches_depleted_keystone"] = cross.apply(_is_keystone, axis=1)
        cross = cross.sort_values("edge_weight", ascending=False)
        cross.to_csv(MT / c / "cross_view_edges_relaxed.tsv", sep="\t", index=False)
        # Summary per threshold
        for thr in (0.5, 0.6, 0.7, 0.8):
            sub = cross[cross["edge_weight"] >= thr]
            print(f"  {c}: cross-view edges ≥ {thr}: {len(sub)}, with depleted keystone: {sub['touches_depleted_keystone'].sum()}")
        if len(cross[cross["edge_weight"] >= 0.5]) > 0:
            print(f"  ↪ top 10 ≥0.5:")
            print(cross.head(10)[["feature.x", "feature.y", "edge_weight", "touches_depleted_keystone"]].to_string(index=False))
        cross["cohort"] = c
        all_edges.append(cross)
    out = pd.concat(all_edges, ignore_index=True)
    out.to_csv(MT / "cross_cohort_relaxed_edges.tsv", sep="\t", index=False)
    print(f"\nwrote {MT/'cross_cohort_relaxed_edges.tsv'}  ({len(out)} rows)")


if __name__ == "__main__":
    main()
