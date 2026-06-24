"""Stage 8d — Pooled-vs-stratified edge audit.

For each showcase cohort (FRANZOSA, YACHIDA, WANG), enumerate edges_fdr05.tsv
in pooled and in each stratified network. Quantify:

  - n_pooled, n_strat_union (edges present in any stratum)
  - n_pooled_only          (in pooled, in NO stratum) -> Simpson-style spurious
  - n_stratum_only         (in some stratum, NOT in pooled) -> masked by mixing
  - n_intersection         (present in both)
  - n_sign_flipped         (present in both but rho sign differs vs any stratum)

Edge identity = unordered (species, metabolite) pair (Stage 6 builds bipartite
networks so the pair is already directional in the file: species in col 1,
metabolite in col 2).

We additionally count, of the n_pooled_only edges, how many would have been
called as "associations" published from a pooled-only analysis. Per the design
doc this is the headline number for the figure: associations found under
pooling that are NOT supported by any stratum-level analysis.
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from stage8_common import (
    HEADLINE_TRACK, STAGE8, POOLED_VS_STRATIFIED_COHORTS, edges_path,
)
from stage8_common import DISEASE_STRATA, CONTROL_STRATA

OUT = STAGE8 / "pooled_vs_stratified"
OUT.mkdir(parents=True, exist_ok=True)


def load_edges(study: str, stratum: str) -> pd.DataFrame:
    p = edges_path(study, HEADLINE_TRACK, stratum, fdr="05")
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, sep="\t",
                     dtype={"species": str, "metabolite": str})
    if df.empty:
        return df
    df["sign"] = np.sign(df["rho"])
    return df


def audit(study: str) -> tuple[pd.DataFrame, dict]:
    pooled = load_edges(study, "pooled")
    if pooled.empty:
        return pd.DataFrame(), {"study": study, "note": "pooled empty/missing"}
    strata = []
    cstr = CONTROL_STRATA[study]
    strat_names = [cstr] + DISEASE_STRATA.get(study, [])
    strat_dfs = {}
    for s in strat_names:
        d = load_edges(study, s)
        if not d.empty:
            strat_dfs[s] = d
    if not strat_dfs:
        return pd.DataFrame(), {"study": study, "note": "no stratified networks"}
    # Build per-stratum edge sets keyed by (species, metabolite)
    pooled_keys = set(map(tuple, pooled[["species", "metabolite"]].to_numpy()))
    pooled_sign = {k: s for k, s in zip(
        zip(pooled["species"], pooled["metabolite"]), pooled["sign"])}

    strat_keys = {name: set(map(tuple, df[["species", "metabolite"]].to_numpy()))
                  for name, df in strat_dfs.items()}
    strat_signs = {name: {k: s for k, s in zip(
                       zip(df["species"], df["metabolite"]), df["sign"])}
                   for name, df in strat_dfs.items()}

    union = set().union(*strat_keys.values())
    inter = pooled_keys & union
    pooled_only = pooled_keys - union
    strat_only = union - pooled_keys

    sign_flipped_any = 0
    for k in inter:
        for name, sd in strat_signs.items():
            if k in sd and sd[k] * pooled_sign[k] < 0:
                sign_flipped_any += 1
                break

    # per-edge classification table (sample/limit to avoid huge files)
    rows = []
    for k in pooled_keys:
        in_strata = [n for n, ks in strat_keys.items() if k in ks]
        rows.append({
            "study": study,
            "species": k[0],
            "metabolite": k[1],
            "in_pooled": True,
            "n_strata_with_edge": len(in_strata),
            "strata_with_edge": ",".join(sorted(in_strata)),
            "pooled_sign": int(pooled_sign[k]),
            "category": ("pooled_only_spurious" if not in_strata
                         else "pooled_and_stratified"),
        })
    edge_table = pd.DataFrame(rows).sort_values(
        ["category", "n_strata_with_edge"], ascending=[True, False]
    )
    edge_table.to_csv(OUT / f"{study}__pooled_edge_classification.tsv",
                      sep="\t", index=False)

    summary = {
        "study": study,
        "n_pooled": len(pooled_keys),
        "n_strat_union": len(union),
        "n_intersection": len(inter),
        "n_pooled_only_spurious": len(pooled_only),
        "n_stratum_only_masked": len(strat_only),
        "n_sign_flipped": int(sign_flipped_any),
        "frac_pooled_spurious": len(pooled_only) / max(len(pooled_keys), 1),
        "frac_stratum_only_masked": len(strat_only) / max(len(union), 1),
        "n_strata_compared": len(strat_dfs),
        "strata_compared": ",".join(sorted(strat_dfs.keys())),
    }
    # also per-stratum vs pooled detail
    detail_rows = []
    for name, ks in strat_keys.items():
        inter_s = pooled_keys & ks
        flip = sum(1 for k in inter_s
                   if pooled_sign[k] * strat_signs[name][k] < 0)
        detail_rows.append({
            "study": study, "stratum": name,
            "n_pooled": len(pooled_keys),
            "n_stratum": len(ks),
            "n_intersection": len(inter_s),
            "n_in_stratum_only": len(ks - pooled_keys),
            "n_in_pooled_only_vs_this_stratum": len(pooled_keys - ks),
            "n_sign_flipped_vs_pooled": flip,
            "jaccard": len(inter_s) / max(len(pooled_keys | ks), 1),
        })
    pd.DataFrame(detail_rows).to_csv(
        OUT / f"{study}__per_stratum_vs_pooled.tsv", sep="\t", index=False)
    return edge_table, summary


def main():
    summaries = []
    for study in POOLED_VS_STRATIFIED_COHORTS:
        _, summ = audit(study)
        summaries.append(summ)
    sdf = pd.DataFrame(summaries)
    sdf.to_csv(OUT / "pooled_vs_stratified_summary.tsv", sep="\t", index=False)
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
