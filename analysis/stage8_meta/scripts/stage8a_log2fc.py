"""Stage 8a — log2FC of keystone scores (degree) disease vs control, per cohort/arm.

Effect size: y = log2(d_d + 1) - log2(d_c + 1)
SE (delta-method on log-counts): sqrt(1/(d_d + 1) + 1/(d_c + 1)) / ln(2)

Input nodes are the *bipartite-network nodes* per stratum (Stage 7). We match by
exact node name across the disease and control networks of the same cohort/track,
which is well-defined because Stage 6 used the same feature ID space within a
cohort.
"""
from __future__ import annotations
import sys
import math
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from stage8_common import (
    COMPARISONS, HEADLINE_TRACK, STAGE8, nodes_path, species_leaf,
)

OUT = STAGE8 / "log2fc"
OUT.mkdir(parents=True, exist_ok=True)


def load_nodes(study: str, track: str, stratum: str) -> pd.DataFrame:
    p = nodes_path(study, track, stratum)
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, sep="\t", dtype={"name": str})
    return df


def compute_log2fc(study: str, track: str, control: str, disease: str) -> pd.DataFrame:
    nc = load_nodes(study, track, control)
    nd = load_nodes(study, track, disease)
    if nc.empty or nd.empty:
        return pd.DataFrame()
    keep = ["name", "type", "degree", "weighted_degree", "is_keystone_species",
            "is_keystone_metabolite"]
    nc = nc[keep].rename(columns=lambda c: c if c == "name" else f"{c}_ctrl")
    nd = nd[keep].rename(columns=lambda c: c if c == "name" else f"{c}_dis")
    # outer join so we can record disease- or control-specific nodes (degree=0
    # means absent from the network)
    m = pd.merge(nd, nc, on="name", how="outer")
    # type may differ if either side missing; backfill
    m["type"] = m.get("type_dis").fillna(m.get("type_ctrl"))
    for col in ["degree_dis", "degree_ctrl", "weighted_degree_dis", "weighted_degree_ctrl"]:
        m[col] = m[col].fillna(0.0)
    for col in ["is_keystone_species_dis", "is_keystone_metabolite_dis",
                "is_keystone_species_ctrl", "is_keystone_metabolite_ctrl"]:
        m[col] = m[col].fillna(False).astype(bool)
    # log2FC + delta SE
    m["log2fc_degree"] = np.log2(m["degree_dis"] + 1) - np.log2(m["degree_ctrl"] + 1)
    m["se_log2fc_degree"] = np.sqrt(
        1.0 / (m["degree_dis"] + 1) + 1.0 / (m["degree_ctrl"] + 1)
    ) / math.log(2)
    m["log2fc_weighted_degree"] = np.log2(m["weighted_degree_dis"] + 1) - np.log2(m["weighted_degree_ctrl"] + 1)
    # Wald z + nominal p
    z = m["log2fc_degree"] / m["se_log2fc_degree"]
    m["z_log2fc_degree"] = z
    # two-sided normal p
    from scipy.stats import norm
    m["p_log2fc_degree"] = 2 * (1 - norm.cdf(np.abs(z)))
    # species leaf for cross-cohort joins
    m["species_leaf"] = m["name"].apply(species_leaf)
    m["study"] = study
    m["track"] = track
    m["control_stratum"] = control
    m["disease_stratum"] = disease
    # any keystone label across both states
    m["is_keystone_any"] = (
        m["is_keystone_species_dis"] | m["is_keystone_metabolite_dis"]
        | m["is_keystone_species_ctrl"] | m["is_keystone_metabolite_ctrl"]
    )
    cols = [
        "study", "track", "control_stratum", "disease_stratum",
        "name", "type", "species_leaf",
        "degree_ctrl", "degree_dis",
        "weighted_degree_ctrl", "weighted_degree_dis",
        "log2fc_degree", "se_log2fc_degree", "z_log2fc_degree", "p_log2fc_degree",
        "log2fc_weighted_degree",
        "is_keystone_species_ctrl", "is_keystone_metabolite_ctrl",
        "is_keystone_species_dis", "is_keystone_metabolite_dis",
        "is_keystone_any",
    ]
    return m[cols]


def main():
    track = HEADLINE_TRACK
    summaries = []
    for study, control, disease in COMPARISONS:
        df = compute_log2fc(study, track, control, disease)
        if df.empty:
            print(f"[skip] {study}/{track}/{control}->{disease}: empty")
            continue
        out = OUT / f"{study}__{track}__{control}_vs_{disease}.tsv"
        df.to_csv(out, sep="\t", index=False)
        n_total = len(df)
        n_species = (df["type"] == "species").sum()
        n_metab = (df["type"] == "metabolite").sum()
        n_dis_keys = (df["is_keystone_species_dis"] | df["is_keystone_metabolite_dis"]).sum()
        n_ctrl_keys = (df["is_keystone_species_ctrl"] | df["is_keystone_metabolite_ctrl"]).sum()
        depleted_keys = df[(df["is_keystone_species_ctrl"] | df["is_keystone_metabolite_ctrl"])
                           & (df["log2fc_degree"] < -1)]
        enriched_keys = df[(df["is_keystone_species_dis"] | df["is_keystone_metabolite_dis"])
                           & (df["log2fc_degree"] > 1)]
        summaries.append({
            "study": study, "track": track,
            "control": control, "disease": disease,
            "n_nodes": n_total, "n_species": int(n_species), "n_metabolites": int(n_metab),
            "n_keystones_disease": int(n_dis_keys),
            "n_keystones_control": int(n_ctrl_keys),
            "n_depleted_keystones_log2fc_lt_neg1": int(len(depleted_keys)),
            "n_enriched_keystones_log2fc_gt_pos1": int(len(enriched_keys)),
            "median_log2fc": float(df["log2fc_degree"].median()),
            "mean_log2fc": float(df["log2fc_degree"].mean()),
        })
        print(f"[ok] {study}/{control}->{disease}: nodes={n_total}, "
              f"depleted-keystones={len(depleted_keys)}, enriched-keystones={len(enriched_keys)}")
    summ = pd.DataFrame(summaries)
    summ.to_csv(OUT / "log2fc_comparisons_summary.tsv", sep="\t", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
