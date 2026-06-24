"""Stage 8b — Conservation scores across cohorts on s__ taxonomy.

For the headline (spearman) track only, aggregate keystone status by species leaf
across all (study, disease_stratum) combinations. Conservation = fraction of
disease strata in which this species is a keystone (or appears as a node).
We also compute a control-side conservation as a sanity contrast.

Why s__ as the join key: cohorts use overlapping but non-identical full lineage
strings (sgb suffixes, unclassified ranks); the species leaf is what generalises.
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from stage8_common import (
    HEADLINE_TRACK, STAGE8, DISEASE_STRATA, CONTROL_STRATA,
    nodes_path, species_leaf,
)

OUT = STAGE8 / "conservation"
OUT.mkdir(parents=True, exist_ok=True)


def collect(study: str, stratum: str, side: str):
    p = nodes_path(study, HEADLINE_TRACK, stratum)
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, sep="\t", dtype={"name": str})
    if df.empty:
        return pd.DataFrame()
    df = df.copy()
    df["study"] = study
    df["stratum"] = stratum
    df["side"] = side
    df["species_leaf"] = df["name"].apply(species_leaf)
    return df


def aggregate(records: list[pd.DataFrame], side: str) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    big = pd.concat(records, ignore_index=True)
    sp = big[big["type"] == "species"].copy()
    sp = sp[sp["species_leaf"].notna()]
    grp = sp.groupby("species_leaf")
    out = pd.DataFrame({
        "n_present": grp.size(),
        "n_studies_present": grp["study"].nunique(),
        "n_keystone": grp["is_keystone_species"].sum(),
        "n_studies_keystone": grp.apply(
            lambda d: d.loc[d["is_keystone_species"], "study"].nunique()
        ),
        "median_degree": grp["degree"].median(),
        "median_weighted_degree": grp["weighted_degree"].median(),
        "median_mean_rho": grp["mean_rho"].median(),
        "any_full_taxonomy": grp["name"].apply(
            lambda s: sorted(set(s))[0]
        ),
    }).reset_index()
    out[f"conservation_present_{side}"] = out["n_present"]
    out[f"conservation_keystone_{side}"] = out["n_keystone"]
    return out


def main():
    disease_recs, control_recs = [], []
    n_disease_strata = 0
    n_control_strata = 0
    for study, dstrats in DISEASE_STRATA.items():
        for s in dstrats:
            df = collect(study, s, "disease")
            if not df.empty:
                disease_recs.append(df)
                n_disease_strata += 1
        cstr = CONTROL_STRATA[study]
        df = collect(study, cstr, "control")
        if not df.empty:
            control_recs.append(df)
            n_control_strata += 1

    dis_agg = aggregate(disease_recs, "disease")
    ctl_agg = aggregate(control_recs, "control")
    dis_agg.to_csv(OUT / "conservation_species_disease.tsv", sep="\t", index=False)
    ctl_agg.to_csv(OUT / "conservation_species_control.tsv", sep="\t", index=False)

    # merged "side-aware" view, with depletion proxy = keystone-in-control - keystone-in-disease
    on = "species_leaf"
    merged = pd.merge(
        ctl_agg[[on, "n_present", "n_studies_present", "n_keystone",
                 "n_studies_keystone", "median_degree", "any_full_taxonomy"]]
            .rename(columns={"n_present": "n_present_control",
                             "n_studies_present": "n_studies_present_control",
                             "n_keystone": "n_keystone_control",
                             "n_studies_keystone": "n_studies_keystone_control",
                             "median_degree": "median_degree_control",
                             "any_full_taxonomy": "taxonomy_control"}),
        dis_agg[[on, "n_present", "n_studies_present", "n_keystone",
                 "n_studies_keystone", "median_degree", "any_full_taxonomy"]]
            .rename(columns={"n_present": "n_present_disease",
                             "n_studies_present": "n_studies_present_disease",
                             "n_keystone": "n_keystone_disease",
                             "n_studies_keystone": "n_studies_keystone_disease",
                             "median_degree": "median_degree_disease",
                             "any_full_taxonomy": "taxonomy_disease"}),
        on=on, how="outer",
    )
    for c in ["n_present_control", "n_keystone_control", "n_studies_present_control",
              "n_studies_keystone_control",
              "n_present_disease", "n_keystone_disease", "n_studies_present_disease",
              "n_studies_keystone_disease"]:
        merged[c] = merged[c].fillna(0).astype(int)
    merged["frac_keystone_control"] = merged["n_keystone_control"] / max(n_control_strata, 1)
    merged["frac_keystone_disease"] = merged["n_keystone_disease"] / max(n_disease_strata, 1)
    merged["delta_frac_keystone_disease_minus_control"] = (
        merged["frac_keystone_disease"] - merged["frac_keystone_control"]
    )
    merged["taxonomy"] = merged["taxonomy_disease"].fillna(merged["taxonomy_control"])
    merged = merged.drop(columns=["taxonomy_disease", "taxonomy_control"])
    merged = merged.sort_values(
        by=["n_keystone_control", "n_studies_keystone_control",
            "n_keystone_disease"],
        ascending=[False, False, False],
    )
    merged.to_csv(OUT / "conservation_species_merged.tsv", sep="\t", index=False)

    # Top conserved control-side keystones (the candidates against which we'll
    # check HACK): species that are keystones in many control strata
    top = merged.sort_values(
        by=["n_studies_keystone_control", "n_keystone_control",
            "median_degree_control"],
        ascending=[False, False, False],
    ).head(50)
    top.to_csv(OUT / "top_conserved_control_keystones.tsv", sep="\t", index=False)
    print(f"control strata: {n_control_strata}, disease strata: {n_disease_strata}")
    print("conservation merged shape:", merged.shape)
    print("top 15 conserved control keystones:")
    print(top.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
