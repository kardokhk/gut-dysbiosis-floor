"""Stage 8e — HACK-index concordance.

Reference list: literature-extracted from Lloyd-Price 2025 Cell Reports plus the
biorxiv preprint (cite both). Caveat: the paper's full ranked list of 201 taxa
sits behind a paywall; we use the named species we could verify from the
abstract, the open-access biorxiv preprint, and the Biocodex Microbiota
Institute commentary. The reference TSV at hack/hack_reference.tsv has tiers
"top17" (named in the paper as among the top-ranked) and "extended" (named at
the genus level among the top, with their typical species representatives).

Concordance test:
  1. Top conserved control-side keystones (Stage 8b) -- candidates that *should*
     be HACK if our networks recapitulate health-associated centrality.
  2. Top depleted-in-disease species from meta-analysis (Stage 8c).
  3. Fisher exact: HACK reference vs full species universe (= union of all
     species_leaf observed in any stratum's nodes.tsv) tested for enrichment
     among (a) and (b).
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).parent))
from stage8_common import HEADLINE_TRACK, STAGE8

OUT = STAGE8 / "hack"
OUT.mkdir(parents=True, exist_ok=True)

CONS = STAGE8 / "conservation/conservation_species_merged.tsv"
META = STAGE8 / "meta/meta_analysis_species.tsv"
HACK = STAGE8 / "hack/hack_reference.tsv"


def main():
    cons = pd.read_csv(CONS, sep="\t")
    meta = pd.read_csv(META, sep="\t")
    hack = pd.read_csv(HACK, sep="\t")

    universe = set(cons["species_leaf"].dropna()) | set(meta["species_leaf"].dropna())
    hack_top17 = set(hack.loc[hack["tier"] == "top17", "species_leaf"])
    hack_all = set(hack["species_leaf"])

    # Which HACK species appear in our universe at all?
    hack_top17_obs = sorted(hack_top17 & universe)
    hack_all_obs = sorted(hack_all & universe)

    # ---- Test 1: enrichment in top-N conserved control-side keystones ----
    # Define "top conserved control keystone" = keystone in >=2 control strata
    cons_top = cons[cons["n_studies_keystone_control"] >= 2]
    cons_top_set = set(cons_top["species_leaf"])

    def fisher(set_a: set, hack_set: set, universe: set, label: str):
        a = len(set_a & hack_set)
        b = len(set_a) - a
        c = len(hack_set & universe) - a
        d = len(universe - set_a - hack_set)
        if min(a, b, c, d) < 0:
            return None
        odds, p = fisher_exact([[a, b], [c, d]], alternative="greater")
        return {
            "label": label,
            "set_size": len(set_a),
            "hack_in_universe": len(hack_set & universe),
            "overlap": a,
            "expected": (len(set_a) * len(hack_set & universe)) / max(len(universe), 1),
            "odds_ratio": odds,
            "p_one_sided": p,
            "overlap_species": ",".join(sorted(set_a & hack_set)),
        }

    rows = []
    rows.append(fisher(cons_top_set, hack_top17, universe,
                       "conserved_control_keystones_>=2_studies__vs__HACK_top17"))
    rows.append(fisher(cons_top_set, hack_all, universe,
                       "conserved_control_keystones_>=2_studies__vs__HACK_all"))

    # Top conserved control by simple frequency ranking:
    cons_rank = cons.sort_values(
        ["n_keystone_control", "n_studies_keystone_control"], ascending=False
    )
    for n in (20, 50, 100):
        top = set(cons_rank.head(n)["species_leaf"])
        rows.append(fisher(top, hack_top17, universe,
                           f"top{n}_conserved_control_keystones__vs__HACK_top17"))
        rows.append(fisher(top, hack_all, universe,
                           f"top{n}_conserved_control_keystones__vs__HACK_all"))

    # ---- Test 2: enrichment in meta-analysis depleted species ----
    if len(meta):
        meta_dep = meta[(meta["pooled"] < -1) & (meta["fdr_bh"] <= 0.10)
                        & (meta["n_studies"] >= 2)]
        rows.append(fisher(set(meta_dep["species_leaf"]), hack_top17, universe,
                           "meta_depleted_log2fc<-1_FDR<=0.10_>=2studies__vs__HACK_top17"))
        rows.append(fisher(set(meta_dep["species_leaf"]), hack_all, universe,
                           "meta_depleted_log2fc<-1_FDR<=0.10_>=2studies__vs__HACK_all"))
        meta_enr = meta[(meta["pooled"] > 1) & (meta["fdr_bh"] <= 0.10)
                        & (meta["n_studies"] >= 2)]
        rows.append(fisher(set(meta_enr["species_leaf"]), hack_top17, universe,
                           "meta_enriched_log2fc>1_FDR<=0.10_>=2studies__vs__HACK_top17"))

    rows = [r for r in rows if r is not None]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "hack_concordance.tsv", sep="\t", index=False)
    print(out.to_string(index=False))

    # Per-species report card: for each HACK species, what we see
    cards = []
    for sp in sorted(hack_all):
        in_univ = sp in universe
        c_row = cons[cons["species_leaf"] == sp]
        m_row = meta[meta["species_leaf"] == sp]
        card = {
            "species_leaf": sp,
            "hack_tier": hack.loc[hack["species_leaf"] == sp, "tier"].iat[0],
            "in_our_universe": in_univ,
            "n_keystone_control_strata": int(c_row["n_keystone_control"].iat[0]) if len(c_row) else 0,
            "n_studies_keystone_control": int(c_row["n_studies_keystone_control"].iat[0]) if len(c_row) else 0,
            "n_keystone_disease_strata": int(c_row["n_keystone_disease"].iat[0]) if len(c_row) else 0,
            "frac_keystone_control": float(c_row["frac_keystone_control"].iat[0]) if len(c_row) else 0.0,
            "frac_keystone_disease": float(c_row["frac_keystone_disease"].iat[0]) if len(c_row) else 0.0,
            "delta_disease_minus_control": float(c_row["delta_frac_keystone_disease_minus_control"].iat[0])
                if len(c_row) else 0.0,
            "meta_pooled_log2fc": float(m_row["pooled"].iat[0]) if len(m_row) else np.nan,
            "meta_p": float(m_row["p"].iat[0]) if len(m_row) else np.nan,
            "meta_fdr": float(m_row["fdr_bh"].iat[0]) if len(m_row) else np.nan,
            "meta_n_studies": int(m_row["n_studies"].iat[0]) if len(m_row) else 0,
            "meta_I2": float(m_row["I2"].iat[0]) if len(m_row) else np.nan,
        }
        cards.append(card)
    cards_df = pd.DataFrame(cards)
    cards_df.to_csv(OUT / "hack_per_species_report_card.tsv",
                    sep="\t", index=False)
    print("\nHACK species report card:")
    print(cards_df.to_string(index=False))


if __name__ == "__main__":
    main()
