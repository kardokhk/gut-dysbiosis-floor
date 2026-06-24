#!/usr/bin/env python3
"""Stage 9 — cross-disease nominal enrichment view.

FDR is conservative when annotated-metabolite universes are small (Franzosa/iHMP
HMDB coverage ~15-20 compounds). Build a nominal-p (≤0.05, one-sided greater)
ranking across diseases and identify terms shared by ≥2 diseases.
"""
from pathlib import Path
import pandas as pd

OUT = Path("/home/kardokhk/work/Omics/analysis/analysis/stage9_mechanism/enrichment")
DISEASES = ["CRC", "IBD-CD", "IBD-UC", "ESRD", "IBS"]
KINDS = ["HMDB_Super_Class", "HMDB_Class", "HMDB_Sub_Class", "kegg_pathway"]

NOM_P = 0.10  # relaxed: annotated universes are small (15-180), FDR is overly conservative

rows = []
for disease in DISEASES:
    for kind in KINDS:
        # Filename: HMDB.X.Y → HMDB_X_Y; KEGG goes by 'kegg_pathway'
        if kind == "kegg_pathway":
            p = OUT / f"{disease}__kegg_pathway.tsv"
        else:
            p = OUT / f"{disease}__{kind}.tsv"
        if not p.exists():
            continue
        df = pd.read_csv(p, sep="\t")
        if df.empty:
            continue
        nom = df[df["p_value"] <= NOM_P].copy()
        nom["disease"] = disease
        nom["kind"] = kind
        rows.append(nom)

all_nom = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
all_nom.to_csv(OUT / "all_nominal_terms_long.tsv", sep="\t", index=False)
print(f"Nominal (p≤{NOM_P}) term-disease pairs: {len(all_nom)}")

if not all_nom.empty:
    # Term label key includes pathway-id+name for KEGG, or term itself
    all_nom["term_key"] = all_nom.apply(
        lambda r: f"{r['term']}: {r['term_label']}" if pd.notna(r.get("term_label")) and r["term_label"] != r["term"] else r["term"],
        axis=1)
    counts = (all_nom.groupby(["kind", "term_key"])
              .agg(n_diseases=("disease", "nunique"),
                   diseases=("disease", lambda s: ";".join(sorted(set(s)))),
                   min_p=("p_value", "min"),
                   max_OR=("odds_ratio", "max"))
              .reset_index()
              .sort_values(["kind", "n_diseases", "min_p"], ascending=[True, False, True]))
    counts.to_csv(OUT / "cross_disease_nominal_counts.tsv", sep="\t", index=False)
    core = counts[counts["n_diseases"] >= 2]
    core.to_csv(OUT / "core_nominal_terms.tsv", sep="\t", index=False)
    print(f"Terms enriched (nominal) in ≥2 diseases: {len(core)}")
    print(core.head(30).to_string(index=False))
