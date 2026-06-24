#!/usr/bin/env python3
"""Stage 9 — build per-disease depleted-keystone metabolite foreground sets.

For each disease, pull metabolites that are edge-partners (any sign, FDR<=0.05)
of any of the 70 cross-cohort depleted keystone species in the cohort/stratum.
Map cohort metabolite UIDs to HMDB/KEGG/HMDB-taxonomy via master_compound_index.

Outputs to analysis/stage9_mechanism/foreground/:
  - depleted_keystones.tsv          (70 species)
  - cohort_metabolite_map.tsv       (UID -> master row)
  - foreground_<DISEASE>.tsv        (metabolites + master annotation)
  - background_<COHORT_STRATUM>.tsv (metabolite universe per cohort/stratum)
"""

import sys
from pathlib import Path
import pandas as pd

ROOT = Path("/home/kardokhk/work/Omics/analysis")
ANA = ROOT / "analysis"
STAGE9 = ANA / "stage9_mechanism"
FG_DIR = STAGE9 / "foreground"
FG_DIR.mkdir(parents=True, exist_ok=True)

META_TSV = ANA / "stage8_meta" / "meta" / "meta_analysis_species.tsv"
MASTER = ROOT / "metabolomics" / "harmonised" / "master" / "master_compound_index.tsv"
HMDB_TAX = ROOT / "metabolomics" / "harmonised" / "reference" / "hmdb_5.0_taxonomy.tsv"

DISEASE_STRATA = {
    "CRC":     [("YACHIDA_CRC_2019", "HS"), ("YACHIDA_CRC_2019", "MP"),
                ("YACHIDA_CRC_2019", "Stage_I_II"), ("YACHIDA_CRC_2019", "Stage_III_IV")],
    "IBD-CD":  [("FRANZOSA_IBD_2019", "CD"), ("iHMP_IBDMDB_2019", "CD")],
    "IBD-UC":  [("FRANZOSA_IBD_2019", "UC"), ("iHMP_IBDMDB_2019", "UC")],
    "ESRD":    [("WANG_ESRD_2020", "ESRD")],
    "IBS":     [("MARS_IBS_2020", "C"), ("MARS_IBS_2020", "D")],
    "GASTRIC": [("ERAWIJANTARI_GASTRIC_CANCER_2020", "Gastrectomy")],
}

THRESH_FDR = 0.05
THRESH_LOG2FC = -1.0
THRESH_NSTUDIES = 3


def main():
    print("[1/4] Loading meta-analysis species table", flush=True)
    meta = pd.read_csv(META_TSV, sep="\t", dtype={"species_leaf": str})
    depleted = meta[
        (meta["fdr_bh"] <= THRESH_FDR)
        & (meta["pooled"] < THRESH_LOG2FC)
        & (meta["n_studies"] >= THRESH_NSTUDIES)
    ].copy()
    print(f"  depleted keystones: {len(depleted)} (FDR<={THRESH_FDR}, log2FC<{THRESH_LOG2FC}, n_studies>={THRESH_NSTUDIES})", flush=True)
    depleted.to_csv(FG_DIR / "depleted_keystones.tsv", sep="\t", index=False)
    depleted_set = set(depleted["species_leaf"].astype(str))

    print("[2/4] Loading master compound index", flush=True)
    master = pd.read_csv(MASTER, sep="\t", dtype=str)
    # Build long-form cohort_uid -> master row
    rows = []
    for _, r in master.iterrows():
        if pd.isna(r["Cohort.Compound.UIDs"]):
            continue
        for piece in str(r["Cohort.Compound.UIDs"]).split(";"):
            piece = piece.strip()
            if ":" not in piece:
                continue
            cohort, uid = piece.split(":", 1)
            rows.append({
                "cohort": cohort,
                "uid": uid,
                "Canonical.Key": r["Canonical.Key"],
                "HMDB": r.get("HMDB"),
                "KEGG": r.get("KEGG"),
                "Canonical.Name": r.get("Canonical.Name"),
                "HMDB.Super.Class": r.get("HMDB.Super.Class"),
                "HMDB.Class": r.get("HMDB.Class"),
                "HMDB.Sub.Class": r.get("HMDB.Sub.Class"),
                "HMDB.Direct.Parent": r.get("HMDB.Direct.Parent"),
            })
    uidmap = pd.DataFrame(rows)
    uidmap.to_csv(FG_DIR / "cohort_metabolite_map.tsv", sep="\t", index=False)
    print(f"  cohort_uid → master rows: {len(uidmap)}", flush=True)

    # Also pull HMDB taxonomy reference for fallback annotation of HMDB-only IDs
    print("[3/4] Loading HMDB taxonomy reference (for fallback)", flush=True)
    hmdb_tax = pd.read_csv(HMDB_TAX, sep="\t", dtype=str)

    print("[4/4] Per-disease foreground (depleted-keystone metabolite partners)", flush=True)
    summary_rows = []
    for disease, strata in DISEASE_STRATA.items():
        fg_meta_set = set()         # cohort_uid foreground
        bg_meta_set = set()         # cohort_uid background
        per_stratum_counts = []
        for cohort, stratum in strata:
            edge_p = ANA / "stage6_networks" / cohort / "spearman" / stratum / "edges_fdr05.tsv"
            if not edge_p.exists():
                print(f"  ! missing edges: {edge_p}", file=sys.stderr)
                continue
            ed = pd.read_csv(edge_p, sep="\t", dtype=str)
            ed["qval"] = pd.to_numeric(ed["qval"], errors="coerce")
            # All metabolites in this stratum's network = background
            stratum_bg = set(ed["metabolite"].astype(str))
            bg_meta_set |= {(cohort, m) for m in stratum_bg}
            # Foreground = metabolites edge-partnered with any depleted species (any sign)
            sp = ed["species"].astype(str)
            # species_leaf = the s__ tail token (or last segment if no s__)
            def _leaf(lineage: str) -> str:
                if "s__" in lineage:
                    return lineage.rsplit("s__", 1)[-1]
                return lineage.rsplit("|", 1)[-1]
            sp_leaf = sp.map(_leaf)
            keystone_mask = sp_leaf.isin(depleted_set)
            stratum_fg = set(ed.loc[keystone_mask, "metabolite"].astype(str))
            fg_meta_set |= {(cohort, m) for m in stratum_fg}
            per_stratum_counts.append({
                "disease": disease, "cohort": cohort, "stratum": stratum,
                "n_edges_fdr05": len(ed),
                "n_metabolites_bg": len(stratum_bg),
                "n_keystones_present": int(len(set(sp_leaf[keystone_mask]))),
                "n_metabolites_fg": len(stratum_fg),
            })

        # Annotate fg/bg via uidmap
        if not fg_meta_set:
            print(f"  ! disease={disease}: empty foreground (no depleted keystones present?)", file=sys.stderr)
        fg_df = pd.DataFrame(sorted(fg_meta_set), columns=["cohort", "uid"])
        fg_ann = fg_df.merge(uidmap, how="left", on=["cohort", "uid"])
        fg_ann.to_csv(FG_DIR / f"foreground_{disease}.tsv", sep="\t", index=False)

        bg_df = pd.DataFrame(sorted(bg_meta_set), columns=["cohort", "uid"])
        bg_ann = bg_df.merge(uidmap, how="left", on=["cohort", "uid"])
        bg_ann.to_csv(FG_DIR / f"background_{disease}.tsv", sep="\t", index=False)

        # Canonical compound-level (dedup by Canonical.Key when known)
        fg_canon = fg_ann.dropna(subset=["Canonical.Key"])["Canonical.Key"].nunique()
        bg_canon = bg_ann.dropna(subset=["Canonical.Key"])["Canonical.Key"].nunique()
        summary_rows.append({
            "disease": disease,
            "n_strata": len(strata),
            "n_fg_cohort_uid": len(fg_df),
            "n_bg_cohort_uid": len(bg_df),
            "n_fg_canonical": fg_canon,
            "n_bg_canonical": bg_canon,
            "n_fg_with_HMDB": int(fg_ann["HMDB"].notna().sum()),
            "n_bg_with_HMDB": int(bg_ann["HMDB"].notna().sum()),
            "n_fg_with_KEGG": int(fg_ann["KEGG"].notna().sum()),
            "n_bg_with_KEGG": int(bg_ann["KEGG"].notna().sum()),
        })
        for row in per_stratum_counts:
            print("  ", row, flush=True)

    pd.DataFrame(summary_rows).to_csv(FG_DIR / "foreground_summary.tsv", sep="\t", index=False)
    print("\n  summary:", flush=True)
    print(pd.DataFrame(summary_rows).to_string(index=False), flush=True)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
