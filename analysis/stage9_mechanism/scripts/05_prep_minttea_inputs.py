#!/usr/bin/env python3
"""Stage 9 — build per-cohort MintTea input tables.

MintTea expects a single data.frame with:
  - 'sample_id'    (string)
  - 'disease_state' ("healthy" / "disease")
  - T__ prefixed features (taxa, CLR-transformed)
  - M__ prefixed features (metabolites, z-scored)

Inputs:
  - Stage 5 CLR species:           analysis/stage5_transformed/<COHORT>/species_clr.tsv
  - Stage 5 z-scored metabolites:  analysis/stage5_transformed/<COHORT>/metabolites_knn_zscore.tsv
  - Cohort metadata Study.Group:   metabolomics/harmonised/<COHORT>/metabolites_metadata.tsv

Outputs:
  analysis/stage9_mechanism/minttea/inputs/<COHORT>__minttea_input.tsv
"""
from pathlib import Path
import pandas as pd
import sys

ROOT = Path("/home/kardokhk/work/Omics/analysis")
OUT = ROOT / "analysis" / "stage9_mechanism" / "minttea" / "inputs"
OUT.mkdir(parents=True, exist_ok=True)

# disease vs healthy maps per cohort (Yachida pools all CRC stages; Franzosa pools CD+UC like the original IBD studies; Wang ESRD vs Control)
COHORT_LABEL_MAP = {
    "YACHIDA_CRC_2019":  {"Healthy": "healthy",
                          "HS": "disease", "MP": "disease",
                          "Stage_0": "disease", "Stage_I_II": "disease", "Stage_III_IV": "disease"},
    "FRANZOSA_IBD_2019": {"Control": "healthy", "CD": "disease", "UC": "disease"},
    "WANG_ESRD_2020":    {"Control": "healthy", "ESRD": "disease"},
}


import re as _re

def _sanitize(token: str) -> str:
    t = _re.sub(r"[^A-Za-z0-9_.]", "_", token)
    return _re.sub(r"_+", "_", t).strip("_")


def _last_species_token(lineage: str) -> str:
    """Take the s__ tail; fallback to last segment. Same convention as stage8."""
    s = str(lineage)
    if "s__" in s:
        return s.rsplit("s__", 1)[-1]
    return s.rsplit("|", 1)[-1]


def build_one(cohort: str) -> dict:
    sp_path = ROOT / "analysis" / "stage5_transformed" / cohort / "species_clr.tsv"
    me_path = ROOT / "analysis" / "stage5_transformed" / cohort / "metabolites_knn_zscore.tsv"
    md_path = ROOT / "metabolomics" / "harmonised" / cohort / "metabolites_metadata.tsv"

    sp = pd.read_csv(sp_path, sep="\t", dtype={"Sample": str})
    me = pd.read_csv(me_path, sep="\t", dtype={"Sample": str})
    md = pd.read_csv(md_path, sep="\t", dtype={"Sample": str, "Subject": str})

    # Rename species columns: lineage → "T__<species_leaf>"; if duplicate, suffix
    sp_cols = sp.columns.tolist()
    new_sp_cols = []
    seen = {}
    for c in sp_cols:
        if c == "Sample":
            new_sp_cols.append("sample_id")
            continue
        token = _sanitize(_last_species_token(c))
        key = f"T__{token}"
        if key in seen:
            seen[key] += 1
            key = f"{key}__{seen[key]}"
        else:
            seen[key] = 1
        new_sp_cols.append(key)
    sp.columns = new_sp_cols

    # Metabolite columns: prefix M__, sanitise to R-syntactic
    import re
    me_cols = me.columns.tolist()
    new_me_cols = []
    seen_m: dict[str, int] = {}
    for c in me_cols:
        if c == "Sample":
            new_me_cols.append("sample_id")
            continue
        # Replace any char that isn't a letter, digit, dot, or underscore with _
        tok = re.sub(r"[^A-Za-z0-9_.]", "_", c)
        # Collapse repeated underscores
        tok = re.sub(r"_+", "_", tok).strip("_")
        key = f"M__{tok}"
        if key in seen_m:
            seen_m[key] += 1
            key = f"{key}__{seen_m[key]}"
        else:
            seen_m[key] = 1
        new_me_cols.append(key)
    me.columns = new_me_cols

    # Group labels (need Sample → Study.Group)
    label_map = COHORT_LABEL_MAP[cohort]
    md["disease_state"] = md["Study.Group"].map(label_map)
    md = md.dropna(subset=["disease_state"])
    md = md[["Sample", "disease_state"]].rename(columns={"Sample": "sample_id"})

    # Inner join on sample_id (string types)
    joined = (sp.merge(me, on="sample_id", how="inner")
                .merge(md, on="sample_id", how="inner"))

    # Move sample_id and disease_state to front
    cols = ["sample_id", "disease_state"] + [c for c in joined.columns if c not in ("sample_id", "disease_state")]
    joined = joined[cols]

    out_path = OUT / f"{cohort}__minttea_input.tsv"
    joined.to_csv(out_path, sep="\t", index=False)
    info = {
        "cohort": cohort, "n_samples": len(joined),
        "n_healthy": int((joined["disease_state"] == "healthy").sum()),
        "n_disease": int((joined["disease_state"] == "disease").sum()),
        "n_T_features": sum(c.startswith("T__") for c in joined.columns),
        "n_M_features": sum(c.startswith("M__") for c in joined.columns),
        "path": str(out_path),
    }
    return info


if __name__ == "__main__":
    rows = []
    for c in ["YACHIDA_CRC_2019", "FRANZOSA_IBD_2019", "WANG_ESRD_2020"]:
        try:
            rows.append(build_one(c))
            print(rows[-1], flush=True)
        except Exception as e:
            print(f"FAIL {c}: {e}", file=sys.stderr)
            raise
    pd.DataFrame(rows).to_csv(OUT / "input_summary.tsv", sep="\t", index=False)
    print("DONE", flush=True)
