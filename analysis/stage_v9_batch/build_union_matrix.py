#!/usr/bin/env python
"""Build union species relative-abundance matrix across all 13 cohorts.

Discovery (6): rows = Sample, cols = full-lineage species; values = relative
abundances. We extract the s__leaf name. Disease label derived from harmonised
metadata 'Study.Group'.

Held-out (7): merged MetaPhlAn4 abundance tables (clade_name x sample). We
filter to species (|s__... and no |t__) and select the leaf.

Output:
  stage_v9_batch/union_species_relabund.tsv  (rows=species_leaf, cols=Sample)
  stage_v9_batch/union_sample_metadata.tsv  (Sample, Cohort, Disease, Group)
"""
import os, sys
import numpy as np
import pandas as pd

OUT = "/home/kardokhk/work/Omics/analysis/analysis/stage_v9_batch"
os.makedirs(OUT, exist_ok=True)

# ---------------- discovery cohorts ----------------
DISCOVERY = {
    "YACHIDA_CRC_2019": {
        "species": "/home/kardokhk/work/Omics/analysis/analysis/stage4_features/YACHIDA_CRC_2019/final/species.tsv",
        "meta":    "/home/kardokhk/work/Omics/analysis/metabolomics/harmonised/YACHIDA_CRC_2019/metabolites_metadata.tsv",
        "ctrl": {"Healthy"},
        "case": {"Stage_0", "Stage_I_II", "Stage_III_IV", "HS", "MP"},
        "disease_label": "CRC",
    },
    "ERAWIJANTARI_GASTRIC_CANCER_2020": {
        "species": "/home/kardokhk/work/Omics/analysis/analysis/stage4_features/ERAWIJANTARI_GASTRIC_CANCER_2020/final/species.tsv",
        "meta":    "/home/kardokhk/work/Omics/analysis/metabolomics/harmonised/ERAWIJANTARI_GASTRIC_CANCER_2020/metabolites_metadata.tsv",
        "ctrl": {"Healthy"}, "case": {"Gastrectomy"},
        "disease_label": "Gastric",
    },
    "FRANZOSA_IBD_2019": {
        "species": "/home/kardokhk/work/Omics/analysis/analysis/stage4_features/FRANZOSA_IBD_2019/final/species.tsv",
        "meta":    "/home/kardokhk/work/Omics/analysis/metabolomics/harmonised/FRANZOSA_IBD_2019/metabolites_metadata.tsv",
        "ctrl": {"Control"}, "case": {"CD", "UC"},
        "disease_label": "IBD",
    },
    "iHMP_IBDMDB_2019": {
        "species": "/home/kardokhk/work/Omics/analysis/analysis/stage4_features/iHMP_IBDMDB_2019/final/species.tsv",
        "meta":    "/home/kardokhk/work/Omics/analysis/metabolomics/harmonised/iHMP_IBDMDB_2019/metabolites_metadata.tsv",
        "ctrl": {"nonIBD"}, "case": {"CD", "UC"},
        "disease_label": "IBD",
    },
    "MARS_IBS_2020": {
        "species": "/home/kardokhk/work/Omics/analysis/analysis/stage4_features/MARS_IBS_2020/final/species.tsv",
        "meta":    "/home/kardokhk/work/Omics/analysis/metabolomics/harmonised/MARS_IBS_2020/metabolites_metadata.tsv",
        "ctrl": {"H"}, "case": {"C", "D"},
        "disease_label": "IBS",
    },
    "WANG_ESRD_2020": {
        "species": "/home/kardokhk/work/Omics/analysis/analysis/stage4_features/WANG_ESRD_2020/final/species.tsv",
        "meta":    "/home/kardokhk/work/Omics/analysis/metabolomics/harmonised/WANG_ESRD_2020/metabolites_metadata.tsv",
        "ctrl": {"Control"}, "case": {"ESRD"},
        "disease_label": "ESRD",
    },
}

# ---------------- held-out cohorts ----------------
HELDOUT = {
    "HIRAYAMA_PD_2024": {
        "abund": "/home/kardokhk/work/Omics/analysis/metagenomics/processed/HIRAYAMA_PD_2024/metaphlan4/merged_abundance.tsv",
        "meta_kind": "hirayama",
        "disease_label": "PD",
    },
    "ZELLER_CRC_2014": {
        "abund": "/home/kardokhk/work/Omics/analysis/metagenomics/processed/ZELLER_CRC_2014/metaphlan4/merged_abundance.tsv",
        "meta": "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/ZELLER_CRC_2014/ZELLER_CRC_2014_metadata.tsv",
        "case_col":"Study.Group","case_val":"CRC","ctrl_val":"Control",
        "disease_label":"CRC",
    },
    "WALLEN_PD_2022": {
        "abund": "/home/kardokhk/work/Omics/analysis/metagenomics/processed/WALLEN_PD_2022/metaphlan4/merged_abundance.tsv",
        "meta": "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/WALLEN_PD_2022/WALLEN_PD_2022_metadata.tsv",
        "case_col":"Study.Group","case_val":"PD","ctrl_val":"Control",
        "disease_label":"PD",
    },
    "KARLSSON_T2D_2013": {
        "abund": "/home/kardokhk/work/Omics/analysis/metagenomics/processed/KARLSSON_T2D_2013/metaphlan4/merged_abundance.tsv",
        "meta": "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/KARLSSON_T2D_2013/KARLSSON_T2D_2013_metadata.tsv",
        "case_col":"Study.Group","case_val":"T2D","ctrl_val":"Control",
        "disease_label":"T2D",
    },
    "HEQ_CD_2017": {
        "abund": "/home/kardokhk/work/Omics/analysis/metagenomics/processed/HEQ_CD_2017/metaphlan4/merged_abundance.tsv",
        "meta": "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/HEQ_CD_2017/metadata.tsv",
        "case_col":"Study_Group","case_val":"CD","ctrl_val":"Control",
        "disease_label":"IBD",
    },
    "IMSMS_MS_2022": {
        "abund": "/home/kardokhk/work/Omics/analysis/metagenomics/processed/IMSMS_MS_2022/metaphlan4/merged_abundance.tsv",
        "meta": "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/IMSMS_MS_2022/metadata.tsv",
        "case_col":"Study_Group","case_val":"MS","ctrl_val":"Control",
        "disease_label":"MS",
    },
    "ZHUF_SCZ_2020": {
        "abund": "/home/kardokhk/work/Omics/analysis/metagenomics/processed/ZHUF_SCZ_2020/metaphlan4/merged_abundance.tsv",
        "meta": "/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/ZHUF_SCZ_2020/metadata.tsv",
        "case_col":"Study_Group","case_val":"SCZ","ctrl_val":"Control",
        "disease_label":"SCZ",
    },
}


def lineage_to_leaf(col):
    if "|s__" in col:
        return col.split("|s__")[-1]
    return None


def load_discovery(info):
    df = pd.read_csv(info["species"], sep="\t", dtype={"Sample": str})
    samples = df["Sample"].astype(str).tolist()
    species_cols = [c for c in df.columns if c != "Sample"]
    leafs = [lineage_to_leaf(c) for c in species_cols]
    keep = [(c, l) for c, l in zip(species_cols, leafs) if l is not None]
    mat = df.set_index("Sample")[[c for c, _ in keep]].astype(float)
    mat.columns = [l for _, l in keep]
    # group duplicate leaves by sum
    if mat.columns.duplicated().any():
        mat = mat.T.groupby(level=0).sum().T
    # transpose so species are rows
    sp = mat.T
    sp.columns = samples
    # metadata
    md = pd.read_csv(info["meta"], sep="\t", dtype={"Sample": str})
    md = md[["Sample", "Study.Group"]].drop_duplicates(subset=["Sample"])
    return sp, md


def load_heldout_abund(path):
    # MetaPhlAn4 merged abundance
    df = pd.read_csv(path, sep="\t", skiprows=1, dtype={"clade_name": str})
    df.columns = [c.replace(".mpa4", "") for c in df.columns]
    df = df[df["clade_name"].str.contains(r"\|s__", regex=True) &
            ~df["clade_name"].str.contains(r"\|t__", regex=True)].copy()
    df["leaf"] = df["clade_name"].str.extract(r"\|s__([^|]+)$")[0]
    sample_cols = [c for c in df.columns if c not in ("clade_name", "leaf")]
    df["_sum"] = df[sample_cols].sum(axis=1)
    df = df.sort_values("_sum", ascending=False).drop_duplicates("leaf")
    sp = df.set_index("leaf")[sample_cols].astype(float)
    sp.columns = [str(c) for c in sp.columns]
    return sp


def load_heldout(cohort, info):
    sp = load_heldout_abund(info["abund"])
    if info.get("meta_kind") == "hirayama":
        md = pd.read_csv("/home/kardokhk/work/Omics/analysis/metagenomics/raw_metagenomics/metadata/DRA016410_full.tsv", sep="\t", dtype=str)
        md["g"] = md["sample_title"].map(lambda t: "PD" if str(t).startswith("I-") else ("Control" if str(t).startswith("N-") else "Other"))
        md = md.rename(columns={"run_accession": "Sample"})
        md["Sample"] = md["Sample"].astype(str)
        md = md[["Sample", "g"]].rename(columns={"g": "Study.Group"})
    else:
        md = pd.read_csv(info["meta"], sep="\t", dtype=str)
        col = info["case_col"]
        md = md[["run_accession", col]].rename(columns={"run_accession": "Sample", col: "Study.Group"})
        md["Sample"] = md["Sample"].astype(str)
    return sp, md


# ------- build union --------
all_species = set()
cohort_tables = {}
cohort_meta_rows = []

for c, info in DISCOVERY.items():
    print(f"[discovery] {c}", flush=True)
    sp, md = load_discovery(info)
    cohort_tables[c] = sp
    all_species.update(sp.index.tolist())
    md = md.copy()
    md["Cohort"] = c
    md["Disease"] = info["disease_label"]
    sg = md["Study.Group"].astype(str)
    md["CaseCtrl"] = np.where(sg.isin(info["ctrl"]), "Control",
                              np.where(sg.isin(info["case"]), "Case", "Other"))
    cohort_meta_rows.append(md[["Sample","Cohort","Disease","Study.Group","CaseCtrl"]])

for c, info in HELDOUT.items():
    print(f"[heldout] {c}", flush=True)
    sp, md = load_heldout(c, info)
    cohort_tables[c] = sp
    all_species.update(sp.index.tolist())
    md = md.copy()
    md["Cohort"] = c
    md["Disease"] = info["disease_label"]
    sg = md["Study.Group"].astype(str)
    if c == "HIRAYAMA_PD_2024":
        ctrl_v, case_v = "Control", "PD"
    else:
        ctrl_v, case_v = info["ctrl_val"], info["case_val"]
    md["CaseCtrl"] = np.where(sg == ctrl_v, "Control",
                              np.where(sg == case_v, "Case", "Other"))
    cohort_meta_rows.append(md[["Sample","Cohort","Disease","Study.Group","CaseCtrl"]])


species_index = sorted(all_species)
print(f"Union species: {len(species_index)}", flush=True)

# assemble union matrix
union_blocks = []
for c, sp in cohort_tables.items():
    sp2 = sp.reindex(species_index).fillna(0.0)
    union_blocks.append(sp2)
union = pd.concat(union_blocks, axis=1)
# any duplicate sample names?
if union.columns.duplicated().any():
    dup = union.columns[union.columns.duplicated()].tolist()
    print(f"WARN: duplicated samples: {dup[:5]} (n={len(dup)})", flush=True)

# merge metadata (keep only samples present in union)
meta = pd.concat(cohort_meta_rows, ignore_index=True)
meta["Sample"] = meta["Sample"].astype(str)
meta = meta.drop_duplicates(subset=["Sample","Cohort"])

# subset to samples present in matrix
samples_in_mat = set(union.columns.astype(str))
meta = meta[meta["Sample"].isin(samples_in_mat)].copy()

# subset matrix to samples in metadata with non-Other label preference: keep all that exist in metadata
keep_samples = meta["Sample"].tolist()
# Order matrix columns according to metadata order
union2 = union.loc[:, keep_samples]

# renormalise each sample to sum=1 (since raw rel-abund may sum to ~1 already; for held-out MPA4 sums to 100)
col_sums = union2.sum(axis=0)
union_norm = union2.div(col_sums.replace(0, np.nan), axis=1).fillna(0.0)

union_norm.to_csv(os.path.join(OUT, "union_species_relabund.tsv"), sep="\t")
meta.to_csv(os.path.join(OUT, "union_sample_metadata.tsv"), sep="\t", index=False)
print(f"Wrote union matrix: {union_norm.shape}", flush=True)
print(f"Wrote metadata: {meta.shape}", flush=True)
print(meta.groupby(['Cohort','CaseCtrl']).size().to_string())
