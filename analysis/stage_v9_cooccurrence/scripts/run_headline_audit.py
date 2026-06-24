#!/usr/bin/env python3
"""Headline-edge survival audit (v8 vs v9 gated).

(a) CRC × Primary bile acid biosynthesis (KEGG map00120): edges between
    the 70 depleted-core species and bile-acid metabolites in YACHIDA_CRC
    (any CRC-arm stratum: HS, MP, Stage_I_II, Stage_III_IV, pooled)
    and WANG_ESRD (ESRD, Control, pooled).
(b) WANG_ESRD butyrate: edges to butyric acid (HMDB0000039) in
    WANG_ESRD ESRD stratum.
(c) FRANZOSA Lachnospiraceae × HILIC: MintTea 4 Lachnospiraceae species
    × HILIC metabolites in CD / UC.

Outputs:
  stage_v9_cooccurrence/headline_audit.tsv (long format)
  stage_v9_cooccurrence/headline_audit_summary.json
"""
import os, json
import pandas as pd
import numpy as np

ROOT = "/home/kardokhk/work/Omics/analysis/analysis"
PROJ = "/home/kardokhk/work/Omics/analysis"
OUT  = os.path.join(ROOT, "stage_v9_cooccurrence")

# 1. 70 depleted-core species (last column is full taxonomy)
dep = pd.read_csv(f"{ROOT}/stage9_mechanism/foreground/depleted_keystones.tsv", sep="\t")
DEPLETED_FULL = set(dep["any_full_taxonomy"].dropna().tolist())
DEPLETED_LEAF = set(dep["species_leaf"].dropna().tolist())

# 2. Master compound index (bile acid annotation + butyrate UID)
mci = pd.read_csv(f"{PROJ}/metabolomics/harmonised/master/master_compound_index.tsv", sep="\t")

# Bile-acid metabolites: HMDB Sub.Class == 'Bile acids, alcohols and derivatives' OR class words
def is_bile_acid(row):
    for col in ["HMDB.Class","HMDB.Sub.Class","HMDB.Direct.Parent","Canonical.Name"]:
        v = row.get(col)
        if isinstance(v, str) and ("bile acid" in v.lower() or "cholic" in v.lower() or
                                   "chenodeoxychol" in v.lower() or "deoxychol" in v.lower() or
                                   "lithochol" in v.lower() or "ursodeoxy" in v.lower() or
                                   "taurochol" in v.lower() or "glycochol" in v.lower() or
                                   "taurodeoxychol" in v.lower() or "tauroursodeoxychol" in v.lower() or
                                   "glycodeoxychol" in v.lower() or "glycoursodeoxychol" in v.lower()):
            return True
    return False
mci_ba = mci[mci.apply(is_bile_acid, axis=1)].copy()
print(f"[bile acid] {len(mci_ba)} bile-acid compound rows in master index")

# Build cohort -> set of bile-acid metabolite UIDs (the names used in edge files)
def expand_uids(s):
    if not isinstance(s, str): return []
    out = []
    for chunk in s.split(";"):
        if ":" in chunk:
            _, uid = chunk.split(":",1)
            out.append(uid)
    return out

cohort_bile = {c:set() for c in ["YACHIDA_CRC_2019","WANG_ESRD_2020","FRANZOSA_IBD_2019","iHMP_IBDMDB_2019","MARS_IBS_2020","ERAWIJANTARI_GASTRIC_CANCER_2020"]}
for _, r in mci_ba.iterrows():
    s = r.get("Cohort.Compound.UIDs")
    if not isinstance(s, str): continue
    for chunk in s.split(";"):
        if ":" not in chunk: continue
        cohort, uid = chunk.split(":",1)
        if cohort in cohort_bile:
            cohort_bile[cohort].add(uid)

# Butyrate UIDs across cohorts (HMDB0000039)
mci_but = mci[mci["HMDB"] == "HMDB0000039"]
cohort_butyrate = {}
for _, r in mci_but.iterrows():
    for chunk in str(r.get("Cohort.Compound.UIDs","")).split(";"):
        if ":" in chunk:
            c, uid = chunk.split(":",1)
            cohort_butyrate.setdefault(c, set()).add(uid)
print(f"[butyrate] WANG UIDs: {cohort_butyrate.get('WANG_ESRD_2020')}")
print(f"[bile acid] YACHIDA UIDs (first 5): {list(cohort_bile['YACHIDA_CRC_2019'])[:5]}")
print(f"[bile acid] WANG UIDs (first 5): {list(cohort_bile['WANG_ESRD_2020'])[:5]}")

# 3. MintTea Franzosa Lachnospiraceae module: use the spec's "4 Lachnospiraceae species"
# Pull top 4 Lachnospiraceae species by frequency from feat_pairs.tsv
fp = pd.read_csv(f"{ROOT}/analysis/stage9_mechanism/minttea/FRANZOSA_IBD_2019/feat_pairs.tsv".replace("analysis/analysis","analysis"), sep="\t")
# robust path
fp_path = f"{ROOT}/stage9_mechanism/minttea/FRANZOSA_IBD_2019/feat_pairs.tsv"
fp = pd.read_csv(fp_path, sep="\t")
# Identify Lachnospiraceae taxa appearing in the modules
def is_tax(s):
    return isinstance(s, str) and s.startswith("T__")
lach_counts = {}
for col in ["feature.x","feature.y"]:
    for v in fp[col]:
        if isinstance(v, str) and v.startswith("T__"):
            stripped = v[3:]
            if "Lachnospira" in stripped or "Lachno" in stripped:
                lach_counts[stripped] = lach_counts.get(stripped, 0) + int(fp.loc[(fp["feature.x"]==v)|(fp["feature.y"]==v), "N"].sum())
# Get top 4 by frequency
top4 = sorted(lach_counts.items(), key=lambda kv: -kv[1])[:4]
print("[Lachnospiraceae top 4 from MintTea]:", top4)
LACH4_LEAF = {n for n,_ in top4}
# Map to full species names: the edges file uses k__...|s__<leaf> -> the suffix after s__
# Build a leaf->full map from a cohort's stage5 file headers
sp_franz_cols = pd.read_csv(f"{ROOT}/stage4_features/FRANZOSA_IBD_2019/final/species.tsv",
                            sep="\t", nrows=0).columns.tolist()
leaf2full = {}
for c in sp_franz_cols:
    if c.startswith("k__"):
        leaf = c.split("|s__")[-1] if "|s__" in c else c
        leaf2full[leaf] = c
LACH4_FULL = {leaf2full[l] for l in LACH4_LEAF if l in leaf2full}
missing = LACH4_LEAF - set(leaf2full.keys())
if missing:
    # Try with prefix differences: some MintTea leaves had underscores added
    for l in list(missing):
        # try fuzzy
        for k, v in leaf2full.items():
            if l in k or k in l:
                LACH4_FULL.add(v)
                missing.discard(l)
                break
print("[Lachnospiraceae 4 full taxonomy]:", LACH4_FULL)

# HILIC metabolite filter: name contains "HILIC"
def is_hilic(metname):
    return isinstance(metname, str) and ("HILIC" in metname or "HILn" in metname or "HILp" in metname)

# === Audits ===
records = []

def count_edges_v8(cohort, stratum, sp_set, met_set, met_filter=None):
    path = f"{ROOT}/stage6_networks/{cohort}/spearman/{stratum}/edges_fdr05.tsv"
    if not os.path.exists(path): return 0, None
    e = pd.read_csv(path, sep="\t")
    if sp_set is not None:
        e = e[e["species"].isin(sp_set)]
    if met_set is not None:
        e = e[e["metabolite"].isin(met_set)]
    if met_filter is not None:
        e = e[e["metabolite"].map(met_filter)]
    return len(e), e

def count_edges_v9(cohort, stratum, sp_set, met_set, met_filter=None):
    path = f"{OUT}/{cohort}/{stratum}/edges_gated_fdr05.tsv"
    if not os.path.exists(path): return 0, None
    e = pd.read_csv(path, sep="\t")
    if len(e) == 0: return 0, e
    if sp_set is not None:
        e = e[e["species"].isin(sp_set)]
    if met_set is not None:
        e = e[e["metabolite"].isin(met_set)]
    if met_filter is not None:
        e = e[e["metabolite"].map(met_filter)]
    return len(e), e

# (a) CRC × bile acid:  YACHIDA strata (CRC arms = HS, MP, Stage_I_II, Stage_III_IV, pooled) + WANG strata
audit_a = []
for stratum in ["Healthy","HS","MP","Stage_I_II","Stage_III_IV","pooled"]:
    n8,_ = count_edges_v8("YACHIDA_CRC_2019", stratum, DEPLETED_FULL, cohort_bile["YACHIDA_CRC_2019"])
    n9,_ = count_edges_v9("YACHIDA_CRC_2019", stratum, DEPLETED_FULL, cohort_bile["YACHIDA_CRC_2019"])
    audit_a.append(("YACHIDA_CRC_2019", stratum, n8, n9))
    records.append({"headline":"CRC_bile_acid","cohort":"YACHIDA_CRC_2019","stratum":stratum,"n_v8":n8,"n_v9":n9})
for stratum in ["Control","ESRD","pooled"]:
    n8,_ = count_edges_v8("WANG_ESRD_2020", stratum, DEPLETED_FULL, cohort_bile["WANG_ESRD_2020"])
    n9,_ = count_edges_v9("WANG_ESRD_2020", stratum, DEPLETED_FULL, cohort_bile["WANG_ESRD_2020"])
    audit_a.append(("WANG_ESRD_2020", stratum, n8, n9))
    records.append({"headline":"CRC_bile_acid","cohort":"WANG_ESRD_2020","stratum":stratum,"n_v8":n8,"n_v9":n9})

# (b) WANG butyrate in ESRD stratum
wang_buty = cohort_butyrate.get("WANG_ESRD_2020", set())
n8,_ = count_edges_v8("WANG_ESRD_2020", "ESRD", None, wang_buty)
n9,_ = count_edges_v9("WANG_ESRD_2020", "ESRD", None, wang_buty)
records.append({"headline":"WANG_butyrate","cohort":"WANG_ESRD_2020","stratum":"ESRD","n_v8":n8,"n_v9":n9})

# Also Control / pooled for context
for stratum in ["Control","pooled"]:
    n8,_ = count_edges_v8("WANG_ESRD_2020", stratum, None, wang_buty)
    n9,_ = count_edges_v9("WANG_ESRD_2020", stratum, None, wang_buty)
    records.append({"headline":"WANG_butyrate","cohort":"WANG_ESRD_2020","stratum":stratum,"n_v8":n8,"n_v9":n9})

# (c) Franzosa Lachnospiraceae × HILIC in CD / UC (and pooled, Control)
for stratum in ["Control","CD","UC","pooled"]:
    n8,_ = count_edges_v8("FRANZOSA_IBD_2019", stratum, LACH4_FULL, None, met_filter=is_hilic)
    n9,_ = count_edges_v9("FRANZOSA_IBD_2019", stratum, LACH4_FULL, None, met_filter=is_hilic)
    records.append({"headline":"FRANZOSA_Lach_HILIC","cohort":"FRANZOSA_IBD_2019","stratum":stratum,"n_v8":n8,"n_v9":n9})

df = pd.DataFrame(records)
df.to_csv(f"{OUT}/headline_audit.tsv", sep="\t", index=False)
print("\n=== HEADLINE AUDIT ===")
print(df.to_string(index=False))

summary = {
    "n_depleted_core_species": len(DEPLETED_FULL),
    "n_bile_acid_compound_rows": int(len(mci_ba)),
    "yachida_bile_acid_uids": sorted(list(cohort_bile["YACHIDA_CRC_2019"])),
    "wang_bile_acid_uids": sorted(list(cohort_bile["WANG_ESRD_2020"])),
    "wang_butyrate_uids": sorted(list(wang_buty)),
    "franzosa_lach4": sorted(list(LACH4_FULL)),
    "totals": {
        "CRC_bile_acid_v8_total": int(df[df["headline"]=="CRC_bile_acid"]["n_v8"].sum()),
        "CRC_bile_acid_v9_total": int(df[df["headline"]=="CRC_bile_acid"]["n_v9"].sum()),
        "WANG_butyrate_ESRD_v8": int(df.query("headline=='WANG_butyrate' and stratum=='ESRD'")["n_v8"].sum()),
        "WANG_butyrate_ESRD_v9": int(df.query("headline=='WANG_butyrate' and stratum=='ESRD'")["n_v9"].sum()),
        "FRANZOSA_Lach_HILIC_v8_CD_UC": int(df.query("headline=='FRANZOSA_Lach_HILIC' and stratum in ['CD','UC']")["n_v8"].sum()),
        "FRANZOSA_Lach_HILIC_v9_CD_UC": int(df.query("headline=='FRANZOSA_Lach_HILIC' and stratum in ['CD','UC']")["n_v9"].sum()),
    }
}
with open(f"{OUT}/headline_audit_summary.json","w") as f:
    json.dump(summary, f, indent=2)
print("\n[summary]", json.dumps(summary["totals"], indent=2))
