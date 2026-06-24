#!/usr/bin/env python3
"""Stage 9 — pooled-across-diseases enrichment for max sensitivity.

Union fg (any disease) vs union bg. Useful as a sensitivity to the per-disease
analyses: pools annotated metabolites to fight the tiny-universe problem in
Franzosa/iHMP.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

FG_DIR = Path("/home/kardokhk/work/Omics/analysis/analysis/stage9_mechanism/foreground")
OUT = Path("/home/kardokhk/work/Omics/analysis/analysis/stage9_mechanism/enrichment")
KEGG_LIST = Path("/home/kardokhk/work/Omics/analysis/metabolomics/harmonised/reference/kegg/kegg_pathway_list.tsv")
KEGG_LINK = Path("/home/kardokhk/work/Omics/analysis/metabolomics/harmonised/reference/kegg/kegg_pathway_cpd.tsv")

DISEASES = ["CRC", "IBD-CD", "IBD-UC", "ESRD", "IBS"]

fg_all, bg_all = [], []
for d in DISEASES:
    fg_all.append(pd.read_csv(FG_DIR / f"foreground_{d}.tsv", sep="\t", dtype=str))
    bg_all.append(pd.read_csv(FG_DIR / f"background_{d}.tsv", sep="\t", dtype=str))
fg = pd.concat(fg_all, ignore_index=True)
bg = pd.concat(bg_all, ignore_index=True)

# Dedup by Canonical.Key
def dedup(df):
    df = df.copy()
    pseudo = df["cohort"].astype(str) + ":" + df["uid"].astype(str)
    df["__ckey__"] = df["Canonical.Key"].fillna(pseudo)
    df = df.sort_values("HMDB", na_position="last").drop_duplicates("__ckey__", keep="first")
    return df

fg = dedup(fg)
bg = dedup(bg)
print(f"Union fg canonical: {len(fg)}, union bg canonical: {len(bg)}")

# Load KEGG
plist = pd.read_csv(KEGG_LIST, sep="\t", header=None, names=["pathway", "name"])
pathway_name = dict(zip(plist["pathway"], plist["name"]))
link = pd.read_csv(KEGG_LINK, sep="\t", header=None, names=["pathway", "cpd"])
link["pathway"] = link["pathway"].str.replace("path:", "", regex=False)
link["cpd"] = link["cpd"].str.replace("cpd:", "", regex=False)
cpd_to_pathways: dict[str, set[str]] = {}
for cpd, pw in zip(link["cpd"], link["pathway"]):
    if pw in {"map01100", "map01110", "map01120"}:
        continue
    cpd_to_pathways.setdefault(cpd, set()).add(pw)


def fisher_enrich(fg_terms, bg_terms, n_fg, n_bg, term_label=None, level=""):
    rows = []
    for term in sorted(set(bg_terms.keys()) | set(fg_terms.keys())):
        bg_hits = bg_terms.get(term, set())
        fg_hits = fg_terms.get(term, set())
        a = len(fg_hits); b = n_fg - a
        c = len(bg_hits) - a; d = n_bg - n_fg - c
        if a < 2 or len(bg_hits) < 3 or c < 0 or d < 0:
            continue
        odds, p = fisher_exact([[a, b], [c, d]], alternative="greater")
        rows.append({"level": level, "term": term,
                     "term_label": (term_label.get(term) if term_label else term),
                     "fg_hits": a, "fg_total": n_fg,
                     "bg_hits_total": len(bg_hits), "bg_total": n_bg,
                     "odds_ratio": odds, "p_value": p,
                     "fg_members": ";".join(sorted(fg_hits))})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("p_value")
        df["fdr_bh"] = multipletests(df["p_value"], method="fdr_bh")[1]
    return df


# HMDB taxonomy enrichment per level (union)
out_rows = []
for level in ["HMDB.Super.Class", "HMDB.Class", "HMDB.Sub.Class"]:
    fg_h = fg.dropna(subset=["HMDB", level])
    bg_h = bg.dropna(subset=["HMDB", level])
    fg_uni = set(fg_h["__ckey__"])
    bg_uni = set(bg_h["__ckey__"]) | fg_uni
    fg_t, bg_t = {}, {}
    for ck, t in zip(fg_h["__ckey__"], fg_h[level]):
        fg_t.setdefault(t, set()).add(ck)
    for ck, t in zip(bg_h["__ckey__"], bg_h[level]):
        bg_t.setdefault(t, set()).add(ck)
    for t, mem in fg_t.items():
        bg_t.setdefault(t, set()).update(mem)
    res = fisher_enrich(fg_t, bg_t, len(fg_uni), len(bg_uni), level=level)
    res.to_csv(OUT / f"UNION__{level.replace('.', '_')}.tsv", sep="\t", index=False)
    print(f"  UNION {level}: {len(res)} tested, top:")
    print(res.head(10).to_string(index=False))
    out_rows.append(res.assign(level=level))

# KEGG pathway (union)
fg_k = fg.dropna(subset=["KEGG"]).copy()
bg_k = bg.dropna(subset=["KEGG"]).copy()
def first(x):
    if not isinstance(x, str): return None
    t = x.split(";")[0].strip()
    return t if t.startswith("C") and len(t) >= 5 else None
fg_k["KEGG_id"] = fg_k["KEGG"].map(first)
bg_k["KEGG_id"] = bg_k["KEGG"].map(first)
fg_k = fg_k.dropna(subset=["KEGG_id"]); bg_k = bg_k.dropna(subset=["KEGG_id"])
fg_uni = set(fg_k["__ckey__"]); bg_uni = set(bg_k["__ckey__"]) | fg_uni
fg_t, bg_t = {}, {}
for ck, kid in zip(fg_k["__ckey__"], fg_k["KEGG_id"]):
    for pw in cpd_to_pathways.get(kid, set()):
        fg_t.setdefault(pw, set()).add(ck)
for ck, kid in zip(bg_k["__ckey__"], bg_k["KEGG_id"]):
    for pw in cpd_to_pathways.get(kid, set()):
        bg_t.setdefault(pw, set()).add(ck)
for t, mem in fg_t.items():
    bg_t.setdefault(t, set()).update(mem)
res = fisher_enrich(fg_t, bg_t, len(fg_uni), len(bg_uni), term_label=pathway_name, level="KEGG.Pathway")
res.to_csv(OUT / "UNION__kegg_pathway.tsv", sep="\t", index=False)
print(f"\n  UNION KEGG pathway: {len(res)} tested, top:")
print(res.head(15).to_string(index=False))
