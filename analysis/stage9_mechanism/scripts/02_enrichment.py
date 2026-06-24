#!/usr/bin/env python3
"""Stage 9 — Fisher exact enrichment for HMDB taxonomy + KEGG pathways.

For each disease:
  - HMDB super-class / class / sub-class enrichment:
      universe = bg metabolites with HMDB
      hits     = fg metabolites with HMDB in given term
  - KEGG pathway enrichment:
      universe = bg metabolites with KEGG
      hits     = fg metabolites with KEGG in given pathway

Reports per term: a (fg in term), b (fg not in term), c (bg-only in term),
d (bg-only not in term), OR, p (Fisher), BH-FDR within set-type.

A metabolite is dedup'd to its Canonical.Key for counting (per-disease, across
cohorts) so we don't double count the same compound measured in two cohorts.

Outputs per disease (also `cross_disease_summary.tsv`):
  analysis/stage9_mechanism/enrichment/<DISEASE>__hmdb_<level>.tsv
  analysis/stage9_mechanism/enrichment/<DISEASE>__kegg_pathway.tsv
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

ROOT = Path("/home/kardokhk/work/Omics/analysis")
STAGE9 = ROOT / "analysis" / "stage9_mechanism"
FG_DIR = STAGE9 / "foreground"
OUT_DIR = STAGE9 / "enrichment"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KEGG_LIST = ROOT / "metabolomics" / "harmonised" / "reference" / "kegg" / "kegg_pathway_list.tsv"
KEGG_LINK = ROOT / "metabolomics" / "harmonised" / "reference" / "kegg" / "kegg_pathway_cpd.tsv"

DISEASES = ["CRC", "IBD-CD", "IBD-UC", "ESRD", "IBS"]
HMDB_LEVELS = ["HMDB.Super.Class", "HMDB.Class", "HMDB.Sub.Class"]
MIN_TERM_SIZE = 3        # term needs ≥3 bg members
MIN_FG_HITS = 2          # term needs ≥2 fg hits


def load_kegg() -> tuple[dict[str, str], dict[str, set[str]]]:
    """Return (pathway_id→name, cpd→set(pathway_ids))."""
    plist = pd.read_csv(KEGG_LIST, sep="\t", header=None, names=["pathway", "name"])
    pathway_name = dict(zip(plist["pathway"], plist["name"]))
    link = pd.read_csv(KEGG_LINK, sep="\t", header=None, names=["pathway", "cpd"])
    link["pathway"] = link["pathway"].str.replace("path:", "", regex=False)
    link["cpd"] = link["cpd"].str.replace("cpd:", "", regex=False)
    cpd_to_pathways: dict[str, set[str]] = {}
    for cpd, pw in zip(link["cpd"], link["pathway"]):
        # Exclude umbrella maps that swallow everything (Metabolic pathways, etc.) — they don't aid interpretation
        if pw in {"map01100", "map01110", "map01120"}:
            continue
        cpd_to_pathways.setdefault(cpd, set()).add(pw)
    return pathway_name, cpd_to_pathways


def fisher_enrich(fg_terms: dict[str, set[str]], bg_terms: dict[str, set[str]],
                  fg_universe: set[str], bg_universe: set[str],
                  term_size_lookup: dict[str, int] | None = None,
                  term_label: dict[str, str] | None = None,
                  level_name: str = "") -> pd.DataFrame:
    """Two-sided Fisher per term; BH-FDR within this call."""
    n_fg = len(fg_universe)
    n_bg = len(bg_universe)
    rows = []
    all_terms = set(bg_terms.keys()) | set(fg_terms.keys())
    for term in sorted(all_terms):
        bg_hits = bg_terms.get(term, set()) & bg_universe
        fg_hits = fg_terms.get(term, set()) & fg_universe
        a = len(fg_hits)
        b = n_fg - a
        c = len(bg_hits) - a
        d = n_bg - n_fg - c
        if a < MIN_FG_HITS or len(bg_hits) < MIN_TERM_SIZE or c < 0 or d < 0:
            continue
        odds, p = fisher_exact([[a, b], [c, d]], alternative="greater")
        rows.append({
            "level": level_name,
            "term": term,
            "term_label": (term_label.get(term) if term_label else term),
            "fg_hits": a,
            "fg_total": n_fg,
            "bg_hits_total": len(bg_hits),
            "bg_total": n_bg,
            "odds_ratio": odds,
            "p_value": p,
            "fg_members": ";".join(sorted(fg_hits)),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("p_value")
        df["fdr_bh"] = multipletests(df["p_value"], method="fdr_bh")[1]
    return df


def dedup_by_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse multiple cohort UIDs that map to the same Canonical.Key into one row.
    If Canonical.Key missing (rare), keep the row keyed by cohort:uid as its own pseudo-key."""
    df = df.copy()
    pseudo = df["cohort"].astype(str) + ":" + df["uid"].astype(str)
    df["__ckey__"] = df["Canonical.Key"].fillna(pseudo)
    # First non-null annotation wins
    df = df.sort_values("HMDB", na_position="last").drop_duplicates("__ckey__", keep="first")
    return df


def main():
    print("Loading KEGG references", flush=True)
    pathway_name, cpd_to_pathways = load_kegg()
    pathway_size = {}
    for cpd, pws in cpd_to_pathways.items():
        for pw in pws:
            pathway_size[pw] = pathway_size.get(pw, 0) + 1

    cross_rows = []
    for disease in DISEASES:
        fg_p = FG_DIR / f"foreground_{disease}.tsv"
        bg_p = FG_DIR / f"background_{disease}.tsv"
        if not fg_p.exists() or not bg_p.exists():
            print(f"  skip {disease}: missing files", flush=True)
            continue
        fg = dedup_by_canonical(pd.read_csv(fg_p, sep="\t", dtype=str))
        bg = dedup_by_canonical(pd.read_csv(bg_p, sep="\t", dtype=str))
        print(f"\n=== {disease}  fg={len(fg)} canonical, bg={len(bg)} canonical ===", flush=True)

        # ---- HMDB taxonomy enrichment (per level) ----
        for level in HMDB_LEVELS:
            fg_h = fg.dropna(subset=["HMDB", level]).copy()
            bg_h = bg.dropna(subset=["HMDB", level]).copy()
            fg_uni = set(fg_h["__ckey__"])
            bg_uni = set(bg_h["__ckey__"]) | fg_uni  # bg should include fg
            fg_terms: dict[str, set[str]] = {}
            bg_terms: dict[str, set[str]] = {}
            for ckey, term in zip(fg_h["__ckey__"], fg_h[level]):
                fg_terms.setdefault(term, set()).add(ckey)
            for ckey, term in zip(bg_h["__ckey__"], bg_h[level]):
                bg_terms.setdefault(term, set()).add(ckey)
            # Make sure bg_terms contain fg too
            for term, members in fg_terms.items():
                bg_terms.setdefault(term, set()).update(members)
            res = fisher_enrich(fg_terms, bg_terms, fg_uni, bg_uni, level_name=level)
            out = OUT_DIR / f"{disease}__{level.replace('.', '_')}.tsv"
            res.to_csv(out, sep="\t", index=False)
            sig = (res["fdr_bh"] <= 0.1).sum() if "fdr_bh" in res.columns else 0
            print(f"  {level}: {len(res)} tested, {sig} at FDR≤0.10  →  {out.name}", flush=True)
            for _, r in res.head(5).iterrows():
                print(f"    {r['term']!s:60s}  fg={r['fg_hits']}/{r['fg_total']}  bg={r['bg_hits_total']}/{r['bg_total']}  OR={r['odds_ratio']:.2f}  p={r['p_value']:.2e}  FDR={r.get('fdr_bh', float('nan')):.2e}", flush=True)
            for _, r in res[res["fdr_bh"] <= 0.1].iterrows():
                cross_rows.append({"disease": disease, "kind": level, "term": r["term"],
                                   "fg_hits": r["fg_hits"], "OR": r["odds_ratio"],
                                   "p": r["p_value"], "fdr": r["fdr_bh"]})

        # ---- KEGG pathway enrichment ----
        fg_k = fg.dropna(subset=["KEGG"]).copy()
        bg_k = bg.dropna(subset=["KEGG"]).copy()
        # Strip e.g. "C00163" — sometimes ";"-joined for multi-mapping rows
        def first_kegg(x: str) -> str | None:
            if not isinstance(x, str):
                return None
            tok = x.split(";")[0].strip()
            return tok if tok.startswith("C") and len(tok) >= 5 else None
        fg_k["KEGG_id"] = fg_k["KEGG"].map(first_kegg)
        bg_k["KEGG_id"] = bg_k["KEGG"].map(first_kegg)
        fg_k = fg_k.dropna(subset=["KEGG_id"])
        bg_k = bg_k.dropna(subset=["KEGG_id"])
        fg_uni = set(fg_k["__ckey__"])
        bg_uni = set(bg_k["__ckey__"]) | fg_uni
        fg_terms = {}
        bg_terms = {}
        for ckey, kid in zip(fg_k["__ckey__"], fg_k["KEGG_id"]):
            for pw in cpd_to_pathways.get(kid, set()):
                fg_terms.setdefault(pw, set()).add(ckey)
        for ckey, kid in zip(bg_k["__ckey__"], bg_k["KEGG_id"]):
            for pw in cpd_to_pathways.get(kid, set()):
                bg_terms.setdefault(pw, set()).add(ckey)
        for term, members in fg_terms.items():
            bg_terms.setdefault(term, set()).update(members)
        res = fisher_enrich(fg_terms, bg_terms, fg_uni, bg_uni,
                            term_label=pathway_name, level_name="KEGG.Pathway")
        out = OUT_DIR / f"{disease}__kegg_pathway.tsv"
        res.to_csv(out, sep="\t", index=False)
        sig = (res["fdr_bh"] <= 0.1).sum() if "fdr_bh" in res.columns else 0
        print(f"  KEGG pathway: {len(res)} tested, {sig} at FDR≤0.10  →  {out.name}", flush=True)
        for _, r in res.head(8).iterrows():
            print(f"    {r['term']}  {r['term_label']!s:55s}  fg={r['fg_hits']}/{r['fg_total']}  bg={r['bg_hits_total']}/{r['bg_total']}  OR={r['odds_ratio']:.2f}  p={r['p_value']:.2e}  FDR={r.get('fdr_bh', float('nan')):.2e}", flush=True)
        for _, r in res[res["fdr_bh"] <= 0.1].iterrows():
            cross_rows.append({"disease": disease, "kind": "KEGG.Pathway",
                               "term": f"{r['term']}: {r['term_label']}",
                               "fg_hits": r["fg_hits"], "OR": r["odds_ratio"],
                               "p": r["p_value"], "fdr": r["fdr_bh"]})

    if cross_rows:
        cross = pd.DataFrame(cross_rows)
        # Core enriched table: terms hit by ≥2 diseases
        term_disease = cross.groupby(["kind", "term"])["disease"].agg(["nunique", lambda s: ";".join(sorted(set(s)))])
        term_disease.columns = ["n_diseases", "diseases"]
        term_disease = term_disease.reset_index().sort_values(["kind", "n_diseases", "term"], ascending=[True, False, True])
        term_disease.to_csv(OUT_DIR / "cross_disease_term_counts.tsv", sep="\t", index=False)
        cross.to_csv(OUT_DIR / "all_significant_terms_long.tsv", sep="\t", index=False)
        core = term_disease[term_disease["n_diseases"] >= 2]
        core.to_csv(OUT_DIR / "core_enriched_terms.tsv", sep="\t", index=False)
        print(f"\nCross-disease summary: {len(cross)} sig term-disease pairs, {len(core)} terms shared ≥2 diseases", flush=True)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
