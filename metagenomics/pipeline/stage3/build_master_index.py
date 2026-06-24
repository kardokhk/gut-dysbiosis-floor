#!/usr/bin/env python3
"""Stage 3c — cross-cohort master compound index.

Reads per-cohort metabolites_annotation.tsv, groups by canonical HMDB ID
(falling back to KEGG ID when HMDB missing, then to a name-only key),
emits master_compound_index.tsv + master_class_counts.tsv under
metabolomics/harmonised/master/.
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from cohort_config import ORDER, REPO

OUT_BASE = f"{REPO}/metabolomics/harmonised"


def normalize_name(s):
    return (s or "").strip().lower()


def read_cohort_annot(cohort):
    p = f"{OUT_BASE}/{cohort}/metabolites_annotation.tsv"
    out = []
    with open(p, "r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        for row in rdr:
            out.append(row)
    return out


def canonical_key(row):
    if row["HMDB"]:
        return ("HMDB", row["HMDB"])
    if row["KEGG"]:
        return ("KEGG", row["KEGG"])
    # Name-only key: cohort-prefixed Original.Compound to keep untargeted
    # cluster features distinct across cohorts (and unique within cohort).
    return ("NAME", f"{row['Cohort']}::{row['Original.Compound']}")


def coalesce(vals):
    for v in vals:
        if v not in ("", None):
            return v
    return ""


def main():
    print("Stage 3c — cross-cohort master index", flush=True)
    out_dir = f"{OUT_BASE}/master"
    os.makedirs(out_dir, exist_ok=True)

    # group by canonical key
    groups = defaultdict(list)  # key -> [(cohort, row)]
    for cohort in ORDER:
        for row in read_cohort_annot(cohort):
            k = canonical_key(row)
            groups[k].append((cohort, row))

    cohort_cols = ORDER
    out_path = f"{out_dir}/master_compound_index.tsv"
    cols = (
        ["Canonical.Key.Type", "Canonical.Key", "HMDB", "KEGG",
         "Canonical.Name", "HMDB.Super.Class", "HMDB.Class", "HMDB.Sub.Class",
         "HMDB.Direct.Parent", "HMDB.Kingdom",
         "HMDB.Endogenous", "HMDB.Microbial", "HMDB.Food", "HMDB.Drug",
         "n_cohorts"]
        + cohort_cols
        + ["n_confident_annot", "n_putative_annot", "n_name_only",
           "Cohort.Compound.UIDs"]
    )

    rows_out = []
    for (ktype, kval), entries in groups.items():
        cohorts_present = sorted({c for c, _ in entries})
        rows = [r for _, r in entries]
        out_row = {c: "TRUE" if c in cohorts_present else "FALSE" for c in cohort_cols}
        out_row["Canonical.Key.Type"] = ktype
        out_row["Canonical.Key"] = kval
        out_row["HMDB"] = coalesce(r["HMDB"] for r in rows)
        out_row["KEGG"] = coalesce(r["KEGG"] for r in rows)
        out_row["Canonical.Name"] = coalesce(
            (r["HMDB.Name"] or r["Compound.Name"] or r["Original.Compound"])
            for r in rows
        )
        out_row["HMDB.Super.Class"] = coalesce(r["HMDB.Super.Class"] for r in rows)
        out_row["HMDB.Class"] = coalesce(r["HMDB.Class"] for r in rows)
        out_row["HMDB.Sub.Class"] = coalesce(r["HMDB.Sub.Class"] for r in rows)
        out_row["HMDB.Direct.Parent"] = coalesce(r["HMDB.Direct.Parent"] for r in rows)
        out_row["HMDB.Kingdom"] = coalesce(r["HMDB.Kingdom"] for r in rows)
        out_row["HMDB.Endogenous"] = coalesce(r["HMDB.Endogenous"] for r in rows)
        out_row["HMDB.Microbial"] = coalesce(r["HMDB.Microbial"] for r in rows)
        out_row["HMDB.Food"] = coalesce(r["HMDB.Food"] for r in rows)
        out_row["HMDB.Drug"] = coalesce(r["HMDB.Drug"] for r in rows)
        out_row["n_cohorts"] = len(cohorts_present)
        out_row["n_confident_annot"] = sum(1 for r in rows if r["ID.Status"] == "confident")
        out_row["n_putative_annot"] = sum(1 for r in rows if r["ID.Status"] == "putative")
        out_row["n_name_only"] = sum(1 for r in rows if r["ID.Status"] == "name_only")
        out_row["Cohort.Compound.UIDs"] = ";".join(
            f"{c}:{r['Compound.UID']}" for c, r in entries
        )
        rows_out.append(out_row)

    # sort: HMDB first by n_cohorts desc, then KEGG, then NAME
    type_rank = {"HMDB": 0, "KEGG": 1, "NAME": 2}
    rows_out.sort(key=lambda r: (
        type_rank[r["Canonical.Key.Type"]],
        -r["n_cohorts"],
        r["Canonical.Key"],
    ))

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=cols)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    print(f"  master_compound_index.tsv rows={len(rows_out)} → {out_path}", flush=True)

    # Class counts (using HMDB.Super.Class only; key types: HMDB only)
    class_counts = defaultdict(lambda: {c: 0 for c in cohort_cols})
    class_super = {}
    for r in rows_out:
        super_class = r["HMDB.Super.Class"] or "(unclassified)"
        klass = r["HMDB.Class"] or "(unclassified)"
        ck = (super_class, klass)
        class_super[ck] = (super_class, klass)
        for c in cohort_cols:
            if r[c] == "TRUE":
                class_counts[ck][c] += 1

    cc_path = f"{out_dir}/master_class_counts.tsv"
    with open(cc_path, "w", newline="", encoding="utf-8") as fh:
        cols2 = ["HMDB.Super.Class", "HMDB.Class"] + cohort_cols + ["total"]
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=cols2)
        w.writeheader()
        for ck, counts in sorted(
            class_counts.items(),
            key=lambda kv: (-sum(kv[1].values()), kv[0]),
        ):
            r = {"HMDB.Super.Class": ck[0], "HMDB.Class": ck[1]}
            r.update(counts)
            r["total"] = sum(counts.values())
            w.writerow(r)
    print(f"  master_class_counts.tsv → {cc_path}", flush=True)

    # Summary
    n_hmdb = sum(1 for r in rows_out if r["Canonical.Key.Type"] == "HMDB")
    n_kegg = sum(1 for r in rows_out if r["Canonical.Key.Type"] == "KEGG")
    n_name = sum(1 for r in rows_out if r["Canonical.Key.Type"] == "NAME")
    multi = sum(1 for r in rows_out if r["n_cohorts"] >= 2)
    in_all = sum(1 for r in rows_out if r["n_cohorts"] == 6)
    print(
        f"  Unique compounds: HMDB={n_hmdb}, KEGG-only={n_kegg}, name-only={n_name}; "
        f"present in ≥2 cohorts: {multi}; present in all 6: {in_all}",
        flush=True,
    )


if __name__ == "__main__":
    main()
