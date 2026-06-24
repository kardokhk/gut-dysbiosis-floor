#!/usr/bin/env python3
"""Stage 3b — per-cohort harmonised metabolite tables.

Outputs per cohort under metabolomics/harmonised/<STUDY>/:
  - metabolites_abundance.tsv   sample (rows) × compound (cols) with cohort-prefixed UID
  - metabolites_annotation.tsv  one row per compound, unified schema
  - metabolites_metadata.tsv    metadata.tsv copy + paired-microbiome flag

Joins HMDB taxonomy from metabolomics/harmonised/reference/hmdb_5.0_taxonomy.tsv
when present; if missing, leaves HMDB.* columns empty (re-runnable later).
"""
from __future__ import annotations

import csv
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from cohort_config import COHORTS, ORDER, REPO

OUT_BASE = f"{REPO}/metabolomics/harmonised"
HMDB_TAXO = f"{OUT_BASE}/reference/hmdb_5.0_taxonomy.tsv"

UNIFIED_ANNOT_COLUMNS = [
    "Compound.UID",
    "Cohort",
    "Original.Compound",
    "Compound.Name",
    "HMDB",
    "KEGG",
    "HMDB.Name",
    "HMDB.Super.Class",
    "HMDB.Class",
    "HMDB.Sub.Class",
    "HMDB.Direct.Parent",
    "HMDB.Kingdom",
    "HMDB.Endogenous",
    "HMDB.Microbial",
    "HMDB.Food",
    "HMDB.Drug",
    "HMDB.Source.Origins",
    "High.Confidence",
    "ID.Status",
    "Method",
    "Putative.Chemical.Class",
    "m.z",
    "Retention.Time",
    "Adduct",
]


COHORT_PREFIX = {
    "YACHIDA_CRC_2019": "YAC",
    "ERAWIJANTARI_GASTRIC_CANCER_2020": "ERW",
    "FRANZOSA_IBD_2019": "FRZ",
    "iHMP_IBDMDB_2019": "IHM",
    "MARS_IBS_2020": "MRS",
    "WANG_ESRD_2020": "WNG",
}


def load_hmdb_taxonomy():
    """Return dict HMDB_id -> {col: val}. Empty dict if file missing/empty."""
    if not os.path.exists(HMDB_TAXO):
        return {}
    out = {}
    with open(HMDB_TAXO, "r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        for row in rdr:
            hid = row.get("HMDB", "").strip()
            if hid:
                out[hid] = row
    return out


def normalize_hmdb_id(raw):
    """HMDB IDs in source maps may be 7-digit (HMDB00008) or 11-digit
    (HMDB0000008). Canonicalise to 11-digit (HMDB + 7 zero-padded numbers)."""
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s or s.upper() in {"NA", "NAN", "NONE", ""}:
        return ""
    if not s.upper().startswith("HMDB"):
        return s
    digits = "".join(ch for ch in s[4:] if ch.isdigit())
    if not digits:
        return s
    return "HMDB" + digits.zfill(7)


def normalize_kegg_id(raw):
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s or s.upper() in {"NA", "NAN", "NONE"}:
        return ""
    return s


def clean_str(raw):
    """Strip and treat 'NA' / 'NAN' / 'NONE' as empty."""
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s or s.upper() in {"NA", "NAN", "NONE", "N/A"}:
        return ""
    return s


def parse_bool(raw):
    if raw is None:
        return False
    s = str(raw).strip().upper()
    return s in {"TRUE", "T", "1", "YES", "Y"}


def derive_status(hmdb, kegg, high_conf):
    has_id = bool(hmdb or kegg)
    if not has_id:
        return "name_only"
    return "confident" if high_conf else "putative"


def cohort_prefix_uid(cohort, original):
    p = COHORT_PREFIX[cohort]
    safe = original.replace(" ", "_").replace("\t", "_")
    return f"{p}__{safe}"


def harmonise_annotation(cohort_name, map_path, hmdb_taxo):
    """Read mtb.map.tsv, return list of unified-schema dicts keyed by Original.Compound."""
    rows_out = []
    with open(map_path, "r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        cols = rdr.fieldnames or []
        for row in rdr:
            original = row["Compound"]
            hmdb_raw = row.get("HMDB", "")
            kegg_raw = row.get("KEGG", "")
            hmdb = normalize_hmdb_id(hmdb_raw)
            kegg = normalize_kegg_id(kegg_raw)
            high_conf = parse_bool(row.get("High.Confidence.Annotation", ""))

            taxo = hmdb_taxo.get(hmdb, {}) if hmdb else {}

            out = {col: "" for col in UNIFIED_ANNOT_COLUMNS}
            out["Compound.UID"] = cohort_prefix_uid(cohort_name, original)
            out["Cohort"] = cohort_name
            out["Original.Compound"] = original
            out["Compound.Name"] = clean_str(row.get("Compound.Name", ""))
            out["HMDB"] = hmdb
            out["KEGG"] = kegg
            out["HMDB.Name"] = clean_str(taxo.get("Name", ""))
            out["HMDB.Super.Class"] = clean_str(taxo.get("Super.Class", ""))
            out["HMDB.Class"] = clean_str(taxo.get("Class", ""))
            out["HMDB.Sub.Class"] = clean_str(taxo.get("Sub.Class", ""))
            out["HMDB.Direct.Parent"] = clean_str(taxo.get("Direct.Parent", ""))
            out["HMDB.Kingdom"] = clean_str(taxo.get("Kingdom", ""))
            out["HMDB.Endogenous"] = clean_str(taxo.get("Endogenous", ""))
            out["HMDB.Microbial"] = clean_str(taxo.get("Microbial", ""))
            out["HMDB.Food"] = clean_str(taxo.get("Food", ""))
            out["HMDB.Drug"] = clean_str(taxo.get("Drug", ""))
            out["HMDB.Source.Origins"] = clean_str(taxo.get("Source.Origins", ""))
            out["High.Confidence"] = "TRUE" if high_conf else "FALSE"
            out["ID.Status"] = derive_status(hmdb, kegg, high_conf)
            out["Method"] = clean_str(row.get("Method", ""))
            out["Putative.Chemical.Class"] = clean_str(row.get("Putative.Chemical.Class", ""))
            out["m.z"] = clean_str(row.get("m.z", ""))
            out["Retention.Time"] = clean_str(row.get("Retention.Time", ""))
            out["Adduct"] = clean_str(row.get("Adduct", ""))

            # Backfill HMDB.Name with Compound.Name when HMDB taxonomy missing
            if not out["HMDB.Name"] and out["Compound.Name"]:
                pass  # keep explicit separation
            rows_out.append((original, out))
    return rows_out


def harmonise_abundance(cohort_name, mtb_path, original_to_uid, out_path):
    """Read mtb.tsv (sample × compound), prefix compounds to UIDs, write back."""
    with open(mtb_path, "r", encoding="utf-8") as fh, \
         open(out_path, "w", newline="", encoding="utf-8") as out:
        rdr = csv.reader(fh, delimiter="\t")
        w = csv.writer(out, delimiter="\t")
        header = next(rdr)  # ['Sample', comp1, comp2, ...]
        new_header = [header[0]] + [
            original_to_uid.get(c, cohort_prefix_uid(cohort_name, c)) for c in header[1:]
        ]
        w.writerow(new_header)
        n_samples = 0
        for row in rdr:
            if not row:
                continue
            w.writerow(row)
            n_samples += 1
        return n_samples, len(header) - 1


def harmonise_metadata(cohort_name, metadata_path, alignment_path, out_path):
    """Copy metadata.tsv and append paired-microbiome flag."""
    align_status = {}
    align_run = {}
    with open(alignment_path, "r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        for r in rdr:
            ms = r["metabolome_sample"]
            align_status[ms] = r["match_status"]
            align_run[ms] = r["run_accession"]

    with open(metadata_path, "r", encoding="utf-8") as fh, \
         open(out_path, "w", newline="", encoding="utf-8") as out:
        rdr = csv.reader(fh, delimiter="\t")
        w = csv.writer(out, delimiter="\t")
        header = next(rdr)
        try:
            sample_idx = header.index("Sample")
        except ValueError:
            sample_idx = 0
        w.writerow(header + ["Run.Accession", "Paired.Microbiome", "Alignment.Status"])
        n = 0
        for row in rdr:
            if not row:
                continue
            sample = row[sample_idx]
            run = align_run.get(sample, "")
            status = align_status.get(sample, "metadata_only")
            paired = "TRUE" if status == "fully_matched" else "FALSE"
            w.writerow(row + [run, paired, status])
            n += 1
        return n


def harmonise_cohort(cohort, hmdb_taxo, summary):
    name = cohort.name
    out_dir = f"{OUT_BASE}/{name}"
    os.makedirs(out_dir, exist_ok=True)

    # 1. annotation
    annot_pairs = harmonise_annotation(name, cohort.map_path, hmdb_taxo)
    annot_out = f"{out_dir}/metabolites_annotation.tsv"
    with open(annot_out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=UNIFIED_ANNOT_COLUMNS)
        w.writeheader()
        for _, row in annot_pairs:
            w.writerow(row)

    original_to_uid = {orig: row["Compound.UID"] for orig, row in annot_pairs}

    # 2. abundance
    abund_out = f"{out_dir}/metabolites_abundance.tsv"
    n_samp, n_feat = harmonise_abundance(name, cohort.mtb_path, original_to_uid, abund_out)

    # 3. metadata + paired flag
    align = f"{out_dir}/sample_alignment.tsv"
    meta_out = f"{out_dir}/metabolites_metadata.tsv"
    n_meta = harmonise_metadata(name, cohort.metadata_path, align, meta_out)

    # 4. cohort summary stats
    confident = sum(1 for _, r in annot_pairs if r["ID.Status"] == "confident")
    putative = sum(1 for _, r in annot_pairs if r["ID.Status"] == "putative")
    name_only = sum(1 for _, r in annot_pairs if r["ID.Status"] == "name_only")
    with_hmdb = sum(1 for _, r in annot_pairs if r["HMDB"])
    with_kegg = sum(1 for _, r in annot_pairs if r["KEGG"])
    with_super = sum(1 for _, r in annot_pairs if r["HMDB.Super.Class"])
    with_class = sum(1 for _, r in annot_pairs if r["HMDB.Class"])
    with_sub = sum(1 for _, r in annot_pairs if r["HMDB.Sub.Class"])

    summary.append({
        "cohort": name,
        "samples_metabolome": n_samp,
        "samples_metadata_rows": n_meta,
        "compounds_total": n_feat,
        "compounds_confident": confident,
        "compounds_putative": putative,
        "compounds_name_only": name_only,
        "with_hmdb_id": with_hmdb,
        "with_kegg_id": with_kegg,
        "with_super_class": with_super,
        "with_class": with_class,
        "with_sub_class": with_sub,
    })
    print(
        f"[{name}] samples={n_samp} compounds={n_feat} "
        f"confident={confident} putative={putative} name_only={name_only} "
        f"hmdb={with_hmdb} kegg={with_kegg} superclass={with_super}",
        flush=True,
    )


def main():
    print("Stage 3b — per-cohort harmonisation", flush=True)
    hmdb_taxo = load_hmdb_taxonomy()
    print(f"HMDB taxonomy entries loaded: {len(hmdb_taxo)}", flush=True)

    summary = []
    for cname in ORDER:
        harmonise_cohort(COHORTS[cname], hmdb_taxo, summary)

    sum_path = f"{OUT_BASE}/harmonisation_summary.tsv"
    cols = list(summary[0].keys())
    with open(sum_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=cols)
        w.writeheader()
        for r in summary:
            w.writerow(r)
    print(f"Roll-up: {sum_path}", flush=True)


if __name__ == "__main__":
    main()
