#!/usr/bin/env python3
"""Stage 3a — sample alignment audit.

For each cohort, write metabolomics/harmonised/<STUDY>/sample_alignment.tsv
with: metabolome_sample | metadata_match | manifest_key | run_accession |
metaphlan_id | bracken_present | study_group.
"""
from __future__ import annotations

import os
import sys
import csv

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from cohort_config import COHORTS, ORDER, REPO

OUT_BASE = f"{REPO}/metabolomics/harmonised"


def read_tsv(path):
    with open(path, "r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        return list(rdr), rdr.fieldnames


def read_mtb_sample_ids(path):
    with open(path, "r", encoding="utf-8") as fh:
        next(fh)  # skip header (Sample\t<comp1>\t<comp2>...)
        ids = [line.split("\t", 1)[0].strip() for line in fh if line.strip()]
    return ids


def read_mpa4_columns(path):
    with open(path, "r", encoding="utf-8") as fh:
        # row1 is "#mpa_vJan25..." — skip; row2 is "clade_name\tSAMPLE.mpa4..."
        next(fh)
        header = next(fh).rstrip("\n").split("\t")
    return header[1:]


def read_bracken_samples(bracken_dir):
    """Return set of run_accession that have a Bracken species output."""
    if not os.path.isdir(bracken_dir):
        return set()
    out = set()
    for f in os.listdir(bracken_dir):
        if f.endswith(".bracken.species.tsv"):
            out.add(f.replace(".bracken.species.tsv", ""))
    return out


def audit_cohort(c):
    out_dir = f"{OUT_BASE}/{c.name}"
    os.makedirs(out_dir, exist_ok=True)

    md_rows, _ = read_tsv(c.metadata_path)
    mtb_ids = read_mtb_sample_ids(c.mtb_path)
    mpa_cols = [col[:-len(".mpa4")] if col.endswith(".mpa4") else col
                for col in read_mpa4_columns(c.mpa4_path)]
    bracken_set = read_bracken_samples(c.bracken_dir)

    # Build manifest key -> run_accession from download_manifest
    key_to_run = {}
    if os.path.exists(c.download_manifest_path):
        with open(c.download_manifest_path, "r", encoding="utf-8") as fh:
            rdr = csv.DictReader(fh, delimiter="\t")
            for row in rdr:
                k = row["sample_key"].strip()
                r = row["run_accession"].strip()
                # If multiple runs per sample, keep the first; record others in alt
                key_to_run.setdefault(k, r)

    # Build metadata_sample -> manifest_key via cohort rule, and
    # metadata_sample -> metadata_row for retrieval.
    md_by_sample = {row["Sample"].strip(): row for row in md_rows}
    md_sample_to_key = {}
    for s, row in md_by_sample.items():
        try:
            k = c.metadata_to_manifest_key(row)
        except Exception:
            k = ""
        md_sample_to_key[s] = k

    # Build mtb_id -> metadata.Sample
    mtb_to_md_sample = {m: c.mtb_id_to_metadata_key(m) for m in mtb_ids}

    # Compose alignment rows
    out_path = f"{out_dir}/sample_alignment.tsv"
    counts = dict(metabolome=0, metadata_matched=0, has_run=0,
                  in_mpa4=0, in_bracken=0, full=0)

    mpa_set = set(mpa_cols)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow([
            "metabolome_sample", "metadata_sample", "manifest_key",
            "run_accession", "metaphlan_id", "in_metaphlan4",
            "in_bracken", "study_group", "subject", "match_status",
        ])
        for mtb_id in mtb_ids:
            counts["metabolome"] += 1
            md_sample = mtb_to_md_sample.get(mtb_id, "")
            md_row = md_by_sample.get(md_sample, {})
            if md_row:
                counts["metadata_matched"] += 1
            mkey = md_sample_to_key.get(md_sample, "")
            run_acc = key_to_run.get(mkey, "")
            if run_acc:
                counts["has_run"] += 1
            in_mpa = run_acc in mpa_set
            if in_mpa:
                counts["in_mpa4"] += 1
            in_bra = run_acc in bracken_set
            if in_bra:
                counts["in_bracken"] += 1

            if md_row and run_acc and in_mpa:
                status = "fully_matched"
                counts["full"] += 1
            elif md_row and run_acc:
                status = "metadata+run_no_mpa"
            elif md_row:
                status = "metabolome+metadata_only"
            else:
                status = "metabolome_orphan"

            w.writerow([
                mtb_id, md_sample, mkey, run_acc,
                run_acc if in_mpa else "",
                "TRUE" if in_mpa else "FALSE",
                "TRUE" if in_bra else "FALSE",
                md_row.get("Study.Group", ""),
                md_row.get("Subject", ""),
                status,
            ])

    return out_path, counts


def main():
    print("Stage 3a — sample alignment audit", flush=True)
    summary_rows = []
    for cname in ORDER:
        c = COHORTS[cname]
        out_path, counts = audit_cohort(c)
        print(f"[{cname}] {counts}  → {out_path}", flush=True)
        summary_rows.append({"cohort": cname, **counts})

    # Write a roll-up
    sum_path = f"{OUT_BASE}/sample_alignment_summary.tsv"
    with open(sum_path, "w", newline="", encoding="utf-8") as fh:
        cols = ["cohort", "metabolome", "metadata_matched", "has_run",
                "in_mpa4", "in_bracken", "full"]
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=cols)
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)
    print(f"Roll-up: {sum_path}", flush=True)


if __name__ == "__main__":
    main()
