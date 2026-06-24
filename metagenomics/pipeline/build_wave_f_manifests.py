#!/usr/bin/env python3
"""
Wave F manifest builder.

Joins the ENA filereport for the 3 Wave-F cohorts with curatedMetagenomicData
(cMD) per-study sample metadata to produce per-cohort manifests + metadata.

Inputs (already staged under metagenomics/raw_metagenomics/metadata/<COHORT>/):
  * ena_filereport_<PRJ>.tsv      ENA filereport (run-level)
  * cMD_<Study>.tsv               curatedMetagenomicData curated sample TSV

Outputs per cohort (under metagenomics/raw_metagenomics/metadata/<COHORT>/):
  * manifest.tsv     4 cols: sample_key TAB run_accession TAB fastq_ftp(;) TAB fastq_md5(;)
  * metadata.tsv     Sample (str), Study_Group, plus covariates (age, sex, country, subject_id, family)

Cohort-specific rules (from manuscript/04_draft_v6/COHORT_SELECTION_PHASE1.md):

HEQ_CD_2017 (PRJEB15371 / HeQ_2017):
  * Keep cMD disease==IBD&disease_details==CD as "CD" (49)
  * Keep cMD disease==healthy as "Control" (53)
  * Drop NA-labeled (20)
  * Baseline diagnosis-time only (cMD has one sample per subject, already baseline)
  * Target: 49 CD + 53 HC

IMSMS_MS_2022 (PRJEB32762 / iMSMS_2022):
  * Restrict country == "United Kingdom"
  * Restrict days_from_first_collection == "0.0" (baseline)
  * disease must be EXACTLY "MS" or EXACTLY "healthy" (drop comorbid asthma/eczema/depression/etc.)
  * Multi-run samples (ncbi_accession with ';') are EXCLUDED — process_study.sh expects one
    fastq pair per sample dir; merging is out of scope. Documented in WAVE_F_PLAN.md.
  * Preserve household pairing where possible (family column).
  * Target: ~100 MS + ~100 healthy after subset. We have 65 single-run MS + 81 single-run healthy
    after filtering, so the actual subset is the full 146 (all kept).

ZHUF_SCZ_2020 (PRJEB29127 / ZhuF_2020):
  * Keep all 171 (90 Schizophrenia + 81 Healthy)
  * No subsetting

Sample IDs are STRINGS throughout (per project memory).
"""
from __future__ import annotations
import csv
import sys
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path("/home/kardokhk/work/Omics/analysis/metagenomics")
META_DIR = ROOT / "raw_metagenomics" / "metadata"


def read_tsv(path: Path):
    with open(path, newline="") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        return list(rdr)


def paired_fields(r: dict):
    """Return (paired_ftps, paired_md5s, total_bytes) keeping only _1/_2 entries."""
    ftps = (r.get("fastq_ftp", "") or "").split(";")
    md5s = (r.get("fastq_md5", "") or "").split(";")
    bytes_ = (r.get("fastq_bytes", "") or "").split(";")
    keep_idx = [
        i for i, u in enumerate(ftps)
        if u.endswith("_1.fastq.gz") or u.endswith("_2.fastq.gz")
    ]
    pf = [ftps[i] for i in keep_idx]
    pm = [md5s[i] if i < len(md5s) else "" for i in keep_idx]
    pb = [int(bytes_[i]) if i < len(bytes_) and bytes_[i].isdigit() else 0
          for i in keep_idx]
    return pf, pm, sum(pb)


def keep_ena_row(r: dict, allow_other_strategy: bool = False) -> bool:
    if r.get("library_layout", "") != "PAIRED":
        return False
    if r.get("instrument_platform", "") != "ILLUMINA":
        return False
    ftps = [u for u in (r.get("fastq_ftp", "") or "").split(";") if u]
    paired_ftps = [u for u in ftps if u.endswith("_1.fastq.gz") or u.endswith("_2.fastq.gz")]
    if len(paired_ftps) < 2:
        return False
    strat = r.get("library_strategy", "")
    allowed = {"WGS", "METAGENOMIC"}
    if allow_other_strategy:
        allowed.add("OTHER")
    if strat not in allowed:
        return False
    return True


def write_manifest(rows, cohort_dir: Path):
    out = cohort_dir / "manifest.tsv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        for r in rows:
            w.writerow([
                str(r["sample_key"]),
                str(r["run_accession"]),
                ";".join(r["paired_ftps"]),
                ";".join(r["paired_md5s"]),
            ])
    return out


def write_metadata(rows, cohort_dir: Path):
    """metadata.tsv: Sample, Study_Group + covariates."""
    out = cohort_dir / "metadata.tsv"
    cols = ["Sample", "Study_Group", "subject_id", "age", "sex", "country",
            "family", "disease_details", "run_accession",
            "total_bytes_estimate", "original_label"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t",
                           lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({
                "Sample": str(r["sample_key"]),
                "Study_Group": r["Study_Group"],
                "subject_id": r.get("subject_id", ""),
                "age": r.get("age", ""),
                "sex": r.get("sex", ""),
                "country": r.get("country", ""),
                "family": r.get("family", ""),
                "disease_details": r.get("disease_details", ""),
                "run_accession": r["run_accession"],
                "total_bytes_estimate": r["total_bytes"],
                "original_label": r.get("original_label", ""),
            })
    return out


# ----------------------------------------------------------------- HEQ_CD_2017
def build_heq():
    cohort = "HEQ_CD_2017"
    cdir = META_DIR / cohort
    ena = [r for r in read_tsv(cdir / "ena_filereport_PRJEB15371.tsv") if keep_ena_row(r)]
    cmd = read_tsv(cdir / "cMD_HeQ_2017.tsv")

    # cMD has 1 run per sample in ncbi_accession
    by_run = {}
    for row in cmd:
        run = (row.get("ncbi_accession") or "").strip()
        if run:
            by_run[run] = row

    def label(row):
        d = (row.get("disease") or "").strip()
        dd = (row.get("disease_details") or "").strip()
        if d == "IBD" and dd == "CD":
            return "CD"
        if d == "healthy":
            return "Control"
        return None  # drop NA

    chosen = []
    for er in ena:
        run = er["run_accession"]
        sub = by_run.get(run)
        if not sub:
            continue
        lab = label(sub)
        if lab is None:
            continue
        pf, pm, tb = paired_fields(er)
        chosen.append({
            "sample_key": sub.get("sample_id") or run,
            "run_accession": run,
            "paired_ftps": pf,
            "paired_md5s": pm,
            "total_bytes": tb,
            "Study_Group": lab,
            "sex": sub.get("sex", ""),
            "age": sub.get("age", ""),
            "country": sub.get("country", ""),
            "subject_id": sub.get("subject_id", ""),
            "family": "",
            "disease_details": sub.get("disease_details", ""),
            "original_label": sub.get("disease", ""),
        })

    chosen.sort(key=lambda x: (x["Study_Group"], x["sample_key"]))
    write_manifest(chosen, cdir)
    write_metadata(chosen, cdir)
    counts = Counter(r["Study_Group"] for r in chosen)
    total_gb = sum(r["total_bytes"] for r in chosen) / (1024**3)
    return cohort, len(chosen), counts, total_gb


# --------------------------------------------------------------- IMSMS_MS_2022
def build_imsms():
    cohort = "IMSMS_MS_2022"
    cdir = META_DIR / cohort
    # iMSMS uses library_strategy=OTHER for some runs (per ENA filereport)
    ena = [r for r in read_tsv(cdir / "ena_filereport_PRJEB32762.tsv")
           if keep_ena_row(r, allow_other_strategy=True)]
    cmd = read_tsv(cdir / "cMD_iMSMS_2022.tsv")

    # Filter cMD: UK, baseline (days_from_first_collection==0.0), clean MS or healthy
    def keep_cmd(row):
        if (row.get("country") or "").strip() != "United Kingdom":
            return False
        if (row.get("days_from_first_collection") or "").strip() != "0.0":
            return False
        d = (row.get("disease") or "").strip()
        if d not in ("MS", "healthy"):
            return False
        # Reject multi-run samples (one fastq pair per sample dir required)
        runs = [r for r in (row.get("ncbi_accession") or "").split(";") if r.strip()]
        if len(runs) != 1:
            return False
        return True

    cmd_clean = [r for r in cmd if keep_cmd(r)]
    by_run = {(r.get("ncbi_accession") or "").strip(): r for r in cmd_clean}

    by_ena = {r["run_accession"]: r for r in ena}
    chosen = []
    for run, sub in by_run.items():
        er = by_ena.get(run)
        if not er:
            continue
        pf, pm, tb = paired_fields(er)
        lab = "MS" if (sub.get("disease") or "").strip() == "MS" else "Control"
        chosen.append({
            "sample_key": sub.get("sample_id") or run,
            "run_accession": run,
            "paired_ftps": pf,
            "paired_md5s": pm,
            "total_bytes": tb,
            "Study_Group": lab,
            "sex": sub.get("sex", ""),
            "age": sub.get("age", ""),
            "country": sub.get("country", ""),
            "subject_id": sub.get("subject_id", ""),
            "family": sub.get("family", ""),
            "disease_details": sub.get("disease_details", ""),
            "original_label": sub.get("disease", ""),
        })

    # Deterministic ordering: by Study_Group then family (preserve pairing visually) then sample_key
    chosen.sort(key=lambda x: (x["Study_Group"], x["family"] or "z_unpaired", x["sample_key"]))

    # Subset: cap at 100/100 if larger; we expect 65 MS + 81 Control (well under cap).
    # Use deterministic head-N to keep most paired families together.
    def cap_group(rows, label_, n_max=100):
        grp = [r for r in rows if r["Study_Group"] == label_]
        return grp[:n_max]

    ms_pick = cap_group(chosen, "MS", 100)
    ct_pick = cap_group(chosen, "Control", 100)
    chosen = ms_pick + ct_pick
    chosen.sort(key=lambda x: (x["Study_Group"], x["sample_key"]))

    write_manifest(chosen, cdir)
    write_metadata(chosen, cdir)
    counts = Counter(r["Study_Group"] for r in chosen)
    total_gb = sum(r["total_bytes"] for r in chosen) / (1024**3)
    return cohort, len(chosen), counts, total_gb


# --------------------------------------------------------------- ZHUF_SCZ_2020
def build_zhuf():
    cohort = "ZHUF_SCZ_2020"
    cdir = META_DIR / cohort
    ena = [r for r in read_tsv(cdir / "ena_filereport_PRJEB29127.tsv") if keep_ena_row(r)]
    cmd = read_tsv(cdir / "cMD_ZhuF_2020.tsv")

    # 1 run per sample
    by_run = {}
    for row in cmd:
        run = (row.get("ncbi_accession") or "").strip()
        if run:
            by_run[run] = row

    def label(row):
        d = (row.get("disease") or "").strip()
        if d == "Schizophrenia":
            return "SCZ"
        if d == "Healthy":
            return "Control"
        return None

    chosen = []
    for er in ena:
        run = er["run_accession"]
        sub = by_run.get(run)
        if not sub:
            continue
        lab = label(sub)
        if lab is None:
            continue
        pf, pm, tb = paired_fields(er)
        chosen.append({
            "sample_key": sub.get("sample_id") or run,
            "run_accession": run,
            "paired_ftps": pf,
            "paired_md5s": pm,
            "total_bytes": tb,
            "Study_Group": lab,
            "sex": sub.get("sex", ""),
            "age": sub.get("age", ""),
            "country": sub.get("country", ""),
            "subject_id": sub.get("subject_id", ""),
            "family": "",
            "disease_details": sub.get("disease_details", ""),
            "original_label": sub.get("disease", ""),
        })

    chosen.sort(key=lambda x: (x["Study_Group"], x["sample_key"]))
    write_manifest(chosen, cdir)
    write_metadata(chosen, cdir)
    counts = Counter(r["Study_Group"] for r in chosen)
    total_gb = sum(r["total_bytes"] for r in chosen) / (1024**3)
    return cohort, len(chosen), counts, total_gb


def main():
    results = [build_heq(), build_imsms(), build_zhuf()]
    for cohort, n, counts, gb in results:
        print(f"[{cohort}] n={n} groups={dict(counts)} est_GB={gb:.1f}")


if __name__ == "__main__":
    main()
