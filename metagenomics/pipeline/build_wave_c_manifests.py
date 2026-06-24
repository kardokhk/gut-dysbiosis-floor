#!/usr/bin/env python3
"""
Wave C manifest builder.

Joins the ENA filereport (PRJEB6070 / PRJNA834801 / PRJEB1786) with the
curatedMetagenomicData (cMD) per-study sample metadata to assign a clean
Study.Group label to every kept run.

Outputs per cohort (under metagenomics/raw_metagenomics/metadata/<COHORT>/):
  * manifest.tsv               canonical 4-col download manifest:
                               sample_key<TAB>run_accession<TAB>fastq_ftp(;)<TAB>fastq_md5(;)
  * <COHORT>_metadata.tsv      sample_id, run_accession, Study.Group,
                               n_paired_files, total_bytes_estimate,
                               sex, age, subject_id, original_label
  * wallen_subsample_log.tsv   (Wallen only) chosen 80/80 with stratification info

Rules:
  * keep library_layout==PAIRED, library_strategy==WGS or METAGENOMIC, platform==ILLUMINA
  * ZELLER:   keep CRC + Healthy controls only (drop adenoma).
              If a subject has >1 run, take the one with the largest total_bytes
              (so we end up with 53 CRC + 61 Ctrl unique subjects = 114 keys).
  * WALLEN:   PD vs Healthy. Drop intestinal-disease comorbidities (we want clean PD).
              Subsample 80 PD + 80 Ctrl, sex-stratified, seed=42.
              Sample key = ENA sample_alias (e.g. DC001), run = run_accession.
              Wallen uses 1 run per sample.
  * KARLSSON: T2D + Healthy. Drop IGT. 53+43 = 96.
"""
from __future__ import annotations
import csv
import os
import random
import sys
from pathlib import Path
from collections import defaultdict, Counter

ROOT = Path("/home/kardokhk/work/Omics/analysis/metagenomics")
META_DIR = ROOT / "raw_metagenomics" / "metadata"
SEED = 42


def read_tsv(path: Path):
    with open(path, newline="") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        return list(rdr)


def keep_ena_row(r: dict) -> bool:
    """Apply universal ENA filters: paired Illumina shotgun."""
    if r.get("library_layout", "") != "PAIRED":
        return False
    strat = r.get("library_strategy", "")
    if strat not in {"WGS", "METAGENOMIC", "OTHER"}:
        return False
    if r.get("instrument_platform", "") != "ILLUMINA":
        return False
    # Need both R1 and R2 in the fastq_ftp list (exclude rows where fastq_ftp
    # is single-file or empty)
    ftps = [u for u in r.get("fastq_ftp", "").split(";") if u]
    paired_ftps = [u for u in ftps if u.endswith("_1.fastq.gz") or u.endswith("_2.fastq.gz")]
    if len(paired_ftps) < 2:
        return False
    return True


def paired_fields(r: dict):
    """Return (paired_ftps, paired_md5s, total_bytes) keeping only _1/_2 entries."""
    ftps = r["fastq_ftp"].split(";")
    md5s = r.get("fastq_md5", "").split(";")
    bytes_ = r.get("fastq_bytes", "").split(";")
    keep_idx = [i for i, u in enumerate(ftps)
                if u.endswith("_1.fastq.gz") or u.endswith("_2.fastq.gz")]
    pf = [ftps[i] for i in keep_idx]
    pm = [md5s[i] if i < len(md5s) else "" for i in keep_idx]
    pb = [int(bytes_[i]) if i < len(bytes_) and bytes_[i].isdigit() else 0
          for i in keep_idx]
    return pf, pm, sum(pb)


def write_manifest(rows, cohort_dir: Path):
    out = cohort_dir / "manifest.tsv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        for r in rows:
            w.writerow([r["sample_key"], r["run_accession"],
                        ";".join(r["paired_ftps"]),
                        ";".join(r["paired_md5s"])])
    return out


def write_metadata(rows, cohort_dir: Path, cohort: str):
    out = cohort_dir / f"{cohort}_metadata.tsv"
    cols = ["sample_id", "run_accession", "Study.Group",
            "n_paired_files", "total_bytes_estimate",
            "sex", "age", "subject_id", "original_label"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t",
                           lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({
                "sample_id": r["sample_key"],
                "run_accession": r["run_accession"],
                "Study.Group": r["Study.Group"],
                "n_paired_files": len(r["paired_ftps"]),
                "total_bytes_estimate": r["total_bytes"],
                "sex": r.get("sex", ""),
                "age": r.get("age", ""),
                "subject_id": r.get("subject_id", ""),
                "original_label": r.get("original_label", ""),
            })
    return out


# ----------------------------------------------------------------------- ZELLER
def build_zeller():
    cohort = "ZELLER_CRC_2014"
    cdir = META_DIR / cohort
    ena = [r for r in read_tsv(cdir / "ena_filereport_PRJEB6070.tsv") if keep_ena_row(r)]
    cmd = read_tsv(cdir / "cMD_ZellerG_2014.tsv")

    # Build run_acc -> subject record map from cMD (ncbi_accession is ;-sep)
    run_to_sub = {}
    for row in cmd:
        for run in row["ncbi_accession"].split(";"):
            run_to_sub[run.strip()] = row

    # disease label normalisation
    def label(orig: str) -> str | None:
        if "Healthy" in orig:
            return "Control"
        if "Colorectal Carcinoma" in orig or "Carcinoma" in orig and "Adenoma" not in orig:
            return "CRC"
        return None  # drop adenoma

    # Per-subject pick best run (largest total bytes among paired Illumina WGS)
    by_subject = defaultdict(list)
    for er in ena:
        run = er["run_accession"]
        sub = run_to_sub.get(run)
        if not sub:
            continue
        lab = label(sub["disease"])
        if lab is None:
            continue
        pf, pm, tb = paired_fields(er)
        by_subject[sub["subject_id"]].append({
            "sample_key": sub["subject_id"],
            "run_accession": run,
            "paired_ftps": pf,
            "paired_md5s": pm,
            "total_bytes": tb,
            "Study.Group": lab,
            "sex": sub.get("sex", ""),
            "age": sub.get("age", ""),
            "subject_id": sub["subject_id"],
            "original_label": sub["disease"],
        })

    chosen = []
    for sub_id, lst in by_subject.items():
        # pick the run with the largest total_bytes (deepest sequencing)
        lst.sort(key=lambda x: -x["total_bytes"])
        chosen.append(lst[0])

    chosen.sort(key=lambda x: (x["Study.Group"], x["sample_key"]))
    write_manifest(chosen, cdir)
    write_metadata(chosen, cdir, cohort)
    counts = Counter(r["Study.Group"] for r in chosen)
    total_gb = sum(r["total_bytes"] for r in chosen) / (1024**3)
    return cohort, len(chosen), counts, total_gb


# ----------------------------------------------------------------------- WALLEN
def build_wallen():
    cohort = "WALLEN_PD_2022"
    cdir = META_DIR / cohort
    ena = [r for r in read_tsv(cdir / "ena_filereport_PRJNA834801.tsv") if keep_ena_row(r)]
    cmd = read_tsv(cdir / "cMD_WallenZD_2022.tsv")

    # cMD sample_id <-> ENA sample_alias
    by_alias = {row["sample_id"]: row for row in cmd}

    # Clean labels: drop intestinal comorbidities
    def label(orig: str) -> str | None:
        if "intestinal disease" in orig:
            return None  # exclude any comorbid IBS/IBD/Colitis
        if orig.strip() == "Parkinson disease":
            return "PD"
        if orig.strip() == "healthy":
            return "Control"
        return None

    pool = []  # candidate runs
    seen_alias = set()
    for er in ena:
        alias = er.get("sample_alias", "")
        if not alias or alias in seen_alias:
            continue
        sub = by_alias.get(alias)
        if not sub:
            continue
        lab = label(sub["disease"])
        if lab is None:
            continue
        seen_alias.add(alias)
        pf, pm, tb = paired_fields(er)
        pool.append({
            "sample_key": alias,
            "run_accession": er["run_accession"],
            "paired_ftps": pf,
            "paired_md5s": pm,
            "total_bytes": tb,
            "Study.Group": lab,
            "sex": sub.get("sex", ""),
            "age": sub.get("age", ""),
            "subject_id": sub.get("subject_id", alias),
            "original_label": sub["disease"],
        })

    # Stratified subsample: 80 PD + 80 Ctrl, sex-balanced where possible
    rng = random.Random(SEED)

    def pick_strata(pool_subset, n_total):
        # group by sex; aim equal split; fallback if a sex group too small
        by_sex = defaultdict(list)
        for r in pool_subset:
            by_sex[r["sex"] or "Unknown"].append(r)
        out = []
        # equal target per sex; iterate sexes
        sexes = sorted(by_sex.keys())
        target_per = max(1, n_total // max(1, len(sexes)))
        leftover = n_total
        for sex in sexes:
            lst = by_sex[sex]
            rng.shuffle(lst)
            take = min(target_per, len(lst), leftover)
            out.extend(lst[:take])
            leftover -= take
        # if we under-shot due to small strata, fill randomly from remaining
        if leftover > 0:
            taken_runs = {r["run_accession"] for r in out}
            remaining = [r for r in pool_subset if r["run_accession"] not in taken_runs]
            rng.shuffle(remaining)
            out.extend(remaining[:leftover])
        return out

    pd_pool = [r for r in pool if r["Study.Group"] == "PD"]
    ct_pool = [r for r in pool if r["Study.Group"] == "Control"]
    pd_pick = pick_strata(pd_pool, 80)
    ct_pick = pick_strata(ct_pool, 80)
    chosen = pd_pick + ct_pick
    chosen.sort(key=lambda x: (x["Study.Group"], x["sample_key"]))

    # subsample log
    log = cdir / "wallen_subsample_log.tsv"
    with open(log, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["sample_key", "run_accession", "Study.Group", "sex",
                    "age", "pool_size_for_group", "seed"])
        for r in pd_pick:
            w.writerow([r["sample_key"], r["run_accession"], "PD",
                        r["sex"], r["age"], len(pd_pool), SEED])
        for r in ct_pick:
            w.writerow([r["sample_key"], r["run_accession"], "Control",
                        r["sex"], r["age"], len(ct_pool), SEED])

    write_manifest(chosen, cdir)
    write_metadata(chosen, cdir, cohort)
    counts = Counter(r["Study.Group"] for r in chosen)
    total_gb = sum(r["total_bytes"] for r in chosen) / (1024**3)
    return cohort, len(chosen), counts, total_gb


# --------------------------------------------------------------------- KARLSSON
def build_karlsson():
    cohort = "KARLSSON_T2D_2013"
    cdir = META_DIR / cohort
    ena = [r for r in read_tsv(cdir / "ena_filereport_PRJEB1786.tsv") if keep_ena_row(r)]
    cmd = read_tsv(cdir / "cMD_KarlssonFH_2013.tsv")
    by_run = {row["ncbi_accession"]: row for row in cmd}

    def label(orig: str) -> str | None:
        if orig == "Type 2 Diabetes Mellitus":
            return "T2D"
        if orig == "Healthy":
            return "Control"
        return None  # drop IGT

    chosen = []
    for er in ena:
        run = er["run_accession"]
        sub = by_run.get(run)
        if not sub:
            continue
        lab = label(sub["disease"])
        if lab is None:
            continue
        pf, pm, tb = paired_fields(er)
        chosen.append({
            "sample_key": run,
            "run_accession": run,
            "paired_ftps": pf,
            "paired_md5s": pm,
            "total_bytes": tb,
            "Study.Group": lab,
            "sex": sub.get("sex", ""),
            "age": sub.get("age", ""),
            "subject_id": sub.get("subject_id", run),
            "original_label": sub["disease"],
        })

    chosen.sort(key=lambda x: (x["Study.Group"], x["sample_key"]))
    write_manifest(chosen, cdir)
    write_metadata(chosen, cdir, cohort)
    counts = Counter(r["Study.Group"] for r in chosen)
    total_gb = sum(r["total_bytes"] for r in chosen) / (1024**3)
    return cohort, len(chosen), counts, total_gb


def main():
    results = [build_zeller(), build_wallen(), build_karlsson()]
    for cohort, n, counts, gb in results:
        print(f"[{cohort}] n={n} groups={dict(counts)} est_GB={gb:.1f}")


if __name__ == "__main__":
    main()
