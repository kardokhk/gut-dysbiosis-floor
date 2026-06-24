#!/usr/bin/env python3
"""Stage 4 step 1 — build per-cohort paired feature matrices.

For each cohort, restrict to fully-matched samples and emit:
  raw_paired/species.tsv          sample × species (s__-terminal MPA4 rows)
  raw_paired/species_sgb.tsv      sample × SGB    (t__SGB rows; sidecar)
  raw_paired/metabolites.tsv      sample × metabolite UID
  raw_paired/paired_samples.tsv   sample_id ↔ run_accession ↔ Study.Group
"""
from __future__ import annotations

import csv
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from cohort_config4 import ORDER, OUT_BASE, REPO, alignment_path, metabolite_abund_path, metadata_path, metaphlan_path, out_dir


def read_alignment(study):
    """Return list of (sample_id, run_accession, study_group, subject) for fully_matched."""
    paired = []
    with open(alignment_path(study), "r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        for r in rdr:
            if r["match_status"] == "fully_matched":
                paired.append((
                    r["metabolome_sample"],
                    r["run_accession"],
                    r["study_group"],
                    r["subject"],
                ))
    return paired


def parse_metaphlan(path):
    """Return (header_runs, rows) where rows is list of (clade_name, level_prefix, [floats])."""
    with open(path, "r", encoding="utf-8") as fh:
        first = next(fh).rstrip("\n")
        # First line is the MPA4 db version comment; second is the column header.
        header = next(fh).rstrip("\n").split("\t")
        runs = [c.replace(".mpa4", "") for c in header[1:]]
        rows = []
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            clade = parts[0]
            vals = parts[1:]
            # last segment in clade_name like "k__...|...|s__Bla|t__SGB...."
            segments = clade.split("|")
            last = segments[-1]
            level = last[:3] if last[:3].endswith("_") or last[:1].isalpha() else ""
            # MetaPhlAn uses prefixes k__, p__, c__, o__, f__, g__, s__, t__
            level = last.split("_")[0] + "__" if "__" in last else last
            # robust: take everything before first "__"
            if "__" in last:
                prefix = last.split("__", 1)[0] + "__"
            else:
                prefix = last
            rows.append((clade, prefix, vals))
        return runs, rows


def write_matrix(out_path, sample_ids, feature_ids, value_lookup):
    """value_lookup(feature_id, sample_id) -> str; missing → ''."""
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["Sample"] + feature_ids)
        for s in sample_ids:
            row = [s] + [value_lookup(f, s) for f in feature_ids]
            w.writerow(row)


def build_cohort(study):
    od = out_dir(study, "raw_paired")
    os.makedirs(od, exist_ok=True)

    paired = read_alignment(study)
    sample_ids = [s for s, *_ in paired]
    sample_to_run = {s: r for s, r, *_ in paired}
    run_set = set(sample_to_run.values())

    # Microbiome
    runs, rows = parse_metaphlan(metaphlan_path(study))
    run_to_idx = {r: i for i, r in enumerate(runs)}
    # Feature filter: species (last level "s__" and no "t__" after) → species_only rows
    # SGB: last level "t__SGB..."
    species_rows = []
    sgb_rows = []
    for clade, prefix, vals in rows:
        if prefix == "s__":
            species_rows.append((clade, vals))
        elif prefix == "t__":
            sgb_rows.append((clade, vals))

    def species_lookup(feat, samp, lut):
        idx = run_to_idx.get(sample_to_run[samp])
        if idx is None:
            return ""
        return lut[feat][idx]

    species_lut = {clade: vals for clade, vals in species_rows}
    sgb_lut = {clade: vals for clade, vals in sgb_rows}

    # Write species
    species_features = sorted(species_lut.keys())
    write_matrix(
        f"{od}/species.tsv",
        sample_ids,
        species_features,
        lambda f, s: species_lookup(f, s, species_lut),
    )

    sgb_features = sorted(sgb_lut.keys())
    write_matrix(
        f"{od}/species_sgb.tsv",
        sample_ids,
        sgb_features,
        lambda f, s: species_lookup(f, s, sgb_lut),
    )

    # Metabolites: read mtb abundance, restrict rows
    mtb_path = metabolite_abund_path(study)
    with open(mtb_path, "r", encoding="utf-8") as fh:
        rdr = csv.reader(fh, delimiter="\t")
        header = next(rdr)
        feature_ids = header[1:]
        mtb_by_sample = {}
        for row in rdr:
            if not row:
                continue
            mtb_by_sample[row[0]] = row[1:]
    # Subset & write
    out_path = f"{od}/metabolites.tsv"
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["Sample"] + feature_ids)
        for s in sample_ids:
            row = mtb_by_sample.get(s)
            if row is None:
                # Should not happen — paired list is derived from same metabolome
                row = [""] * len(feature_ids)
            w.writerow([s] + row)

    # paired_samples.tsv
    ps_path = f"{od}/paired_samples.tsv"
    with open(ps_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["sample_id", "run_accession", "study_group", "subject"])
        for s, r, g, sub in paired:
            w.writerow([s, r, g, sub])

    print(
        f"[{study}] paired_samples={len(sample_ids)} "
        f"species={len(species_features)} sgb={len(sgb_features)} "
        f"metabolites={len(feature_ids)}",
        flush=True,
    )
    return {
        "cohort": study,
        "n_paired": len(sample_ids),
        "n_species_in": len(species_features),
        "n_sgb_in": len(sgb_features),
        "n_metabolites_in": len(feature_ids),
    }


def main():
    print("Stage 4 step 1 — build paired matrices", flush=True)
    rows = []
    for s in ORDER:
        rows.append(build_cohort(s))
    sum_path = f"{OUT_BASE}/raw_paired_summary.tsv"
    os.makedirs(OUT_BASE, exist_ok=True)
    with open(sum_path, "w", newline="", encoding="utf-8") as fh:
        cols = list(rows[0].keys())
        w = csv.DictWriter(fh, delimiter="\t", fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Roll-up: {sum_path}", flush=True)


if __name__ == "__main__":
    main()
