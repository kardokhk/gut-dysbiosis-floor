#!/usr/bin/env python3
"""Build a per-sample QC summary for a study.
Reads fastp JSONs + bowtie2 logs + kraken2 reports from $OUT/$STUDY/.
Usage: summarize_qc.py STUDY
"""
import json, os, re, sys, glob

STUDY = sys.argv[1]
ROOT = "/home/kardokhk/work/Omics/analysis/metagenomics"
SD = f"{ROOT}/processed/{STUDY}"

def read_fastp(j):
    try:
        with open(j) as fh: d = json.load(fh)
        return d["summary"]["before_filtering"]["total_reads"], \
               d["summary"]["after_filtering"]["total_reads"]
    except Exception:
        return (None, None)

def parse_bt2(f):
    # bowtie2 stderr log. Return (total, aligned_any) -> host_frac
    try:
        with open(f) as fh: txt = fh.read()
        m = re.search(r"(\d+) reads; of these:", txt)
        total = int(m.group(1)) if m else None
        # '... aligned 0 times' -> host-free
        m2 = re.search(r"(\d+\.\d+)% overall alignment rate", txt)
        host = float(m2.group(1)) if m2 else None
        return total, host
    except Exception:
        return (None, None)

def kraken_classified_pct(rep):
    # kraken2 report: first line has unclassified, second root
    try:
        with open(rep) as fh:
            u = 0.0
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) >= 6 and f[5].strip() == "unclassified":
                    u = float(f[0]); break
        return round(100.0 - u, 3)
    except Exception:
        return None

manifest = f"{SD}/manifest.tsv"
print("sample\tlayout\traw_reads\tpost_fastp_reads\tbt2_total\tpct_host\tpct_kraken_classified")
if not os.path.exists(manifest):
    sys.exit(0)
with open(manifest) as fh:
    for line in fh:
        s, layout = line.rstrip().split("\t")
        rawr, postr = read_fastp(f"{SD}/fastp/{s}.fastp.json")
        bt2_total, host_pct = parse_bt2(f"{SD}/host_removed/{s}.bt2.log")
        k_pct = kraken_classified_pct(f"{SD}/kraken2/{s}.k2.report")
        print("\t".join([s, layout, str(rawr), str(postr),
                         str(bt2_total), str(host_pct), str(k_pct)]))
