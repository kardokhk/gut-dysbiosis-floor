#!/usr/bin/env bash
# Stage 4: Kraken2 + Bracken species-level classification (one sample). Idempotent.
# Usage: stage_kraken.sh STUDY SAMPLE LAYOUT
# DB is mmap'ed, samples run serial — 30 threads per sample.
set -Eeuo pipefail
source /home/kardokhk/work/Omics/analysis/metagenomics/pipeline/config.sh

STUDY=$1; SAMPLE=$2; LAYOUT=$3
IN=$OUT/$STUDY/host_removed
OUTD=$OUT/$STUDY/kraken2
BOUTD=$OUT/$STUDY/bracken
mkdir -p "$OUTD" "$BOUTD"
K2_RPT=$OUTD/${SAMPLE}.k2.report
K2_OUT=$OUTD/${SAMPLE}.k2.out.gz
BRK=$BOUTD/${SAMPLE}.bracken.species.tsv
[[ -s "$BRK" ]] && { log "kraken skip $SAMPLE"; exit 0; }

conda activate wgs_kraken

if [[ "$LAYOUT" == "PE" ]]; then
  R1=$IN/${SAMPLE}_1.nohost.fq.gz
  R2=$IN/${SAMPLE}_2.nohost.fq.gz
  kraken2 --db "$KRAKEN2_DB" --threads "$K2_THREADS" --memory-mapping \
          --paired --gzip-compressed --report "$K2_RPT" \
          --output - "$R1" "$R2" 2> "$OUTD/${SAMPLE}.k2.log" | gzip -c > "$K2_OUT"
else
  R1=$IN/${SAMPLE}.nohost.fq.gz
  kraken2 --db "$KRAKEN2_DB" --threads "$K2_THREADS" --memory-mapping \
          --gzip-compressed --report "$K2_RPT" \
          --output - "$R1" 2> "$OUTD/${SAMPLE}.k2.log" | gzip -c > "$K2_OUT"
fi

# Pick Bracken read length from metadata (default 150)
RL=${BRACKEN_READLEN:-150}
bracken -d "$KRAKEN2_DB" -i "$K2_RPT" -o "$BRK" -r "$RL" -l S -t 10 \
        > "$BOUTD/${SAMPLE}.bracken.log" 2>&1 || {
  log "bracken FAILED on $SAMPLE (see ${BOUTD}/${SAMPLE}.bracken.log)"
  touch "$BRK.FAILED"
}
log "kraken/bracken done $SAMPLE"
