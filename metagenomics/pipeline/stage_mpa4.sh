#!/usr/bin/env bash
# Stage 3: MetaPhlAn4 taxonomic profiling (one sample). Idempotent.
# Usage: stage_mpa4.sh STUDY SAMPLE LAYOUT
set -Eeuo pipefail
source /home/kardokhk/work/Omics/analysis/metagenomics/pipeline/config.sh

STUDY=$1; SAMPLE=$2; LAYOUT=$3
IN=$OUT/$STUDY/host_removed
OUTD=$OUT/$STUDY/metaphlan4
mkdir -p "$OUTD"
OUT_PROFILE=$OUTD/${SAMPLE}.mpa4.tsv
OUT_BOWTIE=$OUTD/${SAMPLE}.mpa4.bowtie2.bz2
[[ -s "$OUT_PROFILE" ]] && { log "mpa4 skip $SAMPLE"; exit 0; }

conda activate mpa

if [[ "$LAYOUT" == "PE" ]]; then
  INPUTS="$IN/${SAMPLE}_1.nohost.fq.gz,$IN/${SAMPLE}_2.nohost.fq.gz"
else
  INPUTS="$IN/${SAMPLE}.nohost.fq.gz"
fi

metaphlan "$INPUTS" \
  --input_type fastq \
  --bowtie2db "$MPA4_DB_DIR" \
  --index "$MPA4_INDEX" \
  --bowtie2out "$OUT_BOWTIE" \
  --nproc "$MPA_THREADS" \
  --unclassified_estimation \
  --sample_id "$SAMPLE" \
  -o "$OUT_PROFILE" \
  2> "$OUTD/${SAMPLE}.mpa4.log"
log "mpa4 done $SAMPLE"
