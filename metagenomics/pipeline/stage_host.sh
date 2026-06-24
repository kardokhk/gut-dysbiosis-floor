#!/usr/bin/env bash
# Stage 2: Bowtie2 host (GRCh38) removal (one sample). Idempotent.
# Usage: stage_host.sh STUDY SAMPLE LAYOUT
set -Eeuo pipefail
source /home/kardokhk/work/Omics/analysis/metagenomics/pipeline/config.sh

STUDY=$1; SAMPLE=$2; LAYOUT=$3
IN=$OUT/$STUDY/fastp
OUTD=$OUT/$STUDY/host_removed
mkdir -p "$OUTD"
STATS=$OUTD/${SAMPLE}.bt2.log

conda activate bowtie2  # provides bowtie2 + samtools

if [[ "$LAYOUT" == "PE" ]]; then
  R1=$IN/${SAMPLE}_1.clean.fq.gz
  R2=$IN/${SAMPLE}_2.clean.fq.gz
  O1=$OUTD/${SAMPLE}_1.nohost.fq.gz
  O2=$OUTD/${SAMPLE}_2.nohost.fq.gz
  [[ -s "$O1" && -s "$O2" ]] && { log "host skip $SAMPLE"; exit 0; }
  bowtie2 -x "$HUMAN_BT2_IDX" -1 "$R1" -2 "$R2" \
          -p "$BT2_THREADS" --very-sensitive --no-unal \
          --un-conc-gz "$OUTD/${SAMPLE}_%.nohost.fq.gz" \
          -S /dev/null 2> "$STATS"
  # --un-conc-gz writes ${SAMPLE}_1.nohost.fq.gz and _2
else
  R1=$IN/${SAMPLE}.clean.fq.gz
  O1=$OUTD/${SAMPLE}.nohost.fq.gz
  [[ -s "$O1" ]] && { log "host skip $SAMPLE"; exit 0; }
  bowtie2 -x "$HUMAN_BT2_IDX" -U "$R1" \
          -p "$BT2_THREADS" --very-sensitive --no-unal \
          --un-gz "$O1" \
          -S /dev/null 2> "$STATS"
fi
log "host done $SAMPLE"
