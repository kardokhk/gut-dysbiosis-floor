#!/usr/bin/env bash
# Stage 1: fastp trim/QC (one sample). Idempotent.
# Usage: stage_fastp.sh STUDY SAMPLE LAYOUT   (LAYOUT = SE or PE)
set -Eeuo pipefail
source /home/kardokhk/work/Omics/analysis/metagenomics/pipeline/config.sh

STUDY=$1; SAMPLE=$2; LAYOUT=$3
IN=$RAW/$STUDY/fastq/$SAMPLE
OUTD=$OUT/$STUDY/fastp
mkdir -p "$OUTD"

conda activate metag_pp

if [[ "$LAYOUT" == "PE" ]]; then
  R1=$IN/${SAMPLE}_1.fastq.gz
  R2=$IN/${SAMPLE}_2.fastq.gz
  O1=$OUTD/${SAMPLE}_1.clean.fq.gz
  O2=$OUTD/${SAMPLE}_2.clean.fq.gz
  [[ -s "$O1" && -s "$O2" ]] && { log "fastp skip $SAMPLE (exists)"; exit 0; }
  fastp -i "$R1" -I "$R2" -o "$O1" -O "$O2" \
        --detect_adapter_for_pe \
        --cut_tail --cut_tail_window_size 4 --cut_tail_mean_quality 20 \
        --length_required 50 \
        --json "$OUTD/${SAMPLE}.fastp.json" \
        --html "$OUTD/${SAMPLE}.fastp.html" \
        --thread "$FASTP_THREADS" 2> "$OUTD/${SAMPLE}.fastp.log"
else
  R1=$IN/${SAMPLE}.fastq.gz
  O1=$OUTD/${SAMPLE}.clean.fq.gz
  [[ -s "$O1" ]] && { log "fastp skip $SAMPLE (exists)"; exit 0; }
  fastp -i "$R1" -o "$O1" \
        --cut_tail --cut_tail_window_size 4 --cut_tail_mean_quality 20 \
        --length_required 50 \
        --json "$OUTD/${SAMPLE}.fastp.json" \
        --html "$OUTD/${SAMPLE}.fastp.html" \
        --thread "$FASTP_THREADS" 2> "$OUTD/${SAMPLE}.fastp.log"
fi
log "fastp done $SAMPLE"
