#!/usr/bin/env bash
# Main per-study driver. Runs all 4 preprocessing stages over a study's samples.
# Usage: process_study.sh STUDY_NAME
#
# Expects:
#   $RAW/STUDY/fastq/SAMPLE/SAMPLE.fastq.gz          (SE) OR
#   $RAW/STUDY/fastq/SAMPLE/SAMPLE_{1,2}.fastq.gz    (PE)
set -Eeuo pipefail
source /home/kardokhk/work/Omics/analysis/metagenomics/pipeline/config.sh

STUDY=${1:?study required}
STUDY_LOG=$LOGS/${STUDY}.process.log
MANIFEST=$OUT/$STUDY/manifest.tsv
mkdir -p "$OUT/$STUDY"

log "=== START processing $STUDY ===" | tee -a "$STUDY_LOG"
log "OUT=$OUT/$STUDY" | tee -a "$STUDY_LOG"

# --- Build manifest: SAMPLE<TAB>LAYOUT ---
: > "$MANIFEST"
for sdir in "$RAW/$STUDY/fastq"/*/; do
  s=$(basename "$sdir")
  if [[ -f "$sdir/${s}_1.fastq.gz" && -f "$sdir/${s}_2.fastq.gz" ]]; then
    printf '%s\tPE\n' "$s" >> "$MANIFEST"
  elif [[ -f "$sdir/${s}.fastq.gz" ]]; then
    printf '%s\tSE\n' "$s" >> "$MANIFEST"
  else
    log "WARN: $s has no expected fastq files, skipping" | tee -a "$STUDY_LOG"
  fi
done
N=$(wc -l < "$MANIFEST")
log "manifest: $N samples" | tee -a "$STUDY_LOG"
[[ $N -gt 0 ]] || { log "ERROR: empty manifest"; exit 2; }

run_stage() {
  local stage_name=$1 script=$2 jobs=$3
  log ">>> STAGE $stage_name ($jobs parallel)" | tee -a "$STUDY_LOG"
  # Feed SAMPLE<TAB>LAYOUT to xargs; -P = parallelism.
  awk -v st="$STUDY" '{print st"\t"$1"\t"$2}' "$MANIFEST" \
    | xargs -L1 -P "$jobs" -I{} bash -c '
        IFS=$'"'"'\t'"'"' read -r S SAMP LAY <<< "{}"
        '"$PIPE/$script"' "$S" "$SAMP" "$LAY" \
          >> "'"$LOGS"'/'"$STUDY"'.'"$stage_name"'.log" 2>&1 \
          || echo "FAIL $SAMP" >> "'"$LOGS"'/'"$STUDY"'.'"$stage_name"'.failed"
      '
  local failed=0
  [[ -f "$LOGS/${STUDY}.${stage_name}.failed" ]] \
    && failed=$(wc -l < "$LOGS/${STUDY}.${stage_name}.failed")
  log "<<< STAGE $stage_name done (failed=$failed)" | tee -a "$STUDY_LOG"
  return 0
}

run_stage fastp   stage_fastp.sh  "$FASTP_JOBS"
run_stage host    stage_host.sh   "$BT2_JOBS"
# Free fastp intermediates now that host_removed exists.
log "cleanup: removing fastp *.clean.fq.gz (kept json/html/log)" | tee -a "$STUDY_LOG"
find "$OUT/$STUDY/fastp" -name "*.clean.fq.gz" -delete 2>/dev/null || true

run_stage mpa4    stage_mpa4.sh   "$MPA_JOBS"
# Kraken2 runs samples serially (jobs=1) but uses 30 threads per sample
run_stage kraken  stage_kraken.sh 1
# Free host_removed fastq now that both profilers finished; keep bt2 log.
log "cleanup: removing host_removed *.nohost.fq.gz (kept bt2 logs)" | tee -a "$STUDY_LOG"
find "$OUT/$STUDY/host_removed" -name "*.nohost.fq.gz" -delete 2>/dev/null || true

# --- Merge MetaPhlAn4 tables ---
log "merging MetaPhlAn4 tables" | tee -a "$STUDY_LOG"
conda activate mpa
merge_metaphlan_tables.py "$OUT/$STUDY"/metaphlan4/*.mpa4.tsv \
  > "$OUT/$STUDY/metaphlan4/merged_abundance.tsv" 2>> "$STUDY_LOG" || true
conda deactivate

# --- MultiQC across fastp + bowtie2 + kraken2 ---
log "running MultiQC" | tee -a "$STUDY_LOG"
conda activate metag_pp
mkdir -p "$OUT/$STUDY/qc"
multiqc -f -o "$OUT/$STUDY/qc" -n "${STUDY}_multiqc" \
  "$OUT/$STUDY/fastp" "$OUT/$STUDY/host_removed" "$OUT/$STUDY/kraken2" \
  >> "$STUDY_LOG" 2>&1 || true
conda deactivate

# --- Per-sample QC summary (reads in/out per stage) ---
log "writing study_qc_summary.tsv" | tee -a "$STUDY_LOG"
python3 "$PIPE/summarize_qc.py" "$STUDY" > "$OUT/$STUDY/qc/study_qc_summary.tsv" \
  2>> "$STUDY_LOG" || true

# --- Final cleanup: delete raw FASTQs unless KEEP_RAW=1 ---
# Storage protection — raw FASTQs can be re-downloaded from SRA/ENA if needed.
# Only runs if both profilers (MetaPhlAn4 and Kraken2/Bracken) produced outputs.
RAW_STUDY_DIR="$RAW/$STUDY/fastq"
KEEP_RAW=${KEEP_RAW:-0}
if [[ "$KEEP_RAW" == "1" ]]; then
  log "cleanup: KEEP_RAW=1, leaving raw FASTQs under $RAW_STUDY_DIR" | tee -a "$STUDY_LOG"
elif [[ ! -d "$RAW_STUDY_DIR" ]]; then
  log "cleanup: no raw FASTQ dir at $RAW_STUDY_DIR (already cleaned?)" | tee -a "$STUDY_LOG"
else
  n_mpa=$(ls "$OUT/$STUDY/metaphlan4"/*.mpa4.tsv 2>/dev/null | wc -l)
  n_brk=$(ls "$OUT/$STUDY/bracken"/*.bracken.species.tsv 2>/dev/null | wc -l)
  n_manifest=$(wc -l < "$MANIFEST")
  if (( n_mpa >= n_manifest && n_brk >= n_manifest )); then
    raw_size=$(du -sh "$RAW_STUDY_DIR" 2>/dev/null | cut -f1)
    log "cleanup: deleting raw FASTQs ($raw_size) at $RAW_STUDY_DIR (mpa4=$n_mpa, bracken=$n_brk, manifest=$n_manifest)" | tee -a "$STUDY_LOG"
    rm -rf "$RAW_STUDY_DIR"
    # Leave an empty marker so the directory's lineage is documented
    mkdir -p "$RAW_STUDY_DIR"
    echo "Raw FASTQs deleted after successful Stage 0–2 processing on $(date -Iseconds). Manifest at $MANIFEST." \
      > "$RAW/$STUDY/RAW_DELETED.txt"
  else
    log "cleanup: SKIP raw delete — mpa4=$n_mpa bracken=$n_brk manifest=$n_manifest (mismatch)" | tee -a "$STUDY_LOG"
  fi
fi

log "=== END processing $STUDY ===" | tee -a "$STUDY_LOG"
