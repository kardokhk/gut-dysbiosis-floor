#!/usr/bin/env bash
# End-to-end processing of Vervier IBS 2021 baseline cohort (112 PE samples).
# Reuses the existing metagenomics pipeline stage scripts + DBs.
# Per-sample: download (md5 + gzip check) -> fastp -> bowtie2 host removal ->
# MetaPhlAn4 -> delete raw fastq. Then merge profiles.
set -Eeuo pipefail
source /home/kardokhk/work/Omics/analysis/metagenomics/pipeline/config.sh

STUDY=VERVIER_IBS_2021
COHORT_DIR=/home/kardokhk/work/Omics/analysis/analysis/stage_v13/new_cohorts/$STUDY
DL_LIST=/tmp/vervier_download.tsv
MD5_FILE=/tmp/vervier_md5.tsv
RAWDIR=$RAW/$STUDY/fastq
PROCDIR=$OUT/$STUDY
MLOG=$COHORT_DIR/run_vervier.log
mkdir -p "$RAWDIR" "$PROCDIR" "$COHORT_DIR"

log() { printf '[%s] %s\n' "$(date +%F_%T)" "$*" | tee -a "$MLOG"; }

# Build md5 lookup: run -> "md5_1;md5_2"
declare -A MD5MAP
while IFS=$'\t' read -r run md5; do
  [[ "$run" == "run_accession" ]] && continue
  MD5MAP[$run]=$md5
done < "$MD5_FILE"

log "=== START $STUDY ($(wc -l < "$DL_LIST") samples) ==="

# ---- Per-sample worker: download+verify+fastp+host+mpa4+cleanup ----
process_one() {
  set -Eeuo pipefail
  source /home/kardokhk/work/Omics/analysis/metagenomics/pipeline/config.sh
  local STUDY=$1 run=$2 url1=$3 url2=$4 md5pair=$5
  local sdir=$RAW/$STUDY/fastq/$run
  local mpa_out=$OUT/$STUDY/metaphlan4/${run}.mpa4.tsv
  # idempotent: skip if mpa4 already done
  if [[ -s "$mpa_out" ]]; then echo "[skip-done] $run"; return 0; fi
  mkdir -p "$sdir"
  local f1=$sdir/${run}_1.fastq.gz f2=$sdir/${run}_2.fastq.gz
  local m1="${md5pair%%;*}" m2="${md5pair##*;}"

  # Download with retries + md5 verify + gzip integrity (avoid wget-resume corruption: no -c, fresh each retry)
  for f_url in "$f1|$url1|$m1" "$f2|$url2|$m2"; do
    local f="${f_url%%|*}"; local rest="${f_url#*|}"; local url="${rest%%|*}"; local md5="${rest##*|}"
    local ok=0
    for attempt in 1 2 3; do
      rm -f "$f"
      wget -q -O "$f" "$url" || { echo "[dl-fail $attempt] $run $url"; continue; }
      # md5
      local got; got=$(md5sum "$f" | cut -d' ' -f1)
      if [[ -n "$md5" && "$got" != "$md5" ]]; then echo "[md5-mismatch $attempt] $run $f got=$got want=$md5"; continue; fi
      # gzip integrity
      if ! gzip -t "$f" 2>/dev/null; then echo "[gzip-bad $attempt] $run $f"; continue; fi
      ok=1; break
    done
    [[ $ok -eq 1 ]] || { echo "[GIVEUP-DL] $run $f"; echo "$run" >> "$OUT/$STUDY/DOWNLOAD_FAILED.txt"; return 1; }
  done

  # Stage 1: fastp
  "$PIPE/stage_fastp.sh" "$STUDY" "$run" PE >> "$OUT/$STUDY/logs.fastp" 2>&1 \
    || { echo "[fastp-fail] $run"; echo "$run" >> "$OUT/$STUDY/FASTP_FAILED.txt"; return 1; }
  # Stage 2: host removal
  "$PIPE/stage_host.sh" "$STUDY" "$run" PE >> "$OUT/$STUDY/logs.host" 2>&1 \
    || { echo "[host-fail] $run"; echo "$run" >> "$OUT/$STUDY/HOST_FAILED.txt"; return 1; }
  # free fastp clean fq
  rm -f "$OUT/$STUDY/fastp/${run}_1.clean.fq.gz" "$OUT/$STUDY/fastp/${run}_2.clean.fq.gz"
  # Stage 3: MetaPhlAn4
  "$PIPE/stage_mpa4.sh" "$STUDY" "$run" PE >> "$OUT/$STUDY/logs.mpa4" 2>&1 \
    || { echo "[mpa4-fail] $run"; echo "$run" >> "$OUT/$STUDY/MPA4_FAILED.txt"; return 1; }
  # free host_removed fq
  rm -f "$OUT/$STUDY/host_removed/${run}_1.nohost.fq.gz" "$OUT/$STUDY/host_removed/${run}_2.nohost.fq.gz"
  # DELETE raw fastq (storage-economy policy) now that mpa4 done
  rm -f "$f1" "$f2"; rmdir "$sdir" 2>/dev/null || true
  echo "[OK] $run"
  return 0
}
export -f process_one

# Concurrency: download is I/O; fastp/host/mpa4 are the heavy part. Stage scripts
# use FASTP_THREADS=6 / BT2_THREADS=7 / MPA_THREADS=7. Run 4 samples in parallel
# so peak ~4*7=28 threads <= MAX_THREADS=30.
JOBS=4
log "running per-sample pipeline, $JOBS parallel (<=${MAX_THREADS} threads)"
# feed: run url1 url2 md5pair
while IFS=$'\t' read -r run url1 url2; do
  printf '%s\t%s\t%s\t%s\n' "$run" "$url1" "$url2" "${MD5MAP[$run]:-}"
done < "$DL_LIST" \
  | xargs -L1 -P "$JOBS" -I{} bash -c '
      IFS=$'"'"'\t'"'"' read -r RUN U1 U2 MD5 <<< "{}"
      process_one "'"$STUDY"'" "$RUN" "$U1" "$U2" "$MD5"
    ' >> "$MLOG" 2>&1

# ---- Merge MetaPhlAn4 profiles ----
log "merging MetaPhlAn4 profiles"
n_mpa=$(ls "$PROCDIR"/metaphlan4/*.mpa4.tsv 2>/dev/null | wc -l)
log "mpa4 profiles produced: $n_mpa / 112"
conda activate mpa
merge_metaphlan_tables.py "$PROCDIR"/metaphlan4/*.mpa4.tsv \
  > "$PROCDIR/metaphlan4/merged_abundance.tsv" 2>> "$MLOG" || true
conda deactivate
cp "$PROCDIR/metaphlan4/merged_abundance.tsv" "$COHORT_DIR/merged_abundance.tsv"
log "merged_abundance copied to cohort dir"

# Clean up empty raw study dir
mkdir -p "$RAWDIR"
echo "Raw FASTQs deleted per-sample after MetaPhlAn4. $(date -Iseconds)" > "$RAW/$STUDY/RAW_DELETED.txt"

if (( n_mpa == 112 )); then
  log "=== ALL 112 SAMPLES PROCESSED ==="
  touch "$COHORT_DIR/STAGE2_DONE.flag"
else
  log "=== WARNING: only $n_mpa/112 mpa4 profiles ==="
  echo "only $n_mpa/112 mpa4 profiles produced" > "$COHORT_DIR/STAGE2_PARTIAL.flag"
fi
log "=== END $STUDY processing ==="
