#!/usr/bin/env bash
# End-to-end processing of Qin J et al. 2012 Chinese T2D cohort (curatedMetagenomicData
# QinJ_2012 curation, PRJNA422434 / SRR runs, 195 PE samples: 121 T2D + 74 control).
# Reuses the existing metagenomics pipeline stage scripts + DBs.
# Per-sample: download (md5 + gzip check) -> fastp -> bowtie2 host removal ->
# MetaPhlAn4 -> delete raw fastq. Then merge profiles.
# DISK-SAFETY: pauses launching new downloads if free space on /home < 500 GB.
set -Eeuo pipefail
source /home/kardokhk/work/Omics/analysis/metagenomics/pipeline/config.sh

STUDY=QIN_T2D_2012
COHORT_DIR=/home/kardokhk/work/Omics/analysis/analysis/stage_v13/new_cohorts/$STUDY
DL_LIST=$COHORT_DIR/qin_download.tsv
MD5_FILE=$COHORT_DIR/qin_md5.tsv
RAWDIR=$RAW/$STUDY/fastq
PROCDIR=$OUT/$STUDY
MLOG=$COHORT_DIR/run_qin.log
N_TOTAL=$(grep -vc '^$' "$DL_LIST")
MIN_FREE_GB=500
MOUNT=/home
mkdir -p "$RAWDIR" "$PROCDIR" "$COHORT_DIR"

log() { printf '[%s] %s\n' "$(date +%F_%T)" "$*" | tee -a "$MLOG"; }

# Build md5 lookup: run -> "md5_1;md5_2"
declare -A MD5MAP
while IFS=$'\t' read -r run md5; do
  [[ "$run" == "run_accession" ]] && continue
  MD5MAP[$run]=$md5
done < "$MD5_FILE"

# Disk-safety guard: free GB on $MOUNT
free_gb() { df -BG --output=avail "$MOUNT" | tail -1 | tr -dc '0-9'; }
export -f free_gb 2>/dev/null || true

log "=== START $STUDY ($N_TOTAL samples; 121 T2D + 74 control) ==="
log "disk guard: pause new downloads if free($MOUNT) < ${MIN_FREE_GB} GB"

# ---- Per-sample worker: download+verify+fastp+host+mpa4+cleanup ----
process_one() {
  set -Eeuo pipefail
  source /home/kardokhk/work/Omics/analysis/metagenomics/pipeline/config.sh
  local STUDY=$1 run=$2 url1=$3 url2=$4 md5pair=$5 min_free=$6 mount=$7
  local sdir=$RAW/$STUDY/fastq/$run
  local mpa_out=$OUT/$STUDY/metaphlan4/${run}.mpa4.tsv
  # idempotent: skip if mpa4 already done
  if [[ -s "$mpa_out" ]]; then echo "[skip-done] $run"; return 0; fi

  # DISK-SAFETY GUARD: block before downloading if free space too low
  while true; do
    local avail; avail=$(df -BG --output=avail "$mount" | tail -1 | tr -dc '0-9')
    if (( avail >= min_free )); then break; fi
    echo "[disk-wait] $run free=${avail}GB < ${min_free}GB; sleeping 300s"
    sleep 300
  done

  mkdir -p "$sdir"
  local f1=$sdir/${run}_1.fastq.gz f2=$sdir/${run}_2.fastq.gz
  local m1="${md5pair%%;*}" m2="${md5pair##*;}"

  # Download with retries + md5 verify + gzip integrity (no wget -c: fresh each retry)
  for f_url in "$f1|$url1|$m1" "$f2|$url2|$m2"; do
    local f="${f_url%%|*}"; local rest="${f_url#*|}"; local url="${rest%%|*}"; local md5="${rest##*|}"
    local ok=0
    for attempt in 1 2 3; do
      rm -f "$f"
      wget -q -O "$f" "$url" || { echo "[dl-fail $attempt] $run $url"; continue; }
      local got; got=$(md5sum "$f" | cut -d' ' -f1)
      if [[ -n "$md5" && "$got" != "$md5" ]]; then echo "[md5-mismatch $attempt] $run $f got=$got want=$md5"; continue; fi
      if ! gzip -t "$f" 2>/dev/null; then echo "[gzip-bad $attempt] $run $f"; continue; fi
      ok=1; break
    done
    [[ $ok -eq 1 ]] || { echo "[GIVEUP-DL] $run $f"; echo "$run" >> "$OUT/$STUDY/DOWNLOAD_FAILED.txt"; return 1; }
  done

  # Stage 1: fastp
  "$PIPE/stage_fastp.sh" "$STUDY" "$run" PE >> "$OUT/$STUDY/logs.fastp" 2>&1 \
    || { echo "[fastp-fail] $run"; echo "$run" >> "$OUT/$STUDY/FASTP_FAILED.txt"; rm -f "$f1" "$f2"; return 1; }
  # Stage 2: host removal
  "$PIPE/stage_host.sh" "$STUDY" "$run" PE >> "$OUT/$STUDY/logs.host" 2>&1 \
    || { echo "[host-fail] $run"; echo "$run" >> "$OUT/$STUDY/HOST_FAILED.txt"; rm -f "$f1" "$f2"; return 1; }
  rm -f "$OUT/$STUDY/fastp/${run}_1.clean.fq.gz" "$OUT/$STUDY/fastp/${run}_2.clean.fq.gz"
  # Stage 3: MetaPhlAn4
  "$PIPE/stage_mpa4.sh" "$STUDY" "$run" PE >> "$OUT/$STUDY/logs.mpa4" 2>&1 \
    || { echo "[mpa4-fail] $run"; echo "$run" >> "$OUT/$STUDY/MPA4_FAILED.txt"; }
  rm -f "$OUT/$STUDY/host_removed/${run}_1.nohost.fq.gz" "$OUT/$STUDY/host_removed/${run}_2.nohost.fq.gz"
  # DELETE raw fastq (storage-economy policy) now that mpa4 done
  rm -f "$f1" "$f2"; rmdir "$sdir" 2>/dev/null || true
  [[ -s "$mpa_out" ]] && echo "[OK] $run" || { echo "[mpa4-missing] $run"; return 1; }
  return 0
}
export -f process_one

# Concurrency: 4 samples in parallel (4*7 = 28 threads <= MAX_THREADS=30).
JOBS=4
log "running per-sample pipeline, $JOBS parallel (<=${MAX_THREADS} threads)"
while IFS=$'\t' read -r run url1 url2; do
  [[ -z "$run" ]] && continue
  printf '%s\t%s\t%s\t%s\n' "$run" "$url1" "$url2" "${MD5MAP[$run]:-}"
done < "$DL_LIST" \
  | xargs -L1 -P "$JOBS" -I{} bash -c '
      IFS=$'"'"'\t'"'"' read -r RUN U1 U2 MD5 <<< "{}"
      process_one "'"$STUDY"'" "$RUN" "$U1" "$U2" "$MD5" "'"$MIN_FREE_GB"'" "'"$MOUNT"'"
    ' >> "$MLOG" 2>&1

# ---- Merge MetaPhlAn4 profiles ----
log "merging MetaPhlAn4 profiles"
n_mpa=$(ls "$PROCDIR"/metaphlan4/*.mpa4.tsv 2>/dev/null | wc -l)
log "mpa4 profiles produced: $n_mpa / $N_TOTAL"
conda activate mpa
merge_metaphlan_tables.py "$PROCDIR"/metaphlan4/*.mpa4.tsv \
  > "$PROCDIR/metaphlan4/merged_abundance.tsv" 2>> "$MLOG" || true
conda deactivate
cp "$PROCDIR/metaphlan4/merged_abundance.tsv" "$COHORT_DIR/merged_abundance.tsv"
log "merged_abundance copied to cohort dir"

mkdir -p "$RAWDIR"
echo "Raw FASTQs deleted per-sample after MetaPhlAn4. $(date -Iseconds)" > "$RAW/$STUDY/RAW_DELETED.txt"

if (( n_mpa == N_TOTAL )); then
  log "=== ALL $N_TOTAL SAMPLES PROCESSED ==="
  touch "$COHORT_DIR/STAGE2_DONE.flag"
else
  log "=== WARNING: only $n_mpa/$N_TOTAL mpa4 profiles ==="
  echo "only $n_mpa/$N_TOTAL mpa4 profiles produced" > "$COHORT_DIR/STAGE2_PARTIAL.flag"
fi
log "=== END $STUDY processing ==="
