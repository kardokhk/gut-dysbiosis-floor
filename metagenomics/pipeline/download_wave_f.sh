#!/usr/bin/env bash
# ============================================================================
# Wave F hardened ENA downloader — adapted from download_wave_c.sh.
#
# Critical lessons baked in (from project memory):
#   * NO wget --continue (caused HIRAYAMA corruption) — re-fetch from scratch
#   * post-download gzip -t (catches silent corruption)
#   * md5 verification against ENA-provided checksums
#   * MAX_TRIES with delete-before-retry
#   * `while IFS=$'\t' read ... &` parallel pattern — NOT xargs (xargs collapses tab fields)
#
# Usage:
#   COHORT=HEQ_CD_2017 bash download_wave_f.sh
#
# Reads:    metagenomics/raw_metagenomics/metadata/$COHORT/manifest.tsv
#             cols: sample_key<TAB>run_accession<TAB>fastq_ftp(;)<TAB>fastq_md5(;)
# Writes:   metagenomics/raw_metagenomics/data/$COHORT/fastq/<run>/<run>_{1,2}.fastq.gz
#             (this layout is what process_study.sh consumes)
#           metagenomics/raw_metagenomics/data/$COHORT/download.log
#           metagenomics/raw_metagenomics/data/$COHORT/download_status.tsv
# Flags:    metagenomics/raw_metagenomics/flags/${COHORT}_DOWNLOAD_DONE.flag
#           metagenomics/raw_metagenomics/flags/${COHORT}_DOWNLOAD_FAIL.flag
# ============================================================================

set -uo pipefail

: "${COHORT:?COHORT env var required}"

ROOT="/home/kardokhk/work/Omics/analysis/metagenomics"
MANIFEST="$ROOT/raw_metagenomics/metadata/$COHORT/manifest.tsv"
DATA_DIR="$ROOT/raw_metagenomics/data/$COHORT"
FASTQ_DIR="$DATA_DIR/fastq"
FLAGS_DIR="$ROOT/raw_metagenomics/flags"
LOG="$DATA_DIR/download.log"
STATUS_TSV="$DATA_DIR/download_status.tsv"
PAR="${PAR:-4}"
MAX_TRIES="${MAX_TRIES:-3}"

mkdir -p "$FASTQ_DIR" "$FLAGS_DIR"
rm -f "$FLAGS_DIR/${COHORT}_DOWNLOAD_DONE.flag" "$FLAGS_DIR/${COHORT}_DOWNLOAD_FAIL.flag"

[[ -s "$MANIFEST" ]] || { echo "ERROR: missing or empty manifest $MANIFEST"; exit 2; }

echo "[$(date -Iseconds)] [$COHORT] start; PAR=$PAR MAX_TRIES=$MAX_TRIES" | tee -a "$LOG"

# Per-file worker: plain wget (no --continue), md5 + gzip -t with delete-and-retry
download_one_file() {
  local cohort="$1" sample_key="$2" run_acc="$3" url="$4" expected_md5="$5"
  local run_dir="$FASTQ_DIR/$run_acc"
  mkdir -p "$run_dir"
  local fname
  fname=$(basename "$url")
  local dest="$run_dir/$fname"

  # Normalise URL (ENA fastq_ftp is bare host/path -> prefix https://)
  local full_url="$url"
  case "$full_url" in
    https://*|http://*|ftp://*) : ;;
    *) full_url="https://${full_url}" ;;
  esac

  # idempotent skip: existing file passes md5 + gzip -t
  if [[ -s "$dest" ]]; then
    local ok_md5=1 ok_gz=1
    if [[ -n "$expected_md5" ]]; then
      local actual_md5
      actual_md5=$(md5sum "$dest" 2>/dev/null | awk '{print $1}')
      [[ "$actual_md5" == "$expected_md5" ]] || ok_md5=0
    fi
    gzip -t "$dest" 2>/dev/null || ok_gz=0
    if (( ok_md5 == 1 && ok_gz == 1 )); then
      printf '%s\t%s\t%s\t%s\tskip_ok\n' \
        "$cohort" "$sample_key" "$run_acc" "$fname" >> "$STATUS_TSV"
      echo "[$(date +%T)] [$cohort][$run_acc] skip (md5+gzip ok): $fname" >> "$LOG"
      return 0
    fi
    echo "[$(date +%T)] [$cohort][$run_acc] removing bad file: $fname (md5_ok=$ok_md5 gz_ok=$ok_gz)" >> "$LOG"
    rm -f "$dest"
  fi

  local try=0
  while (( try < MAX_TRIES )); do
    try=$((try + 1))
    # Plain wget -O (no --continue). Delete partial before retry.
    if wget -q --tries=2 --timeout=180 -O "$dest" "$full_url"; then
      # md5 check
      if [[ -n "$expected_md5" ]]; then
        local got
        got=$(md5sum "$dest" | awk '{print $1}')
        if [[ "$got" != "$expected_md5" ]]; then
          echo "[$(date +%T)] [$cohort][$run_acc] try=$try md5 mismatch $fname got=$got exp=$expected_md5" >> "$LOG"
          rm -f "$dest"
          sleep $((5 * try)); continue
        fi
      fi
      # gzip integrity
      if ! gzip -t "$dest" 2>>"$LOG"; then
        echo "[$(date +%T)] [$cohort][$run_acc] try=$try gzip -t FAIL $fname" >> "$LOG"
        rm -f "$dest"
        sleep $((5 * try)); continue
      fi
      printf '%s\t%s\t%s\t%s\tok_try%d\n' \
        "$cohort" "$sample_key" "$run_acc" "$fname" "$try" >> "$STATUS_TSV"
      echo "[$(date +%T)] [$cohort][$run_acc] ok try=$try $fname" >> "$LOG"
      return 0
    fi
    echo "[$(date +%T)] [$cohort][$run_acc] try=$try wget FAIL $fname" >> "$LOG"
    rm -f "$dest"
    sleep $((5 * try))
  done

  printf '%s\t%s\t%s\t%s\tFAIL\n' \
    "$cohort" "$sample_key" "$run_acc" "$fname" >> "$STATUS_TSV"
  echo "[$(date +%T)] [$cohort][$run_acc] PERMANENT FAIL $fname after $MAX_TRIES tries" >> "$LOG"
  return 1
}
export -f download_one_file
export FASTQ_DIR STATUS_TSV LOG MAX_TRIES

# Reset status file for this run
: > "$STATUS_TSV"
printf 'cohort\tsample_key\trun_accession\tfile\tstatus\n' > "${STATUS_TSV}.header"

# Explode manifest -> one line per file
TMP_TASKS=$(mktemp)
trap 'rm -f "$TMP_TASKS"' EXIT
awk -F'\t' -v c="$COHORT" '
  {
    n_url = split($3, urls, ";");
    n_md5 = split($4, md5s, ";");
    for (i=1; i<=n_url; i++) {
      m = (i <= n_md5) ? md5s[i] : "";
      printf "%s\t%s\t%s\t%s\t%s\n", c, $1, $2, urls[i], m;
    }
  }' "$MANIFEST" > "$TMP_TASKS"

n_files=$(wc -l < "$TMP_TASKS")
echo "[$(date -Iseconds)] [$COHORT] files_to_check=$n_files par=$PAR" | tee -a "$LOG"

# CRITICAL: `while IFS=$'\t' read ... &` pattern. xargs -L1 would collapse tab-separated fields.
while IFS=$'\t' read -r c sk ra url md5; do
  [[ -z "$url" ]] && continue
  download_one_file "$c" "$sk" "$ra" "$url" "$md5" &
  while (( $(jobs -r | wc -l) >= PAR )); do wait -n; done
done < "$TMP_TASKS"
wait

# Tally outcomes
fail_count=$(awk -F'\t' '$5=="FAIL"' "$STATUS_TSV" | wc -l)
ok_count=$(awk -F'\t' '$5!="FAIL"' "$STATUS_TSV" | wc -l)
echo "[$(date -Iseconds)] [$COHORT] ok=$ok_count fail=$fail_count of $n_files" | tee -a "$LOG"

# Re-prepend header
{ cat "${STATUS_TSV}.header"; cat "$STATUS_TSV"; } > "${STATUS_TSV}.tmp" \
  && mv "${STATUS_TSV}.tmp" "$STATUS_TSV"
rm -f "${STATUS_TSV}.header"

if (( fail_count > 0 )); then
  touch "$FLAGS_DIR/${COHORT}_DOWNLOAD_FAIL.flag"
  echo "[$(date -Iseconds)] [$COHORT] DOWNLOAD FAIL flag set" | tee -a "$LOG"
  exit 1
fi

touch "$FLAGS_DIR/${COHORT}_DOWNLOAD_DONE.flag"
echo "[$(date -Iseconds)] [$COHORT] DOWNLOAD DONE" | tee -a "$LOG"
exit 0
