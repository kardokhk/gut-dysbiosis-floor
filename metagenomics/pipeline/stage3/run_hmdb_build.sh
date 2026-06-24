#!/usr/bin/env bash
# Download HMDB 5.0 metabolites zip (via Wayback Machine, since hmdb.ca is
# behind a Cloudflare JS challenge) + parse to taxonomy TSV.
# Writes metabolomics/harmonised/reference/hmdb_5.0_taxonomy.tsv on success,
# touches flags/HMDB_PARSE_DONE.flag (or _FAILED.flag).
set -uo pipefail

REPO=/home/kardokhk/work/Omics/analysis
REF=$REPO/metabolomics/harmonised/reference
LOG=$REF/hmdb_build.log
FLAG_DIR=$REPO/metagenomics/processed/flags
ZIP=$REF/hmdb_metabolites.zip
PART=$REF/hmdb_metabolites.zip.part
XML=$REF/hmdb_metabolites.xml
OUT=$REF/hmdb_5.0_taxonomy.tsv
URL="https://web.archive.org/web/20260212044226if_/https://hmdb.ca/system/downloads/current/hmdb_metabolites.zip"
EXPECTED_SIZE=953913010
UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126"

mkdir -p "$REF" "$FLAG_DIR"

write_failed() {
  touch "$FLAG_DIR/HMDB_PARSE_FAILED.flag"
}
trap 'write_failed' ERR

source /home/kardokhk/mambaforge/etc/profile.d/conda.sh
conda activate mpa

exec >"$LOG" 2>&1

echo "[$(date -Iseconds)] HMDB build start"

# Download with resume + retry loop. Wayback Machine sometimes resets the
# stream mid-transfer; -C - lets curl pick up where it left off.
if [[ ! -s "$ZIP" ]]; then
  attempts=0
  max_attempts=12
  while true; do
    attempts=$((attempts + 1))
    echo "  download attempt $attempts (current part: $(du -h "$PART" 2>/dev/null | cut -f1 || echo 0))"
    curl_code=0
    curl -L --http1.1 -C - -A "$UA" \
      --retry 5 --retry-delay 15 --retry-all-errors \
      --connect-timeout 60 --max-time 3600 \
      --speed-time 30 --speed-limit 10240 \
      -o "$PART" "$URL" || curl_code=$?
    sz=$(stat -c%s "$PART" 2>/dev/null || echo 0)
    echo "  attempt $attempts → exit=$curl_code, part_size=$sz / $EXPECTED_SIZE"
    if [[ "$sz" == "$EXPECTED_SIZE" ]]; then
      mv "$PART" "$ZIP"
      break
    fi
    if (( attempts >= max_attempts )); then
      echo "  giving up after $attempts attempts"
      write_failed
      exit 1
    fi
    sleep 30
  done
else
  echo "  reuse cached zip ($(du -h "$ZIP" | cut -f1))"
fi

echo "  unzip"
cd "$REF"
unzip -o "$ZIP" >/dev/null
echo "  XML size: $(du -h "$XML" | cut -f1)"

echo "  parse"
python3 "$REPO/metagenomics/pipeline/stage3/parse_hmdb.py" "$XML" "$OUT"
rows=$(wc -l < "$OUT")
echo "  rows incl header: $rows"

if (( rows < 100 )); then
  echo "  parse produced too few rows — failing"
  write_failed
  exit 1
fi

# Cleanup huge XML once parsed; keep the zip as reproducibility cache.
rm -f "$XML"
echo "  XML deleted (zip retained for reproducibility)"

touch "$FLAG_DIR/HMDB_PARSE_DONE.flag"
echo "[$(date -Iseconds)] HMDB build OK"
