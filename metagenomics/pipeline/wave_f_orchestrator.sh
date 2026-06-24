#!/usr/bin/env bash
# ============================================================================
# Wave F orchestrator: download + Stage 0-2 preprocessing for 3 new external
# validation cohorts (HEQ_CD_2017, IMSMS_MS_2022, ZHUF_SCZ_2020).
#
# IDEMPOTENT — skips any cohort that already has its PROCESSED_DONE flag.
# RESILIENT — a failure in one cohort does not halt the queue.
#
# Launch (from project root):
#   nohup setsid bash metagenomics/pipeline/wave_f_orchestrator.sh \
#         > metagenomics/processed/wave_f_orchestrator.log 2>&1 < /dev/null &
#   echo $! > metagenomics/processed/wave_f.pid
#   disown
#
# Monitor:
#   tail -f metagenomics/processed/wave_f_progress.log
#   tail -f metagenomics/processed/wave_f_orchestrator.log
#
# Flag conventions:
#   raw_metagenomics/flags/${COHORT}_DOWNLOAD_DONE.flag   download phase
#   processed/flags/${COHORT}_DOWNLOADED.flag             alias (for plan-doc spec)
#   processed/flags/${COHORT}_PROCESSED_DONE.flag         Stage 0-2 done
#   processed/flags/${COHORT}_FAILED.flag                 cohort failed
#   processed/flags/WAVE_F.DONE                            all 3 attempted
#
# Emergency stop (pkill kit):
#   pkill -f wave_f; pkill -f download_wave_f; pkill -f xargs; pkill -f wget; \
#     pkill -f fastp; pkill -f bowtie2; pkill -f metaphlan; pkill -f kraken2; \
#     pkill -f bracken
# ============================================================================

set -uo pipefail

ROOT="/home/kardokhk/work/Omics/analysis/metagenomics"
PIPE="$ROOT/pipeline"
RAW_FLAGS="$ROOT/raw_metagenomics/flags"
OUT_FLAGS="$ROOT/processed/flags"
PROGRESS="$ROOT/processed/wave_f_progress.log"

mkdir -p "$RAW_FLAGS" "$OUT_FLAGS" "$(dirname "$PROGRESS")"

# Conda env activation (matches existing pipeline/config.sh convention)
CONDA_SH="$HOME/mambaforge/etc/profile.d/conda.sh"
# shellcheck disable=SC1090
[[ -f "$CONDA_SH" ]] && source "$CONDA_SH"

log() { printf '[%s] %s\n' "$(date -Iseconds)" "$*" | tee -a "$PROGRESS"; }

# Resource cap (project default: 30 threads)
export MAX_THREADS=30
# Download parallelism per cohort
export PAR="${PAR:-4}"
# Raw-fastq retention (0 = delete after Stage 0-2 success; default)
export KEEP_RAW="${KEEP_RAW:-0}"

COHORTS=(HEQ_CD_2017 IMSMS_MS_2022 ZHUF_SCZ_2020)

run_cohort() {
  local cohort="$1"
  log "=== START $cohort ==="

  # IDEMPOTENT: skip if already processed
  if [[ -f "$OUT_FLAGS/${cohort}_PROCESSED_DONE.flag" ]]; then
    log "[$cohort] already has PROCESSED_DONE flag; skipping"
    return 0
  fi

  # 1. Download
  if [[ -f "$RAW_FLAGS/${cohort}_DOWNLOAD_DONE.flag" ]]; then
    log "[$cohort] download already done; skipping download"
  else
    log "[$cohort] launching download_wave_f.sh"
    COHORT="$cohort" PAR="$PAR" bash "$PIPE/download_wave_f.sh" \
      || { log "[$cohort] DOWNLOAD FAILED"; touch "$OUT_FLAGS/${cohort}_FAILED.flag"; return 1; }
  fi
  # Plan-doc-spec alias flag
  touch "$OUT_FLAGS/${cohort}_DOWNLOADED.flag"

  # 2. Stage 0-2 via canonical process_study.sh
  log "[$cohort] launching process_study.sh"
  KEEP_RAW="$KEEP_RAW" bash "$PIPE/process_study.sh" "$cohort" \
    || { log "[$cohort] PROCESS FAILED"; touch "$OUT_FLAGS/${cohort}_FAILED.flag"; return 1; }

  # 3. Verify outputs and write success flag
  local n_manifest n_mpa n_brk
  n_manifest=$(wc -l < "$ROOT/processed/$cohort/manifest.tsv" 2>/dev/null || echo 0)
  n_mpa=$(ls "$ROOT/processed/$cohort/metaphlan4"/*.mpa4.tsv 2>/dev/null | wc -l)
  n_brk=$(ls "$ROOT/processed/$cohort/bracken"/*.bracken.species.tsv 2>/dev/null | wc -l)
  log "[$cohort] manifest=$n_manifest mpa4=$n_mpa bracken=$n_brk"

  if (( n_mpa >= n_manifest && n_brk >= n_manifest && n_manifest > 0 )); then
    touch "$OUT_FLAGS/${cohort}_PROCESSED_DONE.flag"
    log "[$cohort] PROCESSED_DONE flag set"
  else
    log "[$cohort] INCOMPLETE outputs"
    touch "$OUT_FLAGS/${cohort}_FAILED.flag"
    return 1
  fi
}

log "===== Wave F orchestrator START (cohorts: ${COHORTS[*]}) ====="
overall_ok=1
for c in "${COHORTS[@]}"; do
  run_cohort "$c" || overall_ok=0
done
log "===== Wave F orchestrator END (overall_ok=$overall_ok) ====="

touch "$OUT_FLAGS/WAVE_F.DONE"
exit 0
