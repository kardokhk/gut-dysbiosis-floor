#!/usr/bin/env bash
# ============================================================================
# Wave C orchestrator: download + Stage 0-2 preprocessing for 3 external
# validation cohorts (ZELLER_CRC_2014, WALLEN_PD_2022, KARLSSON_T2D_2013).
#
# IDEMPOTENT — skips any cohort that already has its STAGE2 DONE flag.
# RESILIENT — a failure in one cohort does not halt the queue.
#
# Launch (from project root):
#   nohup bash metagenomics/pipeline/wave_c_orchestrator.sh \
#         > metagenomics/processed/wave_c_orchestrator.log 2>&1 &
#
# Monitor:
#   tail -f metagenomics/processed/wave_c_progress.log
#   tail -f metagenomics/processed/wave_c_orchestrator.log
#
# Flag conventions (per project conventions):
#   raw_metagenomics/flags/${COHORT}_DOWNLOAD_DONE.flag   (download phase)
#   processed/flags/${COHORT}_PROCESSED_DONE.flag         (Stage 0-2 done)
#   processed/flags/${COHORT}_FAILED.flag                 (cohort failed)
#   processed/flags/WAVE_C.DONE                            (all 3 attempted)
# ============================================================================

set -uo pipefail

ROOT="/home/kardokhk/work/Omics/analysis/metagenomics"
PIPE="$ROOT/pipeline"
RAW_FLAGS="$ROOT/raw_metagenomics/flags"
OUT_FLAGS="$ROOT/processed/flags"
PROGRESS="$ROOT/processed/wave_c_progress.log"

mkdir -p "$RAW_FLAGS" "$OUT_FLAGS" "$(dirname "$PROGRESS")"

# Conda env activation (matches existing pipeline/config.sh convention)
CONDA_SH="$HOME/mambaforge/etc/profile.d/conda.sh"
# shellcheck disable=SC1090
[[ -f "$CONDA_SH" ]] && source "$CONDA_SH"

log() { printf '[%s] %s\n' "$(date -Iseconds)" "$*" | tee -a "$PROGRESS"; }

# Resource cap (project default: 30 threads)
export MAX_THREADS=30
# Download parallelism per cohort (modest to avoid saturating ENA rate-limit)
export PAR="${PAR:-4}"

COHORTS=(ZELLER_CRC_2014 WALLEN_PD_2022 KARLSSON_T2D_2013)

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
    log "[$cohort] launching download"
    COHORT="$cohort" PAR="$PAR" bash "$PIPE/download_wave_c.sh" \
      || { log "[$cohort] DOWNLOAD FAILED"; touch "$OUT_FLAGS/${cohort}_FAILED.flag"; return 1; }
  fi

  # 2. Stage 0-2 via canonical process_study.sh
  log "[$cohort] launching process_study.sh"
  bash "$PIPE/process_study.sh" "$cohort" \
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

log "===== Wave C orchestrator START (cohorts: ${COHORTS[*]}) ====="
overall_ok=1
for c in "${COHORTS[@]}"; do
  run_cohort "$c" || overall_ok=0
done
log "===== Wave C orchestrator END (overall_ok=$overall_ok) ====="

touch "$OUT_FLAGS/WAVE_C.DONE"
exit 0
