#!/usr/bin/env bash
# Detached driver: runs the orchestrator to completion, then the finalizer.
# Invoked via nohup ... & disown so it survives session end (reparented to PPID=1).
set -Eeuo pipefail
COH=/home/kardokhk/work/Omics/analysis/analysis/stage_v13/new_cohorts/LI_ESRD_2023
DLOG=$COH/orchestrator.out
{
  echo "[$(date +%F_%T)] detached driver started (PID $$, PPID $PPID)"
  bash "$COH/run_li.sh" || echo "[$(date +%F_%T)] run_li.sh exited non-zero (continuing to finalize)"
  echo "[$(date +%F_%T)] orchestrator done; starting finalizer"
  bash "$COH/finalize_li.sh" || { echo "[$(date +%F_%T)] finalize_li.sh failed"; echo "finalizer error" > "$COH/FAILED.flag"; }
  echo "[$(date +%F_%T)] detached driver complete"
} >> "$DLOG" 2>&1
