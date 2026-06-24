#!/usr/bin/env bash
# Wrap process_study.sh so we always get a DONE or FAILED flag at the end.
# Usage: watcher.sh STUDY
set -u
source /home/kardokhk/work/Omics/analysis/metagenomics/pipeline/config.sh
STUDY=${1:?study required}
FLAG_OK=$FLAGS/${STUDY}_PROCESSED_DONE.flag
FLAG_FAIL=$FLAGS/${STUDY}_PROCESSED_FAILED.flag
rm -f "$FLAG_OK" "$FLAG_FAIL"

log "watcher starting $STUDY"
bash "$PIPE/process_study.sh" "$STUDY"
rc=$?
if [[ $rc -eq 0 ]]; then
  date > "$FLAG_OK"
  log "watcher: $STUDY SUCCESS"
else
  echo "exit=$rc at $(date)" > "$FLAG_FAIL"
  log "watcher: $STUDY FAILED (exit=$rc)"
fi
exit $rc
