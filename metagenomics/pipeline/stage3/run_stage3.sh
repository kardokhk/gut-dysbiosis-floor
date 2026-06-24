#!/usr/bin/env bash
# Stage 3 — metabolite harmonisation driver. Idempotent.
#
# Order:
#   1. Ensure HMDB 5.0 taxonomy reference is built (skip if DONE flag exists).
#   2. Sample alignment audit.
#   3. Per-cohort harmonised tables.
#   4. Cross-cohort master compound index.
#
# Re-runs from scratch with: rm flags/HMDB_PARSE_DONE.flag && rm -rf
# metabolomics/harmonised/{YACHIDA*,ERA*,FRA*,iHMP*,MARS*,WANG*,master}.
set -euo pipefail

REPO=/home/kardokhk/work/Omics/analysis
STAGE=$REPO/metagenomics/pipeline/stage3
FLAG_DIR=$REPO/metagenomics/processed/flags

source /home/kardokhk/mambaforge/etc/profile.d/conda.sh
conda activate mpa

if [[ -f "$FLAG_DIR/HMDB_PARSE_DONE.flag" ]]; then
  echo "[stage3] HMDB taxonomy ready — skipping build"
else
  echo "[stage3] Building HMDB 5.0 taxonomy reference (this can take 15–60 min)"
  bash "$STAGE/run_hmdb_build.sh"
fi

echo "[stage3] Sample alignment"
python3 "$STAGE/sample_alignment.py"

echo "[stage3] Per-cohort harmonisation"
python3 "$STAGE/harmonise_metabolites.py"

echo "[stage3] Cross-cohort master index"
python3 "$STAGE/build_master_index.py"

echo "[stage3] DONE"
