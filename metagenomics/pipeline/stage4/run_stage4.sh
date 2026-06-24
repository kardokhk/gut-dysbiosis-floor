#!/usr/bin/env bash
# Stage 4 — feature filtering driver. Idempotent.
set -euo pipefail

REPO=/home/kardokhk/work/Omics/analysis
STAGE=$REPO/metagenomics/pipeline/stage4

source /home/kardokhk/mambaforge/etc/profile.d/conda.sh
conda activate dna_diffusion

echo "[stage4] step 1 — paired feature matrices"
python3 "$STAGE/build_paired_matrices.py"

echo "[stage4] steps 4a + 4c + 4b — quality + CV + redundancy filters"
python3 "$STAGE/filter_4a_4c_4b.py"

echo "[stage4] step 4d — ANCOM-BC2 input scaffold (run not invoked)"
python3 "$STAGE/scaffold_4d_ancom.py"

echo "[stage4] DONE"
