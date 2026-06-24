#!/usr/bin/env bash
# Stage 7 driver — Leiden communities + degree-keystones + jackknife stability per network.
# Idempotent.
set -euo pipefail

ROOT="/home/kardokhk/work/Omics/analysis"
SCRIPT="${ROOT}/metagenomics/pipeline/stage7/keystone_id.py"
OUT_ROOT="${ROOT}/analysis/stage7_keystones"

source /home/kardokhk/mambaforge/etc/profile.d/conda.sh
conda activate dna_diffusion

mkdir -p "${OUT_ROOT}"

STUDIES=(
  YACHIDA_CRC_2019
  ERAWIJANTARI_GASTRIC_CANCER_2020
  FRANZOSA_IBD_2019
  iHMP_IBDMDB_2019
  MARS_IBS_2020
  WANG_ESRD_2020
)

SUMMARY="${OUT_ROOT}/stage7_summary.tsv"
echo -e "study\ttrack\tstratum\tn_nodes\tn_species\tn_metabolites\tn_edges\tn_pos_edges\tn_neg_edges\tn_communities\tmodularity\tdensity\tn_keystone_species\tn_keystone_metabolites\tmedian_jackknife_stability" > "${SUMMARY}"

for s in "${STUDIES[@]}"; do
  echo ">>> Stage 7: ${s}"
  python "${SCRIPT}" "${s}"
  tail -n +2 "${OUT_ROOT}/${s}/cohort_summary.tsv" >> "${SUMMARY}"
done

date -u +"%Y-%m-%dT%H:%M:%SZ" > "${OUT_ROOT}/STAGE7.DONE"
echo "Stage 7 complete. Summary: ${SUMMARY}"
