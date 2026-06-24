#!/usr/bin/env bash
# Stage 6 driver — Spearman + partial Spearman networks per cohort × Study.Group + pooled.
# Idempotent: re-running overwrites all outputs, summary, and DONE flag.
set -euo pipefail

ROOT="/home/kardokhk/work/Omics/analysis"
SCRIPT="${ROOT}/metagenomics/pipeline/stage6/build_networks.py"
OUT_ROOT="${ROOT}/analysis/stage6_networks"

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

SUMMARY="${OUT_ROOT}/stage6_summary.tsv"
echo -e "study\tmethod\tstratum\tn_samples_input\tn_samples_used\tn_dropped_covar_missing\tn_species\tn_metabolites\tn_pairs_tested\tedges_pos_fdr05\tedges_neg_fdr05\tedges_pos_fdr10\tedges_neg_fdr10" > "${SUMMARY}"

for s in "${STUDIES[@]}"; do
  echo ">>> Stage 6: ${s}"
  python "${SCRIPT}" "${s}"
  # Append per-cohort network_summary (skip header) into the master summary
  tail -n +2 "${OUT_ROOT}/${s}/network_summary.tsv" >> "${SUMMARY}"
done

date -u +"%Y-%m-%dT%H:%M:%SZ" > "${OUT_ROOT}/STAGE6.DONE"
echo "Stage 6 complete. Summary: ${SUMMARY}"
