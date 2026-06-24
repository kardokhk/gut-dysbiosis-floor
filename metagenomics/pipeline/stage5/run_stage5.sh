#!/usr/bin/env bash
# Stage 5 driver — CLR (microbiome) and KNN-impute+z-score (metabolome), per cohort.
# Idempotent: re-running overwrites outputs and the summary tsv.
set -euo pipefail

ROOT="/home/kardokhk/work/Omics/analysis"
SCRIPT="${ROOT}/metagenomics/pipeline/stage5/transform_cohort.py"
OUT_ROOT="${ROOT}/analysis/stage5_transformed"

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

SUMMARY="${OUT_ROOT}/stage5_summary.tsv"
echo -e "study\tn_samples\tn_strata\tn_species\tn_species_sgb\tn_metabolites\tn_metab_imputed_cells\tn_metab_constant_zeroed" > "${SUMMARY}"

for s in "${STUDIES[@]}"; do
  echo ">>> Stage 5: ${s}"
  python "${SCRIPT}" "${s}"
  python - <<PY >> "${SUMMARY}"
import pandas as pd
from pathlib import Path
log = pd.read_csv("${OUT_ROOT}/${s}/transformation_log.tsv", sep="\t")
sp = pd.read_csv("${OUT_ROOT}/${s}/species_clr.tsv", sep="\t", index_col=0)
sgb = pd.read_csv("${OUT_ROOT}/${s}/species_sgb_clr.tsv", sep="\t", index_col=0)
mb = pd.read_csv("${OUT_ROOT}/${s}/metabolites_knn_zscore.tsv", sep="\t", index_col=0)
n_strata = log.loc[log["matrix"]=="species","stratum"].nunique()
imp = int(log.loc[log["matrix"]=="metabolites","n_imputed_cells"].sum())
con = int(log.loc[log["matrix"]=="metabolites","n_constant_features_zeroed"].sum())
print(f"${s}\t{sp.shape[0]}\t{n_strata}\t{sp.shape[1]}\t{sgb.shape[1]}\t{mb.shape[1]}\t{imp}\t{con}")
PY
done

date -u +"%Y-%m-%dT%H:%M:%SZ" > "${OUT_ROOT}/STAGE5.DONE"
echo "Stage 5 complete. Summary: ${SUMMARY}"
