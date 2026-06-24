#!/usr/bin/env bash
# Shared paths & resource caps for the metagenomics preprocessing pipeline.
# Source this at the top of every pipeline script.

set -Eeuo pipefail

export ROOT=/home/kardokhk/work/Omics/analysis/metagenomics
export RAW=$ROOT/raw_metagenomics/data
export OUT=$ROOT/processed
export REF=$ROOT/ref
export LOGS=$ROOT/logs
export FLAGS=$ROOT/flags
export PIPE=$ROOT/pipeline

# Max total threads we're allowed to use at any moment (user policy).
export MAX_THREADS=30

# Reference databases
export HUMAN_BT2_IDX=$REF/human_grch38/GRCh38_noalt_as/GRCh38_noalt_as
export KRAKEN2_DB=/home/kardokhk/work/Darja_Shotgun_Data/ref/kraken2_db
export MPA4_DB_DIR=/home/kardokhk/work/Darja_Shotgun_Data/ref/metaphlan4_db
export MPA4_INDEX=mpa_vJan25_CHOCOPhlAnSGB_202503

# Conda envs
export CONDA_SH=$HOME/mambaforge/etc/profile.d/conda.sh
# shellcheck disable=SC1090
source "$CONDA_SH"

# Per-stage concurrency (jobs x threads-per-job ≤ MAX_THREADS)
# fastp stage
export FASTP_JOBS=5       # 5 x 6 = 30
export FASTP_THREADS=6
# bowtie2 host-removal stage
export BT2_JOBS=4         # 4 x 7 = 28  (leave some headroom)
export BT2_THREADS=7
# MetaPhlAn4 stage
export MPA_JOBS=4         # 4 x 7 = 28
export MPA_THREADS=7
# Kraken2 stage — DB loaded via mmap, samples serial
export K2_THREADS=30

# Utility: echo with timestamp
log() { printf '[%s] %s\n' "$(date +%F_%T)" "$*"; }
export -f log
