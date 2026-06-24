#!/usr/bin/env Rscript
# Stage v10 -- Discovery cross-cohort MaAsLin2 on MMUPHin-adjusted species CLR
# Formula: Disease ~ CaseCtrl + (1|Cohort) ; transform = NONE (input already CLR)
# Restricted to the 6 discovery cohorts.
suppressPackageStartupMessages({
  library(Maaslin2)
  library(data.table)
})

set.seed(42)

ROOT       <- "/home/kardokhk/work/Omics/analysis"
ADJ_TSV    <- file.path(ROOT, "analysis/stage_v9_batch/species_adjusted.tsv")
META_TSV   <- file.path(ROOT, "analysis/stage_v9_batch/union_sample_metadata.tsv")
OUT_DIR    <- file.path(ROOT, "analysis/stage_v10/discovery_maaslin")
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

DISCOVERY  <- c("YACHIDA_CRC_2019","ERAWIJANTARI_GASTRIC_CANCER_2020",
                "FRANZOSA_IBD_2019","iHMP_IBDMDB_2019",
                "MARS_IBS_2020","WANG_ESRD_2020")

# --- Load ---
adj  <- fread(ADJ_TSV, sep="\t", header=TRUE, data.table=FALSE,
              colClasses=list(character=1))
rownames(adj) <- adj[[1]]; adj[[1]] <- NULL
meta <- fread(META_TSV, sep="\t", header=TRUE, data.table=FALSE,
              colClasses="character")
rownames(meta) <- meta$Sample

# Restrict to discovery samples present in matrix
meta_d <- meta[meta$Cohort %in% DISCOVERY, , drop=FALSE]
keep   <- intersect(colnames(adj), meta_d$Sample)
meta_d <- meta_d[keep, , drop=FALSE]
adj_d  <- adj[, keep, drop=FALSE]

stopifnot(all(meta_d$CaseCtrl %in% c("Case","Control")))
meta_d$CaseCtrl <- factor(meta_d$CaseCtrl, levels=c("Control","Case"))
meta_d$Cohort   <- factor(meta_d$Cohort)

cat(sprintf("Discovery samples: %d  species: %d  cohorts: %d\n",
            ncol(adj_d), nrow(adj_d), length(unique(meta_d$Cohort))))
cat(" per cohort:\n"); print(table(meta_d$Cohort, meta_d$CaseCtrl))

# --- CLR transform (pseudocount 1e-6) on the MMUPHin-adjusted matrix ---
# Adjusted matrix may contain small negative values from MMUPHin; clip to 0 first
mat <- as.matrix(adj_d)
mat[mat < 0] <- 0
pc  <- 1e-6
clr_row <- function(x) { lx <- log(x + pc); lx - mean(lx) }
# CLR is per-sample (column)
clr_mat <- apply(mat, 2, clr_row)
rownames(clr_mat) <- rownames(mat)

cat(sprintf("CLR matrix: %d species x %d samples; range [%.3f, %.3f]\n",
            nrow(clr_mat), ncol(clr_mat), min(clr_mat), max(clr_mat)))

# MaAsLin2 expects samples as rows for the feature matrix
feat <- t(clr_mat)              # samples x features
mdf  <- meta_d[rownames(feat), , drop=FALSE]

fit <- Maaslin2(
  input_data       = feat,
  input_metadata   = mdf,
  output           = OUT_DIR,
  fixed_effects    = c("CaseCtrl"),
  random_effects   = c("Cohort"),
  reference        = c("CaseCtrl,Control"),
  normalization    = "NONE",
  transform        = "NONE",
  analysis_method  = "LM",
  min_abundance    = 0,
  min_prevalence   = 0.10,
  max_significance = 0.25,    # report all; we filter at 0.05 ourselves
  cores            = 8,
  plot_heatmap     = FALSE,
  plot_scatter     = FALSE,
  standardize      = FALSE
)

# --- Output canonical files ---
# Maaslin2 writes all_results.tsv to OUT_DIR; copy into our expected file names
all_res_in <- file.path(OUT_DIR, "all_results.tsv")
if (!file.exists(all_res_in)) {
  stop("Maaslin2 did not emit all_results.tsv")
}
all_res <- fread(all_res_in, sep="\t", header=TRUE, data.table=FALSE)
cat(sprintf("MaAsLin2 emitted %d feature x covariate rows.\n", nrow(all_res)))

# Filter to CaseCtrl Case rows (vs Control reference)
cc <- all_res[all_res$metadata == "CaseCtrl" & all_res$value == "Case", , drop=FALSE]
cc <- cc[order(cc$qval), ]
fwrite(cc, file.path(OUT_DIR, "casectrl_all.tsv"), sep="\t")
sig <- cc[cc$qval <= 0.05 & cc$coef < 0, , drop=FALSE]
fwrite(sig, file.path(OUT_DIR, "significant_FDR05.tsv"), sep="\t")
cat(sprintf("FDR<=0.05 case-depleted (coef<0): %d species\n", nrow(sig)))

# Save the species-only list with prevalence info
# Build prevalence lookup, sanitizing rownames the same way MaAsLin2 does
prev <- rowMeans(mat > 0)
sanitize <- function(x) gsub("[^A-Za-z0-9_]", ".", x)
san_rn   <- sanitize(rownames(mat))
prev_san <- setNames(as.numeric(prev), san_rn)
orig_san <- setNames(rownames(mat), san_rn)

species_clean <- orig_san[sig$feature]
species_clean[is.na(species_clean)] <- sig$feature[is.na(species_clean)]
prev_vec <- prev_san[sig$feature]
prev_vec[is.na(prev_vec)] <- NA_real_

# N.not.zero column may be absent in some Maaslin2 versions -> guard
nstudies <- if ("N.not.zero" %in% colnames(sig)) sig$N.not.zero else sig$N

core <- data.frame(species=as.character(species_clean),
                   coef=sig$coef, stderr=sig$stderr, q=sig$qval,
                   n_studies=nstudies,
                   prevalence_overall=as.numeric(prev_vec),
                   stringsAsFactors=FALSE)
fwrite(core, file.path(ROOT, "analysis/stage_v10/discovery_core.tsv"), sep="\t")
cat("Wrote discovery_core.tsv\n")
