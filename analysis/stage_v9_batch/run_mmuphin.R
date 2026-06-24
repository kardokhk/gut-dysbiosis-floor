#!/usr/bin/env Rscript
# MMUPHin adjust_batch + lm_meta on the union 13-cohort species rel-abundance.
suppressPackageStartupMessages({
  library(MMUPHin)
  library(data.table)
})

OUT <- "/home/kardokhk/work/Omics/analysis/analysis/stage_v9_batch"

cat("Loading union matrix...\n")
mat <- as.matrix(fread(file.path(OUT, "union_species_relabund.tsv")),
                 rownames = 1)
storage.mode(mat) <- "double"
cat("matrix:", nrow(mat), "species x", ncol(mat), "samples\n")

meta <- fread(file.path(OUT, "union_sample_metadata.tsv"),
              colClasses = list(character = c("Sample")))
meta <- as.data.frame(meta)
rownames(meta) <- meta$Sample
# subset metadata to matrix columns and order
common <- intersect(colnames(mat), meta$Sample)
mat <- mat[, common]
meta <- meta[common, ]
stopifnot(all(colnames(mat) == meta$Sample))

# Binary disease indicator (Case=1, Control=0, Other excluded)
meta$is_case <- ifelse(meta$CaseCtrl == "Case", 1L,
                        ifelse(meta$CaseCtrl == "Control", 0L, NA_integer_))
meta$Cohort <- factor(meta$Cohort)

cat("Cohorts:\n"); print(table(meta$Cohort))

# Filter zero-everywhere species
keep <- rowSums(mat) > 0
mat <- mat[keep, ]
cat("Non-zero species:", nrow(mat), "\n")

# Renormalize each sample to sum 1 (defensive)
csum <- colSums(mat)
csum[csum == 0] <- 1
mat <- sweep(mat, 2, csum, "/")

# --- adjust_batch ---
cat("\n=== adjust_batch ===\n")
# MMUPHin adjust_batch requires no missing in covariate; impute NA -> 0 (treat as Other ctrl-like)
covar_df <- data.frame(is_case = ifelse(is.na(meta$is_case), 0, meta$is_case),
                       row.names = meta$Sample)

fit_ab <- adjust_batch(feature_abd = mat,
                       batch = "Cohort",
                       covariates = "is_case",
                       data = data.frame(Cohort = meta$Cohort,
                                         is_case = covar_df$is_case,
                                         row.names = meta$Sample),
                       control = list(verbose = TRUE, diagnostic_plot = NULL))
adj <- fit_ab$feature_abd_adj
cat("adjusted matrix:", dim(adj), "\n")
adj_df <- as.data.frame(adj)
adj_df$species_leaf <- rownames(adj)
adj_df <- adj_df[, c("species_leaf", setdiff(colnames(adj_df), "species_leaf"))]
fwrite(adj_df, file.path(OUT, "species_adjusted.tsv"), sep = "\t")
cat("Wrote species_adjusted.tsv\n")

# --- lm_meta on the discovery 6 cohorts only (Stage-8-style) ---
cat("\n=== lm_meta (discovery 6) ===\n")
DISC <- c("YACHIDA_CRC_2019","ERAWIJANTARI_GASTRIC_CANCER_2020","FRANZOSA_IBD_2019",
          "iHMP_IBDMDB_2019","MARS_IBS_2020","WANG_ESRD_2020")
disc_mask <- meta$Cohort %in% DISC & !is.na(meta$is_case)
mat_disc <- mat[, disc_mask, drop = FALSE]
meta_disc <- meta[disc_mask, ]
meta_disc$Cohort <- droplevels(factor(meta_disc$Cohort))
cat("discovery samples:", ncol(mat_disc), "across", nlevels(meta_disc$Cohort), "cohorts\n")

# lm_meta does adjust_batch + Maaslin2 + meta-analysis in one
fit_lm <- lm_meta(feature_abd = mat_disc,
                  batch = "Cohort",
                  exposure = "is_case",
                  data = data.frame(Cohort = meta_disc$Cohort,
                                    is_case = meta_disc$is_case,
                                    row.names = meta_disc$Sample),
                  control = list(verbose = TRUE,
                                  output = file.path(OUT, "lm_meta_out"),
                                  rma_method = "REML"))

meta_res <- fit_lm$meta_fits
fwrite(meta_res, file.path(OUT, "lm_meta_all_features.tsv"), sep = "\t")
cat("lm_meta features:", nrow(meta_res), "\n")
cat("Wrote lm_meta_all_features.tsv\n")
