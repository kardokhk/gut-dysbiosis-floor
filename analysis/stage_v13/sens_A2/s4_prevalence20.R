#!/usr/bin/env Rscript
# S4a -- Re-run the discovery MaAsLin2 DA at a STRICTER 20% prevalence floor
# (primary = 10%). Identical model otherwise: MMUPHin-adjusted CLR,
# Disease ~ CaseCtrl + (1|Cohort), transform=NONE, on 6 discovery cohorts.
# Report core count (q<=0.05 & coef<0) vs the primary 142.
suppressPackageStartupMessages({ library(Maaslin2); library(data.table) })
set.seed(42)
ROOT     <- "/home/kardokhk/work/Omics/analysis"
ADJ_TSV  <- file.path(ROOT, "analysis/stage_v9_batch/species_adjusted.tsv")
META_TSV <- file.path(ROOT, "analysis/stage_v9_batch/union_sample_metadata.tsv")
OUT_DIR  <- file.path(ROOT, "analysis/stage_v13/sens_A2/maaslin_prev20")
dir.create(OUT_DIR, showWarnings=FALSE, recursive=TRUE)
DISCOVERY <- c("YACHIDA_CRC_2019","ERAWIJANTARI_GASTRIC_CANCER_2020",
               "FRANZOSA_IBD_2019","iHMP_IBDMDB_2019","MARS_IBS_2020","WANG_ESRD_2020")

adj  <- fread(ADJ_TSV, sep="\t", header=TRUE, data.table=FALSE, colClasses=list(character=1))
rownames(adj) <- adj[[1]]; adj[[1]] <- NULL
meta <- fread(META_TSV, sep="\t", header=TRUE, data.table=FALSE, colClasses="character")
rownames(meta) <- meta$Sample
meta_d <- meta[meta$Cohort %in% DISCOVERY, , drop=FALSE]
keep   <- intersect(colnames(adj), meta_d$Sample)
meta_d <- meta_d[keep, , drop=FALSE]; adj_d <- adj[, keep, drop=FALSE]
meta_d$CaseCtrl <- factor(meta_d$CaseCtrl, levels=c("Control","Case"))
meta_d$Cohort   <- factor(meta_d$Cohort)

mat <- as.matrix(adj_d); mat[mat<0] <- 0; pc <- 1e-6
clr_row <- function(x){ lx <- log(x+pc); lx - mean(lx) }
clr_mat <- apply(mat, 2, clr_row); rownames(clr_mat) <- rownames(mat)
feat <- t(clr_mat); mdf <- meta_d[rownames(feat), , drop=FALSE]

# prevalence on raw (pre-clip) adjusted matrix, matching primary script
prev <- rowMeans(mat > 0)
cat(sprintf("Species with prev>=10%%: %d ; prev>=20%%: %d (of %d)\n",
            sum(prev>=0.10), sum(prev>=0.20), length(prev)))

fit <- Maaslin2(input_data=feat, input_metadata=mdf, output=OUT_DIR,
  fixed_effects=c("CaseCtrl"), random_effects=c("Cohort"),
  reference=c("CaseCtrl,Control"), normalization="NONE", transform="NONE",
  analysis_method="LM", min_abundance=0, min_prevalence=0.20,
  max_significance=0.25, cores=8, plot_heatmap=FALSE, plot_scatter=FALSE,
  standardize=FALSE)

all_res <- fread(file.path(OUT_DIR,"all_results.tsv"), sep="\t", header=TRUE, data.table=FALSE)
cc <- all_res[all_res$metadata=="CaseCtrl" & all_res$value=="Case", , drop=FALSE]
cc <- cc[order(cc$qval), ]
sig <- cc[cc$qval<=0.05 & cc$coef<0, , drop=FALSE]
cat(sprintf("\n=== PREV>=20%% DISCOVERY CORE: %d species (q<=0.05 & coef<0) ===\n", nrow(sig)))
fwrite(cc,  file.path(OUT_DIR,"casectrl_all.tsv"), sep="\t")
fwrite(sig, file.path(OUT_DIR,"significant_FDR05.tsv"), sep="\t")

# overlap vs primary 142 core
san <- function(x) gsub("[^A-Za-z0-9_]",".",x)
core142 <- fread(file.path(ROOT,"analysis/stage_v10/discovery_core.tsv"),
                 sep="\t", header=TRUE, data.table=FALSE)
core142_san <- san(as.character(core142$species))
sig_san <- sig$feature   # maaslin already sanitizes feature names
n_overlap <- length(intersect(core142_san, sig_san))
cat(sprintf("Overlap of prev20 core with primary 142 core: %d\n", n_overlap))
cat(sprintf("Primary 142 core species retained at prev>=20%% floor: %d / 142\n", n_overlap))

# how many of the 142 are even *testable* at 20% prev
core142_prev <- prev[match(san(names(prev)), core142_san)]
prev_for_core <- prev[ san(rownames(mat)) %in% core142_san ]
cat(sprintf("Of 142 core species, %d have prev>=20%% (rest dropped by floor)\n",
            sum(prev[ san(rownames(mat)) %in% core142_san ] >= 0.20)))

# nucleus retention
nuc <- fread(file.path(ROOT,"analysis/stage_v10/nucleus_kspecies.tsv"),
             sep="\t", header=TRUE, data.table=FALSE)
nuc_san <- san(as.character(nuc$species))
cat(sprintf("Nucleus (12) species in prev20 core: %d / 12\n",
            length(intersect(nuc_san, sig_san))))
writeLines(as.character(length(intersect(nuc_san, sig_san))),
           file.path(OUT_DIR,"nucleus_retained.txt"))
cat("DONE S4a prev20\n")
