# ANCOM-BC2 sensitivity pre-filter — Stage 4d
#
# Run inside an R env with: BiocManager::install(c('ANCOMBC','phyloseq','TreeSummarizedExperiment'))
#
# Usage:
#   Rscript run_ancom_bc2.R <COHORT_DIR>
# where <COHORT_DIR> is e.g. analysis/stage4_features/YACHIDA_CRC_2019/4d_ancom
#
# Reads inputs/{counts.tsv, metadata.tsv}; writes results/{ancombc2_results.tsv,
# log.txt}.
suppressPackageStartupMessages({
  library(ANCOMBC)
  library(phyloseq)
  library(TreeSummarizedExperiment)
})

args <- commandArgs(trailingOnly = TRUE)
cohort_dir <- args[1]
in_dir <- file.path(cohort_dir, 'inputs')
out_dir <- file.path(cohort_dir, 'results')
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

counts <- read.table(file.path(in_dir, 'counts.tsv'), header=TRUE, sep='\t',
                     row.names=1, check.names=FALSE)
metad  <- read.table(file.path(in_dir, 'metadata.tsv'), header=TRUE, sep='\t',
                     check.names=FALSE)
rownames(metad) <- metad$sample_id
metad <- metad[colnames(counts), , drop=FALSE]

# Build covariate formula from columns that have variation
fix_terms <- 'Study.Group'
for (c in c('Age','Sex','BMI','Antibiotics')) {
  vals <- metad[[c]]
  if (is.null(vals) || all(vals == '') || length(unique(na.omit(vals))) < 2) next
  fix_terms <- c(fix_terms, c)
}
fix_formula <- paste(fix_terms, collapse=' + ')
cat('Formula: ', fix_formula, '\n', file=file.path(out_dir, 'log.txt'))

tse <- TreeSummarizedExperiment(
  assays = list(counts = as.matrix(counts)),
  colData = metad
)

res <- ancombc2(
  data = tse,
  assay_name = 'counts',
  fix_formula = fix_formula,
  rand_formula = NULL,
  group = 'Study.Group',
  struc_zero = TRUE,
  neg_lb = TRUE,
  alpha = 0.05,
  global = TRUE,
  pairwise = TRUE,
  pseudo_sens = TRUE
)

write.table(res$res, file.path(out_dir, 'ancombc2_results.tsv'),
            sep='\t', quote=FALSE, row.names=FALSE)
cat('Wrote: ', file.path(out_dir, 'ancombc2_results.tsv'), '\n',
    append=TRUE, file=file.path(out_dir, 'log.txt'))
