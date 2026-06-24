# Stage 9 — Run MintTea on Yachida-CRC, Franzosa-IBD, Wang-ESRD.
#
# Usage:
#   /home/kardokhk/.conda/envs/r_studio/bin/Rscript 06_run_minttea.R <COHORT>
#
# Inputs: analysis/stage9_mechanism/minttea/inputs/<COHORT>__minttea_input.tsv
# Outputs: analysis/stage9_mechanism/minttea/<COHORT>/
#   - modules.tsv          : per-module summary (size, auroc, inter_view_corr, ...)
#   - module_features.tsv  : long-form feature membership table
#   - module_edges.tsv     : edge weights for plotting modules as networks
#   - run_info.tsv         : run params + diagnostics
#   - raw_results.rds      : full MintTea return object for reuse
#   - run.log              : log file
#
# Pipeline parameter rationale (all set per cohort, seed=42):
#   param_diablo_keepX     = 10        (default; per-view feature selection)
#   param_sgcca_design     = 0.5       (default; balance disease-vs-interview)
#   param_n_repeats        = 10        (default)
#   param_n_folds          = 5         (default)
#   param_sgcca_ncomp      = 5         (default)
#   param_edge_thresholds  = 0.8       (default; conservative consensus)
#   seed                   = 42        (our convention across stages)

# Cap OpenBLAS / OMP / MKL threads so we stay within the 30-thread project budget.
# mixOmics' sgCCA fits hit BLAS heavily and otherwise grab 20+ cores per call.
Sys.setenv(OMP_NUM_THREADS    = "10")
Sys.setenv(OPENBLAS_NUM_THREADS = "10")
Sys.setenv(MKL_NUM_THREADS    = "10")
Sys.setenv(RHEL_NUM_THREADS   = "10")
# RhpcBLASctl, if available, gives a runtime knob too
suppressWarnings(suppressMessages({
  if (requireNamespace("RhpcBLASctl", quietly = TRUE)) {
    RhpcBLASctl::blas_set_num_threads(10)
    RhpcBLASctl::omp_set_num_threads(10)
  }
}))

suppressPackageStartupMessages({
  library(MintTea)
  library(dplyr)
  library(readr)
  library(tibble)
  library(stringr)
  library(logger)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: 06_run_minttea.R <COHORT>")
cohort <- args[1]

root      <- "/home/kardokhk/work/Omics/analysis"
in_path   <- file.path(root, "analysis/stage9_mechanism/minttea/inputs",
                       paste0(cohort, "__minttea_input.tsv"))
out_dir   <- file.path(root, "analysis/stage9_mechanism/minttea", cohort)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

log_appender(appender_tee(file.path(out_dir, "run.log")))
log_info("Cohort: {cohort}")
log_info("Input:  {in_path}")
log_info("Output: {out_dir}")

# ---- Load & sanity-check ----
proc_data <- read_tsv(in_path, show_col_types = FALSE, col_types = cols(.default = "d", sample_id = "c", disease_state = "c"))
proc_data <- as.data.frame(proc_data)
log_info("Loaded: {nrow(proc_data)} samples × {ncol(proc_data)} cols")
n_t <- sum(startsWith(colnames(proc_data), "T__"))
n_m <- sum(startsWith(colnames(proc_data), "M__"))
log_info("Views: T__={n_t}  M__={n_m}")
log_info("Labels: {paste(names(table(proc_data$disease_state)), table(proc_data$disease_state), sep='=', collapse=', ')}")

# Drop zero-variance columns (CLR/Stage 4 already filters, but be defensive)
feat_cols <- setdiff(colnames(proc_data), c("sample_id", "disease_state"))
sds <- sapply(proc_data[, feat_cols], function(x) sd(x, na.rm = TRUE))
zv <- feat_cols[is.na(sds) | sds < 1e-10]
if (length(zv) > 0) {
  log_warn("Dropping {length(zv)} zero/near-zero variance features")
  proc_data <- proc_data[, !(colnames(proc_data) %in% zv)]
}

# Drop any feature with NAs (mixOmics doesn't accept NA)
na_cols <- feat_cols[sapply(proc_data[, intersect(feat_cols, colnames(proc_data))], function(x) any(is.na(x)))]
if (length(na_cols) > 0) {
  log_warn("Dropping {length(na_cols)} features with NA values")
  proc_data <- proc_data[, !(colnames(proc_data) %in% na_cols)]
}

n_t <- sum(startsWith(colnames(proc_data), "T__"))
n_m <- sum(startsWith(colnames(proc_data), "M__"))
log_info("Post-filter views: T__={n_t}  M__={n_m}  total={ncol(proc_data) - 2}")

# ---- Run MintTea ----
t0 <- Sys.time()
res <- MintTea(
  proc_data           = proc_data,
  study_group_column  = "disease_state",
  control_group_name  = "healthy",
  case_group_name     = "disease",
  sample_id_column    = "sample_id",
  view_prefixes       = c("T", "M"),
  param_diablo_keepX  = c(10),
  param_sgcca_design  = c(0.5),
  param_n_repeats     = c(10),
  param_n_folds       = c(5),
  param_sgcca_ncomp   = c(5),
  param_edge_thresholds = c(0.8),
  n_evaluation_repeats = 10,
  n_evaluation_folds   = 5,
  log_level           = "INFO",
  return_main_results_only = FALSE,
  seed                = 42
)
elapsed <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
log_info("MintTea finished in {round(elapsed,2)} minutes")

# ---- Save raw results ----
saveRDS(res, file.path(out_dir, "raw_results.rds"))
log_info("Saved raw results → raw_results.rds")
log_info("Top-level names: {paste(names(res), collapse=', ')}")

# ---- Tabulate modules ----
# `res` (return_main_results_only = FALSE) contains several frames. Field names follow the package docs:
#   sens_analysis_modules, latent_vars, module_variance_expl, module_inter_omic_cors,
#   summary_module_aucs, summary_overall_aucs

write_or_skip <- function(obj, fname) {
  out_p <- file.path(out_dir, fname)
  if (is.data.frame(obj) || is_tibble(obj)) {
    write_tsv(obj, out_p)
    log_info(paste0("wrote ", fname, " (", nrow(obj), " rows x ", ncol(obj), " cols)"))
  } else if (is.list(obj)) {
    # Flatten a list of data.frames if applicable
    if (length(obj) > 0 && all(sapply(obj, function(x) is.data.frame(x) || is_tibble(x)))) {
      combined <- bind_rows(lapply(seq_along(obj),
                                    function(i) mutate(as_tibble(obj[[i]]),
                                                       .source = names(obj)[i] %||% as.character(i))))
      write_tsv(combined, out_p)
      log_info(paste0("wrote ", fname, " (combined list, ", nrow(combined), " rows)"))
    } else {
      rds_p <- sub("\\.tsv$", ".rds", out_p)
      rds_fname <- sub("\\.tsv$", ".rds", fname)
      saveRDS(obj, rds_p)
      log_info(paste0("wrote ", rds_fname, " (non-tabular list)"))
    }
  } else {
    log_warn(paste0("skipping ", fname, ": not a data.frame or list of data.frames (class=", paste(class(obj), collapse=","), ")"))
  }
}

`%||%` <- function(a, b) if (!is.null(a)) a else b

for (nm in names(res)) {
  write_or_skip(res[[nm]], paste0(nm, ".tsv"))
}

# ---- Build a friendly summary table ----
# Per-module: pipeline_setting × module_id → size, auroc_mean, shuffled_auroc_mean, inter_view_corr_mean
if ("summary_module_aucs" %in% names(res)) {
  ma <- as_tibble(res$summary_module_aucs)
  write_tsv(ma, file.path(out_dir, "modules_summary.tsv"))
  log_info("Per-module summary written")
}

# ---- Run info ----
run_info <- tibble(
  cohort = cohort, n_samples = nrow(proc_data),
  n_T = n_t, n_M = n_m,
  n_healthy = sum(proc_data$disease_state == "healthy"),
  n_disease = sum(proc_data$disease_state == "disease"),
  elapsed_minutes = elapsed,
  seed = 42,
  param_diablo_keepX = 10, param_sgcca_design = 0.5,
  param_n_repeats = 10, param_n_folds = 5,
  param_sgcca_ncomp = 5, param_edge_thresholds = 0.8
)
write_tsv(run_info, file.path(out_dir, "run_info.tsv"))
log_info("DONE — {cohort}")
