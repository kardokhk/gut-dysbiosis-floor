# Stage 9 — tabulate MintTea results from saved raw_results.rds
#
# Used to recover from a post-processing crash in 06_run_minttea.R that
# fired AFTER MintTea() itself finished and raw_results.rds was written.
#
# Usage:
#   /home/kardokhk/.conda/envs/r_studio/bin/Rscript 06b_tabulate_from_rds.R <COHORT>
#
# Writes the same TSVs that 06_run_minttea.R would have written:
#   sens_analysis_modules.tsv, summary_module_aucs.tsv, module_variance_expl.tsv,
#   module_inter_omic_cors.tsv, summary_overall_aucs.tsv, modules_summary.tsv,
#   run_info.tsv

suppressPackageStartupMessages({
  library(dplyr); library(readr); library(tibble); library(tidyr); library(stringr)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: 06b_tabulate_from_rds.R <COHORT>")
cohort <- args[1]
out_dir <- file.path("/home/kardokhk/work/Omics/analysis/analysis/stage9_mechanism/minttea", cohort)
rds_p <- file.path(out_dir, "raw_results.rds")
if (!file.exists(rds_p)) stop(paste("Missing:", rds_p))
res <- readRDS(rds_p)
cat("Top-level names:", paste(names(res), collapse=", "), "\n")

# Helper that handles nested lists by collapsing list-columns into "feat1;feat2;..."
flatten_list_columns <- function(df) {
  for (cn in colnames(df)) {
    if (is.list(df[[cn]])) {
      df[[cn]] <- vapply(df[[cn]],
                         function(x) {
                           if (is.null(x)) return("")
                           if (length(x) == 0) return("")
                           paste(as.character(x), collapse = ";")
                         }, character(1))
    }
  }
  df
}

write_one <- function(name, obj, fname) {
  out_p <- file.path(out_dir, fname)
  if (is.null(obj)) { cat("  skip", fname, "(NULL)\n"); return(invisible(NULL)) }
  if (is.data.frame(obj) || is_tibble(obj)) {
    df <- flatten_list_columns(as.data.frame(obj))
    write_tsv(df, out_p)
    cat(sprintf("  wrote %s  (%d x %d)\n", fname, nrow(df), ncol(df)))
  } else if (is.list(obj)) {
    if (length(obj) == 0) { cat("  skip", fname, "(empty list)\n"); return(invisible(NULL)) }
    if (all(sapply(obj, function(x) is.data.frame(x) || is_tibble(x)))) {
      combined <- bind_rows(lapply(seq_along(obj),
                                    function(i) mutate(as_tibble(obj[[i]]),
                                                       .source = if (!is.null(names(obj))) names(obj)[i] else as.character(i))))
      combined <- flatten_list_columns(combined)
      write_tsv(combined, out_p)
      cat(sprintf("  wrote %s  (combined list, %d x %d)\n", fname, nrow(combined), ncol(combined)))
    } else {
      rds_p2 <- sub("\\.tsv$", ".rds", out_p)
      saveRDS(obj, rds_p2)
      cat("  wrote", basename(rds_p2), "(non-tabular list)\n")
    }
  } else {
    cat("  skip", fname, "(class=", paste(class(obj), collapse=","), ")\n")
  }
}

for (nm in names(res)) {
  write_one(nm, res[[nm]], paste0(nm, ".tsv"))
}

# Friendly per-module summary
if (!is.null(res$summary_module_aucs)) {
  ma <- as_tibble(res$summary_module_aucs)
  ma <- flatten_list_columns(as.data.frame(ma))
  write_tsv(ma, file.path(out_dir, "modules_summary.tsv"))
  cat(sprintf("  wrote modules_summary.tsv  (%d x %d)\n", nrow(ma), ncol(ma)))
}

# run_info (best-effort — n_samples derivable from diablo_input if needed)
input_summary <- read_tsv("/home/kardokhk/work/Omics/analysis/analysis/stage9_mechanism/minttea/inputs/input_summary.tsv",
                         show_col_types=FALSE)
ri <- input_summary[input_summary$cohort == cohort, ]
if (nrow(ri) > 0) {
  ri$seed <- 42
  ri$param_diablo_keepX <- 10; ri$param_sgcca_design <- 0.5
  ri$param_n_repeats <- 10; ri$param_n_folds <- 5
  ri$param_sgcca_ncomp <- 5; ri$param_edge_thresholds <- 0.8
  write_tsv(ri, file.path(out_dir, "run_info.tsv"))
  cat("  wrote run_info.tsv\n")
}
cat("DONE — ", cohort, "\n", sep="")
