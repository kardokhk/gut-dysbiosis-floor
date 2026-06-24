#!/usr/bin/env Rscript
# Stage 9 DIABLO (mixOmics::block.splsda) replacement for MintTea sgCCA run.
# Same input X (microbe CLR) + Z (metabolite z-score) blocks, same cohorts.
# Cite: Singh 2019 Bioinformatics (DIABLO), Rohart 2017 mixOmics (PLoS Comp Biol).
#
# Usage: Rscript run_diablo.R <cohort_name> [n_perm]

suppressPackageStartupMessages({
    library(RhpcBLASctl)
    blas_set_num_threads(10); omp_set_num_threads(10)
    library(mixOmics)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: run_diablo.R <cohort> [n_perm]")
cohort <- args[[1]]
n_perm <- if (length(args) >= 2) as.integer(args[[2]]) else 100L

base    <- "/home/kardokhk/work/Omics/analysis/analysis"
in_path <- file.path(base, "stage9_mechanism/minttea/inputs",
                     paste0(cohort, "__minttea_input.tsv"))
out_dir <- file.path(base, "stage9_diablo", cohort)
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

log_path <- file.path(base, "stage9_diablo/logs", paste0(cohort, ".log"))
dir.create(dirname(log_path), showWarnings = FALSE, recursive = TRUE)
log_con <- file(log_path, open = "wt")
sink(log_con, split = TRUE); sink(log_con, type = "message")
on.exit({ sink(type = "message"); sink(); close(log_con) }, add = TRUE)

cat("[", format(Sys.time()), "] DIABLO start | cohort=", cohort, " | n_perm=", n_perm, "\n", sep = "")

# ---- load -----------------------------------------------------------------
dat <- read.table(in_path, sep = "\t", header = TRUE, check.names = FALSE,
                  stringsAsFactors = FALSE, comment.char = "")
cat("Loaded", nrow(dat), "samples x", ncol(dat), "cols\n")
stopifnot(all(c("sample_id", "disease_state") %in% colnames(dat)))
Y <- factor(dat$disease_state, levels = c("healthy", "disease"))
cat("Y table:\n"); print(table(Y))

feat_cols <- setdiff(colnames(dat), c("sample_id", "disease_state"))
T_cols <- grep("^T__", feat_cols, value = TRUE)
M_cols <- grep("^M__", feat_cols, value = TRUE)
cat("microbe features:", length(T_cols), " metabolite features:", length(M_cols), "\n")

X_microbe <- as.matrix(dat[, T_cols, drop = FALSE])
X_metab   <- as.matrix(dat[, M_cols, drop = FALSE])
mode(X_microbe) <- "numeric"; mode(X_metab) <- "numeric"

zv_m <- apply(X_microbe, 2, function(x) stats::sd(x, na.rm = TRUE)) == 0
zv_t <- apply(X_metab,   2, function(x) stats::sd(x, na.rm = TRUE)) == 0
if (any(zv_m)) { cat("dropping", sum(zv_m), "zero-var microbe cols\n"); X_microbe <- X_microbe[, !zv_m, drop = FALSE] }
if (any(zv_t)) { cat("dropping", sum(zv_t), "zero-var metab cols\n");   X_metab   <- X_metab[, !zv_t, drop = FALSE] }
fill_na <- function(M) { for (j in seq_len(ncol(M))) { x <- M[, j]; if (anyNA(x)) { x[is.na(x)] <- mean(x, na.rm = TRUE); M[, j] <- x } }; M }
X_microbe <- fill_na(X_microbe); X_metab <- fill_na(X_metab)

X <- list(microbe = X_microbe, metabolite = X_metab)

# ---- DIABLO model ---------------------------------------------------------
set.seed(42)
ncomp  <- 2
keepX  <- list(microbe = rep(10, ncomp), metabolite = rep(10, ncomp))
design <- matrix(0.5, nrow = 2, ncol = 2,
                 dimnames = list(names(X), names(X)))
diag(design) <- 0

cat("[", format(Sys.time()), "] fitting block.splsda...\n", sep = "")
fit <- block.splsda(X = X, Y = Y, ncomp = ncomp, keepX = keepX,
                    design = design, scale = TRUE)
saveRDS(fit, file.path(out_dir, "model.rds"))

# ---- selected features (comp1) -------------------------------------------
sel_microbe <- selectVar(fit, block = "microbe",    comp = 1)$microbe
sel_metab   <- selectVar(fit, block = "metabolite", comp = 1)$metabolite
sel_df <- rbind(
    data.frame(block = "microbe",    comp = 1, feature = sel_microbe$name,
               loading = sel_microbe$value$value.var, stringsAsFactors = FALSE),
    data.frame(block = "metabolite", comp = 1, feature = sel_metab$name,
               loading = sel_metab$value$value.var,   stringsAsFactors = FALSE)
)
sel_df$cohort <- cohort
write.table(sel_df, file.path(out_dir, "selected_features.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
cat("Selected features (n =", nrow(sel_df), ") written.\n")

# ---- perf: 5-fold CV x 10 reps -------------------------------------------
extract_perf_auc <- function(perf_res, comp_label = "comp1") {
    a <- perf_res$auc
    if (is.null(a) || !(comp_label %in% names(a))) return(NA_real_)
    m <- a[[comp_label]]
    as.numeric(m[1, "AUC"])
}

cat("[", format(Sys.time()), "] perf() 5-fold x 10 reps (true)...\n", sep = "")
set.seed(42)
perf_true <- perf(fit, validation = "Mfold", folds = 5, nrepeat = 10,
                  progressBar = FALSE, auc = TRUE)
saveRDS(perf_true, file.path(out_dir, "perf.rds"))

true_auc_c1 <- extract_perf_auc(perf_true, "comp1")
true_auc_c2 <- extract_perf_auc(perf_true, "comp2")
cat("True CV AUROC comp1 =", round(true_auc_c1, 4),
    "  comp2 =", round(true_auc_c2, 4), "\n")

auc_df <- data.frame(
    cohort = cohort,
    comp   = c(1, 2),
    cv_auc = c(true_auc_c1, true_auc_c2),
    stringsAsFactors = FALSE
)
write.table(auc_df, file.path(out_dir, "auroc.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

# ---- permutation null: shuffle Y, refit + perf ----------------------------
# Use a 5-fold x 2-repeat perf per permutation as a budget compromise
# (MintTea null uses 99 shuffles with 5-fold CV; our perf is identical for true).
cat("[", format(Sys.time()), "] permutation null n=", n_perm,
    " (5-fold x 2-repeat perf per perm)...\n", sep = "")
set.seed(42)
seeds <- sample.int(.Machine$integer.max, n_perm)
null_c1 <- rep(NA_real_, n_perm)
null_c2 <- rep(NA_real_, n_perm)
t0 <- Sys.time()
for (p in seq_len(n_perm)) {
    set.seed(seeds[p])
    Y_shuf <- sample(Y)
    fit_p <- tryCatch(
        block.splsda(X = X, Y = Y_shuf, ncomp = ncomp, keepX = keepX,
                     design = design, scale = TRUE),
        error = function(e) { message("perm ", p, " fit error: ", conditionMessage(e)); NULL })
    if (is.null(fit_p)) next
    pp <- tryCatch(
        perf(fit_p, validation = "Mfold", folds = 5, nrepeat = 2,
             progressBar = FALSE, auc = TRUE),
        error = function(e) { message("perm ", p, " perf error: ", conditionMessage(e)); NULL })
    if (is.null(pp)) next
    null_c1[p] <- extract_perf_auc(pp, "comp1")
    null_c2[p] <- extract_perf_auc(pp, "comp2")
    if (p %% 10 == 0) {
        el <- round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1)
        cat("  perm", p, "/", n_perm, "elapsed=", el, "s\n")
    }
}

null_df <- data.frame(
    cohort = cohort,
    perm   = rep(seq_len(n_perm), 2),
    comp   = rep(c(1L, 2L), each = n_perm),
    auc    = c(null_c1, null_c2),
    stringsAsFactors = FALSE
)
write.table(null_df, file.path(out_dir, "null_dist.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

quant <- function(x) {
    x <- x[!is.na(x)]
    if (!length(x)) return(c(median = NA, lo = NA, hi = NA))
    c(median = median(x),
      lo     = quantile(x, 0.025, names = FALSE),
      hi     = quantile(x, 0.975, names = FALSE))
}
q1 <- quant(null_c1); q2 <- quant(null_c2)
p1 <- mean(null_c1 >= true_auc_c1, na.rm = TRUE)
p2 <- mean(null_c2 >= true_auc_c2, na.rm = TRUE)

summary_df <- data.frame(
    cohort       = cohort,
    comp         = c(1L, 2L),
    cv_auc       = c(true_auc_c1, true_auc_c2),
    null_median  = c(q1[1], q2[1]),
    null_ci_lo   = c(q1[2], q2[2]),
    null_ci_hi   = c(q1[3], q2[3]),
    perm_p       = c(p1, p2),
    n_perm_used  = c(sum(!is.na(null_c1)), sum(!is.na(null_c2))),
    stringsAsFactors = FALSE
)
write.table(summary_df, file.path(out_dir, "summary.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

cat("\n==== SUMMARY ", cohort, " ====\n", sep = "")
cat("comp1 CV AUROC =", round(true_auc_c1, 3),
    " | null median=", round(q1[1], 3),
    " 95%CI=[", round(q1[2], 3), ",", round(q1[3], 3), "]",
    " p=", signif(p1, 3), "\n", sep = "")
cat("comp2 CV AUROC =", round(true_auc_c2, 3),
    " | null median=", round(q2[1], 3),
    " 95%CI=[", round(q2[2], 3), ",", round(q2[3], 3), "]",
    " p=", signif(p2, 3), "\n", sep = "")

cat("[", format(Sys.time()), "] DIABLO done | cohort=", cohort, "\n", sep = "")
