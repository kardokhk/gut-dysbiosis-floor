suppressPackageStartupMessages({
    library(RhpcBLASctl); blas_set_num_threads(10); library(mixOmics)
})
dat <- read.table("/home/kardokhk/work/Omics/analysis/analysis/stage9_mechanism/minttea/inputs/YACHIDA_CRC_2019__minttea_input.tsv",
                  sep = "\t", header = TRUE, check.names = FALSE,
                  stringsAsFactors = FALSE, comment.char = "")
Y <- factor(dat$disease_state, levels = c("healthy", "disease"))
Tc <- grep("^T__", colnames(dat), value = TRUE)
Mc <- grep("^M__", colnames(dat), value = TRUE)
Xm <- as.matrix(dat[, Tc]); Xb <- as.matrix(dat[, Mc])
mode(Xm) <- "numeric"; mode(Xb) <- "numeric"
zv <- function(M) apply(M, 2, sd, na.rm = TRUE) == 0
Xm <- Xm[, !zv(Xm)]; Xb <- Xb[, !zv(Xb)]
fill <- function(M) { for (j in seq_len(ncol(M))) { x <- M[, j]; if (anyNA(x)) { x[is.na(x)] <- mean(x, na.rm = TRUE); M[, j] <- x } }; M }
Xm <- fill(Xm); Xb <- fill(Xb)
X <- list(microbe = Xm, metabolite = Xb)
set.seed(42)
design <- matrix(0.5, 2, 2, dimnames = list(c("microbe", "metabolite"), c("microbe", "metabolite"))); diag(design) <- 0
fit <- block.splsda(X, Y, ncomp = 2, keepX = list(microbe = c(10, 10), metabolite = c(10, 10)), design = design, scale = TRUE)
cat("fit ok\n")
cat("\nperf small test:\n")
set.seed(42)
pr <- perf(fit, validation = "Mfold", folds = 5, nrepeat = 2, progressBar = FALSE, auc = TRUE)
cat("perf$auc names:", names(pr$auc), "\n")
str(pr$auc, max.level = 4)
cat("\nperf$WeightedVote names:\n"); print(names(pr))
