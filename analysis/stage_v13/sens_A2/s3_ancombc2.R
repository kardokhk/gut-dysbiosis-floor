#!/usr/bin/env Rscript
# S3 -- Alternative DA: ANCOM-BC2 on the union species rel-abund matrix,
# restricted to the 6 DISCOVERY cohorts. Contrast = CaseCtrl (Control ref),
# Cohort as a fixed-effect adjustment covariate. Compare the resulting
# depleted (lfc<0, p<0.05) set to the 142 MaAsLin2 discovery core.
suppressPackageStartupMessages({
  library(ANCOMBC); library(phyloseq); library(data.table)
})
set.seed(42)
ROOT  <- "/home/kardokhk/work/Omics/analysis"
B     <- file.path(ROOT, "analysis/stage_v9_batch")
OUT   <- file.path(ROOT, "analysis/stage_v13/sens_A2")
RAW   <- file.path(B, "union_species_relabund.tsv")
META  <- file.path(B, "union_sample_metadata.tsv")
CORE  <- file.path(ROOT, "analysis/stage_v10/discovery_core.tsv")
DISC  <- c("YACHIDA_CRC_2019","ERAWIJANTARI_GASTRIC_CANCER_2020",
           "FRANZOSA_IBD_2019","iHMP_IBDMDB_2019","MARS_IBS_2020","WANG_ESRD_2020")

raw  <- fread(RAW, sep="\t", header=TRUE, data.table=FALSE, colClasses=list(character=1))
rownames(raw) <- raw[[1]]; raw[[1]] <- NULL; colnames(raw) <- as.character(colnames(raw))
meta <- fread(META, sep="\t", header=TRUE, data.table=FALSE, colClasses="character")
rownames(meta) <- meta$Sample
meta_d <- meta[meta$Cohort %in% DISC, , drop=FALSE]
keep   <- intersect(colnames(raw), meta_d$Sample)
meta_d <- meta_d[keep, , drop=FALSE]
mat    <- as.matrix(raw[, keep, drop=FALSE]); mat[mat<0] <- 0
# ANCOM-BC2 takes counts; rel-abund (0-100) is fine for ratio-based bias corr.
# Scale to pseudo-counts: rel-abund(%) * 1e4 -> integers preserve ratios.
counts <- round(mat * 1e4)
meta_d$CaseCtrl <- factor(meta_d$CaseCtrl, levels=c("Control","Case"))
meta_d$Cohort   <- factor(meta_d$Cohort)
cat(sprintf("Discovery: %d samples x %d species; 6 cohorts\n", ncol(counts), nrow(counts)))
print(table(meta_d$Cohort, meta_d$CaseCtrl))

OTU <- otu_table(counts, taxa_are_rows=TRUE)
SAM <- sample_data(meta_d)
ps  <- phyloseq(OTU, SAM)

out <- ancombc2(data=ps, assay_name="counts", tax_level=NULL,
                fix_formula="CaseCtrl + Cohort", rand_formula=NULL,
                p_adj_method="BH", prv_cut=0.10, lib_cut=0,
                group="CaseCtrl", struc_zero=FALSE, neg_lb=FALSE,
                alpha=0.05, n_cl=8, verbose=TRUE,
                global=FALSE, pairwise=FALSE, dunnet=FALSE, trend=FALSE)
res <- out$res
cat("ANCOM-BC2 result columns:\n"); print(colnames(res))
# locate CaseCtrl Case columns
lfc_col <- grep("^lfc_CaseCtrlCase", colnames(res), value=TRUE)
p_col   <- grep("^p_CaseCtrlCase",   colnames(res), value=TRUE)
q_col   <- grep("^q_CaseCtrlCase",   colnames(res), value=TRUE)
cat("Using:", lfc_col, p_col, q_col, "\n")
df <- data.frame(species=res$taxon, lfc=res[[lfc_col]],
                 p=res[[p_col]], q=res[[q_col]], stringsAsFactors=FALSE)
fwrite(df, file.path(OUT, "s3_ancombc2_full_results.tsv"), sep="\t")

# ---- concordance vs 142 MaAsLin2 core ----
core <- fread(CORE, sep="\t", header=TRUE, data.table=FALSE)
core_sp <- as.character(core$species)
# ANCOM-BC2 sanitizes? match by sanitized name both ways
san <- function(x) gsub("[^A-Za-z0-9_]", ".", x)
df$san <- san(df$species)
core_san <- san(core_sp)
lk <- df[match(core_san, df$san), ]
in_ancom <- !is.na(lk$lfc)
depleted_p05 <- in_ancom & (lk$lfc < 0) & !is.na(lk$p) & (lk$p < 0.05)
depleted_q05 <- in_ancom & (lk$lfc < 0) & !is.na(lk$q) & (lk$q < 0.05)
cat(sprintf("\n=== CONCORDANCE (142 MaAsLin2 core) ===\n"))
cat(sprintf("core species tested by ANCOM-BC2: %d / %d\n", sum(in_ancom), length(core_sp)))
cat(sprintf("depleted (lfc<0) & p<0.05: %d (%.1f%% of 142)\n",
            sum(depleted_p05), 100*sum(depleted_p05)/length(core_sp)))
cat(sprintf("depleted (lfc<0) & q<0.05: %d (%.1f%% of 142)\n",
            sum(depleted_q05), 100*sum(depleted_q05)/length(core_sp)))
cat(sprintf("same direction (lfc<0) among tested: %d / %d\n",
            sum(in_ancom & lk$lfc<0, na.rm=TRUE), sum(in_ancom)))
conc <- data.frame(species=core_sp, in_ancombc=in_ancom,
                   ancom_lfc=lk$lfc, ancom_p=lk$p, ancom_q=lk$q,
                   depleted_p05=depleted_p05, depleted_q05=depleted_q05)
fwrite(conc, file.path(OUT, "s3_concordance_142core.tsv"), sep="\t")

# ---- spotlight species ----
spot <- c("Faecalibacterium_prausnitzii","Roseburia_inulinivorans",
          "Faecalicatena_fissicatena","Ruminococcaceae_bacterium_AM53_2BH",
          "Anthropogastromicrobium_aceti","Lachnospira_hominis_ex_Liu_et_al_2021",
          "Ruminococcus_lactaris","Fusicatenibacter_saccharivorans",
          "Faecalibacillus_intestinalis","Blautia_massiliensis_ex_Durand_et_al_2017",
          "Blautia_faecis","Clostridium_sp_AF36_4","Agathobacter_rectalis",
          "Blautia_wexlerae")
cat("\n=== SPOTLIGHT (F. prausnitzii, R. inulinivorans, 12 nucleus) ===\n")
for (s in spot) {
  r <- df[df$san == san(s), ]
  if (nrow(r)==0) { cat(sprintf("  %-50s NOT in matrix\n", s)); next }
  r <- r[1,]
  cat(sprintf("  %-50s lfc=%+.3f p=%.3g q=%.3g %s\n", s, r$lfc, r$p, r$q,
              ifelse(!is.na(r$p) && r$lfc<0 && r$p<0.05, "DEPLETED*", "")))
}
saveRDS(out, file.path(OUT, "s3_ancombc2_out.rds"))
cat("\nDONE S3 ANCOM-BC2\n")
