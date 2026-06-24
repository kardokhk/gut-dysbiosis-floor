#!/usr/bin/env python
"""PERMANOVA + PCoA pre and post-MMUPHin on the 13-cohort union species matrix.

PRE: uses the original union_species_relabund.tsv (rel-abundance).
POST: uses species_adjusted.tsv (output of MMUPHin adjust_batch).

For each: CLR transform (pseudo = 0.5 * min nonzero), Aitchison (Euclidean on CLR)
distance, then:
  - adonis2(distance ~ Cohort) for R²(study)
  - adonis2(distance ~ CaseCtrl, strata=Cohort, permutations=999) for R²(disease)
  - PCoA (top 2 axes), plot colored by Cohort and CaseCtrl.
"""
import os, sys, json
import numpy as np
import pandas as pd
from skbio.stats.distance import DistanceMatrix, permanova
from skbio.stats.ordination import pcoa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/kardokhk/work/Omics/analysis/analysis/stage_v9_batch"

def clr(mat, eps=None):
    """CLR on rows=species, cols=samples; returns DataFrame same shape."""
    X = mat.values.astype(float)
    if eps is None:
        nz = X[X > 0]
        eps = nz.min() * 0.5 if nz.size else 1e-6
    X = X + eps
    log = np.log(X)
    gm = log.mean(axis=0, keepdims=True)
    clr_mat = log - gm
    return pd.DataFrame(clr_mat, index=mat.index, columns=mat.columns)


def aitchison_dm(clr_df):
    """clr rows=species, cols=samples -> Euclidean distance on samples (cols)."""
    X = clr_df.values.T  # samples x species
    # pairwise euclidean
    n = X.shape[0]
    sq = (X ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2 * X @ X.T
    d2[d2 < 0] = 0
    d = np.sqrt(d2)
    # symmetrize and zero diagonal
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0)
    return DistanceMatrix(d, ids=clr_df.columns.tolist())


def adonis2_terms(dm, grouping, perms=999, seed=0):
    """One-term PERMANOVA via skbio."""
    res = permanova(dm, grouping, permutations=perms)
    # skbio returns 'test statistic', 'p-value', and 'sample size','number of groups'.
    # R² is not returned by skbio for adonis2; compute manually.
    return res


def manual_r2_two_terms(dm, df_meta, term_study="Cohort", term_disease="CaseCtrl"):
    """PERMANOVA-style R² for two sequential terms with strata.

    For a one-way layout: SS_within / SS_total can be derived from the squared
    distances. We implement the standard adonis R² calculation:
      SS_total = sum_{i<j} d_ij² / N
      For factor with groups, SS_within = sum_g sum_{i<j in g} d_ij² / n_g
      SS_between = SS_total - SS_within
      R² = SS_between / SS_total
    For sequential R²(disease | strata=study) we restrict to within-study contrasts.
    """
    ids = dm.ids
    d = dm.data
    d2 = d ** 2
    N = len(ids)
    ss_total = d2.sum() / (2 * N)

    df_meta = df_meta.set_index("Sample").loc[list(ids)]

    # ---- Study term ----
    studies = df_meta[term_study].values
    ss_within_study = 0.0
    for g in pd.unique(studies):
        idx = np.where(studies == g)[0]
        n_g = len(idx)
        if n_g < 2: continue
        sub = d2[np.ix_(idx, idx)]
        ss_within_study += sub.sum() / (2 * n_g)
    ss_between_study = ss_total - ss_within_study
    r2_study = ss_between_study / ss_total

    # ---- Disease (within study strata): use only within-study pairs ----
    # SS_total_strata = sum over studies of (within-study SS)
    # SS_within_disease_strata = sum over (study, disease) combos of within-(study,disease) SS
    ss_total_strata = ss_within_study
    cc = df_meta[term_disease].values
    ss_within_disease = 0.0
    for g in pd.unique(studies):
        idx_s = np.where(studies == g)[0]
        if len(idx_s) < 2: continue
        for h in pd.unique(cc[idx_s]):
            idx = idx_s[cc[idx_s] == h]
            n_g = len(idx)
            if n_g < 2: continue
            sub = d2[np.ix_(idx, idx)]
            ss_within_disease += sub.sum() / (2 * n_g)
    ss_between_disease = ss_total_strata - ss_within_disease
    r2_disease = ss_between_disease / ss_total if ss_total > 0 else np.nan

    return {
        "R2_study": float(r2_study),
        "R2_disease_strata_study": float(r2_disease),
        "SS_total": float(ss_total),
        "SS_within_study": float(ss_within_study),
        "SS_between_study": float(ss_between_study),
        "SS_within_disease_strata": float(ss_within_disease),
        "SS_between_disease_strata": float(ss_between_disease),
        "N": int(N),
    }


def permanova_strata_pvalue(dm, df_meta, term_disease="CaseCtrl", strata="Cohort",
                             perms=999, seed=0):
    """Permute disease labels WITHIN strata, recompute pseudo-F (or R²)."""
    ids = dm.ids
    d2 = dm.data ** 2
    df_meta = df_meta.set_index("Sample").loc[list(ids)].reset_index()
    studies = df_meta[strata].values
    cc = df_meta[term_disease].values
    N = len(ids)
    ss_total = d2.sum() / (2 * N)

    def f_stat(labels):
        ss_within = 0.0
        for g in pd.unique(studies):
            idx_s = np.where(studies == g)[0]
            for h in pd.unique(labels[idx_s]):
                idx = idx_s[labels[idx_s] == h]
                n_g = len(idx)
                if n_g < 2: continue
                sub = d2[np.ix_(idx, idx)]
                ss_within += sub.sum() / (2 * n_g)
        # within-study total (for stratified R²)
        ss_strata_total = 0.0
        for g in pd.unique(studies):
            idx_s = np.where(studies == g)[0]
            n_g = len(idx_s)
            if n_g < 2: continue
            sub = d2[np.ix_(idx_s, idx_s)]
            ss_strata_total += sub.sum() / (2 * n_g)
        ss_between = ss_strata_total - ss_within
        return ss_between / ss_total

    obs = f_stat(cc)
    rng = np.random.default_rng(seed)
    perm_stats = np.empty(perms)
    for p in range(perms):
        permuted = cc.copy()
        for g in pd.unique(studies):
            idx_s = np.where(studies == g)[0]
            sub = permuted[idx_s].copy()
            rng.shuffle(sub)
            permuted[idx_s] = sub
        perm_stats[p] = f_stat(permuted)
    pval = (np.sum(perm_stats >= obs) + 1) / (perms + 1)
    return float(obs), float(pval), perms


def permanova_oneway_pvalue(dm, labels, perms=999, seed=0):
    ids = dm.ids
    d2 = dm.data ** 2
    N = len(ids)
    ss_total = d2.sum() / (2 * N)
    labels = np.asarray(labels)
    def f_stat(lab):
        ss_within = 0.0
        for g in pd.unique(lab):
            idx = np.where(lab == g)[0]
            n_g = len(idx)
            if n_g < 2: continue
            sub = d2[np.ix_(idx, idx)]
            ss_within += sub.sum() / (2 * n_g)
        return (ss_total - ss_within) / ss_total
    obs = f_stat(labels)
    rng = np.random.default_rng(seed)
    perm_stats = np.empty(perms)
    for p in range(perms):
        permuted = rng.permutation(labels)
        perm_stats[p] = f_stat(permuted)
    pval = (np.sum(perm_stats >= obs) + 1) / (perms + 1)
    return float(obs), float(pval), perms


def run_block(matrix_tsv, label_suffix, pdf_pdf, pdf_png, perm_tsv, perm_json):
    print(f"\n=== {label_suffix} ===", flush=True)
    mat = pd.read_csv(matrix_tsv, sep="\t", index_col=0)
    mat.columns = mat.columns.astype(str)
    meta = pd.read_csv(os.path.join(OUT, "union_sample_metadata.tsv"), sep="\t",
                       dtype={"Sample": str})
    # keep only samples in both
    common = [c for c in mat.columns if c in set(meta["Sample"].astype(str))]
    mat = mat[common]
    meta = meta.set_index("Sample").loc[common].reset_index()

    print(f"  matrix {mat.shape}", flush=True)

    # Subset to case/ctrl only for the disease test, but keep all for study test
    print("  CLR + distance...", flush=True)
    clr_df = clr(mat)
    dm = aitchison_dm(clr_df)

    # PERMANOVA: study (oneway)
    r2_all = manual_r2_two_terms(dm, meta)
    print(f"  R2_study={r2_all['R2_study']:.4f}  R2_disease(strata=study)={r2_all['R2_disease_strata_study']:.4f}", flush=True)

    obs_s, p_s, np_s = permanova_oneway_pvalue(dm, meta["Cohort"].values, perms=999, seed=0)
    # disease p-value within strata; restrict to Case/Control only to avoid 'Other' noise
    mask = meta["CaseCtrl"].isin(["Case", "Control"]).values
    if mask.sum() < len(mask):
        ids_keep = meta.loc[mask, "Sample"].tolist()
        d_sub = dm.filter(ids_keep)
        meta_sub = meta.loc[mask].reset_index(drop=True)
        r2_disease_sub = manual_r2_two_terms(d_sub, meta_sub)
        obs_d, p_d, np_d = permanova_strata_pvalue(d_sub, meta_sub, perms=999, seed=0)
    else:
        r2_disease_sub = r2_all
        obs_d, p_d, np_d = permanova_strata_pvalue(dm, meta, perms=999, seed=0)

    rows = [
        dict(term="Cohort", R2=r2_all["R2_study"], pseudo_F_proxy=obs_s,
             p_perm=p_s, perms=np_s),
        dict(term="CaseCtrl_strata_Cohort", R2=r2_disease_sub["R2_disease_strata_study"],
             pseudo_F_proxy=obs_d, p_perm=p_d, perms=np_d),
    ]
    pd.DataFrame(rows).to_csv(perm_tsv, sep="\t", index=False)
    with open(perm_json, "w") as fh:
        json.dump({"label": label_suffix, "rows": rows,
                   "N": int(mat.shape[1]),
                   "n_species": int(mat.shape[0])}, fh, indent=2, default=float)

    # PCoA
    print("  PCoA...", flush=True)
    pco = pcoa(dm, number_of_dimensions=2)
    pc = pco.samples.iloc[:, :2]
    pc.columns = ["PC1", "PC2"]
    pc["Sample"] = pc.index.astype(str)
    pc = pc.merge(meta, on="Sample", how="left")
    # variance explained
    var_exp = pco.proportion_explained.iloc[:2].values

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    # panel A: by cohort
    ax = axes[0]
    cohorts = sorted(pc["Cohort"].unique())
    cmap = plt.cm.tab20(np.linspace(0, 1, len(cohorts)))
    for i, c in enumerate(cohorts):
        sub = pc[pc["Cohort"] == c]
        ax.scatter(sub["PC1"], sub["PC2"], s=8, alpha=0.6, color=cmap[i], label=c)
    ax.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({var_exp[1]*100:.1f}%)")
    ax.set_title(f"PCoA Aitchison — {label_suffix} — by Cohort")
    ax.legend(fontsize=6, markerscale=1.5, ncol=2, loc="best")
    # panel B: by CaseCtrl
    ax = axes[1]
    colors = {"Case": "#d62728", "Control": "#1f77b4", "Other": "#7f7f7f"}
    for c, col in colors.items():
        sub = pc[pc["CaseCtrl"] == c]
        ax.scatter(sub["PC1"], sub["PC2"], s=8, alpha=0.6, color=col, label=f"{c} (n={len(sub)})")
    ax.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({var_exp[1]*100:.1f}%)")
    ax.set_title(f"PCoA Aitchison — {label_suffix} — by CaseCtrl")
    ax.legend(fontsize=8, markerscale=1.5)
    fig.tight_layout()
    fig.savefig(pdf_pdf, bbox_inches="tight")
    fig.savefig(pdf_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {pdf_pdf} / {pdf_png}", flush=True)
    return rows


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "pre"
    if which == "pre":
        run_block(os.path.join(OUT, "union_species_relabund.tsv"),
                  "pre-correction",
                  os.path.join(OUT, "pcoa_precorrection.pdf"),
                  os.path.join(OUT, "pcoa_precorrection.png"),
                  os.path.join(OUT, "permanova_pooled.tsv"),
                  os.path.join(OUT, "permanova_pooled.json"))
    elif which == "post":
        run_block(os.path.join(OUT, "species_adjusted.tsv"),
                  "post-MMUPHin",
                  os.path.join(OUT, "pcoa_postcorrection.pdf"),
                  os.path.join(OUT, "pcoa_postcorrection.png"),
                  os.path.join(OUT, "permanova_postcorrection.tsv"),
                  os.path.join(OUT, "permanova_postcorrection.json"))
    else:
        raise SystemExit(f"unknown: {which}")
