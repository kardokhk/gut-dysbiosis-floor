#!/usr/bin/env python3
"""Stage 9 — summarize MintTea modules across the 3 cohorts.

Reads each cohort's MintTea output (TSVs written by 06_run_minttea.R) and:
  - Pulls module sizes, AUROCs, inter-view correlations
  - Cross-references module features with our 70 cross-cohort depleted keystones
  - Annotates metabolite features via master_compound_index.tsv
  - Writes a cross-cohort modules.tsv consolidated table

Outputs:
  analysis/stage9_mechanism/minttea/cross_cohort_modules.tsv
  analysis/stage9_mechanism/minttea/cross_cohort_features.tsv
  analysis/stage9_mechanism/minttea/cross_cohort_summary.tsv
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import re

ROOT = Path("/home/kardokhk/work/Omics/analysis")
MT_DIR = ROOT / "analysis" / "stage9_mechanism" / "minttea"
META_TSV = ROOT / "analysis" / "stage8_meta" / "meta" / "meta_analysis_species.tsv"
MASTER = ROOT / "metabolomics" / "harmonised" / "master" / "master_compound_index.tsv"

COHORTS = ["YACHIDA_CRC_2019", "FRANZOSA_IBD_2019", "WANG_ESRD_2020"]


def _depleted_keystones() -> set[str]:
    m = pd.read_csv(META_TSV, sep="\t")
    sel = m[(m["fdr_bh"] <= 0.05) & (m["pooled"] < -1.0) & (m["n_studies"] >= 3)]
    # species_leaf column → sanitised the same way as in 05_prep_minttea_inputs.py
    def _san(s: str) -> str:
        s = re.sub(r"[^A-Za-z0-9_.]", "_", s)
        return re.sub(r"_+", "_", s).strip("_")
    return set(_san(s) for s in sel["species_leaf"].astype(str))


def _metabolite_master() -> pd.DataFrame:
    return pd.read_csv(MASTER, sep="\t", dtype=str)


def _safe_read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, sep="\t")
    except Exception:
        return None


def _extract_modules(cohort: str, master: pd.DataFrame, keystone_set: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-module summary + long-form features."""
    cdir = MT_DIR / cohort
    # MintTea (return_main_results_only=FALSE) writes (depending on package version):
    #   sens_analysis_modules.tsv   — module_id × feature_list per pipeline setting
    #   summary_module_aucs.tsv     — per-module AUROC
    #   module_inter_omic_cors.tsv  — per-module inter-view corr
    #   module_variance_expl.tsv    — variance explained by first PC
    # Fallback: parse modules_summary.tsv (if main results only).

    summ_path = cdir / "modules_summary.tsv"
    sens_path = cdir / "sens_analysis_modules.tsv"
    auc_path = cdir / "summary_module_aucs.tsv"
    cor_path = cdir / "module_inter_omic_cors.tsv"

    sens = _safe_read(sens_path)
    summ = _safe_read(summ_path) if not sens_path.exists() else None
    auc = _safe_read(auc_path)
    cor = _safe_read(cor_path)

    # If sens_analysis_modules exists, it's the authoritative feature list
    if sens is not None and "module_features" in sens.columns:
        # module_features is a delimited string of features
        rows_feat = []
        for _, r in sens.iterrows():
            feats = str(r.get("module_features", ""))
            for f in re.split(r"[;,|\s]+", feats):
                f = f.strip()
                if f:
                    rows_feat.append({
                        "cohort": cohort,
                        "module_id": r.get("module_id"),
                        "pipeline_setting": r.get("pipeline_setting", ""),
                        "feature": f,
                    })
        feat_long = pd.DataFrame(rows_feat)
    elif sens is not None:
        # alternative: long-form already
        guess_cols = ["module_id", "feature"]
        if all(c in sens.columns for c in guess_cols):
            feat_long = sens.copy()
            feat_long["cohort"] = cohort
        else:
            feat_long = pd.DataFrame()
    else:
        feat_long = pd.DataFrame()

    # Annotate features
    if not feat_long.empty:
        feat_long["view"] = feat_long["feature"].str.extract(r"^([A-Z]+)__")[0]
        feat_long["feature_name"] = feat_long["feature"].str.replace(r"^[A-Z]+__", "", regex=True)
        feat_long["is_depleted_keystone"] = (
            (feat_long["view"] == "T") &
            (feat_long["feature_name"].isin(keystone_set))
        )

    # Module summary
    if summ is not None:
        mod_summary = summ.copy()
    elif auc is not None:
        mod_summary = auc.copy()
    else:
        # Build from feature list
        mod_summary = (feat_long.groupby(["cohort", "module_id"], dropna=False)
                       .agg(module_size=("feature", "size"),
                            n_T=("view", lambda s: (s == "T").sum()),
                            n_M=("view", lambda s: (s == "M").sum()),
                            n_depleted_keystone=("is_depleted_keystone", "sum"))
                       .reset_index())

    if not feat_long.empty:
        gb = feat_long.groupby(["cohort", "module_id"], dropna=False)
        size_t = gb.apply(lambda d: (d["view"] == "T").sum()).rename("n_T")
        size_m = gb.apply(lambda d: (d["view"] == "M").sum()).rename("n_M")
        size_k = gb["is_depleted_keystone"].sum().rename("n_depleted_keystone")
        size_all = gb.size().rename("module_size")
        size_df = pd.concat([size_all, size_t, size_m, size_k], axis=1).reset_index()
        mod_summary = mod_summary.merge(size_df, on=[c for c in ["cohort", "module_id"] if c in mod_summary.columns],
                                        how="outer")
    mod_summary["cohort"] = cohort
    return mod_summary, feat_long


def main():
    keystone_set = _depleted_keystones()
    print(f"Cross-cohort depleted keystone leaf-tokens: {len(keystone_set)}")
    master = _metabolite_master()

    all_modules = []
    all_features = []
    for c in COHORTS:
        mod, feat = _extract_modules(c, master, keystone_set)
        if mod is None or mod.empty:
            print(f"  ! {c}: no module summary")
            continue
        all_modules.append(mod)
        if feat is not None and not feat.empty:
            all_features.append(feat)
        print(f"  {c}: {len(mod)} modules, {0 if feat is None else len(feat)} feature rows")

    if all_modules:
        mods = pd.concat(all_modules, ignore_index=True, sort=False)
        mods.to_csv(MT_DIR / "cross_cohort_modules.tsv", sep="\t", index=False)
        print(f"\nWrote {MT_DIR/'cross_cohort_modules.tsv'} ({len(mods)} rows)")
    if all_features:
        feats = pd.concat(all_features, ignore_index=True, sort=False)
        feats.to_csv(MT_DIR / "cross_cohort_features.tsv", sep="\t", index=False)
        print(f"Wrote {MT_DIR/'cross_cohort_features.tsv'} ({len(feats)} rows)")

        # Per-cohort: module × keystone overlap
        ks_summary = (feats[feats["is_depleted_keystone"]]
                      .groupby(["cohort", "module_id"])
                      .agg(keystones=("feature_name", lambda s: ";".join(sorted(set(s)))),
                           n_keystone=("feature_name", "nunique"))
                      .reset_index())
        ks_summary.to_csv(MT_DIR / "cross_cohort_keystone_modules.tsv", sep="\t", index=False)
        print(f"Wrote {MT_DIR/'cross_cohort_keystone_modules.tsv'} ({len(ks_summary)} modules touching keystones)")
        print(ks_summary.to_string(index=False))


if __name__ == "__main__":
    main()
