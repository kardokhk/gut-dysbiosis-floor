#!/usr/bin/env bash
# Waits for the orchestrator to finish (STAGE2 flag or process gone), then runs the
# nucleus projection (full-table CLR primary + log10 sensitivity), finalizes
# PROCESS_REPORT.md, and touches DONE.flag (or FAILED.flag).
set -Eeuo pipefail
source /home/kardokhk/mambaforge/etc/profile.d/conda.sh

COH=/home/kardokhk/work/Omics/analysis/analysis/stage_v13/new_cohorts/QIN_T2D_2012
PROC=/home/kardokhk/work/Omics/analysis/metagenomics/processed/QIN_T2D_2012
N_TOTAL=$(grep -vc '^$' "$COH/qin_download.tsv")
FLOG=$COH/finalize.log
log() { printf '[%s] %s\n' "$(date +%F_%T)" "$*" | tee -a "$FLOG"; }

log "finalizer started; waiting for orchestrator completion flag (N_TOTAL=$N_TOTAL)"
while true; do
  if [[ -f "$COH/STAGE2_DONE.flag" || -f "$COH/STAGE2_PARTIAL.flag" ]]; then break; fi
  if ! pgrep -f run_qin.sh >/dev/null 2>&1; then
    log "orchestrator process gone; checking for profiles"
    break
  fi
  sleep 60
done

n_mpa=$(ls "$PROC"/metaphlan4/*.mpa4.tsv 2>/dev/null | wc -l)
log "mpa4 profiles: $n_mpa / $N_TOTAL"
if [[ ! -s "$COH/merged_abundance.tsv" ]]; then
  if (( n_mpa > 0 )); then
    log "merged_abundance missing; merging now"
    conda activate mpa
    merge_metaphlan_tables.py "$PROC"/metaphlan4/*.mpa4.tsv > "$PROC/metaphlan4/merged_abundance.tsv" 2>>"$FLOG" || true
    conda deactivate
    cp "$PROC/metaphlan4/merged_abundance.tsv" "$COH/merged_abundance.tsv"
  else
    log "FATAL: no mpa4 profiles and no merged table"
    echo "no mpa4 profiles produced (n=$n_mpa)" > "$COH/FAILED.flag"
    exit 1
  fi
fi

log "running nucleus projection (full-table CLR primary + log10 sensitivity)"
conda activate sklearn 2>/dev/null || conda activate opensklearn 2>/dev/null || conda activate base
python3 "$COH/project_nucleus.py" >> "$FLOG" 2>&1 || { log "projection FAILED"; echo "projection error" > "$COH/FAILED.flag"; exit 1; }
conda deactivate

log "finalizing PROCESS_REPORT.md"
python3 - "$N_TOTAL" <<'PY'
import json, sys
from pathlib import Path
N_TOTAL=int(sys.argv[1])
COH=Path("/home/kardokhk/work/Omics/analysis/analysis/stage_v13/new_cohorts/QIN_T2D_2012")
PROC=Path("/home/kardokhk/work/Omics/analysis/metagenomics/processed/QIN_T2D_2012/metaphlan4")
res=json.load(open(COH/"nucleus_projection.json"))
n_mpa=len(list(PROC.glob("*.mpa4.tsv")))
rep=(COH/"PROCESS_REPORT.md").read_text()

samples_block=f"""## Samples processed
- MetaPhlAn4 profiles produced: **{n_mpa} / {N_TOTAL}**.
- Nucleus projection used: case (T2D) n={res['n_case']}, control n={res['n_ctrl']}.
- Samples dropped from projection: {N_TOTAL-res['n_case']-res['n_ctrl']} (any with missing/empty profile; see metaphlan4 dir vs sample_metadata.tsv).
- 4 cMD "Not Used" control samples were excluded a priori (never downloaded).
"""

def fmt(d):
    g=d['hedges_g']; se=d['hedges_g_se']; p=d['mw_p_two_sided']; auc=d['auroc_score_lower_eq_case']
    lo=d['hedges_g_ci_lo']; hi=d['hedges_g_ci_hi']
    dep='CASE-DEPLETED' if d['nucleus_case_depleted'] else 'NOT case-depleted (case-enriched)'
    cons='(consistent with Karlsson T2D & the held-out cohorts)' if d['nucleus_case_depleted'] else '(INCONSISTENT — note for review)'
    return (f"  - Mean nucleus score: case={d['mean_score_case']:.4f}, control={d['mean_score_ctrl']:.4f}\n"
            f"  - **Hedges g = {g:.3f}** (SE {se:.3f}; 95% CI [{lo:.3f}, {hi:.3f}])\n"
            f"  - **Mann-Whitney two-sided p = {p:.4g}**\n"
            f"  - **AUROC P(score_case < score_ctrl) = {auc:.3f}**; one-feature AUROC for \"lower score predicts T2D\" = {1-auc:.3f}\n"
            f"  - Direction: nucleus is **{dep}** {cons}\n")

pr=res['primary']; se=res['sensitivity_log10']
proj_block=f"""## Nucleus projection (12-species nucleus) — RESULT
- Nucleus species detected in cohort: **{res['nucleus_detected_in_cohort']}/{res['nucleus_k']}**{(' (missing: '+', '.join(res['nucleus_missing'])+')') if res['nucleus_missing'] else ''}

**PRIMARY — full-table CLR (headline):**
{fmt(pr)}
**SENSITIVITY — mean log10(relabund+1e-6) over nucleus:**
{fmt(se)}
"""
rep=rep.replace("## Samples processed\n- _to be filled after run_\n", samples_block)
import re
rep=re.sub(r"## Nucleus projection \(12-species nucleus\) — RESULT\n- _to be filled after run_\n",
           proj_block, rep)
rep=rep.replace("**Status:** PROCESSING (report finalized after MetaPhlAn4 merge + projection)",
                "**Status:** COMPLETE")
(COH/"PROCESS_REPORT.md").write_text(rep)
print("report finalized")
PY

log "writing DONE.flag"
touch "$COH/DONE.flag"
log "=== FINALIZE COMPLETE ==="
