#!/usr/bin/env bash
# Waits for the orchestrator to finish (merged_abundance present), then runs the
# nucleus projection, finalizes PROCESS_REPORT.md, and touches DONE.flag.
set -Eeuo pipefail
source /home/kardokhk/mambaforge/etc/profile.d/conda.sh

COH=/home/kardokhk/work/Omics/analysis/analysis/stage_v13/new_cohorts/VERVIER_IBS_2021
PROC=/home/kardokhk/work/Omics/analysis/metagenomics/processed/VERVIER_IBS_2021
FLOG=$COH/finalize.log
log() { printf '[%s] %s\n' "$(date +%F_%T)" "$*" | tee -a "$FLOG"; }

log "finalizer started; waiting for orchestrator completion flag"
# Wait until orchestrator writes STAGE2_DONE.flag or STAGE2_PARTIAL.flag, or dies with merged table present
while true; do
  if [[ -f "$COH/STAGE2_DONE.flag" || -f "$COH/STAGE2_PARTIAL.flag" ]]; then break; fi
  if ! pgrep -f run_vervier.sh >/dev/null 2>&1; then
    log "orchestrator process gone; checking for merged table"
    break
  fi
  sleep 60
done

# Ensure merged_abundance exists (orchestrator copies it to COH). If not but profiles exist, merge here.
n_mpa=$(ls "$PROC"/metaphlan4/*.mpa4.tsv 2>/dev/null | wc -l)
log "mpa4 profiles: $n_mpa / 112"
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

# Run nucleus projection
log "running nucleus projection"
conda activate sklearn 2>/dev/null || conda activate opensklearn 2>/dev/null || conda activate base
python3 "$COH/project_nucleus.py" >> "$FLOG" 2>&1 || { log "projection FAILED"; echo "projection error" > "$COH/FAILED.flag"; exit 1; }
conda deactivate

# Finalize PROCESS_REPORT.md by appending the result block
log "finalizing PROCESS_REPORT.md"
python3 - <<'PY'
import json
from pathlib import Path
COH=Path("/home/kardokhk/work/Omics/analysis/analysis/stage_v13/new_cohorts/VERVIER_IBS_2021")
res=json.load(open(COH/"nucleus_projection.json"))
rep=(COH/"PROCESS_REPORT.md").read_text()
n_mpa=len(list((Path("/home/kardokhk/work/Omics/analysis/metagenomics/processed/VERVIER_IBS_2021/metaphlan4")).glob("*.mpa4.tsv")))
samples_block=f"""## Samples processed
- MetaPhlAn4 profiles produced: **{n_mpa} / 112**.
- Nucleus projection used: case (IBS) n={res['n_case']}, control n={res['n_ctrl']}.
- Samples dropped: {112-res['n_case']-res['n_ctrl']} (any with missing profile; see metaphlan4 dir vs sample_metadata.tsv).
"""
g=res['hedges_g']; se=res['hedges_g_se']; p=res['mw_p_two_sided']; auc=res['auroc_score_lower_eq_case']
auc_case=auc  # P(score_case<score_ctrl)
proj_block=f"""## Nucleus projection (12-species nucleus, held-out SENSITIVITY routine) — RESULT
- Nucleus species detected in cohort: **{res['nucleus_detected_in_cohort']}/{res['nucleus_k']}**{(' (missing: '+', '.join(res['nucleus_missing'])+')') if res['nucleus_missing'] else ''}
- Mean nucleus score: case={res['mean_score_case']:.4f}, control={res['mean_score_ctrl']:.4f}
- **Hedges g = {g:.3f}** (SE {se:.3f}; 95% CI [{res['hedges_g_ci_lo']:.3f}, {res['hedges_g_ci_hi']:.3f}])
- **Mann-Whitney two-sided p = {p:.4g}**
- **AUROC (P(score_case < score_ctrl)) = {auc_case:.3f}**; one-feature AUROC for "lower score predicts IBS" = {1-auc_case:.3f}
- **Direction: nucleus is {'CASE-DEPLETED' if res['nucleus_case_depleted'] else 'NOT case-depleted (case-enriched)'}** {'(consistent with the 7 held-out cohorts)' if res['nucleus_case_depleted'] else '(INCONSISTENT with held-out cohorts — note for review)'}
"""
rep=rep.replace("## Samples processed\n- _to be filled: n mpa4 profiles produced / 112; any dropped + reason_\n", samples_block)
import re
rep=re.sub(r"## Nucleus projection \(12-species nucleus, held-out SENSITIVITY routine\).*?nucleus species detected/12_\n",
           proj_block, rep, flags=re.S)
rep=rep.replace("**Status:** PROCESSING (report finalized after MetaPhlAn4 merge + projection)",
                "**Status:** COMPLETE")
(COH/"PROCESS_REPORT.md").write_text(rep)
print("report finalized")
PY

log "writing DONE.flag"
touch "$COH/DONE.flag"
log "=== FINALIZE COMPLETE ==="
