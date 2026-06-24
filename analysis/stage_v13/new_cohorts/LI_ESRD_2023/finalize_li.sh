#!/usr/bin/env bash
# Waits for the orchestrator to finish (merged_abundance present), then runs the
# nucleus projection (CLR-primary), finalizes PROCESS_REPORT.md, and touches DONE.flag.
set -Eeuo pipefail
source /home/kardokhk/mambaforge/etc/profile.d/conda.sh

COH=/home/kardokhk/work/Omics/analysis/analysis/stage_v13/new_cohorts/LI_ESRD_2023
PROC=/home/kardokhk/work/Omics/analysis/metagenomics/processed/LI_ESRD_2023
N_TOTAL=282
FLOG=$COH/finalize.log
log() { printf '[%s] %s\n' "$(date +%F_%T)" "$*" | tee -a "$FLOG"; }

log "finalizer started; waiting for orchestrator completion flag"
while true; do
  if [[ -f "$COH/STAGE2_DONE.flag" || -f "$COH/STAGE2_PARTIAL.flag" ]]; then break; fi
  if ! pgrep -f run_li.sh >/dev/null 2>&1; then
    log "orchestrator process gone; checking for merged table"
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

log "running nucleus projection (CLR-primary)"
conda activate sklearn 2>/dev/null || conda activate opensklearn 2>/dev/null || conda activate humann 2>/dev/null || conda activate base
python3 "$COH/project_nucleus.py" >> "$FLOG" 2>&1 || { log "projection FAILED"; echo "projection error" > "$COH/FAILED.flag"; exit 1; }
conda deactivate 2>/dev/null || true

log "finalizing PROCESS_REPORT.md"
python3 - <<'PY'
import json
from pathlib import Path
COH=Path("/home/kardokhk/work/Omics/analysis/analysis/stage_v13/new_cohorts/LI_ESRD_2023")
N_TOTAL=282
res=json.load(open(COH/"nucleus_projection.json"))
rep=(COH/"PROCESS_REPORT.md").read_text()
n_mpa=len(list((Path("/home/kardokhk/work/Omics/analysis/metagenomics/processed/LI_ESRD_2023/metaphlan4")).glob("*.mpa4.tsv")))

samples_block=f"""## Samples processed
- MetaPhlAn4 profiles produced: **{n_mpa} / {N_TOTAL}**.
- Nucleus projection used: case (ESRD) n={res['n_case']}, control (HC) n={res['n_ctrl']}.
- CKD-intermediate excluded from case/control test: {res['ckd_intermediate_excluded']} (kept in merged table, labelled).
- Samples missing a profile: {N_TOTAL - n_mpa} (compare metaphlan4 dir vs sample_metadata.tsv).
"""

def fmt(b):
    return (f"  - Mean nucleus score: case={b['mean_score_case']:.4f}, control={b['mean_score_ctrl']:.4f}\n"
            f"  - Hedges g = {b['hedges_g']:.3f} (SE {b['hedges_g_se']:.3f}; 95% CI [{b['hedges_g_ci_lo']:.3f}, {b['hedges_g_ci_hi']:.3f}])\n"
            f"  - Mann-Whitney two-sided p = {b['mw_p_two_sided']:.4g}\n"
            f"  - AUROC P(score_case<score_ctrl) = {b['auroc_score_lower_eq_case']:.3f}; lower-score-predicts-ESRD AUROC = {b['auroc_lower_score_predicts_case']:.3f}\n"
            f"  - Direction: nucleus is {'CASE-DEPLETED' if b['nucleus_case_depleted'] else 'NOT case-depleted (case-enriched)'}\n")

p=res['primary']; s=res['sensitivity']
proj_block=f"""## Nucleus projection (12-species nucleus) — RESULT
- Nucleus species detected in cohort: **{res['nucleus_detected_in_cohort']}/{res['nucleus_k']}**{(' (missing: '+', '.join(res['nucleus_missing'])+')') if res['nucleus_missing'] else ''}
- **HEADLINE = FULL-TABLE-CLR (v13 primary):**
{fmt(p)}- Sensitivity (log10-mean over nucleus):
{fmt(s)}- Direction expectation: ESRD nucleus expected CASE-DEPLETED (consistent with the held-out cohorts). Primary verdict: **{'CONSISTENT (case-depleted)' if p['nucleus_case_depleted'] else 'INCONSISTENT (case-enriched) — note for review'}**.
"""

rep=rep.replace("## Samples processed\n- _to be filled: n mpa4 profiles produced / total; any dropped + reason_\n", samples_block)
import re
rep=re.sub(r"## Nucleus projection \(12-species nucleus\).*?_to be filled after projection_\n",
           proj_block, rep, flags=re.S)
rep=rep.replace("**Status:** PROCESSING (report finalized after MetaPhlAn4 merge + projection)",
                "**Status:** COMPLETE")
(COH/"PROCESS_REPORT.md").write_text(rep)
print("report finalized")
PY

log "writing DONE.flag"
touch "$COH/DONE.flag"
rm -f "$COH/STATUS_IN_PROGRESS.md" 2>/dev/null || true
log "=== FINALIZE COMPLETE ==="
