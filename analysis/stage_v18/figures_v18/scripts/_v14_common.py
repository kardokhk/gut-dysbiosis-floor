"""v18 shim — kept under the historical name `_v14_common` so the copied
held-out figure scripts (Fig 3, Fig 5, Supp S2/S3/S8/S9) need no import edits.

Re-exports everything from `_v18_common`: the unified study-naming labels
(Surname *et al.* (DISEASE), consortia bare), the v18 output dirs
(stage_v18/figures_v18/{main,supp}), and the v16 scoring/config machinery
(NUCLEUS, COHORTS_CFG, per_sample_score_df, …) reading data unchanged from
stage_v16. Numbers + plot-type encodings are LOCKED from v17; only output
paths and small visual refinements change.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _v18_common import *  # noqa: F401,F403
from _v18_common import (  # noqa: F401  explicit re-export
    NUCLEUS, COHORTS_CFG, load_case_ctrl, full_table_clr_score,
    per_sample_score_df, COHORT_SHORT, COHORT_DISEASE, COHORT_CONTINENT,
    DISEASE_COLOR, DISPLAY_ORDER, STAGE_V14, STAGE_V16, MAIN_DIR, SUPP_DIR,
    set_style, save, panel_label, italic_species,
    PANEL_WIDTH_FULL, PANEL_WIDTH_HALF, MM,
)
