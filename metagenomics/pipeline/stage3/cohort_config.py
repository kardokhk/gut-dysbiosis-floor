"""Per-cohort wiring: paths + the sample_id ↔ run_accession bridge rule.

`metadata_to_manifest_key` derives the manifest's `sample_key` from a row of
`processed_data/<STUDY>/metadata.tsv` (so we can join SRA run IDs back to the
publication-style metabolome sample IDs).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict


REPO = "/home/kardokhk/work/Omics/analysis"


@dataclass(frozen=True)
class Cohort:
    name: str
    metadata_path: str
    mtb_path: str
    map_path: str
    mpa4_path: str
    bracken_dir: str
    download_manifest_path: str
    metadata_to_manifest_key: Callable[[dict], str]
    mtb_id_to_metadata_key: Callable[[str], str]
    notes: str = ""


def _yachida_meta_to_key(row: dict) -> str:
    # YACHIDA: metadata.Sample is numeric like "10021"; manifest.sample_key is
    # the same numeric ID.
    return str(row["Sample"]).strip()


def _yachida_mtb_to_meta(mtb_id: str) -> str:
    return str(mtb_id).strip()


def _erawijantari_meta_to_key(row: dict) -> str:
    # ERAWIJANTARI: metadata.Sample is "10025.Healthy" or "12345.GC".
    # Manifest sample_key is just the numeric prefix (e.g., "10025").
    return str(row["Sample"]).split(".")[0]


def _erawijantari_mtb_to_meta(mtb_id: str) -> str:
    return str(mtb_id).strip()


def _franzosa_meta_to_key(row: dict) -> str:
    # metadata.Sample like "PRISM.7122", "Validation_LLDeep_0012",
    # "Validation_NLIBD_xxxx". Manifest uses "PRISM_7122" / "LLDeep_0012"
    # (Validation_ prefix dropped per download report).
    s = str(row["Sample"]).strip()
    s = s.replace(".", "_")
    if s.startswith("Validation_"):
        s = s[len("Validation_"):]
    return s


def _franzosa_mtb_to_meta(mtb_id: str) -> str:
    return str(mtb_id).strip()


def _ihmp_meta_to_key(row: dict) -> str:
    # iHMP metadata has site_sub_coll (e.g., "C3011C23") that matches manifest;
    # metadata.Sample is the MGX External_ID (e.g., "CSM5MCVN").
    return str(row.get("site_sub_coll", "")).strip()


def _ihmp_mtb_to_meta(mtb_id: str) -> str:
    # Metabolome mtb.tsv sample IDs match metadata.Sample directly (e.g. "MSM5LLDS")
    return str(mtb_id).strip()


def _mars_meta_to_key(row: dict) -> str:
    # MARS metadata.Sample is "P.T.S" (e.g., "1.T.0"); manifest is
    # "Participant <P> Sample <S>".
    s = str(row["Sample"]).strip()
    parts = s.split(".")
    if len(parts) == 3 and parts[1] == "T":
        return f"Participant {parts[0]} Sample {parts[2]}"
    return s


def _mars_mtb_to_meta(mtb_id: str) -> str:
    return str(mtb_id).strip()


def _wang_meta_to_key(row: dict) -> str:
    return str(row["Sample"]).strip()


def _wang_mtb_to_meta(mtb_id: str) -> str:
    return str(mtb_id).strip()


def _make(name: str, mk: Callable, mk2: Callable, notes: str = "") -> Cohort:
    return Cohort(
        name=name,
        metadata_path=f"{REPO}/metabolomics/processed_data/{name}/metadata.tsv",
        mtb_path=f"{REPO}/metabolomics/processed_data/{name}/mtb.tsv",
        map_path=f"{REPO}/metabolomics/processed_data/{name}/mtb.map.tsv",
        mpa4_path=f"{REPO}/metagenomics/processed/{name}/metaphlan4/merged_abundance.tsv",
        bracken_dir=f"{REPO}/metagenomics/processed/{name}/bracken",
        download_manifest_path=f"{REPO}/metagenomics/raw_metagenomics/data/{name}/download_manifest.tsv",
        metadata_to_manifest_key=mk,
        mtb_id_to_metadata_key=mk2,
        notes=notes,
    )


COHORTS: Dict[str, Cohort] = {
    "YACHIDA_CRC_2019": _make(
        "YACHIDA_CRC_2019", _yachida_meta_to_key, _yachida_mtb_to_meta,
        "Sample IDs are numeric. Shares 127 controls with ERAWIJANTARI."
    ),
    "ERAWIJANTARI_GASTRIC_CANCER_2020": _make(
        "ERAWIJANTARI_GASTRIC_CANCER_2020",
        _erawijantari_meta_to_key, _erawijantari_mtb_to_meta,
        "Sample is numeric.<status>. Manifest key is numeric prefix."
    ),
    "FRANZOSA_IBD_2019": _make(
        "FRANZOSA_IBD_2019", _franzosa_meta_to_key, _franzosa_mtb_to_meta,
        "PRISM/LLDeep/NLIBD subcohorts. NLIBD never deposited (43 samples)."
    ),
    "iHMP_IBDMDB_2019": _make(
        "iHMP_IBDMDB_2019", _ihmp_meta_to_key, _ihmp_mtb_to_meta,
        "Bridge via site_sub_coll (manifest) ↔ metadata. 65 portal-only samples missing."
    ),
    "MARS_IBS_2020": _make(
        "MARS_IBS_2020", _mars_meta_to_key, _mars_mtb_to_meta,
        "Single-end. Sample format <P>.T.<S> ↔ manifest 'Participant P Sample S'."
    ),
    "WANG_ESRD_2020": _make(
        "WANG_ESRD_2020", _wang_meta_to_key, _wang_mtb_to_meta,
        "Direct CON-NNN / Patient ID match."
    ),
}

ORDER = [
    "YACHIDA_CRC_2019",
    "ERAWIJANTARI_GASTRIC_CANCER_2020",
    "FRANZOSA_IBD_2019",
    "iHMP_IBDMDB_2019",
    "MARS_IBS_2020",
    "WANG_ESRD_2020",
]
