# gut-dysbiosis-floor

Code for a cross-disease gut microbiome meta-analysis. Across 15 publicly
available shotgun metagenomic cohorts spanning 8 diseases, the study identifies
a shared 142-species commensal-depletion floor that is consistently lost in
case samples, and distils from it an 18-species transferable nucleus whose
depletion projects onto held-out cohorts. The repository contains the
metagenomic preprocessing and profiling pipeline together with the downstream
statistical and figure-generation code used to derive these results.

## Repository scope

This is a **code-only** repository. It contains:

- the metagenomics preprocessing and taxonomic/functional profiling pipeline
  (`metagenomics/pipeline/`), including metabolite harmonisation and the
  downstream pipeline stages;
- the per-stage downstream analysis and figure-generation scripts
  (`analysis/stage*/scripts/`, the Python, R and shell sources only);
- project scaffolding (this README, the conda environment spec, the licence).

It deliberately does **not** contain:

- raw or aligned sequencing data;
- large intermediate matrices (taxon/function tables, network edge dumps,
  serialised `.rds`/`.pkl`/`.npy`/`.parquet` objects);
- reference databases and host-removal indices;
- the manuscript, which is maintained separately;
- build artifacts, caches and OS cruft.

These exclusions are enforced by `.gitignore`. The scientific outputs and
figures are reproducible from the tracked code given the inputs below.

## Data availability

Raw sequencing data are not redistributed here. Every input cohort is public:
the accessions are listed in Table S1 of the accompanying paper and can be
downloaded directly from the relevant repositories (for example ENA, SRA or
DDBJ) using those accessions.

Reference resources used by the pipeline are obtained from their original
providers:

- HMDB 5.0 (Human Metabolome Database) for metabolite harmonisation;
- CHOCOPhlAn January 2025 SGB release (for MetaPhlAn 4 / HUMAnN 3);
- UHGG v2.0 (Unified Human Gastrointestinal Genome catalogue);
- a GRCh38 bowtie2 index for host-read removal.

## Software environment

The Python analysis stack is captured in `environment.yml` and is intended to
be created with conda or mamba:

```
conda env create -f environment.yml
conda activate gut-dysbiosis-floor
```

This provides Python (>= 3.10) with pandas, numpy, scipy, scikit-learn,
statsmodels, matplotlib, scikit-bio and networkx.

The following components are installed separately because they are not Python
packages:

- **R toolchain:** ANCOM-BC2 (ANCOMBC), MMUPHin, mixOmics (DIABLO), MintTea
  and Maaslin2, used for differential abundance, batch-aware meta-analysis and
  multi-omic integration.
- **External tools:** fastp (read QC and trimming), bowtie2 (host removal
  against GRCh38), Kraken2 (read-level classification), MetaPhlAn 4 (marker-based
  taxonomic profiling) and HUMAnN 3 (functional profiling). MetaPhlAn 4 and
  HUMAnN 3 use the CHOCOPhlAn January 2025 SGB release.

## Repository layout

```
metagenomics/
  pipeline/            preprocessing + profiling + downstream pipeline code
                       (QC, host removal, Kraken2, MetaPhlAn 4, HUMAnN 3,
                        metabolite harmonisation, and stage3-7 steps)

analysis/
  stage*/scripts/      per-stage downstream statistics and figure generation
```

Orchestration is hand-rolled shell rather than a workflow manager: studies are
driven through the pipeline by a per-study driver plus a watcher and per-wave
orchestrators, with sentinel flag files marking completion. There is no
Snakemake or Nextflow.

The `analysis/stage*` directories correspond to successive analysis iterations.
At a high level the downstream work proceeds through: discovery-stage
meta-analysis across cohorts; selection of the depletion floor and the
transferable nucleus with held-out projection; microbe-metabolite network
construction; functional (gene-content) characterisation of the nucleus; and
the assembly of the main and supplementary figures. Only the scripts in each
`scripts/` directory are tracked; their large outputs are regenerated locally.

## How to reproduce

At a high level:

1. **Preprocess.** Download the public cohorts (Table S1 accessions), then run
   read QC and trimming (fastp) and host-read removal (bowtie2 vs GRCh38).
2. **Profile.** Generate read-level (Kraken2) and marker-based (MetaPhlAn 4)
   taxonomic profiles and functional profiles (HUMAnN 3); harmonise the paired
   metabolomics against HMDB 5.0.
3. **Discovery meta-analysis.** Run per-cohort differential abundance and a
   batch-aware cross-cohort meta-analysis to define the shared commensal-depletion
   floor.
4. **Nucleus selection and held-out projection.** Distil the transferable
   nucleus from the floor and project its depletion onto held-out cohorts.
5. **Microbe-metabolite networks.** Build and analyse the microbe-metabolite
   association networks.
6. **Figures.** Regenerate the main and supplementary figures from the stage
   figure scripts.

Each step is driven by the scripts in the corresponding `metagenomics/pipeline/`
or `analysis/stage*/scripts/` directory.

## Citation

If you use this code, please cite the accompanying paper:

> Kaka Bra, K. and Claesson, M. (2026). *A shared depletion of fibre-fermenting
> commensal species defines a common floor of disease-associated gut dysbiosis
> across eight diseases.* (Manuscript.)

University College Cork / APC Microbiome Ireland.

## Licence

Released under the MIT Licence. See `LICENSE`.
