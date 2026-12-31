# Replication study directories

Each subdirectory under `replications/<study_id>/` houses the metadata, file inventory, specification audit, and re-estimation harness for one empirical study of the gender pay gap.

## Directory layout

- `manifest.json`: Structured provenance record validated by `gpg.schema.PackageManifest`. It stores the canonical `study_id`, citation, archive URL and DOI, upstream licence, retrieval status, programming languages detected, entry-point scripts, required datasets, and replication tier.
- `inventory.json`: File-level SHA-256 inventory of every file inside the upstream replication package (`upstream/extracted/`), classified by role (`code_stata`, `code_r`, `code_python`, `code_matlab`, `code_sas`, `data_stata`, `data_tabular`, `data_r`, `documentation`, `output`, or `other`). Tracking `inventory.json` in Git preserves exact provenance and script structure without checking large data binaries or mixed-licence archives into the public repository.
- `NOTES.md`: Study-specific replication notes covering the target estimands, master execution order, external packages or data merges required, and any discrepancies encountered during replication.
- `harness/`: Project-authored scripts (MIT-licensed) that execute, wrap, or re-estimate the upstream specifications and emit standardized rows for the meta-analysis table.
- `upstream/archive/` *(gitignored)*: Unmodified archive files (`.zip`, `.tar.gz`, or individual scripts) as retrieved from Dataverse, Borealis, Zenodo, OSF, GitHub, journal supplements, or openICPSR.
- `upstream/extracted/` *(gitignored)*: Unpacked upstream code and included data files used during local replication runs.
- `outputs/` *(gitignored)*: Local logs, intermediate tables, and diagnostic plots produced when running the study.

## Replication tiers

1. **Tier 1 – Push-button replication (`tier1_pushbutton`):** Both the estimation code and the analysis dataset are openly available and can be run end to end without restricted access.
2. **Tier 2 – Public-microdata rebuild (`tier2_public_microdata_rebuild`):** The replication code is available, while the raw microdata must be fetched separately from a public-use distributor such as CPS MORG, IPUMS, PSID, NLSY, or Statistics Canada PUMFs.
3. **Tier 3 – Code audit on restricted data (`tier3_code_audit_restricted_data`):** The replication programs are available and audited for specification choices, variable definitions, and sample restrictions, while the underlying administrative or proprietary microdata require research data centre access.
4. **Tier 4 – Specification reproduction (`tier4_reproduction_from_text`):** No original author code is available – common for studies published before journal data policies – so the specification is reconstructed on the same public survey wave from the published methods section.
