# Replication Study Directories

Each subdirectory under `replications/<study_id>/` houses the metadata, file inventory, specification audit, and re-estimation harness for one empirical study of the gender pay gap.

## Directory layout

- **Manifest:** `manifest.json` is a structured provenance record validated by `gpg.schema.PackageManifest`. It stores the canonical `study_id`, citation, archive URL and DOI, upstream licence, retrieval status, programming languages detected, entry-point scripts, required datasets, and replication tier.
- **Inventory:** `inventory.json` records the SHA-256 checksum and byte size of every file inside the unpacked upstream package, classified into code, data, and documentation roles. Tracking `inventory.json` in Git preserves script structure and provenance without checking large data binaries or mixed-licence archives into the public repository.
- **Notes:** `NOTES.md` summarizes the study's target estimands, master execution order, external packages or data merges required, and any discrepancies encountered during replication.
- **Harness:** `harness/` contains MIT-licensed scripts written for this project that execute, wrap, or re-estimate the upstream specifications and emit standardized rows for the meta-analysis table.
- **Upstream archive:** `upstream/archive/` holds unmodified `.zip` or `.tar.gz` bundles and scripts retrieved from Dataverse, Borealis, Zenodo, OSF, GitHub, journal supplements, or openICPSR, and is ignored by Git.
- **Upstream extracted:** `upstream/extracted/` holds unpacked upstream code and bundled data files used during local replication runs, and is ignored by Git.
- **Outputs:** `outputs/` holds local logs, intermediate tables, and diagnostic plots produced when running the study, and is ignored by Git.

## Replication tiers

1. **Push-button replication:** Studies classified as `tier1_pushbutton` provide both estimation code and analysis data openly so that the package can run end to end without restricted access.
2. **Public-microdata rebuild:** Studies classified as `tier2_public_microdata_rebuild` provide replication code, while the raw survey data must be fetched separately from a public-use distributor such as CPS MORG, IPUMS, PSID, NLSY, or Statistics Canada.
3. **Code audit on restricted data:** Studies classified as `tier3_code_audit_restricted_data` provide replication programs that we audit for specification choices and variable definitions, while the underlying administrative or proprietary microdata require research data centre access.
4. **Specification reproduction:** Studies classified as `tier4_reproduction_from_text` have no archived author code – a common case before journal data policies – so the specification is reconstructed on the matching public survey wave from the published methods section.
