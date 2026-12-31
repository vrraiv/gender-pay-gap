# Data and upstream code licence

**Compiled catalogues and meta-analytic tables** created for this repository – that is, the structured records in `catalog/`, the replication manifests and file inventories in `replications/*/manifest.json` and `replications/*/inventory.json`, and the harmonized effect-size tables in `data/processed/` – are licensed under the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0).

**Replication harness code** written for this project under `src/` and `replications/*/harness/` is licensed under the MIT License in [LICENSE](LICENSE).

## What is not covered

- **Third-party replication packages** downloaded into `replications/*/upstream/` remain under the licences chosen by their authors and hosting archives, such as CC BY 4.0, CC0, MIT, BSD, or publisher-specific academic replication terms on Harvard Dataverse, Borealis, Zenodo, OSF, GitHub, and openICPSR. Those upstream archives and unpacked bundles are excluded from Git tracking so that this repository does not redistribute third-party data or code without explicit licence clearance. Each study's `manifest.json` records the upstream source URL, DOI, and stated licence.
- **Public-use and restricted microdata** stored locally under `data/raw/` and `data/external/` – including extracts from CPS, IPUMS, PSID, NLSY, Statistics Canada PUMFs, SOEP, UK Data Service, EU-SILC, PIAAC, and national administrative registers – remain subject to the terms of use of their respective statistical agencies and data distributors. None of those microdata files are committed to this repository.
- **Published articles and working papers** saved locally under `literature/pdfs/` remain under copyright of their authors or publishers and are excluded from Git tracking.
