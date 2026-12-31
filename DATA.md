# Microdata and Benchmark Datasets

Empirical research on the gender pay gap relies on a recurring set of household surveys, longitudinal cohorts, employer-employee registers, and cross-national harmonized datasets. This document describes how `catalog/datasets.jsonl` classifies these sources and where local extracts reside on disk.

## Access tiers

Every dataset in `catalog/datasets.jsonl` falls into one of four access categories.

- **Open direct download:** Sources marked `open_direct` are public microdata or aggregated benchmark files that can be fetched over HTTPS without interactive registration, such as pre-harmonized CPS outgoing rotation group extracts, World Bank and ILO gender wage series, or study-bundled replication extracts on Dataverse and Zenodo.
- **Free account registration:** Sources marked `registration_free` are public-use microdata that require accepting terms of use through a free researcher login before downloading extracts, including IPUMS CPS, IPUMS USA, PSID, NLSY79 and NLSY97, and OECD PIAAC public-use files.
- **Application-gated scientific use:** Sources marked `application_scientific_use` are anonymized files distributed to affiliated researchers upon project registration, such as the German Socio-Economic Panel (SOEP), the UK Data Service surveys, and Eurostat EU-SILC and Structure of Earnings Survey microdata.
- **Restricted administrative or proprietary microdata:** Sources marked `restricted_rdc` are linked employer-employee registers and tax records accessible only inside secure research data centres or through firm agreements. Examples include U.S. Census LEHD, Statistics Canada LAD and CEEDD files, Danish IDA registers, Swedish LISA, Norwegian FD-Trygd, German IAB files, Portuguese Quadros de Pessoal, and proprietary platform records from firms such as Uber or Hired.com. We would note one exception among administrative registers – Brazilian RAIS de-identified annual establishment-worker files have historically been downloadable from Brazil's Ministry of Labour servers and public mirrors, placing de-identified RAIS closer to `open_direct` than European tax registers.

## Local storage rules

All raw and intermediate microdata live under gitignored directories inside `data/`.

- **Raw extracts:** `data/raw/<dataset_id>/` holds unmodified extracts and codebooks downloaded from statistical agencies or public mirrors.
- **Cleaned tables:** `data/interim/<dataset_id>/` holds Parquet tables standardized to common variable names for Tier 2 and Tier 4 replications.
- **Derived estimates:** `data/processed/` holds study-level and specification-level effect-size tables, which contain no individual-level microdata and are published under CC BY 4.0.
