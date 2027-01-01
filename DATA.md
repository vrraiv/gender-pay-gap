# Microdata and Benchmark Datasets

Empirical research on the gender pay gap relies on a recurring set of household surveys, longitudinal cohorts, employer-employee registers, and cross-national harmonized datasets. This document describes how `catalog/datasets.jsonl` classifies these sources, which public files are fetched automatically, and how local archives sync with Cloudflare R2.

## Public-only access policy

This project operates without secure research data centre access. As a result, only open direct-download datasets (`open_direct`) and public-use survey extracts (`registration_free` or public academic portals) are staged locally for microdata re-estimation. Restricted administrative and proprietary datasets (`restricted_rdc`) remain catalogued in `catalog/datasets.jsonl` so that every study's data provenance is recorded, while studies relying on those registers enter the meta-analysis through Tier 3 code audits and published estimates rather than local microdata runs, and are excluded from [MANUAL_RETRIEVAL.md](MANUAL_RETRIEVAL.md).

## Access tiers

Every dataset in `catalog/datasets.jsonl` falls into one of four access categories.

- **Open direct download:** Sources marked `open_direct` are public microdata or benchmark panels that `uv run gpg fetch-public-microdata` and `gpg fetch-*` retrieve directly over HTTPS without login. Local holdings include NBER CPS Outgoing Rotation Group individual wage files (`cps_morg`), the UK Government Gender Pay Gap Reporting Service employer-level census from 2017 onward (`uk_gpg_reporting_service`), the 134-country *Child Penalty Atlas* (`child_penalty_atlas`), World Bank Gender Statistics (`world_bank_gender_stats`), Occupational Wages around the World (`oww_global`), and harmonized CPS, NLSY79, and Canadian Labour Force Survey extracts bundled inside unrestricted Tier 1 replication deposits on Borealis, Queen's JAE, and Zenodo.
- **Free account registration:** Sources marked `registration_free` are public-use microdata that require accepting terms of use through a free researcher login or passing an interactive browser check before downloading extracts, including IPUMS CPS, IPUMS USA, PSID, NLSY79 and NLSY97, Statistics Canada public-use microdata files, and OECD PIAAC public-use files.
- **Application-gated scientific use:** Sources marked `application_scientific_use` are anonymized files distributed upon institutional project registration, such as the German Socio-Economic Panel (SOEP), UK Data Service scientific-use surveys, and Eurostat EU-SILC and Structure of Earnings Survey microdata.
- **Restricted administrative or proprietary microdata:** Sources marked `restricted_rdc` are linked employer-employee registers and tax records accessible only inside secure data centres or under firm agreements, including U.S. Census LEHD, Statistics Canada LAD and CEEDD, Danish IDA, Swedish LISA, Norwegian FD-Trygd, German IAB, Portuguese Quadros de Pessoal, and proprietary platform records from firms such as Uber or Hired.com. We would note one exception among administrative registers – Brazilian RAIS de-identified annual establishment-worker files have historically been downloadable from public Ministry of Labour mirrors, placing de-identified RAIS closer to `open_direct` than European tax registers.

## Local storage and Cloudflare R2 mirror

All raw and intermediate microdata live under gitignored directories inside `data/` and mirror to the private Cloudflare R2 bucket `gender-pay-gap` alongside `replications/*/upstream/archive/`:

- **Raw extracts:** `data/raw/<dataset_id>/` holds unmodified extracts and a `manifest.json` file recording SHA-256 checksums and retrieval timestamps.
- **Cleaned tables:** `data/interim/<dataset_id>/` holds Parquet tables standardized to common variable names for Tier 2 and Tier 4 replications.
- **Derived estimates:** `data/processed/` holds study-level and specification-level effect-size tables, which contain no individual-level microdata and are published under CC BY 4.0.
- **Cloud synchronization:** Once `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, and `R2_SECRET_ACCESS_KEY` are configured in `.env`, `uv run gpg r2-push` uploads new archives and raw extracts to `r2://gender-pay-gap`, while `uv run gpg r2-pull` restores them on another machine.
