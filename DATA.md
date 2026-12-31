# Microdata and Benchmark Datasets

Empirical research on the gender pay gap relies on a recurring set of household surveys, longitudinal cohorts, employer-employee registers, and cross-national harmonized datasets. This document describes how `catalog/datasets.jsonl` classifies these sources and where local extracts reside on disk.

## Access tiers

Every dataset in `catalog/datasets.jsonl` falls into one of four access categories:

- **Open direct download (`open_direct`):** Public microdata or aggregated benchmark files that can be fetched over HTTPS without interactive registration, such as pre-harmonized CPS outgoing rotation group extracts, World Bank and ILO gender wage series, or study-bundled replication extracts on Dataverse and Zenodo.
- **Free account registration (`registration_free`):** Public-use microdata that require accepting terms of use through a free researcher login before downloading extracts, including IPUMS CPS, IPUMS USA (ACS and Decennial Census), PSID, NLSY79 and NLSY97, and OECD PIAAC public-use files.
- **Application-gated public or scientific use (`application_scientific_use`):** Anonymized scientific-use files distributed to affiliated researchers upon project registration, such as the German Socio-Economic Panel (SOEP), the UK Data Service (UK LFS, BHPS, Understanding Society), and Eurostat EU-SILC and Structure of Earnings Survey microdata.
- **Restricted administrative or proprietary microdata (`restricted_rdc`):** Linked employer-employee registers and tax records accessible only inside secure research data centres or through firm-specific agreements, including U.S. Census LEHD, Statistics Canada LAD and CEEDD/RDC files, Danish IDA registers, Swedish LISA, Norwegian FD-Trygd, German IAB (LIAB and SIAB), Portuguese Quadros de Pessoal, Brazilian RAIS identified files, and proprietary platform records (for example, Uber or Hired.com). Note that Brazilian RAIS de-identified annual establishment-worker files have historically been publicly downloadable from Brazil's Ministry of Labour FTP and public cloud mirrors, placing de-identified RAIS closer to `open_direct` than European tax registers.

## Local storage rules

All raw and intermediate microdata live under gitignored directories inside `data/`:

- `data/raw/<dataset_id>/`: Unmodified extracts and codebooks downloaded from statistical agencies or public mirrors.
- `data/interim/<dataset_id>/`: Cleaned Parquet tables standardized to common variable names for Tier 2 and Tier 4 replications.
- `data/processed/`: Derived study-level and specification-level effect-size tables (`meta_estimates.csv` and summaries), which contain no individual-level microdata and are safe for publication under CC BY 4.0.
