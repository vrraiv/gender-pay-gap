# Replication Notes: `perova_reynolds_schmutte_2025_jhr`

## Citation and source

- **Paper:** Elizaveta Perova, Sarah Reynolds, Ian Schmutte (2025), "Does the Gender Wage Gap Influence Intimate Partner Violence in Brazil? Evidence from Administrative Health Data", Journal of Human Resources
- **DOI:** 10.3368/jhr.0421-11603r4
- **Archive:** Zenodo (https://zenodo.org/records/7920410)
- **Licence:** cc-by-4.0
- **Replication tier:** `tier2_public_microdata_rebuild`

## Program structure and dependencies

- **Total files inventoried:** 64 (317,153 bytes)
- **Languages detected:** r, stata
- **Probable entry-point scripts:** none automatically detected
- **Detected package dependencies:** stata (binscatter, estout, esttab, ivreghdfe, reghdfe); r (RCurl, data.table, devtools, downloader, dplyr, foreign, haven, microdadosBrasil, read.dbc, tidyverse)

## Audit log

- **Status:** `downloaded_and_inventoried`
- **Notes:** JHR Zenodo replication archive (record 7920410) with 41 Stata .do files (including PRS_JHR_MAIN.do and clean_RAIS.do) and 7 R/Rmd scripts that programmatically download public Brazilian DATASUS, IBGE Census/PNAD, and RAIS microdata.
