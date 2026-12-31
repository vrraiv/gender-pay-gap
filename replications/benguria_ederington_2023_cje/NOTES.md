# Replication Notes: `benguria_ederington_2023_cje`

## Citation and source

- **Paper:** Felipe Benguria, Josh Ederington (2023), "Decomposing the effect of trade on the gender wage gap", Canadian Journal of Economics
- **DOI:** 10.1111/caje.12668
- **Archive:** Borealis Dataverse (https://doi.org/10.5683/SP3/JULGCD)
- **Licence:** CC BY-NC 4.0
- **Replication tier:** `tier2_public_microdata_rebuild`

## Program structure and dependencies

- **Total files inventoried:** 66 (60,604,062 bytes)
- **Languages detected:** stata
- **Probable entry-point scripts:** `run.do`, `main job RAIS.do`
- **Detected package dependencies:** stata (estout, esttab, ftools, ivreghdfe, oaxaca, outreg2, ranktest, reghdfe)

## Audit log

- **Status:** `downloaded_and_inventoried`
- **Notes:** Borealis deposit provides master script run.do, all assembly and regression .do files, and 12 auxiliary Stata datasets (trade exposure shocks, Chinese/world imports, minimum wages, regional crosswalks). Primary IBGE Demographic Census (1991, 2000, 2010) and PME extracts are retrieved via PUC-Rio DATAZOOM and linked RAIS files from Brazil's Ministry of Labour.
