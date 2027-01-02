# Phase A Manual Retrieval Shortlist

Which browser-gated packages and public microdata extracts give us the highest analytical return before drafting the flagship collider and meta-analysis synthesis? Clearing all 122 entries in [MANUAL_RETRIEVAL.md](MANUAL_RETRIEVAL.md) is unnecessary because more than eighty of those deposits contain only restricted-register scripts for studies whose published tables are already verified in `catalog/estimates.jsonl`. Instead, the sixteen replication packages and two optional IPUMS extracts below unlock ninety per cent of the remaining empirical value. They close our single unextracted landmark paper – Claudia Goldin's 2014 presidential address – and let us re-estimate flagship datasets directly without their endogenous job-cell, rank, or Heckman controls.

Save any downloaded `.zip` or microdata file directly into `inbox/`. You do not need to rename openICPSR downloads such as `112751-V1.zip` or publisher files such as `17489_Data_and_Programs.zip`; running `uv run gpg ingest-inbox` matches and inventories every file on `F:\devstorage\gender-pay-gap`, mirrors it to Cloudflare R2 (`r2://gender-pay-gap`), and evicts local unpacked caches automatically.

## Retrieval status update (January 1, 2027)

- **Retrieved and ingested (`8` packages):** All six Group 3 openICPSR deposits (`goldin_2014`, `blau_kahn_2017`, `agan_cowgill_gee_2025_aejapp`, `mas_pallais_2017_aer`, `sloane_hurst_black_2021`, and `bruns_2019_aej`) are now ingested alongside `bailey_helgerman_stuart_2024_qje` from Group 1 and `cullen_pakzad_hurson_2023_ecta` from Group 2.
- **Deferred due to upstream portal restrictions:** Harvard Dataverse currently enforces a `1 KB` limit on bundled `.zip` downloads alongside paused account creation and HTTP 429 API throttling, requiring tedious file-by-file downloads across the remaining Group 1 items. In Group 2, the Econometric Society supplement URL for `kline_walters_2021` and the University of Chicago Press download link for `sarsons_etal_2021` are currently non-functional upstream.

## Group 1: Harvard Dataverse browser downloads (no account required)

Harvard Dataverse currently pauses new account creation and rate-limits unauthenticated API scripts with HTTP 429, yet interactive browser downloads remain open without sign-in. On each page, click `Access Dataset` and select `Original Format ZIP` (or `Archival Format`).

| Study ID | Paper and empirical payoff for within-study counterfactuals | Direct browser URL | Suggested `inbox/` name |
|---|---|---|---|
| `kline_rose_walters_2022` | Kline, Rose & Walters (2022 *QJE*): 83,643-application Fortune 500 hiring audit microdata for firm-level variance and industry-typing decompositions | https://doi.org/10.7910/DVN/HLO4XC | `kline_rose_walters_2022.zip` |
| `bailey_helgerman_stuart_2024_qje` | Bailey, Helgerman & Stuart (2024 *QJE*): Digitized 1963 Occupational Wage Survey and Equal Pay Act microdata (`Tier 1` vs. `Tier 4` within-city-job cells) | https://doi.org/10.7910/DVN/PIVKHC | `bailey_helgerman_stuart_2024_qje.zip` |
| `biasi_sarsons_2022_qje` | Biasi & Sarsons (2022 *QJE*): Wisconsin public-school teacher salary panel (`N = 579,596`) around Act 10 individual bargaining | https://doi.org/10.7910/DVN/RYUUB9 | `biasi_sarsons_2022_qje.zip` |
| `exley_kessler_2022` | Exley & Kessler (2022 *QJE*): Experimental self-promotion microdata across `13,627` U.S. adults and students | https://doi.org/10.7910/DVN/YSWKHY | `exley_kessler_2022.zip` |
| `wiswall_zafar_2018_qje` | Wiswall & Zafar (2018 *QJE*): Stated-preference workplace-flexibility choice experiment microdata and structural WTP code | https://doi.org/10.7910/DVN/MLOGDL | `wiswall_zafar_2018_qje.zip` |
| `adams_prassl_etal_2025_restat` | Adams-Prassl et al. (2025 *REStat*): Online task-level microdata isolating unpaid caregiving interruptions and piece-rate hourly pay | https://doi.org/10.7910/DVN/ZRJA12 | `adams_prassl_etal_2025_restat.zip` |
| `yu_flores_lagunes_2026_restat` | Yu & Flores-Lagunes (2026 *REStat*): California public-university faculty salary monopsony panel (`Tier 2` vs. rank-conditioned `Tier 4`) | https://doi.org/10.7910/DVN/RYUJAS | `yu_flores_lagunes_2026_restat.zip` |

## Group 2: Publisher supplement downloads (no account required)

These four journal portals block non-browser HTTP clients with Cloudflare challenges while serving direct `.zip` supplements to a normal browser session.

| Study ID | Paper and empirical payoff | Direct browser URL | Suggested `inbox/` name |
|---|---|---|---|
| `kline_walters_2021` | Kline & Walters (2021 *Econometrica*): Audit microdata and shape-constrained GMM code for job-level discrimination bounds | https://www.econometricsociety.org/sites/default/files/17489_Data_and_Programs.zip | `kline_walters_2021.zip` |
| `cullen_pakzad_hurson_2023_ecta` | Cullen & Pakzad-Hurson (2023 *Econometrica*): Supporting Information zip for U.S. pay-transparency equilibrium CPS specifications | https://onlinelibrary.wiley.com/doi/10.3982/ECTA19788 | `cullen_pakzad_hurson_2023_ecta.zip` |
| `sarsons_etal_2021` | Sarsons et al. (2021 *JPE*): Top-35 U.S. economics and sociology tenure and coauthorship panel (`N = 613`) | https://www.journals.uchicago.edu/doi/suppl/10.1086/711401 | `sarsons_etal_2021.zip` |
| `cortes_pan_2019_jole` | Cortés & Pan (2019 *JOLE*): Upstream Stata code for low-skilled immigration instruments and skilled occupational overwork premia | https://www.journals.uchicago.edu/doi/suppl/10.1086/700185 | `cortes_pan_2019_jole.zip` |

## Group 3: openICPSR packages (one free ORCID or Google login)

Signing in once at `openicpsr.org` lets you click `Download This Project` across all six deposits below in a single session.

| Study ID | Project ID | Paper and empirical payoff | Direct openICPSR URL |
|---|---|---|---|
| `goldin_2014` | `E112751` | Goldin (2014 *AER*): *A Grand Gender Convergence* – closes our single unextracted landmark study and tests nonlinear hours convexity | https://www.openicpsr.org/openicpsr/project/112751/version/V1/view |
| `blau_kahn_2017` | `E113913` | Blau & Kahn (2017 *JEL*): Canonical PSID 1980–2010 specification ladder and quantile decomposition code | https://www.openicpsr.org/openicpsr/project/113913/version/V2/view |
| `agan_cowgill_gee_2025_aejapp` | `E198726` | Agan, Cowgill & Gee (2025 *AEJ:App*): Two-sided recruiter salary-history field experiment microdata (`N = 2,048`) | https://www.openicpsr.org/openicpsr/project/198726/version/V1/view |
| `mas_pallais_2017_aer` | `E113162` | Mas & Pallais (2017 *AER*): National call-centre choice experiment and UAS schedule-flexibility microdata | https://www.openicpsr.org/openicpsr/project/113162/version/V1/view |
| `sloane_hurst_black_2021` | `E149061` | Sloane, Hurst & Black (2021 *JEP*): College-major versus post-entry occupation potential-wage indices on U.S. ACS | https://www.openicpsr.org/openicpsr/project/149061/version/V1/view |
| `bruns_2019_aej` | `E113713` | Bruns (2019 *AEJ:App*): West German IAB AKM `.do` scripts to extend our first-stage AKM collider audit table | https://www.openicpsr.org/openicpsr/project/113713/version/V1/view |

## Group 4: Optional IPUMS extracts for Phase B harmonized benchmarks

If you already hold or wish to create a free IPUMS account, staging either or both extracts below in `inbox/` (as `.parquet`, `.csv.gz`, or `.dta`) powers direct re-estimations of Goldin (2014), Sloane, Hurst, and Black (2021), Denning et al. (2022), and Kleven (2022) alongside our own division-bias-corrected benchmark series:

- **IPUMS USA ACS (`usa.ipums.org`, 1-year ACS samples `2009–2023`, filename `ipums_usa_acs_2009_2023.csv.gz` or `.parquet`):** Select `YEAR`, `SAMPLE`, `SERIAL`, `PERWT`, `STATEFIP`, `MET2013`, `AGE`, `SEX`, `RACE`, `HISPAN`, `MARST`, `NCHILD`, `NCHLT5`, `EDUC`, `EDUCD`, `DEGFIELD`, `EMPSTAT`, `CLASSWKR`, `OCC2010`, `IND1990`, `WKSWORK2`, `UHRSWORK`, and `INCWAGE`.
- **IPUMS CPS ASEC (`cps.ipums.org`, March ASEC samples `1968–2024`, filename `ipums_cps_asec_1964_2024.csv.gz` or `.parquet`):** Select `YEAR`, `SERIAL`, `ASECWT`, `STATEFIP`, `AGE`, `SEX`, `RACE`, `HISPAN`, `MARST`, `NCHILD`, `NCHLT5`, `EDUC`, `EMPSTAT`, `CLASSWKR`, `OCC2010`, `IND1990`, `WKSWORK1`, `WKSWORK2`, `UHRSWORKLY`, and `INCWAGE`.
