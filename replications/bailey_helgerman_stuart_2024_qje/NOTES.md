# Replication Notes: `bailey_helgerman_stuart_2024_qje`

How much of the mid-twentieth-century gender pay differential in the United States operated inside identical narrow job titles within the same city and industry? And did the 1963 Equal Pay Act and Title VII of the 1964 Civil Rights Act compress that gap without reducing female employment? Martha Bailey, Thomas Helgerman, and Bryan Stuart address both questions using newly digitized Bureau of Labor Statistics Occupational Wage Surveys from 1958 to 1967. They combine those establishment surveys with decennial Censuses from 1940 to 1970 and March Current Population Survey files from 1962 to 1979. This note documents our Stata-free Python replication of their Harvard Dataverse archive alongside our four-decade historical Census causal-tier counterfactual ladder.

## Citation and source

- **Paper:** Martha J. Bailey, Thomas Helgerman, and Bryan A. Stuart (2024), "How the 1963 Equal Pay Act and 1964 Civil Rights Act Shaped the Gender Gap in Pay", *The Quarterly Journal of Economics* 139(3): 1827–1878.
- **DOI:** `10.1093/qje/qjae006`; archive DOI `10.7910/DVN/PIVKHC`.
- **Archive:** Harvard Dataverse deposit `doi:10.7910/DVN/PIVKHC`, unpacked via `study_workspace("bailey_helgerman_stuart_2024_qje")`.
- **Replication tier:** `tier1_pushbutton`, translated from Stata 17 into chunked vectorized Python using `numpy`, `pandas`, `pyreadstat`, and `pyfixest`.
- **Harness entry point:** `replications/bailey_helgerman_stuart_2024_qje/harness/run_replication.py`, producing `results.json` and `estimates.json`.

## Program structure and microdata pipeline

The unpacked replication package contains eighty-five files totaling 10.61 GB, orchestrated by `replication/code/master.do`. Rather than bundling a single merged regression dataset, the archive supplies raw fixed-width IPUMS extracts, a 6.56 GB complete-count 1940 Census Stata file, and digitized Excel workbooks:

- **Digitized BLS Occupational Wage Surveys and statutory files:** `OWS_Data.xlsx` digitizes published BLS tables across 1958–1959, 1963, and 1966–1967. Meanwhile, `epa_state_year.xlsx` records enactment years for forty-one state equal pay statutes, twenty-two of which took effect prior to 1963. In addition, `Appendix Table 3 Replication Data.xlsx` transcribes twenty-three narrow city-industry-occupation cells presented at the 1963 Senate Equal Pay Hearings. Women earned less than men in eighteen of those twenty-three cells, averaging `-$0.12` per hour in 1963 dollars or `-$1.14` in January 2022 dollars.
- **Fixed-width 1950–1970 Censuses and 1962–1979 CPS ASEC:** `cps_00035.dat` spans 390 MB of 181-byte lines covering the 1962–1979 March CPS. Three companion IPUMS files – `usa_00058.dat` at 313 MB, `usa_00056.dat` at 1.28 GB, and `usa_00047.dat` at 670 MB – hold the 1950 1 per cent, 1960 5 per cent, and 1970 2 per cent Census samples. Replicating the exact cell-imputation equations from `merge_cps_census_v20.do` and `merge_census_v6.do` yields `1,391,455` working-age CPS observations and `5,214,094` working-age 1960 Census records.
- **Complete-count 1940 Decennial Census:** Inspecting `pyreadstat` metadata and `process_1940census_v2.do` confirms that `usa_00361.dta` holds all `87,438,521` person records of the 1940 complete-count Census rather than a 1960 or 1970 extract. Our harness streams fifteen required columns in 2.5-million-row chunks to keep memory usage below 2 GB. Across all `18,174,036` non-farm civilian wage earners aged 25 to 64 in the 1940 population, the unconditional `Tier 1` hourly log wage differential is `-0.4820` with standard error `0.0004`. A deterministic 5 per cent household sample of `909,621` workers supports the full five-step counterfactual ladder.

## Narrow-job OWS replication and federal policy estimates

Replicating `an_decomp63_v3.do` on `OWS_Data.xlsx` reproduces every cell of Online Appendix Table 4 across `82` metropolitan areas and `58` narrow BLS job titles. The 1963 sample spans `4,337` city-occupation-sex cells overall and `1,843` hourly-paid cells. In Panel A, the employment-weighted log wage differential shifts from `-0.3207` in `Tier 1` and `-0.3145` within cities to `-0.1716` within `Tier 4` city and narrow job fixed effects. In Panel B, restricting to hourly-paid plant and custodial jobs shifts the gap from `-0.4397` to `-0.1825` with standard error `0.0160`. Disaggregating further into Manufacturing and Nonmanufacturing subdivisions in 1963 yields `6,002` cells, and absorbing exact `city#industry#occupation` cell fixed effects across `1,168` dual-sex cells leaves a within-cell pay gap of `-0.1361`. Across the 1958–1959, 1963, and 1966–1967 OWS waves (`N = 9,906`), the post-1964 within-job female interaction suggests modest narrow-job convergence of `+0.0079` log points with standard error `0.0044`.

Our Python microdata pipeline also reproduces the paper's two primary federal policy designs in Tables 1 and 2 on the pooled 1950 and 1960 Censuses plus 1962–1975 CPS. The replicated Table 1 estimation sample of `2,360,107` observations differs from the published `2,361,978` count by 0.08 per cent. Female-weighted mean 1960 job-cell hourly wage gaps match published benchmarks to three decimal places: `0.3742` overall against `0.374`, `0.3640` in states with prior equal pay laws against `0.364`, and `0.3923` in states without prior laws against `0.392`.

| Policy specification (`_reallogwagewk`) | Published 1968 spline (`SE`) | Replicated 1968 spline (`SE`) | Replicated simple post-1964 DD/DDD (`SE`) | Replicated `N` |
|---|---:|---:|---:|---:|
| Table 1 Col 1: State EPL design, Women | `0.087 (0.021)` | `0.0867 (0.0208)` | `0.0672 (0.0154)` | 800,141 |
| Table 1 Col 2: State EPL design, Men | `0.054 (0.018)` | `0.0552 (0.0176)` | `0.0333 (0.0118)` | 1,559,966 |
| Table 1 Col 3: State EPL design, Women minus Men DDD | `0.033 (0.010)` | `0.0316 (0.0107)` | `0.0339 (0.0098)` | 2,360,107 |
| Table 2 Col 1: 1960 job-gap design, Women | `0.100 (0.023)` | `0.0986 (0.0231)` | -- | 797,068 |
| Table 2 Col 2: 1960 job-gap design, Men | `-0.007 (0.011)` | `-0.0075 (0.0112)` | -- | 1,360,755 |
| Table 2 Col 3: 1960 job-gap design, All states DDD | `0.107 (0.025)` | `0.1061 (0.0252)` | `0.1285 (0.0110)` | 2,157,823 |
| Table 2 Col 4: 1960 job-gap design, Pre-existing state EPL DDD | `0.060 (0.039)` | `0.0585 (0.0391)` | `0.1185 (0.0166)` | 1,434,325 |
| Table 2 Col 5: 1960 job-gap design, No state EPL DDD | `0.162 (0.034)` | `0.1620 (0.0337)` | `0.1187 (0.0167)` | 723,495 |

Both quasi-experimental designs suggest substantial wage compression after federal enforcement began in 1964. In states that lacked prior state equal pay statutes, women's weekly wages rose by around `0.032` to `0.034` log points relative to men by 1968 in the state-law design. In the cross-cell dose-response design, relative female weekly wages rose by `0.106` log points nationwide and `0.162` log points in states without prior equal pay statutes.

## Four-decade Decennial Census causal-tier counterfactuals

The table below reports our harmonized causal-tier specification ladder on identical non-farm civilian wage-earner samples aged 25 to 64 across the 1940, 1950, 1960, and 1970 Decennial Censuses. Here `Tier 1` is unconditional, while `Tier 2` adds single-year schooling fixed effects, quadratic potential experience, race, and state fixed effects. Next, `Tier 3` adds bracketed weekly hours and annual weeks fixed effects, `Tier 4a` adds broad industry-by-occupation-by-state job cells, and `Tier 4b` adds detailed 3-digit `occ1950` and `ind1950` fixed effects.

| Census wave and pay concept | `N` | `Tier 1` (Raw) | `Tier 2` (+Educ, Pot Exp, Race, State) | `Tier 3` (+Hours & Weeks) | `Tier 4a` (+Broad NOS Cells) | `Tier 4b` (+Detailed `occ1950` & `ind1950`) |
|---|---:|---:|---:|---:|---:|---:|
| 1940 Census (5% sample, hourly log wage) | 909,621 | -0.4802 | -0.4564 | -0.5355 | -0.4309 | -0.4148 |
| 1950 Census (1% sample-line, hourly log wage) | 91,602 | -0.4096 | -0.4134 | -0.5269 | -0.4077 | -0.4017 |
| 1960 Census (5% sample, hourly log wage) | 1,880,820 | -0.4803 | -0.4789 | -0.6122 | -0.4588 | -0.4345 |
| 1970 Census (2% state samples, hourly log wage) | 954,648 | -0.4685 | -0.4550 | -0.5849 | -0.4668 | -0.4560 |
| 1960 Census (5% sample, weekly log wage) | 2,004,466 | -0.6979 | -0.7010 | -0.6160 | -0.4610 | -0.4354 |
| 1970 Census (2% state samples, weekly log wage) | 1,015,852 | -0.6971 | -0.6883 | -0.5921 | -0.4720 | -0.4603 |

There are three substantive patterns across this four-decade Census ladder. First, pre-career formal schooling and potential experience in `Tier 2` leave mid-century total pay gaps almost unchanged. In 1960, adjusting for education, potential experience, race, and state moves the gap only from `-0.4803` to `-0.4789` for hourly pay and from `-0.6979` to `-0.7010` for weekly pay, as employed women held slightly higher average schooling than employed men. Second, conditioning on bracketed hours and weeks in `Tier 3` narrows weekly log pay differentials from `-0.7010` to `-0.6160` in 1960, yet widens imputed hourly log pay differentials from `-0.4789` to `-0.6122`. That pattern likely reflects division bias when annual earnings divided by cell-imputed hours and weeks are regressed on those same schedule brackets. Third, comparing the 1960 Census `Tier 4b` coefficient across 3-digit `occ1950` and `ind1950` codes (`-0.4345`) against the 1963 BLS OWS within-job differential (`-0.1716` or `-0.1361`) indicates that 3-digit Census occupation categories mask substantial sorting across narrow job titles inside the same Census occupation.
