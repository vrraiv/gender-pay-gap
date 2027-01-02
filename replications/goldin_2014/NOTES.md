# Replication Notes: `goldin_2014`

## Citation and source

- **Paper:** Claudia Goldin (2014), "A Grand Gender Convergence: Its Last Chapter", American Economic Review 104(4): 1091–1119
- **Paper DOI:** 10.1257/aer.104.4.1091
- **Package DOI:** 10.3886/e112751
- **Archive:** openICPSR E112751 V1 (https://www.openicpsr.org/openicpsr/project/112751/version/V1/view)
- **Replication tier:** `tier1_pushbutton`

## Package contents and data scope

Why do substantial gender earnings gaps persist among college graduates even after men and women reach near-parity in schooling and early-career labour-force attachment? Goldin (2014) argues that the remaining differential arises primarily within detailed occupations rather than across them, driven by convex earnings returns to long and inflexible workweeks in corporate, financial, and legal careers.

The upstream archive `112751-V1.zip` contains 28 files across four folders inside `DataAppendix-2/`. As documented in `README_DataAppendix_GGC.docx`, the individual-level IPUMS Decennial Census, American Community Survey (ACS), and restricted University of Michigan Law School Alumni microdata are not redistributed in raw person-level form. Instead, Goldin archives the complete Stata execution logs, `.smcl` regression transcripts, `.xlsx` result workbooks, and the raw occupation-level O*NET analysis dataset `ONet/OccCharacMerge.dta`.

Our Stata-free harness in `replications/goldin_2014/harness/run_replication.py` materializes the package on demand from Cloudflare R2 via `study_workspace("goldin_2014")` and executes four deterministic verification and estimation blocks, producing 78 validated `EstimateRecord` rows:

1. **Table 1 ACS 2009–2011 causal-tier specifications:** Parses all 18 weighted regressions with heteroskedasticity-consistent standard errors from `Occupations/WageRegswithOccs.log` across four samples of workers aged 25 to 64. Among full-time, full-year college graduates with `N = 964,705`, the female log annual earnings coefficient moves from -0.2851 in the `Tier 2` baseline with an age quartic and race controls to -0.2334 in `Tier 3` after adding log weekly hours, log annual weeks, and post-bachelor's degrees, before reaching -0.1626 in `Tier 4` when absorbing 469 three-digit Census occupation fixed effects. Among all college graduates regardless of work hours with `N = 1,162,638`, the estimate moves from -0.3836 in `Tier 2` to -0.2286 in `Tier 3` and -0.1630 in `Tier 4`. Roughly 70% of the time-adjusted college gap therefore lies within detailed occupations rather than between them.
2. **Figure 1 Census and ACS cohort profiles, 1970 to 2011:** Parses all six `.smcl` logs in `CohortWageGaps/` covering the 1970, 1980, 1990, and 2000 Decennial Censuses alongside the 2004–2006 and 2009–2011 ACS waves. Every parsed `female` baseline coefficient matches `CohortWageGaps/WageGapCohorts_092713.xlsx` with a maximum discrepancy of `0.0`.
3. **Table 3 University of Michigan Law School longitudinal survey:** Parses `Law/CGlawyerLog.log` and cross-checks against `Law/LawyerGraphs.xlsx` for Juris Doctor classes from 1982 to 1991. At Year 5 post-degree with `N = 1,449`, the `Tier 2` gap conditional on law school grade-point average and Law Review membership is -0.1004, narrowing to -0.0455 when adding hours and weeks and to -0.0226 when adding actual job experience and part-time years. By Year 15 with `N = 1,299`, the `Tier 2` penalty expands to -0.5492; conditioning on contemporaneous hours and weeks brings the coefficient to -0.2333, while adding cumulative experience, part-time history, and partnership rank leaves a `Tier 4` penalty of -0.1060. Conditional on weekly hours, Year 15 hourly billing fees show a near-zero gender difference of -0.0035 with a standard error of 0.0366 across `N = 695` practising lawyers.
4. **Figure 3 and Figure 5 occupation-level O*NET regressions:** Merges `ONet/OccCharacMerge.dta` directly with `Occupations/AllOccsWageGaps.xlsx` in Python `pyfixest.feols`. Replicating `ONet/ONet.do` across the 89 high-earning occupations with more than 25 male and 25 female full-time college graduates yields a slope of -0.0593 on Goldin's five-characteristic O*NET time-inflexibility index `N_five`, with an ordinary least squares standard error of 0.0122, an HC1 standard error of 0.0110, and an R-squared of 0.2137. Across the 95 highest male-income occupations, regressing the occupation-specific residual gender gap on the occupational earnings-hours elasticity yields a slope of -0.0681 with an HC1 standard error of 0.0220. Employment-weighted residual college pay gaps average -0.2284 in Business, -0.1914 in Law, -0.1827 in Health, and -0.1024 in Technology and Science.

## Audit log

- **Status:** `replicated_and_verified`
- **Runner:** `replications/goldin_2014/harness/run_replication.py`
- **Outputs:** `replications/goldin_2014/harness/results.json`, `replications/goldin_2014/harness/estimates.json` (`78` validated records)
