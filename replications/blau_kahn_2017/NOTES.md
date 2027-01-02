# Replication Notes: `blau_kahn_2017`

## Citation and source

- **Paper:** Francine D. Blau and Lawrence M. Kahn (2017), "The Gender Wage Gap: Extent, Trends, and Explanations", Journal of Economic Literature 55(3): 789–865
- **Paper DOI:** 10.1257/jel.20160995
- **Package DOI:** 10.3886/e113913v2
- **Archive:** openICPSR E113913 V2 (https://www.openicpsr.org/openicpsr/project/113913/version/V2/view)
- **Replication tier:** `tier1_pushbutton`

## Package contents and causal-tier design

How sensitive are long-run estimates of the United States gender hourly wage gap to conditioning on post-entry occupational sorting, industry affiliation, and weekly hours? Blau and Kahn (2017) document thirty-year wage convergence using both the Panel Study of Income Dynamics (PSID) and the March Current Population Survey Annual Social and Economic Supplement (CPS ASEC).

In Version 2 of openICPSR E113913, the authors bundle `20160995_CPS_reg.dta` containing 344,287 individual March CPS records across seven survey waves – 1981, 1990, 1999, 2007, 2009, 2011, and 2013, corresponding to calendar earnings years 1980, 1989, 1998, 2006, 2008, 2010, and 2012 – alongside `20160995_blau_kahn_jel_cps_table_1.do.txt` and `20160995_blau_kahn_jel_psid_data_analysis.do.txt`. Per `CHANGES.txt`, the PSID microdata file was moved to a separate openICPSR deposit (`10.3886/E210483V1`). Crucially, `20160995_CPS_reg.dta` already contains the exact harmonized schooling, degree, potential experience, 15-category industry, 21-category occupation, and detailed three-digit `adj_occ` and `adj_ind` variables mirroring the authors' PSID specification.

Our Python harness in `replications/blau_kahn_2017/harness/run_replication.py` loads `20160995_CPS_reg.dta` via `study_workspace("blau_kahn_2017")` and produces 131 validated `EstimateRecord` rows across two complementary blocks:

1. **Exact Table 1 CPS replication (`source_type = "replicated_original"`):** Translates `20160995_blau_kahn_jel_cps_table_1.do.txt` on full-time non-farm wage-and-salary workers aged 25 to 64 with at least 26 weeks worked and real hourly wages of at least \$2 in 2010 personal consumption expenditure dollars. Replicated female-to-male wage ratios match Blau and Kahn's published Table 1 Panel B benchmarks across every wave: in 1980 with `N = 34,912`, the raw log gap is -0.4533 at the mean (ratio 0.6355), -0.3754 at the 10th percentile (0.6870), -0.4799 at the median (0.6189), and -0.4418 at the 90th percentile (0.6429); by 2010 with `N = 44,947`, the raw log gap is -0.1952 at the mean (0.8227), -0.1322 at the 10th percentile (0.8762), -0.1957 at the median (0.8222), and -0.2664 at the 90th percentile (0.7661); in 2012 with `N = 45,295`, the raw mean gap reaches -0.1901 (0.8269).
2. **Four-tier causal counterfactual ladder (`source_type = "replicated_harmonized"`):** Estimates nested weighted least squares, male-slope Blinder-Oaxaca (`oaxaca_blinder`), high-dimensional fixed effects (`pyfixest.feols`), and Firpo, Fortin, and Lemieux (2009) recentered influence function quantile models (`rif_quantile`) on identical samples. In 2012 full-time data, conditioning on `Tier 2` pre-career human capital widens the raw gap from -0.1901 to -0.2355 because employed women hold higher educational attainment than employed men. Adding `Tier 4` Blau-Kahn occupation, industry, and government controls shifts the coefficient by +0.0566 log points to -0.1789 under pooled least squares, -0.1625 under male-slope Oaxaca weights, and -0.1561 under 493 detailed occupation and 252 industry fixed effects. We also estimate the full four-tier ladder on all full-time and part-time workers (`N = 41,048` to `53,264`) and incorporate collective bargaining coverage on the outgoing-rotation earner-study subsample (`union > 0`, where IPUMS code `0` denotes non-interviewed rotations rather than non-union status).

We would note one limitation of the CPS relative to the PSID. Because the CPS measures potential rather than actual cumulative work experience, career interruptions remain unmeasured in `Tier 2`, which likely accounts for the roughly 5 to 6 log-point wider conditional penalties observed in the CPS relative to Blau and Kahn's PSID estimates.

## Audit log

- **Status:** `replicated_and_verified`
- **Runner:** `replications/blau_kahn_2017/harness/run_replication.py`
- **Outputs:** `replications/blau_kahn_2017/harness/results.json`, `replications/blau_kahn_2017/harness/estimates.json` (`131` validated records)
