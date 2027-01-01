# Canadian Labour Force Survey and Borealis CJE/CPP Replications (Shard `w2b_canada_lfs_cje`)

Why did convergence in the Canadian gender pay gap slow after the mid-1990s despite women overtaking men in university attainment and union coverage? And why do gender earnings gaps vary so sharply across Canadian provinces? This report documents the Stata-free Python and R 4.5.1 replications conducted for Wave 2 Shard B in `w2b_canada_lfs_cje`. We draw on five Borealis replication archives from the Canadian Journal of Economics (CJE) and Canadian Public Policy (CPP), paired with 42 years of Statistics Canada Labour Force Survey (LFS) public-use microdata from 1976 to 2017 and two administrative tax-record child-penalty releases. Together, the five harnesses produce 279 validated `EstimateRecord` rows in `catalog/estimate_shards/w2b_canada_lfs_cje.jsonl` across seven canonical Canadian studies.

## Scope and Microdata Audit Findings

Before examining the econometric estimates, it is necessary to set out three data-cleaning details uncovered during our audit of the raw LFS and Borealis extracts. Getting any of these details wrong would distort hours, industry controls or child-penalty units across hundreds of thousands of observations.

1. **Implied decimal scaling in LFS usual weekly hours:** In the bundled 2016 and 2017 LFS files, `data/raw/statscan_lfs_pumf/lfs16.dta` and `lfs17.dta`, 87.7 per cent of employed records store usual weekly hours (`uhrsmain` and `utothrs`) in tenths of an hour from fixed-width extraction – for example, `375.3` for 37.5 hours – while 12.3 per cent store unscaled hours. Following line 12 of Nicole Fortin's script `Fig3_grhrbycohort7617_V4.do`, our loader divides values above 99.0 by ten after integer truncation. By contrast, `lfs15.dta` stores hours unscaled and nominal hourly wages in cents.
2. **Occupation transition in the 2016 LFS extract:** During Statistics Canada's transition to the 2016 National Occupational Classification, the bundled `lfs16.dta` file populates 18-category industry codes (`naics_18`) across all 729,646 employed rows while leaving `naics_43` and `noc01_47` empty. Both `lfs15.dta`, with 43 industries and 47 occupations across 726,974 employed rows, and `lfs17.dta`, with 21 industries and 40 occupations across 740,549 employed rows, provide complete coverage. We therefore set `controls_occupation` to false on 2016 specifications and run full occupation-and-industry decompositions on the 2015 and 2017 waves.
3. **Proportion units in the Canadian Child Penalty Atlas:** Although the documentation for `penalties_atlas.xls` refers to percentage units, inspection of the workbook confirms that all 4,496 Census Division estimates and confidence bounds are stored as proportions in `[-1.0, 1.0]`, such as `-0.3888` for a 38.9 per cent maternal earnings drop. All `child_penalty_pct` rows in our shard preserve these proportion units under the `female_minus_male_sign` convention.

Scanning the 35,672,053 prime-age records for ages 25 to 64 in `temp76_17.dta` reproduces Fortin's long-run participation and hours benchmarks. Nationally, female labour force participation rose from 48.6 per cent in 1976 to 77.4 per cent in 2017, narrowing the gender participation gap from `-43.0` to `-8.6` percentage points. Over the same four decades, the female-to-male weekly hours ratio climbed from `0.6445` to `0.8704`. In Quebec, female participation trailed the national average by 6.2 percentage points in 1976, at `42.4%` against `48.6%`. Post-1997 subsidized childcare and parental-leave reforms coincided with a sustained reversal; by 2017, Quebec women participated at `78.9%`, exceeding the national female rate by 1.5 percentage points.

## Top-Quantile Glass Ceilings and the Harmonized LFS Ladder

Fortin (2019) argues that the stall in Canadian pay convergence stems largely from growing earnings dispersion at the top of the distribution, where men remain heavily concentrated. Pooling 1.53 million prime-age paid-employee records across the 2015, 2016 and 2017 LFS waves in `replications/fortin_2019_cje/harness/run_replication.py` confirms this skew. Roughly 92.9 per cent of female employees sit below the overall 90th hourly wage percentile, compared with 87.2 per cent of men. Women's representation falls steadily further up the tail: 6.62 per cent of women versus 11.33 per cent of men earn between the 90th and 99th percentiles, 0.48 per cent versus 1.32 per cent earn between the 99th and 99.9th percentiles, and 0.02 per cent versus 0.17 per cent reach the top 0.1 per cent.

The table below shows Firpo, Fortin and Lemieux (2009) unconditional quantile Recentered Influence Function (RIF) regressions via `gpg.stata_tools.rif_quantile`. Outcomes are log real hourly wages in 2010 Canadian dollars for paid employees aged 25 to 64 in 2015 and 2017.

| Quantile | 2015 Unconditional | 2015 Full Controls | 2017 Unconditional | 2017 Full Controls |
|---|---:|---:|---:|---:|
| P10 (`tau = 0.10`) | -0.1624 (0.0030) | -0.1083 (0.0035) | -0.1385 (0.0027) | -0.1029 (0.0032) |
| P50 (`tau = 0.50`) | -0.1798 (0.0024) | -0.1085 (0.0023) | -0.1652 (0.0023) | -0.1074 (0.0023) |
| P90 (`tau = 0.90`) | -0.1254 (0.0026) | -0.1115 (0.0030) | -0.1273 (0.0027) | -0.1168 (0.0031) |
| P99 (`tau = 0.99`) | -0.1469 (0.0060) | -0.1550 (0.0078) | -0.1447 (0.0063) | -0.1452 (0.0084) |

A naive reading of the unconditional quantiles might suggest that Canada lacks a glass ceiling, because the raw gap in 2017 is smaller at the 90th percentile, at `-0.1273`, than at the median, at `-0.1652`. Rather, high unionized public-sector pay in teaching, nursing and public administration compresses the raw gender gap near the 90th percentile. Once we condition on detailed occupation, industry, collective-bargaining coverage, public-sector status, tenure, education and part-time hours, the quantile penalty rises monotonically into the upper tail. It reaches `-0.1452` at the 99th percentile in 2017 and `-0.1550` in 2015. Similarly, in Fortin's pooled Blinder-Oaxaca specification for Table A1, adding top-centile indicators absorbs `-0.0362` log points in 2015 and `-0.0352` in 2017. That addition reduces the unexplained national gap from `-0.1144` to `-0.0821` in 2015 and from `-0.1118` to `-0.0792` in 2017.

We also test two benchmark claims from the Canadian Public Policy literature using our harmonized four-step LFS ladder:

- **Provincial resource booms:** Following Schirle (2015), the table below tracks the four-step log hourly wage gap across three resource-intensive provinces – Alberta, Saskatchewan and Newfoundland and Labrador – alongside Ontario, Quebec and British Columbia.
- **Full-time hourly wages versus weekly earnings:** Following Baker and Drolet (2010), we restrict the 2017 LFS to full-time employees working 30 or more hours per week, leaving 456,366 observations. Their raw log hourly wage gap is `-0.1297`, whereas their raw log weekly earnings gap is `-0.1907`, matching 2015 values of `-0.1367` versus `-0.2008`. That 6.1 to 6.4 log-point wedge comes from men working longer hours than women within full-time employment. Even after full occupation, industry and institutional controls, the 2017 full-time weekly gap of `-0.1452` remains 3.0 log points wider than the controlled hourly gap of `-0.1148`.

| Province (LFS Wave) | Sample $N$ | Step 1: Raw | Step 2: + Human Capital | Step 3: + Occ & Ind FE | Step 4: + Union/Public/Tenure/FT | Oaxaca Industry Sorting |
|---|---:|---:|---:|---:|---:|---:|
| Alberta (2015) | 58,243 | -0.2175 | -0.2444 | -0.1178 | -0.1090 | -0.0556 |
| Saskatchewan (2015) | 37,222 | -0.1864 | -0.2220 | -0.1273 | -0.1176 | -0.0464 |
| Newfoundland & Labrador (2015) | 16,944 | -0.2448 | -0.2738 | -0.1405 | -0.1315 | -0.0821 |
| Ontario (2015) | 137,097 | -0.1573 | -0.1805 | -0.1292 | -0.1194 | -0.0340 |
| Quebec (2015) | 86,961 | -0.1019 | -0.1368 | -0.1132 | -0.1041 | -0.0337 |
| British Columbia (2015) | 56,396 | -0.1895 | -0.2043 | -0.1172 | -0.1071 | -0.0370 |
| Alberta (2017) | 58,589 | -0.2133 | -0.2413 | -0.1342 | -0.1241 | -0.0731 |
| Newfoundland & Labrador (2017) | 16,239 | -0.1534 | -0.1943 | -0.1057 | -0.0985 | -0.0727 |
| Ontario (2017) | 138,243 | -0.1489 | -0.1779 | -0.1232 | -0.1119 | -0.0314 |
| Quebec (2017) | 90,038 | -0.0989 | -0.1374 | -0.1036 | -0.0969 | -0.0492 |

The provincial ladder shows how resource extraction shapes regional pay disparities. In 2015, raw gaps in Newfoundland and Labrador, at `-0.2448`, and Alberta, at `-0.2175`, exceeded Quebec's raw gap of `-0.1019` by more than 11 log points. Conditioning on human capital in Step 2 widened those gaps to `-0.2738` and `-0.2444` because women in resource provinces hold higher average educational credentials than men. Adding detailed occupation and industry fixed effects in Step 3 eliminates almost all of this inter-provincial spread. Alberta's gap falls by 12.7 log points to `-0.1178`, while Newfoundland's falls by 13.3 log points to `-0.1405`, supporting Schirle's view that male concentration in high-rent mining, oil, gas and construction industries drives provincial divergence.

## Unions, Public-Sector Compression and Academic Progression

Replicating Card, Lemieux and Riddell (2020) in `replications/card_lemieux_riddell_2020_cje/harness/run_replication.py` shows how institutional shifts reversed the role of unions in the gender wage gap. The script runs across November 2015 Canadian LFS microdata (`lfs15.dta`, $N = 46,342$) and U.S. Current Population Survey extracts (`short73.dta`, $N = 73,689$, and `morg2015.dta`, $N = 91,756$). Our Python replication matches Card, Lemieux and Riddell's `Table2a.xls` benchmarks to four decimal places on 2015 union coverage, at `28.82%` for men and `31.96%` for women, as well as raw log wage gaps of `-0.1601` overall, `-0.2083` among non-union workers and `-0.0771` among union workers.

| Country and Wave | Pooled Raw | Skill-Adjusted | + Union & Public | Non-Union Raw | Union Raw | Private Union | Public Union |
|---|---:|---:|---:|---:|---:|---:|---:|
| U.S. May CPS (1973–74) | -0.4039 | -0.3899 | -0.3544 | -0.3761 | -0.3421 | -0.4210 | -0.1727 |
| Canada Survey (1984, Table 2a) | -0.2989 | n/a | n/a | -0.3115 | -0.1971 | n/a | n/a |
| Canada LFS (2015) | -0.1601 | -0.1763 | -0.2003 | -0.2083 | -0.0771 | -0.2622 | -0.0851 |
| U.S. CPS MORG (2015) | -0.1653 | -0.2131 | -0.2088 | -0.1705 | -0.1090 | -0.1778 | -0.1124 |

We would make two observations from this cross-country comparison. First, in the 1973–74 U.S. survey, men were more than twice as likely to be unionized as women, at `30.75%` against `14.11%`. Controlling for union and public-sector status therefore reduced the skill-adjusted gender gap by 3.6 log points, from `-0.3899` to `-0.3544`. Second, by 2015 Canadian women had surpassed men in collective-bargaining coverage due to high union density in the public sector. Within Canadian public-sector union jobs, the gender log wage gap is compressed to `-0.0851`, or `-0.0914` after skill controls, compared with `-0.2257` in private non-union jobs and `-0.2622` in private union jobs. As a result, conditioning on union coverage and public-sector employment in 2015 Canada widens the unexplained gender wage gap from `-0.1763` to `-0.2003`.

At the upper end of the high-skill market, our replication of Fortin (2025) in `replications/fortin_2025_cje/harness/run_replication.py` tracks career progression among PhD economists. On the 2010–2017 Econ Job Market, female candidates are 3.82 percentage points less likely than men to place at a Top-50 research institution (`-0.0382`, SE `0.0104`) and 3.52 percentage points less likely to secure an assistant professorship (`-0.0352`, SE `0.0156`). Offsetting shares enter postdoctoral (`+0.0208`) and non-academic (`+0.0375`) roles. Oaxaca-Blinder decompositions suggest that PhD program rank (`-0.0094`) and subfield specialization (`-0.0161`) account for two-thirds of the Top-50 placement gap, leaving `-0.0124` unexplained, whereas `-0.0221` of the assistant-professor gap remains unexplained. Across Canadian economics departments surveyed from 2001 to 2018, women's share of full professorships averages 16.0 percentage points below the concurrent female share of new Canadian PhDs, standing at `15.4%` against `33.0%` in 2018.

## Canadian Child Penalties Across Provinces and Generations

Our final two harnesses extract event-study child penalties from Canadian administrative tax records in `replications/connolly_fontaine_haeck_2023_cpp/harness/run_replication.py` and `replications/laliberte_2025_borealis/harness/run_replication.py`. Connolly, Fontaine and Haeck (2023) link the Longitudinal and International Study of Adults from 1982 to 2017 ($N = 72,779$ parent-years) to T4 earnings. Karademir, Laliberté and Staubli (2025) estimate penalties across 281 Census Divisions covering 7.89 million weighted families in the Intergenerational Income Database (IID) from 1976 to 2016.

| Study and Subsample | Horizon | Female-Minus-Male Earnings Penalty | Standard Error | Tax Childcare Take-Up |
|---|---|---:|---:|---:|
| Connolly et al. (2023, LISA T4): National | Impact (`tau = 0`) | -0.4792 | 0.0440 | n/a |
| Connolly et al. (2023, LISA T4): National | Medium-run (`tau = 5`) | -0.3660 | 0.0448 | n/a |
| Connolly et al. (2023, LISA T4): National | Long-run (`tau = 10`) | -0.3430 | 0.0495 | n/a |
| Connolly et al. (2023): Low Education | Long-run (`tau = 10`) | -0.4170 | 0.0843 | n/a |
| Connolly et al. (2023): University Degree | Long-run (`tau = 10`) | -0.3254 | 0.1193 | n/a |
| Laliberté Atlas (2025, IID): National Parents | Short-run (`0 to 5` yrs) | -0.3808 | 0.0009 | 0.4959 |
| Laliberté Atlas (2025, IID): National Parents | Long-run (`6 to 10` yrs) | -0.2949 | 0.0009 | 0.4959 |
| Laliberté Atlas (2025, IID): National Grandparents | Long-run (`6 to 10` yrs) | -0.0117 | 0.0025 | 0.4959 |
| Laliberté Atlas (2025, IID): Quebec | Long-run (`6 to 10` yrs) | -0.2469 | 0.0017 | 0.6599 |
| Laliberté Atlas (2025, IID): Ontario | Long-run (`6 to 10` yrs) | -0.2905 | 0.0015 | 0.4459 |
| Laliberté Atlas (2025, IID): Saskatchewan | Long-run (`6 to 10` yrs) | -0.3471 | 0.0052 | 0.4474 |
| Laliberté Atlas (2025, IID): British Columbia | Long-run (`6 to 10` yrs) | -0.3595 | 0.0031 | 0.3759 |
| Laliberté Atlas (2025, IID): Alberta | Long-run (`6 to 10` yrs) | -0.3790 | 0.0029 | 0.3412 |

Both tax-record sources point to a persistent motherhood earnings penalty in Canada. Ten years after a first birth in LISA, mothers' real T4 earnings remain `-0.3430` below fathers' trajectory, accompanied by a `-0.1235` employment penalty. In the broader IID population at six to ten years post-birth, the parental earnings penalty averages `-0.2949` and the employment penalty averages `-0.1374`, alongside a grandmother-minus-grandfather penalty of `-0.0117` on earnings and `-0.0211` on employment. Across provinces, long-run IID penalties appear closely tied to childcare availability and local industrial mix. Quebec, where 66.0 per cent of families claim childcare expenses, records a `-0.2469` long-run penalty, falling to `-0.2277` in Quebec City where take-up reaches 70.5 per cent. That provincial penalty is 13.2 percentage points smaller than Alberta's `-0.3790`, where take-up is 34.1 per cent, and 11.3 percentage points smaller than British Columbia's `-0.3595`.

We would note one important limitation across these Canadian sources. Public LFS files lack linked employer identifiers and top-code the highest hourly wages relative to tax records, so our P99 RIF estimates of `-0.1452` to `-0.1550` likely understate gender divergence in the top 0.1 per cent of executive pay. Conversely, the LISA and IID child-penalty archives release disclosure-vetted event-study cells rather than individual tax panels, which prevents re-estimating firm-level sorting directly on mothers. Even with those constraints, the cross-provincial alignment between LFS resource-sector sorting and IID child penalties should be read at least as a warning sign, if not a definitive causal decomposition, that industrial structure and childcare institutions jointly govern regional gender pay gaps in Canada.
