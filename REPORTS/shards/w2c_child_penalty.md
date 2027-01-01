# Wave 2C Replication Report: Child Penalties, Schedule Coordination, Gig Work and Paternity Leave

Why do gender gaps in employment and earnings open so sharply after the birth of a first child? And why do gender pay differentials persist even in flexible gig markets without employer wage setting, or in Nordic welfare states after decades of earmarked paternity-leave quotas?

This shard replicates and extracts 205 standardized specifications across six empirical packages. They span parenthood, workplace schedule coordination, gig-economy compensation, adult cognitive skills and European paternity-leave reforms. All scripts execute in R 4.5.1 using `fixest` and `haven` or in Python 3.14 using `pyreadstat` and `pyfixest` inside `replications/<study_id>/harness/run_replication.py`. They write validated records to `catalog/estimate_shards/w2c_child_penalty.jsonl`. Every estimate follows the project sign convention in which negative values denote lower female outcomes relative to men.

## Overview of replicated packages

Before comparing the empirical results across strands, it is necessary to make clear what is computed directly from microdata on disk and what is verified from archived replication outputs. Of the 205 records in `w2c_child_penalty.jsonl`, 137 are direct replications on upstream data or official statistical-agency server logs. Another 4 are harmonized replications on public microdata, while 64 are grounded extractions from upstream CSV, LaTeX or open-access manuscript tables.

| Study ID | Paper and venue | Empirical design and data | Execution mode | Rows |
|---|---|---|---|---|
| `kleven_etal_2025_restud` | Kleven, Landais & Leite-Mariante (2025), *ReStud* | Pseudo-panel and panel event studies across 134 countries | Python verification of `estimates_.csv` & `penalty_.csv` | 78 |
| `cook_etal_2021_restud` | Cook, Diamond, Hall, List & Oyer (2021), *ReStud* | 1.87M Uber drivers + harmonized CPS MORG 2010–2019 taxi drivers | Upstream CSV/TeX verification + Python `pyfixest` on CPS MORG | 41 |
| `cubas_juhn_silos_2023_ej` | Cubas, Juhn & Silos (2023), *Economic Journal* | ATUS-CPS 2003–2014 schedule coordination + PSID event study | R 4.5.1 `fixest` on bundled `.RData` & `clean_psid_data.csv` | 30 |
| `jessen_kinne_battisti_2026_eer` | Jessen, Kinne & Battisti (2026), *European Economic Review* | 29-country PIAAC cognitive skills + EVS/WVS gender norms | Python `pyfixest` on `ZA7505_v5-0-0.dta` + local OA PDF tables | 14 |
| `andresen_nix_2026_ej` | Andresen & Nix (2026), *Economic Journal* | Fuzzy RD / stacked IV across 8 Norwegian paternity quotas | Python parser verifying Statistics Norway `log3.log` & `log5.log` | 14 |
| `gonzalez_zoabi_2026_restud` | González & Zoabi (2026), *ReStud* | RD on Spain's March 2007 paternity leave across 5 datasets | End-to-end Python `pyfixest` on INE, TUS, LFS & real MCVL `.dta` | 28 |

There are four main lessons from these six replications. First, motherhood reduces female employment across almost every middle- and high-income labour market, although the magnitude varies widely across levels of economic development and gender norms. Second, even when employer wage setting and rigid shifts are absent – as on the Uber platform – gender earnings gaps still arise through accumulated experience, location choice and driving speed. In traditional salaried jobs, the requirement to work coordinated 8-to-5 schedules further penalizes married mothers. Third, post-birth career divergence does not appear to stem from a depreciation of general cognitive skills among mothers. Fourth, statutory paternity-leave quotas raise fathers' leave take-up almost one-for-one in both Norway and Spain. Yet they leave the aggregate Norwegian child penalty unchanged, while improving maternal earnings in Spain only within households that hold an intermediate pre-birth bargaining gap.

## Global employment child penalties

Kleven, Landais and Leite-Mariante harmonize panel and pseudo-panel event studies relative to two years before first birth across 134 countries. Replicating their aggregation scripts `panel_loop.R` and `Combine_Penalty_all.R` on `estimates_.csv` reproduces the published `penalty_.csv` difference-in-differences summaries. Across all 140 country and regional series, the median absolute discrepancy is 0.0 percentage points. Because the male and female estimating equations are saturated by gender, we recover exact event-time standard errors from the archived `glht` confidence intervals for 53 representative economies and six continental aggregates.

| Economy or region | Medium-run penalty (`t = +5`) | Standard error | Long-run penalty (`t = +10`) | Standard error | Sample size (`metadata_.csv`) |
|---|---:|---:|---:|---:|---:|
| Africa (regional aggregate) | -0.0856 | 0.0123 | -0.1019 | 0.0115 | n/a |
| Asia (regional aggregate) | -0.1517 | 0.0179 | -0.0947 | 0.0166 | n/a |
| Europe (regional aggregate) | -0.2568 | 0.0090 | -0.2194 | 0.0092 | n/a |
| North America (regional aggregate) | -0.2588 | 0.0084 | -0.2361 | 0.0085 | n/a |
| Oceania (regional aggregate) | -0.3208 | 0.0173 | -0.2687 | 0.0180 | n/a |
| Latin America (regional aggregate) | -0.3616 | 0.0033 | -0.3408 | 0.0032 | n/a |
| China | -0.0024 | 0.0116 | +0.0191 | 0.0112 | 9,780,463 |
| Nigeria | +0.0149 | 0.0300 | -0.0258 | 0.0273 | 102,962 |
| Norway | -0.0373 | 0.0059 | -0.0680 | 0.0063 | 811,292 |
| Denmark | -0.1372 | 0.0010 | -0.1355 | 0.0012 | admin panel |
| Canada | -0.2379 | 0.0143 | -0.2037 | 0.0144 | 325,104 |
| France | -0.2485 | 0.0052 | -0.2216 | 0.0055 | 812,215 |
| United States | -0.2625 | 0.0092 | -0.2392 | 0.0093 | CPS-ACS |
| United Kingdom | -0.3040 | 0.0119 | -0.2435 | 0.0135 | 597,268 |
| Germany | -0.3421 | 0.0108 | -0.2684 | 0.0124 | 302,990 |
| Brazil | -0.3436 | 0.0028 | -0.3338 | 0.0027 | 18,531,120 |
| Japan | -0.3702 | 0.0568 | -0.3029 | 0.0598 | 9,279 |
| Spain | -0.3888 | 0.0097 | -0.4534 | 0.0105 | 76,364 |
| Mexico | -0.4520 | 0.0141 | -0.4090 | 0.0134 | 11,758,071 |
| South Korea | -0.4649 | 0.0252 | -0.4609 | 0.0265 | 74,319 |
| Bangladesh | -0.6166 | 0.0118 | -0.6501 | 0.0104 | 7,221,818 |

The table above shows a pronounced cross-regional gradient. Low-income agrarian economies in Sub-Saharan Africa exhibit modest extensive-margin employment penalties of around `-0.0856` five years after birth, likely because subsistence and informal home-adjacent work remains compatible with childcare. By contrast, urbanization and salaried employment in Latin America at `-0.3616`, East Asia at `-0.4649` in South Korea, and South Asia at `-0.6166` in Bangladesh coincide with deep maternal exits. Even among advanced European welfare states, five-year employment penalties range from `-0.0373` in Norway and `-0.1372` in Denmark to `-0.3421` in Germany and `-0.3888` in Spain.

We would note one technical limitation of the Atlas export. For a few pre-exported administrative series such as Sweden, where the five-year penalty is `-0.0942`, the public CSV sets upper and lower confidence bounds equal to the point estimate; the harness therefore records `std_error` as missing rather than zero.

## Gig-economy earnings and coordinated work schedules

A popular view of the gender wage gap holds that once firms lose discretion over individual pay and workers choose flexible hours without overtime premiums, gender earnings differences should disappear. Cook, Diamond, Hall, List and Oyer test that proposition using 24.83 million driver-weeks across 1.87 million US Uber drivers, where pay is set by a gender-blind formula. Rather than finding parity, they document a national log hourly earnings differential of `-0.0653` with a standard error of `0.0006` for women relative to men.

| Specification and market | Female minus male log hourly gap | Standard error | Sample size | Source type |
|---|---:|---:|---:|---|
| All US Uber driver-weeks (City + Week FE, Table 2 Col 4) | -0.0653 | 0.0006 | 24,832,168 | `published` |
| Chicago hourly panel: Step 0 baseline (Week FE, Table 4 Col 1) | -0.0356 | 0.0033 | 11,572,163 | `published` |
| Chicago hourly panel: Step 1c + Hour-of-week & Geohash FE (Table 5 Col 3) | -0.0220 | 0.0023 | 11,572,163 | `published` |
| Chicago hourly panel: Step 2b + When, Where & Experience bins (Table 6 Col 4) | -0.0085 | 0.0022 | 11,572,163 | `published` |
| Chicago hourly panel: Step 4 + Log driving speed (full model, Table 4 Col 3) | +0.0018 | 0.0022 | 11,572,163 | `published` |
| San Francisco Uber drivers: Baseline -> Full controls (Table 9) | -0.0980 to -0.0172 | 0.0057 / 0.0033 | 110,189 drivers | `published` |
| CPS ASEC traditional taxi & chauffeurs (`occ = 9140`, Table 11 Col 1) | +0.0513 | 0.0522 | 3,566 | `published` |
| Harmonized CPS MORG 2010–2019 taxi & chauffeurs (`occ = 9140`, State FE) | -0.0734 | 0.0297 | 2,269 | `replicated_harmonized` |

The Chicago driver-hour decomposition across 11.57 million observations accounts for the entire `-0.0356` baseline gap through three operational channels. In the Gelbach decomposition, driving speed accounts for 47.7 per cent of the gap, accumulated trip experience accounts for 36.5 per cent, and driving in higher-paying neighbourhoods accounts for 27.9 per cent. Women offset about 6.9 per cent of that gap by driving during somewhat higher-demand hours. When location, timing, cumulative trip experience and log speed enter jointly, the residual female-minus-male coefficient is `+0.0018` with a standard error of `0.0022`. Replicating their Appendix Table 11 specification on local CPS MORG 2010–2019 extracts for occupation code `9140` yields a traditional taxi and chauffeur wage gap of `-0.0734` across 2,269 workers. This result implies that high turnover and accumulated on-the-job learning can generate a sizable gender pay gap even when hourly schedules are completely divisible.

In conventional jobs, schedule rigidity compounds the family penalty. Cubas, Juhn and Silos construct an occupational schedule-coordination index, `ratio8to5`, from the 2003–2014 American Time Use Survey – measuring the concentration of work during standard weekday business hours – and link it to CPS wage records. Running their models in R 4.5.1 on the bundled workspaces reproduces both the CPS regressions and the PSID event-study penalties.

| Sample and specification (`cubas_juhn_silos_2023_ej`) | Estimate | Standard error | Sample size | Estimand family |
|---|---:|---:|---:|---|
| CPS 22-occ WLS: Single without children, female log weekly gap | -0.1399 | 0.0215 | 73,555 | `log_wage_gap` |
| CPS 22-occ WLS: Married with children, female log weekly gap | -0.2750 | 0.0309 | 110,256 | `log_wage_gap` |
| CPS 563-occ Table 6 Col 1: Single without children, `female x ratio8to5` | -0.0216 | 0.0207 | 73,536 | `schedule_coordination_gender_slope` |
| CPS 563-occ Table 6 Col 1: Married with children, `female x ratio8to5` | -0.0626 | 0.0327 | 110,230 | `schedule_coordination_gender_slope` |
| CPS 563-occ Table 6 Col 4 (+ O*NET tasks): Married with children, `female x ratio8to5` | -0.0400 | 0.0192 | 107,626 | `schedule_coordination_gender_slope` |
| PSID mothers' hourly wage penalty (period 6): All mothers | -0.2471 | 0.0654 | 3,609 | `child_penalty_pct` |
| PSID mothers' hourly wage penalty (period 6): High-`ratio8to5` occupations | -0.3111 | 0.1069 | 1,410 | `child_penalty_pct` |
| PSID mothers' hourly wage penalty (period 6): Low-`ratio8to5` occupations | +0.2393 | 0.0737 | 912 | `child_penalty_pct` |

Two patterns stand out from the Cubas, Juhn and Silos replication. First, in the 22-occupation decomposition across 263,313 full-time workers, 82.3 per cent of the aggregate `-0.0883` log hourly wage gap occurs within occupations at `-0.0727` rather than across occupations at `-0.0156`. Second, a one-standard-deviation increase in occupational `ratio8to5` widens the gender weekly wage gap by `-0.0626` log points among married parents, or `-0.0400` after adding O*NET task controls. Among single childless workers, the corresponding slope is an insignificant `-0.0216`. Consistent with that mechanism, PSID mothers working in high-coordination occupations at first birth appear to suffer a `-0.3111` long-run hourly wage penalty by period 6, whereas mothers in low-coordination occupations show no long-run wage loss.

## Cognitive skills versus gender norms

Could mothers' persistent wage losses after childbirth stem from depreciation of general cognitive human capital during career interruptions? Jessen, Kinne and Battisti adapt the pseudo-panel matching design to a single cross-section of 29 countries in the OECD Survey of Adult Skills (PIAAC). They pair that analysis with bundled Joint EVS/WVS microdata in `ZA7505_v5-0-0.dta` covering 153,429 respondents and Kleven Atlas employment penalties in `penalties.dta`.

- **General cognitive skills:** After controlling for pre-determined education, partner cohabitation and native-born status across 31,313 observations, numeracy scores fall after childbirth by `-0.1374` standard deviations for fathers and `-0.1273` for mothers in the short run; that is, a null female-minus-male difference of `+0.0101` with a standard error of `0.0370`. Five to ten years after birth, the female-minus-male difference remains statistically indistinguishable from zero at `-0.0270` with a standard error of `0.0394`, ruling out female skill losses exceeding roughly 0.10 standard deviations. Literacy at `+0.0154` and problem solving at `-0.0644` in the long run likewise show no statistically significant gender divergence.
- **Cohort education confounding:** Omitting education controls across 33,524 observations produces an apparent `-0.1734` standard-deviation long-run numeracy penalty for mothers. Older cohorts in a single cross-section appear at later event times and display larger historical gender gaps in tertiary schooling. Were the unadjusted cross-sectional gap capturing genuine post-birth skill erosion, adding pre-birth schooling controls would not eliminate six-sevenths of the point estimate.
- **Occupational skill mismatch and norms:** Mothers experience a `-0.0643` standard-deviation long-run drop in numeracy use at work across all respondents, yet among employed workers that difference shrinks to `-0.0184` with a standard error of `0.0121`, while poor occupational skill matches do not rise. Meanwhile, our replicated cross-country regression on the bundled EVS/WVS microdata across 32 matched PIAAC countries suggests that conservative maternal-employment norms correlate strongly with employment exits. A one-standard-deviation higher share agreeing that children suffer when mothers work is associated with a `-0.0403` deeper employment child penalty, with a standard error of `0.0190`.

We would note one data-access constraint in `jessen_kinne_battisti_2026_eer`. OECD terms prohibit redistributing `piaac_international.dta` inside the Zenodo archive. Individual-level skill penalties in our shard are therefore grounded in the locally archived open-access manuscript `literature/pdfs/downloads/jessen_kinne_battisti_2026_eer/main.pdf` and verified algebraically, while the EVS/WVS norms regressions are computed directly from `ZA7505_v5-0-0.dta`.

## European paternity-leave reforms and household bargaining

The final two packages evaluate whether statutory paternity-leave quotas narrow the child penalty. Both studies exploit sharp date-of-birth eligibility cutoffs, yet they point to different margins of household adjustment.

Andresen and Nix stack eight Norwegian paternity-leave quota reforms between 1993 and 2018 covering 2.41 million parent-years across 96,496 child clusters in Statistics Norway registers. Parsing the archived Stata server logs `log3.log` and `log5.log` confirms a precision-weighted stacked RD first stage of `+0.8200` weeks of father's leave per statutory quota week, with a standard error of `0.0419`. In the baseline Norwegian tax register panel of 1.70 million parent-years, mothers' annual earnings fall relative to fathers by `-0.2125` one year after birth and `-0.2213` five years after birth. Despite near-universal compliance with the quota, the Fuzzy-RD stacked-IV estimate of one extra week of father's leave on mothers'-minus-fathers' earnings over years zero to five is `-0.0089` as a share of the baseline child penalty, with a standard error of `0.0314`. Over years three to five, the corresponding estimate is `+0.0008` with a standard error of `0.0298`. Fathers also take no extra leave beyond the quota on their subsequent child, where the estimate is `+0.0062` weeks. Marginal compliers appear to take leave jointly with mothers or during summer holidays rather than replacing primary maternal caregiving.

González and Zoabi study Spain's March 24, 2007 introduction of 13 days of paid paternity leave across five datasets: the Madrid parental-leave survey `totalpat.dta`, INE birth certificates, the 2009–2010 Time Use Survey `tuse.dta`, the Labour Force Survey `LFS_divorce.dta` and Spanish Social Security records (MCVL). Our Python `pyfixest` harness reproduces the upstream Stata output tables in `output/Tables/Table2..Table6.txt` to four decimal places. Although `2_analysis.do` points to `labor_market_simulated.dta` and `wage_regs_simulated.dta` for public code checks, the unpacked Zenodo archive also contains `labor_market_sample.dta` and `wage_regs.dta`. We therefore run the exact Table 5 specifications on the full 117.1 MB MCVL microdata as well.

| Couple classification (Spain 2007 RD, `gonzalez_zoabi_2026_restud`) | Father total leave days (12m BW) | Father childcare mins/day (20m BW) | 6-year subsequent fertility (56d BW) | Mother 24m employment (MCVL, 6m BW) | Mother 24m earnings % (MCVL, 6m BW) | Divorce / separation (LFS, 3m BW) |
|---|---:|---:|---:|---:|---:|---:|
| Full sample | +8.19 (1.46) | +26.03 (20.18) | +0.0018 (0.0059) | +0.0308 (0.0167) | +0.0455 (0.0234) | +0.0046 (0.0116) |
| Egalitarian couples (low pre-birth gap) | +3.76 (2.24) | +15.50 (35.94) | +0.0119 (0.0081) | +0.0161 (0.0263) | +0.0121 (0.0401) | -0.0176 (0.0146) |
| Intermediate wage-gap couples | +24.90 (6.08) | +90.71 (36.57) | -0.0246 (0.0122) | +0.0925 (0.0397) | +0.0941 (0.0473) | +0.0388 (0.0187) |
| High wage-gap couples (strong male advantage) | +4.13 (2.52) | +1.70 (25.19) | +0.0064 (0.0110) | +0.0242 (0.0232) | +0.0359 (0.0338) | -0.0075 (0.0259) |

The table above shows why workforce-wide averages may mask sharp within-household responses. Across all 62,803 two-parent births in `wage_regs.dta`, new mothers earn `-0.5427` log points less than new fathers over the 24 months after childbirth, or `-0.4995` log points after adjusting for pre-birth skill, age, parity and contract type. When Spain introduced two weeks of paternity leave, binary take-up jumped by around 64 to 73 percentage points in every household group. Yet behavioural specialization shifted almost exclusively among couples with an intermediate pre-birth age and education gap. In those marginal households, fathers took `+24.90` total days off work and spent `+90.71` additional minutes per day on childcare two to three years later. Those same intermediate-gap couples recorded `-0.0246` lower six-year subsequent fertility across 29,023 births, experienced a `+0.0388` rise in marital separation, and saw mothers' 24-month employment and cumulative earnings rise by `+0.0925` and `+0.0941`, respectively. This non-monotonic response suggests that short paternity quotas may reshape specialization where domestic bargaining is contested – at least as a partial offset to early maternal career exits, if not a workforce-wide solution – while proving too modest to alter division of labour in strongly specialized couples.
