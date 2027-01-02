# Phase B Counterfactual Replications, Methodological Cutoffs, and Three-Level Meta-Analysis

How much of the variation across published gender pay gap estimates reflects real differences across economies and decades, and how much is created inside individual studies by conditioning on post-determined workplace controls, dividing earnings by noisy hours, or dropping part-time workers? Waves 2 and 3 assembled provenance-verified estimates and documented a large gap between pre-career benchmarks (Tiers 1 and 2) and regressions conditioned on occupation, industry, or firm fixed effects (Tier 4). Three tasks remained before the numbers could be frozen. Several foundational datasets needed direct within-sample counterfactual replications. Researchers lacked a controlled cross-national test of hours division bias, full-time filters, and outlier rules. And single-level pooling could not separate between-study variance from variance across specifications inside one study.

Phase B addresses all three without Stata and without storing raw microdata on the system drive. Archives stream on demand from Cloudflare R2 (`r2://gender-pay-gap`) into scratch storage on `F:\devstorage\gender-pay-gap` and are evicted after each run. Four new shards (`w4a` to `w4d`) added `543` validated estimates. The merged catalogue now holds `2,906` estimates: `1,325` bounding-box-verified published rows, `781` `replicated_original` rows, and `800` `replicated_harmonized` rows. Of these, `327` are project benchmark rows (our own specification grids on public survey files), and the remaining `2,579` belong to `231` literature study identifiers. Only `143` of those identifiers appear in `catalog/studies.jsonl`; the other `88` are primary audit studies extracted directly from meta-analyses. The `143` matched records are `48.8` per cent of the `293` catalogued studies.

Our causal protocol in [METHODS.md](../METHODS.md) treats occupation, industry, firm fixed effects, job rank, union status, weekly hours, tenure, and actual experience as post-determined outcomes. Conditioning on them maps the channels through which pay differences arise. It does not explain away the gap or reveal a "true" residual.

## Corrections made before these numbers were frozen

An adversarial read of the pipeline by a second model (Claude Fable, Gate 0 of the Phase C plan) found problems that changed the results. The earlier draft of this report, which reported `1,156` wage rows and a post-2010 Tier 2 mean of `-0.2136`, is superseded. Six changes matter for interpretation.

1. **Project benchmarks are no longer filed as literature.** The Phase B grids on CPS MORG, the Canadian LFS, and the UK employer panel, and two earlier CPS and LFS grids, had been parked under unrelated literature study identifiers. That gave one survey file several independent clusters. They now carry `phase_b_benchmark_*` identifiers, are excluded from the headline pools, and appear as a sensitivity variant.
2. **Only level gaps enter the wage-gap pool.** Treatment effects, reference-group coefficients, quantile coefficients, billing-fee gaps, and 24-month post-birth earnings gaps moved to their own estimand families. Goldin's `36` Figure 1 rows, which are the gap at the reference age group of interacted models, left the pool.
3. **Two contested control sets now have their own categories.** Specifications that condition on undergraduate major form Tier 2b, and specifications whose only added controls are marital status or children form Tier 3b. Full-time sample restrictions no longer count as hours controls in raw specifications or in the Machado, Baltagi and Ghosh, and Albrecht studies, whose regressions contain none; that moved `68` pooled rows out of Tier 3, mostly into Tier 2.
4. **Eight de la Rica, Dolado, and Llorens rows are excluded from precision-weighted pools.** The `0.02` in parentheses is a standard deviation across `250` replications of a decomposition, not a regression standard error, and one row would have held `11` per cent of the weight.
5. **Inference reports small-sample corrections.** Pooled means carry CR1 and CR2 standard errors with CR2 degrees of freedom. Cells with fewer than three clusters report no clustered standard error, and cells with fewer than four degrees of freedom are flagged.
6. **Weight concentration is reported.** A single Danish register study holds `42.9` per cent of the inverse-variance weight in the wage pool, so every precision-weighted statistic carries a leave-one-study-out range.

## Summary of Phase B replication and benchmark shards

Four shard reports in `REPORTS/shards/` document the Tier-1 counterfactual replications, the Tier-3 code and synthetic-data audits, and the three-country benchmark grid.

| Phase B shard | New rows | Detailed report | Replicated packages, samples, and counterfactuals |
|---|---:|---|---|
| Goldin (2014) and Blau and Kahn (2017) | 209 | [w4a_goldin_blau_kahn.md](shards/w4a_goldin_blau_kahn.md) | `goldin_2014` (`78` rows: 1970–2011 Census and ACS, Michigan Law alumni, O\*NET regressions) and `blau_kahn_2017` (`131` rows: 1980–2012 CPS ASEC ladders, Oaxaca, RIF quantiles) |
| College majors and Equal Pay Act history | 107 | [w4b_sloane_bailey_history.md](shards/w4b_sloane_bailey_history.md) | `sloane_hurst_black_2021` (`50` rows, `1.14M` ACS graduates) and `bailey_helgerman_stuart_2024_qje` (`57` rows: 1940–1970 Censuses, 1963 BLS survey, Equal Pay Act DDD) |
| Transparency, salary history, willingness to pay, and WWI | 84 | [w4c_policy_experiments_diversity.md](shards/w4c_policy_experiments_diversity.md) | `cullen_pakzad_hurson_2023_ecta` (`19`), `agan_cowgill_gee_2025_aejapp` (`20`), `mas_pallais_2017_aer` (`25`), `aneja_farina_xu_2026_restud` (`20`), and a synthetic-data audit of `gihleb_giuntella_morag_2026_ej` (`0` rows) |
| Division bias, sample cutoffs, and UK firms | 143 | [w4d_harmonized_benchmarks.md](shards/w4d_harmonized_benchmarks.md) | `604,512` paired hourly U.S. CPS MORG workers, `374,320` Canadian LFS employees, and `83,008` UK employer filings |

Two archive checks prevented contamination. The `gihleb_giuntella_morag_2026_ej` deposit ships `SEED = 42` synthetic stand-ins for restricted NielsenIQ and International Federation of Robotics data. Under our zero-mock rule we reclassified it to Tier 3, audited its `63` Stata commands in `NOTES.md`, and emitted no rows. In `bruns_2019_aej` ([NOTES.md](../replications/bruns_2019_aej/NOTES.md)), occupation and tenure stay out of the first-stage AKM regression (Tier 2), and occupation and industry enter only in the second-stage Gelbach accounting.

## Three-level variance decomposition and conditioning categories

Single-level pooling treats several rows from one paper as independent studies. `scripts/phase_b_multilevel_metafor.R` and `scripts/run_phase_b_meta_analysis.py` instead fit three-level REML models with `metafor::rma.mv` (`random = ~ 1 | study_id / row_id`). The headline pool holds `833` level log-wage rows from `46` studies with usable standard errors. The grand mean is `-0.1884`, with a CR2 standard error of `0.0149` on `44.5` degrees of freedom and a 95 per cent interval of `-0.2183` to `-0.1584`. That is about `17.2` per cent lower female pay. Of the total heterogeneity, `53.9` per cent lies between studies, with variance `0.0090`, and `46.0` per cent lies within studies across specifications, with variance `0.0076`.

Adding a dataset-frame level changes the picture modestly. The four-level mean is `-0.1765`, with a CR2 standard error of `0.0177` on `14.0` degrees of freedom. Clustering the three-level model on `26` survey frames gives a CR2 standard error of `0.0218` on `7.8` degrees of freedom. Uncertainty about the grand mean is therefore larger than the study-clustered figure suggests.

The table shows three-level means by conditioning category. Cells marked † have CR2 degrees of freedom below four, so their standard errors are unreliable.

| Category | All years: k / studies, mean (SE) | Post-2000: k / studies, mean (SE) | Post-2010: k / studies, mean (SE) |
|---|---|---|---|
| Tier 1: unconditional | 119 / 27, -0.2481 (0.0202) | 51 / 20, -0.2026 (0.0191) | 34 / 13, -0.1865 (0.0160) |
| Tier 2: schooling and cohort | 152 / 19, -0.2866 (0.0237) | 65 / 13, -0.2486 (0.0146) | 26 / 8, -0.2412 (0.0147) |
| Tier 2b: field of study | 6 / 1, -0.1917 (no SE) | 6 / 1, -0.1917 (no SE) | 6 / 1, -0.1917 (no SE) |
| Tier 3: experience and hours | 131 / 25, -0.2023 (0.0239) | 76 / 20, -0.1810 (0.0095) | 44 / 10, -0.1877 (0.0096) |
| Tier 3b: family controls only | 68 / 7, -0.2557 (0.0358) | 50 / 7, -0.2205 (0.0211) | 38 / 4, -0.2006 (0.0127)† |
| Tier 4: job and firm colliders | 357 / 40, -0.1521 (0.0146) | 251 / 33, -0.1325 (0.0113) | 191 / 23, -0.1222 (0.0101) |

In post-2010 samples the unconditional gap is `-0.1865`, which is `17.0` per cent lower female pay. The Tier 2 pool, which conditions on schooling and cohort, averages `-0.2412`, or `21.4` per cent. Adding occupation, industry, union, or firm controls brings it to `-0.1222`, or `11.5` per cent. The `11.9` log-point difference between the Tier 2 and Tier 4 pools mixes composition with specification, because the pools hold different studies. On identical samples the Tier 1 to Tier 2 contrast is far smaller and the Tier 4 contrast somewhat smaller, as the next section shows. The difference does not describe a shrinking gap. The Tier 2 cell rests on only `8` studies, and `24` of its `26` rows come from the United States. Its 95 per cent interval runs from about `-0.28` to `-0.21`.

The Tier 2 conclusion survives the sensitivity variants but not with great precision. Adding project benchmarks gives `-0.2305` from `10` studies. Counting family controls as Tier 2, the earlier rule, gives `-0.2194`. The four-level frame model gives `-0.2326` with only `3.0` degrees of freedom. Published-only post-2010 Tier 2 has just `4` rows from `3` studies, with `1.3` degrees of freedom. That thinness is itself a finding: after 2010, our catalogue of published rows contains few pre-career-only specifications.

## Within-study paired counterfactual contrasts

To check that the Tier 2 to Tier 4 difference is not a composition artefact, we restrict to cells that hold one study, country, two-year period, pay concept, and identical sample size, and that report at least two categories. The primary specification has `513` rows in `128` cells from `32` studies. Contrasts are measured against Tier 2 using `fixest::feols` with cell fixed effects and study-clustered standard errors.

| Contrast versus Tier 2 | All years (`k = 513`) | Identifying studies | Post-2000 (`k = 311`) | Identifying studies |
|---|---|---:|---|---:|
| Tier 1 | +0.0063 (0.0083), p = 0.45 | 17 | +0.0278 (0.0094), p = 0.006 | 11 |
| Tier 3 | +0.0448 (0.0153), p = 0.006 | 14 | +0.0546 (0.0178), p = 0.005 | 9 |
| Tier 4 | +0.0890 (0.0098), p < 0.001 | 11 | +0.0852 (0.0150), p < 0.001 | 7 |

Tier 2b and Tier 3b contrasts are identified by one and two studies, so we report no inference for them. Looser cells (same study, country, period, and pay group, without the sample-size match) give `+0.0911` (`0.0105`) for Tier 4 and `+0.0458` (`0.0152`) for Tier 3 across `700` rows. Where the same study reports both, adding Tier 4 controls raises the Tier 2 coefficient by about nine log points. Moving from Tier 1 to Tier 2 changes it by under one log point over all years and by about three post-2000. These are statements about how estimates move when colliders enter, and not about the size of any latent gap. We also cannot say from these outputs why Tier 2 differs from Tier 1 after 2000.

Two caveats apply. The within-cell weights are close to uniform, with a coefficient of variation of `0.06`, so the weighted and unweighted columns agree mechanically and are not independent checks. And some strict cells mix estimators such as OLS and Oaxaca decompositions, so the contrasts average over method differences as well as controls. In the covariate-level version of the model, occupation controls carry `+0.0633`, usual hours `+0.0251`, and potential experience `-0.0332`, with standard errors of `0.0140`, `0.0103`, and `0.0126`. Actual experience and the family controls are not distinguishable from zero. Pay concept is absorbed inside the cells, so this model cannot speak to hourly versus annual pay.

The row-level meta-regression (`833` rows, study-clustered CR2 standard errors) points the same way for occupation and experience. Occupation controls shift the reported slope by `+0.0666` (standard error `0.0195`, p = 0.005) and actual experience by `+0.0339` (`0.0147`, p = 0.040). The hours coefficient, `+0.0208` (`0.0156`), is not distinguishable from zero. The decade trend is `+0.0374` per decade, with a standard error of `0.0068`. The selection-correction and Canada coefficients each have about one degree of freedom and should not be read.

## What the flagship microdata replications show

Replicating the newly unlocked Tier-1 archives on identical respondents clarifies what moves between categories.

- **College major versus post-entry occupation.** Across `1,135,196` ACS graduates in Sloane, Hurst, and Black (2021), graduate degrees leave the `1978–1987` cohort gap unchanged (`-0.1580` to `-0.1588`). `134` undergraduate major fixed effects move it to `-0.0876`, so about `45` per cent of the raw gap co-moves with major. Whether major is a pre-career trait or a post-gender choice is contested in our own documentation, which is why we report it as Tier 2b. Adding `251` occupation effects moves the gap to `-0.0636`.
- **Inside narrow occupations.** In Goldin (2014), moving from Tier 2 (`-0.3836`) to hours and weeks (`-0.2286`) and then `469` occupations (`-0.1630`) leaves about `70` per cent of the hours-adjusted gap inside three-digit occupations. The slope on standardized O\*NET schedule rigidity is `-0.0593` (`0.0111`) across `89` occupations. In Mas and Pallais (2017), flexible-schedule indicators shift the hourly gap by only `-0.0034`, even though mothers of young children would give up `37.9` per cent of pay to avoid employer schedule discretion.
- **Upper-tail concentration.** In the 2012 CPS (`N = 45,295`), Tier 2 widens the mean gap from `-0.1901` to `-0.2355`, and detailed occupation and industry effects move it to `-0.1561`. The Tier 2 to Tier 4 shift is `+0.0766` at the 90th percentile and `+0.0233` at the 10th.
- **Internal rank hierarchies.** Across `82,560` complete UK employer filings, overall female headcount alone explains under `0.4` per cent of pay-gap variance. Adding vertical pay-quartile skew lifts the within-year R-squared to `0.38` for mean gaps and `0.40` for median gaps, and the skew keeps a `+0.2585` (`0.0063`) slope within employers. Within-employer median compression (`+0.0179`) is `2.9` times the cross-sectional change (`+0.0062`), because entrants crossing the 250-employee threshold began with wider gaps.

## Cutoffs, pay measurement, and sample filters

| Minimum mid-year | k (studies) | Tier 1 | Tier 2 | Tier 3 | Tier 4 |
|---|---|---|---|---|---|
| 1990+ | 641 (43) | -0.2020 (0.0120) | -0.2342 (0.0124) | -0.1668 (0.0104) | -0.1316 (0.0111) |
| 2000+ | 499 (38) | -0.2026 (0.0191) | -0.2486 (0.0146) | -0.1810 (0.0095) | -0.1325 (0.0113) |
| 2005+ | 424 (34) | -0.1831 (0.0161) | -0.2437 (0.0139) | -0.1793 (0.0113) | -0.1325 (0.0120) |
| 2010+ | 339 (25) | -0.1865 (0.0160) | -0.2412 (0.0147) | -0.1877 (0.0096) | -0.1222 (0.0101) |
| 2015+ | 241 (11) | -0.1728 (0.0227) | -0.2309 (0.0163)† | -0.1756 (0.0048)† | -0.1179 (0.0148) |

The table excludes Tier 2b and Tier 3b, and † marks cells with under four degrees of freedom (`3.2` in the 2015+ row for both Tiers 2 and 3). The cutoffs are cumulative, so later rows are subsets of earlier ones. Tier 2 stays between `-0.23` and `-0.25` across them, while Tier 1 drifts from `-0.202` to `-0.173`. That is not evidence of stability over time. Non-overlapping decades give Tier 2 means of `-0.2039` in the 1990s, `-0.2736` in the 2000s, and `-0.2409` in the 2010s, a spread of seven log points, because each decade rests on different studies. Tier 1 runs from `-0.4485` before 1980 to `-0.3214`, `-0.2006`, `-0.2269`, `-0.1873`, and `-0.1593` in the following decades (the last from `3` rows). We therefore do not claim a regime break at 2010.

Borjas hours division bias and hourly contract selection come from our own grids, which sit outside the headline pools. On `604,512` identical hourly-paid U.S. workers, imputed `ln(earnwke / uhourse)` and direct `ln(earnhre / 100)` agree to `+0.0004` in `1980`. After the 1994 redesign, overtime reporting and hours noise open a `-0.0161` wedge in 2023 at Tier 1 that widens to `-0.0249` at Tier 3 once `ln(uhourse)` enters the right-hand side. In the 2017 Canadian LFS (`374,320` employees), dividing weekly pay by reference-week hours while controlling for those hours gives `-0.2471` against `-0.1629` on reported hourly wages, an `8.42` log-point artefact. Inverse-probability reweighting to the full U.S. workforce gives `-0.1212` against `-0.2045` for all workers at Tier 2, so hourly-paid workers are not a random subset.

Full-time filters drop `15.4` per cent of employed U.S. women but `6.0` per cent of men (2023, `35+` hours), and `26.7` against `9.5` per cent in Canada (2017, `35+` hours). The filter narrows raw Tier 1 gaps (`-0.1466` to `-0.1281` in the United States) and widens Tier 3 gaps (`-0.1807` to `-0.1907`). Winsorizing at the 1st and 99th percentiles or applying Lemieux price bounds changes 2023 coefficients by at most `0.001`.

## Mechanism and policy arms

| Arm | k | Studies | Pooled mean (three-level with CR2 SE and df, or DerSimonian-Laird where marked) | Publication-bias and power notes |
|---|---:|---:|---|---|
| Child penalty, earnings outcomes only | 109 | 6 | -0.2397 (0.0428, df 5.0) | PEESE `-0.3043`; FAT p = `0.345`; `89` per cent of rows adequately powered |
| Hiring audits, log callback ratio | 114 | 103 | +0.0635 (0.0216, df 94.9) | PET `-0.0051` (p = `0.75`); FAT p = `0.010`; `2` of `114` powered for an assumed `0.05` log ratio |
| Pay transparency, gender-gap DiD | 21 | 4 | +0.0163 (0.0046, df 2.8) | PET `+0.0016` (p = `0.43`); FAT p = `0.010`; power benchmark undefined |
| Salary-history bans | 10 | 3 | +0.0427 (0.0155, df 2.0) | 95 per cent interval `-0.024` to `+0.110`; FAT p = `0.032`; benchmark undefined |
| Equal Pay Act DiD (one study) | 8 | 1 | +0.0602 (DL, descriptive) | no cross-study inference |
| Gender difference in willingness to pay (one study) | 8 | 1 | +0.028 (DL, descriptive) | no cross-study inference |
| Salary offers and bids | 16 | 2 | -0.039 (DL, descriptive) | two studies |

Three points need care. First, the child-penalty pool once mixed employment penalties, grandparent penalties, and mothers-only drops with mother-versus-father earnings penalties. Restricting to earnings leaves six studies, and the regime splits rest on one to three studies each: Anglo-Saxon `-0.2867` (`3` studies, `2.0` degrees of freedom), Nordic `-0.1660` (`2` studies), other `-0.2395` (`1` study). Regime differences are suggestive only.

Second, the hiring-audit mean cannot be distinguished from zero once small-study asymmetry is removed (PET `-0.0051`, standard error `0.0159`), but the pool is underpowered, so that is not evidence of parity. The callback benchmark of `0.05` is an assumption, and the Weighted Average of Adequately Powered studies has too few powered rows to report a standard error. Third, the policy arms are thin. The salary-history interval includes zero, and the transparency pool has only `2.8` effective degrees of freedom. Both sit alongside detailed single-study evidence rather than replace it. Agan, Cowgill, and Gee (2025) show that recruiters pass through `$0.66` to `$0.69` of each disclosed dollar of past pay and that a full ban closes roughly `76` per cent of the starting-offer gap (`+0.0776`, `0.0187`). Bailey, Helgerman, and Stuart (2024) find `+0.1061` (`0.0252`) compression at the mean 1960 job-cell gap after the Equal Pay Act, and `+0.1620` where states had no prior law. In Cullen and Pakzad-Hurson (2023), employee-only right-to-talk laws trim women's pay by `-0.0157` and men's by `-0.0191` in the Tier 4 replication, a difference of `+0.0035` (`0.0039`). The harmonized Tier 2 gender difference is `+0.0048` (`0.0034`).

The quantile pool mixes conditioning categories and should be read descriptively. The three-level means are `-0.2267` at the 10th percentile (`66` rows, `8` studies, CR2 standard error `0.0623`), `-0.2731` at the median (`55` rows, `0.0352`), and `-0.2500` at the 90th (`66` rows, `0.0229`). The intervals overlap heavily, and the 90th-percentile gap is smaller than the median gap, so we no longer describe a steepening glass ceiling.

## Limitations and open decisions

- **Selection on reporting standard errors.** `171` of `1,004` level wage rows lack a standard error, including `169` of `385` published rows (`44` per cent), and `12` studies drop out entirely. Unweighted tier means that include those rows are similar post-2010 (Tier 2 `-0.2436`, Tier 4 `-0.1197`). Across all years, published Tier 4 rows average `-0.1314` with all rows and `-0.1092` with only those that report a standard error.
- **Weight concentration.** One Danish register study (Gallen 2024) holds `42.9` per cent of the inverse-variance weight. Dropping it moves the fixed-effect mean from `-0.1910` to `-0.2114`, and leaving out any other study keeps it between `-0.1987` and `-0.1766`. The PEESE intercept (`-0.1905`) and Weighted Average of Adequately Powered studies (`-0.1910`) track the fixed-effect mean because `99.6` per cent of wage rows pass the power screen. Published rows give `-0.1654` and replicated rows `-0.2512`. Replicated means are more negative inside every one of Tiers 1 to 4 (Tier 1 `-0.282` against `-0.205`, Tier 2 `-0.314` against `-0.200`, Tier 3 `-0.244` against `-0.160`, Tier 4 `-0.180` against `-0.132`), and we have not isolated why. Study selection, sample definitions, and standard-error coverage are all candidates.
- **Duplicates across source types.** Published and replicated twins of the same coefficient remain in the wage pool. An earlier check on a previous version of the pool found that removing the known Sloane and Blau and Kahn twins moved no tier mean by more than a tenth of a log point. We have not repeated it on the current pool. Published sample sizes in Sloane, Hurst, and Black are exactly double the replicated ones because of an observation-count error in the working paper, so those twins never share a strict cell.
- **Decisions for the project owner.** Should undergraduate major count as a pre-career control (`METHODS.md`) or an endogenous outcome (`CLAUDE.md`)? We report Tier 2b separately until that is settled. Marital status and children are treated as post-gender mediators (Tier 3b). Both rulings change which rows sit in the Tier 2 benchmark.
- **Deferred data.** Five of the sixteen shortlisted packages remain blocked by Harvard Dataverse's 1 KB bundle cap and broken publisher links ([PHASE_A_SHORTLIST.md](../PHASE_A_SHORTLIST.md)). Each appears in the catalogue through verified manuscript extractions. Register-based firm-sorting parameters combine published decompositions with `.do`-script audits and the UK panel.
