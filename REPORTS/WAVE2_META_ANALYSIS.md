# Wave 2 Replication Audit and Meta-Analysis Results

How much of the variation across empirical estimates of the gender pay gap comes from substantive differences across countries and decades, and how much reflects researchers' covariate choices or publication selection? In Wave 2, we move from cataloguing the literature to executing Stata-free replications in Python and R 4.5.1 across public microdata and Tier 1 deposits. We pair those computations with page-grounded table extraction across flagship restricted-data studies. Merging all six Wave 2 shards yields 1,197 verified specification-level estimates across 148 studies in `catalog/estimates.jsonl`, comprising 749 directly computed rows and 448 source-grounded published rows.

## Summary of Wave 2 replication shards

Six specialized sub-reports under `REPORTS/shards/` document the numerical fidelity of our Python (`pyreadstat`, `pyfixest`, `gpg.stata_tools`) and R 4.5.1 (`haven`, `fixest`, `metafor`, `oaxaca`) harnesses against upstream Stata benchmarks.

| Replication shard | Estimates | Detailed report | Primary datasets and computational checks |
|---|---:|---|---|
| U.S. CPS, NLSY, and Tier 1 bundles | 274 | [w2a_us_cps_nlsy.md](shards/w2a_us_cps_nlsy.md) | 17 NBER CPS MORG waves (2.19M workers, 1979–2023), Machado (2017), Baltagi & Ghosh (2017), Cha & Weeden (2014), Wasserman (2023) |
| Canadian LFS and Borealis CJE/CPP | 279 | [w2b_canada_lfs_cje.md](shards/w2b_canada_lfs_cje.md) | 35.67M Canadian LFS rows (1976–2017), Fortin (2019, 2025), Card, Lemieux & Riddell (2020), Connolly et al. (2023), Laliberté (2025) |
| Child Penalty Atlas and hours | 205 | [w2c_child_penalty.md](shards/w2c_child_penalty.md) | 134-country *Child Penalty Atlas*, Cook et al. (2021) Uber/CPS, Cubas, Juhn & Silos (2023), González & Zoabi (2026) Spanish MCVL |
| Hiring audits and experiments | 196 | [w2d_audits_experiments.md](shards/w2d_audits_experiments.md) | Schaerer et al. (2023) 361,645-application meta-dataset, Park & Oh (2025), Birkelund et al. (2022) GEMM, Ahmed et al. (2021), Lippens (2024) |
| UK pay transparency and global wages | 95 | [w2e_uk_gpg_global.md](shards/w2e_uk_gpg_global.md) | 94,220 UK employer filings (2017–2025, 15,733 firms), Oostendorp OWW3 (171 countries), Germany, China, Brazil, and France bundles |
| Flagship open-access landmarks | 148 | [w2f_landmark_papers.md](shards/w2f_landmark_papers.md) | 21 decomposed open-access manuscripts paired with Tier 3 `.do` script audits (CCK 2016, Morchio & Moser 2026, Caldwell & Danieli 2024, Roussille 2024) |

Across Tier 1 Stata conversions where upstream logs or published tables allow direct verification, Python `pyfixest` and R `fixest` reproduce the Stata coefficients to four to seven decimal places. Verified matches include Card, Lemieux, and Riddell's (2020) Canadian union wage tables, González and Zoabi's (2026) Spanish Social Security regression discontinuities, Wasserman's (2023) physician hours first stage (`-0.1706` against `-0.17`), and Ahmed, Granberg, and Khanna's (2021) Swedish correspondence regressions (`+0.1430052`).

## Pooled estimates and publication selection across five arms

As set out in [METHODS.md](../METHODS.md), we estimate separate DerSimonian-Laird random-effects models and study-clustered Funnel-Asymmetry and Precision-Effect Tests (FAT-PET and PEESE) for each distinct estimand family. All gender contrasts follow the female-minus-male sign convention. Under that rule, negative log-wage or child-penalty figures indicate lower female outcomes, whereas positive policy difference-in-differences figures indicate gap compression.

| Estimand arm | Estimates (`k`) | Study clusters | Random-effects mean (SE) | Heterogeneity (`tau^2`) | PET intercept (SE) | PEESE intercept (SE) | FAT slope `p`-value |
|---|---:|---:|---|---:|---|---|---:|
| Log wage gap (all levels) | 449 | 19 | -0.2036 (0.0049) | 0.0108 | -0.1151 (0.0341) | -0.1562 (0.0292) | 0.005 |
| Log wage gap (published tables) | 109 | 11 | -0.1188 (0.0093) | 0.0090 | -0.0689 (0.0292) | -0.0784 (0.0313) | 0.364 |
| Event-study child penalty (proportion) | 196 | 5 | -0.2729 (0.0090) | 0.0142 | -0.1713 (0.0054) | -0.1889 (0.0021) | 0.116 |
| Hiring-audit log callback ratio | 113 | 102 | +0.0600 (0.0162) | 0.0202 | -0.0051 (0.0159) | +0.0206 (0.0165) | 0.010 |
| Pay-transparency DiD compression | 15 | 3 | +0.0179 (0.0016) | 0.0000 | +0.0102 (0.0001) | +0.0158 (0.0003) | 0.001 |

The table above highlights two striking patterns. First, across 113 primary hiring-correspondence experiments from 102 study clusters between 1976 and 2023, a conventional random-effects average suggests a 6.0% callback preference toward female applicants (`+0.0600`, SE `0.0162`). Yet the FAT test detects statistically significant funnel asymmetry (`fat_slope = +0.7640`, SE `0.2901`, `p = 0.010`). Smaller, less precise correspondence studies disproportionately report positive female callback advantages. Once adjusted for precision, both PET (`-0.0051`, SE `0.0159`, `p = 0.751`) and PEESE (`+0.0206`, SE `0.0165`, `p = 0.216`) are indistinguishable from zero. That precision-adjusted null aligns closely with Patrick Kline, Evan Rose, and Christopher Walters's (2022) 83,643-application Fortune 500 experiment (`+0.0027`, SE `0.0123`). Beneath that aggregate parity, our subgroup replications confirm strong occupational sorting: female callbacks sit roughly 26 to 30 log points higher in female-typed roles and 3 to 4 log points lower in male-typed roles.

Second, across enforced workplace pay-transparency evaluations, difference-in-differences estimates pool tightly around a `+0.0179` log-point reduction in the gender pay gap (SE `0.0016`, PEESE `+0.0158`). That quasi-experimental benchmark complements our within-employer fixed-effects replication of 94,220 UK mandatory filings across 15,733 firms in [w2e_uk_gpg_global.md](shards/w2e_uk_gpg_global.md). Continuing UK employers narrowed their mean hourly gender pay gap by `3.71` percentage points (SE `0.0011`) and their median hourly gap by `2.18` percentage points between 2017/18 and 2025/26. Compression was fastest right above the 250-employee disclosure threshold (`+4.03` percentage points).

## Multivariate meta-regression of log wage-gap specifications

Why does the pooled random-effects log wage gap across all 449 level estimates (`-0.2036`, spanning raw through full-control ladders from 1973 to 2023) sit roughly 8.5 log points wider than the average published table estimate (`-0.1188`)? To separate historical convergence from researcher covariate selection, the table below reports our DerSimonian-Laird random-effects meta-regression over all 449 log wage-gap estimates, with CR1 standard errors clustered by study (`weighted R^2 = 0.743`).

| Moderator variable | Coefficient (log points) | Study-clustered SE | `t`-statistic | `p`-value | Economic interpretation |
|---|---:|---:|---:|---:|---|
| Intercept (year 2000 U.S. baseline) | -0.2315 | 0.0230 | -10.08 | <0.001 | Unadjusted year-2000 baseline female log wage penalty |
| Controls for actual work experience | +0.0876 | 0.0314 | 2.79 | 0.012 | Shrinks estimated penalty by 8.8 log points |
| Controls for potential experience | +0.0377 | 0.0297 | 1.27 | 0.220 | Captures less than half as much gap as actual experience |
| Controls for hours worked | +0.0415 | 0.0128 | 3.26 | 0.004 | Shrinks estimated penalty by 4.2 log points |
| Controls for occupation | +0.0327 | 0.0161 | 2.03 | 0.057 | Absorbs 3.3 log points of occupational sorting |
| Controls for industry | +0.0176 | 0.0167 | 1.06 | 0.304 | Absorbs an additional 1.8 log points with occupation |
| Controls for completed education | -0.0524 | 0.0312 | -1.68 | 0.110 | Widens adjusted penalty where women exceed men in schooling |
| Controls for employment selection | -0.0468 | 0.0382 | -1.22 | 0.237 | Selection corrections point toward larger latent penalties |
| Controls for union status | +0.0096 | 0.0126 | 0.76 | 0.455 | Small average net shift across eras |
| Controls for firm fixed effects | +0.0071 | 0.0261 | 0.27 | 0.789 | Imprecisely estimated conditional on occupation and industry |
| Controls for children or marital status | -0.0134 | 0.0128 | -1.05 | 0.310 | Slight widening due to male marriage premia in pooled samples |
| Hourly pay measure indicator | +0.0058 | 0.0304 | 0.19 | 0.850 | Absorbed once direct hours controls are included |
| Decade trend `(year - 2000) / 10` | +0.0416 | 0.0070 | 5.91 | <0.001 | Secular convergence of 4.2 log points per decade |
| Canada indicator | +0.0222 | 0.0105 | 2.12 | 0.048 | Canadian gaps average 2.2 log points narrower than U.S. gaps |
| Replicated specification indicator | -0.0370 | 0.0223 | -1.66 | 0.114 | Modest difference once covariates and decade are held fixed |

Three substantive conclusions follow from these estimates. First, observable specification choices and sample dates explain nearly three-quarters (`74.3%`) of the dispersion across the 449 wage-gap estimates. Replacing potential experience with actual cumulative work experience shrinks the unexplained female penalty by `8.76` log points, compared with `3.77` log points for potential experience. Conditioning on work hours (`+4.15` log points) and occupation plus industry (`+5.03` log points combined) compresses the residual gap further. Second, conditioning on education shifts modern estimates in the opposite direction (`-5.24` log points). Our 45-year CPS MORG replication ladder shows why that sign flipped over time. Education controls slightly narrowed the U.S. wage gap in 1979 (`-0.4404` raw to `-0.4297` human-capital-adjusted), crossed zero effect in 1990 (`-0.3045` to `-0.3043`), and widened the conditional 2023 penalty by more than 5 log points (`-0.1642` raw to `-0.2164`) after women overtook men in university attainment.

Third, once covariate flags and sample decade are controlled for, the indicator for our own Python and R replications (`-0.0370`, SE `0.0223`, `p = 0.114`) is not statistically distinguishable from published estimates at conventional thresholds. The larger raw average among replicated rows comes from including 1970s and 1980s CPS and Canadian LFS raw-gap rungs from our four-step specification ladders rather than computational divergence.

## Distributional rotation and child-penalty heterogeneity

Unconditional Recentered Influence Function (RIF) quantile regressions across both U.S. CPS MORG (1980–2023) and Canadian Labour Force Survey microdata (1997–2017) document a marked rotation of the gender wage gap toward the upper tail. In the 1980 U.S. CPS, the fully adjusted gap peaked near the median: `-0.1192` at the 10th percentile, `-0.3327` at the 50th, and `-0.2385` at the 90th. By 2023, bottom- and middle-decile gaps had compressed to `-0.0617` and `-0.1239`, leaving the 90th-percentile glass ceiling at `-0.1996` – an improvement of under 4 log points over 43 years. In Canada (`2017` LFS), public-sector and union wage compression masks the raw 90th-percentile gap (`-0.1273` raw against `-0.1652` at the median). Once detailed occupation, industry, union, public sector, and tenure are held constant, a monotonic Canadian glass ceiling emerges from `-0.1029` at the 10th percentile to `-0.1452` at the 99th percentile.

Event-study child penalties exhibit similarly structured institutional variation around a global random-effects mean of `-0.2729` (27.3%, SE `0.90` percentage points across `k = 196` estimates). Pooled penalties average `-0.1564` (15.6%) across the Nordic economies, `-0.2895` (28.9%) across Anglo-Saxon samples, and `-0.2925` (29.2%) across German-speaking Europe and the Netherlands. That cross-national gradient reappears inside Canada across 281 Census Divisions (`laliberte_2025_borealis`). Ten-year maternal earnings penalties sit near `-0.2469` in Quebec, where low-fee universal childcare reaches 66% take-up, compared with `-0.3790` in resource-intensive Alberta (`34.1%` childcare take-up).

## Limitations and Wave 3 priorities

We would note two limitations of the Wave 2 meta-analytic sample. First, although 148 unique studies contribute to the 1,197 estimates across all estimand families, the 449 level log-wage rows draw heavily on our multi-decade U.S. CPS, March CPS, NLSY79, and Canadian LFS ladders (`19` study clusters). Similarly, the 196 child-penalty rows draw primarily on multi-country and subnational administrative atlases (`5` study clusters, led by the 134-country *Child Penalty Atlas* and Canadian LAD and IID deposits). Clustering standard errors by `study_id` guards against overstating precision, yet adding single-estimate published rows from the remaining observational papers in `catalog/studies.jsonl` will broaden cluster breadth in Wave 3. Second, Tier 3 code audits on Card, Cardoso, and Kline (2016) versus Morchio and Moser (2026) reveal that AKM firm-sorting shares depend on whether 6-digit occupation, tenure, and hours are absorbed inside the AKM worker-firm estimation step. Retrieving the remaining openICPSR and Harvard Dataverse code packages from [MANUAL_RETRIEVAL.md](../MANUAL_RETRIEVAL.md) will allow us to code that internal AKM covariate vector across all 49 firm-sorting studies.
