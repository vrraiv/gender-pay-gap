# Gender Pay Gap Replication and Meta-Analysis

What is the magnitude of the gender pay gap across economies and decades, and how severely does conditioning on endogenous workplace controls distort reported estimates? Over the past five decades, economists and sociologists have produced hundreds of empirical estimates of gender earnings inequality across household surveys, administrative registers, and field experiments. Yet a large share of published wage regressions condition on occupation, industry, firm fixed effects, hours worked, and actual cumulative work experience. Because those variables are post-determined labour-market outcomes and potential colliders, conditioning on them describes the proximate channels of the gap rather than explaining away the disparity.

This repository houses a large-scale replication archive and meta-analysis of empirical research on the gender pay gap built around strict causal conditioning discipline. There are three core components to the project. First, we assemble a structured bibliography and replication catalogue covering wage decompositions, matched employer-employee models, parenthood event studies, hiring correspondence experiments, and evaluations of pay-transparency laws. Second, we collect and audit the available replication programs and public-use microdata without requiring a proprietary Stata licence or restricted data-centre access. That harness lets us re-run specifications across nested causal conditioning tiers, separating unconditional and pre-career benchmarks from regressions conditioned on endogenous mediators and job-cell colliders. Third, we pool published and re-estimated effect sizes in a hierarchical meta-regression framework that separates institutional and temporal variation from bad-control attenuation and publication selection.

## Wave 1 through Phase B archive status

The table below summarizes the holdings in `catalog/`, `replications/`, `data/`, and `REPORTS/` as of January 1, 2027.

| Registry or holding | Count | Tracked location | Scope and contents |
|---|---:|---|---|
| Empirical and methodological studies | 293 | `catalog/studies.jsonl`, `.csv` | DOI-verified bibliography across six substantive strands (1963–2026) |
| Specification-level meta-analysis estimates | 2,906 | `catalog/estimates.jsonl`, `.csv` | 1,581 Python/R replicated estimates (781 original + 800 counterfactual) + 1,325 bounding-box-verified published estimates across 231 literature studies and 3 project benchmark series |
| Replication packages catalogued | 172 | `catalog/replication_packages.jsonl`, `.csv` | Deposits across openICPSR, Zenodo, Harvard Dataverse, Borealis, OSF, and GitHub |
| Open replication packages downloaded | 77 | `replications/<study_id>/` | 5,323 inventoried files (24.77 GB unpacked, mirrored to R2): 37 Tier 1, 11 Tier 2, 28 Tier 3, 1 Tier 4 |
| Microdata and benchmark datasets | 93 | `catalog/datasets.jsonl`, `.csv` | 28 open direct, 18 free registration, 19 scientific-use application, 28 restricted RDC |
| Public microdata and archives in R2 | 1,071 objects | `r2://gender-pay-gap` (`6.73 GB`) | All 77 archives + PDFs + NBER CPS MORG, Canadian LFS, UK GPG (83,008 filings), Child Penalty Atlas, World Bank |

## Headline Phase B findings

Three-level `metafor::rma.mv` models, within-study `fixest::feols` contrasts, Borjas division-bias and sample-cutoff grids, and flagship Tier-1 replications appear in [REPORTS/PHASE_B_SYNTHESIS.md](REPORTS/PHASE_B_SYNTHESIS.md), which builds on [REPORTS/WAVE3_META_ANALYSIS.md](REPORTS/WAVE3_META_ANALYSIS.md) and [REPORTS/WAVE2_META_ANALYSIS.md](REPORTS/WAVE2_META_ANALYSIS.md). An adversarial review before these numbers were frozen changed several earlier results; the report lists the corrections, and the wage-gap figures below supersede the first Phase B draft.

- **About half of the variation in published wage gaps lies within studies.** The headline pool holds `833` level log-wage rows from `46` studies. The three-level mean is `-0.1884` (CR2 standard error `0.0149`), with `53.9%` of heterogeneity between studies and `46.0%` across specifications inside one study. Post-2010 means are `-0.1865` unconditional (`k = 34`, `13` studies), `-0.2412` with schooling and cohort (`k = 26`, `8` studies, `6.2` degrees of freedom), and `-0.1222` with job and firm controls (`k = 191`, `23` studies).
- **Adding collider controls moves estimates by about nine log points on identical samples.** Across `513` rows in `128` cells from `32` studies that hold study, country, period, pay concept, and sample size fixed, adding Tier 3 hours and experience shifts the Tier 2 coefficient by `+0.0448` (`0.0153`) and adding Tier 4 job and firm controls shifts it by `+0.0890` (`0.0098`). Occupation controls carry most of the movement. These are changes in estimates under specification choices; they do not measure a latent gap.
- **Contested controls have their own categories.** Specifications that condition on undergraduate major (Tier 2b) and on marital status or children alone (Tier 3b) are reported separately, pending an owner decision on whether major is a pre-career trait. In Sloane, Hurst, and Black (2021), about `45%` of the 1978–1987 cohort's raw gap co-moves with major.
- **Cutoffs, division bias, and filters.** The Tier 2 benchmark stays between `-0.23` and `-0.25` across cumulative minimum-year cutoffs from 1990 to 2015, but non-overlapping decades vary by about seven log points, so we do not claim a regime break or stability over time. On `604,512` hourly-paid U.S. workers, dividing weekly pay by usual hours opens a `-2.49` log-point wedge at Tier 3 after 1994, and dividing by reference-week hours in the Canadian LFS creates an `8.42` log-point artefact. Full-time filters exclude `2.5` to `2.8` times as many women as men and narrow raw gaps while widening Tier 3 gaps.
- **Policy and mechanism arms are thin, and the text says so.** Earnings-only child penalties pool to `-0.2397` (`6` studies). Hiring-audit means cannot be distinguished from zero after correcting small-study asymmetry, but only `2` of `114` are powered for an assumed `0.05` log ratio, so that is not evidence of parity. The salary-history pool (`+0.0427`, `3` studies, `2.0` degrees of freedom) has an interval that includes zero.

## Repository layout

- [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) synthesizes the six substantive strands of the gender pay gap literature, summarizes code-audit findings, and links to the eight detailed thematic reviews in `docs/lit_review/`.
- [METHODS.md](METHODS.md) sets out the causal bad-control and collider protocol, the four causal conditioning tiers, the Stata-free Python and R execution stack, the public-only data boundary, and the meta-regression models.
- [REPORTS/PHASE_B_SYNTHESIS.md](REPORTS/PHASE_B_SYNTHESIS.md) presents the 2,906-estimate three-level `metafor` synthesis, within-study paired counterfactuals, Borjas division-bias and sample-cutoff grids, and flagship Tier-1 replications (building on [REPORTS/WAVE3_META_ANALYSIS.md](REPORTS/WAVE3_META_ANALYSIS.md) and [REPORTS/WAVE2_META_ANALYSIS.md](REPORTS/WAVE2_META_ANALYSIS.md)) and links to all 18 shard reports in `REPORTS/shards/`.
- [DATA.md](DATA.md) catalogues the underlying survey, census, and administrative microdata sources used across the literature, along with their access rules and Cloudflare R2 mirroring.
- [PHASE_A_SHORTLIST.md](PHASE_A_SHORTLIST.md) prioritizes the 16 highest-return browser downloads and two optional IPUMS extracts from the full queue in [MANUAL_RETRIEVAL.md](MANUAL_RETRIEVAL.md).
- `catalog/` contains the tracked machine-readable registries (`studies.jsonl`, `estimates.jsonl`, `replication_packages.jsonl`, `datasets.jsonl`, and `manual_retrieval.jsonl`, alongside CSV exports).
- `replications/<study_id>/` stores each downloaded study's provenance manifest (`manifest.json`), SHA-256 file inventory (`inventory.json`), specification notes (`NOTES.md`), and project-authored replication harness (`harness/`). Upstream archives, raw microdata, and PDFs mirror to Cloudflare R2 (`r2://gender-pay-gap`) and materialize on demand into the `F:\devstorage\gender-pay-gap` fallback store, keeping the tracked `C:\` working tree lightweight.
- `src/gpg/` implements the `gpg` command-line package, including Stata `.dta` reading (`pyreadstat`), Blinder-Oaxaca and RIF quantile decompositions (`gpg.stata_tools`), `.do`-file specification extraction (`gpg audit-stata`), public microdata downloaders (`gpg fetch-public-microdata`), and cloud-first R2 materialization and cache eviction (`gpg r2-push`, `gpg r2-pull`, `gpg materialize`, and `gpg evict`).

## Environment and commands

The Python pipeline runs on Python 3.12 or newer (developed on Python 3.14.3) managed by `uv`, paired with local R 4.5 (`haven`, `fixest`, `oaxaca`, `metafor`, `sandwich`, and `quantreg`) for executing upstream R packages and cross-checking Stata conversions.

```powershell
uv sync
uv run gpg status
uv run gpg r-check
uv run gpg audit-stata fortin_2019_cje
uv run gpg fetch-public-microdata
uv run gpg build-estimates
uv run python scripts/run_phase_b_meta_analysis.py
uv run gpg validate
uv run pytest
```

To ingest an archive downloaded manually from [MANUAL_RETRIEVAL.md](MANUAL_RETRIEVAL.md) or synchronize gitignored archives and raw public microdata with Cloudflare R2 (`gender-pay-gap`):

```powershell
uv run gpg ingest-inbox
uv run gpg ingest --study <study_id> --archive inbox/<filename>.zip
uv run gpg build-catalog
uv run gpg r2-status
uv run gpg r2-push
uv run gpg materialize --study goldin_2014
uv run gpg evict --keep-over-mb 500
```

## Licence

Code written for this project is released under the MIT Licence in [LICENSE](LICENSE). Compiled bibliographic and meta-analytic tables are released under CC BY 4.0, while upstream replication packages and external microdata remain under their original licences as documented in [LICENSE-DATA.md](LICENSE-DATA.md).
