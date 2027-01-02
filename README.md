# Gender Pay Gap Replication and Meta-Analysis

What is the magnitude of the gender pay gap across economies and decades, and how severely does conditioning on endogenous workplace controls distort reported estimates? Over the past five decades, economists and sociologists have produced hundreds of empirical estimates of gender earnings inequality across household surveys, administrative registers, and field experiments. Yet a large share of published wage regressions condition on occupation, industry, firm fixed effects, hours worked, and actual cumulative work experience. Because those variables are post-determined labour-market outcomes and potential colliders, conditioning on them describes the proximate channels of the gap rather than explaining away the disparity.

This repository houses a large-scale replication archive and meta-analysis of empirical research on the gender pay gap built around strict causal conditioning discipline. There are three core components to the project. First, we assemble a structured bibliography and replication catalogue covering wage decompositions, matched employer-employee models, parenthood event studies, hiring correspondence experiments, and evaluations of pay-transparency laws. Second, we collect and audit the available replication programs and public-use microdata without requiring a proprietary Stata licence or restricted data-centre access. That harness lets us re-run specifications across nested causal conditioning tiers, separating unconditional and pre-career benchmarks from regressions conditioned on endogenous mediators and job-cell colliders. Third, we pool published and re-estimated effect sizes in a hierarchical meta-regression framework that separates institutional and temporal variation from bad-control attenuation and publication selection.

## Wave 1 through Wave 3 archive status

The table below summarizes the holdings in `catalog/`, `replications/`, `data/`, and `REPORTS/` as of January 1, 2027.

| Registry or holding | Count | Tracked location | Scope and contents |
|---|---:|---|---|
| Empirical and methodological studies | 293 | `catalog/studies.jsonl`, `.csv` | DOI-verified bibliography across six substantive strands (1963–2026) |
| Specification-level meta-analysis estimates | 2,363 | `catalog/estimates.jsonl`, `.csv` | 1,038 Python/R replicated estimates + 1,325 bounding-box-verified published estimates across 231 studies |
| Replication packages catalogued | 172 | `catalog/replication_packages.jsonl`, `.csv` | Deposits across openICPSR, Zenodo, Harvard Dataverse, Borealis, OSF, and GitHub |
| Open replication packages downloaded | 77 | `replications/<study_id>/` | 5,323 inventoried files (24.77 GB unpacked, mirrored to R2): 38 Tier 1, 11 Tier 2, 27 Tier 3, 1 Tier 4 |
| Microdata and benchmark datasets | 93 | `catalog/datasets.jsonl`, `.csv` | 28 open direct, 18 free registration, 19 scientific-use application, 28 restricted RDC |
| Public microdata mirrored to R2 | 5 series | `r2://gender-pay-gap` (`2.59 GB`) | NBER CPS MORG (1979–2023), Canadian LFS (1976–2017), UK GPG (2017–2025), Child Penalty Atlas, World Bank |

## Headline Wave 3 findings

Full causal conditioning-tier tables, 45-cluster specification meta-regressions, FAT-PET-PEESE publication-bias tests, and 100 per cent provenance-verification diagnostics appear in [REPORTS/WAVE3_META_ANALYSIS.md](REPORTS/WAVE3_META_ANALYSIS.md) (building on the Wave 2 baseline in [REPORTS/WAVE2_META_ANALYSIS.md](REPORTS/WAVE2_META_ANALYSIS.md)):

- **Total gaps versus collider-conditioned residuals across 45 study clusters:** Across `746` level log-wage estimates (`353` post-2010), the modern unconditional total log wage gap (`Tier 1`, `k = 44`) averages `-0.1698` with a standard error of `0.0114`, and holding pre-career schooling and age cohort fixed (`Tier 2`, `k = 61`) reveals a `-0.2061` log-point disparity (`SE = 0.0048`) because women enter modern OECD labour markets with higher educational attainment than men. By contrast, `60.1%` of post-2010 wage regressions (`k = 212`) sit in `Tier 4`, conditioning on coincident occupation, industry, union, or firm colliders, where the partial gender coefficient averages `-0.1140` (`SE = 0.0042`). That drop from `-0.2061` to `-0.1140` does not explain away the gap; rather, it reflects channel sorting across occupations, firms, hours, and post-birth trajectories alongside positive-selection collider bias inside achieved job ranks (`Benson, Li & Shue 2026`; `Haegele 2024`).
- **Specification sensitivity across 746 wage regressions:** In our 45-cluster random-effects meta-regression (`weighted R^2 = 0.596`), conditioning on actual cumulative work experience shifts the partial gender slope upward by `+11.19` log points (`p = 0.008`, more than triple potential experience at `+3.47`), occupation controls shift it by `+4.48` log points (`p < 0.001`), and hours controls shift it by `+3.22` log points (`p = 0.011`). Conversely, completed schooling (`-6.00` log points, `p = 0.080`) and employment-selection corrections (`-5.06` log points, `p = 0.076`) shift estimates toward larger latent gaps alongside secular convergence of `+3.59` log points per decade (`p < 0.001`).
- **Hiring-audit parity at entry alongside vacancy sorting and internal promotion bottlenecks:** Across `k = 114` primary correspondence audits from `103` study clusters, small-study funnel asymmetry (`FAT p = 0.010`) lifts the naive random-effects mean to `+0.0593`, whereas precision-adjusted PET (`-0.0051`) and PEESE (`+0.0205`) sit at aggregate parity. Beneath zero mean callback gaps, job-level bounds prove that over `20%` of audited employers discriminate (`Kline & Walters 2021`), vacancy application logs trace `73%` to `92%` of Danish reemployment wage gaps to pre-hire application sorting (`Fluchtmann et al. 2024`), and internal corporate panels document sharp promotion bottlenecks at team-leadership entry, subjective potential ratings, and male-manager networks.
- **Parenthood, AKM firm sorting, quantiles, and policy shocks:** Event-study child penalties average `-26.7%` across `k = 216` estimates (spanning `-15.5%` in Nordic countries, `-19.3%` ten-year tax-register penalties in Taiwan, `-28.9%` in Anglo-Saxon economies, and `-29.2%` in German-speaking Europe), with adoptive and same-sex comparisons confirming social specialization rather than pregnancy biology as the long-run driver. Between-firm AKM sorting averages `-0.0455` log points across `15` estimates (`8` studies), nearly doubling after parenthood, while pooled quantile wage gaps steepen from `-0.1902` at `p10` (`k = 67`) to `-0.2522` at `p50` (`k = 48`) and `-0.2668` at `p90` (`k = 66`). Enforced pay-transparency laws (`+1.79` log points, `k = 15`) and U.S. salary-history bans (`+3.28` log points, `k = 9`) compress gender pay gaps directly.

## Repository layout

- [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) synthesizes the six substantive strands of the gender pay gap literature, summarizes code-audit findings, and links to the eight detailed thematic reviews in `docs/lit_review/`.
- [METHODS.md](METHODS.md) sets out the causal bad-control and collider protocol, the four causal conditioning tiers, the Stata-free Python and R execution stack, the public-only data boundary, and the meta-regression models.
- [REPORTS/WAVE3_META_ANALYSIS.md](REPORTS/WAVE3_META_ANALYSIS.md) presents the Wave 3 provenance-verified expansion and 2,363-estimate meta-analysis results (building on [REPORTS/WAVE2_META_ANALYSIS.md](REPORTS/WAVE2_META_ANALYSIS.md)) and links to all 14 shard audit reports in `REPORTS/shards/`.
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
uv run python scripts/run_wave2_meta_analysis.py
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
