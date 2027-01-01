# Gender Pay Gap Replication and Meta-Analysis

What is the magnitude of the gender pay gap across economies and decades, and how severely does conditioning on endogenous workplace controls distort reported estimates? Over the past five decades, economists and sociologists have produced hundreds of empirical estimates of gender earnings inequality across household surveys, administrative registers, and field experiments. Yet a large share of published wage regressions condition on occupation, industry, firm fixed effects, hours worked, and actual cumulative work experience. Because those variables are post-determined labour-market outcomes and potential colliders, conditioning on them describes the proximate channels of the gap rather than explaining away the disparity.

This repository houses a large-scale replication archive and meta-analysis of empirical research on the gender pay gap built around strict causal conditioning discipline. There are three core components to the project. First, we assemble a structured bibliography and replication catalogue covering wage decompositions, matched employer-employee models, parenthood event studies, hiring correspondence experiments, and evaluations of pay-transparency laws. Second, we collect and audit the available replication programs and public-use microdata without requiring a proprietary Stata licence or restricted data-centre access. That harness lets us re-run specifications across nested causal conditioning tiers, separating unconditional and pre-career benchmarks from regressions conditioned on endogenous mediators and job-cell colliders. Third, we pool published and re-estimated effect sizes in a hierarchical meta-regression framework that separates institutional and temporal variation from bad-control attenuation and publication selection.

## Wave 1 and Wave 2 archive status

The table below summarizes the holdings in `catalog/`, `replications/`, `data/`, and `REPORTS/` as of January 1, 2027.

| Registry or holding | Count | Tracked location | Scope and contents |
|---|---:|---|---|
| Empirical and methodological studies | 293 | `catalog/studies.jsonl`, `.csv` | DOI-verified bibliography across six substantive strands (1973–2026) |
| Specification-level meta-analysis estimates | 1,197 | `catalog/estimates.jsonl`, `.csv` | 749 Python/R replicated estimates + 448 source-grounded published estimates across 148 studies |
| Replication packages catalogued | 172 | `catalog/replication_packages.jsonl`, `.csv` | Deposits across openICPSR, Zenodo, Harvard Dataverse, Borealis, OSF, and GitHub |
| Open replication packages downloaded | 67 | `replications/<study_id>/` | 4,739 inventoried files (3.88 GB local + R2): 29 Tier 1, 11 Tier 2, 26 Tier 3, 1 Tier 4 |
| Microdata and benchmark datasets | 93 | `catalog/datasets.jsonl`, `.csv` | 28 open direct, 18 free registration, 19 scientific-use application, 28 restricted RDC |
| Public microdata mirrored to R2 | 5 series | `r2://gender-pay-gap` (`2.59 GB`) | NBER CPS MORG (1979–2023), Canadian LFS (1976–2017), UK GPG (2017–2025), Child Penalty Atlas, World Bank |

## Headline Wave 2 findings

Full causal conditioning-tier tables, specification meta-regressions, FAT-PET-PEESE publication-bias tests, and Stata-free replication diagnostics appear in [REPORTS/WAVE2_META_ANALYSIS.md](REPORTS/WAVE2_META_ANALYSIS.md):

- **Total gaps versus collider-conditioned residuals:** In post-2010 samples, the unconditional total log wage gap (`Tier 1`) averages `-0.1651` with a standard error of `0.0047`, and holding pre-career schooling and age cohort fixed (`Tier 2`) reveals a `-0.2059` log-point disparity because women enter the modern labour market with higher educational attainment than men. By contrast, `69%` of post-2010 wage regressions in our corpus sit in `Tier 4`, conditioning on coincident occupation, industry, union, or firm colliders, where the partial gender coefficient averages `-0.1112`. That drop from `-0.2059` to `-0.1112` does not explain away the gap; rather, it indicates that roughly half of the qualification-adjusted pay disparity operates through job sorting, firm premia, hours, and post-birth experience trajectories, alongside potential collider attenuation within job cells.
- **Specification sensitivity across 449 wage regressions:** Sample decade, country, and endogenous right-hand-side controls account for `74.3%` of cross-estimate variance (`weighted R^2 = 0.743`). Conditioning on actual cumulative work experience shifts the partial gender slope upward by `+8.76` log points, hours controls shift it by `+4.15` log points, and occupation plus industry controls shift it by `+5.03` log points, whereas schooling controls shift modern estimates `-5.24` log points wider.
- **Hiring-audit funnel asymmetry at job entry:** Across `k = 113` primary correspondence audits from `102` study clusters, a naive random-effects mean shows a slight `+0.0600` log callback ratio favouring female applicants. Yet the FAT slope test detects significant small-study asymmetry at `p = 0.010`, while precision-adjusted PET at `-0.0051` and PEESE at `+0.0206` sit at aggregate parity beneath sharp occupational sorting of `+0.30` log odds in female-typed roles against `-0.03` in male-typed roles.
- **Direct mechanisms and pay-transparency shocks:** Treating post-birth earnings trajectories directly as the outcome rather than conditioning out experience and hours, long-run event-study child penalties average `-27.3%` globally across `k = 196` estimates, ranging from `-15.6%` in Nordic countries and `-24.7%` in universal-childcare Quebec to `-28.9%` across Anglo-Saxon economies and `-37.9%` in Alberta. Enforced pay-transparency mandates compress organizational gender pay gaps by `+1.79` log points across `k = 15` estimates with `tau^2 = 0.0`, while continuing UK employers narrowed their unconditional organization-wide mean hourly gap by `3.71` percentage points within-firm from 2017/18 to 2025/26.

## Repository layout

- [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) synthesizes the six substantive strands of the gender pay gap literature, summarizes code-audit findings, and links to the eight detailed thematic reviews in `docs/lit_review/`.
- [METHODS.md](METHODS.md) sets out the causal bad-control and collider protocol, the four causal conditioning tiers, the Stata-free Python and R execution stack, the public-only data boundary, and the meta-regression models.
- [REPORTS/WAVE2_META_ANALYSIS.md](REPORTS/WAVE2_META_ANALYSIS.md) presents the Wave 2 replication results and links to the six shard audit reports in `REPORTS/shards/`.
- [DATA.md](DATA.md) catalogues the underlying survey, census, and administrative microdata sources used across the literature, along with their access rules and Cloudflare R2 mirroring.
- [MANUAL_RETRIEVAL.md](MANUAL_RETRIEVAL.md) lists gated openICPSR deposits, publisher supplements, rate-deferred Harvard Dataverse packages, and public-use microdata extracts queued for owner retrieval.
- `catalog/` contains the tracked machine-readable registries (`studies.jsonl`, `estimates.jsonl`, `replication_packages.jsonl`, `datasets.jsonl`, and `manual_retrieval.jsonl`, alongside CSV exports).
- `replications/<study_id>/` stores each downloaded study's provenance manifest (`manifest.json`), SHA-256 file inventory (`inventory.json`), specification notes (`NOTES.md`), and project-authored replication harness (`harness/`). Upstream archives and unpacked third-party data live locally in gitignored `upstream/` folders and mirror to Cloudflare R2 (`r2://gender-pay-gap`).
- `src/gpg/` implements the `gpg` command-line package, including Stata `.dta` reading (`pyreadstat`), Blinder-Oaxaca and RIF quantile decompositions (`gpg.stata_tools`), `.do`-file specification extraction (`gpg audit-stata`), public microdata downloaders (`gpg fetch-public-microdata`), and Cloudflare R2 synchronization (`gpg r2-push` and `gpg r2-pull`).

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
uv run gpg ingest --study <study_id> --archive inbox/<filename>.zip
uv run gpg build-catalog
uv run gpg r2-status
uv run gpg r2-push
uv run gpg r2-pull
```

## Licence

Code written for this project is released under the MIT Licence in [LICENSE](LICENSE). Compiled bibliographic and meta-analytic tables are released under CC BY 4.0, while upstream replication packages and external microdata remain under their original licences as documented in [LICENSE-DATA.md](LICENSE-DATA.md).
