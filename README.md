# Gender Pay Gap Replication and Meta-Analysis

How much of the observed earnings difference between men and women reflects differences in hours, occupation, firm sorting, parenthood, or wage-setting institutions, and how much depends on the statistical specification chosen by the researcher? Over the past five decades, economists and sociologists have produced hundreds of empirical estimates of the gender pay gap across survey waves, administrative registers, and field experiments. Yet reported estimates vary widely across studies, in part because researchers condition on different sets of covariates – some of which, such as occupation, tenure, or firm fixed effects, may themselves be shaped by labour market barriers or household specialization.

This repository houses a large-scale replication archive and meta-analysis of empirical research on the gender pay gap. There are three core components to the project. First, we assemble a structured bibliography and replication catalogue covering observational decompositions, matched employer-employee models, parenthood event studies, hiring correspondence experiments, and evaluations of pay-transparency laws. Second, we collect and audit the available replication programs and public-use microdata so that primary specifications can be re-run under original and harmonized control sets. Third, we pool both published and re-estimated effect sizes in a hierarchical meta-regression framework that separates substantive economic moderators from specification choices and publication selection.

## Wave 1 archive status

The table below summarizes the current holdings in `catalog/` and `replications/` following the initial multi-archive collection pass on December 31, 2026.

| Registry or holding | Count | Tracked location | Scope and contents |
|---|---:|---|---|
| Empirical and methodological studies | 293 | `catalog/studies.jsonl`, `.csv` | DOI-verified bibliography across six substantive strands (1973–2026) |
| Replication packages catalogued | 172 | `catalog/replication_packages.jsonl`, `.csv` | Deposits across openICPSR, Zenodo, Harvard Dataverse, Borealis, OSF, and GitHub |
| Open replication packages downloaded | 67 | `replications/<study_id>/` | 4,739 inventoried files (3.88 GB local): 29 Tier 1, 11 Tier 2, 26 Tier 3, 1 Tier 4 |
| Microdata and benchmark datasets | 93 | `catalog/datasets.jsonl`, `.csv` | 28 open direct, 18 free registration, 19 scientific-use application, 28 restricted RDC |
| Manual and deferred retrieval queue | 130 | [MANUAL_RETRIEVAL.md](MANUAL_RETRIEVAL.md) | 88 login-gated or rate-deferred packages, 16 journal supplements, 26 microdata extracts |

## Repository layout

- [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) synthesizes the six substantive strands of the gender pay gap literature, summarizes code-audit findings, and links to the eight detailed thematic reviews in `docs/lit_review/`.
- [METHODS.md](METHODS.md) sets out the four replication tiers, the standardized estimand definitions, the nested covariate harmonization ladder, and the meta-regression and publication-bias models.
- [DATA.md](DATA.md) catalogues the underlying survey, census, and administrative microdata sources used across the literature, along with their access rules.
- [MANUAL_RETRIEVAL.md](MANUAL_RETRIEVAL.md) lists gated openICPSR deposits, publisher supplements, rate-deferred Harvard Dataverse packages, and public-use microdata extracts queued for owner retrieval.
- `catalog/` contains the tracked machine-readable registries (`studies.jsonl`, `replication_packages.jsonl`, `datasets.jsonl`, and `manual_retrieval.jsonl`, alongside CSV exports and per-strand shards in `catalog/shards/`).
- `replications/<study_id>/` stores each downloaded study's provenance manifest (`manifest.json`), SHA-256 file inventory (`inventory.json`), specification notes (`NOTES.md`), and project-authored replication harness (`harness/`). Upstream archives and unpacked third-party data live locally in gitignored `upstream/` folders; see [replications/README.md](replications/README.md) and [LICENSE-DATA.md](LICENSE-DATA.md).
- `src/gpg/` implements the `gpg` command-line package for merging study shards, downloading open replication archives from Dataverse, Borealis, Zenodo, OSF, and GitHub, inventorying Stata, R, Python, SAS, and MATLAB scripts, and fitting meta-analytic estimators.

## Environment and commands

The Python pipeline targets Python 3.12 or newer (developed on Python 3.14.3) managed by `uv`, while R scripts run against the local R installation when executing upstream R replication bundles.

```powershell
uv sync
uv run gpg status
uv run gpg validate
uv run pytest
```

To ingest an archive downloaded manually from [MANUAL_RETRIEVAL.md](MANUAL_RETRIEVAL.md), place the zip file in `inbox/` and run:

```powershell
uv run gpg ingest --study <study_id> --archive inbox/<filename>.zip
uv run gpg build-catalog
```

To retry the open Harvard Dataverse packages that encountered temporary HTTP 429 rate limiting during parallel collection (optionally with `DATAVERSE_API_TOKEN` set in `.env`), run:

```powershell
uv run gpg fetch-queued-dataverse
```

## Licence

Code written for this project is released under the MIT Licence in [LICENSE](LICENSE). Compiled bibliographic and meta-analytic tables are released under CC BY 4.0, while upstream replication packages and external microdata remain under their original licences as documented in [LICENSE-DATA.md](LICENSE-DATA.md).
