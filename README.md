# Gender Pay Gap Replication and Meta-Analysis

How much of the observed earnings difference between men and women reflects differences in hours, occupation, firm sorting, parenthood, or wage-setting institutions, and how much depends on the statistical specification chosen by the researcher? Over the past five decades, economists and sociologists have produced hundreds of empirical estimates of the gender pay gap across survey waves, administrative registers, and field experiments. Yet reported estimates vary widely across studies, in part because researchers condition on different sets of covariates – some of which, such as occupation, tenure, or firm fixed effects, may themselves be shaped by labour market barriers or household specialization.

This repository houses a large-scale replication archive and meta-analysis of empirical research on the gender pay gap. There are three core components to the project. First, we assemble a structured bibliography and replication catalogue covering observational decompositions, matched employer-employee models, parenthood event studies, hiring correspondence experiments, and evaluations of pay-transparency laws. Second, we collect and audit the available replication programs and public-use microdata so that primary specifications can be re-run under original and harmonized control sets without requiring a proprietary Stata licence or restricted data-centre access. Third, we pool both published and re-estimated effect sizes in a hierarchical meta-regression framework that separates substantive economic moderators from specification choices and publication selection.

## Wave 1 archive status

The table below summarizes the holdings in `catalog/`, `replications/`, and `data/raw/` following the multi-archive collection pass.

| Registry or holding | Count | Tracked location | Scope and contents |
|---|---:|---|---|
| Empirical and methodological studies | 293 | `catalog/studies.jsonl`, `.csv` | DOI-verified bibliography across six substantive strands (1973–2026) |
| Replication packages catalogued | 172 | `catalog/replication_packages.jsonl`, `.csv` | Deposits across openICPSR, Zenodo, Harvard Dataverse, Borealis, OSF, and GitHub |
| Open replication packages downloaded | 67 | `replications/<study_id>/` | 4,739 inventoried files (3.88 GB local): 29 Tier 1, 11 Tier 2, 26 Tier 3, 1 Tier 4 |
| Microdata and benchmark datasets | 93 | `catalog/datasets.jsonl`, `.csv` | 28 open direct, 18 free registration, 19 scientific-use application, 28 restricted RDC |
| Public microdata staged locally | 4+ series | `data/raw/*/manifest.json` | NBER CPS MORG (1979–2023 waves), UK GPG employer census (2017–2025), Child Penalty Atlas, World Bank |

## Repository layout

- [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) synthesizes the six substantive strands of the gender pay gap literature, summarizes code-audit findings, and links to the eight detailed thematic reviews in `docs/lit_review/`.
- [METHODS.md](METHODS.md) sets out the Stata-free Python and R execution policy, the public-only data boundary, the four replication tiers, the nested covariate harmonization ladder, and the meta-regression models.
- [DATA.md](DATA.md) catalogues the underlying survey, census, and administrative microdata sources used across the literature, along with their access rules and Cloudflare R2 mirroring.
- [MANUAL_RETRIEVAL.md](MANUAL_RETRIEVAL.md) lists gated openICPSR deposits, publisher supplements, rate-deferred Harvard Dataverse packages, and public-use microdata extracts queued for owner retrieval (excluding restricted RDC datasets).
- `catalog/` contains the tracked machine-readable registries (`studies.jsonl`, `replication_packages.jsonl`, `datasets.jsonl`, and `manual_retrieval.jsonl`, alongside CSV exports and per-strand shards in `catalog/shards/`).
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
uv run gpg validate
uv run pytest
```

To ingest an archive downloaded manually from [MANUAL_RETRIEVAL.md](MANUAL_RETRIEVAL.md) or retry queued Harvard Dataverse packages once `DATAVERSE_API_TOKEN` is set in `.env`:

```powershell
uv run gpg ingest --study <study_id> --archive inbox/<filename>.zip
uv run gpg fetch-queued-dataverse
uv run gpg build-catalog
```

To synchronize gitignored upstream archives and raw public microdata with the private Cloudflare R2 bucket (`gender-pay-gap`):

```powershell
uv run gpg r2-status
uv run gpg r2-push
uv run gpg r2-pull
```

## Licence

Code written for this project is released under the MIT Licence in [LICENSE](LICENSE). Compiled bibliographic and meta-analytic tables are released under CC BY 4.0, while upstream replication packages and external microdata remain under their original licences as documented in [LICENSE-DATA.md](LICENSE-DATA.md).
