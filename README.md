# Gender Pay Gap Replication and Meta-Analysis

What is the magnitude of the gender pay gap across economies and decades, and how severely does conditioning on endogenous workplace controls distort reported estimates? Over the past five decades, economists and sociologists have produced hundreds of empirical estimates of gender earnings inequality across household surveys, administrative registers, and field experiments. Yet a large share of published wage regressions condition on occupation, industry, firm fixed effects, hours worked, and actual cumulative work experience. Because those variables are post-determined labour-market outcomes and potential colliders, conditioning on them describes the proximate channels of the gap rather than explaining away the disparity.

This repository houses a large-scale replication archive and meta-analysis of empirical research on the gender pay gap built around strict causal conditioning discipline. There are three core components to the project. First, we assemble a structured bibliography and replication catalogue covering wage decompositions, matched employer-employee models, parenthood event studies, hiring correspondence experiments, and evaluations of pay-transparency laws. Second, we collect and audit the available replication programs and public-use microdata without requiring a proprietary Stata licence or restricted data-centre access. That harness lets us re-run specifications across nested causal conditioning tiers, separating unconditional and pre-career benchmarks from regressions conditioned on endogenous mediators and job-cell colliders. Third, we pool published and re-estimated effect sizes in a hierarchical meta-regression framework that separates institutional and temporal variation from bad-control attenuation and publication selection.

## Wave 1 through Phase B archive status

The table below summarizes the holdings in `catalog/`, `replications/`, `data/`, and `REPORTS/` as of January 1, 2027.

| Registry or holding | Count | Tracked location | Scope and contents |
|---|---:|---|---|
| Empirical and methodological studies | 293 | `catalog/studies.jsonl`, `.csv` | DOI-verified bibliography across six substantive strands (1963–2026) |
| Specification-level meta-analysis estimates | 2,906 | `catalog/estimates.jsonl`, `.csv` | 1,581 Python/R replicated estimates (781 original + 800 counterfactual) + 1,325 bounding-box-verified published estimates across 233 studies |
| Replication packages catalogued | 172 | `catalog/replication_packages.jsonl`, `.csv` | Deposits across openICPSR, Zenodo, Harvard Dataverse, Borealis, OSF, and GitHub |
| Open replication packages downloaded | 77 | `replications/<study_id>/` | 5,323 inventoried files (24.77 GB unpacked, mirrored to R2): 37 Tier 1, 11 Tier 2, 28 Tier 3, 1 Tier 4 |
| Microdata and benchmark datasets | 93 | `catalog/datasets.jsonl`, `.csv` | 28 open direct, 18 free registration, 19 scientific-use application, 28 restricted RDC |
| Public microdata and archives in R2 | 1,071 objects | `r2://gender-pay-gap` (`6.73 GB`) | All 77 archives + PDFs + NBER CPS MORG, Canadian LFS, UK GPG (83,008 filings), Child Penalty Atlas, World Bank |

## Headline Phase B findings

Full three-level `metafor::rma.mv` models, within-study `fixest::feols` paired counterfactuals, Borjas division-bias and sample-cutoff grids, `WAAP` statistical-power audits, and flagship Tier-1 replications appear in [REPORTS/PHASE_B_SYNTHESIS.md](REPORTS/PHASE_B_SYNTHESIS.md) (building on [REPORTS/WAVE3_META_ANALYSIS.md](REPORTS/WAVE3_META_ANALYSIS.md) and [REPORTS/WAVE2_META_ANALYSIS.md](REPORTS/WAVE2_META_ANALYSIS.md)):

- **Half of all published wage-gap heterogeneity is within-study specification choice:** Across `1,156` level log-wage estimates from `52` study clusters, three-level REML variance splits `51.0%` between studies ($\sigma^2_{\text{between}} = 0.0085$) and `49.0%` within studies across right-hand-side specification choices ($\sigma^2_{\text{within}} = 0.0082$). In post-2010 samples (`k = 538`), three-level hierarchical means stand at `-0.1758` (`SE = 0.0175`) for the unconditional total gap (`Tier 1`) and `-0.2136` (`SE = 0.0078`) conditional on pre-career schooling and birth cohort (`Tier 2`), where between-study heterogeneity virtually disappears (`I2_between = 7.2%`). By contrast, `Tier 4` specifications conditioned on occupation, industry, union, or firm colliders (`k = 280`) average `-0.1173` (`SE = 0.0091`).
- **Within-study paired counterfactuals prove `+7.8` to `+9.3` log-point `Tier 4` attenuation on identical populations:** Absorbing exact `study × country × two-year` cell fixed effects across `993` paired estimates (`106` cells in `36` studies), adding `Tier 3` hours and cumulative experience shifts the `Tier 2` gender slope by `+0.0489` log points (`SE = 0.0123`, `t = 3.97`), while adding `Tier 4` job-cell and firm controls shifts it by `+0.0928` log points (`SE = 0.0075`, `t = 12.42`, `p = 2.2e-14`; `+0.0781` post-2000, `t = 10.35`). Direct Tier-1 microdata replications show that `45%` of the modern college-graduate gap reflects pre-entry undergraduate major (`Sloane, Hurst & Black 2021`), `70%` of the hours-adjusted college gap sits inside 469 three-digit occupations and covaries `-0.0593` per SD of O\*NET schedule rigidity (`Goldin 2014`), `Tier 2` to `Tier 4` attenuation triples from `p10` (`+0.0233`) to `p90` (`+0.0766` in `Blau & Kahn 2017`), and vertical pay-quartile rank skew explains `38%–40%` of UK employer pay gaps against `<0.4%` for overall female headcount (`83,008` filings).
- **Temporal cutoffs, Borjas hours division bias, and full-time filters:** Modern `Tier 2` three-level means stabilize across `2010+` (`-0.2136`), `2015+` (`-0.2059`), and `2020+` (`-0.2036`), making `2010+` a clean modern regime cutoff. On `604,512` hourly-paid U.S. CPS workers, dividing weekly earnings by usual hours creates a `-2.49` log-point post-1994 `Tier 3` wedge relative to direct hourly rates (`-8.42` log points when dividing by reference-week hours in `374,320` Canadian LFS records). Full-time hours filters drop `2.5x–2.8x` higher shares of employed women than men – shrinking raw `Tier 1` gaps while widening `Tier 3` gaps – whereas outlier-trimming rules alter estimates by `<= 0.1` log point.
- **Statistical power (`WAAP`), hiring audits, child penalties, and institutional design:** Whereas `99.7%` of wage regressions (`WAAP = -0.1761`) and `87.0%` of event-study child penalties (`3-level mean = -0.2445`, `WAAP = -0.1976`) achieve `>=80%` power with no `z = 1.96` caliper bunching, only `1.8%` (`2/114`) of hiring audits are adequately powered (`FAT p = 0.010`), and both `WAAP` (`+0.0020`) and `PET` (`-0.0051`) confirm aggregate entry-callback parity beneath firm-level discrimination variance. Enforced employer disclosure mandates (`+0.0179` to `+0.0314` within UK employers), salary-history bans (`+0.0386` 3-level mean; `+0.0776` full-ban RCT compression in `Agan, Cowgill & Gee 2025`), and the 1963 Equal Pay Act (`+0.1061` at the mean 1960 job gap in `Bailey, Helgerman & Stuart 2024`) narrow gender gaps, whereas employee-only U.S. right-to-talk laws trim both female and male pay (`Cullen & Pakzad-Hurson 2023`).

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
uv run python scripts/run_phase_b_meta_analysis.py --sync-legacy-json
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
