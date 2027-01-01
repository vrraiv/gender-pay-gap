# Wave 2 Replication and Estimate Extraction Protocol

Every Wave 2 subagent operates inside `C:\projects\gender-pay-gap` and writes specification-level meta-analysis rows to its own isolated JSONL file `catalog/estimate_shards/<shard_id>.jsonl`, reproducible scripts to `replications/<study_id>/harness/`, and a replication audit report to `REPORTS/shards/<shard_id>.md`.

## Mandatory Zero-Mock and Grounded Provenance Rules

1. **Zero fabrication or parametric memory:** Never invent, guess, or recall point estimates, standard errors, or sample sizes from model memory. Every `EstimateRecord` row MUST come from either:
   - **Direct computation** (`source_type` = `"replicated_original"` or `"replicated_harmonized"`) executed on local data in `data/raw/` or `replications/<study_id>/upstream/extracted/` via Python (`pyreadstat`, `pyfixest`, `statsmodels`, `gpg.stata_tools`) or R 4.5.1 (`C:\Program Files\R\R-4.5.1\bin\Rscript.exe` with `haven`, `fixest`, `oaxaca`, `metafor`).
   - **Direct local file extraction** (`source_type` = `"published"`) read from a downloaded open-access full-text PDF/table (`literature/pdfs/downloads/<paper_id>/processed/`), an upstream replication output table/CSV/XLSX in `replications/<study_id>/upstream/extracted/`, or an archived meta-dataset on disk.
2. **Mandatory `provenance` object on every `EstimateRecord`:**
   Every JSON line in `catalog/estimate_shards/<shard_id>.jsonl` must validate against `gpg.schema.EstimateRecord` and include a `provenance` dict pointing to the exact local file on disk:
   ```json
   {
     "estimate_id": "cps_morg_2023_step3_occ_ind",
     "study_id": "blau_kahn_2017_jel",
     "study_citation": "Harmonized CPS MORG 2023 replication (Blau & Kahn specification ladder)",
     "publication_status": "harmonized_replication",
     "estimand_family": "log_wage_gap",
     "effect_size": -0.1421,
     "std_error": 0.0038,
     "sample_size": 134512,
     "country": "United States",
     "year_start": 2023,
     "year_end": 2023,
     "pay_concept": "hourly_log_wage",
     "female_minus_male_sign": true,
     "controls_education": true,
     "controls_actual_exp": false,
     "controls_potential_exp": true,
     "controls_tenure": false,
     "controls_hours": true,
     "controls_occupation": true,
     "controls_industry": true,
     "controls_union": false,
     "controls_firm_fe": false,
     "controls_children_marital": false,
     "controls_selection": false,
     "decomposition_reference": "pooled",
     "source_type": "replicated_harmonized",
     "table_ref": "replications/cps_morg_harmonized/harness/run_cps_ladder.py",
     "notes": "Weighted WLS log hourly wage regression on full-time workers aged 25-64 with occupation and industry FE.",
     "provenance": {
       "paper_id": "cps_morg_harmonized",
       "file_path": "C:/projects/gender-pay-gap/data/raw/cps_morg/morg2023.dta",
       "source_type": "supplement_table",
       "target_text": "Computed via replications/cps_morg_harmonized/harness/run_cps_ladder.py on morg2023.dta"
     }
   }
   ```
3. **Sign convention (`female_minus_male_sign: true`):**
   - For `log_wage_gap`: negative values mean women earn less than men (for example, `-0.18` = an 18 log-point penalty for women). If an Oaxaca-Blinder decomposition computes `mean_male - mean_female = +0.18`, negate the unexplained/raw differential to `-0.18` when storing with `female_minus_male_sign: true` (and state the sign flip in `notes`).
   - For `child_penalty_pct`: store percentage drop for mothers relative to fathers as negative (for example, `-0.31` or `-31.0` — use proportions in `[-1.0, 1.0]`, e.g., `-0.31` = 31% child penalty, and state proportion units in `notes`!).
   - For `audit_callback_ratio`: store log callback ratio / log odds ratio $\ln(\text{callback}_F / \text{callback}_M)$ so `0.0` is parity, negative penalizes women, and positive favours women!
   - For `firm_sorting_share`: store the log-point contribution of firm sorting (negative when firm sorting lowers female wages relative to male wages) or clearly tag `estimand_family` (`firm_sorting_log_pts` vs `firm_bargaining_log_pts`).
4. **Validation before concluding:**
   Run `uv run python -c "from pathlib import Path; from gpg.catalog import read_jsonl; from gpg.schema import EstimateRecord; recs = read_jsonl(Path('catalog/estimate_shards/<shard_id>.jsonl'), EstimateRecord); print('Validated:', len(recs))"` and run `style_check.py` on `REPORTS/shards/<shard_id>.md`. Reply with a short summary without dumping raw JSONL lines into chat.
