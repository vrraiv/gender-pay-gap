# SPDX-License-Identifier: MIT
"""Stata-free Python + R (fixest) replication of Cullen & Pakzad-Hurson (2023, Econometrica),
doi:10.3982/ECTA19788, 'Equilibrium Effects of Pay Transparency'.

Executes `estimate_cph.R` inside `study_workspace('cullen_pakzad_hurson_2023_ecta')` on the
authors' bundled ACS microdata (`raw_data/usa_00007.csv`, 6,175,271 rows via `select`),
CPS unionization microdata (`raw_data/cps_00020.dta`, 15,656,627 rows), state ROWTT dates
(`states with transparency laws_12-8-2020.xlsx`), and Figure 6 meta-analysis spreadsheet
(`Meta-analysis-numbers pulled-6.1.xlsx`), replicating:
  1. Table I Cols (1)-(5) & Figure 5 overall/union-split ROWTT dynamic DiD wage estimates;
  2. Supplement Figure D.5A gender-specific ROWTT DiD (`Tier 4` occupation/industry-conditioned)
     alongside collider-stripped `Tier 1` and `Tier 2` counterfactual DiD specifications on the
     exact same sample (`estimand_family="transparency_did_log_gap_change"`);
  3. Cross-sectional baseline gender log wage gap ladders (`estimand_family="log_wage_gap"`)
     across Tiers 1-4 on both the Table I full-time private-sector sample (`N=2,306,860`) and
     all prime-age private-sector wage earners (`N=2,974,190`).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from gpg.paths import REPLICATIONS_DIR
from gpg.schema import EstimateRecord
from gpg.storage import study_workspace

STUDY_ID = "cullen_pakzad_hurson_2023_ecta"
CITATION = "Cullen & Pakzad-Hurson (2023, Econometrica) 'Equilibrium Effects of Pay Transparency'"
RSCRIPT_EXE = Path(r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe")


def _prov(spec_label: str, upstream_rel: str) -> dict[str, Any]:
    return {
        "paper_id": STUDY_ID,
        "file_path": f"C:/projects/gender-pay-gap/replications/{STUDY_ID}/manifest.json",
        "source_type": "supplement_table",
        "target_text": (
            f"Replicated from {upstream_rel} via replications/{STUDY_ID}/harness/run_replication.py "
            f"({spec_label})"
        ),
    }


def _rec(
    estimate_id: str,
    estimand_family: str,
    res_block: dict[str, Any],
    *,
    pay_concept: str = "annual_log_wage_income",
    female_minus_male_sign: bool = True,
    source_type: str = "replicated_original",
    table_ref: str,
    notes: str,
    upstream_rel: str = "Replication Files/tables/body_tables.do",
    controls_education: bool = False,
    controls_potential_exp: bool = False,
    controls_hours: bool = False,
    controls_occupation: bool = False,
    controls_industry: bool = False,
    controls_union: bool = False,
    controls_children_marital: bool = False,
) -> EstimateRecord:
    return EstimateRecord(
        estimate_id=estimate_id,
        study_id=STUDY_ID,
        study_citation=CITATION,
        publication_status="peer_reviewed",
        estimand_family=estimand_family,
        effect_size=round(float(res_block["est"]), 6),
        std_error=round(float(res_block["se"]), 6),
        sample_size=int(res_block["n"]),
        country="United States",
        year_start=2000,
        year_end=2016,
        pay_concept=pay_concept,
        female_minus_male_sign=female_minus_male_sign,
        controls_education=controls_education,
        controls_potential_exp=controls_potential_exp,
        controls_hours=controls_hours,
        controls_occupation=controls_occupation,
        controls_industry=controls_industry,
        controls_union=controls_union,
        controls_children_marital=controls_children_marital,
        source_type=source_type,
        table_ref=table_ref,
        notes=notes,
        provenance=_prov(estimate_id, upstream_rel),
    )


def run_cph_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    harness_dir = REPLICATIONS_DIR / STUDY_ID / "harness"
    r_script = harness_dir / "estimate_cph.R"
    results_path = harness_dir / "results.json"
    estimates_path = harness_dir / "estimates.json"

    with study_workspace(STUDY_ID, evict_extracted=True, evict_archive_under_mb=500) as extracted_dir:
        rep_files_dir = extracted_dir / "Replication Files"
        subprocess.run(
            [str(RSCRIPT_EXE), str(r_script), str(rep_files_dir), str(results_path)],
            check=True,
        )

    raw: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8"))

    records: list[EstimateRecord] = [
        # --- Section 1: Table I & Figure 5 Overall / Union-Split ROWTT Wage Effects ---
        _rec(
            "cph2023_rep_tab1_col1_balanced_post",
            "policy_did_overall_log_wage",
            raw["tab1_col1_post"],
            female_minus_male_sign=False,
            source_type="replicated_original",
            table_ref="Table I, Col (1) Balanced Post-ROWTT Mean Effect (t >= 0)",
            notes=(
                "Exact Stata-free fixest replication of Table I Col (1) Mean Effect t in [0,3] on "
                "prime-age full-time private-sector workers across 13 ROWTT states (two-way state and year clustering)."
            ),
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            controls_children_marital=True,
        ),
        _rec(
            "cph2023_rep_tab1_col2_unbalanced_post",
            "policy_did_overall_log_wage",
            raw["tab1_col2_post"],
            female_minus_male_sign=False,
            source_type="replicated_original",
            table_ref="Table I, Col (2) Unbalanced Post-ROWTT Mean Effect (t >= 0)",
            notes="Exact fixest replication of Table I Col (2) unbalanced post-period mean ROWTT wage effect.",
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            controls_children_marital=True,
        ),
        _rec(
            "cph2023_rep_tab1_col3_regyr_post",
            "policy_did_overall_log_wage",
            raw["tab1_col3_post"],
            female_minus_male_sign=False,
            source_type="replicated_original",
            table_ref="Table I, Col (3) Region x Year FE Post-ROWTT Mean Effect (t >= 0)",
            notes="Exact fixest replication of Table I Col (3) adding Census division-by-year FEs.",
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            controls_children_marital=True,
        ),
        _rec(
            "cph2023_rep_tab1_col4_reweight_post",
            "policy_did_overall_log_wage",
            raw["tab1_col4_post"],
            female_minus_male_sign=False,
            source_type="replicated_original",
            table_ref="Table I, Col (4) Fixed Sex x Education Composition Post-ROWTT Mean Effect (t >= 0)",
            notes="Exact fixest replication of Table I Col (4) reweighting state-gender-education cells to t = -1.",
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            controls_children_marital=True,
        ),
        *(
            [
                _rec(
                    "cph2023_rep_tab1_col5_sunab_post",
                    "policy_did_overall_log_wage",
                    raw["tab1_col5_sa_post"],
                    female_minus_male_sign=False,
                    source_type="replicated_original",
                    table_ref="Table I, Col (5) Sun & Abraham (2020) IW Post-ROWTT Mean Effect (t >= 0)",
                    notes="Exact fixest replication of Table I Col (5) Sun-Abraham interaction-weighted dynamic DiD.",
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    controls_occupation=True,
                    controls_industry=True,
                    controls_children_marital=True,
                )
            ]
            if abs(float(raw.get("tab1_col5_sa_post", {}).get("est", 0.0))) > 1e-8
            else []
        ),
        _rec(
            "cph2023_rep_fig5_low_union_post",
            "policy_did_overall_log_wage",
            raw["fig5_low_union_post"],
            female_minus_male_sign=False,
            source_type="replicated_original",
            table_ref="Figure 5, Below-Median Unionization Occupations Post-ROWTT Mean Effect (t >= 0)",
            upstream_rel="Replication Files/figures/figure_5.do",
            notes="Post-ROWTT log wage effect in occupations below CPS median union coverage (7.43%).",
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            controls_union=True,
            controls_children_marital=True,
        ),
        _rec(
            "cph2023_rep_fig5_high_union_post",
            "policy_did_overall_log_wage",
            raw["fig5_high_union_post"],
            female_minus_male_sign=False,
            source_type="replicated_original",
            table_ref="Figure 5, Above-Median Unionization Occupations Post-ROWTT Mean Effect (t >= 0)",
            upstream_rel="Replication Files/figures/figure_5.do",
            notes="Post-ROWTT log wage effect in occupations at or above CPS median union coverage (7.43%).",
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            controls_union=True,
            controls_children_marital=True,
        ),
        # --- Section 2: Gender-Gap ROWTT DiD (Tier 4 Original vs Tier 1 & Tier 2 Stripped) ---
        _rec(
            "cph2023_rep_figd5a_gender_did_tier4_post",
            "transparency_did_log_gap_change",
            raw["did_gender_t4_orig_gap_post"],
            female_minus_male_sign=True,
            source_type="replicated_original",
            table_ref="Supplement Figure D.5A (figure_A5a_gender.do), Female-Minus-Male Post-ROWTT Mean Effect (t >= 0)",
            upstream_rel="Replication Files/figures/figure_A5a_gender.do",
            notes=(
                "Authors' Tier 4 occupation/industry-conditioned gender-interacted ROWTT DiD: women's post-ROWTT "
                f"mean log wage change ({raw['did_gender_t4_orig_female_post']['est']:.4f}) minus men's "
                f"({raw['did_gender_t4_orig_male_post']['est']:.4f})."
            ),
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            controls_children_marital=True,
        ),
        _rec(
            "cph2023_rep_figd5a_gender_did_tier4_t3",
            "transparency_did_log_gap_change",
            raw["did_gender_t4_orig_gap_t3"],
            female_minus_male_sign=True,
            source_type="replicated_original",
            table_ref="Supplement Section D.6 / Figure D.5A, Year t = +3 Female-Minus-Male ROWTT Gap Change",
            upstream_rel="Replication Files/figures/figure_A5a_gender.do",
            notes="Replicates Supplement p. 9 year-3 gender wage gap narrowing following ROWTT enactment.",
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            controls_children_marital=True,
        ),
        _rec(
            "cph2023_harm_gender_did_tier4_ddd_post",
            "transparency_did_log_gap_change",
            raw["did_gender_t4_ddd_gap_post"],
            female_minus_male_sign=True,
            source_type="replicated_harmonized",
            table_ref="Supplement Figure D.5A Harmonized Triple-Diff (Tier 4 + State x Sex & Year x Sex FE, Post Mean)",
            upstream_rel="Replication Files/figures/figure_A5a_gender.do",
            notes="Tier 4 occupation/industry-conditioned ROWTT gender-gap triple-difference adding state-by-sex and year-by-sex FEs.",
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            controls_children_marital=True,
        ),
        _rec(
            "cph2023_harm_gender_did_tier2_ddd_post",
            "transparency_did_log_gap_change",
            raw["did_gender_t2_ddd_gap_post"],
            female_minus_male_sign=True,
            source_type="replicated_harmonized",
            table_ref="Collider-Stripped Counterfactual DiD (Tier 2: State x Sex + Year x Sex + Age^2 + Education + Race, Post Mean)",
            upstream_rel="Replication Files/figures/figure_A5a_gender.do",
            notes=(
                "Collider-stripped Tier 2 ROWTT gender-gap triple-difference on exact FT private-sector sample "
                "(stripping 3-digit SOC occupation, 4-digit NAICS industry, marital status, and unionization)."
            ),
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
        ),
        _rec(
            "cph2023_harm_gender_did_tier2_ddd_att",
            "transparency_did_log_gap_change",
            raw["did_gender_t2_ddd_gap_att"],
            female_minus_male_sign=True,
            source_type="replicated_harmonized",
            table_ref="Collider-Stripped Counterfactual DiD (Tier 2: State x Sex + Year x Sex + Age^2 + Education + Race, Post - Pre ATT)",
            upstream_rel="Replication Files/figures/figure_A5a_gender.do",
            notes="Collider-stripped Tier 2 post-minus-pre ROWTT gender-gap ATT on exact FT private-sector sample.",
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
        ),
        _rec(
            "cph2023_harm_gender_did_tier1_ddd_post",
            "transparency_did_log_gap_change",
            raw["did_gender_t1_ddd_gap_post"],
            female_minus_male_sign=True,
            source_type="replicated_harmonized",
            table_ref="Collider-Stripped Counterfactual DiD (Tier 1: State x Sex + Year x Sex FE Only, Post Mean)",
            upstream_rel="Replication Files/figures/figure_A5a_gender.do",
            notes="Pure state-by-sex and year-by-sex triple-difference ROWTT gender-gap effect without demographic or job controls (within FT private sample).",
            controls_hours=True,
        ),
        # --- Section 3: Cross-Sectional Baseline Gender Log Wage Gap Ladder ---
        # (a) Exact Table I Full-Time Private-Sector Sample (N = 2,306,860; controls_hours=True via FT sample restriction)
        _rec(
            "cph2023_harm_ft_gap_raw_state_year",
            "log_wage_gap",
            raw["gap_ft_tier1_no_demog"],
            female_minus_male_sign=True,
            source_type="replicated_harmonized",
            table_ref="Table I FT Private-Sector Sample: Baseline Gender Log Wage Gap (State + Year FE)",
            notes="Baseline female-minus-male log annual wage gap on exact Table I full-time private-sector sample absorbing state and year FEs.",
            controls_hours=True,
        ),
        _rec(
            "cph2023_harm_ft_gap_demog_educ",
            "log_wage_gap",
            raw["gap_ft_tier2_demog"],
            female_minus_male_sign=True,
            source_type="replicated_harmonized",
            table_ref="Table I FT Private-Sector Sample: Education/Age-Adjusted Gender Log Wage Gap (Collider-Stripped)",
            notes="Adding detailed education (educd), quadratic age, and race FEs while stripping occupation, industry, marital, and union controls on exact Table I FT sample.",
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
        ),
        _rec(
            "cph2023_harm_ft_gap_tier4_occ_ind_union",
            "log_wage_gap",
            raw["gap_ft_tier4_occ_ind_union"],
            female_minus_male_sign=True,
            source_type="replicated_harmonized",
            table_ref="Table I FT Private-Sector Sample: Tier 4 Occupation/Industry/Union-Conditioned Gender Log Wage Gap",
            notes="Adding 3-digit SOC-by-year, 4-digit NAICS-by-year, CPS occupation unionization rate, and race-by-marital-status controls on Table I FT sample.",
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            controls_union=True,
            controls_children_marital=True,
        ),
        # (b) All Prime-Age Private-Sector Wage Earners (N = 2,974,190; exact nested Tiers 1 -> 2 -> 3 -> 4)
        _rec(
            "cph2023_harm_allpriv_gap_tier1",
            "log_wage_gap",
            raw["gap_allpriv_tier1"],
            female_minus_male_sign=True,
            source_type="replicated_harmonized",
            table_ref="ACS 13-State Prime-Age Private-Sector Wage Earners: Tier 1 Raw Gender Log Wage Gap",
            notes="Unconditional Tier 1 female-minus-male log annual wage gap (state + year FEs only) across all prime-age private-sector wage earners.",
        ),
        _rec(
            "cph2023_harm_allpriv_gap_tier2",
            "log_wage_gap",
            raw["gap_allpriv_tier2"],
            female_minus_male_sign=True,
            source_type="replicated_harmonized",
            table_ref="ACS 13-State Prime-Age Private-Sector Wage Earners: Tier 2 Pre-Market Human Capital Gender Log Wage Gap",
            notes="Tier 2 human-capital benchmark (detailed education, quadratic age, race, state + year FEs) on identical N=2,974,190 private-sector sample.",
            controls_education=True,
            controls_potential_exp=True,
        ),
        _rec(
            "cph2023_harm_allpriv_gap_tier3",
            "log_wage_gap",
            raw["gap_allpriv_tier3"],
            female_minus_male_sign=True,
            source_type="replicated_harmonized",
            table_ref="ACS 13-State Prime-Age Private-Sector Wage Earners: Tier 3 Hours/Weeks-Conditioned Gender Log Wage Gap",
            notes="Tier 3 hours-and-weeks mediator specification adding usual weekly hours and weeks-worked bins without occupation or industry colliders.",
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
        ),
        _rec(
            "cph2023_harm_allpriv_gap_tier4",
            "log_wage_gap",
            raw["gap_allpriv_tier4"],
            female_minus_male_sign=True,
            source_type="replicated_harmonized",
            table_ref="ACS 13-State Prime-Age Private-Sector Wage Earners: Tier 4 Full Occupation/Industry/Union Gender Log Wage Gap",
            notes="Tier 4 job-cell specification adding 3-digit SOC-by-year, 4-digit NAICS-by-year, CPS occupation union share, and marital status.",
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            controls_union=True,
            controls_children_marital=True,
        ),
    ]

    estimates_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in records], indent=2),
        encoding="utf-8",
    )
    print(f"[CPH 2023] Validated and wrote {len(records)} EstimateRecord rows to {estimates_path}")
    return records, raw


if __name__ == "__main__":
    run_cph_replication()
