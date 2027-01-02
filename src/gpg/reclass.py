"""Deterministic reclassification rules applied every time the master estimate catalogue is built.

The rules fix study filing and estimand-family mislabels that would otherwise contaminate the
meta-analysis pools (Stage 0 review, Gate 0). They run inside `build_master_estimates`, so a
harness re-run cannot silently restore an old label. The audit trail is written to
`catalog/estimate_reclassification_rules.json`.
"""

from __future__ import annotations

import re
from typing import Any

from gpg.schema import EstimateRecord

BENCHMARK_PREFIX = "phase_b_benchmark_"

BENCHMARK_CITATIONS = {
    "phase_b_benchmark_cps_morg": (
        "Project benchmark (this archive): harmonized U.S. CPS MORG specification grids "
        "(data/raw/cps_morg); not a literature estimate"
    ),
    "phase_b_benchmark_statcan_lfs": (
        "Project benchmark (this archive): harmonized Statistics Canada LFS specification grids "
        "(data/raw/statscan_lfs_pumf); not a literature estimate"
    ),
    "phase_b_benchmark_uk_gpg_panel": (
        "Project benchmark (this archive): UK Gender Pay Gap Reporting Service employer panel "
        "(data/raw/uk_gpg_reporting_service); not a literature estimate"
    ),
}

# (rule id, predicate on the record, updates, reason)
_REASON_TREATMENT = (
    "Treatment effect on a daughter-minus-son log income gap; not a level gender wage gap."
)
_REASON_FEE = "Log hourly billing fee among lawyers; a price gap, not an employee wage gap."
_REASON_ENTRY = (
    "Female main effect from a model with female-by-age-group interactions: the gap at the "
    "reference (entry-age) group, reported with the full-sample N. Not an age-averaged gap."
)
_REASON_REF = (
    "Reference-group coefficient (for example, the female main effect at zero of an interacted "
    "covariate or a dependents-only subgroup); not an average gender gap."
)
_REASON_POSTBIRTH = "Cumulative 24-month post-birth earnings gap among new parents; not a level wage gap."
_REASON_QUANTILE = "Quantile or median regression coefficient filed in the mean wage-gap family."
_REASON_WTP = "Mothers-versus-other-women contrast, not a female-minus-male difference."
_REASON_CPS = (
    "Project CPS MORG specification grid filed under a literature study that does not use it."
)
_REASON_LFS = (
    "Project Statistics Canada LFS (2015-2017) specification grid filed under a literature study "
    "whose paper covers other years."
)
_REASON_FT = (
    "A full-time sample restriction is not a control for hours; flag set to False for "
    "consistency with the Blau-Kahn and Goldin harnesses."
)
_REASON_RAW_FT = (
    "Raw or unconditional specification whose hours flag came from a full-time sample "
    "restriction; a sample filter is not a control for hours."
)
_REASON_FT_STUDY = (
    "The harness or pay concept sets the hours flag for a full-time or FTE sample; the "
    "regressions contain no hours control (checked in the Machado and Baltagi-Ghosh harnesses)."
)
_RAW_ID = re.compile(r"(^|_)(raw|t1|tier1)(_|$)")
_RAW_NOTE = re.compile(r"^\s*(tier 1\b|raw\b|unconditional\b|observed\b)", re.IGNORECASE)
_HOURS_CONTROL_NOTE = re.compile(
    r"hours control|controlling for|log hours|usual hours|adding hours|hours and weeks|with hours",
    re.IGNORECASE,
)

# Minimum number of rows each rule must match when the full catalogue is built; a silent
# zero-match (for example after a harness wording change) raises instead of passing.
EXPECTED_MIN_MATCHES = {
    "benchmark_prefix": 143,
    "cps_ladder_parked": 120,
    "cortes_pan_cps_grid_parked": 20,
    "lfs_grid_parked": 44,
    "aneja_treatment": 2,
    "goldin_fee": 2,
    "goldin_fig1_reference": 36,
    "psid_quantile": 4,
    "bkbc_median": 1,
    "bolotnyy_reference": 2,
    "other_reference_group": 2,
    "halvarsson_reference": 1,
    "gz_postbirth": 2,
    "mp_mothers_contrast": 3,
    "cullen_ft_not_hours_control": 2,
    "raw_spec_not_hours_control": 50,
    "ft_sample_not_hours_control_study": 50,
    "ft_sample_not_hours_control_single": 3,
}


def check_rule_counts(log: list[dict[str, Any]]) -> None:
    counts: dict[str, int] = {}
    for entry in log:
        counts[entry["rule"]] = counts.get(entry["rule"], 0) + 1
    short = {r: (counts.get(r, 0), n) for r, n in EXPECTED_MIN_MATCHES.items() if counts.get(r, 0) < n}
    if short:
        raise RuntimeError(f"Reclassification rules matched fewer rows than expected: {short}")


def _match(rec: EstimateRecord) -> list[tuple[str, dict[str, Any], str]]:
    eid = rec.estimate_id
    out: list[tuple[str, dict[str, Any], str]] = []

    for prefix, sid in (
        ("w4d_cps_", "phase_b_benchmark_cps_morg"),
        ("w4d_lfs_", "phase_b_benchmark_statcan_lfs"),
        ("w4d_uk_", "phase_b_benchmark_uk_gpg_panel"),
    ):
        if eid.startswith(prefix):
            out.append(
                (
                    "benchmark_prefix",
                    {"study_id": sid, "study_citation": BENCHMARK_CITATIONS[sid]},
                    "Project benchmark rows must not be filed under a literature study.",
                )
            )

    tref = rec.table_ref or ""
    if "w2a_us_cps_ladder" in tref and rec.study_id == "blau_kahn_2017":
        sid = "phase_b_benchmark_cps_morg"
        out.append(("cps_ladder_parked", {"study_id": sid, "study_citation": BENCHMARK_CITATIONS[sid]}, _REASON_CPS))
    if (
        "w3c_cortes_pan_2019_cps" in tref
        and rec.study_id == "cortes_pan_2019_jole"
        and rec.source_type != "published"
    ):
        sid = "phase_b_benchmark_cps_morg"
        out.append(
            ("cortes_pan_cps_grid_parked", {"study_id": sid, "study_citation": BENCHMARK_CITATIONS[sid]}, _REASON_CPS)
        )
    if "fortin_2019_cje/harness" in tref and rec.study_id in {"schirle_2015_cpp", "baker_drolet_2010_cpp"}:
        sid = "phase_b_benchmark_statcan_lfs"
        out.append(("lfs_grid_parked", {"study_id": sid, "study_citation": BENCHMARK_CITATIONS[sid]}, _REASON_LFS))

    if eid in {"afx2026_rep_tab6_col5_logincome_wwi_div_orig", "afx2026_harm_tab6_logincome_wwi_div_tier1"}:
        out.append(("aneja_treatment", {"estimand_family": "intergenerational_log_wage_gap_effect"}, _REASON_TREATMENT))
    if eid.startswith("goldin_2014_law_yr15_hrlyfee_"):
        out.append(
            (
                "goldin_fee",
                {"estimand_family": "billing_fee_gap", "pay_concept": "hourly_log_billing_fee"},
                _REASON_FEE,
            )
        )
    if eid.startswith("goldin_2014_fig1_") and rec.estimand_family == "log_wage_gap":
        out.append(("goldin_fig1_reference", {"estimand_family": "entry_age_reference_log_wage_gap"}, _REASON_ENTRY))

    m_q = re.match(r"^bk2017_psid\d+_p(10|50|90)_", eid)
    if m_q and rec.estimand_family == "log_wage_gap":
        out.append(("psid_quantile", {"estimand_family": f"quantile_log_wage_gap_p{m_q.group(1)}"}, _REASON_QUANTILE))
    if eid == "bkbc2024_s1_2015_heckman_median_corr" and rec.estimand_family == "log_wage_gap":
        out.append(("bkbc_median", {"estimand_family": "quantile_log_wage_gap_p50"}, _REASON_QUANTILE))

    if eid in {"be2022_taba1_col3_log_wkly_dependents", "be2022_taba1_col4_log_wkly_family"}:
        out.append(("bolotnyy_reference", {"estimand_family": "reference_group_log_wage_gap"}, _REASON_REF))
    if eid in {
        "combet_oesch_2019_che_tree_m4_full_anticipation",
        "papenfuss_schmidt_2026_r_lme_model5_male_chair",
    }:
        out.append(("other_reference_group", {"estimand_family": "reference_group_log_wage_gap"}, _REASON_REF))
    if eid == "halvarsson_2026_sweden_t4_firmyr_fe":
        out.append(("halvarsson_reference", {"estimand_family": "reference_group_log_wage_gap"}, _REASON_REF))
    if eid.startswith("gonzalez_zoabi_2026_mcvl_parents_log_earn24m_gap"):
        out.append(("gz_postbirth", {"estimand_family": "postbirth_24m_log_earnings_gap"}, _REASON_POSTBIRTH))
    if re.match(r"^mp2017_rep_uas_wtp_.*_mothers_u4_diff$", eid):
        out.append(("mp_mothers_contrast", {"estimand_family": "wtp_flexibility_mothers_contrast_pct"}, _REASON_WTP))

    if eid in {"cph2023_harm_ft_gap_raw_state_year", "cph2023_harm_ft_gap_demog_educ"}:
        out.append(("cullen_ft_not_hours_control", {"controls_hours": False}, _REASON_FT))
    if (
        rec.estimand_family in {"log_wage_gap", "within_occupation_log_wage_gap"}
        and rec.controls_hours
        and not any(
            (
                rec.controls_actual_exp,
                rec.controls_tenure,
                rec.controls_occupation,
                rec.controls_industry,
                rec.controls_union,
                rec.controls_firm_fe,
                rec.controls_education,
                rec.controls_potential_exp,
                rec.controls_children_marital,
                rec.controls_selection,
            )
        )
        and (_RAW_ID.search(eid) or _RAW_NOTE.search(rec.notes or ""))
        and not _HOURS_CONTROL_NOTE.search(rec.notes or "")
    ):
        out.append(("raw_spec_not_hours_control", {"controls_hours": False}, _REASON_RAW_FT))
    if eid in {
        "bkbc2024_s1_2015_potexp_unexp",
        "combet_oesch_2019_che_tree_first_year_oaxaca_total",
        "manning_swaffield_2008_bcs30_alwaysft_nokids_raw",
    } and rec.controls_hours:
        out.append(("ft_sample_not_hours_control_single", {"controls_hours": False}, _REASON_FT_STUDY))
    if (
        rec.study_id in {"machado_2017", "baltagi_ghosh_2017", "albrecht_bjorklund_vroman_2003_jole"}
        and rec.estimand_family in {"log_wage_gap", "within_occupation_log_wage_gap"}
        and rec.controls_hours
    ):
        out.append(("ft_sample_not_hours_control_study", {"controls_hours": False}, _REASON_FT_STUDY))
    return out


def apply_reclassifications(records: list[EstimateRecord]) -> tuple[list[EstimateRecord], list[dict[str, Any]]]:
    """Return (updated records, audit log of every rule match)."""
    updated: list[EstimateRecord] = []
    log: list[dict[str, Any]] = []
    for rec in records:
        matches = _match(rec)
        if not matches:
            updated.append(rec)
            continue
        changes: dict[str, Any] = {}
        for rule_id, upd, reason in matches:
            changes.update(upd)
            log.append(
                {
                    "estimate_id": rec.estimate_id,
                    "rule": rule_id,
                    "set": upd,
                    "reason": reason,
                }
            )
        new_rec = rec.model_copy(update=changes)
        prov = new_rec.provenance
        if isinstance(prov, dict) and "study_id" in changes and "paper_id" in prov:
            prov = dict(prov)
            prov["paper_id"] = changes["study_id"]
            new_rec = new_rec.model_copy(update={"provenance": prov})
        updated.append(new_rec)
    return updated, log
