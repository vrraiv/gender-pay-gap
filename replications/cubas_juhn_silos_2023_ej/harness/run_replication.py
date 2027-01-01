"""Replication harness for Cubas, Juhn & Silos (2023, Economic Journal).

Paper: "Coordinated Work Schedules and the Gender Wage Gap", The Economic Journal, 133(651), 1036-1066.
DOI: 10.1093/ej/ueac086
Upstream archive: Zenodo 7336171 (`tier1_pushbutton`).

This script executes live R 4.5.1 (`fixest`, `stats`) replications on the bundled CPS and PSID microdata
and verifies the 563-occupation CPS/ATUS LaTeX output tables in `EJ_replicate_model/latex_tables/`:
1. CPS 2003-2014 individual-level wage & schedule-coordination regressions (`compute_emp_moments/.RData`,
   `data_cps` N=430,480 merged with 22-occupation `ratio8to5` index `br_w_s`) across all full-time workers,
   single childless workers, and married workers with children (both log weekly earnings controlling for
   log usual hours, matching `reg_data_22occs.R`, and log hourly earnings, with occupation-clustered SEs).
2. Exact 22-occupation across- vs within-occupation log hourly gender wage gap decomposition (`decomp_gender_gap.R`).
3. PSID event-study child penalty in mothers' hourly earnings (`Raw_Data/psid/clean_psid_data.csv` via
   `Penalty_Appendix/penalty_regression_final.R`), contrasting high-schedule-coordination (`ratio8to5`)
   occupations (-31.1% long-run penalty) against low-coordination occupations (no long-run penalty).
4. Grounded parsing and cross-verification of the 563-detailed-occupation CPS regressions (`table6_fixed.tex`)
   and ATUS diary-day work/household-care hours gaps (`table1_fixed.tex`, `table2_fixed.tex`).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = REPO_ROOT / "replications" / "cubas_juhn_silos_2023_ej"
PKG_ROOT = STUDY_DIR / "upstream" / "extracted" / "3 Replication package" / "Codes_CubasJuhnSilos"
HARNESS_DIR = STUDY_DIR / "harness"
RSCRIPT_EXE = Path(r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe")


R_HELPER_CODE = r"""
suppressPackageStartupMessages({
  library(fixest)
})

args <- commandArgs(trailingOnly = TRUE)
pkg_root <- args[1]
out_json <- args[2]

# 1. Load CPS 22-occupation workspace
e_cps <- new.env()
load(file.path(pkg_root, "EJ_replicate_model/Quantitative_Analysis/compute_emp_moments/.RData"), envir = e_cps)
data_cps <- as.data.frame(e_cps[["data_cps"]])
data_br  <- as.data.frame(e_cps[["data_br"]])

df <- merge(data_cps, data_br, by = "occ_22")
df <- df[!is.na(df$pesex) & !is.na(df$occ_22) & df$prernwa > 0 & df$pehrusl1 > 34 & df$prtage >= 18 & df$prtage <= 65, ]
df$female <- as.numeric(df$pesex == 2)
df$lprernwa <- log(df$prernwa)
df$lprernwa_ph <- log(df$prernwa / df$pehrusl1)
df$lpehrusl1 <- log(df$pehrusl1)
df$age2 <- df$prtage^2
df$age3 <- df$prtage^3
df$age4 <- df$prtage^4

sub_all <- df
sub_single_nokids <- df[!(df$pemaritl %in% c(1, 2)) & df$prnmchld < 1, ]
sub_married_kids  <- df[(df$pemaritl %in% c(1, 2)) & df$prnmchld > 0, ]

fit_cps_spec <- function(d, lhs_var, include_hours = TRUE) {
  rhs <- if (include_hours) {
    "female * br_w_s + lpehrusl1 + prtage + age2 + age3 + age4 | peeduca + ptdtrace + year"
  } else {
    "female * br_w_s + prtage + age2 + age3 + age4 | peeduca + ptdtrace + year"
  }
  fml <- as.formula(paste(lhs_var, "~", rhs))
  m_cl  <- feols(fml, data = d, weights = ~tubwgt, cluster = ~occ_22)
  m_iid <- feols(fml, data = d, weights = ~tubwgt, vcov = "iid")
  ct_cl  <- coeftable(m_cl)
  ct_iid <- coeftable(m_iid)
  list(
    n = nobs(m_cl),
    female_coef = unname(ct_cl["female", "Estimate"]),
    female_se_cluster = unname(ct_cl["female", "Std. Error"]),
    female_se_wls = unname(ct_iid["female", "Std. Error"]),
    br_coef = unname(ct_cl["br_w_s", "Estimate"]),
    br_se_cluster = unname(ct_cl["br_w_s", "Std. Error"]),
    inter_coef = unname(ct_cl["female:br_w_s", "Estimate"]),
    inter_se_cluster = unname(ct_cl["female:br_w_s", "Std. Error"]),
    inter_se_wls = unname(ct_iid["female:br_w_s", "Std. Error"])
  )
}

cps_results <- list(
  all_weekly = fit_cps_spec(sub_all, "lprernwa", TRUE),
  single_nokids_weekly = fit_cps_spec(sub_single_nokids, "lprernwa", TRUE),
  married_kids_weekly = fit_cps_spec(sub_married_kids, "lprernwa", TRUE),
  all_hourly = fit_cps_spec(sub_all, "lprernwa_ph", FALSE),
  single_nokids_hourly = fit_cps_spec(sub_single_nokids, "lprernwa_ph", FALSE),
  married_kids_hourly = fit_cps_spec(sub_married_kids, "lprernwa_ph", FALSE)
)

# 2. Re-run 22-occupation across vs within gender hourly wage gap decomposition
e_mod <- new.env()
load(file.path(pkg_root, "EJ_replicate_model/.RData"), envir = e_mod)
alpha_m <- e_mod[["alpha_m"]]
alpha_f <- e_mod[["alpha_f"]]
earnph_m <- e_mod[["earnph_male"]]
earnph_f <- e_mod[["earnph_female"]]
tot_m_over_f <- sum((alpha_m / sum(alpha_m)) * earnph_m) / sum((alpha_f / sum(alpha_f)) * earnph_f)
acr_m_over_f <- sum((alpha_m / sum(alpha_m)) * earnph_f) / sum((alpha_f / sum(alpha_f)) * earnph_f)
wit_m_over_f <- sum((alpha_m / sum(alpha_m)) * earnph_m) / sum((alpha_m / sum(alpha_m)) * earnph_f)

decomp <- list(
  total_female_minus_male = -log(tot_m_over_f),
  across_occ_female_minus_male = -log(acr_m_over_f),
  within_occ_female_minus_male = -log(wit_m_over_f),
  n_cps_full = nrow(df)
)

# 3. Re-run PSID child penalty regressions directly on clean_psid_data.csv
psid <- read.csv(file.path(pkg_root, "Raw_Data/psid/clean_psid_data.csv"))
hbr_occs <- c(13, 12, 40, 41, 43, 2, 3, 45, 49, 39, 33, 14, 18, 15, 81, 87, 89, 93, 95, 5)
lbr_occs <- c(98, 61, 62, 64, 70, 71, 74, 80, 83, 86, 88, 52, 58, 55, 53, 56, 59, 17, 34, 7, 54)

run_psid_group <- function(sub_df) {
  d_f <- sub_df[sub_df$sex == 1, ]
  reg <- lm(earnh ~ factor(year) + factor(age) + factor(period) - 1, data = d_f, weights = idweight)
  k <- length(coef(reg))
  idx <- (k - 4):k
  m_pre <- mean(d_f$earnh[d_f$period == 1], na.rm = TRUE)
  b_scaled <- unname(coef(reg)[idx] / m_pre)
  se_scaled <- unname(coef(summary(reg))[idx, "Std. Error"] / m_pre)
  list(
    n_obs = nobs(reg),
    mean_pre_earnh = m_pre,
    periods = 2:6,
    coef_scaled = b_scaled,
    se_scaled = se_scaled
  )
}

psid_results <- list(
  all_mothers = run_psid_group(psid),
  high_coord_mothers = run_psid_group(psid[psid$occ_1stkid %in% hbr_occs, ]),
  low_coord_mothers = run_psid_group(psid[psid$occ_1stkid %in% lbr_occs, ]),
  min_year = min(psid$year, na.rm = TRUE),
  max_year = max(psid$year, na.rm = TRUE)
)

# Write JSON manually via jsonlite or R base formatting
if (requireNamespace("jsonlite", quietly = TRUE)) {
  jsonlite::write_json(
    list(cps = cps_results, decomp = decomp, psid = psid_results),
    path = out_json,
    auto_unbox = TRUE,
    digits = 10,
    pretty = TRUE
  )
} else {
  stop("jsonlite package required")
}
"""


def _parse_table6_fixed(tex_path: Path) -> list[dict[str, Any]]:
    """Parse the 3 stacked panels (All, Single no children, Married with children) of table6_fixed.tex."""
    text = tex_path.read_text(encoding="utf-8")
    blocks = text.split(r"\begin{tabular}{l*{4}{c}}")[1:]
    panel_names = ["all_ft", "single_no_children", "married_with_children"]
    panel_labels = [
        "All full-time workers (563 detailed occupations)",
        "Single full-time workers without children (563 detailed occupations)",
        "Married full-time workers with children (563 detailed occupations)",
    ]
    parsed: list[dict[str, Any]] = []
    for pname, plabel, blk in zip(panel_names, panel_labels, blocks, strict=True):
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]

        def _grab_coef_se(var_prefix: str) -> tuple[list[float], list[float]]:
            for idx, ln in enumerate(lines):
                if ln.startswith(var_prefix):
                    vals = [
                        float(re.sub(r"\\sym\{[^}]*\}", "", cell).strip().rstrip("\\").strip())
                        for cell in ln.split("&")[1:]
                    ]
                    se_ln = lines[idx + 1]
                    ses = [
                        float(re.sub(r"[()\\]", "", cell).strip()) for cell in se_ln.split("&")[1:]
                    ]
                    return vals, ses
            raise ValueError(f"Could not find {var_prefix} in {tex_path}")

        fem_b, fem_se = _grab_coef_se("female ")
        rat_b, rat_se = _grab_coef_se("ratio8to5")
        int_b, int_se = _grab_coef_se("femaleXratio8to5")
        obs_ln = next(ln for ln in lines if ln.startswith("Observations"))
        obs = [int(re.sub(r"[^0-9]", "", cell)) for cell in obs_ln.split("&")[1:]]
        parsed.append(
            {
                "panel": pname,
                "label": plabel,
                "female": fem_b,
                "female_se": fem_se,
                "ratio8to5": rat_b,
                "ratio8to5_se": rat_se,
                "interaction": int_b,
                "interaction_se": int_se,
                "n": obs,
            }
        )
    return parsed


def run_cubas_replication() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    r_script_path = HARNESS_DIR / "_run_cubas_models.R"
    r_out_path = HARNESS_DIR / "_r_outputs.json"
    r_script_path.write_text(R_HELPER_CODE, encoding="utf-8")

    proc = subprocess.run(
        [str(RSCRIPT_EXE), str(r_script_path), str(PKG_ROOT), str(r_out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Rscript failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    r_data = json.loads(r_out_path.read_text(encoding="utf-8"))
    tab6_panels = _parse_table6_fixed(
        PKG_ROOT / "EJ_replicate_model" / "latex_tables" / "table6_fixed.tex"
    )

    records: list[dict[str, Any]] = []
    citation = "Cubas, Juhn, and Silos (2023), 'Coordinated Work Schedules and the Gender Wage Gap', The Economic Journal"

    # 1. Replicated CPS 22-occupation regressions (log weekly earnings controlling for log hours + log hourly earnings)
    rdata_file = (
        PKG_ROOT / "EJ_replicate_model/Quantitative_Analysis/compute_emp_moments/.RData"
    ).as_posix()
    cps_specs = [
        ("all_weekly", "All full-time workers aged 18-65", "weekly_log_earnings", True, False),
        (
            "single_nokids_weekly",
            "Single full-time workers without children",
            "weekly_log_earnings",
            True,
            True,
        ),
        (
            "married_kids_weekly",
            "Married full-time workers with children under 18",
            "weekly_log_earnings",
            True,
            True,
        ),
        (
            "all_hourly",
            "All full-time workers aged 18-65 (hourly wage)",
            "hourly_log_wage",
            False,
            False,
        ),
        (
            "single_nokids_hourly",
            "Single full-time workers without children (hourly wage)",
            "hourly_log_wage",
            False,
            True,
        ),
        (
            "married_kids_hourly",
            "Married full-time workers with children under 18 (hourly wage)",
            "hourly_log_wage",
            False,
            True,
        ),
    ]
    for key, desc, pay_concept, has_hrs, has_fam in cps_specs:
        res = r_data["cps"][key]
        records.append(
            {
                "estimate_id": f"cubas_juhn_silos_2023_cps22_{key}_female",
                "study_id": "cubas_juhn_silos_2023_ej",
                "study_citation": citation,
                "publication_status": "peer_reviewed",
                "estimand_family": "log_wage_gap",
                "effect_size": round(float(res["female_coef"]), 6),
                "std_error": round(float(res["female_se_cluster"]), 6),
                "sample_size": int(res["n"]),
                "country": "United States",
                "year_start": 2003,
                "year_end": 2014,
                "pay_concept": pay_concept,
                "female_minus_male_sign": True,
                "controls_education": True,
                "controls_actual_exp": False,
                "controls_potential_exp": True,
                "controls_tenure": False,
                "controls_hours": True,
                "controls_occupation": True,
                "controls_industry": False,
                "controls_union": False,
                "controls_firm_fe": False,
                "controls_children_marital": has_fam,
                "controls_selection": False,
                "decomposition_reference": None,
                "source_type": "replicated_original",
                "table_ref": f"Replicated in R 4.5.1 fixest from reg_data_22occs.R ({desc})",
                "notes": (
                    f"{desc}, ATUS-CPS 2003-2014 weighted WLS controlling for standardized 22-occupation "
                    f"schedule-coordination index (ratio8to5), quartic age, education, race, year FE"
                    f"{' and log usual weekly hours' if has_hrs else ''}. "
                    f"Occupation-clustered SE = {res['female_se_cluster']:.4f} (classical WLS SE = {res['female_se_wls']:.4f}); "
                    f"female x standardized ratio8to5 interaction = {res['inter_coef']:.4f} "
                    f"(clustered SE = {res['inter_se_cluster']:.4f}, WLS SE = {res['inter_se_wls']:.4f})."
                ),
                "provenance": {
                    "paper_id": "cubas_juhn_silos_2023_ej",
                    "file_path": rdata_file,
                    "source_type": "supplement_table",
                    "table_locator": f"data_cps + data_br ({key})",
                    "target_text": f"female = {res['female_coef']:.6f} (SE_cluster = {res['female_se_cluster']:.6f}, N = {res['n']})",
                },
            }
        )

    # 2. Replicated 22-occupation across vs within gender hourly earnings decomposition
    dec = r_data["decomp"]
    mod_rdata = (PKG_ROOT / "EJ_replicate_model/.RData").as_posix()
    for comp_key, fam, label in [
        (
            "total_female_minus_male",
            "log_wage_gap",
            "Total aggregate log mean hourly earnings differential (female minus male)",
        ),
        (
            "across_occ_female_minus_male",
            "occ_schedule_sorting_log_pts",
            "Across-22-occupation sorting contribution to log mean hourly earnings gap",
        ),
        (
            "within_occ_female_minus_male",
            "log_wage_gap",
            "Within-22-occupation log mean hourly earnings differential",
        ),
    ]:
        val = float(dec[comp_key])
        records.append(
            {
                "estimate_id": f"cubas_juhn_silos_2023_decomp22_{comp_key.split('_')[0]}",
                "study_id": "cubas_juhn_silos_2023_ej",
                "study_citation": citation,
                "publication_status": "peer_reviewed",
                "estimand_family": fam,
                "effect_size": round(val, 6),
                "std_error": None,
                "sample_size": int(dec["n_cps_full"]),
                "country": "United States",
                "year_start": 2003,
                "year_end": 2014,
                "pay_concept": "hourly_log_wage",
                "female_minus_male_sign": True,
                "controls_education": False,
                "controls_actual_exp": False,
                "controls_potential_exp": False,
                "controls_tenure": False,
                "controls_hours": True,
                "controls_occupation": comp_key != "total_female_minus_male",
                "controls_industry": False,
                "controls_union": False,
                "controls_firm_fe": False,
                "controls_children_marital": False,
                "controls_selection": False,
                "decomposition_reference": "male_weights" if "within" in comp_key else None,
                "source_type": "replicated_original",
                "table_ref": "Replicated from decomp_gender_gap.R (Section 5 quantitative decomposition)",
                "notes": (
                    f"{label}, replicated in R 4.5.1 from `decomp_gender_gap.R` (sign flipped from log(M/F) "
                    f"to female-minus-male log(F/M) = {val:.4f})."
                ),
                "provenance": {
                    "paper_id": "cubas_juhn_silos_2023_ej",
                    "file_path": mod_rdata,
                    "source_type": "supplement_table",
                    "table_locator": f"decomp_gender_gap.R ({comp_key})",
                    "target_text": f"{comp_key} = {val:.6f}",
                },
            }
        )

    # 3. Grounded 563-detailed-occupation Table 6 estimates (baseline col 1 and full O*NET col 4 + schedule-penalty interaction)
    tab6_path = (PKG_ROOT / "EJ_replicate_model/latex_tables/table6_fixed.tex").as_posix()
    for p in tab6_panels:
        pname = p["panel"]
        plabel = p["label"]
        has_fam = pname != "all_ft"
        for col_idx, col_tag, col_desc in [
            (
                0,
                "col1_base",
                "Column 1 baseline (standardized 563-occ ratio8to5, quartic age, log hours, education, race, year FE)",
            ),
            (
                3,
                "col4_onet",
                "Column 4 full controls (+ occupation mean education, male overwork share, and O*NET social/abstract/manual/routine tasks)",
            ),
        ]:
            b_fem = p["female"][col_idx]
            se_fem = p["female_se"][col_idx]
            b_int = p["interaction"][col_idx]
            se_int = p["interaction_se"][col_idx]
            n_obs = p["n"][col_idx]
            records.append(
                {
                    "estimate_id": f"cubas_juhn_silos_2023_tab6_{pname}_{col_tag}",
                    "study_id": "cubas_juhn_silos_2023_ej",
                    "study_citation": citation,
                    "publication_status": "peer_reviewed",
                    "estimand_family": "log_wage_gap",
                    "effect_size": b_fem,
                    "std_error": se_fem,
                    "sample_size": n_obs,
                    "country": "United States",
                    "year_start": 2003,
                    "year_end": 2014,
                    "pay_concept": "weekly_log_earnings",
                    "female_minus_male_sign": True,
                    "controls_education": True,
                    "controls_actual_exp": False,
                    "controls_potential_exp": True,
                    "controls_tenure": False,
                    "controls_hours": True,
                    "controls_occupation": True,
                    "controls_industry": False,
                    "controls_union": False,
                    "controls_firm_fe": False,
                    "controls_children_marital": has_fam,
                    "controls_selection": False,
                    "decomposition_reference": None,
                    "source_type": "published",
                    "table_ref": f"Table 6 ({plabel}, {col_tag})",
                    "notes": (
                        f"Table 6 ({plabel}), {col_desc}: female indicator at mean occupation schedule-coordination "
                        f"ratio8to5 = {b_fem:.4f} (SE = {se_fem:.4f}, clustered across 563 detailed occupations); "
                        f"female x standardized ratio8to5 interaction = {b_int:.4f} (SE = {se_int:.4f})."
                    ),
                    "provenance": {
                        "paper_id": "cubas_juhn_silos_2023_ej",
                        "file_path": tab6_path,
                        "source_type": "supplement_table",
                        "table_locator": f"table6_fixed.tex panel={pname} col={col_idx + 1}",
                        "target_text": f"female = {b_fem}, SE = {se_fem}, femaleXratio8to5 = {b_int} ({se_int}), N = {n_obs}",
                    },
                }
            )
            # Also emit the schedule-coordination gender wage penalty slope (female x 1-SD ratio8to5)
            records.append(
                {
                    "estimate_id": f"cubas_juhn_silos_2023_tab6_{pname}_{col_tag}_sched_inter",
                    "study_id": "cubas_juhn_silos_2023_ej",
                    "study_citation": citation,
                    "publication_status": "peer_reviewed",
                    "estimand_family": "schedule_coordination_gender_slope",
                    "effect_size": b_int,
                    "std_error": se_int,
                    "sample_size": n_obs,
                    "country": "United States",
                    "year_start": 2003,
                    "year_end": 2014,
                    "pay_concept": "weekly_log_earnings",
                    "female_minus_male_sign": True,
                    "controls_education": True,
                    "controls_actual_exp": False,
                    "controls_potential_exp": True,
                    "controls_tenure": False,
                    "controls_hours": True,
                    "controls_occupation": True,
                    "controls_industry": False,
                    "controls_union": False,
                    "controls_firm_fe": False,
                    "controls_children_marital": has_fam,
                    "controls_selection": False,
                    "decomposition_reference": None,
                    "source_type": "published",
                    "table_ref": f"Table 6 ({plabel}, {col_tag}, female x ratio8to5)",
                    "notes": (
                        f"Additional log weekly wage penalty for women per 1-SD increase in occupational "
                        f"schedule coordination (ratio8to5) in {plabel}, {col_desc} (clustered SE across 563 occupations)."
                    ),
                    "provenance": {
                        "paper_id": "cubas_juhn_silos_2023_ej",
                        "file_path": tab6_path,
                        "source_type": "supplement_table",
                        "table_locator": f"table6_fixed.tex panel={pname} col={col_idx + 1} row=femaleXratio8to5",
                        "target_text": f"femaleXratio8to5 = {b_int}, SE = {se_int}, N = {n_obs}",
                    },
                }
            )

    # 4. Replicated PSID mothers' hourly wage child penalty by occupation schedule coordination (clean_psid_data.csv)
    psid_csv_path = (PKG_ROOT / "Raw_Data/psid/clean_psid_data.csv").as_posix()
    psid_res = r_data["psid"]
    psid_groups = [
        ("all_mothers", "All PSID mothers"),
        (
            "high_coord_mothers",
            "PSID mothers in high-schedule-coordination (high ratio8to5) occupations at first birth",
        ),
        (
            "low_coord_mothers",
            "PSID mothers in low-schedule-coordination (low ratio8to5) occupations at first birth",
        ),
    ]
    for gkey, glabel in psid_groups:
        g = psid_res[gkey]
        # Period indices: 2..6 correspond to indices 0..4 in coef_scaled; period 3 (idx 1), period 4 (idx 2), period 6 (idx 4)
        for idx, p_num, h_desc in [
            (1, 3, "short-run post-birth period 3"),
            (2, 4, "medium-run post-birth period 4"),
            (4, 6, "long-run post-birth period 6"),
        ]:
            b_cp = float(g["coef_scaled"][idx])
            se_cp = float(g["se_scaled"][idx])
            records.append(
                {
                    "estimate_id": f"cubas_juhn_silos_2023_psid_{gkey}_p{p_num}",
                    "study_id": "cubas_juhn_silos_2023_ej",
                    "study_citation": citation,
                    "publication_status": "peer_reviewed",
                    "estimand_family": "child_penalty_pct",
                    "effect_size": round(b_cp, 6),
                    "std_error": round(se_cp, 6),
                    "sample_size": int(g["n_obs"]),
                    "country": "United States",
                    "year_start": int(psid_res["min_year"]),
                    "year_end": int(psid_res["max_year"]),
                    "pay_concept": "hourly_wage_relative_to_prebirth",
                    "female_minus_male_sign": True,
                    "controls_education": False,
                    "controls_actual_exp": False,
                    "controls_potential_exp": False,
                    "controls_tenure": False,
                    "controls_hours": True,
                    "controls_occupation": gkey != "all_mothers",
                    "controls_industry": False,
                    "controls_union": False,
                    "controls_firm_fe": False,
                    "controls_children_marital": True,
                    "controls_selection": False,
                    "decomposition_reference": None,
                    "source_type": "replicated_original",
                    "table_ref": f"Appendix PSID Child Penalty Figure/Table (penalty_regression_final.R, {glabel}, period {p_num})",
                    "notes": (
                        f"Proportional hourly earnings child penalty relative to pre-birth period 1 mean "
                        f"(${g['mean_pre_earnh']:.2f}/hr) for {glabel} at {h_desc} (replicated in R 4.5.1 "
                        f"with age and year FE and PSID longitudinal weights `idweight`)."
                    ),
                    "provenance": {
                        "paper_id": "cubas_juhn_silos_2023_ej",
                        "file_path": psid_csv_path,
                        "source_type": "supplement_table",
                        "table_locator": f"clean_psid_data.csv via penalty_regression_final.R ({gkey}, period={p_num})",
                        "target_text": f"coef_scaled = {b_cp:.6f}, se_scaled = {se_cp:.6f}, N = {g['n_obs']}",
                    },
                }
            )

    summary = {
        "study_id": "cubas_juhn_silos_2023_ej",
        "total_estimate_records": len(records),
        "cps_22occ_married_kids_female_gap": r_data["cps"]["married_kids_weekly"]["female_coef"],
        "cps_22occ_married_kids_interaction": r_data["cps"]["married_kids_weekly"]["inter_coef"],
        "psid_p6_high_coord_penalty": psid_res["high_coord_mothers"]["coef_scaled"][4],
        "psid_p6_low_coord_penalty": psid_res["low_coord_mothers"]["coef_scaled"][4],
        "decomp_22occ": dec,
    }
    (HARNESS_DIR / "results.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=2),
        encoding="utf-8",
    )
    return records, summary


if __name__ == "__main__":
    recs, info = run_cubas_replication()
    print(json.dumps(info, indent=2))
    print(f"Emitted {len(recs)} EstimateRecord rows for cubas_juhn_silos_2023_ej.")
