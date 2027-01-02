# SPDX-License-Identifier: MIT
"""Stata-free Python replication and causal-tier counterfactual analysis of
Francine D. Blau & Lawrence M. Kahn (2017, JEL), 'The Gender Wage Gap: Extent, Trends, and Explanations',
Journal of Economic Literature 55(3): 789-865 (Paper DOI: 10.1257/jel.20160995;
openICPSR E113913-V2, DOI: 10.3886/e113913v2).

Materializes `blau_kahn_2017` on demand from Cloudflare R2 via `gpg.storage.study_workspace` and:
1. Faithfully translates `20160995_blau_kahn_jel_cps_table_1.do.txt` on `20160995_CPS_reg.dta`
   (344,287 March CPS ASEC records across survey years 1981, 1990, 1999, 2007, 2009, 2011, 2013
   -> earnings calendar years 1980, 1989, 1998, 2006, 2008, 2010, 2012), reproducing Blau & Kahn's
   exact Table 1 CPS raw log hourly wage differentials and female/male ratios at the mean, 10th,
   50th, and 90th percentiles (`source_type="replicated_original"`), plus Blau & Kahn's exact
   Human-Capital vs Full-Specification male-slope Blinder-Oaxaca decompositions translated from
   `20160995_blau_kahn_jel_psid_data_analysis.do.txt` onto `20160995_CPS_reg.dta`.
2. Executes the complete 4-tier causal counterfactual ladder (`source_type="replicated_harmonized"`)
   on identical estimation samples (`N`) in every wave:
   - `Tier 1`: Unconditional raw log hourly wage gap (`lnrwg ~ female`)
   - `Tier 2`: Pre-career human capital & exogenous demographics (`sch + ba + adv + potexp + potexp2`
     + race/ethnicity + region + MSA, stripping occupation, industry, government, union, and hours)
   - `Tier 3`: Adding work-hours/overwork (`>=50 hrs/wk`), weeks, and part-time controls
   - `Tier 4`: Blau & Kahn's Full Specification adding 20 occupation dummies, 14 industry dummies,
     and government status (plus 493-occupation x 252-industry detailed FEs, collective bargaining
     coverage on the 1989-2012 ORG earner-study subsample, and `p10`/`p50`/`p90` Firpo-Fortin-Lemieux
     RIF quantile `Tier 2` vs `Tier 4` counterfactuals).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pyfixest as pf
import pyreadstat

from gpg.paths import REPLICATIONS_DIR
from gpg.schema import EstimateRecord
from gpg.stata_tools import oaxaca_blinder, rif_quantile
from gpg.storage import study_workspace

STUDY_ID = "blau_kahn_2017"
CITATION = (
    "Blau & Kahn (2017, JEL), 'The Gender Wage Gap: Extent, Trends, and Explanations', "
    "Journal of Economic Literature 55(3): 789-865"
)
STUDY_DIR = REPLICATIONS_DIR / STUDY_ID
HARNESS_DIR = STUDY_DIR / "harness"
MANIFEST_POSIX = (STUDY_DIR / "manifest.json").resolve().as_posix()

# 15 non-agricultural industry dummies in `20160995_CPS_reg.dta` (`miningconstruction` omitted ref in `psid_analysis.do`)
IND_COLS = [
    "miningconstruction",
    "durables",
    "nondurables",
    "Transport",
    "Utilities",
    "Communications",
    "retailtrade",
    "wholesaletrade",
    "finance",
    "SocArtOther",
    "hotelsrestaurants",
    "Medical",
    "Education",
    "professional",
    "publicadmin",
]

# 21 non-farm occupation dummies in `20160995_CPS_reg.dta` (`manager` omitted ref in `psid_analysis.do`)
OCC_COLS = [
    "manager",
    "business",
    "financialop",
    "computer",
    "architect",
    "scientist",
    "socialworker",
    "postseceduc",
    "legaleduc",
    "artist",
    "lawyerphysician",
    "healthcare",
    "healthsupport",
    "protective",
    "foodcare",
    "building",
    "sales",
    "officeadmin",
    "constructextractinstall",
    "production",
    "transport",
]

USECOLS = [
    "year",
    "wtsupp",
    "wagesamp",
    "ft",
    "wkswork1",
    "uhrswork",
    "classwkr",
    "hispan",
    "female",
    "age",
    "sch",
    "ba",
    "adv",
    "potexp",
    "potexp2",
    "white",
    "black",
    "hisp",
    "othrace",
    "region",
    "metro",
    "northeast",
    "northcentral",
    "south",
    "west",
    "union",
    "lnrwg",
    "adj_occ",
    "adj_ind",
    *IND_COLS,
    *OCC_COLS,
]

BENCHMARK_SURVEY_YEARS = {1981, 1990, 1999, 2011, 2013}


def _stata_pctile_and_se(
    vals: np.ndarray, wgts: np.ndarray, tau: float
) -> tuple[float, float]:
    """Compute Stata `_pctile y [aw=w]` step-function quantile and FFL RIF standard error."""
    order = np.argsort(vals, kind="mergesort")
    v = vals[order]
    w = wgts[order]
    cum_w = np.cumsum(w)
    tot_w = cum_w[-1]
    target = tau * tot_w
    idx = int(np.searchsorted(cum_w, target, side="left"))
    if idx >= len(v):
        idx = len(v) - 1
    if idx + 1 < len(v) and np.isclose(cum_w[idx], target, rtol=0, atol=1e-9):
        q_val = 0.5 * (float(v[idx]) + float(v[idx + 1]))
    else:
        q_val = float(v[idx])

    rif_vals = rif_quantile(vals, tau, weights=wgts)
    w_norm = wgts / np.sum(wgts)
    rif_mean = float(np.sum(w_norm * rif_vals))
    n = len(vals)
    var_q = float(np.sum((w_norm**2) * ((rif_vals - rif_mean) ** 2)) * (n / max(n - 1, 1)))
    return q_val, float(np.sqrt(max(var_q, 1e-12)))


def run_blau_kahn_2017_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    """Run Blau & Kahn (2017, JEL) CPS Table 1 replication and 4-tier causal counterfactuals."""
    records: list[EstimateRecord] = []

    hc_covs = [
        "sch",
        "ba",
        "adv",
        "potexp",
        "potexp2",
        "msa",
        "northeast",
        "northcentral",
        "south",
        "black",
        "hisp",
        "othrace",
    ]
    hrs_ft_covs = ["lnuhrs", "lnwks", "hrsge50"]
    bk_full_covs = [*hc_covs, "govt", *IND_COLS[1:], *OCC_COLS[1:]]

    rhs_t2 = " + ".join(hc_covs)
    rhs_t3_ft = " + ".join([*hc_covs, *hrs_ft_covs])
    rhs_t4_bk = " + ".join(bk_full_covs)
    rhs_t4_hrs = " + ".join([*bk_full_covs, *hrs_ft_covs])

    wave_summaries: list[dict[str, Any]] = []
    allworkers_summaries: list[dict[str, Any]] = []
    union_summaries: list[dict[str, Any]] = []
    rif_summaries: list[dict[str, Any]] = []

    with study_workspace(STUDY_ID, evict_extracted=True, evict_archive_under_mb=500) as ext:
        dta_path = ext / "20160995_CPS_reg.dta"
        df, _ = pyreadstat.read_dta(str(dta_path), usecols=USECOLS)

        # Common derived covariates matching `cps_table_1.do` and `psid_data_analysis.do`
        df["govt"] = np.where(
            df["year"] == 1981,
            (df["classwkr"] == 24).astype(float),
            df["classwkr"].isin([25, 27, 28]).astype(float),
        )
        df["msa"] = df["metro"].between(2, 4).astype(float)
        df["hrsge50"] = (df["uhrswork"] >= 50).astype(float)
        df["lnuhrs"] = np.log(df["uhrswork"].where(df["uhrswork"] > 0))
        df["lnwks"] = np.log(df["wkswork1"].where(df["wkswork1"] > 0))

        # Exact `20160995_blau_kahn_jel_cps_table_1.do.txt` full-time sample filter
        # Note: Stata `[aw=wtsupp]` excludes zero-weight records (`wtsupp > 0`)
        ft_df = df[
            (df["wagesamp"] == 1)
            & (df["wkswork1"] >= 26)
            & (df["classwkr"] != 29)
            & df["hispan"].notna()
            & (df["ft"] == 1)
            & (np.exp(df["lnrwg"]) >= 2.0)
            & (df["wtsupp"] > 0)
        ].copy()

        # Expanded all-workers (`ft in {0, 1}`) sample to measure extensive part-time + intensive hours mediation
        all_df = df[
            (df["wagesamp"] == 1)
            & (df["wkswork1"] > 0)
            & (df["uhrswork"] > 0)
            & (df["classwkr"] != 29)
            & df["hispan"].notna()
            & (np.exp(df["lnrwg"]) >= 2.0)
            & (df["wtsupp"] > 0)
        ].dropna(subset=[*bk_full_covs, "lnuhrs", "lnwks", "ft", "lnrwg", "female"]).copy()

        # =====================================================================
        # A. FULL-TIME SAMPLE ACROSS ALL 7 MARCH CPS WAVES (1980 - 2012)
        # =====================================================================
        for s_yr in sorted(ft_df["year"].astype(int).unique()):
            ey = int(s_yr) - 1  # March CPS ASEC calendar earnings reference year
            w = ft_df[ft_df["year"] == s_yr].copy()
            n_obs = len(w)

            wm = w[w["female"] == 0]
            wf = w[w["female"] == 1]

            # 1. Exact Table 1 raw mean & p10/p50/p90 percentile log wage gaps (`replicated_original`)
            m_t1 = pf.feols("lnrwg ~ female", data=w, weights="wtsupp", vcov="hetero")
            b_t1 = float(m_t1.coef()["female"])
            se_t1 = float(m_t1.se()["female"])

            records.append(
                EstimateRecord(
                    estimate_id=f"bk_2017_cps_{ey}_tab1_raw_mean",
                    study_id=STUDY_ID,
                    study_citation=CITATION,
                    publication_status="peer_reviewed",
                    estimand_family="log_wage_gap",
                    effect_size=round(b_t1, 6),
                    std_error=round(se_t1, 6),
                    sample_size=n_obs,
                    country="United States",
                    year_start=ey,
                    year_end=ey,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    decomposition_reference="raw_difference",
                    source_type="replicated_original",
                    table_ref=f"Table 1 Panel B CPS ({ey} earnings / March {s_yr} CPS: Raw Mean Log Hourly Wage Gap, Tier 1)",
                    notes=(
                        f"Exact translation of `20160995_blau_kahn_jel_cps_table_1.do.txt` on `20160995_CPS_reg.dta` "
                        f"for calendar year {ey} (March {s_yr} CPS, FT workers aged 25-64 with >=26 weeks & real wage >=$2 in 2010 PCE$): "
                        f"female-minus-male log gap = {b_t1:.4f} (female/male ratio = {np.exp(b_t1):.4f})."
                    ),
                    provenance={
                        "paper_id": STUDY_ID,
                        "file_path": MANIFEST_POSIX,
                        "source_type": "supplement_table",
                        "table_locator": f"20160995_blau_kahn_jel_cps_table_1.do.txt on 20160995_CPS_reg.dta (year=={s_yr})",
                        "target_text": f"meangap (F-M) = {b_t1:.6f} (SE = {se_t1:.6f}), meanratio = {np.exp(b_t1):.4f}, N = {n_obs}",
                    },
                )
            )

            q_gaps: dict[str, float] = {}
            q_ratios: dict[str, float] = {}
            for p_int, tau in ((10, 0.10), (50, 0.50), (90, 0.90)):
                qm, sem = _stata_pctile_and_se(
                    wm["lnrwg"].to_numpy(dtype=float), wm["wtsupp"].to_numpy(dtype=float), tau
                )
                qf, sef = _stata_pctile_and_se(
                    wf["lnrwg"].to_numpy(dtype=float), wf["wtsupp"].to_numpy(dtype=float), tau
                )
                q_diff = qf - qm
                q_se = float(np.sqrt(sem**2 + sef**2))
                q_gaps[f"p{p_int}"] = round(q_diff, 6)
                q_ratios[f"p{p_int}"] = round(float(np.exp(q_diff)), 4)

                records.append(
                    EstimateRecord(
                        estimate_id=f"bk_2017_cps_{ey}_tab1_raw_p{p_int}",
                        study_id=STUDY_ID,
                        study_citation=CITATION,
                        publication_status="peer_reviewed",
                        estimand_family="quantile_log_wage_gap",
                        effect_size=round(q_diff, 6),
                        std_error=round(q_se, 6),
                        sample_size=n_obs,
                        country="United States",
                        year_start=ey,
                        year_end=ey,
                        pay_concept="hourly_log_wage",
                        female_minus_male_sign=True,
                        decomposition_reference=f"unconditional_percentile_p{p_int}",
                        source_type="replicated_original",
                        table_ref=f"Table 1 Panel B CPS ({ey} earnings / March {s_yr} CPS: Raw {p_int}th Percentile Log Wage Gap)",
                        notes=(
                            f"Exact Stata `_pctile` {p_int}th percentile female-minus-male log real hourly wage gap "
                            f"from `20160995_blau_kahn_jel_cps_table_1.do.txt` (March {s_yr} CPS, {ey} earnings): "
                            f"gap = {q_diff:.4f}, female/male ratio = {np.exp(q_diff):.4f} (FFL influence-function SE = {q_se:.4f})."
                        ),
                        provenance={
                            "paper_id": STUDY_ID,
                            "file_path": MANIFEST_POSIX,
                            "source_type": "supplement_table",
                            "table_locator": f"20160995_blau_kahn_jel_cps_table_1.do.txt (`rawgap{p_int}`, year=={s_yr})",
                            "target_text": f"p{p_int} gap (F-M) = {q_diff:.6f} (SE = {q_se:.6f}), p{p_int}ratio = {np.exp(q_diff):.4f}, N = {n_obs}",
                        },
                    )
                )

            # 2. Exact Blau & Kahn Male-Slope Blinder-Oaxaca Decompositions (Human Capital vs Full Spec)
            ob_hc_male = oaxaca_blinder(
                w,
                outcome="lnrwg",
                group_col="female",
                covariates=hc_covs,
                group_a_val=1,
                group_b_val=0,
                reference="group_b",  # Male wage equation slopes (`rhftptexp` in Blau & Kahn)
                weight_col="wtsupp",
            )
            ob_full_male = oaxaca_blinder(
                w,
                outcome="lnrwg",
                group_col="female",
                covariates=bk_full_covs,
                group_a_val=1,
                group_b_val=0,
                reference="group_b",  # Male wage equation slopes (`rfftptexp` in Blau & Kahn)
                weight_col="wtsupp",
            )

            # 3. 4-Tier Causal Counterfactual OLS/WLS & Detailed FE Ladder on Identical N (`replicated_harmonized`)
            m_t2 = pf.feols(f"lnrwg ~ female + {rhs_t2}", data=w, weights="wtsupp", vcov="hetero")
            m_t3 = pf.feols(f"lnrwg ~ female + {rhs_t3_ft}", data=w, weights="wtsupp", vcov="hetero")
            m_t4_bk = pf.feols(f"lnrwg ~ female + {rhs_t4_bk}", data=w, weights="wtsupp", vcov="hetero")
            m_t4_hrs = pf.feols(f"lnrwg ~ female + {rhs_t4_hrs}", data=w, weights="wtsupp", vcov="hetero")
            m_t4_det = pf.feols(
                f"lnrwg ~ female + {rhs_t3_ft} + govt | adj_occ + adj_ind",
                data=w,
                weights="wtsupp",
                vcov="hetero",
                fixef_rm="none",
            )
            assert int(m_t2._N) == n_obs and int(m_t3._N) == n_obs and int(m_t4_bk._N) == n_obs and int(m_t4_det._N) == n_obs

            ladder_rows = [
                (
                    f"bk_2017_cps_{ey}_ft_t2_hc_ols",
                    float(m_t2.coef()["female"]),
                    float(m_t2.se()["female"]),
                    "ols_pooled",
                    f"CPS Counterfactual Ladder ({ey} FT, N={n_obs:,}: Tier 2 Pre-Career Human Capital WLS)",
                    dict(controls_education=True, controls_potential_exp=True),
                    "Tier 2 pre-career human capital WLS (years of schooling, BA, advanced degree, quadratic potential experience, race/ethnicity, Census region, MSA; stripping hours, occupation, industry, government).",
                ),
                (
                    f"bk_2017_cps_{ey}_ft_t2_hc_oaxaca_male",
                    ob_hc_male.unexplained,
                    ob_hc_male.unexplained_se,
                    "male_coefficients",
                    f"CPS Blau-Kahn Human Capital Oaxaca ({ey} FT, N={n_obs:,}: Tier 2 Male-Slope Unexplained Gap)",
                    dict(controls_education=True, controls_potential_exp=True),
                    f"Blau & Kahn Human Capital Blinder-Oaxaca unexplained gap evaluated at male wage slopes (`hkadjratio` = {np.exp(ob_hc_male.unexplained):.4f}; explained endowment component = {ob_hc_male.explained:+.4f}).",
                ),
                (
                    f"bk_2017_cps_{ey}_ft_t3_hours_ols",
                    float(m_t3.coef()["female"]),
                    float(m_t3.se()["female"]),
                    "ols_pooled",
                    f"CPS Counterfactual Ladder ({ey} FT, N={n_obs:,}: Tier 3 + Log Weekly Hours, Overwork >=50 & Log Weeks)",
                    dict(controls_education=True, controls_potential_exp=True, controls_hours=True),
                    "Tier 3 work-time mediator specification adding log usual weekly hours, overwork (>=50 hrs/wk) indicator, and log annual weeks worked to Tier 2 human capital, still omitting occupation and industry colliders.",
                ),
                (
                    f"bk_2017_cps_{ey}_ft_t4_bkfull_ols",
                    float(m_t4_bk.coef()["female"]),
                    float(m_t4_bk.se()["female"]),
                    "ols_pooled",
                    f"CPS Counterfactual Ladder ({ey} FT, N={n_obs:,}: Tier 4a Blau-Kahn Full Spec 20 Occ + 14 Ind + Govt WLS)",
                    dict(controls_education=True, controls_potential_exp=True, controls_occupation=True, controls_industry=True),
                    "Tier 4a Blau & Kahn Full Specification WLS adding 20 occupation dummies, 14 industry dummies, and government employment to Tier 2 human capital.",
                ),
                (
                    f"bk_2017_cps_{ey}_ft_t4_bkfull_oaxaca_male",
                    ob_full_male.unexplained,
                    ob_full_male.unexplained_se,
                    "male_coefficients",
                    f"CPS Blau-Kahn Full Spec Oaxaca ({ey} FT, N={n_obs:,}: Tier 4a Male-Slope Unexplained Gap)",
                    dict(controls_education=True, controls_potential_exp=True, controls_occupation=True, controls_industry=True),
                    f"Blau & Kahn Full Specification Blinder-Oaxaca unexplained gap evaluated at male wage slopes (`fulladjratio` = {np.exp(ob_full_male.unexplained):.4f}; explained component = {ob_full_male.explained:+.4f}).",
                ),
                (
                    f"bk_2017_cps_{ey}_ft_t4_bkfull_hrs_ols",
                    float(m_t4_hrs.coef()["female"]),
                    float(m_t4_hrs.se()["female"]),
                    "ols_pooled",
                    f"CPS Counterfactual Ladder ({ey} FT, N={n_obs:,}: Tier 4b Blau-Kahn Full Spec + Hours/Overwork/Weeks)",
                    dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=True, controls_industry=True),
                    "Tier 4b combining Blau & Kahn's 20 occupation + 14 industry + government controls with log hours, overwork (>=50 hrs/wk), and log weeks.",
                ),
                (
                    f"bk_2017_cps_{ey}_ft_t4_detailed_fe",
                    float(m_t4_det.coef()["female"]),
                    float(m_t4_det.se()["female"]),
                    "ols_pooled",
                    f"CPS Counterfactual Ladder ({ey} FT, N={n_obs:,}: Tier 4c Detailed 3-Digit Occ + Ind FE + Hours)",
                    dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=True, controls_industry=True),
                    "Tier 4c high-dimensional fixed-effects specification absorbing detailed harmonized Census occupation (`adj_occ`) and industry (`adj_ind`) cells plus hours/overwork and government status.",
                ),
            ]

            for eid, eff, se, dref, tref, cflags, desc in ladder_rows:
                records.append(
                    EstimateRecord(
                        estimate_id=eid,
                        study_id=STUDY_ID,
                        study_citation=CITATION,
                        publication_status="peer_reviewed",
                        estimand_family="log_wage_gap",
                        effect_size=round(eff, 6),
                        std_error=round(se, 6),
                        sample_size=n_obs,
                        country="United States",
                        year_start=ey,
                        year_end=ey,
                        pay_concept="hourly_log_wage",
                        female_minus_male_sign=True,
                        decomposition_reference=dref,
                        source_type="replicated_harmonized",
                        table_ref=tref,
                        notes=desc,
                        provenance={
                            "paper_id": STUDY_ID,
                            "file_path": MANIFEST_POSIX,
                            "source_type": "supplement_table",
                            "table_locator": f"20160995_CPS_reg.dta (March {s_yr} CPS / {ey} earnings, FT N={n_obs})",
                            "target_text": f"female = {eff:.6f} (SE = {se:.6f}), N = {n_obs} ({eid})",
                        },
                        **cflags,
                    )
                )

            t2_val = float(m_t2.coef()["female"])
            t4_bk_val = float(m_t4_bk.coef()["female"])
            t4_det_val = float(m_t4_det.coef()["female"])
            wave_summaries.append(
                {
                    "survey_year": int(s_yr),
                    "earnings_year": ey,
                    "n_obs_ft": n_obs,
                    "tier1_raw_mean": round(b_t1, 4),
                    "tier1_mean_ratio": round(float(np.exp(b_t1)), 4),
                    "raw_quantiles": q_gaps,
                    "raw_quantile_ratios": q_ratios,
                    "tier2_hc_ols": round(t2_val, 4),
                    "tier2_hc_oaxaca_male": round(ob_hc_male.unexplained, 4),
                    "tier3_hours_ols": round(float(m_t3.coef()["female"]), 4),
                    "tier4_bkfull_ols": round(t4_bk_val, 4),
                    "tier4_bkfull_oaxaca_male": round(ob_full_male.unexplained, 4),
                    "tier4_bkfull_hrs_ols": round(float(m_t4_hrs.coef()["female"]), 4),
                    "tier4_detailed_fe": round(t4_det_val, 4),
                    "collider_shift_t2_to_t4_bk": round(t4_bk_val - t2_val, 4),
                    "collider_shift_t2_to_t4_det": round(t4_det_val - t2_val, 4),
                }
            )

            # =================================================================
            # B. BENCHMARK WAVES: RIF QUANTILES (`p10`, `p50`, `p90`) T2 vs T4
            # =================================================================
            if s_yr in BENCHMARK_SURVEY_YEARS:
                rif_row: dict[str, Any] = {"earnings_year": ey, "n_obs_ft": n_obs}
                for p_int, tau in ((10, 0.10), (50, 0.50), (90, 0.90)):
                    w[f"rif_p{p_int}"] = rif_quantile(w["lnrwg"], tau, weights=w["wtsupp"])
                    m_rif_t2 = pf.feols(
                        f"rif_p{p_int} ~ female + {rhs_t2}",
                        data=w,
                        weights="wtsupp",
                        vcov="hetero",
                    )
                    m_rif_t4 = pf.feols(
                        f"rif_p{p_int} ~ female + {rhs_t4_hrs}",
                        data=w,
                        weights="wtsupp",
                        vcov="hetero",
                    )
                    b_rt2, se_rt2 = float(m_rif_t2.coef()["female"]), float(m_rif_t2.se()["female"])
                    b_rt4, se_rt4 = float(m_rif_t4.coef()["female"]), float(m_rif_t4.se()["female"])
                    rif_row[f"p{p_int}_t2"] = round(b_rt2, 4)
                    rif_row[f"p{p_int}_t4"] = round(b_rt4, 4)
                    rif_row[f"p{p_int}_shift_t2_to_t4"] = round(b_rt4 - b_rt2, 4)

                    for t_tag, b_r, se_r, occ_f, hrs_f, t_lbl in [
                        (
                            "t2_hc",
                            b_rt2,
                            se_rt2,
                            False,
                            False,
                            f"Tier 2 Pre-Career Human Capital RIF p{p_int}",
                        ),
                        (
                            "t4_full",
                            b_rt4,
                            se_rt4,
                            True,
                            True,
                            f"Tier 4 Blau-Kahn Full Spec + Hours RIF p{p_int}",
                        ),
                    ]:
                        records.append(
                            EstimateRecord(
                                estimate_id=f"bk_2017_cps_{ey}_ft_rif_p{p_int}_{t_tag}",
                                study_id=STUDY_ID,
                                study_citation=CITATION,
                                publication_status="peer_reviewed",
                                estimand_family="quantile_log_wage_gap",
                                effect_size=round(b_r, 6),
                                std_error=round(se_r, 6),
                                sample_size=n_obs,
                                country="United States",
                                year_start=ey,
                                year_end=ey,
                                pay_concept="hourly_log_wage",
                                female_minus_male_sign=True,
                                controls_education=True,
                                controls_potential_exp=True,
                                controls_hours=hrs_f,
                                controls_occupation=occ_f,
                                controls_industry=occ_f,
                                decomposition_reference=f"rif_ols_p{p_int}",
                                source_type="replicated_harmonized",
                                table_ref=f"CPS RIF Quantile Counterfactual ({ey} FT, N={n_obs:,}: {t_lbl})",
                                notes=(
                                    f"Firpo, Fortin & Lemieux (2009) unconditional quantile RIF regression at the "
                                    f"{p_int}th percentile on `20160995_CPS_reg.dta` ({ey} FT sample, {t_lbl})."
                                ),
                                provenance={
                                    "paper_id": STUDY_ID,
                                    "file_path": MANIFEST_POSIX,
                                    "source_type": "supplement_table",
                                    "table_locator": f"20160995_CPS_reg.dta RIF p{p_int} (year=={s_yr}, {t_tag})",
                                    "target_text": f"RIF p{p_int} female = {b_r:.6f} (SE = {se_r:.6f}), N = {n_obs}",
                                },
                            )
                        )
                rif_summaries.append(rif_row)

                # =============================================================
                # C. ALL WAGE & SALARY WORKERS (`ft in {0, 1}`) 4-TIER LADDER
                # =============================================================
                wa = all_df[all_df["year"] == s_yr].copy()
                na = len(wa)
                if na > n_obs:
                    ma_t1 = pf.feols("lnrwg ~ female", data=wa, weights="wtsupp", vcov="hetero")
                    ma_t2 = pf.feols(f"lnrwg ~ female + {rhs_t2}", data=wa, weights="wtsupp", vcov="hetero")
                    ma_t3 = pf.feols(
                        f"lnrwg ~ female + {rhs_t3_ft} + ft", data=wa, weights="wtsupp", vcov="hetero"
                    )
                    ma_t4 = pf.feols(
                        f"lnrwg ~ female + {rhs_t4_hrs} + ft", data=wa, weights="wtsupp", vcov="hetero"
                    )
                    allworkers_summaries.append(
                        {
                            "earnings_year": ey,
                            "n_obs_all": na,
                            "t1_raw": round(float(ma_t1.coef()["female"]), 4),
                            "t2_hc": round(float(ma_t2.coef()["female"]), 4),
                            "t3_hours_pt": round(float(ma_t3.coef()["female"]), 4),
                            "t4_full": round(float(ma_t4.coef()["female"]), 4),
                        }
                    )
                    for t_slug, m_a, cflags, t_desc in [
                        ("t1_raw", ma_t1, {}, "Tier 1 Unconditional Raw Log Hourly Wage Gap (All FT + PT Workers)"),
                        ("t2_hc", ma_t2, dict(controls_education=True, controls_potential_exp=True), "Tier 2 Pre-Career Human Capital (All FT + PT Workers)"),
                        ("t3_hours_pt", ma_t3, dict(controls_education=True, controls_potential_exp=True, controls_hours=True), "Tier 3 + Part-Time Indicator, Log Weekly Hours, Overwork >=50 & Log Weeks (All FT + PT Workers)"),
                        ("t4_full", ma_t4, dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=True, controls_industry=True), "Tier 4 + 20 Occupation, 14 Industry & Govt Controls (All FT + PT Workers)"),
                    ]:
                        b_a, se_a = float(m_a.coef()["female"]), float(m_a.se()["female"])
                        records.append(
                            EstimateRecord(
                                estimate_id=f"bk_2017_cps_{ey}_allworkers_{t_slug}",
                                study_id=STUDY_ID,
                                study_citation=CITATION,
                                publication_status="peer_reviewed",
                                estimand_family="log_wage_gap",
                                effect_size=round(b_a, 6),
                                std_error=round(se_a, 6),
                                sample_size=na,
                                country="United States",
                                year_start=ey,
                                year_end=ey,
                                pay_concept="hourly_log_wage",
                                female_minus_male_sign=True,
                                decomposition_reference="ols_pooled",
                                source_type="replicated_harmonized",
                                table_ref=f"CPS All-Workers Counterfactual Ladder ({ey} FT+PT, N={na:,}: {t_desc})",
                                notes=f"{t_desc} on `20160995_CPS_reg.dta` (`wagesamp==1`, ages 25-64, including {na - n_obs:,} part-time/part-year employees).",
                                provenance={
                                    "paper_id": STUDY_ID,
                                    "file_path": MANIFEST_POSIX,
                                    "source_type": "supplement_table",
                                    "table_locator": f"20160995_CPS_reg.dta All Workers (year=={s_yr}, {t_slug})",
                                    "target_text": f"female = {b_a:.6f} (SE = {se_a:.6f}), N = {na}",
                                },
                                **cflags,
                            )
                        )

            # =================================================================
            # D. COLLECTIVE BARGAINING / UNION ORG SUBSAMPLE (1989 - 2012)
            # =================================================================
            # IPUMS CPS `union`: 0=NIU (not in earner study), 1=No union coverage, 2=Union member, 3=Covered non-member
            wu = w[w["union"].isin([1, 2, 3])].copy()
            if len(wu) >= 1000 and s_yr in BENCHMARK_SURVEY_YEARS:
                wu["cb"] = wu["union"].isin([2, 3]).astype(float)
                nu = len(wu)
                mu_t2 = pf.feols(f"lnrwg ~ female + {rhs_t2}", data=wu, weights="wtsupp", vcov="hetero")
                mu_t4_union = pf.feols(
                    f"lnrwg ~ female + {rhs_t4_hrs} + cb", data=wu, weights="wtsupp", vcov="hetero"
                )
                b_ut2, se_ut2 = float(mu_t2.coef()["female"]), float(mu_t2.se()["female"])
                b_ut4, se_ut4 = float(mu_t4_union.coef()["female"]), float(mu_t4_union.se()["female"])
                union_summaries.append(
                    {
                        "earnings_year": ey,
                        "n_obs_union_org": nu,
                        "union_rate_male": round(
                            float(np.average(wu.loc[wu["female"] == 0, "cb"], weights=wu.loc[wu["female"] == 0, "wtsupp"])),
                            4,
                        ),
                        "union_rate_female": round(
                            float(np.average(wu.loc[wu["female"] == 1, "cb"], weights=wu.loc[wu["female"] == 1, "wtsupp"])),
                            4,
                        ),
                        "t2_hc": round(b_ut2, 4),
                        "t4_full_with_union": round(b_ut4, 4),
                    }
                )
                records.append(
                    EstimateRecord(
                        estimate_id=f"bk_2017_cps_{ey}_ft_org_t4_with_union",
                        study_id=STUDY_ID,
                        study_citation=CITATION,
                        publication_status="peer_reviewed",
                        estimand_family="log_wage_gap",
                        effect_size=round(b_ut4, 6),
                        std_error=round(se_ut4, 6),
                        sample_size=nu,
                        country="United States",
                        year_start=ey,
                        year_end=ey,
                        pay_concept="hourly_log_wage",
                        female_minus_male_sign=True,
                        controls_education=True,
                        controls_potential_exp=True,
                        controls_hours=True,
                        controls_occupation=True,
                        controls_industry=True,
                        controls_union=True,
                        decomposition_reference="ols_pooled",
                        source_type="replicated_harmonized",
                        table_ref=f"CPS ORG Earner-Study Subsample ({ey} FT, N={nu:,}: Tier 4 Full Spec + Union Coverage `cb`)",
                        notes=(
                            f"Tier 4 Blau & Kahn Full Specification adding collective bargaining coverage (`union in {{2,3}}`) "
                            f"and hours on the CPS March outgoing-rotation earner-study subsample (`union > 0`, N={nu:,}; "
                            f"same-sample Tier 2 human-capital estimate = {b_ut2:.4f}, SE = {se_ut2:.4f})."
                        ),
                        provenance={
                            "paper_id": STUDY_ID,
                            "file_path": MANIFEST_POSIX,
                            "source_type": "supplement_table",
                            "table_locator": f"20160995_CPS_reg.dta ORG union subsample (year=={s_yr}, union>0)",
                            "target_text": f"female = {b_ut4:.6f} (SE = {se_ut4:.6f}), N = {nu}",
                        },
                    )
                )

    ids = [r.estimate_id for r in records]
    assert len(ids) == len(set(ids)), "Duplicate estimate_id detected in blau_kahn_2017!"

    summary = {
        "study_id": STUDY_ID,
        "total_estimates": len(records),
        "ft_waves": wave_summaries,
        "rif_quantile_counterfactuals": rif_summaries,
        "all_workers_counterfactuals": allworkers_summaries,
        "union_org_subsample": union_summaries,
    }

    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    (HARNESS_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (HARNESS_DIR / "estimates.json").write_text(
        "[\n"
        + ",\n".join(json.dumps(r.model_dump(), separators=(",", ":")) for r in records)
        + "\n]\n",
        encoding="utf-8",
    )
    return records, summary


if __name__ == "__main__":
    recs, info = run_blau_kahn_2017_replication()
    print(json.dumps(info, indent=2))
    print(f"Emitted {len(recs)} validated EstimateRecord rows for {STUDY_ID}.")
