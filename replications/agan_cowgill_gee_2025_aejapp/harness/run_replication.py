# SPDX-License-Identifier: MIT
"""Stata-free Python replication of Agan, Cowgill & Gee (2025, AEJ: Applied),
doi:10.1257/app.20230365 (openICPSR E198726), 'Salary History and Employer Demand:
Evidence from a Two-Sided Audit'.

Translates `5_Analysis.do` on `ACG_Analysis_Data.dta` (`N = 2,048` completed candidate
evaluations across 256 software recruiters) into Python (`pyreadstat`, `pyfixest`, `numpy`),
replicating:
  1. Published Tables 2, 3, 4, 5, J4, and J7 (`BiographyId + subtreatment_id` FEs, packet
     spillover controls, and recruiter controls, clustered by `ScreenerId`);
  2. Pure `Tier 1` randomized experimental contrasts vs. candidate/employer/recruiter
     covariate-conditioned specifications for gender log wage-offer gaps, callback gaps,
     voluntary disclosure penalties, and full-compliance vs. partial-unraveling salary-history
     ban treatment effects.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import pyfixest as pf
import pyreadstat

from gpg.paths import REPLICATIONS_DIR
from gpg.schema import EstimateRecord
from gpg.storage import study_workspace

STUDY_ID = "agan_cowgill_gee_2025_aejapp"
CITATION = (
    "Agan, Cowgill & Gee (2025, AEJ: Applied) "
    "'Salary History and Employer Demand: Evidence from a Two-Sided Audit'"
)


def _prov(spec_label: str, upstream_rel: str = "AEJReplicationCode -Oct 2024/5_Analysis.do") -> dict[str, Any]:
    return {
        "paper_id": STUDY_ID,
        "file_path": f"C:/projects/gender-pay-gap/replications/{STUDY_ID}/manifest.json",
        "source_type": "supplement_table",
        "target_text": (
            f"Replicated from {upstream_rel} on ACG_Analysis_Data.dta via "
            f"replications/{STUDY_ID}/harness/run_replication.py ({spec_label})"
        ),
    }


def _extract_term(model: Any, term: str) -> dict[str, Any]:
    return {
        "est": float(model.coef()[term]),
        "se": float(model.se()[term]),
        "pval": float(model.pvalue()[term]),
        "n": int(model._N),
    }


def run_acg_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    harness_dir = REPLICATIONS_DIR / STUDY_ID / "harness"
    results_path = harness_dir / "results.json"
    estimates_path = harness_dir / "estimates.json"

    with study_workspace(STUDY_ID, evict_extracted=True, evict_archive_under_mb=500) as extracted_dir:
        dta_path = extracted_dir / "AEJReplicationCode -Oct 2024" / "ACG_Analysis_Data.dta"
        df_raw, _ = pyreadstat.read_dta(str(dta_path))

    # Main experimental sample: FinalDataSet == 1 (256 recruiters x 8 candidates = 2,048 rows)
    df = df_raw[df_raw["FinalDataSet"] == 1].copy()
    df["ln_offer"] = np.log(df["TIOLIForCandidate"].astype(float))
    df["ln_wtp"] = np.log(df["TIOLIForFirm"].astype(float))
    df["no_prompt"] = (df["HasAPrompt"] == 0).astype(float)
    df["fem_x_noprompt"] = df["female_candidate"] * df["no_prompt"]
    df["no_disclosure"] = (df["SalaryWasDisclosed"] == 0).astype(float)
    df["fem_x_nodisc"] = df["female_candidate"] * df["no_disclosure"]
    df["fem_x_disc"] = df["female_candidate"] * df["SalaryWasDisclosed"]

    stid_cols = [f"stid_ajk_{i}" for i in range(1, 23) if f"stid_ajk_{i}" in df.columns]
    scr_cols = [
        "screener_female",
        "screener_white",
        "screener_black",
        "screener_experience_3yrs",
        "hourlyrateamount",
        "screener_salary_input",
    ]
    cand_covs = ["SchoolGradYear", "PrevEmplSalMedianFmt", "Amazon", "Facebook", "IBM"]
    author_ctrls = ["round1", "AvgDisclosedSalary_jk", *stid_cols, *scr_cols]

    raw: dict[str, Any] = {
        "meta": {
            "n_total_including_attriters": int(len(df_raw)),
            "n_final_experimental": int(len(df)),
            "n_recruiters": int(df["ScreenerId"].nunique()),
            "mean_offer_usd": float(df["TIOLIForCandidate"].mean()),
            "mean_wtp_usd": float(df["TIOLIForFirm"].mean()),
            "mean_callback_rate": float(df["interview"].mean()),
        }
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # --- 1. Published Table 2 & Table 3 Regressions (5_Analysis.do) ---
        m_t2_wtp = pf.feols(
            "TFF_10k ~ SalaryWasDisclosed + GSalaryWasDisclosed_Amt_DM + "
            + " + ".join(author_ctrls)
            + " | BiographyId + subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        m_t2_offer = pf.feols(
            "TFC_10k ~ SalaryWasDisclosed + GSalaryWasDisclosed_Amt_DM + "
            + " + ".join(author_ctrls)
            + " | BiographyId + subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        raw["tab2_col1_wtp_amt_slope"] = _extract_term(m_t2_wtp, "GSalaryWasDisclosed_Amt_DM")
        raw["tab2_col5_offer_amt_slope"] = _extract_term(m_t2_offer, "GSalaryWasDisclosed_Amt_DM")
        raw["tab2_col5_offer_disc"] = _extract_term(m_t2_offer, "SalaryWasDisclosed")

        t3_odd_rhs = [
            "SalaryWasDisclosed",
            "f_SalaryWasDisclosed",
            "GSalaryWasDisclosed_Amt_DM",
            "fGSalaryWasDisclosed_Amt_DM",
            *author_ctrls,
        ]
        t3_even_rhs = [
            *t3_odd_rhs,
            "SalaryWasDisclosed_prompt",
            "f_SalaryWasDisclosed_prompt",
            "f_HasAPrompt",
            "GSalWasDisc_Amt_promptDM",
            "f_GSalWasDisc_Amt_promptDM",
        ]

        m_t3_wtp_odd = pf.feols(
            "TFF_10k ~ " + " + ".join(t3_odd_rhs) + " | BiographyId + subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        m_t3_offer_odd = pf.feols(
            "TFC_10k ~ " + " + ".join(t3_odd_rhs) + " | BiographyId + subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        m_t3_offer_even = pf.feols(
            "TFC_10k ~ " + " + ".join(t3_even_rhs) + " | BiographyId + subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        m_t3_cb_odd = pf.feols(
            "interview ~ " + " + ".join(t3_odd_rhs) + " | BiographyId + subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        m_t3_cb_even = pf.feols(
            "interview ~ " + " + ".join(t3_even_rhs) + " | BiographyId + subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )

        raw["tab3_col1_wtp_fem_x_disc"] = _extract_term(m_t3_wtp_odd, "f_SalaryWasDisclosed")
        raw["tab3_col5_offer_male_disc"] = _extract_term(m_t3_offer_odd, "SalaryWasDisclosed")
        raw["tab3_col5_offer_fem_x_disc"] = _extract_term(m_t3_offer_odd, "f_SalaryWasDisclosed")
        raw["tab3_col5_offer_male_slope"] = _extract_term(m_t3_offer_odd, "GSalaryWasDisclosed_Amt_DM")
        raw["tab3_col5_offer_fem_x_slope"] = _extract_term(m_t3_offer_odd, "fGSalaryWasDisclosed_Amt_DM")
        raw["tab3_col6_offer_fem_x_prompt"] = _extract_term(m_t3_offer_even, "f_HasAPrompt")
        raw["tab3_col6_offer_fem_x_disc_x_prompt"] = _extract_term(m_t3_offer_even, "f_SalaryWasDisclosed_prompt")
        raw["tab3_col7_cb_fem_x_disc"] = _extract_term(m_t3_cb_odd, "f_SalaryWasDisclosed")
        raw["tab3_col8_cb_fem_x_prompt"] = _extract_term(m_t3_cb_even, "f_HasAPrompt")

        # Table 5 Indifference salaries from m_t3_offer_odd
        male_mean_10k = float(df.loc[df["female_candidate"] == 0, "GMeanSalaryWasDisclosed_Amt"].iloc[0])
        fem_mean_10k = float(df.loc[df["female_candidate"] == 1, "GMeanSalaryWasDisclosed_Amt"].iloc[0])
        b_o = m_t3_offer_odd.coef()
        male_indiff_usd = float((-b_o["SalaryWasDisclosed"] * 10000.0) / b_o["GSalaryWasDisclosed_Amt_DM"] + male_mean_10k * 10000.0)
        fem_indiff_usd = float(
            (-(b_o["SalaryWasDisclosed"] + b_o["f_SalaryWasDisclosed"]) * 10000.0)
            / (b_o["GSalaryWasDisclosed_Amt_DM"] + b_o["fGSalaryWasDisclosed_Amt_DM"])
            + fem_mean_10k * 10000.0
        )
        raw["tab5_offer_indifference_usd"] = {
            "male_indifference_salary_usd": round(male_indiff_usd, 2),
            "female_indifference_salary_usd": round(fem_indiff_usd, 2),
            "male_disclosed_mean_usd": round(male_mean_10k * 10000.0, 2),
            "female_disclosed_mean_usd": round(fem_mean_10k * 10000.0, 2),
        }

        # Table 4: Disclosing 25th vs 75th percentile salary within firm by gender
        t4_rhs = [
            "LowSalaryWithinFirm",
            "F_LowSalaryWithinFirm",
            "HighSalaryWithinFirm",
            "F_HighSalaryWithinFirm",
            *author_ctrls,
        ]
        m_t4_offer = pf.feols(
            "TFC_10k ~ " + " + ".join(t4_rhs) + " | BiographyId + subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        m_t4_cb = pf.feols(
            "interview ~ " + " + ".join(t4_rhs) + " | BiographyId + subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        raw["tab4_col3_offer_fem_x_low25"] = _extract_term(m_t4_offer, "F_LowSalaryWithinFirm")
        raw["tab4_col3_offer_fem_x_high75"] = _extract_term(m_t4_offer, "F_HighSalaryWithinFirm")
        raw["tab4_col4_cb_fem_x_low25"] = _extract_term(m_t4_cb, "F_LowSalaryWithinFirm")
        raw["tab4_col4_cb_fem_x_high75"] = _extract_term(m_t4_cb, "F_HighSalaryWithinFirm")

        # Table J4: Conditional on callback (sample2 == 1)
        df_cb = df[df["sample2"] == 1].copy()
        m_tj4_offer = pf.feols(
            "TFC_10k ~ " + " + ".join(t3_odd_rhs) + " | BiographyId + subtreatment_id",
            data=df_cb,
            vcov={"CRV1": "ScreenerId"},
        )
        raw["tabj4_offer_cond_cb_fem_x_disc"] = _extract_term(m_tj4_offer, "f_SalaryWasDisclosed")

        # Table J7: Real-world recruiter SHB state interaction
        m_tj7_offer = pf.feols(
            "TFC_10k ~ SalaryWasDisclosed + GSalaryWasDisclosed_Amt_DM + RecBan_SalaryWasDisclosed + RecBan_SalDisclosed_Amt_DMG + "
            + " + ".join(author_ctrls)
            + " | BiographyId + subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        raw["tabj7_offer_recban_x_disc"] = _extract_term(m_tj7_offer, "RecBan_SalaryWasDisclosed")
        raw["tabj7_offer_recban_x_slope"] = _extract_term(m_tj7_offer, "RecBan_SalDisclosed_Amt_DMG")

        # --- 2. Causal-Tier Counterfactuals: Pure Tier 1 Randomized Contrasts vs Covariate-Conditioned ---
        cov_rhs = " + ".join([*cand_covs, "round1", *scr_cols])

        # (a) Pooled experimental sample gender log offer gap & callback gap (N = 2,048)
        m_pool_ln_t1 = pf.feols("ln_offer ~ female_candidate", data=df, vcov={"CRV1": "ScreenerId"})
        m_pool_ln_cov = pf.feols(
            f"ln_offer ~ female_candidate + {cov_rhs} | subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        m_pool_cb_t1 = pf.feols("interview ~ female_candidate", data=df, vcov={"CRV1": "ScreenerId"})
        m_pool_cb_cov = pf.feols(
            f"interview ~ female_candidate + {cov_rhs} | subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        raw["harm_pooled_lnoffer_gap_tier1"] = _extract_term(m_pool_ln_t1, "female_candidate")
        raw["harm_pooled_lnoffer_gap_cov"] = _extract_term(m_pool_ln_cov, "female_candidate")
        raw["harm_pooled_cb_gap_tier1"] = _extract_term(m_pool_cb_t1, "female_candidate")
        raw["harm_pooled_cb_gap_cov"] = _extract_term(m_pool_cb_cov, "female_candidate")

        # (b) Gender log offer gap when SalaryWasDisclosed == 1 (N = 1,216) vs SalaryWasDisclosed == 0 (N = 832)
        df_disc1 = df[df["SalaryWasDisclosed"] == 1].copy()
        df_disc0 = df[df["SalaryWasDisclosed"] == 0].copy()

        m_d1_t1 = pf.feols("ln_offer ~ female_candidate", data=df_disc1, vcov={"CRV1": "ScreenerId"})
        m_d1_cov = pf.feols(
            f"ln_offer ~ female_candidate + {cov_rhs} | subtreatment_id",
            data=df_disc1,
            vcov={"CRV1": "ScreenerId"},
        )
        m_d0_t1 = pf.feols("ln_offer ~ female_candidate", data=df_disc0, vcov={"CRV1": "ScreenerId"})
        m_d0_cov = pf.feols(
            f"ln_offer ~ female_candidate + {cov_rhs} | subtreatment_id",
            data=df_disc0,
            vcov={"CRV1": "ScreenerId"},
        )
        raw["harm_disclosed_lnoffer_gap_tier1"] = _extract_term(m_d1_t1, "female_candidate")
        raw["harm_disclosed_lnoffer_gap_cov"] = _extract_term(m_d1_cov, "female_candidate")
        raw["harm_silent_lnoffer_gap_tier1"] = _extract_term(m_d0_t1, "female_candidate")
        raw["harm_silent_lnoffer_gap_cov"] = _extract_term(m_d0_cov, "female_candidate")

        # (c) Experimental Policy Regimes:
        #   - Pre-Ban All Disclose (main_treatment == 1: Prompted All, N = 576)
        #   - Partial-Unraveling Ban (main_treatment == 4: Unprompted Half, N = 384)
        #   - Full-Compliance Ban (main_treatment == 5: Unprompted None, N = 256)
        df_preban = df[df["main_treatment"] == 1].copy()
        df_partban = df[df["main_treatment"] == 4].copy()
        df_fullban = df[df["main_treatment"] == 5].copy()

        m_pre_t1 = pf.feols("ln_offer ~ female_candidate", data=df_preban, vcov={"CRV1": "ScreenerId"})
        m_part_t1 = pf.feols("ln_offer ~ female_candidate", data=df_partban, vcov={"CRV1": "ScreenerId"})
        m_full_t1 = pf.feols("ln_offer ~ female_candidate", data=df_fullban, vcov={"CRV1": "ScreenerId"})
        raw["harm_preban_arm_lnoffer_gap_tier1"] = _extract_term(m_pre_t1, "female_candidate")
        raw["harm_partialban_arm_lnoffer_gap_tier1"] = _extract_term(m_part_t1, "female_candidate")
        raw["harm_fullban_arm_lnoffer_gap_tier1"] = _extract_term(m_full_t1, "female_candidate")

        # (d) Experimental Salary-History Ban DiD on Gender Log Offer Gap (Tier 1 Pure RCT vs Covariate/Resume-FE Conditioned)
        # 1. Hiding Salary History (NoDisclosure == 1 vs Disclosed == 1) across full N = 2,048
        m_hide_t1 = pf.feols(
            "ln_offer ~ female_candidate + no_disclosure + fem_x_nodisc",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        m_hide_cov = pf.feols(
            f"ln_offer ~ female_candidate + no_disclosure + fem_x_nodisc + {cov_rhs} | subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        m_hide_bio = pf.feols(
            "ln_offer ~ no_disclosure + fem_x_nodisc + "
            + " + ".join(author_ctrls)
            + " | BiographyId + subtreatment_id",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        raw["harm_did_hide_history_tier1"] = _extract_term(m_hide_t1, "fem_x_nodisc")
        raw["harm_did_hide_history_cov"] = _extract_term(m_hide_cov, "fem_x_nodisc")
        raw["harm_did_hide_history_bio_fe"] = _extract_term(m_hide_bio, "fem_x_nodisc")

        # 2. Full-Compliance Ban Arm (MT=5) vs Pre-Ban Arm (MT=1) (N = 832)
        df_full_vs_pre = df[df["main_treatment"].isin([1, 5])].copy()
        df_full_vs_pre["full_ban"] = (df_full_vs_pre["main_treatment"] == 5).astype(float)
        df_full_vs_pre["fem_x_full_ban"] = df_full_vs_pre["female_candidate"] * df_full_vs_pre["full_ban"]
        m_fb_t1 = pf.feols(
            "ln_offer ~ female_candidate + full_ban + fem_x_full_ban",
            data=df_full_vs_pre,
            vcov={"CRV1": "ScreenerId"},
        )
        m_fb_cov = pf.feols(
            f"ln_offer ~ full_ban + fem_x_full_ban + round1 + {' + '.join(scr_cols)} | BiographyId",
            data=df_full_vs_pre,
            vcov={"CRV1": "ScreenerId"},
        )
        m_fb_cb_t1 = pf.feols(
            "interview ~ female_candidate + full_ban + fem_x_full_ban",
            data=df_full_vs_pre,
            vcov={"CRV1": "ScreenerId"},
        )
        raw["harm_did_fullban_arm_lnoffer_tier1"] = _extract_term(m_fb_t1, "fem_x_full_ban")
        raw["harm_did_fullban_arm_lnoffer_cov"] = _extract_term(m_fb_cov, "fem_x_full_ban")
        raw["harm_did_fullban_arm_cb_tier1"] = _extract_term(m_fb_cb_t1, "fem_x_full_ban")

        # 3. Partial-Unraveling Ban Arm (MT=4) vs Pre-Ban Arm (MT=1) (N = 960)
        df_part_vs_pre = df[df["main_treatment"].isin([1, 4])].copy()
        df_part_vs_pre["partial_ban"] = (df_part_vs_pre["main_treatment"] == 4).astype(float)
        df_part_vs_pre["fem_x_partial_ban"] = df_part_vs_pre["female_candidate"] * df_part_vs_pre["partial_ban"]
        m_pb_t1 = pf.feols(
            "ln_offer ~ female_candidate + partial_ban + fem_x_partial_ban",
            data=df_part_vs_pre,
            vcov={"CRV1": "ScreenerId"},
        )
        m_pb_cov = pf.feols(
            f"ln_offer ~ partial_ban + fem_x_partial_ban + round1 + {' + '.join(scr_cols)} | BiographyId",
            data=df_part_vs_pre,
            vcov={"CRV1": "ScreenerId"},
        )
        raw["harm_did_partialban_arm_lnoffer_tier1"] = _extract_term(m_pb_t1, "fem_x_partial_ban")
        raw["harm_did_partialban_arm_lnoffer_cov"] = _extract_term(m_pb_cov, "fem_x_partial_ban")

        # 4. Removing Application Salary Prompt ITT (HasAPrompt == 0 vs 1, full N = 2,048)
        m_np_t1 = pf.feols(
            "ln_offer ~ female_candidate + no_prompt + fem_x_noprompt",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        m_np_cb_t1 = pf.feols(
            "interview ~ female_candidate + no_prompt + fem_x_noprompt",
            data=df,
            vcov={"CRV1": "ScreenerId"},
        )
        raw["harm_itt_noprompt_lnoffer_tier1"] = _extract_term(m_np_t1, "fem_x_noprompt")
        raw["harm_itt_noprompt_cb_tier1"] = _extract_term(m_np_cb_t1, "fem_x_noprompt")

    results_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    def _mk(
        eid: str,
        fam: str,
        blk: dict[str, Any],
        *,
        pay: str,
        fm_sign: bool = True,
        src: str = "replicated_original",
        tref: str,
        notes: str,
        c_ed: bool = False,
        c_occ: bool = False,
        c_firm: bool = False,
        c_sel: bool = False,
    ) -> EstimateRecord:
        return EstimateRecord(
            estimate_id=eid,
            study_id=STUDY_ID,
            study_citation=CITATION,
            publication_status="peer_reviewed",
            estimand_family=fam,
            effect_size=round(float(blk["est"]), 6),
            std_error=round(float(blk["se"]), 6),
            sample_size=int(blk["n"]),
            country="United States",
            year_start=2018,
            year_end=2019,
            pay_concept=pay,
            female_minus_male_sign=fm_sign,
            controls_education=c_ed,
            controls_occupation=c_occ,
            controls_firm_fe=c_firm,
            controls_selection=c_sel,
            source_type=src,
            table_ref=tref,
            notes=notes,
            provenance=_prov(eid),
        )

    records: list[EstimateRecord] = [
        # --- Section 1: Exact 5_Analysis.do Published Specifications ---
        _mk(
            "acg2025_rep_tab2_col5_offer_passthrough_slope",
            "salary_history_passthrough_slope",
            raw["tab2_col5_offer_amt_slope"],
            pay="dollar_per_dollar_offer_slope",
            fm_sign=False,
            src="replicated_original",
            tref="Table 2, Col (5) (5_Analysis.do TFC_10k_a_nofDMG1: Disclosed Salary Amount Pass-Through onto Offer)",
            notes="Dollar-for-dollar pass-through of gender-demeaned disclosed past salary onto recruiter initial salary offer (BiographyId + subtreatment FEs, packet spillover and recruiter controls).",
            c_ed=True,
            c_occ=True,
            c_firm=True,
        ),
        _mk(
            "acg2025_rep_tab3_col1_wtp_female_x_disclosed",
            "salary_disclosure_gender_diff_10k_usd",
            raw["tab3_col1_wtp_fem_x_disc"],
            pay="annual_offer_10k_usd",
            fm_sign=True,
            src="replicated_original",
            tref="Table 3, Col (1) (5_Analysis.do TFF_10k_aDMG1: Female x Disclosed on Recruiter Maximum WTP, $10k)",
            notes="Female-minus-male difference in average salary-disclosure effect on recruiter maximum willingness-to-pay ($10k units).",
            c_ed=True,
            c_occ=True,
            c_firm=True,
        ),
        _mk(
            "acg2025_rep_tab3_col5_offer_female_x_disclosed",
            "salary_disclosure_gender_diff_10k_usd",
            raw["tab3_col5_offer_fem_x_disc"],
            pay="annual_offer_10k_usd",
            fm_sign=True,
            src="replicated_original",
            tref="Table 3, Col (5) (5_Analysis.do TFC_10k_aDMG1: Female x Disclosed on Initial Salary Offer, $10k)",
            notes=(
                f"Female-minus-male difference in average salary-disclosure effect on initial salary offer ($10k units): "
                f"men gain +{raw['tab3_col5_offer_male_disc']['est']:.4f} ($10k) when disclosing vs silent, whereas women gain "
                f"{raw['tab3_col5_offer_male_disc']['est'] + raw['tab3_col5_offer_fem_x_disc']['est']:.4f} ($10k) due to lower realistic female past salaries."
            ),
            c_ed=True,
            c_occ=True,
            c_firm=True,
        ),
        _mk(
            "acg2025_rep_tab3_col7_callback_female_x_disclosed",
            "audit_callback_lpm_diff",
            raw["tab3_col7_cb_fem_x_disc"],
            pay="callback_probability_diff",
            fm_sign=True,
            src="replicated_original",
            tref="Table 3, Col (7) (5_Analysis.do interview_aDMG1: Female x Disclosed on Callback Probability)",
            notes="Female-minus-male difference in salary-disclosure effect on recruiter interview recommendation probability.",
            c_ed=True,
            c_occ=True,
            c_firm=True,
        ),
        _mk(
            "acg2025_rep_tab4_col3_offer_female_x_low25",
            "salary_disclosure_gender_diff_10k_usd",
            raw["tab4_col3_offer_fem_x_low25"],
            pay="annual_offer_10k_usd",
            fm_sign=True,
            src="replicated_original",
            tref="Table 4, Col (3) (5_Analysis.do FTFC_10k_lohi_1: Female x Disclosed 25th-Percentile Within-Firm Salary)",
            notes="Female-minus-male difference in offer response when disclosing the 25th-percentile salary within prior employer.",
            c_ed=True,
            c_occ=True,
            c_firm=True,
        ),
        _mk(
            "acg2025_rep_tab4_col3_offer_female_x_high75",
            "salary_disclosure_gender_diff_10k_usd",
            raw["tab4_col3_offer_fem_x_high75"],
            pay="annual_offer_10k_usd",
            fm_sign=True,
            src="replicated_original",
            tref="Table 4, Col (3) (5_Analysis.do FTFC_10k_lohi_1: Female x Disclosed 75th-Percentile Within-Firm Salary)",
            notes="Female-minus-male difference in offer response when disclosing the 75th-percentile salary within prior employer.",
            c_ed=True,
            c_occ=True,
            c_firm=True,
        ),
        _mk(
            "acg2025_rep_tabj4_offer_cond_cb_female_x_disclosed",
            "salary_disclosure_gender_diff_10k_usd",
            raw["tabj4_offer_cond_cb_fem_x_disc"],
            pay="annual_offer_10k_usd",
            fm_sign=True,
            src="replicated_original",
            tref="Appendix Table J4, Col (5) (5_Analysis.do TFC_10k_aDMG2: Female x Disclosed Conditional on Callback)",
            notes="Female-minus-male salary-disclosure offer differential ($10k) restricted to candidates recommended for interview (sample2==1).",
            c_ed=True,
            c_occ=True,
            c_firm=True,
            c_sel=True,
        ),
        # --- Section 2: Harmonized Tier 1 Pure Experimental Contrasts vs Covariate-Conditioned ---
        _mk(
            "acg2025_harm_preban_arm_lnoffer_gap_tier1",
            "log_wage_gap",
            raw["harm_preban_arm_lnoffer_gap_tier1"],
            pay="annual_log_final_offer_salary",
            fm_sign=True,
            src="replicated_harmonized",
            tref="Experimental Pre-Ban Regime (Prompted All-Disclose Arm, MT=1): Tier 1 Pure RCT Gender Log Offer Gap",
            notes="Pure Tier 1 randomized female-minus-male log salary offer gap in the Prompted All-Disclose software recruiter audit arm (no covariates).",
            c_occ=True,
        ),
        _mk(
            "acg2025_harm_partialban_arm_lnoffer_gap_tier1",
            "log_wage_gap",
            raw["harm_partialban_arm_lnoffer_gap_tier1"],
            pay="annual_log_final_offer_salary",
            fm_sign=True,
            src="replicated_harmonized",
            tref="Experimental Partial-Unraveling Ban Regime (Unprompted Half-Disclose Arm, MT=4): Tier 1 Pure RCT Gender Log Offer Gap",
            notes="Pure Tier 1 randomized female-minus-male log salary offer gap under partial voluntary disclosure without a salary prompt.",
            c_occ=True,
        ),
        _mk(
            "acg2025_harm_fullban_arm_lnoffer_gap_tier1",
            "log_wage_gap",
            raw["harm_fullban_arm_lnoffer_gap_tier1"],
            pay="annual_log_final_offer_salary",
            fm_sign=True,
            src="replicated_harmonized",
            tref="Experimental Full-Compliance Ban Regime (Unprompted Zero-Disclose Arm, MT=5): Tier 1 Pure RCT Gender Log Offer Gap",
            notes="Pure Tier 1 randomized female-minus-male log salary offer gap when applications have no prompt and zero candidates disclose past pay.",
            c_occ=True,
        ),
        _mk(
            "acg2025_harm_disclosed_lnoffer_gap_tier1",
            "log_wage_gap",
            raw["harm_disclosed_lnoffer_gap_tier1"],
            pay="annual_log_final_offer_salary",
            fm_sign=True,
            src="replicated_harmonized",
            tref="All Salary-Disclosing Candidates (SalaryWasDisclosed == 1): Tier 1 Pure RCT Gender Log Offer Gap",
            notes="Pure Tier 1 randomized female-minus-male log salary offer gap among all candidates whose past salary was disclosed.",
            c_occ=True,
        ),
        _mk(
            "acg2025_harm_disclosed_lnoffer_gap_cov",
            "log_wage_gap",
            raw["harm_disclosed_lnoffer_gap_cov"],
            pay="annual_log_final_offer_salary",
            fm_sign=True,
            src="replicated_harmonized",
            tref="All Salary-Disclosing Candidates (SalaryWasDisclosed == 1): Candidate/Firm/Recruiter Covariate-Conditioned Log Offer Gap",
            notes="Conditioning on college graduation year, prior employer (Amazon/Facebook/IBM) and firm median salary, subtreatment FEs, and recruiter covariates.",
            c_ed=True,
            c_occ=True,
            c_firm=True,
        ),
        _mk(
            "acg2025_harm_silent_lnoffer_gap_tier1",
            "log_wage_gap",
            raw["harm_silent_lnoffer_gap_tier1"],
            pay="annual_log_final_offer_salary",
            fm_sign=True,
            src="replicated_harmonized",
            tref="All Non-Disclosing Candidates (SalaryWasDisclosed == 0): Tier 1 Pure RCT Gender Log Offer Gap",
            notes="Pure Tier 1 randomized female-minus-male log salary offer gap among all candidates without disclosed past salary.",
            c_occ=True,
        ),
        _mk(
            "acg2025_harm_silent_lnoffer_gap_cov",
            "log_wage_gap",
            raw["harm_silent_lnoffer_gap_cov"],
            pay="annual_log_final_offer_salary",
            fm_sign=True,
            src="replicated_harmonized",
            tref="All Non-Disclosing Candidates (SalaryWasDisclosed == 0): Candidate/Firm/Recruiter Covariate-Conditioned Log Offer Gap",
            notes="Conditioning on graduation year, prior employer and firm median salary, subtreatment FEs, and recruiter covariates among silent applicants.",
            c_ed=True,
            c_occ=True,
            c_firm=True,
        ),
        _mk(
            "acg2025_harm_pooled_callback_gap_tier1",
            "audit_callback_lpm_diff",
            raw["harm_pooled_cb_gap_tier1"],
            pay="callback_probability_diff",
            fm_sign=True,
            src="replicated_harmonized",
            tref="Full Experimental Audit Sample (N=2,048): Tier 1 Pure RCT Gender Callback Probability Gap",
            notes="Unconditional Tier 1 female-minus-male interview callback probability difference across all 2,048 software-engineering candidate evaluations.",
            c_occ=True,
        ),
        _mk(
            "acg2025_harm_did_hide_history_lnoffer_tier1",
            "salary_history_ban_did_log_gap",
            raw["harm_did_hide_history_tier1"],
            pay="annual_log_final_offer_salary",
            fm_sign=True,
            src="replicated_harmonized",
            tref="Experimental Non-Disclosure Treatment Effect on Gender Log Offer Gap: Tier 1 Pure RCT Contrast (N=2,048)",
            notes="Pure Tier 1 experimental interaction (Female x No Salary Disclosed) on log initial salary offer without candidate or recruiter controls.",
            c_occ=True,
        ),
        _mk(
            "acg2025_harm_did_hide_history_lnoffer_bio_fe",
            "salary_history_ban_did_log_gap",
            raw["harm_did_hide_history_bio_fe"],
            pay="annual_log_final_offer_salary",
            fm_sign=True,
            src="replicated_harmonized",
            tref="Experimental Non-Disclosure Treatment Effect on Gender Log Offer Gap: BiographyId + Covariate-Conditioned (N=2,048)",
            notes="Experimental interaction (Female x No Salary Disclosed) on log initial salary offer absorbing BiographyId, subtreatment_id, packet spillovers, and recruiter controls.",
            c_ed=True,
            c_occ=True,
            c_firm=True,
        ),
        _mk(
            "acg2025_harm_did_fullban_arm_lnoffer_tier1",
            "salary_history_ban_did_log_gap",
            raw["harm_did_fullban_arm_lnoffer_tier1"],
            pay="annual_log_final_offer_salary",
            fm_sign=True,
            src="replicated_harmonized",
            tref="Full-Compliance Ban Arm (MT=5) vs Pre-Ban Arm (MT=1): Tier 1 Pure RCT Gender Log Offer Gap Change",
            notes="Pure Tier 1 experimental DiD comparing female-minus-male log salary offers under Unprompted Zero-Disclose vs Prompted All-Disclose.",
            c_occ=True,
        ),
        _mk(
            "acg2025_harm_did_fullban_arm_lnoffer_cov",
            "salary_history_ban_did_log_gap",
            raw["harm_did_fullban_arm_lnoffer_cov"],
            pay="annual_log_final_offer_salary",
            fm_sign=True,
            src="replicated_harmonized",
            tref="Full-Compliance Ban Arm (MT=5) vs Pre-Ban Arm (MT=1): BiographyId + Recruiter Covariate-Conditioned Log Offer Gap Change",
            notes="BiographyId and recruiter-covariate-conditioned experimental DiD comparing Unprompted Zero-Disclose vs Prompted All-Disclose.",
            c_ed=True,
            c_occ=True,
            c_firm=True,
        ),
        _mk(
            "acg2025_harm_did_partialban_arm_lnoffer_tier1",
            "salary_history_ban_did_log_gap",
            raw["harm_did_partialban_arm_lnoffer_tier1"],
            pay="annual_log_final_offer_salary",
            fm_sign=True,
            src="replicated_harmonized",
            tref="Partial-Unraveling Ban Arm (MT=4) vs Pre-Ban Arm (MT=1): Tier 1 Pure RCT Gender Log Offer Gap Change",
            notes="Pure Tier 1 experimental DiD comparing female-minus-male log salary offers under Unprompted Half-Disclose vs Prompted All-Disclose.",
            c_occ=True,
        ),
    ]

    estimates_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in records], indent=2),
        encoding="utf-8",
    )
    print(f"[ACG 2025] Validated and wrote {len(records)} EstimateRecord rows to {estimates_path}")
    return records, raw


if __name__ == "__main__":
    run_acg_replication()
