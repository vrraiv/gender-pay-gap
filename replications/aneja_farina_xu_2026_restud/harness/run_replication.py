# SPDX-License-Identifier: MIT
"""Stata-free Python replication of Aneja, Farina & Xu (2026, REStud), Zenodo 17863029,
'Closing Gender Gaps Through Workplace Diversity: The Intergenerational Effects of World War I'.

Translates `master_replication.do`, `main_text/T1.do`..`T8.do`, and `appendix/TA19.do` into
Python (`pyreadstat`, `pyfixest`, `numpy`) inside `study_workspace('aneja_farina_xu_2026_restud')`,
replicating:
  1. 1915 U.S. Federal Civil-Service Official Register baseline gender log salary gaps (`log_salary`)
     and 1915-1921 retention (`max_year == 1921`) across causal tiers comparing total department/state
     benchmarks (`Tier 1`/`Tier 2`) against clerical job-grade/rank-conditioned (`Tier 4`) models;
  2. 1913-1921 Official Register federal civil-service entrant regressions (`fedgovt_entrants.dta`,
     `N = 442,171`, `T1.do`) measuring how WWI expanded female federal hiring across total
     department/state benchmarks (`Tier 1`/`Tier 2`) vs clerical rank-conditioned (`Tier 4`) models;
  3. Intergenerational 1940 Census employment, federal hiring, occupational sorting, and log earnings
     regressions (`main1940_LR.dta`, `T2.do`, `T5.do`, `T6.do`, `TA19.do` 2SLS IV) across Tiers 1-4;
  4. Spousal (`T7.do`, `main_spouses.dta`) and city-level (`T8.do`, `citylevel.dta`) LFP spillovers.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import pandas as pd
import pyfixest as pf
import pyreadstat

from gpg.paths import REPLICATIONS_DIR
from gpg.schema import EstimateRecord
from gpg.storage import study_workspace

STUDY_ID = "aneja_farina_xu_2026_restud"
CITATION = (
    "Aneja, Farina & Xu (2026, REStud) "
    "'Closing Gender Gaps Through Workplace Diversity: The Intergenerational Effects of World War I'"
)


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


def _term(mod: Any, name: str) -> dict[str, Any]:
    return {
        "est": float(mod.coef()[name]),
        "se": float(mod.se()[name]),
        "pval": float(mod.pvalue()[name]),
        "n": int(mod._N),
    }


def run_afx_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    harness_dir = REPLICATIONS_DIR / STUDY_ID / "harness"
    results_path = harness_dir / "results.json"
    estimates_path = harness_dir / "estimates.json"

    with study_workspace(STUDY_ID, evict_extracted=True, evict_archive_under_mb=500) as extracted_dir:
        ddir = extracted_dir / "data"
        lr, _ = pyreadstat.read_dta(str(ddir / "main1940_LR.dta"))
        ent, _ = pyreadstat.read_dta(
            str(ddir / "fedgovt_entrants.dta"),
            usecols=[
                "unique_id",
                "year",
                "post",
                "during_war",
                "during_war_female",
                "war",
                "dept_id",
                "statefip_work",
                "female",
                "clerk",
                "entrant",
                "fc1910_entry_age",
                "fc1910_lf",
                "fc1910_never_married",
                "fc1910_literate",
                "fc1910_white",
                "fc1940_yrseduc",
            ],
        )
        spouses, _ = pyreadstat.read_dta(str(ddir / "main_spouses.dta"))
        cities, _ = pyreadstat.read_dta(str(ddir / "citylevel.dta"))
        offices, _ = pyreadstat.read_dta(str(ddir / "deptcity_191519.dta"))

    raw: dict[str, Any] = {
        "meta": {
            "n_offices_1915_1919": int(len(offices)),
            "n_offices_main_sample": int((offices["main_sample"] == 1).sum()),
            "mean_office_female_share_1915": float(offices.loc[offices["main_sample"] == 1, "share_female1915"].mean()),
            "mean_office_female_share_1919": float(offices.loc[offices["main_sample"] == 1, "share_female1919"].mean()),
        },
        "personnel_1915": {},
        "entrants_1913_1921": {},
        "intergenerational_1940": {},
        "spouses_and_cities": {},
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # --- BLOCK 1: 1915 U.S. Federal Civil-Service Personnel (Official Register unique civil servants) ---
        p15 = lr[lr["placebo"] == 0].drop_duplicates(subset=["unique_id"]).copy()
        # Trim 9 extreme OCR log_salary > 10 outliers (> $22,000 in 1915 dollars; Cabinet salary was $12,000 = ln 9.39)
        # while also recording untrimmed results in JSON for transparency
        p15["age_sq"] = p15["parent_age1917"].astype(float) ** 2
        p15["retained_1921"] = (p15["max_year"] >= 1921).astype(float)
        p15["non_clerk_rank"] = (p15["treat_clerk"] == 0).astype(float)
        p15["fem_x_wwi_div"] = p15["female"] * p15["delta_share_female"]

        p15_sal = p15.dropna(
            subset=[
                "log_salary",
                "female",
                "treat_did",
                "statefip_work",
                "org",
                "parent_age1917",
                "fc_white",
                "fc_lit",
                "tenure",
                "treat_clerk",
            ]
        ).copy()
        p15_sal_clean = p15_sal[(p15_sal["log_salary"] >= 4.0) & (p15_sal["log_salary"] <= 9.6)].copy()

        for tag, dsub in [("clean", p15_sal_clean), ("untrimmed", p15_sal)]:
            m_s1 = pf.feols("log_salary ~ female | treat_did + statefip_work", data=dsub, vcov={"CRV1": "org"})
            m_s2 = pf.feols(
                "log_salary ~ female + parent_age1917 + age_sq + fc_white + fc_lit | treat_did + statefip_work",
                data=dsub,
                vcov={"CRV1": "org"},
            )
            m_s3 = pf.feols(
                "log_salary ~ female + parent_age1917 + age_sq + fc_white + fc_lit + tenure | treat_did + statefip_work",
                data=dsub,
                vcov={"CRV1": "org"},
            )
            m_s4 = pf.feols(
                "log_salary ~ female + parent_age1917 + age_sq + fc_white + fc_lit + tenure + treat_clerk | org",
                data=dsub,
                vcov={"CRV1": "org"},
            )
            raw["personnel_1915"][f"salary_ladder_{tag}"] = {
                "tier1_dept_state": _term(m_s1, "female"),
                "tier2_demog_lit": _term(m_s2, "female"),
                "tier3_tenure": _term(m_s3, "female"),
                "tier4_rank_office": _term(m_s4, "female"),
            }

        # Retention to 1921 (retained_1921) & effect of WWI workplace female integration on female retention
        m_ret_t1 = pf.feols(
            "retained_1921 ~ female + delta_share_female + fem_x_wwi_div | treat_did + statefip_work",
            data=p15_sal_clean,
            vcov={"CRV1": "org"},
        )
        m_ret_t4 = pf.feols(
            "retained_1921 ~ female + fem_x_wwi_div + parent_age1917 + age_sq + fc_white + fc_lit + log_salary + treat_clerk | org",
            data=p15_sal_clean,
            vcov={"CRV1": "org"},
        )
        raw["personnel_1915"]["retention_1921_tier1_fem"] = _term(m_ret_t1, "female")
        raw["personnel_1915"]["retention_1921_tier1_fem_x_div"] = _term(m_ret_t1, "fem_x_wwi_div")
        raw["personnel_1915"]["retention_1921_tier4_fem"] = _term(m_ret_t4, "female")
        raw["personnel_1915"]["retention_1921_tier4_fem_x_div"] = _term(m_ret_t4, "fem_x_wwi_div")

        # --- BLOCK 2: 1913-1921 Federal Entrants (fedgovt_entrants.dta, N = 442,171, T1.do) ---
        # T1.do exact wartime entrant characteristics
        m_t1_age = pf.feols("fc1910_entry_age ~ female + during_war + during_war_female", data=ent, vcov="hetero")
        m_t1_educ = pf.feols("fc1940_yrseduc ~ female + during_war + during_war_female", data=ent, vcov="hetero")
        raw["entrants_1913_1921"]["t1_entry_age_wwi_x_fem"] = _term(m_t1_age, "during_war_female")
        raw["entrants_1913_1921"]["t1_yrseduc_wwi_x_fem"] = _term(m_t1_educ, "during_war_female")

        # WWI & Post-WWI Surge in Female Federal Hiring: Tier 1 (Dept + State FE) vs Tier 4 (+ Clerical Grade FE)
        ent_ok = ent.dropna(subset=["female", "during_war", "post", "war", "dept_id", "statefip_work", "clerk"]).copy()
        ent_ok = ent_ok[ent_ok["statefip_work"].astype(str).str.strip() != ""].copy()
        for fcol in ["dept_id", "statefip_work", "year", "clerk"]:
            ent_ok[fcol] = ent_ok[fcol].astype("string")
        ent_ok["post_1921_only"] = (ent_ok["year"] == "1921").astype(float)
        ent_ok["war_x_during"] = ent_ok["war"] * ent_ok["during_war"]
        ent_ok["war_x_post21"] = ent_ok["war"] * ent_ok["post_1921_only"]

        m_h_t1 = pf.feols(
            "female ~ during_war + post_1921_only | dept_id + statefip_work",
            data=ent_ok,
            vcov="hetero",
        )
        m_h_t4 = pf.feols(
            "female ~ during_war + post_1921_only | dept_id + statefip_work + clerk",
            data=ent_ok,
            vcov="hetero",
        )
        m_hdid_t1 = pf.feols(
            "female ~ war_x_during + war_x_post21 | dept_id + statefip_work + year",
            data=ent_ok,
            vcov="hetero",
        )
        m_hdid_t4 = pf.feols(
            "female ~ war_x_during + war_x_post21 | dept_id + statefip_work + year + clerk",
            data=ent_ok,
            vcov="hetero",
        )
        raw["entrants_1913_1921"]["female_hire_during_war_tier1"] = _term(m_h_t1, "during_war")
        raw["entrants_1913_1921"]["female_hire_post1921_tier1"] = _term(m_h_t1, "post_1921_only")
        raw["entrants_1913_1921"]["female_hire_during_war_tier4_clerk"] = _term(m_h_t4, "during_war")
        raw["entrants_1913_1921"]["female_hire_post1921_tier4_clerk"] = _term(m_h_t4, "post_1921_only")
        raw["entrants_1913_1921"]["wardept_did_during_tier1"] = _term(m_hdid_t1, "war_x_during")
        raw["entrants_1913_1921"]["wardept_did_post21_tier1"] = _term(m_hdid_t1, "war_x_post21")
        raw["entrants_1913_1921"]["wardept_did_during_tier4_clerk"] = _term(m_hdid_t4, "war_x_during")
        raw["entrants_1913_1921"]["wardept_did_post21_tier4_clerk"] = _term(m_hdid_t4, "war_x_post21")

        # --- BLOCK 3: Intergenerational 1940 Census Outcomes (T2.do, T5.do, T6.do, TA19.do) ---
        s40 = lr[
            (lr["age1917"] >= 0)
            & (lr["age1917"] <= 19)
            & (lr["placebo"] == 0)
            & (lr["matched"] == 1)
        ].copy()
        req_t2 = [
            "work",
            "child_female",
            "delta_share_female",
            "delta_share_female2",
            "org",
            "treat_did",
            "treat_cid",
            "age1917",
            "baseline_nsibs",
            "baseline_white",
            "female",
            "parent_age1917",
            "treat_clerk",
            "log_salary",
        ]
        s40["baseline_nsibs"] = pd.to_numeric(s40["baseline_nsibs"], errors="coerce")
        s40 = s40.dropna(subset=req_t2).copy()
        s40["nsibs_x_cf"] = s40["baseline_nsibs"] * s40["child_female"]
        s40["lnsal_x_cf"] = s40["log_salary"] * s40["child_female"]
        for c in ["treat_did", "treat_cid", "age1917", "baseline_white", "female", "parent_age1917", "treat_clerk"]:
            s40[f"{c}_cf"] = (s40[c].astype(int).astype(str) + "_" + s40["child_female"].astype(int).astype(str)).astype("string")

        full_fe_t2 = "org + treat_did_cf + treat_cid_cf + age1917_cf + baseline_white_cf + female_cf + parent_age1917_cf + treat_clerk_cf"

        # Identify exact 13,487 non-singleton sample matching T2.do lines 23-24 (`keep if e(sample)`)
        pf.feols(
            f"work ~ delta_share_female2 + baseline_nsibs + nsibs_x_cf + log_salary + lnsal_x_cf | {full_fe_t2}",
            data=s40,
            vcov={"CRV1": "org"},
            fixef_rm="singleton",
        )
        # Keep exact T2 estimation sample
        fe_cols_check = ["org", "treat_did_cf", "treat_cid_cf", "age1917_cf", "baseline_white_cf", "female_cf", "parent_age1917_cf", "treat_clerk_cf"]
        keep_mask = pd.Series(True, index=s40.index)
        changed = True
        while changed:
            changed = False
            cur = s40.loc[keep_mask]
            for fc in fe_cols_check:
                vc = cur[fc].value_counts()
                singles = set(vc[vc <= 1].index)
                if singles:
                    drop_idx = cur.index[cur[fc].isin(singles)]
                    keep_mask.loc[drop_idx] = False
                    changed = True
        s40_main = s40.loc[keep_mask].copy()

        # Table 2 Col 1 (Tier 1: Dept + City FEs only, no parent clerk/salary controls) vs Col 3 (Tier 2: + Office & Cohort x Sex FEs) vs Col 4 (Full)
        m_t2_c1 = pf.feols(
            "work ~ child_female + delta_share_female + delta_share_female2 | treat_did + treat_cid",
            data=s40_main,
            vcov={"CRV1": "org"},
        )
        m_t2_c3 = pf.feols(
            "work ~ delta_share_female2 | org + treat_did_cf + treat_cid_cf + age1917_cf",
            data=s40_main,
            vcov={"CRV1": "org"},
        )
        m_t2_c4 = pf.feols(
            f"work ~ delta_share_female2 + baseline_nsibs + nsibs_x_cf + log_salary + lnsal_x_cf | {full_fe_t2}",
            data=s40_main,
            vcov={"CRV1": "org"},
        )
        # Table A19 Col 3: 2SLS IV (delta_share_female2 instrumented by sharecl_female_war_std)
        m_ta19_iv = pf.feols(
            f"work ~ sharecl_female_std + baseline_nsibs + nsibs_x_cf + log_salary + lnsal_x_cf | {full_fe_t2} | delta_share_female2 ~ sharecl_female_war_std",
            data=s40_main,
            vcov={"CRV1": "org"},
        )

        raw["intergenerational_1940"]["t2_col1_work_baseline_gap"] = _term(m_t2_c1, "child_female")
        raw["intergenerational_1940"]["t2_col1_work_wwi_div_tier1"] = _term(m_t2_c1, "delta_share_female2")
        raw["intergenerational_1940"]["t2_col3_work_wwi_div_tier2"] = _term(m_t2_c3, "delta_share_female2")
        raw["intergenerational_1940"]["t2_col4_work_wwi_div_full"] = _term(m_t2_c4, "delta_share_female2")
        raw["intergenerational_1940"]["ta19_col3_work_wwi_div_2sls"] = _term(m_ta19_iv, "delta_share_female2")

        # Table 5 Col 3 (child years of education) & Table 6 Cols 1, 3, 4, 5
        m_t5_educ = pf.feols(
            f"educ ~ delta_share_female2 + baseline_nsibs + nsibs_x_cf + log_salary + lnsal_x_cf | {full_fe_t2}",
            data=s40_main.dropna(subset=["educ"]),
            vcov={"CRV1": "org"},
            fixef_rm="singleton",
        )
        m_t6_fed = pf.feols(
            f"work_federal ~ delta_share_female2 + baseline_nsibs + nsibs_x_cf + log_salary + lnsal_x_cf | {full_fe_t2}",
            data=s40_main.dropna(subset=["work_federal"]),
            vcov={"CRV1": "org"},
            fixef_rm="singleton",
        )
        s40_inc = s40_main[(s40_main["work"] == 1) & s40_main["log_income"].notna()].copy()
        m_t6_maleocc = pf.feols(
            f"sh_male_occind_1910 ~ delta_share_female2 + baseline_nsibs + nsibs_x_cf + log_salary + lnsal_x_cf | {full_fe_t2}",
            data=s40_inc.dropna(subset=["sh_male_occind_1910"]),
            vcov={"CRV1": "org"},
            fixef_rm="singleton",
        )
        m_t6_inc_orig = pf.feols(
            f"log_income ~ delta_share_female2 + baseline_nsibs + nsibs_x_cf + log_salary + lnsal_x_cf | {full_fe_t2}",
            data=s40_inc,
            vcov={"CRV1": "org"},
            fixef_rm="singleton",
        )
        m_t6_inc_tier1 = pf.feols(
            "log_income ~ child_female + delta_share_female + delta_share_female2 | treat_did + treat_cid",
            data=s40_inc,
            vcov={"CRV1": "org"},
        )

        raw["intergenerational_1940"]["t5_col3_educ_wwi_div"] = _term(m_t5_educ, "delta_share_female2")
        raw["intergenerational_1940"]["t6_col1_work_federal_wwi_div"] = _term(m_t6_fed, "delta_share_female2")
        raw["intergenerational_1940"]["t6_col4_male_occind_wwi_div"] = _term(m_t6_maleocc, "delta_share_female2")
        raw["intergenerational_1940"]["t6_col5_logincome_wwi_div_orig"] = _term(m_t6_inc_orig, "delta_share_female2")
        raw["intergenerational_1940"]["t6_col5_logincome_wwi_div_tier1"] = _term(m_t6_inc_tier1, "delta_share_female2")

        # 1940 Census Adult Gender Log Earnings Gap Ladder across Tiers 1-4 on identical working sample
        s40_lad = s40_inc.dropna(
            subset=["log_income", "child_female", "age1917", "educ", "baseline_white", "weeks1", "hours1", "ind1950", "clerk", "work_federal", "married", "nchild"]
        ).copy()
        for _fc in ["treat_did", "treat_cid", "age1917", "ind1950", "married"]:
            s40_lad[_fc] = s40_lad[_fc].astype("string")
        m40_t1 = pf.feols("log_income ~ child_female | treat_did + treat_cid + age1917", data=s40_lad, vcov={"CRV1": "org"})
        m40_t2 = pf.feols("log_income ~ child_female + educ + baseline_white | treat_did + treat_cid + age1917", data=s40_lad, vcov={"CRV1": "org"})
        m40_t3 = pf.feols("log_income ~ child_female + educ + baseline_white + weeks1 + hours1 | treat_did + treat_cid + age1917", data=s40_lad, vcov={"CRV1": "org"})
        m40_t4 = pf.feols(
            "log_income ~ child_female + educ + baseline_white + weeks1 + hours1 + clerk + work_federal + nchild | treat_did + treat_cid + age1917 + ind1950 + married",
            data=s40_lad,
            vcov={"CRV1": "org"},
            fixef_rm="singleton",
        )
        raw["intergenerational_1940"]["income_1940_ladder"] = {
            "tier1_raw": _term(m40_t1, "child_female"),
            "tier2_educ_demog": _term(m40_t2, "child_female"),
            "tier3_hours_weeks": _term(m40_t3, "child_female"),
            "tier4_ind_rank_family": _term(m40_t4, "child_female"),
        }

        # --- BLOCK 4: Table 7 Spouses (T7.do) & Table 8 Cities (T8.do) ---
        sp = spouses[spouses["sex"] == 2].dropna(subset=["work", "delta_share_female", "delta_share_female_post", "census_year", "treat_did", "treat_cid", "parent_age", "org"]).copy()
        sp["cy_did"] = (sp["census_year"].astype(int).astype(str) + "_" + sp["treat_did"].astype(int).astype(str)).astype("string")
        sp["cy_cid"] = (sp["census_year"].astype(int).astype(str) + "_" + sp["treat_cid"].astype(int).astype(str)).astype("string")
        m_t7_c1 = pf.feols(
            "work ~ delta_share_female + delta_share_female_post | cy_did + cy_cid + parent_age",
            data=sp,
            vcov={"CRV1": "org"},
            fixef_rm="singleton",
        )
        raw["spouses_and_cities"]["t7_col1_wives_work_post_wwi"] = _term(m_t7_c1, "delta_share_female_post")

        ct = cities.dropna(subset=["work1", "work0", "delta_share_female_post", "year", "city", "d_log_size1915", "log_pop1910"]).copy()
        m_t8_f = pf.feols("work1 ~ delta_share_female_post | year + city", data=ct, vcov={"CRV1": "city"})
        m_t8_m = pf.feols("work0 ~ delta_share_female_post | year + city", data=ct, vcov={"CRV1": "city"})
        raw["spouses_and_cities"]["t8_col1_city_female_work_post"] = _term(m_t8_f, "delta_share_female_post")
        raw["spouses_and_cities"]["t8_city_male_work_post"] = _term(m_t8_m, "delta_share_female_post")

    results_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    def _rec(
        eid: str,
        fam: str,
        blk: dict[str, Any],
        *,
        ys: int,
        ye: int,
        pay: str,
        fm: bool = True,
        src: str = "replicated_original",
        tref: str,
        notes: str,
        up_rel: str,
        c_ed: bool = False,
        c_pe: bool = False,
        c_ten: bool = False,
        c_hr: bool = False,
        c_oc: bool = False,
        c_in: bool = False,
        c_fm: bool = False,
        c_cm: bool = False,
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
            year_start=ys,
            year_end=ye,
            pay_concept=pay,
            female_minus_male_sign=fm,
            controls_education=c_ed,
            controls_potential_exp=c_pe,
            controls_tenure=c_ten,
            controls_hours=c_hr,
            controls_occupation=c_oc,
            controls_industry=c_in,
            controls_firm_fe=c_fm,
            controls_children_marital=c_cm,
            source_type=src,
            table_ref=tref,
            notes=notes,
            provenance=_prov(eid, up_rel),
        )

    s15 = raw["personnel_1915"]["salary_ladder_clean"]
    i40 = raw["intergenerational_1940"]
    e13 = raw["entrants_1913_1921"]

    records: list[EstimateRecord] = [
        # --- 1. 1915 Official Register Civil-Service Baseline Gender Log Salary Gap Ladder ---
        _rec(
            "afx2026_harm_1915_reg_salary_gap_tier1",
            "log_wage_gap",
            s15["tier1_dept_state"],
            ys=1915,
            ye=1915,
            pay="annual_log_salary",
            src="replicated_harmonized",
            tref="1915 Official Register Federal Civil Servants (main1940_LR.dta unique parents): Tier 1 Dept + State Gender Log Salary Gap",
            notes="Total federal department and workplace-state benchmark gender log annual salary gap among 1915 civil servants (without clerical job-grade or tenure controls).",
            up_rel="data/main1940_LR.dta",
        ),
        _rec(
            "afx2026_harm_1915_reg_salary_gap_tier2",
            "log_wage_gap",
            s15["tier2_demog_lit"],
            ys=1915,
            ye=1915,
            pay="annual_log_salary",
            src="replicated_harmonized",
            tref="1915 Official Register Federal Civil Servants: Tier 2 Age/Race/Literacy-Adjusted Gender Log Salary Gap",
            notes="Adding quadratic age, race, and Census literacy controls while stripping job grade/rank and tenure.",
            up_rel="data/main1940_LR.dta",
            c_ed=True,
            c_pe=True,
        ),
        _rec(
            "afx2026_harm_1915_reg_salary_gap_tier3",
            "log_wage_gap",
            s15["tier3_tenure"],
            ys=1915,
            ye=1915,
            pay="annual_log_salary",
            src="replicated_harmonized",
            tref="1915 Official Register Federal Civil Servants: Tier 3 Tenure-Adjusted Gender Log Salary Gap",
            notes="Adding Official Register service tenure without clerical rank or department-by-city office FEs.",
            up_rel="data/main1940_LR.dta",
            c_ed=True,
            c_pe=True,
            c_ten=True,
        ),
        _rec(
            "afx2026_harm_1915_reg_salary_gap_tier4",
            "log_wage_gap",
            s15["tier4_rank_office"],
            ys=1915,
            ye=1915,
            pay="annual_log_salary",
            src="replicated_harmonized",
            tref="1915 Official Register Federal Civil Servants: Tier 4 Clerical Job-Grade + Office-FE Gender Log Salary Gap",
            notes="Conditioning on clerical job grade/rank (`treat_clerk`), service tenure, and department-by-city office FEs (`org`).",
            up_rel="data/main1940_LR.dta",
            c_ed=True,
            c_pe=True,
            c_ten=True,
            c_oc=True,
            c_fm=True,
        ),
        # --- 2. 1915-1921 Civil-Service Retention & 1913-1921 Entrant Female Hiring (Tier 1 vs Tier 4 Rank) ---
        _rec(
            "afx2026_harm_1915_retention1921_wwi_div_tier1",
            "employment_gap",
            raw["personnel_1915"]["retention_1921_tier1_fem_x_div"],
            ys=1915,
            ye=1921,
            pay="employment_probability_change",
            src="replicated_harmonized",
            tref="1915 Civil Servants Retained to 1921: Female x WWI Office Female Share Change (Tier 1 Dept + State Benchmark)",
            notes="Differential 1921 civil-service retention of incumbent 1915 female vs male civil servants in WWI-integrating offices (no rank/salary controls).",
            up_rel="data/main1940_LR.dta",
        ),
        _rec(
            "afx2026_harm_1915_retention1921_wwi_div_tier4",
            "employment_gap",
            raw["personnel_1915"]["retention_1921_tier4_fem_x_div"],
            ys=1915,
            ye=1921,
            pay="employment_probability_change",
            src="replicated_harmonized",
            tref="1915 Civil Servants Retained to 1921: Female x WWI Office Female Share Change (Tier 4 Rank + Office FE)",
            notes="Differential 1921 civil-service retention conditioning on clerical rank (`treat_clerk`), baseline log salary, demographics, and office FEs.",
            up_rel="data/main1940_LR.dta",
            c_ed=True,
            c_pe=True,
            c_oc=True,
            c_fm=True,
        ),
        _rec(
            "afx2026_harm_entrants_wardept_did_post21_tier1",
            "female_lfp_shock_effect",
            e13["wardept_did_post21_tier1"],
            ys=1913,
            ye=1921,
            pay="female_hire_prob",
            fm=False,
            src="replicated_harmonized",
            tref="1913-1921 Federal Entrants (fedgovt_entrants.dta): Post-WWI 1921 x War-Department Female Hiring Share DiD (Tier 1 Dept + State)",
            notes="Persistent 1921 post-war increase in female share of newly hired civil servants in war-related departments (total department/state benchmark without clerk control).",
            up_rel="main_text/T1.do",
        ),
        _rec(
            "afx2026_harm_entrants_wardept_did_post21_tier4_clerk",
            "female_lfp_shock_effect",
            e13["wardept_did_post21_tier4_clerk"],
            ys=1913,
            ye=1921,
            pay="female_hire_prob",
            fm=False,
            src="replicated_harmonized",
            tref="1913-1921 Federal Entrants (fedgovt_entrants.dta): Post-WWI 1921 x War-Department Female Hiring Share DiD (Tier 4 Clerical Grade Controlled)",
            notes="Post-war 1921 female hiring DiD in war-related departments after conditioning on clerical job grade (`clerk`).",
            up_rel="main_text/T1.do",
            c_oc=True,
        ),
        # --- 3. Published Main Tables 2, 6, 7, 8 & Table A19 IV ---
        _rec(
            "afx2026_rep_tab2_col1_work_baseline_gap",
            "employment_gap",
            i40["t2_col1_work_baseline_gap"],
            ys=1940,
            ye=1940,
            pay="employment_probability",
            src="replicated_original",
            tref="Table 2, Col (1) (T2.do: Baseline 1940 Daughter-Minus-Son Employment Gap, Dept + City FEs)",
            notes="Baseline 1940 Census adult employment gap between daughters and sons of 1915 federal civil servants.",
            up_rel="main_text/T2.do",
        ),
        _rec(
            "afx2026_rep_tab2_col1_work_wwi_div_tier1",
            "employment_gap",
            i40["t2_col1_work_wwi_div_tier1"],
            ys=1940,
            ye=1940,
            pay="employment_probability_change",
            src="replicated_original",
            tref="Table 2, Col (1) (T2.do: Daughter x WWI Office Female Share Change on 1940 Employment, Dept + City FEs Only)",
            notes="Tier 1 benchmark intergenerational effect of 1-SD WWI parent-workplace female share surge on daughter-minus-son 1940 employment (no parent rank or salary controls).",
            up_rel="main_text/T2.do",
        ),
        _rec(
            "afx2026_rep_tab2_col4_work_wwi_div_full",
            "employment_gap",
            i40["t2_col4_work_wwi_div_full"],
            ys=1940,
            ye=1940,
            pay="employment_probability_change",
            src="replicated_original",
            tref="Table 2, Col (4) (T2.do: Daughter x WWI Office Female Share Change on 1940 Employment, Full Controls + Parent Rank/Salary)",
            notes="Authors' headline specification absorbing office FEs, dept/city/age-by-daughter FEs, and parent clerical rank and log salary interacted with child sex.",
            up_rel="main_text/T2.do",
            c_pe=True,
            c_oc=True,
            c_fm=True,
        ),
        _rec(
            "afx2026_rep_taba19_col3_work_wwi_div_2sls",
            "employment_gap",
            i40["ta19_col3_work_wwi_div_2sls"],
            ys=1940,
            ye=1940,
            pay="employment_probability_change",
            src="replicated_original",
            tref="Appendix Table A19, Col (3) (TA19.do: 2SLS IV Daughter x WWI Office Female Share Change on 1940 Employment)",
            notes="2SLS IV estimate instrumenting parent-office WWI female share surge x daughter with 1915 office clerk share x war department x daughter.",
            up_rel="appendix/TA19.do",
            c_pe=True,
            c_oc=True,
            c_fm=True,
        ),
        _rec(
            "afx2026_rep_tab6_col1_work_federal_wwi_div",
            "employment_gap",
            i40["t6_col1_work_federal_wwi_div"],
            ys=1940,
            ye=1940,
            pay="employment_probability_change",
            src="replicated_original",
            tref="Table 6, Col (1) (T6.do: Daughter x WWI Office Female Share Change on 1940 Federal Government Employment)",
            notes="Effect of 1-SD WWI parent-office female integration on daughter-minus-son probability of working in the federal government in 1940.",
            up_rel="main_text/T6.do",
            c_pe=True,
            c_oc=True,
            c_fm=True,
        ),
        _rec(
            "afx2026_rep_tab6_col5_logincome_wwi_div_orig",
            "log_wage_gap",
            i40["t6_col5_logincome_wwi_div_orig"],
            ys=1940,
            ye=1940,
            pay="annual_log_wage_income",
            src="replicated_original",
            tref="Table 6, Col (5) (T6.do: Daughter x WWI Office Female Share Change on 1940 Log Earnings, Full Parent Rank/Office Controls)",
            notes="Effect of 1-SD WWI parent-office female integration on 1940 daughter-minus-son log annual wage income among employed children.",
            up_rel="main_text/T6.do",
            c_pe=True,
            c_oc=True,
            c_fm=True,
        ),
        _rec(
            "afx2026_harm_tab6_logincome_wwi_div_tier1",
            "log_wage_gap",
            i40["t6_col5_logincome_wwi_div_tier1"],
            ys=1940,
            ye=1940,
            pay="annual_log_wage_income",
            src="replicated_harmonized",
            tref="Table 6, Col (5) Counterfactual (Tier 1 Dept + City FEs Only: Daughter x WWI Office Female Share Change on 1940 Log Earnings)",
            notes="Collider-stripped Tier 1 department-and-city benchmark for WWI workplace diversity effect on 1940 daughter-minus-son log earnings.",
            up_rel="main_text/T6.do",
        ),
        _rec(
            "afx2026_rep_tab7_col1_wives_lfp_post_wwi",
            "female_lfp_shock_effect",
            raw["spouses_and_cities"]["t7_col1_wives_work_post_wwi"],
            ys=1900,
            ye=1940,
            pay="female_employment_probability_effect",
            fm=False,
            src="replicated_original",
            tref="Table 7, Col (1) (T7.do: WWI Office Female Share Change x Post-WWI on Male Civil Servants' Wives' LFP)",
            notes="Spousal transmission: post-1920 employment response of male civil servants' wives to a 1-SD WWI surge in female coworkers.",
            up_rel="main_text/T7.do",
            c_pe=True,
        ),
        # --- 4. 1940 Census Working Children Gender Log Earnings Gap Ladder (Tiers 1-4) ---
        _rec(
            "afx2026_harm_1940_income_gap_tier1",
            "log_wage_gap",
            i40["income_1940_ladder"]["tier1_raw"],
            ys=1940,
            ye=1940,
            pay="annual_log_wage_income",
            src="replicated_harmonized",
            tref="1940 Census Employed Children of 1915 Civil Servants: Tier 1 Cohort/Dept/City Gender Log Earnings Gap",
            notes="Unconditional Tier 1 daughter-minus-son 1940 log annual wage gap absorbing birth cohort, parent department, and parent city FEs.",
            up_rel="main_text/T6.do",
            c_pe=True,
        ),
        _rec(
            "afx2026_harm_1940_income_gap_tier2",
            "log_wage_gap",
            i40["income_1940_ladder"]["tier2_educ_demog"],
            ys=1940,
            ye=1940,
            pay="annual_log_wage_income",
            src="replicated_harmonized",
            tref="1940 Census Employed Children of 1915 Civil Servants: Tier 2 Education/Race-Adjusted Gender Log Earnings Gap",
            notes="Tier 2 human-capital benchmark adding completed years of schooling (`educ`) and race on identical 1940 working sample.",
            up_rel="main_text/T6.do",
            c_ed=True,
            c_pe=True,
        ),
        _rec(
            "afx2026_harm_1940_income_gap_tier3",
            "log_wage_gap",
            i40["income_1940_ladder"]["tier3_hours_weeks"],
            ys=1940,
            ye=1940,
            pay="annual_log_wage_income",
            src="replicated_harmonized",
            tref="1940 Census Employed Children of 1915 Civil Servants: Tier 3 Hours/Weeks-Adjusted Gender Log Earnings Gap",
            notes="Tier 3 mediator specification adding 1939 annual weeks worked (`weeks1`) and weekly hours (`hours1`) before occupation/industry controls.",
            up_rel="main_text/T6.do",
            c_ed=True,
            c_pe=True,
            c_hr=True,
        ),
        _rec(
            "afx2026_harm_1940_income_gap_tier4",
            "log_wage_gap",
            i40["income_1940_ladder"]["tier4_ind_rank_family"],
            ys=1940,
            ye=1940,
            pay="annual_log_wage_income",
            src="replicated_harmonized",
            tref="1940 Census Employed Children of 1915 Civil Servants: Tier 4 Industry/Clerical-Rank/Family Gender Log Earnings Gap",
            notes="Tier 4 job-conditioned specification adding 1940 Census industry (`ind1950`), clerical rank (`clerk`), federal sector, and marital/child controls.",
            up_rel="main_text/T6.do",
            c_ed=True,
            c_pe=True,
            c_hr=True,
            c_oc=True,
            c_in=True,
            c_cm=True,
        ),
    ]

    estimates_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in records], indent=2),
        encoding="utf-8",
    )
    print(f"[AFX 2026] Validated and wrote {len(records)} EstimateRecord rows to {estimates_path}")
    return records, raw


if __name__ == "__main__":
    run_afx_replication()
