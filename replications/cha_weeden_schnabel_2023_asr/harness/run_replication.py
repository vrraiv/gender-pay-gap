# SPDX-License-Identifier: MIT
"""Stata-free Python replication of Cha, Weeden & Schnabel (2023, ASR).

'Is the Gender Wage Gap Really a Family Wage Gap in Disguise?'
American Sociological Review 88(6), OSF replication package https://osf.io/ujds5/.

Translates `1.data_processing.do` and `2.estimation.do` (`parent1a`, `parent1c`, `parent1d1`,
`parent1d`, `parent1e`, and Table 3 Blinder-Oaxaca family-status decompositions) onto our
local NBER CPS MORG waves (`1985`, `2000`, `2010`, `2018` [matching their 2018 SIPP reference
period!], and `2023`) for civilian non-military wage-and-salary workers aged 18-67 with real
hourly wages in [$2, $250] (2018 USD). Compares never-married childless singles against
currently married parents (plus married childless and unmarried parents) across all four
causal conditioning tiers (Tiers 1-4).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf

from gpg.paths import DATA_DIR
from gpg.schema import EstimateRecord
from gpg.stata_tools import oaxaca_blinder, read_stata_file

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))
from w2a_us_cps_ladder import PCE_2012_INDEX, _harmonize_education, _harmonize_race_wbho  # noqa: E402

STUDY_ID = "cha_weeden_schnabel_2023_asr"
STUDY_CITATION = (
    "Cha, Youngjoo, Kim A. Weeden, and Landon Schnabel (2023), "
    "'Is the Gender Wage Gap Really a Family Wage Gap in Disguise?', "
    "American Sociological Review 88(6) (OSF 2.estimation.do specification ladder on NBER CPS MORG)"
)


def load_cws_cps_wave(dta_path: Path, year: int) -> pd.DataFrame:
    """Construct Cha, Weeden & Schnabel (2023) analytic sample (ages 18-67, wage/salary, $2-$250 in 2018 USD)."""
    df, _ = read_stata_file(dta_path)
    age = pd.to_numeric(df["age"], errors="coerce")
    sex = pd.to_numeric(df["sex"], errors="coerce")
    earnwt = pd.to_numeric(df["earnwt"], errors="coerce")

    if year <= 1988:
        cls = pd.to_numeric(df["classer"], errors="coerce")
        is_ws = cls.isin([1, 2])
        public_sector = (cls == 2).astype(float)
    elif year <= 1993:
        cls = pd.to_numeric(df["classer2"], errors="coerce")
        is_ws = cls.isin([1, 2, 3, 4])
        public_sector = cls.isin([2, 3, 4]).astype(float)
    else:
        cls = pd.to_numeric(df["class94"], errors="coerce")
        if "class94p" in df.columns:
            cls = cls.fillna(pd.to_numeric(df["class94p"], errors="coerce"))
        is_ws = cls.isin([1, 2, 3, 4, 5])
        public_sector = cls.isin([1, 2, 3]).astype(float)

    uhourse = pd.to_numeric(df["uhourse"], errors="coerce")
    hourslw = (
        pd.to_numeric(df["hourslw"], errors="coerce")
        if "hourslw" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    whourse = uhourse.where((uhourse >= 1) & (uhourse <= 98), np.nan)
    whourse = whourse.fillna(hourslw.where((hourslw >= 1) & (hourslw <= 98), np.nan))

    # Weekly hours categories matching `uhoursecat1/2/3` in `2.estimation.do`:
    # 1 = part-time (<35 hrs), 2 = standard full-time (35-49 hrs, omitted base), 3 = overwork (50+ hrs)
    uhoursecat = pd.Series(2, index=df.index, dtype=int)
    uhoursecat.loc[whourse < 35] = 1
    uhoursecat.loc[whourse >= 50] = 3

    earnwke = pd.to_numeric(df["earnwke"], errors="coerce")
    tc_thresh = 999.0 if year <= 1988 else (1923.0 if year <= 1997 else 2884.0)
    earnwke_tc = np.where(earnwke >= tc_thresh, earnwke * 1.4, earnwke)

    earnhre = pd.to_numeric(df["earnhre"], errors="coerce")
    paidhr_col = (
        "paidhre" if "paidhre" in df.columns else ("paidhr" if "paidhr" in df.columns else None)
    )
    paid_hourly = (
        (pd.to_numeric(df[paidhr_col], errors="coerce") == 1)
        if paidhr_col
        else pd.Series(False, index=df.index)
    )
    hrwage = pd.Series(
        np.where(paid_hourly & (earnhre > 0), earnhre / 100.0, earnwke_tc / whourse),
        index=df.index,
        dtype=float,
    )

    # Scale $2 and $250 hourly bounds in 2018 USD (`2.estimation.do` lines 59-64, 134)
    scale_2018 = PCE_2012_INDEX[year] / PCE_2012_INDEX[2018]
    min_w = 2.0 * scale_2018
    max_w = 250.0 * scale_2018

    _, educ_cat = _harmonize_education(df, year)
    wbho = _harmonize_race_wbho(df, year)

    # Marital status matching `1.data_processing.do`: 1=never married, 2=currently married, 3=formerly married
    mar_raw = pd.to_numeric(df["marital"], errors="coerce")
    ms = pd.Series(np.nan, index=df.index, dtype=float)
    ms.loc[mar_raw == 7] = 1.0  # never married
    ms.loc[mar_raw.isin([1, 2, 3])] = 2.0  # currently married
    ms.loc[mar_raw.isin([4, 5, 6])] = 3.0  # widowed / divorced / separated

    # Parental status: coresident own children (`ownchild > 0`, with `chldpres` fallback in 1985 non-family units)
    ownchild = pd.to_numeric(df["ownchild"], errors="coerce")
    if year == 1985 and "chldpres" in df.columns:
        chp = pd.to_numeric(df["chldpres"], errors="coerce")
        ownchild = ownchild.fillna(
            pd.Series(np.where(chp.isin([0, 1]), 0.0, np.nan), index=df.index)
        )
    parent = (ownchild >= 1).astype(float)
    parent.loc[ownchild.isna()] = np.nan

    state_col = "stfips" if "stfips" in df.columns else "state"
    state_id = pd.to_numeric(df[state_col], errors="coerce")
    smsa_col = "smsastat" if "smsastat" in df.columns else None
    metro = (
        (pd.to_numeric(df[smsa_col], errors="coerce") == 1).astype(float)
        if smsa_col
        else pd.Series(1.0, index=df.index)
    )

    for oc in ("occ18", "occ2012", "occ00", "occ80", "occ70"):
        if oc in df.columns:
            occ_col = oc
            break
    occ_id = pd.to_numeric(df[occ_col], errors="coerce")
    not_military = (occ_id != 905) if occ_col == "occ80" else (occ_id < 9800)

    umme = pd.to_numeric(df["unionmme"], errors="coerce")
    ucov = pd.to_numeric(df["unioncov"], errors="coerce")
    union_valid = umme.isin([1, 2])
    union_ind = ((umme == 1) | (ucov == 1)).astype(float)

    keep = (
        age.between(18, 67)
        & sex.isin([1, 2])
        & is_ws
        & not_military
        & (earnwt > 0)
        & (whourse >= 1)
        & (hrwage > min_w)
        & (hrwage <= max_w)
        & educ_cat.notna()
        & ms.notna()
        & parent.notna()
        & state_id.notna()
        & occ_id.notna()
        & union_valid
    )

    age_k = age.loc[keep].to_numpy(float)
    ms_k = ms.loc[keep].astype(int).to_numpy()
    par_k = parent.loc[keep].astype(int).to_numpy()

    # Family status group: 1=NM childless, 2=CM childless, 3=FM childless, 4=NM parent, 5=CM parent, 6=FM parent
    fam_grp = np.where(par_k == 0, ms_k, ms_k + 3)

    return pd.DataFrame(
        {
            "year": year,
            "lnearnhre": np.log(hrwage.loc[keep].to_numpy(float)),
            "female": (sex.loc[keep] == 2).astype(int).to_numpy(),
            "earnwt": earnwt.loc[keep].to_numpy(float),
            "age": age_k,
            "agesq": (age_k**2) / 100.0,
            "educcat": educ_cat.loc[keep].astype(int).to_numpy(),
            "wbho": wbho.loc[keep].astype(int).to_numpy(),
            "ms": ms_k,
            "parent": par_k,
            "fam_grp": fam_grp,
            "uhoursecat": uhoursecat.loc[keep].to_numpy(int),
            "public_sector": public_sector.loc[keep].to_numpy(float),
            "metro": metro.loc[keep].to_numpy(float),
            "union": union_ind.loc[keep].to_numpy(float),
            "state_id": state_id.loc[keep].astype(int).to_numpy(),
            "occ_id": occ_id.loc[keep].astype(int).to_numpy(),
        }
    )


def run_cws_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    waves = [1985, 2000, 2010, 2018, 2023]
    records: list[EstimateRecord] = []
    diagnostics: dict[str, Any] = {}

    family_subgroups = [
        (1, "nm_childless", "never-married childless workers"),
        (2, "cm_childless", "currently married childless workers"),
        (5, "cm_parents", "currently married parents (coresident own children <18)"),
        (4, "nm_parents", "never-married parents (coresident own children <18)"),
    ]

    for year in waves:
        dta_path = DATA_DIR / "raw" / "cps_morg" / f"morg{year}.dta"
        fpath_posix = dta_path.resolve().as_posix()
        df = load_cws_cps_wave(dta_path, year)
        diagnostics[str(year)] = {"n_total": int(len(df)), "subgroups": {}, "oaxaca_table3": {}}

        # 1. Overall sample Tier 1 raw (`parent1a` in `2.estimation.do`)
        m_all_t1 = pf.feols("lnearnhre ~ female", data=df, weights="earnwt", vcov="hetero")
        records.append(
            EstimateRecord(
                estimate_id=f"cws_2023_cps{year}_all_t1_raw",
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="harmonized_replication",
                estimand_family="log_wage_gap",
                effect_size=round(float(m_all_t1.coef()["female"]), 6),
                std_error=round(float(m_all_t1.se()["female"]), 6),
                sample_size=int(m_all_t1._N),
                country="United States",
                year_start=year,
                year_end=year,
                pay_concept="hourly_log_wage",
                female_minus_male_sign=True,
                decomposition_reference="ols_pooled",
                source_type="replicated_harmonized",
                table_ref="replications/cha_weeden_schnabel_2023_asr/harness/run_replication.py",
                notes=f"Cha, Weeden & Schnabel (2023) `parent1a` Tier 1 unconditional log hourly wage gap across all wage-and-salary workers aged 18-67 (CPS MORG {year}).",
                provenance={
                    "paper_id": STUDY_ID,
                    "file_path": fpath_posix,
                    "source_type": "supplement_table",
                    "target_text": f"Computed cws_2023_cps{year}_all_t1_raw on {dta_path.name} translating 2.estimation.do",
                },
            )
        )

        # 2. Family-status subgroups across Tiers 1, 2, 3, and 4 (`parent1c`, `parent1d1`, `parent1d`, `parent1e`)
        # For 2018 (exact match to 2018 SIPP benchmark year) and 2023 & 1985, run all 4 family groups;
        # for 2000 and 2010, focus on the two flagship comparison groups (`nm_childless` vs `cm_parents`)!
        active_groups = (
            family_subgroups
            if year in (1985, 2018, 2023)
            else [family_subgroups[0], family_subgroups[2]]
        )

        for grp_code, grp_slug, grp_desc in active_groups:
            sub = df[df["fam_grp"] == grp_code].copy()
            if len(sub) < 200 or sub["female"].nunique() < 2:
                continue

            # Tier 1 (`parent1c` cell contrast): unconditional gap within family status
            m1 = pf.feols("lnearnhre ~ female", data=sub, weights="earnwt", vcov="hetero")
            # Tier 2 (`parent1d1`): + age, age^2, race/ethnicity, 5 education categories, state FE
            m2 = pf.feols(
                "lnearnhre ~ female + age + agesq + C(wbho) + C(educcat) | state_id",
                data=sub,
                weights="earnwt",
                vcov="hetero",
            )
            # Tier 3: + weekly hours categories (<35, 35-49, 50+) without occupation/union/sector
            m3 = pf.feols(
                "lnearnhre ~ female + age + agesq + C(wbho) + C(educcat) + C(uhoursecat) | state_id",
                data=sub,
                weights="earnwt",
                vcov="hetero",
            )
            # Tier 4 (`parent1e`): + public sector, metro, union coverage, and detailed Census occupation FE
            m4 = pf.feols(
                "lnearnhre ~ female + age + agesq + C(wbho) + C(educcat) + C(uhoursecat) + public_sector + metro + union | state_id + occ_id",
                data=sub,
                weights="earnwt",
                vcov="hetero",
            )

            diagnostics[str(year)]["subgroups"][grp_slug] = {
                "n_obs": int(m1._N),
                "t1_raw": round(float(m1.coef()["female"]), 5),
                "t2_humcap": round(float(m2.coef()["female"]), 5),
                "t3_hours": round(float(m3.coef()["female"]), 5),
                "t4_occ_union": round(float(m4.coef()["female"]), 5),
            }

            ladder = [
                (
                    f"cws_2023_cps{year}_{grp_slug}_t1_raw",
                    m1,
                    dict(controls_children_marital=True),
                    f"Tier 1 unconditional log hourly wage gap among {grp_desc} (`parent1c`, CPS MORG {year}, ages 18-67).",
                ),
                (
                    f"cws_2023_cps{year}_{grp_slug}_t2_humcap",
                    m2,
                    dict(
                        controls_education=True,
                        controls_potential_exp=True,
                        controls_children_marital=True,
                    ),
                    f"Tier 2 schooling-and-age-adjusted log hourly wage gap among {grp_desc} (`parent1d1`: age, age^2, 5 education tiers, race, state FE; CPS MORG {year}).",
                ),
                (
                    f"cws_2023_cps{year}_{grp_slug}_t3_hours",
                    m3,
                    dict(
                        controls_education=True,
                        controls_potential_exp=True,
                        controls_hours=True,
                        controls_children_marital=True,
                    ),
                    f"Tier 3 hours-adjusted log hourly wage gap among {grp_desc} adding `<35 / 35-49 / 50+` weekly hours categories (CPS MORG {year}).",
                ),
                (
                    f"cws_2023_cps{year}_{grp_slug}_t4_full_occ",
                    m4,
                    dict(
                        controls_education=True,
                        controls_potential_exp=True,
                        controls_hours=True,
                        controls_occupation=True,
                        controls_union=True,
                        controls_children_marital=True,
                    ),
                    f"Tier 4 full-control log hourly wage gap among {grp_desc} (`parent1e`: adding public sector, metro, union, and detailed Census occupation FE; CPS MORG {year}).",
                ),
            ]

            for eid, mod, flags, note_txt in ladder:
                # Note: For Tier 1 subgroup raw gap, set controls_children_marital=False on `nm_childless`?
                # Wait: stratifying on marital & parental status conditions on marital/children status!
                # Keep controls_children_marital=True on family-stratified subgroups so meta-regression codes it accurately,
                # while `cws_2023_cps{year}_all_t1_raw` above has controls_children_marital=False (pure Tier 1)!
                records.append(
                    EstimateRecord(
                        estimate_id=eid,
                        study_id=STUDY_ID,
                        study_citation=STUDY_CITATION,
                        publication_status="harmonized_replication",
                        estimand_family="log_wage_gap",
                        effect_size=round(float(mod.coef()["female"]), 6),
                        std_error=round(float(mod.se()["female"]), 6),
                        sample_size=int(mod._N),
                        country="United States",
                        year_start=year,
                        year_end=year,
                        pay_concept="hourly_log_wage",
                        female_minus_male_sign=True,
                        decomposition_reference="ols_family_subgroup",
                        source_type="replicated_harmonized",
                        table_ref="replications/cha_weeden_schnabel_2023_asr/harness/run_replication.py",
                        notes=note_txt,
                        provenance={
                            "paper_id": STUDY_ID,
                            "file_path": fpath_posix,
                            "source_type": "supplement_table",
                            "target_text": f"Computed {eid} on {dta_path.name} translating Cha, Weeden & Schnabel (2023) 2.estimation.do",
                        },
                        **flags,
                    )
                )

        # 3. Table 3 Blinder-Oaxaca family-status wage decomposition on 2018 (exact SIPP year) & 1985 & 2023
        if year in (1985, 2018, 2023):
            ob_work = df[
                [
                    "lnearnhre",
                    "female",
                    "earnwt",
                    "parent",
                    "age",
                    "agesq",
                    "public_sector",
                    "metro",
                    "union",
                ]
            ].copy()
            ob_work["ms_married"] = (df["ms"] == 2).astype(float)
            ob_work["ms_former"] = (df["ms"] == 3).astype(float)
            ob_work["par_x_married"] = ob_work["parent"] * ob_work["ms_married"]
            ob_work["par_x_former"] = ob_work["parent"] * ob_work["ms_former"]
            ob_work["hrs_pt"] = (df["uhoursecat"] == 1).astype(float)
            ob_work["hrs_over"] = (df["uhoursecat"] == 3).astype(float)

            is_f = df["female"].to_numpy() == 1
            extra_covs: list[str] = []
            for col, pref in (("educcat", "ed"), ("wbho", "rc"), ("state_id", "st")):
                dm = pd.get_dummies(df[col], prefix=pref, drop_first=True, dtype=float)
                for c in dm.columns:
                    if dm[c].to_numpy()[is_f].sum() >= 10 and dm[c].to_numpy()[~is_f].sum() >= 10:
                        ob_work[c] = dm[c].to_numpy(float)
                        extra_covs.append(c)

            fam_vars = ["parent", "ms_married", "ms_former", "par_x_married", "par_x_former"]
            ob_m1 = oaxaca_blinder(
                ob_work,
                outcome="lnearnhre",
                group_col="female",
                covariates=fam_vars,
                group_a_val=0,
                group_b_val=1,
                reference="group_b",
                weight_col="earnwt",
            )
            m2_vars = [
                *fam_vars,
                "age",
                "agesq",
                "hrs_pt",
                "hrs_over",
                "public_sector",
                "metro",
                "union",
                *extra_covs,
            ]
            ob_m2 = oaxaca_blinder(
                ob_work,
                outcome="lnearnhre",
                group_col="female",
                covariates=m2_vars,
                group_a_val=0,
                group_b_val=1,
                reference="group_b",
                weight_col="earnwt",
            )

            fam_slope_share_m1 = sum(ob_m1.covariate_unexplained[k] for k in fam_vars) / max(
                ob_m1.raw_diff, 1e-8
            )
            fam_slope_share_m2 = sum(ob_m2.covariate_unexplained[k] for k in fam_vars) / max(
                ob_m2.raw_diff, 1e-8
            )

            diagnostics[str(year)]["oaxaca_table3"] = {
                "raw_diff_m_minus_f": round(ob_m1.raw_diff, 5),
                "model1_family_slopes_share_of_total_gap": round(float(fam_slope_share_m1), 4),
                "model2_family_slopes_share_of_total_gap": round(float(fam_slope_share_m2), 4),
                "model2_unexplained_f_minus_m": round(-ob_m2.unexplained, 5),
            }

            records.append(
                EstimateRecord(
                    estimate_id=f"cws_2023_cps{year}_table3_m2_oaxaca_unexp",
                    study_id=STUDY_ID,
                    study_citation=STUDY_CITATION,
                    publication_status="harmonized_replication",
                    estimand_family="log_wage_gap",
                    effect_size=round(-ob_m2.unexplained, 6),
                    std_error=round(ob_m2.unexplained_se, 6),
                    sample_size=ob_m2.n_total,
                    country="United States",
                    year_start=year,
                    year_end=year,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    controls_union=True,
                    controls_children_marital=True,
                    decomposition_reference="female_coefficients",
                    source_type="replicated_harmonized",
                    table_ref="replications/cha_weeden_schnabel_2023_asr/harness/run_replication.py",
                    notes=(
                        f"Cha, Weeden & Schnabel (2023) Table 3 Model 2 Blinder-Oaxaca unexplained log hourly wage gap "
                        f"(differential returns to parenthood & marriage account for {fam_slope_share_m2 * 100:.1f}% of the total gender gap in {year}; negated to female-minus-male)."
                    ),
                    provenance={
                        "paper_id": STUDY_ID,
                        "file_path": fpath_posix,
                        "source_type": "supplement_table",
                        "target_text": f"Computed Table 3 Model 2 Oaxaca family-status decomposition on {dta_path.name}",
                    },
                )
            )

    out_dir = Path(__file__).resolve().parent
    (out_dir / "results.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    (out_dir / "estimates.json").write_text(
        json.dumps([r.model_dump() for r in records], indent=2), encoding="utf-8"
    )
    return records, diagnostics


if __name__ == "__main__":
    recs, diag = run_cws_replication()
    print(f"Cha, Weeden & Schnabel (2023): generated {len(recs)} EstimateRecord rows.")
    print(json.dumps(diag, indent=2))
