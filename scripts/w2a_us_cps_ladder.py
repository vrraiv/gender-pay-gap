# SPDX-License-Identifier: MIT
"""45-Year Harmonized U.S. CPS MORG Specification Ladder & FFL RIF Quantile Evolution (1979-2023).

Estimates the Blau & Kahn (2017, JEL) 4-step gender log hourly wage specification ladder across
all 17 NBER CPS Merged Outgoing Rotation Group waves staged in `data/raw/cps_morg/` (1979-2023),
handling the 1992 CPS education coding switch (`gradeat`/`gradecp` vs `grade92`, Jaeger 1997),
topcode adjustments (Lemieux 2006), Blinder-Oaxaca decompositions (`gpg.stata_tools.oaxaca_blinder`),
and Firpo-Fortin-Lemieux (2009) unconditional quantile RIF regressions (`gpg.stata_tools.rif_quantile`
at p10, p50, and p90) on benchmark waves (1980, 1990, 2000, 2010, 2023).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf

from gpg.paths import DATA_DIR
from gpg.schema import EstimateRecord
from gpg.stata_tools import oaxaca_blinder, read_stata_file, rif_quantile

# BEA Personal Consumption Expenditures (PCE) price index (2012 = 100) used solely
# to scale Lemieux (2006) real outlier bounds ($1 to $100 in 1979 purchasing power).
PCE_2012_INDEX: dict[int, float] = {
    1979: 37.251,
    1980: 41.262,
    1985: 53.754,
    1990: 64.712,
    1995: 73.111,
    2000: 79.136,
    2005: 87.504,
    2010: 96.166,
    2015: 103.045,
    2016: 104.121,
    2017: 105.984,
    2018: 108.239,
    2019: 109.851,
    2020: 111.156,
    2021: 115.800,
    2022: 123.300,
    2023: 128.000,
}

GRADE92_YEARS_MAP: dict[int, float] = {
    31: 0.0,
    32: 2.5,
    33: 5.5,
    34: 7.5,
    35: 9.0,
    36: 10.0,
    37: 11.0,
    38: 11.5,
    39: 12.0,
    40: 13.0,
    41: 14.0,
    42: 14.0,
    43: 16.0,
    44: 18.0,
    45: 20.0,
    46: 20.0,
}

BENCHMARK_RIF_YEARS = {1980, 1990, 2000, 2010, 2023}


def _harmonize_education(df: pd.DataFrame, year: int) -> tuple[pd.Series, pd.Series]:
    """Harmonize pre-1992 (`gradeat`/`gradecp`) and 1992+ (`grade92`) CPS education (Jaeger 1997)."""
    if year <= 1991:
        gradeat = pd.to_numeric(df["gradeat"], errors="coerce")
        gradecp = pd.to_numeric(df["gradecp"], errors="coerce")
        educ_years = (gradeat - np.where(gradecp == 2, 1.0, 0.0)).clip(lower=0.0)

        educ_cat = pd.Series(np.nan, index=df.index, dtype=float)
        educ_cat.loc[educ_years < 12] = 1.0  # Less than HS diploma
        educ_cat.loc[(gradeat == 12) & (gradecp == 1)] = 2.0  # HS graduate
        educ_cat.loc[((gradeat >= 13) & (gradeat <= 15)) | ((gradeat == 16) & (gradecp == 2))] = 3.0
        educ_cat.loc[((gradeat == 16) & (gradecp == 1)) | (gradeat == 17)] = 4.0  # BA
        educ_cat.loc[gradeat >= 18] = 5.0  # Advanced degree
    else:
        g92 = pd.to_numeric(df["grade92"], errors="coerce")
        educ_years = g92.map(GRADE92_YEARS_MAP)

        educ_cat = pd.Series(np.nan, index=df.index, dtype=float)
        educ_cat.loc[(g92 >= 31) & (g92 <= 38)] = 1.0  # Less than HS (incl. 12th no diploma)
        educ_cat.loc[g92 == 39] = 2.0  # HS diploma or GED
        educ_cat.loc[(g92 >= 40) & (g92 <= 42)] = 3.0  # Some college / Associate
        educ_cat.loc[g92 == 43] = 4.0  # Bachelor's degree
        educ_cat.loc[(g92 >= 44) & (g92 <= 46)] = 5.0  # Master's, professional, doctorate
    return educ_years, educ_cat


def _harmonize_race_wbho(df: pd.DataFrame, year: int) -> pd.Series:
    """Construct 4-category race/ethnicity (`1=White NH, 2=Black NH, 3=Hispanic, 4=Other NH`)."""
    race = pd.to_numeric(df["race"], errors="coerce")
    ethnic = (
        pd.to_numeric(df["ethnic"], errors="coerce")
        if "ethnic" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    wbho = pd.Series(4, index=df.index, dtype=int)
    wbho.loc[race == 1] = 1
    if year <= 2002:
        wbho.loc[race == 2] = 2
        hisp = (ethnic >= 1) & (ethnic <= 7)
    elif year <= 2013:
        black_codes = {2, 6, 10, 11, 12, 15, 16, 17, 18, 19, 22, 23}
        wbho.loc[race.isin(black_codes)] = 2
        hisp = (ethnic >= 1) & (ethnic <= 5)
    else:
        black_codes = {2, 6, 10, 11, 12, 16, 17, 18, 22, 23}
        wbho.loc[race.isin(black_codes)] = 2
        hisp = (ethnic >= 1) & (ethnic <= 8)
    wbho.loc[hisp] = 3
    return wbho


def load_harmonized_cps_wave(dta_path: Path, year: int) -> pd.DataFrame:
    """Load and harmonize a single NBER CPS MORG wave into a clean analysis DataFrame."""
    df, _ = read_stata_file(dta_path)

    age = pd.to_numeric(df["age"], errors="coerce")
    sex = pd.to_numeric(df["sex"], errors="coerce")
    earnwt = pd.to_numeric(df["earnwt"], errors="coerce")

    # Class of worker: keep private & public wage-and-salary workers (exclude self-employed)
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

    # Usual weekly hours (`uhourse`, falling back to `hourslw` when missing or -4 "hours vary")
    uhourse = pd.to_numeric(df["uhourse"], errors="coerce")
    hourslw = (
        pd.to_numeric(df["hourslw"], errors="coerce")
        if "hourslw" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    whourse = uhourse.where((uhourse >= 1) & (uhourse <= 98), np.nan)
    whourse = whourse.fillna(hourslw.where((hourslw >= 1) & (hourslw <= 98), np.nan))

    # Topcode-adjusted weekly earnings & direct hourly rate for hourly workers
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
    hrwage = np.where(paid_hourly & (earnhre > 0), earnhre / 100.0, earnwke_tc / whourse)
    hrwage_s = pd.Series(hrwage, index=df.index, dtype=float)

    ratio_1979 = PCE_2012_INDEX[year] / PCE_2012_INDEX[1979]
    min_wage = 1.0 * ratio_1979
    max_wage = 100.0 * ratio_1979

    educ_years, educ_cat = _harmonize_education(df, year)
    pot_exp = (age - educ_years - 6.0).clip(lower=0.0)
    pot_exp_sq = (pot_exp**2) / 100.0
    wbho = _harmonize_race_wbho(df, year)

    marital_raw = pd.to_numeric(df["marital"], errors="coerce")
    marital_cat = pd.Series(np.nan, index=df.index, dtype=float)
    marital_cat.loc[marital_raw.isin([1, 2, 3])] = 1.0  # Married
    marital_cat.loc[marital_raw.isin([4, 5, 6])] = 2.0  # Widowed / divorced / separated
    marital_cat.loc[marital_raw == 7] = 3.0  # Never married

    state_col = "stfips" if "stfips" in df.columns else "state"
    state_id = pd.to_numeric(df[state_col], errors="coerce")

    # Detailed 3/4-digit occupation & industry codes + 2-digit major groupings
    for oc in ("occ18", "occ2012", "occ00", "occ80", "occ70"):
        if oc in df.columns:
            occ_col = oc
            break
    for ic in ("ind17", "ind02", "ind80", "ind70"):
        if ic in df.columns:
            ind_col = ic
            break
    for doc in ("docc00", "docc80", "docc70"):
        if doc in df.columns:
            docc_col = doc
            break
    for dic in ("dind02", "dind"):
        if dic in df.columns:
            dind_col = dic
            break

    occ_id = pd.to_numeric(df[occ_col], errors="coerce")
    ind_id = pd.to_numeric(df[ind_col], errors="coerce")
    docc_id = pd.to_numeric(df[docc_col], errors="coerce")
    dind_id = pd.to_numeric(df[dind_col], errors="coerce")

    # Exclude armed forces occupation codes
    not_military = pd.Series(True, index=df.index)
    if occ_col == "occ80":
        not_military = occ_id != 905
    elif occ_col in ("occ00", "occ2012", "occ18"):
        not_military = occ_id < 9800

    has_union_var = "unionmme" in df.columns
    if has_union_var:
        umme = pd.to_numeric(df["unionmme"], errors="coerce")
        ucov = (
            pd.to_numeric(df["unioncov"], errors="coerce")
            if "unioncov" in df.columns
            else pd.Series(2, index=df.index)
        )
        union_valid = umme.isin([1, 2])
        union_cov = ((umme == 1) | (ucov == 1)).astype(float)
    else:
        union_valid = pd.Series(True, index=df.index)
        union_cov = pd.Series(0.0, index=df.index)

    keep = (
        age.between(25, 64)
        & sex.isin([1, 2])
        & is_ws
        & not_military
        & (earnwt > 0)
        & (whourse >= 1)
        & (hrwage_s >= min_wage)
        & (hrwage_s <= max_wage)
        & educ_years.notna()
        & educ_cat.notna()
        & marital_cat.notna()
        & state_id.notna()
        & occ_id.notna()
        & ind_id.notna()
        & docc_id.notna()
        & dind_id.notna()
        & union_valid
    )

    out = pd.DataFrame(
        {
            "year": year,
            "ln_hrwage": np.log(hrwage_s.loc[keep].to_numpy(dtype=float)),
            "female": (sex.loc[keep] == 2).astype(int).to_numpy(),
            "earnwt": earnwt.loc[keep].to_numpy(dtype=float),
            "educ_years": educ_years.loc[keep].to_numpy(dtype=float),
            "educ_cat": educ_cat.loc[keep].astype(int).to_numpy(),
            "pot_exp": pot_exp.loc[keep].to_numpy(dtype=float),
            "pot_exp_sq": pot_exp_sq.loc[keep].to_numpy(dtype=float),
            "wbho": wbho.loc[keep].astype(int).to_numpy(),
            "fulltime": (whourse.loc[keep] >= 35).astype(float).to_numpy(),
            "ln_hours": np.log(whourse.loc[keep].to_numpy(dtype=float)),
            "marital_cat": marital_cat.loc[keep].astype(int).to_numpy(),
            "public_sector": public_sector.loc[keep].to_numpy(dtype=float),
            "union_cov": union_cov.loc[keep].to_numpy(dtype=float),
            "has_union": int(has_union_var),
            "state_id": state_id.loc[keep].astype(int).to_numpy(),
            "occ_id": occ_id.loc[keep].astype(int).to_numpy(),
            "ind_id": ind_id.loc[keep].astype(int).to_numpy(),
            "docc_id": docc_id.loc[keep].astype(int).to_numpy(),
            "dind_id": dind_id.loc[keep].astype(int).to_numpy(),
        }
    )
    return out


def _build_oaxaca_design(df: pd.DataFrame, include_union: bool) -> tuple[pd.DataFrame, list[str]]:
    """Expand categorical variables into clean dummy columns safe for group-specific WLS."""
    work = df[
        [
            "ln_hrwage",
            "female",
            "earnwt",
            "educ_years",
            "pot_exp",
            "pot_exp_sq",
            "fulltime",
            "ln_hours",
            "public_sector",
            "union_cov",
        ]
    ].copy()
    base_covs = ["educ_years", "pot_exp", "pot_exp_sq", "fulltime", "ln_hours", "public_sector"]
    if include_union:
        base_covs.append("union_cov")

    dummy_frames = [work]
    dummy_cols: list[str] = []
    for col, prefix in (
        ("educ_cat", "ed"),
        ("wbho", "race"),
        ("marital_cat", "mar"),
        ("state_id", "st"),
        ("docc_id", "docc"),
        ("dind_id", "dind"),
    ):
        dmat = pd.get_dummies(df[col], prefix=prefix, drop_first=True, dtype=float)
        # Retain dummy columns that have positive support in both male and female subsamples
        is_f = df["female"].to_numpy() == 1
        keep_dcols = [
            c
            for c in dmat.columns
            if (dmat[c].to_numpy()[is_f].sum() >= 5) and (dmat[c].to_numpy()[~is_f].sum() >= 5)
        ]
        if keep_dcols:
            dummy_frames.append(dmat[keep_dcols])
            dummy_cols.extend(keep_dcols)

    full_df = pd.concat(dummy_frames, axis=1)
    return full_df, base_covs + dummy_cols


def run_cps_morg_ladder() -> tuple[list[EstimateRecord], list[dict[str, Any]]]:
    """Run the 45-year CPS MORG specification ladder and benchmark RIF quantile estimates."""
    cps_dir = DATA_DIR / "raw" / "cps_morg"
    dta_files = sorted(cps_dir.glob("morg*.dta"))
    if not dta_files:
        raise FileNotFoundError(f"No CPS MORG .dta files found in {cps_dir}")

    records: list[EstimateRecord] = []
    wave_summaries: list[dict[str, Any]] = []

    for dta_path in dta_files:
        year = int(dta_path.stem.replace("morg", ""))
        df = load_harmonized_cps_wave(dta_path, year)
        has_union = bool(df["has_union"].iloc[0] == 1)
        fpath_posix = dta_path.resolve().as_posix()

        # Step 1: Raw WLS log hourly wage gap
        m1 = pf.feols("ln_hrwage ~ female", data=df, weights="earnwt", vcov="hetero")
        b1, se1, n1 = float(m1.coef()["female"]), float(m1.se()["female"]), int(m1._N)

        # Step 2: + Human capital (education, quadratic potential experience, race/ethnicity, state FE)
        m2 = pf.feols(
            "ln_hrwage ~ female + educ_years + C(educ_cat) + pot_exp + pot_exp_sq + C(wbho) | state_id",
            data=df,
            weights="earnwt",
            vcov="hetero",
        )
        b2, se2, n2 = float(m2.coef()["female"]), float(m2.se()["female"]), int(m2._N)

        # Step 3: + Detailed Occupation & Industry FE + full-time & log hours controls
        m3 = pf.feols(
            "ln_hrwage ~ female + educ_years + C(educ_cat) + pot_exp + pot_exp_sq + C(wbho) "
            "+ fulltime + ln_hours | state_id + occ_id + ind_id",
            data=df,
            weights="earnwt",
            vcov="hetero",
        )
        b3, se3, n3 = float(m3.coef()["female"]), float(m3.se()["female"]), int(m3._N)

        # Step 4a: + Union coverage (1985+), marital status, and public-sector indicator
        union_term = " + union_cov" if has_union else ""
        f_step4 = (
            "ln_hrwage ~ female + educ_years + C(educ_cat) + pot_exp + pot_exp_sq + C(wbho) "
            f"+ fulltime + ln_hours + C(marital_cat) + public_sector{union_term} "
            "| state_id + occ_id + ind_id"
        )
        m4 = pf.feols(f_step4, data=df, weights="earnwt", vcov="hetero")
        b4, se4, n4 = float(m4.coef()["female"]), float(m4.se()["female"]), int(m4._N)

        # Step 4b: Twofold Blinder-Oaxaca (`reference="pooled"`, female minus male)
        ob_df, ob_covs = _build_oaxaca_design(df, include_union=has_union)
        ob_pool = oaxaca_blinder(
            ob_df,
            outcome="ln_hrwage",
            group_col="female",
            covariates=ob_covs,
            group_a_val=1,
            group_b_val=0,
            reference="pooled",
            weight_col="earnwt",
        )

        common_prov = {
            "paper_id": "blau_kahn_2017",
            "file_path": fpath_posix,
            "source_type": "supplement_table",
        }

        spec_rows = [
            (
                f"cps_morg_{year}_step1_raw",
                b1,
                se1,
                n1,
                dict(
                    controls_education=False,
                    controls_potential_exp=False,
                    controls_hours=False,
                    controls_occupation=False,
                    controls_industry=False,
                    controls_union=False,
                    controls_children_marital=False,
                    decomposition_reference="ols_pooled",
                ),
                f"Step 1 raw WLS log hourly wage gap on civilian wage-and-salary workers aged 25-64 (CPS MORG {year}, earnwt-weighted, HC1 SE).",
            ),
            (
                f"cps_morg_{year}_step2_humcap",
                b2,
                se2,
                n2,
                dict(
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=False,
                    controls_occupation=False,
                    controls_industry=False,
                    controls_union=False,
                    controls_children_marital=False,
                    decomposition_reference="ols_pooled",
                ),
                f"Step 2 human-capital WLS log hourly wage gap controlling for harmonized Jaeger (1997) schooling, quadratic potential experience, race/ethnicity, and 51 state FE (CPS MORG {year}).",
            ),
            (
                f"cps_morg_{year}_step3_occ_ind",
                b3,
                se3,
                n3,
                dict(
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    controls_occupation=True,
                    controls_industry=True,
                    controls_union=False,
                    controls_children_marital=False,
                    decomposition_reference="ols_pooled",
                ),
                f"Step 3 WLS log hourly wage gap adding detailed Census occupation and industry FE plus full-time and log usual weekly hours controls (CPS MORG {year}).",
            ),
            (
                f"cps_morg_{year}_step4_full_fe",
                b4,
                se4,
                n4,
                dict(
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    controls_occupation=True,
                    controls_industry=True,
                    controls_union=has_union,
                    controls_children_marital=True,
                    decomposition_reference="ols_pooled",
                ),
                (
                    "Step 4 full-controls WLS log hourly wage gap adding marital status, public sector"
                    + (
                        ", and union membership/coverage"
                        if has_union
                        else " (CPS ORG union question begins 1983)"
                    )
                    + f" with state, detailed occupation, and industry FE (CPS MORG {year})."
                ),
            ),
            (
                f"cps_morg_{year}_step4_oaxaca_pooled",
                ob_pool.unexplained,
                ob_pool.unexplained_se,
                ob_pool.n_total,
                dict(
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    controls_occupation=True,
                    controls_industry=True,
                    controls_union=has_union,
                    controls_children_marital=True,
                    decomposition_reference="pooled",
                ),
                (
                    f"Step 4 Blinder-Oaxaca pooled unexplained log hourly wage gap (raw={ob_pool.raw_diff:.4f}, "
                    f"explained={ob_pool.explained:.4f}, unexplained={ob_pool.unexplained:.4f}; major occupation & industry FE, CPS MORG {year})."
                ),
            ),
        ]

        for eid, eff, se, n_obs, flags, note_txt in spec_rows:
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    study_id="blau_kahn_2017",
                    study_citation=f"Harmonized NBER CPS MORG {year} replication (Blau & Kahn 2017 JEL specification ladder)",
                    publication_status="harmonized_replication",
                    estimand_family="log_wage_gap",
                    effect_size=round(eff, 6),
                    std_error=round(se, 6),
                    sample_size=n_obs,
                    country="United States",
                    year_start=year,
                    year_end=year,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    source_type="replicated_harmonized",
                    table_ref="scripts/w2a_us_cps_ladder.py",
                    notes=note_txt,
                    provenance={
                        **common_prov,
                        "target_text": f"Computed {eid} on {dta_path.name} via scripts/w2a_us_cps_ladder.py",
                    },
                    **flags,
                )
            )

        wave_info: dict[str, Any] = {
            "year": year,
            "n_obs": n1,
            "step1_raw": round(b1, 5),
            "step1_se": round(se1, 5),
            "step2_humcap": round(b2, 5),
            "step2_se": round(se2, 5),
            "step3_occ_ind": round(b3, 5),
            "step3_se": round(se3, 5),
            "step4_full_fe": round(b4, 5),
            "step4_se": round(se4, 5),
            "oaxaca_pooled_explained": round(ob_pool.explained, 5),
            "oaxaca_pooled_unexplained": round(ob_pool.unexplained, 5),
            "oaxaca_pooled_unexplained_se": round(ob_pool.unexplained_se, 5),
        }

        # Benchmark waves: Male-slope Oaxaca reference + FFL RIF quantiles (p10, p50, p90)
        if year in BENCHMARK_RIF_YEARS:
            ob_male = oaxaca_blinder(
                ob_df,
                outcome="ln_hrwage",
                group_col="female",
                covariates=ob_covs,
                group_a_val=0,
                group_b_val=1,
                reference="group_a",
                weight_col="earnwt",
            )
            # Negate male-minus-female unexplained differential to female-minus-male sign convention
            unexp_male_ref = -ob_male.unexplained
            records.append(
                EstimateRecord(
                    estimate_id=f"cps_morg_{year}_step4_oaxaca_male_ref",
                    study_id="blau_kahn_2017",
                    study_citation=f"Harmonized NBER CPS MORG {year} replication (Blau & Kahn 2017 male-coefficients Oaxaca decomposition)",
                    publication_status="harmonized_replication",
                    estimand_family="log_wage_gap",
                    effect_size=round(unexp_male_ref, 6),
                    std_error=round(ob_male.unexplained_se, 6),
                    sample_size=ob_male.n_total,
                    country="United States",
                    year_start=year,
                    year_end=year,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    controls_occupation=True,
                    controls_industry=True,
                    controls_union=has_union,
                    controls_children_marital=True,
                    decomposition_reference="male_coefficients",
                    source_type="replicated_harmonized",
                    table_ref="scripts/w2a_us_cps_ladder.py",
                    notes=(
                        f"Step 4 Oaxaca (1973) male-slope reference unexplained log hourly wage gap, negated from male-minus-female "
                        f"({ob_male.unexplained:.4f}) to female-minus-male sign ({unexp_male_ref:.4f}; CPS MORG {year})."
                    ),
                    provenance={
                        **common_prov,
                        "target_text": f"Computed cps_morg_{year}_step4_oaxaca_male_ref on {dta_path.name}",
                    },
                )
            )
            wave_info["oaxaca_male_ref_unexplained"] = round(unexp_male_ref, 5)

            rif_summary: dict[str, Any] = {}
            for q_tau, q_tag in ((0.10, "p10"), (0.50, "p50"), (0.90, "p90")):
                rif_col = f"rif_{q_tag}"
                df[rif_col] = rif_quantile(df["ln_hrwage"], q_tau, weights=df["earnwt"])

                m_q_raw = pf.feols(f"{rif_col} ~ female", data=df, weights="earnwt", vcov="hetero")
                bq_raw, seq_raw = float(m_q_raw.coef()["female"]), float(m_q_raw.se()["female"])

                f_q_adj = f_step4.replace("ln_hrwage ~", f"{rif_col} ~")
                m_q_adj = pf.feols(f_q_adj, data=df, weights="earnwt", vcov="hetero")
                bq_adj, seq_adj = float(m_q_adj.coef()["female"]), float(m_q_adj.se()["female"])

                rif_summary[f"{q_tag}_raw"] = round(bq_raw, 5)
                rif_summary[f"{q_tag}_raw_se"] = round(seq_raw, 5)
                rif_summary[f"{q_tag}_step4"] = round(bq_adj, 5)
                rif_summary[f"{q_tag}_step4_se"] = round(seq_adj, 5)

                records.append(
                    EstimateRecord(
                        estimate_id=f"cps_morg_{year}_rif_{q_tag}_raw",
                        study_id="blau_kahn_2017",
                        study_citation=f"Harmonized NBER CPS MORG {year} FFL unconditional quantile RIF ({q_tag})",
                        publication_status="harmonized_replication",
                        estimand_family=f"quantile_log_wage_gap_{q_tag}",
                        effect_size=round(bq_raw, 6),
                        std_error=round(seq_raw, 6),
                        sample_size=int(m_q_raw._N),
                        country="United States",
                        year_start=year,
                        year_end=year,
                        pay_concept="hourly_log_wage",
                        female_minus_male_sign=True,
                        decomposition_reference=f"rif_{q_tag}_unadjusted",
                        source_type="replicated_harmonized",
                        table_ref="scripts/w2a_us_cps_ladder.py",
                        notes=f"Firpo-Fortin-Lemieux (2009) unadjusted unconditional {q_tag} quantile RIF log hourly wage gap (CPS MORG {year}).",
                        provenance={
                            **common_prov,
                            "target_text": f"Computed cps_morg_{year}_rif_{q_tag}_raw via gpg.stata_tools.rif_quantile on {dta_path.name}",
                        },
                    )
                )
                records.append(
                    EstimateRecord(
                        estimate_id=f"cps_morg_{year}_rif_{q_tag}_step4",
                        study_id="blau_kahn_2017",
                        study_citation=f"Harmonized NBER CPS MORG {year} FFL unconditional quantile RIF ({q_tag}, full controls)",
                        publication_status="harmonized_replication",
                        estimand_family=f"quantile_log_wage_gap_{q_tag}",
                        effect_size=round(bq_adj, 6),
                        std_error=round(seq_adj, 6),
                        sample_size=int(m_q_adj._N),
                        country="United States",
                        year_start=year,
                        year_end=year,
                        pay_concept="hourly_log_wage",
                        female_minus_male_sign=True,
                        controls_education=True,
                        controls_potential_exp=True,
                        controls_hours=True,
                        controls_occupation=True,
                        controls_industry=True,
                        controls_union=has_union,
                        controls_children_marital=True,
                        decomposition_reference=f"rif_{q_tag}_step4_fe",
                        source_type="replicated_harmonized",
                        table_ref="scripts/w2a_us_cps_ladder.py",
                        notes=(
                            f"Firpo-Fortin-Lemieux (2009) Step 4 covariate-adjusted unconditional {q_tag} quantile RIF log hourly wage gap "
                            f"with human capital, hours, marital, public sector, state, and detailed occupation & industry FE (CPS MORG {year})."
                        ),
                        provenance={
                            **common_prov,
                            "target_text": f"Computed cps_morg_{year}_rif_{q_tag}_step4 via gpg.stata_tools.rif_quantile on {dta_path.name}",
                        },
                    )
                )
            wave_info["rif_quantiles"] = rif_summary

        wave_summaries.append(wave_info)
        print(
            f"[CPS MORG {year}] N={n1:,} | Step1={b1:.4f} -> Step2={b2:.4f} -> Step3={b3:.4f} -> Step4={b4:.4f} | OB_pool={ob_pool.unexplained:.4f}"
        )

    out_json = DATA_DIR / "processed" / "w2a_cps_morg_ladder_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(wave_summaries, indent=2), encoding="utf-8")
    return records, wave_summaries


if __name__ == "__main__":
    recs, _ = run_cps_morg_ladder()
    print(f"Generated {len(recs)} CPS MORG harmonized EstimateRecord entries.")
