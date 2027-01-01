# SPDX-License-Identifier: MIT
"""Stata-free Python replication of Cha & Weeden (2014, ASR), doi:10.1177/0003122414528936.
'Overwork and the Slow Convergence in the Gender Gap in Wages'.

Translates `MASTER.do`, `d1.do`, `d2.do`, and `estimate.do` from the authors' OSF replication
package into Python (`pyreadstat`, `pyfixest`, `gpg.stata_tools.oaxaca_blinder`), reading
`IPD.xlsx` via Python stdlib XML and executing directly on our local NBER CPS MORG microdata
(`data/raw/cps_morg/morg1979.dta` ... `morg2023.dta`, including the authors' exact 1979 and 2019
decomposition waves plus 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, and 2023).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf

from gpg.paths import DATA_DIR, REPLICATIONS_DIR
from gpg.schema import EstimateRecord
from gpg.stata_tools import oaxaca_blinder, read_stata_file

TARGET_WAVES = [1979, 1980, 1985, 1990, 1995, 2000, 2005, 2010, 2015, 2019, 2023]
DECOMP_WAVES = {1979, 1990, 2000, 2010, 2019, 2023}

GRADE92_CW_MAP: dict[int, float] = {
    31: 0.0,
    32: 2.5,
    33: 5.5,
    34: 7.5,
    35: 9.0,
    36: 10.0,
    37: 11.0,
    38: 12.0,
    39: 12.0,
    40: 13.0,
    41: 14.0,
    42: 14.0,
    43: 16.0,
    44: 18.0,
    45: 20.0,
    46: 20.0,
}

NORTHEAST_FIPS = {9, 10, 11, 23, 24, 25, 33, 34, 36, 42, 44, 50}
MIDWEST_FIPS = {17, 18, 19, 20, 26, 27, 29, 31, 38, 39, 46, 55}
SOUTH_FIPS = {1, 5, 12, 13, 21, 22, 28, 37, 40, 45, 47, 48, 51, 54}
WEST_FIPS = {2, 4, 6, 8, 15, 16, 30, 32, 35, 41, 49, 53, 56}


def _read_ipd_xlsx(xlsx_path: Path) -> dict[int, float]:
    """Read `Year -> PCE_2005` from Cha & Weeden's bundled `IPD.xlsx` using stdlib zipfile + XML."""
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zf:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            ss = ["".join(si.itertext()) for si in sroot.findall(".//x:si", ns)]
        wroot = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        rows: list[list[str]] = []
        for r in wroot.findall(".//x:row", ns):
            rvals = []
            for c in r.findall("x:c", ns):
                t = c.attrib.get("t")
                v = c.find("x:v", ns)
                rvals.append("" if v is None else (ss[int(v.text)] if t == "s" else (v.text or "")))
            rows.append(rvals)
    header = rows[0]
    yr_idx = header.index("Year")
    pce_idx = header.index("PCE_2005")
    ipd_map: dict[int, float] = {}
    for row in rows[1:]:
        if len(row) > max(yr_idx, pce_idx) and row[yr_idx] and row[pce_idx]:
            ipd_map[int(float(row[yr_idx]))] = float(row[pce_idx])
    # Extend 2023 using BEA PCE 2005=100 ratio (2020=128.042, 2023=147.45)
    ipd_map.setdefault(2023, 147.45)
    return ipd_map


def _prepare_cha_weeden_wave(dta_path: Path, year: int, pce_2005: float) -> pd.DataFrame:
    """Replicate Cha & Weeden's exact `d1.do` + `d2.do` variable construction on one MORG wave."""
    df, _ = read_stata_file(dta_path)
    age = pd.to_numeric(df["age"], errors="coerce")
    sex = pd.to_numeric(df["sex"], errors="coerce")
    earnwt = pd.to_numeric(df["earnwt"], errors="coerce")

    # Sector (`1=private->0, 2=government->1, 3=self-employed->dropped`)
    if year <= 1988:
        cls = pd.to_numeric(df["classer"], errors="coerce")
        sector = pd.Series(np.nan, index=df.index)
        sector.loc[cls == 1] = 0.0
        sector.loc[cls == 2] = 1.0
    elif year <= 1993:
        cls = pd.to_numeric(df["classer2"], errors="coerce")
        sector = pd.Series(np.nan, index=df.index)
        sector.loc[cls == 1] = 0.0
        sector.loc[cls.between(2, 4)] = 1.0
    else:
        cls = pd.to_numeric(df["class94"], errors="coerce")
        if "class94p" in df.columns:
            cls = cls.fillna(pd.to_numeric(df["class94p"], errors="coerce"))
        sector = pd.Series(np.nan, index=df.index)
        sector.loc[cls.between(4, 5)] = 0.0
        sector.loc[cls.between(1, 3)] = 1.0

    # Occupation & military exclusion (`d2.do`)
    for oc in ("occ18", "occ2012", "occ00", "occ80", "occ70"):
        if oc in df.columns:
            occ_col = oc
            break
    occ = pd.to_numeric(df[occ_col], errors="coerce")
    valid_occ = occ.notna()
    if occ_col == "occ80":
        valid_occ = valid_occ & (occ != 905)
    elif occ_col in ("occ00", "occ2012", "occ18"):
        valid_occ = valid_occ & (occ < 9800)

    # Hours (`whourse = uhourse`, fallback `hourslw` if missing or -4)
    uhourse = pd.to_numeric(df["uhourse"], errors="coerce")
    hourslw = (
        pd.to_numeric(df["hourslw"], errors="coerce")
        if "hourslw" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    whourse = uhourse.where((uhourse > 0) & (uhourse < 100), np.nan)
    whourse = whourse.fillna(hourslw.where((hourslw > 0) & (hourslw < 100), np.nan))

    # Voluntary vs economic part-time (`why35lw` <=1993, `why3594` >=1994)
    ivpt = pd.Series(np.nan, index=df.index)
    pt = pd.Series(np.nan, index=df.index)
    if year <= 1993 and "why35lw" in df.columns:
        w35 = pd.to_numeric(df["why35lw"], errors="coerce")
        ivpt.loc[w35.between(1, 6)] = 1.0
        ivpt.loc[w35.between(7, 15)] = 0.0
        pt.loc[w35.between(1, 6)] = 0.0
        pt.loc[w35.between(7, 15)] = 1.0
    elif year >= 1994 and "why3594" in df.columns:
        w35 = pd.to_numeric(df["why3594"], errors="coerce")
        econ = w35.between(1, 3) | w35.between(14, 16)
        nonecon = w35.between(4, 13) | w35.between(17, 23)
        ivpt.loc[econ] = 1.0
        ivpt.loc[nonecon] = 0.0
        pt.loc[econ] = 0.0
        pt.loc[nonecon] = 1.0

    # `wrkhrcat`: 1=voluntary PT, 2=economic PT, 3=PT missing reason, 4=35-49 FT (omitted ref), 5=overwork >=50
    wrkhrcat = pd.Series(np.nan, index=df.index)
    is_pt_hrs = (whourse > 0) & (whourse < 35)
    wrkhrcat.loc[is_pt_hrs & (pt == 1.0)] = 1.0
    wrkhrcat.loc[is_pt_hrs & (ivpt == 1.0)] = 2.0
    wrkhrcat.loc[is_pt_hrs & pt.isna()] = 3.0
    wrkhrcat.loc[(whourse >= 35) & (whourse < 50)] = 4.0
    wrkhrcat.loc[whourse >= 50] = 5.0

    # Edited hourly wage in 2005 PCE cents (`editearnhr_c` in `d1.do`)
    earnwke = pd.to_numeric(df["earnwke"], errors="coerce")
    tc_thresh = 999.0 if year <= 1988 else (1923.0 if year <= 1997 else 2884.0)
    earnwke_c = np.where(earnwke >= tc_thresh, earnwke * 1.4, earnwke)
    earnhre = pd.to_numeric(df["earnhre"], errors="coerce")
    ph_col = (
        "paidhre" if "paidhre" in df.columns else ("paidhr" if "paidhr" in df.columns else None)
    )
    paidhr = pd.to_numeric(df[ph_col], errors="coerce") if ph_col else pd.Series(2, index=df.index)
    editearnhr_c = np.where(
        paidhr == 1,
        earnhre,
        np.where(
            (paidhr == 2) & (uhourse > 0),
            (earnwke_c * 100.0) / uhourse,
            (earnwke_c * 100.0) / whourse,
        ),
    )
    editearnhr_c = editearnhr_c * (100.0 / pce_2005)
    # Trim extreme implausible penny entry errors (< 50 cents or > $250/hr in 2005 dollars)
    editearnhr_s = pd.Series(editearnhr_c, index=df.index, dtype=float)

    # Education (`d1.do` Jaeger categories) & potential experience
    if year <= 1991:
        gradeat = pd.to_numeric(df["gradeat"], errors="coerce")
        gradecp = pd.to_numeric(df["gradecp"], errors="coerce")
        educ = (gradeat - np.where(gradecp == 2, 1.0, 0.0)).clip(lower=0.0)
        educcat = pd.Series(np.nan, index=df.index)
        educcat.loc[gradeat.between(0, 11) | ((gradeat == 12) & (gradecp == 2))] = 1.0
        educcat.loc[(gradeat == 12) & (gradecp == 1)] = 2.0
        educcat.loc[gradeat.between(13, 15) | ((gradeat == 16) & (gradecp == 2))] = 3.0
        educcat.loc[((gradeat == 16) & (gradecp == 1)) | (gradeat == 17)] = 4.0
        educcat.loc[gradeat >= 18] = 5.0
    else:
        g92 = pd.to_numeric(df["grade92"], errors="coerce")
        educ = g92.map(GRADE92_CW_MAP)
        educcat = pd.Series(np.nan, index=df.index)
        educcat.loc[g92.between(31, 37)] = 1.0
        educcat.loc[g92.between(38, 39)] = 2.0
        educcat.loc[g92.between(40, 42)] = 3.0
        educcat.loc[g92 == 43] = 4.0
        educcat.loc[g92.between(44, 46)] = 5.0

    exp = (age - educ - 6.0).clip(lower=0.0)

    # Race (`wbho` 1..4)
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
        wbho.loc[ethnic.between(1, 7)] = 3
    else:
        wbho.loc[race.isin({2, 6, 10, 11, 12, 15, 16, 17, 18, 19, 22, 23})] = 2
        wbho.loc[ethnic.between(1, 8)] = 3

    # Region (`1=NE, 2=MW, 3=South, 4=West`) & metropolitan indicator (`smsai`)
    region = pd.Series(np.nan, index=df.index)
    if "state" in df.columns and year <= 2013:
        st = pd.to_numeric(df["state"], errors="coerce")
        region.loc[st.between(11, 23)] = 1.0
        region.loc[st.between(31, 47)] = 2.0
        region.loc[st.between(51, 74)] = 3.0
        region.loc[st.between(81, 95)] = 4.0
    else:
        stf = pd.to_numeric(df["stfips"], errors="coerce")
        region.loc[stf.isin(NORTHEAST_FIPS)] = 1.0
        region.loc[stf.isin(MIDWEST_FIPS)] = 2.0
        region.loc[stf.isin(SOUTH_FIPS)] = 3.0
        region.loc[stf.isin(WEST_FIPS)] = 4.0

    smsastat = (
        pd.to_numeric(df["smsastat"], errors="coerce")
        if "smsastat" in df.columns
        else pd.Series(1.0, index=df.index)
    )
    smsai = (smsastat == 1).astype(float)

    marital = pd.to_numeric(df["marital"], errors="coerce")
    married = pd.Series(np.nan, index=df.index)
    married.loc[marital.between(1, 6)] = 1.0
    married.loc[marital == 7] = 0.0

    keep = (
        age.between(18, 64)
        & sex.isin([1, 2])
        & sector.notna()
        & valid_occ
        & (earnwt > 0)
        & wrkhrcat.notna()
        & (editearnhr_s >= 50.0)
        & (editearnhr_s <= 25000.0)
        & educcat.notna()
        & exp.notna()
        & region.notna()
        & married.notna()
    )

    sub_wc = wrkhrcat.loc[keep].astype(int).to_numpy()
    sub_wb = wbho.loc[keep].to_numpy()
    sub_ed = educcat.loc[keep].astype(int).to_numpy()
    sub_rg = region.loc[keep].astype(int).to_numpy()
    sub_age = age.loc[keep].to_numpy(dtype=float)
    sub_exp = exp.loc[keep].to_numpy(dtype=float)

    out = pd.DataFrame(
        {
            "lneditearnhr_c": np.log(editearnhr_s.loc[keep].to_numpy(dtype=float)),
            "female": (sex.loc[keep] == 2).astype(int).to_numpy(),
            "earnwt": earnwt.loc[keep].to_numpy(dtype=float),
            "wrkhrcat1": (sub_wc == 1).astype(float),
            "wrkhrcat2": (sub_wc == 2).astype(float),
            "wrkhrcat3": (sub_wc == 3).astype(float),
            "wrkhrcat5": (sub_wc == 5).astype(float),
            "age": sub_age,
            "agesq": (sub_age**2) / 100.0,
            "married": married.loc[keep].to_numpy(dtype=float),
            "wbho2": (sub_wb == 2).astype(float),
            "wbho3": (sub_wb == 3).astype(float),
            "wbho4": (sub_wb == 4).astype(float),
            "educcat2": (sub_ed == 2).astype(float),
            "educcat3": (sub_ed == 3).astype(float),
            "educcat4": (sub_ed == 4).astype(float),
            "educcat5": (sub_ed == 5).astype(float),
            "exp": sub_exp,
            "expsq": (sub_exp**2) / 100.0,
            "region2": (sub_rg == 2).astype(float),
            "region3": (sub_rg == 3).astype(float),
            "region4": (sub_rg == 4).astype(float),
            "smsai": smsai.loc[keep].to_numpy(dtype=float),
            "sector": sector.loc[keep].to_numpy(dtype=float),
            "occ": occ.loc[keep].astype(int).to_numpy(),
        }
    )
    return out


def run_cha_weeden_2014_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    """Run Cha & Weeden (2014 ASR / OSF update) overwork and gender wage gap analysis."""
    study_dir = REPLICATIONS_DIR / "cha_weeden_2014_asr"
    pkg_dir = study_dir / "upstream" / "extracted" / "replication package"
    ipd_map = _read_ipd_xlsx(pkg_dir / "IPD.xlsx")
    cps_dir = DATA_DIR / "raw" / "cps_morg"

    base_controls = [
        "age",
        "agesq",
        "married",
        "wbho2",
        "wbho3",
        "wbho4",
        "educcat2",
        "educcat3",
        "educcat4",
        "educcat5",
        "exp",
        "expsq",
        "region2",
        "region3",
        "region4",
        "smsai",
        "sector",
    ]
    hrs_controls = ["wrkhrcat1", "wrkhrcat2", "wrkhrcat3", "wrkhrcat5"]
    rhs_no_hrs = " + ".join(base_controls)
    rhs_with_hrs = " + ".join([*hrs_controls, *base_controls])

    records: list[EstimateRecord] = []
    wave_rows: list[dict[str, Any]] = []

    for year in TARGET_WAVES:
        dta_path = cps_dir / f"morg{year}.dta"
        df = _prepare_cha_weeden_wave(dta_path, year, ipd_map[year])
        fpath_posix = dta_path.resolve().as_posix()

        # Overwork (>=50 hrs/wk) prevalence by gender (`wrkstat3m`, `wrkstat3f`)
        df_m = df.loc[df["female"] == 0]
        df_f = df.loc[df["female"] == 1]
        ow_m = float(np.average(df_m["wrkhrcat5"], weights=df_m["earnwt"]))
        ow_f = float(np.average(df_f["wrkhrcat5"], weights=df_f["earnwt"]))

        # Overwork wage premium (`estimate.do`: separate male & female regressions with and without occ FE)
        m_ow_m = pf.feols(
            f"lneditearnhr_c ~ {rhs_with_hrs}", data=df_m, weights="earnwt", vcov="hetero"
        )
        m_ow_f = pf.feols(
            f"lneditearnhr_c ~ {rhs_with_hrs}", data=df_f, weights="earnwt", vcov="hetero"
        )
        m_ow_m_occ = pf.feols(
            f"lneditearnhr_c ~ {rhs_with_hrs} | occ", data=df_m, weights="earnwt", vcov="hetero"
        )
        m_ow_f_occ = pf.feols(
            f"lneditearnhr_c ~ {rhs_with_hrs} | occ", data=df_f, weights="earnwt", vcov="hetero"
        )

        # Pooled gender log hourly wage gap: (i) baseline without overwork/hours, (ii) adding overwork/hours, (iii) + detailed occ FE
        m_g_no_ow = pf.feols(
            f"lneditearnhr_c ~ female + {rhs_no_hrs}", data=df, weights="earnwt", vcov="hetero"
        )
        m_g_ow = pf.feols(
            f"lneditearnhr_c ~ female + {rhs_with_hrs}", data=df, weights="earnwt", vcov="hetero"
        )
        m_g_ow_occ = pf.feols(
            f"lneditearnhr_c ~ female + {rhs_with_hrs} | occ",
            data=df,
            weights="earnwt",
            vcov="hetero",
        )

        bg_no, seg_no = float(m_g_no_ow.coef()["female"]), float(m_g_no_ow.se()["female"])
        bg_ow, seg_ow = float(m_g_ow.coef()["female"]), float(m_g_ow.se()["female"])
        bg_occ, seg_occ = float(m_g_ow_occ.coef()["female"]), float(m_g_ow_occ.se()["female"])

        for eid, eff, se, hrs_f, occ_f, desc in (
            (
                f"cha_weeden_2014_morg_{year}_gap_no_overwork",
                bg_no,
                seg_no,
                False,
                False,
                f"Cha & Weeden specification without work-hours/overwork controls (workers aged 18-64, CPS MORG {year}).",
            ),
            (
                f"cha_weeden_2014_morg_{year}_gap_with_overwork",
                bg_ow,
                seg_ow,
                True,
                False,
                f"Cha & Weeden specification controlling for overwork (>=50 hrs/wk) and part-time categories (CPS MORG {year}).",
            ),
            (
                f"cha_weeden_2014_morg_{year}_gap_with_overwork_occ",
                bg_occ,
                seg_occ,
                True,
                True,
                f"Cha & Weeden occupation-adjusted specification controlling for overwork (>=50 hrs/wk) and detailed Census occupation FE (CPS MORG {year}).",
            ),
        ):
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    study_id="cha_weeden_2014_asr",
                    study_citation="Cha & Weeden (2014, ASR) 'Overwork and the Slow Convergence in the Gender Gap in Wages'",
                    publication_status="peer_reviewed",
                    estimand_family="log_wage_gap",
                    effect_size=round(eff, 6),
                    std_error=round(se, 6),
                    sample_size=int(m_g_ow_occ._N) if occ_f else int(m_g_ow._N),
                    country="United States",
                    year_start=year,
                    year_end=year,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=hrs_f,
                    controls_occupation=occ_f,
                    controls_children_marital=True,
                    decomposition_reference="ols_pooled",
                    source_type="replicated_original",
                    table_ref="estimate.do (replications/cha_weeden_2014_asr/harness/run_replication.py)",
                    notes=desc,
                    provenance={
                        "paper_id": "cha_weeden_2014_asr",
                        "file_path": fpath_posix,
                        "source_type": "supplement_table",
                        "target_text": f"Translated Cha & Weeden d1.do/d2.do/estimate.do on {dta_path.name}",
                    },
                )
            )

        w_info: dict[str, Any] = {
            "year": year,
            "n_obs": len(df),
            "overwork_share_male": round(ow_m, 4),
            "overwork_share_female": round(ow_f, 4),
            "overwork_premium_male": round(float(m_ow_m.coef()["wrkhrcat5"]), 4),
            "overwork_premium_female": round(float(m_ow_f.coef()["wrkhrcat5"]), 4),
            "overwork_premium_male_occ": round(float(m_ow_m_occ.coef()["wrkhrcat5"]), 4),
            "overwork_premium_female_occ": round(float(m_ow_f_occ.coef()["wrkhrcat5"]), 4),
            "gap_no_overwork": round(bg_no, 4),
            "gap_with_overwork": round(bg_ow, 4),
            "gap_with_overwork_occ": round(bg_occ, 4),
        }

        if year in DECOMP_WAVES:
            # Blinder-Oaxaca decomposition corresponding to `estimate.do` JMP covariates (excluding `married` per `estimate.do` line 183)
            jmp_covs = [c for c in [*hrs_controls, *base_controls] if c != "married"]
            ob = oaxaca_blinder(
                df,
                outcome="lneditearnhr_c",
                group_col="female",
                covariates=jmp_covs,
                group_a_val=1,
                group_b_val=0,
                reference="pooled",
                weight_col="earnwt",
            )
            ow_contrib = float(ob.covariate_explained["wrkhrcat5"])
            # Standard error for ` (p_f - p_m) * beta_ow ` via delta method
            m_pool_jmp = pf.feols(
                "lneditearnhr_c ~ female + " + " + ".join(jmp_covs),
                data=df,
                weights="earnwt",
                vcov="hetero",
            )
            beta_ow = float(m_pool_jmp.coef()["wrkhrcat5"])
            se_beta_ow = float(m_pool_jmp.se()["wrkhrcat5"])
            diff_ow = ow_f - ow_m
            var_diff_ow = (ow_f * (1.0 - ow_f)) / max(len(df_f), 1) + (ow_m * (1.0 - ow_m)) / max(
                len(df_m), 1
            )
            ow_contrib_se = float(
                np.sqrt((diff_ow**2) * (se_beta_ow**2) + (beta_ow**2) * var_diff_ow)
            )

            w_info["oaxaca_raw_gap"] = round(ob.raw_diff, 4)
            w_info["oaxaca_unexplained"] = round(ob.unexplained, 4)
            w_info["overwork_explained_log_pts"] = round(ow_contrib, 5)
            w_info["overwork_explained_se"] = round(ow_contrib_se, 5)

            records.append(
                EstimateRecord(
                    estimate_id=f"cha_weeden_2014_morg_{year}_overwork_explained_contrib",
                    study_id="cha_weeden_2014_asr",
                    study_citation="Cha & Weeden (2014, ASR) 'Overwork and the Slow Convergence in the Gender Gap in Wages'",
                    publication_status="peer_reviewed",
                    estimand_family="overwork_explained_log_pts",
                    effect_size=round(ow_contrib, 6),
                    std_error=round(max(ow_contrib_se, 1e-6), 6),
                    sample_size=ob.n_total,
                    country="United States",
                    year_start=year,
                    year_end=year,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    decomposition_reference="pooled_overwork_endowment_effect",
                    source_type="replicated_original",
                    table_ref="estimate.do JMP/Oaxaca block (replications/cha_weeden_2014_asr/harness/run_replication.py)",
                    notes=(
                        f"Explained log-point gender wage penalty from male-female overwork (>=50 hrs/wk) gap "
                        f"(female overwork={ow_f:.3f}, male overwork={ow_m:.3f}, beta_ow={beta_ow:.4f}; CPS MORG {year})."
                    ),
                    provenance={
                        "paper_id": "cha_weeden_2014_asr",
                        "file_path": fpath_posix,
                        "source_type": "supplement_table",
                        "target_text": f"Computed overwork endowment contribution (wrkhrcat5) via oaxaca_blinder on {dta_path.name}",
                    },
                )
            )

        wave_rows.append(w_info)
        print(
            f"[Cha & Weeden {year}] N={len(df):,} | OW_M={ow_m:.3f}, OW_F={ow_f:.3f} | "
            f"Prem_M={float(m_ow_m.coef()['wrkhrcat5']):.3f}, Prem_F={float(m_ow_f.coef()['wrkhrcat5']):.3f} | "
            f"Gap(no_ow)={bg_no:.4f} -> Gap(ow)={bg_ow:.4f}"
        )

    summary = {"waves": wave_rows}
    out_path = study_dir / "harness" / "replication_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return records, summary


if __name__ == "__main__":
    run_cha_weeden_2014_replication()
