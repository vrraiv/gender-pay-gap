# SPDX-License-Identifier: MIT
"""Tier-2 public-microdata harmonized replication of Cortes & Pan (2019, JOLE / IZA DP 9846).
'When Time Binds: Returns to Working Long Hours and the Gender Wage Gap among the Highly Skilled'.

Executes on local NBER CPS MORG microdata (`data/raw/cps_morg/morg{1980,1990,2000,2010,2023}.dta`)
for college-educated workers (BA+, aged 25-64), contrasting:
  1. Tier 1/2 pre-market log hourly and weekly earnings gaps across ALL employed BA+ workers
     (avoiding full-time >=35h collider selection and occupation/hours mediator conditioning),
  2. Full-time (>=35h) BA+ log weekly and hourly pay gaps (Tier 2 age/advanced-degree/race vs
     Tier 4 occupation + log weekly hours conditioned, mirroring Cortes & Pan eq. 1 / App. Table 7),
  3. Cross-occupation slope of within-occupation gender log hourly wage gap on male overwork
     (>=50h vs 35-49h) hourly wage premium across detailed Census occupations (mirroring Cortes &
     Pan eqs. 3-4 / App. Table 5).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf

from gpg.paths import DATA_DIR, REPLICATIONS_DIR
from gpg.schema import EstimateRecord
from gpg.stata_tools import read_stata_file

WAVES = [1980, 1990, 2000, 2010, 2023]

# BEA PCE price index (2005 = 100) for real wage trimming consistency
PCE_2005: dict[int, float] = {
    1980: 47.858,
    1990: 72.147,
    2000: 88.557,
    2010: 111.087,
    2023: 147.450,
}


def _load_college_morg(dta_path: Path, year: int) -> pd.DataFrame:
    """Extract college-educated (BA+) wage and salary workers aged 25-64 from CPS MORG."""
    df, _ = read_stata_file(dta_path)
    age = pd.to_numeric(df["age"], errors="coerce")
    sex = pd.to_numeric(df["sex"], errors="coerce")
    earnwt = pd.to_numeric(df["earnwt"], errors="coerce")

    # Wage-and-salary sector (exclude self-employed)
    if year <= 1988:
        cls = pd.to_numeric(df["classer"], errors="coerce")
        ws_ok = cls.isin([1, 2])
    elif year <= 1993:
        cls = pd.to_numeric(df["classer2"], errors="coerce")
        ws_ok = cls.between(1, 4)
    else:
        cls = pd.to_numeric(df["class94"], errors="coerce")
        if "class94p" in df.columns:
            cls = cls.fillna(pd.to_numeric(df["class94p"], errors="coerce"))
        ws_ok = cls.between(1, 5)

    # College degree (BA+) and advanced degree (MA/Prof/PhD)
    if year <= 1991:
        gradeat = pd.to_numeric(df["gradeat"], errors="coerce")
        gradecp = pd.to_numeric(df["gradecp"], errors="coerce")
        is_ba_plus = ((gradeat == 16) & (gradecp == 1)) | (gradeat >= 17)
        adv_deg = (gradeat >= 18).astype(float)
    else:
        g92 = pd.to_numeric(df["grade92"], errors="coerce")
        is_ba_plus = g92.between(43, 46)
        adv_deg = g92.between(44, 46).astype(float)

    # Nativity where available (>=1994 has prcitshp: 1..3 native-born, 4..5 foreign-born)
    if "prcitshp" in df.columns:
        cit = pd.to_numeric(df["prcitshp"], errors="coerce")
        native_ok = cit.isin([1, 2, 3]) | cit.isna()
    else:
        native_ok = pd.Series(True, index=df.index)

    # Detailed occupation excluding military
    for oc in ("occ18", "occ00", "occ80", "occ70"):
        if oc in df.columns:
            occ_col = oc
            break
    occ = pd.to_numeric(df[occ_col], errors="coerce")
    valid_occ = occ.notna()
    if occ_col == "occ80":
        valid_occ = valid_occ & (occ != 905)
    elif occ_col in ("occ00", "occ18"):
        valid_occ = valid_occ & (occ < 9800)

    # Usual weekly hours (`uhourse`, fallback `hourslw`)
    uhourse = pd.to_numeric(df["uhourse"], errors="coerce")
    hourslw = (
        pd.to_numeric(df["hourslw"], errors="coerce")
        if "hourslw" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    whours = uhourse.where((uhourse > 0) & (uhourse < 100), np.nan)
    whours = whours.fillna(hourslw.where((hourslw > 0) & (hourslw < 100), np.nan))

    # Weekly earnings (1.4x topcode adjustment) & hourly wage in 2005 dollars
    earnwke = pd.to_numeric(df["earnwke"], errors="coerce")
    tc = 999.0 if year <= 1988 else (1923.0 if year <= 1997 else 2884.0)
    earnwke_adj = np.where(earnwke >= tc, earnwke * 1.4, earnwke)
    earnhre = pd.to_numeric(df["earnhre"], errors="coerce")
    ph_col = (
        "paidhre" if "paidhre" in df.columns else ("paidhr" if "paidhr" in df.columns else None)
    )
    paidhr = pd.to_numeric(df[ph_col], errors="coerce") if ph_col else pd.Series(2, index=df.index)
    hr_wage_nom = np.where(
        (paidhr == 1) & (earnhre > 0),
        earnhre / 100.0,
        earnwke_adj / whours,
    )
    pce = PCE_2005[year]
    hr_wage_2005 = pd.Series(hr_wage_nom * (100.0 / pce), index=df.index, dtype=float)
    wk_earn_2005 = pd.Series(earnwke_adj * (100.0 / pce), index=df.index, dtype=float)

    # Race categories
    race = pd.to_numeric(df["race"], errors="coerce")
    ethnic = (
        pd.to_numeric(df["ethnic"], errors="coerce")
        if "ethnic" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    race_cat = pd.Series(1, index=df.index, dtype=int)
    if year <= 2002:
        race_cat.loc[race == 2] = 2
        race_cat.loc[ethnic.between(1, 7)] = 3
        race_cat.loc[(race > 2) & (~ethnic.between(1, 7))] = 4
    else:
        race_cat.loc[race.isin({2, 6, 10, 11, 12, 15, 16, 17, 18, 19, 22, 23})] = 2
        race_cat.loc[ethnic.between(1, 8)] = 3
        race_cat.loc[(race > 2) & (~race_cat.isin([2, 3]))] = 4

    keep = (
        age.between(25, 64)
        & sex.isin([1, 2])
        & ws_ok
        & is_ba_plus
        & native_ok
        & valid_occ
        & (earnwt > 0)
        & whours.notna()
        & (hr_wage_2005 >= 2.0)
        & (hr_wage_2005 <= 500.0)
        & (wk_earn_2005 >= 20.0)
    )

    a = age.loc[keep].to_numpy(dtype=float)
    wh = whours.loc[keep].to_numpy(dtype=float)
    rc = race_cat.loc[keep].to_numpy(dtype=int)

    return pd.DataFrame(
        {
            "ln_hrwage": np.log(hr_wage_2005.loc[keep].to_numpy(dtype=float)),
            "ln_wkearn": np.log(wk_earn_2005.loc[keep].to_numpy(dtype=float)),
            "female": (sex.loc[keep] == 2).astype(int).to_numpy(),
            "earnwt": earnwt.loc[keep].to_numpy(dtype=float),
            "whours": wh,
            "ln_whours": np.log(wh),
            "fulltime": (wh >= 35.0).astype(int),
            "overwork50": (wh >= 50.0).astype(float),
            "age1": a / 10.0,
            "age2": (a / 10.0) ** 2,
            "age3": (a / 10.0) ** 3,
            "age4": (a / 10.0) ** 4,
            "adv_deg": adv_deg.loc[keep].to_numpy(dtype=float),
            "race2": (rc == 2).astype(float),
            "race3": (rc == 3).astype(float),
            "race4": (rc == 4).astype(float),
            "occ": occ.loc[keep].astype(int).to_numpy(),
        }
    )


def run_cortes_pan_morg_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    """Run harmonized CPS MORG high-skilled hours & occupation-convexity replication."""
    cps_dir = DATA_DIR / "raw" / "cps_morg"
    out_dir = REPLICATIONS_DIR / "cortes_pan_2019_jole" / "harness"
    out_dir.mkdir(parents=True, exist_ok=True)

    demo_rhs = "age1 + age2 + age3 + age4 + adv_deg + race2 + race3 + race4"
    records: list[EstimateRecord] = []
    summary_waves: list[dict[str, Any]] = []

    for year in WAVES:
        dta_path = cps_dir / f"morg{year}.dta"
        df = _load_college_morg(dta_path, year)
        df_ft = df.loc[df["fulltime"] == 1].copy()
        fpath_posix = dta_path.resolve().as_posix()

        # 1. All employed BA+ (25-64): Tier 2 pre-market weekly earnings & hourly wage gaps (no FT collider!)
        m_all_wk_t2 = pf.feols(
            f"ln_wkearn ~ female + {demo_rhs}", data=df, weights="earnwt", vcov="hetero"
        )
        m_all_hr_t2 = pf.feols(
            f"ln_hrwage ~ female + {demo_rhs}", data=df, weights="earnwt", vcov="hetero"
        )

        # 2. Full-time (>=35h) BA+ (25-64): Tier 2 pre-market vs Tier 4 within-occ + log hours (Cortes & Pan eq. 1)
        m_ft_wk_t2 = pf.feols(
            f"ln_wkearn ~ female + {demo_rhs}", data=df_ft, weights="earnwt", vcov="hetero"
        )
        m_ft_wk_t4 = pf.feols(
            f"ln_wkearn ~ female + ln_whours + {demo_rhs} | occ",
            data=df_ft,
            weights="earnwt",
            vcov="hetero",
        )
        m_ft_hr_t2 = pf.feols(
            f"ln_hrwage ~ female + {demo_rhs}", data=df_ft, weights="earnwt", vcov="hetero"
        )
        m_ft_hr_t4 = pf.feols(
            f"ln_hrwage ~ female + {demo_rhs} | occ",
            data=df_ft,
            weights="earnwt",
            vcov="hetero",
        )

        # 3. Cross-occupation slope: within-occ gender log hourly wage gap on male 50+ hr wage premium
        # Restrict to detailed occupations with >= 25 full-time men and >= 25 full-time women
        occ_rows = []
        for occ_code, grp in df_ft.groupby("occ"):
            gm = grp.loc[grp["female"] == 0]
            gf = grp.loc[grp["female"] == 1]
            if len(gm) < 25 or len(gf) < 25:
                continue
            if gm["overwork50"].sum() < 5 or (1.0 - gm["overwork50"]).sum() < 5:
                continue
            # Male overwork hourly wage premium (Cortes & Pan eq. 3)
            w_m_ow = float(
                np.average(
                    gm.loc[gm["overwork50"] == 1.0, "ln_hrwage"],
                    weights=gm.loc[gm["overwork50"] == 1.0, "earnwt"],
                )
            )
            w_m_reg = float(
                np.average(
                    gm.loc[gm["overwork50"] == 0.0, "ln_hrwage"],
                    weights=gm.loc[gm["overwork50"] == 0.0, "earnwt"],
                )
            )
            ow_prem_m = w_m_ow - w_m_reg
            # Within-occupation gender hourly wage gap adjusted for demographics
            try:
                m_occ = pf.feols(
                    f"ln_hrwage ~ female + {demo_rhs}", data=grp, weights="earnwt", vcov="hetero"
                )
                g_occ = float(m_occ.coef()["female"])
            except Exception:
                g_occ = float(
                    np.average(gf["ln_hrwage"], weights=gf["earnwt"])
                    - np.average(gm["ln_hrwage"], weights=gm["earnwt"])
                )
            occ_rows.append(
                {
                    "occ": int(occ_code),
                    "cell_wt": float(grp["earnwt"].sum()),
                    "ow_prem_m": ow_prem_m,
                    "gender_gap_hr": g_occ,
                }
            )
        occ_df = pd.DataFrame(occ_rows)
        m_xocc = pf.feols(
            "gender_gap_hr ~ ow_prem_m", data=occ_df, weights="cell_wt", vcov="hetero"
        )
        xocc_b = float(m_xocc.coef()["ow_prem_m"])
        xocc_se = float(m_xocc.se()["ow_prem_m"])

        df_ft_m = df_ft.loc[df_ft["female"] == 0]
        df_ft_f = df_ft.loc[df_ft["female"] == 1]
        ow_m = float(np.average(df_ft_m["overwork50"], weights=df_ft_m["earnwt"]))
        ow_f = float(np.average(df_ft_f["overwork50"], weights=df_ft_f["earnwt"]))

        specs = [
            (
                f"cortes_pan_2019_morg_{year}_all_ba_wk_tier2",
                "log_wage_gap",
                "weekly_log_earnings",
                float(m_all_wk_t2.coef()["female"]),
                float(m_all_wk_t2.se()["female"]),
                int(m_all_wk_t2._N),
                False,
                False,
                (
                    f"Harmonized Tier-2 CPS MORG {year} pre-market log weekly earnings gap across ALL employed "
                    f"BA+ wage/salary workers aged 25-64 (controls: age quartic, advanced degree, race; no full-time "
                    f"collider filter and no hours/occupation controls)."
                ),
            ),
            (
                f"cortes_pan_2019_morg_{year}_all_ba_hr_tier2",
                "log_wage_gap",
                "hourly_log_wage",
                float(m_all_hr_t2.coef()["female"]),
                float(m_all_hr_t2.se()["female"]),
                int(m_all_hr_t2._N),
                False,
                False,
                (
                    f"Harmonized Tier-2 CPS MORG {year} pre-market log hourly wage gap across ALL employed "
                    f"BA+ wage/salary workers aged 25-64 (controls: age quartic, advanced degree, race)."
                ),
            ),
            (
                f"cortes_pan_2019_morg_{year}_ft_ba_wk_tier4_occ_hrs",
                "log_wage_gap",
                "weekly_log_earnings",
                float(m_ft_wk_t4.coef()["female"]),
                float(m_ft_wk_t4.se()["female"]),
                int(m_ft_wk_t4._N),
                True,
                True,
                (
                    f"Harmonized Tier-4 CPS MORG {year} within-occupation, hours-conditioned log weekly earnings gap "
                    f"among full-time (>=35h) BA+ workers aged 25-64 (mirroring Cortes & Pan eq. 1 / App. Table 7; "
                    f"FT male 50+h share={ow_m:.3f}, FT female 50+h share={ow_f:.3f})."
                ),
            ),
            (
                f"cortes_pan_2019_morg_{year}_ft_ba_hr_tier4_occ",
                "log_wage_gap",
                "hourly_log_wage",
                float(m_ft_hr_t4.coef()["female"]),
                float(m_ft_hr_t4.se()["female"]),
                int(m_ft_hr_t4._N),
                True,
                True,
                (
                    f"Harmonized Tier-4 CPS MORG {year} within-occupation log hourly wage gap among full-time (>=35h) "
                    f"BA+ workers aged 25-64 (controls: detailed Census occupation FE, age quartic, advanced degree, race)."
                ),
            ),
        ]

        for eid, fam, pconc, eff, se, n_obs, hrs_c, occ_c, note_str in specs:
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    study_id="cortes_pan_2019_jole",
                    study_citation="Cortes & Pan (2019, JOLE) harmonized CPS MORG replication (college BA+ aged 25-64)",
                    publication_status="harmonized_replication",
                    estimand_family=fam,
                    effect_size=round(eff, 6),
                    std_error=round(se, 6),
                    sample_size=n_obs,
                    country="United States",
                    year_start=year,
                    year_end=year,
                    pay_concept=pconc,
                    female_minus_male_sign=True,
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=hrs_c,
                    controls_occupation=occ_c,
                    decomposition_reference="ols_pooled",
                    source_type="replicated_harmonized",
                    table_ref="replications/cortes_pan_2019_jole/harness/run_replication.py",
                    notes=note_str,
                    provenance={
                        "paper_id": "cortes_pan_2019_jole",
                        "file_path": fpath_posix,
                        "source_type": "supplement_table",
                        "target_text": f"Harmonized CPS MORG BA+ age 25-64 estimation on {dta_path.name}",
                    },
                )
            )

        w_row = {
            "year": year,
            "n_all_ba": int(len(df)),
            "n_ft_ba": int(len(df_ft)),
            "ft_share_male": round(
                float(
                    np.average(
                        df.loc[df["female"] == 0, "fulltime"],
                        weights=df.loc[df["female"] == 0, "earnwt"],
                    )
                ),
                4,
            ),
            "ft_share_female": round(
                float(
                    np.average(
                        df.loc[df["female"] == 1, "fulltime"],
                        weights=df.loc[df["female"] == 1, "earnwt"],
                    )
                ),
                4,
            ),
            "ft_overwork50_male": round(ow_m, 4),
            "ft_overwork50_female": round(ow_f, 4),
            "all_ba_wk_gap_tier2": round(float(m_all_wk_t2.coef()["female"]), 4),
            "all_ba_hr_gap_tier2": round(float(m_all_hr_t2.coef()["female"]), 4),
            "ft_ba_wk_gap_tier2": round(float(m_ft_wk_t2.coef()["female"]), 4),
            "ft_ba_wk_gap_tier4_occ_hrs": round(float(m_ft_wk_t4.coef()["female"]), 4),
            "ft_ba_hr_gap_tier2": round(float(m_ft_hr_t2.coef()["female"]), 4),
            "ft_ba_hr_gap_tier4_occ": round(float(m_ft_hr_t4.coef()["female"]), 4),
            "n_detailed_occs": int(len(occ_df)),
            "cross_occ_slope_hr_gap_on_male_50h_prem": round(xocc_b, 4),
            "cross_occ_slope_se": round(xocc_se, 4),
        }
        summary_waves.append(w_row)
        print(
            f"[Cortes & Pan MORG {year}] N_all={len(df):,}, N_ft={len(df_ft):,} | "
            f"All_Wk_T2={w_row['all_ba_wk_gap_tier2']:.4f}, All_Hr_T2={w_row['all_ba_hr_gap_tier2']:.4f} | "
            f"FT_Wk_T4={w_row['ft_ba_wk_gap_tier4_occ_hrs']:.4f} | "
            f"XOcc_Slope={xocc_b:.3f} (SE={xocc_se:.3f}, J={len(occ_df)})"
        )

    summary = {"waves": summary_waves}
    (out_dir / "replication_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / "records.jsonl").write_text(
        "\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8"
    )
    return records, summary


if __name__ == "__main__":
    run_cortes_pan_morg_replication()
