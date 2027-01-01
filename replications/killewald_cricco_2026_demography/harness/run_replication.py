# SPDX-License-Identifier: MIT
"""Stata-free Python/R replication of Killewald & Cricco (2026, Demography).

'Trends in the US Gender Pay Gap: Narrowing Starting Points and Persistent Life Course Divergence'
(Harvard Dataverse doi:10.7910/DVN/NL3WTA; GitHub ninocricco/lifecourse_gendergap).

1. Parses the bundled upstream interactive Age-Period-Cohort output (`gendergap_apc_interactive.html`)
   to extract the authors' exact CPS ORG 1982-2023 birth-cohort-by-age gender wage ratio series
   and cross-validate our local CPS MORG rebuild.
2. Rebuilds Killewald & Cricco's synthetic-cohort life-course design (`1-producedata-org.R` and
   `2-data-prep-functions.R`) across all 17 local NBER CPS MORG waves (`1979-2023`, non-self-employed
   wage-and-salary workers aged 25-55, winsorized at 0.5th/99.5th weighted percentiles by wave),
   estimating labor-market starting-point gaps (ages 25-27), mid-career gaps (ages 35-37 and 45-47),
   and within-cohort life-course divergence (`age 45-47 minus age 25-27`) across decade birth cohorts
   (`1947-1956`, `1957-1966`, `1967-1976`, `1977-1986`, `1987-1996`) and across all four causal
   conditioning tiers (Tier 1 unconditional, Tier 2 schooling & race, Tier 3 adding hours mediators,
   and Tier 4 adding detailed Census occupation & industry colliders).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf

from gpg.paths import DATA_DIR
from gpg.schema import EstimateRecord

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))
from w2a_us_cps_ladder import PCE_2012_INDEX, _harmonize_education, _harmonize_race_wbho  # noqa: E402

from gpg.stata_tools import read_stata_file  # noqa: E402

STUDY_ID = "killewald_cricco_2026_demography"
STUDY_CITATION = (
    "Killewald, Alexandra, and Nino Jose Cricco (2026), "
    "'Trends in the US Gender Pay Gap: Narrowing Starting Points and Persistent Life Course Divergence', "
    "Demography (Harvard Dataverse doi:10.7910/DVN/NL3WTA; CPS ORG 1979-2023 cohort-lifecycle replication)"
)


def parse_upstream_apc_html(html_path: Path) -> dict[str, Any]:
    """Extract bundled cohort-by-year gender wage gap series from `gendergap_apc_interactive.html`."""
    txt = html_path.read_text(encoding="utf-8")
    m = re.search(
        r'Plotly\.newPlot\(\s*"period_div",\s*(\[.*?\])\s*,\s*\{',
        txt,
        flags=re.S,
    )
    if not m:
        raise ValueError(
            "Could not locate period_div Plotly traces in gendergap_apc_interactive.html"
        )
    traces = json.loads(m.group(1))
    agg_trend: dict[int, float] = {}
    cohort_rows: list[dict[str, Any]] = []
    for tr in traces:
        name = tr.get("name", "")
        xs = tr.get("x", [])
        ys = tr.get("y", [])
        if name == "Aggregate Trend":
            for yr, g in zip(xs, ys, strict=False):
                agg_trend[int(yr)] = round(float(g), 4)
        elif name.isdigit():
            by = int(name)
            for yr, g in zip(xs, ys, strict=False):
                yr_i = int(yr)
                age_i = yr_i - by
                # In gender_gap_viz_observed_buttons.py: gender_gap = (1 - Women/Men) * 100
                ratio = 1.0 - float(g) / 100.0
                cohort_rows.append(
                    {
                        "birthyear": by,
                        "year": yr_i,
                        "age": age_i,
                        "gap_pct": float(g),
                        "wm_ratio": ratio,
                        "log_wm_ratio": float(np.log(max(ratio, 1e-6))),
                    }
                )
    cdf = pd.DataFrame(cohort_rows)
    decade_summary: dict[str, Any] = {}
    for dec_label, lo, hi in (
        ("1947-1956", 1947, 1956),
        ("1957-1966", 1957, 1966),
        ("1967-1976", 1967, 1976),
        ("1977-1986", 1977, 1986),
        ("1987-1996", 1987, 1996),
    ):
        sub = cdf[(cdf["birthyear"] >= lo) & (cdf["birthyear"] <= hi)]
        s25 = sub[sub["age"].between(25, 27)]
        s35 = sub[sub["age"].between(35, 37)]
        s45 = sub[sub["age"].between(45, 47)]
        decade_summary[dec_label] = {
            "age25_27_gap_pct": round(float(s25["gap_pct"].mean()), 3) if len(s25) else None,
            "age25_27_log_ratio": round(float(s25["log_wm_ratio"].mean()), 5) if len(s25) else None,
            "age35_37_gap_pct": round(float(s35["gap_pct"].mean()), 3) if len(s35) else None,
            "age35_37_log_ratio": round(float(s35["log_wm_ratio"].mean()), 5) if len(s35) else None,
            "age45_47_gap_pct": round(float(s45["gap_pct"].mean()), 3) if len(s45) else None,
            "age45_47_log_ratio": round(float(s45["log_wm_ratio"].mean()), 5) if len(s45) else None,
        }
    return {
        "n_cohort_year_cells": len(cdf),
        "aggregate_gap_pct_selected_years": {
            str(k): agg_trend[k] for k in (1982, 1990, 2000, 2010, 2019, 2023) if k in agg_trend
        },
        "bundled_decade_cohort_summary": decade_summary,
    }


def _weighted_quantile(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    idx = np.argsort(vals)
    vs = vals[idx]
    ws = weights[idx]
    cdf = np.cumsum(ws) / np.sum(ws)
    return float(np.interp(q, cdf, vs))


def load_kc_org_panel() -> pd.DataFrame:
    """Load ages 25-55 non-self-employed wage/salary workers across 17 local CPS MORG waves (1979-2023)."""
    cps_dir = DATA_DIR / "raw" / "cps_morg"
    frames: list[pd.DataFrame] = []
    for dta_path in sorted(cps_dir.glob("morg*.dta")):
        year = int(dta_path.stem.replace("morg", ""))
        df, _ = read_stata_file(dta_path)
        age = pd.to_numeric(df["age"], errors="coerce")
        sex = pd.to_numeric(df["sex"], errors="coerce")
        earnwt = pd.to_numeric(df["earnwt"], errors="coerce")

        if year <= 1988:
            cls = pd.to_numeric(df["classer"], errors="coerce")
            is_ws = cls.isin([1, 2])
        elif year <= 1993:
            cls = pd.to_numeric(df["classer2"], errors="coerce")
            is_ws = cls.isin([1, 2, 3, 4])
        else:
            cls = pd.to_numeric(df["class94"], errors="coerce")
            if "class94p" in df.columns:
                cls = cls.fillna(pd.to_numeric(df["class94p"], errors="coerce"))
            is_ws = cls.isin([1, 2, 3, 4, 5])

        uhourse = pd.to_numeric(df["uhourse"], errors="coerce")
        hourslw = (
            pd.to_numeric(df["hourslw"], errors="coerce")
            if "hourslw" in df.columns
            else pd.Series(np.nan, index=df.index)
        )
        whourse = uhourse.where((uhourse >= 1) & (uhourse <= 98), np.nan)
        whourse = whourse.fillna(hourslw.where((hourslw >= 1) & (hourslw <= 98), np.nan))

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
        # Follow Killewald & Cricco `1-producedata-org.R` (`EARNHRLY2_EXCTIPS_TC_HRSPRED`):
        # direct hourly rate excluding tips/OT for hourly workers; topcode-adjusted weekly / hours for salaried
        hrwage = np.where(paid_hourly & (earnhre > 0), earnhre / 100.0, earnwke_tc / whourse)
        # Deflate to constant 2012 dollars so pooled multi-year cohort cells are in real terms
        real_hrwage = pd.Series(
            hrwage * (100.0 / PCE_2012_INDEX[year]), index=df.index, dtype=float
        )

        educ_years, educ_cat = _harmonize_education(df, year)
        wbho = _harmonize_race_wbho(df, year)
        state_col = "stfips" if "stfips" in df.columns else "state"
        state_id = pd.to_numeric(df[state_col], errors="coerce")

        for oc in ("occ18", "occ2012", "occ00", "occ80", "occ70"):
            if oc in df.columns:
                occ_col = oc
                break
        for ic in ("ind17", "ind02", "ind80", "ind70"):
            if ic in df.columns:
                ind_col = ic
                break
        occ_id = pd.to_numeric(df[occ_col], errors="coerce")
        ind_id = pd.to_numeric(df[ind_col], errors="coerce")

        keep = (
            age.between(25, 55)
            & sex.isin([1, 2])
            & is_ws
            & (earnwt > 0)
            & (whourse >= 1)
            & (real_hrwage > 0.50)
            & np.isfinite(real_hrwage)
            & educ_cat.notna()
            & state_id.notna()
            & occ_id.notna()
            & ind_id.notna()
        )
        rw = real_hrwage.loc[keep].to_numpy(float)
        wt = earnwt.loc[keep].to_numpy(float)
        # Killewald & Cricco `2-data-prep-functions.R` winsorization at 0.5th and 99.5th weighted percentiles by YEAR
        lo_w = _weighted_quantile(rw, wt, 0.005)
        hi_w = _weighted_quantile(rw, wt, 0.995)
        rw_win = np.clip(rw, lo_w, hi_w)

        age_k = age.loc[keep].astype(int).to_numpy()
        frames.append(
            pd.DataFrame(
                {
                    "year": year,
                    "age": age_k,
                    "birthyear": year - age_k,
                    "female": (sex.loc[keep] == 2).astype(int).to_numpy(),
                    "real_hrwage": rw_win,
                    "ln_hrwage": np.log(rw_win),
                    "earnwt": wt / 12.0,
                    "educ_years": educ_years.loc[keep].to_numpy(float),
                    "educ_cat": educ_cat.loc[keep].astype(int).to_numpy(),
                    "wbho": wbho.loc[keep].astype(int).to_numpy(),
                    "fulltime": (whourse.loc[keep] >= 35).astype(float).to_numpy(),
                    "ln_hours": np.log(whourse.loc[keep].to_numpy(float)),
                    "occ_year": year * 100000 + occ_id.loc[keep].astype(int).to_numpy(),
                    "ind_year": year * 100000 + ind_id.loc[keep].astype(int).to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def run_kc_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    base_dir = Path(__file__).resolve().parents[1]
    html_path = (
        base_dir
        / "upstream"
        / "extracted"
        / "lifecourse_gendergap-main"
        / "gendergap_apc_interactive.html"
    )
    bundled_summary = parse_upstream_apc_html(html_path)

    panel = load_kc_org_panel()
    cps_manifest = (DATA_DIR / "raw" / "cps_morg" / "morg2023.dta").resolve().as_posix()

    cohorts = [
        ("1957_1966", "1957-1966", 1957, 1966),
        ("1967_1976", "1967-1976", 1967, 1976),
        ("1977_1986", "1977-1986", 1977, 1986),
        ("1987_1996", "1987-1996", 1987, 1996),
    ]
    age_windows = [
        ("entry_25_27", "career-entry ages 25-27", 25, 27),
        ("mid_35_37", "mid-career ages 35-37", 35, 37),
        ("mature_45_47", "mature-career ages 45-47", 45, 47),
    ]

    records: list[EstimateRecord] = []
    cohort_results: dict[str, Any] = {}

    for c_slug, c_label, by_lo, by_hi in cohorts:
        c_sub = panel[(panel["birthyear"] >= by_lo) & (panel["birthyear"] <= by_hi)].copy()
        cohort_results[c_label] = {}

        for a_slug, a_desc, age_lo, age_hi in age_windows:
            cell = c_sub[c_sub["age"].between(age_lo, age_hi)].copy()
            if len(cell) < 500 or cell["female"].nunique() < 2:
                continue
            yr_min = int(cell["year"].min())
            yr_max = int(cell["year"].max())

            # Tier 1: Unconditional cohort-age log hourly wage gap (absorbing calendar year & exact age FE)
            m_t1 = pf.feols(
                "ln_hrwage ~ female | year + age", data=cell, weights="earnwt", vcov="hetero"
            )
            # Tier 2: Pre-career schooling & race benchmark
            m_t2 = pf.feols(
                "ln_hrwage ~ female + educ_years + C(educ_cat) + C(wbho) | year + age",
                data=cell,
                weights="earnwt",
                vcov="hetero",
            )
            # Tier 3: Adding full-time and log weekly hours mediators
            m_t3 = pf.feols(
                "ln_hrwage ~ female + educ_years + C(educ_cat) + C(wbho) + fulltime + ln_hours | year + age",
                data=cell,
                weights="earnwt",
                vcov="hetero",
            )
            # Tier 4: Adding detailed wave-specific Census occupation and industry colliders
            m_t4 = pf.feols(
                "ln_hrwage ~ female + educ_years + C(educ_cat) + C(wbho) + fulltime + ln_hours | year + age + occ_year + ind_year",
                data=cell,
                weights="earnwt",
                vcov="hetero",
            )

            # Also compute Killewald & Cricco arithmetic mean wage ratio log(Women / Men) for direct comparison to HTML
            wm = cell.loc[cell["female"] == 0, "earnwt"].to_numpy()
            wf = cell.loc[cell["female"] == 1, "earnwt"].to_numpy()
            mean_m = float(np.average(cell.loc[cell["female"] == 0, "real_hrwage"], weights=wm))
            mean_f = float(np.average(cell.loc[cell["female"] == 1, "real_hrwage"], weights=wf))
            kc_gap_pct = (1.0 - mean_f / mean_m) * 100.0

            cohort_results[c_label][a_slug] = {
                "n_obs": int(m_t1._N),
                "years": [yr_min, yr_max],
                "kc_mean_gap_pct": round(kc_gap_pct, 3),
                "t1_raw": round(float(m_t1.coef()["female"]), 5),
                "t1_se": round(float(m_t1.se()["female"]), 5),
                "t2_educ": round(float(m_t2.coef()["female"]), 5),
                "t2_se": round(float(m_t2.se()["female"]), 5),
                "t3_hours": round(float(m_t3.coef()["female"]), 5),
                "t3_se": round(float(m_t3.se()["female"]), 5),
                "t4_occ_ind": round(float(m_t4.coef()["female"]), 5),
                "t4_se": round(float(m_t4.se()["female"]), 5),
            }

            spec_defs = [
                (
                    f"kc_2026_coh_{c_slug}_{a_slug}_t1_raw",
                    m_t1,
                    dict(),
                    f"Tier 1 unconditional log hourly wage gap for {c_label} U.S. birth cohort at {a_desc} (observed in CPS MORG {yr_min}-{yr_max}; Killewald & Cricco 0.5/99.5% winsorized real wages, arithmetic gap={kc_gap_pct:.1f}%).",
                ),
                (
                    f"kc_2026_coh_{c_slug}_{a_slug}_t2_schooling",
                    m_t2,
                    dict(controls_education=True, controls_potential_exp=True),
                    f"Tier 2 schooling-and-cohort-adjusted log hourly wage gap for {c_label} birth cohort at {a_desc} controlling for harmonized education, race/ethnicity, exact age, and survey year ({yr_min}-{yr_max}).",
                ),
                (
                    f"kc_2026_coh_{c_slug}_{a_slug}_t3_hours",
                    m_t3,
                    dict(controls_education=True, controls_potential_exp=True, controls_hours=True),
                    f"Tier 3 hours-conditioned log hourly wage gap for {c_label} birth cohort at {a_desc} adding full-time status and log usual weekly hours ({yr_min}-{yr_max}).",
                ),
                (
                    f"kc_2026_coh_{c_slug}_{a_slug}_t4_occ_ind",
                    m_t4,
                    dict(
                        controls_education=True,
                        controls_potential_exp=True,
                        controls_hours=True,
                        controls_occupation=True,
                        controls_industry=True,
                    ),
                    f"Tier 4 job-cell-conditioned log hourly wage gap for {c_label} birth cohort at {a_desc} adding detailed Census occupation and industry FE ({yr_min}-{yr_max}).",
                ),
            ]

            for eid, mod, flags, note_txt in spec_defs:
                records.append(
                    EstimateRecord(
                        estimate_id=eid,
                        study_id=STUDY_ID,
                        study_citation=STUDY_CITATION,
                        publication_status="peer_reviewed",
                        estimand_family="log_wage_gap",
                        effect_size=round(float(mod.coef()["female"]), 6),
                        std_error=round(float(mod.se()["female"]), 6),
                        sample_size=int(mod._N),
                        country="United States",
                        year_start=yr_min,
                        year_end=yr_max,
                        pay_concept="hourly_log_wage",
                        female_minus_male_sign=True,
                        decomposition_reference="ols_cohort_age_cell",
                        source_type="replicated_harmonized",
                        table_ref="replications/killewald_cricco_2026_demography/harness/run_replication.py",
                        notes=note_txt,
                        provenance={
                            "paper_id": STUDY_ID,
                            "file_path": cps_manifest,
                            "source_type": "supplement_table",
                            "target_text": f"Computed {eid} across 17 local NBER CPS MORG waves (1979-2023) following ninocricco/lifecourse_gendergap R pipeline",
                        },
                        **flags,
                    )
                )

        # Within-cohort life-course divergence interaction (Age 45-47 minus Age 25-27, or Age 35-37 minus Age 25-27 for 1977-1986)
        target_late = (
            (45, 47, "45to47")
            if c_slug in ("1957_1966", "1967_1976")
            else ((35, 37, "35to37") if c_slug == "1977_1986" else None)
        )
        if target_late is not None:
            late_lo, late_hi, late_tag = target_late
            div_df = c_sub[
                c_sub["age"].between(25, 27) | c_sub["age"].between(late_lo, late_hi)
            ].copy()
            if (
                div_df["age"].between(25, 27).sum() >= 300
                and div_df["age"].between(late_lo, late_hi).sum() >= 300
            ):
                div_df["is_late"] = div_df["age"].between(late_lo, late_hi).astype(float)
                div_df["fem_x_late"] = div_df["female"] * div_df["is_late"]
                m_div_t1 = pf.feols(
                    "ln_hrwage ~ female + is_late + fem_x_late | year + age",
                    data=div_df,
                    weights="earnwt",
                    vcov="hetero",
                )
                m_div_t2 = pf.feols(
                    "ln_hrwage ~ female + is_late + fem_x_late + educ_years + C(educ_cat) + C(wbho) | year + age",
                    data=div_df,
                    weights="earnwt",
                    vcov="hetero",
                )
                for dtag, dmod, edu_flag in (
                    ("t1_raw", m_div_t1, False),
                    ("t2_schooling", m_div_t2, True),
                ):
                    records.append(
                        EstimateRecord(
                            estimate_id=f"kc_2026_coh_{c_slug}_lifecourse_div_{late_tag}_vs_25to27_{dtag}",
                            study_id=STUDY_ID,
                            study_citation=STUDY_CITATION,
                            publication_status="peer_reviewed",
                            estimand_family="relative_log_wage_growth",
                            effect_size=round(float(dmod.coef()["fem_x_late"]), 6),
                            std_error=round(float(dmod.se()["fem_x_late"]), 6),
                            sample_size=int(dmod._N),
                            country="United States",
                            year_start=int(div_df["year"].min()),
                            year_end=int(div_df["year"].max()),
                            pay_concept="hourly_log_wage_lifecourse_change",
                            female_minus_male_sign=True,
                            controls_education=edu_flag,
                            controls_potential_exp=edu_flag,
                            decomposition_reference="cohort_lifecourse_diff_in_diff",
                            source_type="replicated_harmonized",
                            table_ref="replications/killewald_cricco_2026_demography/harness/run_replication.py",
                            notes=(
                                f"Within-cohort life-course gender log wage divergence from ages 25-27 to ages {late_lo}-{late_hi} "
                                f"for {c_label} U.S. birth cohort ({dtag}; negative denotes widening female pay disadvantage over the life course)."
                            ),
                            provenance={
                                "paper_id": STUDY_ID,
                                "file_path": cps_manifest,
                                "source_type": "supplement_table",
                                "target_text": f"Computed within-cohort life-course divergence for {c_label} across local CPS MORG waves",
                            },
                        )
                    )

    summary = {
        "upstream_bundled_html": bundled_summary,
        "local_cps_morg_cohort_lifecycle": cohort_results,
    }
    out_dir = Path(__file__).resolve().parent
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "estimates.json").write_text(
        json.dumps([r.model_dump() for r in records], indent=2), encoding="utf-8"
    )
    return records, summary


if __name__ == "__main__":
    recs, summ = run_kc_replication()
    print(f"Killewald & Cricco (2026): generated {len(recs)} EstimateRecord rows.")
    print(
        "Bundled HTML decade summary:",
        json.dumps(summ["upstream_bundled_html"]["bundled_decade_cohort_summary"], indent=2),
    )
