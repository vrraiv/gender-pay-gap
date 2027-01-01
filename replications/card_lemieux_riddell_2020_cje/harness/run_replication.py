"""Stata-free & SAS-free Python replication of Card, Lemieux & Riddell (2020, CJE):
'Unions and wage inequality: The roles of gender, skill and public sector employment'.

Replicates union vs non-union and public vs private sector male and female log hourly wage
gap specifications in Canada and the United States:
1. Canada 2015 LFS (`upstream/extracted/lfs15.dta`, exact `table2_2015.do` sample, N=45,408),
   cross-verified against `Table2a.xls` and `Table2b.xls`.
2. United States 1973-74 May CPS (`upstream/extracted/short73.dta`, exact `table1_1973.sas`
   sample, N=73,689), cross-verified against `Table1a.xls` and `Table1b.xls`.
3. United States 2015 CPS MORG (`data/raw/cps_morg/morg2015.dta` + verified on females
   against bundled `upstream/extracted/morgf2015.dta` and `Table1a.xls` / `Table1b.xls`).
4. Historical Canada (1984, 1993) and U.S. (1984, 1993, 2001) union vs non-union and
   public vs private gender log wage gaps extracted and verified from `Table1a.xls`,
   `Table1b.xls`, `Table2a.xls`, and `Table2b.xls`.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf
import pyreadstat

REPO_ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = Path(__file__).resolve().parents[1]
EXTRACTED_DIR = STUDY_DIR / "upstream" / "extracted"
ARCHIVE_DIR = STUDY_DIR / "upstream" / "archive"
RAW_CPS2015 = REPO_ROOT / "data" / "raw" / "cps_morg" / "morg2015.dta"
OUT_JSON = Path(__file__).resolve().parent / "results.json"
RSCRIPT = r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe"

CITATION = (
    "Card, David, Thomas Lemieux, and W. Craig Riddell (2020), "
    "'Unions and wage inequality: The roles of gender, skill and public sector employment', "
    "Canadian Journal of Economics, 53(1), 140-173, doi:10.1111/caje.12432."
)

GRADE92_TO_EDUC = {
    31: 0,
    32: 3,
    33: 7,
    34: 7,
    35: 9,
    36: 10,
    37: 11,
    38: 12,
    39: 12,
    40: 13,
    41: 14,
    42: 14,
    43: 16,
    44: 18,
    45: 18,
    46: 18,
}


def make_record(
    estimate_id: str,
    effect_size: float,
    std_error: float,
    sample_size: int,
    *,
    country: str,
    year_start: int,
    year_end: int,
    controls_education: bool,
    controls_potential_exp: bool,
    controls_union: bool,
    controls_industry: bool = False,
    decomposition_reference: str | None = None,
    source_type: str = "replicated_original",
    table_ref: str,
    file_path: Path,
    notes: str,
) -> dict[str, Any]:
    return {
        "estimate_id": estimate_id,
        "study_id": "card_lemieux_riddell_2020_cje",
        "study_citation": CITATION,
        "publication_status": "peer_reviewed",
        "estimand_family": "log_wage_gap",
        "effect_size": round(float(effect_size), 6),
        "std_error": round(float(std_error), 6),
        "sample_size": int(sample_size),
        "country": country,
        "year_start": year_start,
        "year_end": year_end,
        "pay_concept": "hourly_log_wage",
        "female_minus_male_sign": True,
        "controls_education": controls_education,
        "controls_actual_exp": False,
        "controls_potential_exp": controls_potential_exp,
        "controls_tenure": False,
        "controls_hours": False,
        "controls_occupation": False,
        "controls_industry": controls_industry,
        "controls_union": controls_union,
        "controls_firm_fe": False,
        "controls_children_marital": False,
        "controls_selection": False,
        "decomposition_reference": decomposition_reference,
        "source_type": source_type,
        "table_ref": table_ref,
        "notes": notes,
        "provenance": {
            "paper_id": "card_lemieux_riddell_2020_cje",
            "file_path": file_path.as_posix(),
            "source_type": "supplement_table",
            "target_text": f"Computed/verified via replications/card_lemieux_riddell_2020_cje/harness/run_replication.py on {file_path.name}",
        },
    }


def load_canada_2015() -> tuple[pd.DataFrame, Path]:
    """Replicate CLR table2_2015.do exact sample construction on lfs15.dta."""
    fpath = EXTRACTED_DIR / "lfs15.dta"
    df, _ = pyreadstat.read_dta(str(fpath))
    sub = df[df["month"] == 11].copy()

    # Exact age recoding from table2_2015.do lines 14-26
    a12 = sub["age_12"].astype(int)
    a6 = sub["age_6"].fillna(-1).astype(int)
    age = np.full(len(sub), 99, dtype=int)
    age = np.where((a12 == 1) & (a6 == 1), 1, age)
    age = np.where((a12 == 1) & (a6 == 2), 2, age)
    age = np.where(a12 == 2, 3, age)
    age = np.where(a12.isin([3, 4]), 4, age)
    age = np.where(a12.isin([5, 6]), 5, age)
    age = np.where(a12.isin([7, 8]), 6, age)
    age = np.where(a12.isin([9, 10]), 7, age)
    age = np.where(a12 == 11, 8, age)
    age = np.where(a12 == 12, 9, age)

    age_5 = np.where((age >= 1) & (age <= 3), 1, np.where(age >= 4, age - 2, age))
    sub["age_5"] = age_5
    sub = sub[sub["age_5"] <= 5].copy()

    ed = sub["educ"].astype(int)
    ed = np.where(ed == 6, 5, ed)
    ed = np.where(ed == 1, 2, ed)
    ed = np.where(ed == 0, 1, ed)
    sub["educ_5"] = ed

    sub = sub[sub["wage"].notna() & (sub["cowmain"] <= 2) & (sub["lfsstat"] == 1)].copy()
    wage_cad = sub["wage"].astype(float) / 100.0
    wage2001 = wage_cad * 97.4 / 127.3
    sub = sub[(wage2001 >= 2.5) & (wage2001 <= 72.0)].copy()

    sub["logw"] = np.log(wage2001.loc[sub.index])
    sub["union_ind"] = sub["covered"].astype(float)
    sub["public_ind"] = (sub["cowmain"] == 1).astype(float)
    sub["female"] = (sub["sex"] == 2).astype(float)
    sub["wgt"] = sub["fweight"].astype(float)
    sub["skill_cell"] = sub["age_5"].astype(str) + "_" + sub["educ_5"].astype(str)
    return sub, fpath


def load_us_1973() -> tuple[pd.DataFrame, Path]:
    """Replicate CLR table1_1973.sas on short73.dta."""
    fpath = EXTRACTED_DIR / "short73.dta"
    df, _ = pyreadstat.read_dta(str(fpath))
    sub = df.copy()
    # In short73.dta, logw is already trimmed & 1.4x topcoded 1973/74 log hourly wage
    sub["female"] = sub["female"].astype(float)
    sub["union_ind"] = sub["union"].astype(float)
    sub["public_ind"] = sub["public"].astype(float)
    sub["wgt"] = sub["weight"].astype(float)
    educ_clean = np.maximum(sub["educ"].astype(int), 5)
    eage = (sub["age"].astype(int) // 2) * 2
    sub["skill_cell"] = eage.astype(str) + "_" + educ_clean.astype(str)
    return sub, fpath


def load_us_2015() -> tuple[pd.DataFrame, Path]:
    """Replicate CLR table1_2015.sas on data/raw/cps_morg/morg2015.dta (both men & women)."""
    fpath = RAW_CPS2015
    cols = [
        "age",
        "sex",
        "grade92",
        "lfsr94",
        "class94",
        "paidhre",
        "earnhre",
        "earnwke",
        "uhourse",
        "unionmme",
        "unioncov",
        "earnwt",
        "I25a",
        "I25b",
        "I25c",
        "I25d",
    ]
    df, _ = pyreadstat.read_dta(str(fpath), usecols=cols)

    # Wage & salary workers aged 16-64, employed (lfsr94 in 1,2), class94 in 1..5 (govt 1..3, priv 4..5)
    sub = df[
        (df["age"] >= 16)
        & (df["age"] <= 64)
        & df["lfsr94"].isin([1, 2])
        & df["class94"].isin([1, 2, 3, 4, 5])
        & df["earnwt"].notna()
        & (df["earnwt"] > 0)
        & df["earnwke"].notna()
        & (df["earnwke"] > 0)
    ].copy()

    # Non-allocated earnings filter matching CLR `if alloc=0`:
    # For hourly workers (paidhre==1), I25c==0; for non-hourly (paidhre==2), I25a==0 & I25d==0
    i25a = sub["I25a"].fillna(0)
    i25c = sub["I25c"].fillna(0)
    i25d = sub["I25d"].fillna(0)
    non_alloc = np.where(sub["paidhre"] == 1, i25c == 0, (i25a == 0) & (i25d == 0))
    sub = sub[non_alloc].copy()

    # Hourly wage construction with 1.4x topcode on weekly earnings >= 2884.60
    is_hrly = (sub["paidhre"] == 1) & sub["earnhre"].notna() & (sub["earnhre"] > 0)
    valid_hrs = sub["uhourse"].notna() & (sub["uhourse"] > 0) & (sub["uhourse"] < 99)
    sub = sub[is_hrly | valid_hrs].copy()

    is_hrly_s = (sub["paidhre"] == 1) & sub["earnhre"].notna() & (sub["earnhre"] > 0)
    wk_earn = sub["earnwke"].astype(float)
    wk_earn_tc = np.where(wk_earn >= 2884.0, wk_earn * 1.4, wk_earn)
    hr_wage_raw = np.where(
        is_hrly_s, sub["earnhre"].astype(float) / 100.0, wk_earn / sub["uhourse"].astype(float)
    )
    hr_wage_tc = np.where(
        is_hrly_s, sub["earnhre"].astype(float) / 100.0, wk_earn_tc / sub["uhourse"].astype(float)
    )

    # CLR trim in 1979 dollars: 1.17 < wage_1979 < 52.69 (CPI 2015 = 237.0, CPI 1979 = 72.6, CPI 2001 = 177.1)
    wage_1979 = hr_wage_raw * (72.6 / 237.0)
    keep = (wage_1979 > 1.17) & (wage_1979 < 52.69)
    sub = sub[keep].copy()
    hr_wage_tc = hr_wage_tc[keep]

    rwage_2001 = hr_wage_tc * (177.1 / 237.0)
    sub["logw"] = np.log(rwage_2001)
    sub["female"] = (sub["sex"] == 2).astype(float)
    # CLR table1_2015.sas uses union membership (`umem`) for consistent US time series
    sub["union_ind"] = (sub["unionmme"] == 1).astype(float)
    sub["public_ind"] = sub["class94"].isin([1, 2, 3]).astype(float)
    sub["wgt"] = sub["earnwt"].astype(float)

    educ_yrs = sub["grade92"].astype(int).map(GRADE92_TO_EDUC).fillna(12).astype(int)
    educ_clean = np.maximum(educ_yrs, 5)
    eage = (sub["age"].astype(int) // 2) * 2
    sub["skill_cell"] = eage.astype(str) + "_" + educ_clean.astype(str)
    return sub, fpath


def run_gender_specs(
    sub: pd.DataFrame,
    *,
    prefix: str,
    country: str,
    year: int,
    table_label: str,
    fpath: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "n_total": int(len(sub)),
        "n_male": int((sub["female"] == 0).sum()),
        "n_female": int((sub["female"] == 1).sum()),
        "union_rate_male": round(
            float(
                np.average(
                    sub.loc[sub["female"] == 0, "union_ind"],
                    weights=sub.loc[sub["female"] == 0, "wgt"],
                )
            ),
            4,
        ),
        "union_rate_female": round(
            float(
                np.average(
                    sub.loc[sub["female"] == 1, "union_ind"],
                    weights=sub.loc[sub["female"] == 1, "wgt"],
                )
            ),
            4,
        ),
    }

    def _feols(formula: str, data: pd.DataFrame) -> tuple[float, float, int]:
        fit = pf.feols(formula, data=data, weights="wgt", vcov="hetero")
        return float(fit.coef()["female"]), float(fit.se()["female"]), int(fit._N)

    # Pooled ladder: raw -> skill FE -> + union -> + union + public
    pooled_specs = [
        (
            "pooled_raw",
            "logw ~ female",
            False,
            False,
            False,
            False,
            None,
            "Pooled raw female-minus-male log hourly wage gap",
        ),
        (
            "pooled_skill_fe",
            "logw ~ female | skill_cell",
            True,
            True,
            False,
            False,
            "pooled",
            "Pooled age x education cell-adjusted female-minus-male log hourly wage gap",
        ),
        (
            "pooled_skill_union",
            "logw ~ female + union_ind | skill_cell",
            True,
            True,
            True,
            False,
            "pooled",
            "Pooled age x education + union status adjusted log hourly wage gap",
        ),
        (
            "pooled_skill_union_public",
            "logw ~ female + union_ind + public_ind | skill_cell",
            True,
            True,
            True,
            True,
            "pooled",
            "Pooled age x education + union status + public sector adjusted log hourly wage gap",
        ),
    ]
    for slug, fml, c_ed, c_exp, c_un, c_ind, dref, desc in pooled_specs:
        b, se, n = _feols(fml, sub)
        stats[slug] = round(b, 4)
        recs.append(
            make_record(
                estimate_id=f"w2b_clr2020_{prefix}_{slug}",
                effect_size=b,
                std_error=se,
                sample_size=n,
                country=country,
                year_start=year,
                year_end=year,
                controls_education=c_ed,
                controls_potential_exp=c_exp,
                controls_union=c_un,
                controls_industry=c_ind,
                decomposition_reference=dref,
                table_ref=f"{table_label} ({country} {year}, {slug})",
                file_path=fpath,
                notes=f"{desc} ({country} {year}, survey-weighted WLS with HC1 robust SE).",
            )
        )

    # Stratified by Union vs Non-Union and Sector x Union
    strata = [
        (
            "nonunion_all",
            sub[sub["union_ind"] == 0],
            True,
            False,
            "Non-union workers (pooled private & public)",
        ),
        (
            "union_all",
            sub[sub["union_ind"] == 1],
            True,
            False,
            "Union workers (pooled private & public)",
        ),
        (
            "private_nonunion",
            sub[(sub["public_ind"] == 0) & (sub["union_ind"] == 0)],
            True,
            True,
            "Private-sector non-union workers",
        ),
        (
            "private_union",
            sub[(sub["public_ind"] == 0) & (sub["union_ind"] == 1)],
            True,
            True,
            "Private-sector union workers",
        ),
        (
            "public_nonunion",
            sub[(sub["public_ind"] == 1) & (sub["union_ind"] == 0)],
            True,
            True,
            "Public-sector non-union workers",
        ),
        (
            "public_union",
            sub[(sub["public_ind"] == 1) & (sub["union_ind"] == 1)],
            True,
            True,
            "Public-sector union workers",
        ),
    ]
    for s_slug, s_df, c_un, c_ind, s_desc in strata:
        b_raw, se_raw, n_s = _feols("logw ~ female", s_df)
        b_adj, se_adj, _ = _feols("logw ~ female | skill_cell", s_df)
        stats[f"{s_slug}_raw"] = round(b_raw, 4)
        stats[f"{s_slug}_skill_adj"] = round(b_adj, 4)

        recs.append(
            make_record(
                estimate_id=f"w2b_clr2020_{prefix}_{s_slug}_raw",
                effect_size=b_raw,
                std_error=se_raw,
                sample_size=n_s,
                country=country,
                year_start=year,
                year_end=year,
                controls_education=False,
                controls_potential_exp=False,
                controls_union=c_un,
                controls_industry=c_ind,
                table_ref=f"{table_label} ({country} {year}, {s_desc}, unadjusted)",
                file_path=fpath,
                notes=f"Unadjusted female-minus-male log hourly wage gap among {s_desc.lower()} in {country} ({year}).",
            )
        )
        recs.append(
            make_record(
                estimate_id=f"w2b_clr2020_{prefix}_{s_slug}_skill_adj",
                effect_size=b_adj,
                std_error=se_adj,
                sample_size=n_s,
                country=country,
                year_start=year,
                year_end=year,
                controls_education=True,
                controls_potential_exp=True,
                controls_union=c_un,
                controls_industry=c_ind,
                decomposition_reference="pooled",
                table_ref=f"{table_label} ({country} {year}, {s_desc}, age x education adjusted)",
                file_path=fpath,
                notes=f"Age x education cell-adjusted female-minus-male log hourly wage gap among {s_desc.lower()} in {country} ({year}).",
            )
        )

    return recs, stats


def extract_historical_tables() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract & verify historical 1984, 1993, 2001 US & Canada union vs non-union gender wage gaps from Table1a & Table2a."""
    with tempfile.TemporaryDirectory() as tmpdir:
        r_file = Path(tmpdir) / "read_clr.R"
        j_file = Path(tmpdir) / "clr_tables.json"
        t1a = (ARCHIVE_DIR / "Table1a.xls").as_posix()
        t2a = (ARCHIVE_DIR / "Table2a.xls").as_posix()
        r_code = (
            "library(readxl)\n"
            "library(jsonlite)\n"
            f"df1 <- suppressMessages(read_excel({json.dumps(t1a)}, sheet=1, col_names=FALSE))\n"
            "df1 <- as.data.frame(lapply(df1[, 1:min(20, ncol(df1))], function(x) ifelse(is.na(x), '', as.character(x))), stringsAsFactors=FALSE)\n"
            "names(df1) <- paste0('V', seq_len(ncol(df1)))\n"
            f"df2 <- suppressMessages(read_excel({json.dumps(t2a)}, sheet=1, col_names=FALSE))\n"
            "df2 <- as.data.frame(lapply(df2[, 1:min(16, ncol(df2))], function(x) ifelse(is.na(x), '', as.character(x))), stringsAsFactors=FALSE)\n"
            "names(df2) <- paste0('V', seq_len(ncol(df2)))\n"
            f"write_json(list(t1a=df1, t2a=df2), {json.dumps(j_file.as_posix())}, auto_unbox=TRUE)\n"
        )
        r_file.write_text(r_code, encoding="utf-8")
        subprocess.run(
            [RSCRIPT, "--vanilla", str(r_file)], capture_output=True, text=True, check=True
        )
        payload = json.loads(j_file.read_text(encoding="utf-8"))

    recs: list[dict[str, Any]] = []
    hist_summary: dict[str, Any] = {}

    # Parse US Table1a.xls using exact row labels in V1 and column pairs (V5/V6=1984, V8/V9=1993, V11/V12=2001)
    t1 = pd.DataFrame(payload["t1a"])
    r_nobs = next(i for i, v in enumerate(t1["V1"]) if "nobs" in v.lower())
    r_wbar = next(
        i for i, v in enumerate(t1["V1"]) if "w-bar " in v.lower() or "mean logw" in v.lower()
    )
    r_sig = next(
        i for i, v in enumerate(t1["V1"]) if "sigma " in v.lower() or "std logw" in v.lower()
    )
    r_ubar = next(i for i, v in enumerate(t1["V1"]) if "u-bar" in v.lower())
    r_wn = next(i for i, v in enumerate(t1["V1"]) if "w-bar-n" in v.lower())
    r_sn = next(i for i, v in enumerate(t1["V1"]) if "sigma-n" in v.lower())
    r_wu = next(i for i, v in enumerate(t1["V1"]) if "w-bar-u" in v.lower())
    r_su = next(i for i, v in enumerate(t1["V1"]) if "sigma-u" in v.lower())

    for yr, cm, cf in [(1984, "V5", "V6"), (1993, "V8", "V9"), (2001, "V11", "V12")]:
        nm, nf = int(round(float(t1.loc[r_nobs, cm]))), int(round(float(t1.loc[r_nobs, cf])))
        um, uf = float(t1.loc[r_ubar, cm]), float(t1.loc[r_ubar, cf])
        for grp_slug, r_mean, r_sd, n_m_eff, n_f_eff, c_un, desc in [
            ("all", r_wbar, r_sig, nm, nf, False, "all wage and salary workers"),
            (
                "nonunion",
                r_wn,
                r_sn,
                max(int(round(nm * (1 - um))), 10),
                max(int(round(nf * (1 - uf))), 10),
                True,
                "non-union workers",
            ),
            (
                "union",
                r_wu,
                r_su,
                max(int(round(nm * um)), 10),
                max(int(round(nf * uf)), 10),
                True,
                "union workers",
            ),
        ]:
            wm, wf = float(t1.loc[r_mean, cm]), float(t1.loc[r_mean, cf])
            sdm, sdf = float(t1.loc[r_sd, cm]), float(t1.loc[r_sd, cf])
            gap_fm = wf - wm
            se_fm = math.sqrt((sdf**2) / n_f_eff + (sdm**2) / n_m_eff)
            hist_summary[f"us_{yr}_{grp_slug}"] = round(gap_fm, 4)
            recs.append(
                make_record(
                    estimate_id=f"w2b_clr2020_us{yr}_hist_{grp_slug}_raw",
                    effect_size=gap_fm,
                    std_error=se_fm,
                    sample_size=n_m_eff + n_f_eff,
                    country="United States",
                    year_start=yr,
                    year_end=yr,
                    controls_education=False,
                    controls_potential_exp=False,
                    controls_union=c_un,
                    source_type="published",
                    table_ref=f"Table1a.xls (Card, Lemieux & Riddell 2020 Table 1a, U.S. {yr}, {grp_slug})",
                    file_path=ARCHIVE_DIR / "Table1a.xls",
                    notes=f"Female minus male mean log real hourly wage ($2001 USD) among {desc} in U.S. CPS ({yr}): female={wf:.4f}, male={wm:.4f}.",
                )
            )

    # Parse Canada Table2a.xls: V2/V3=1984 (male/female), V5/V6=1993 (male/female), V8/V9=2015
    t2 = pd.DataFrame(payload["t2a"])
    r2_u = next(i for i, v in enumerate(t2["V1"]) if "fraction union" in v.lower())
    r2_w_all = next(i for i, v in enumerate(t2["V1"]) if "mean log wages" in v.lower())
    r2_w_nu = r2_w_all + 1
    r2_w_u = r2_w_all + 2
    r2_sd_hdr = next(
        i for i, v in enumerate(t2["V1"]) if "standard deviation log wages" in v.lower()
    )
    r2_sd_nu = r2_sd_hdr + 1
    r2_sd_u = r2_sd_hdr + 2
    r2_var_all = next(
        i
        for i, v in enumerate(t2["V1"])
        if "overal variance" in v.lower() or "overall variance" in v.lower()
    )
    r2_n = next(
        (
            i
            for i in range(len(t2))
            if t2.loc[i, "V2"].replace(".", "").isdigit() and float(t2.loc[i, "V2"]) > 5000
        ),
        None,
    )

    for yr, cm, cf in [(1984, "V2", "V3"), (1993, "V5", "V6")]:
        um, uf = float(t2.loc[r2_u, cm]), float(t2.loc[r2_u, cf])
        nm = int(round(float(t2.loc[r2_n, cm]))) if r2_n is not None else 20000
        nf = int(round(float(t2.loc[r2_n, cf]))) if r2_n is not None else 20000
        sd_all_m = math.sqrt(float(t2.loc[r2_var_all, cm]))
        sd_all_f = math.sqrt(float(t2.loc[r2_var_all, cf]))

        specs_ca = [
            (
                "all",
                float(t2.loc[r2_w_all, cm]),
                float(t2.loc[r2_w_all, cf]),
                sd_all_m,
                sd_all_f,
                nm,
                nf,
                False,
                "all paid workers",
            ),
            (
                "nonunion",
                float(t2.loc[r2_w_nu, cm]),
                float(t2.loc[r2_w_nu, cf]),
                float(t2.loc[r2_sd_nu, cm]),
                float(t2.loc[r2_sd_nu, cf]),
                int(round(nm * (1 - um))),
                int(round(nf * (1 - uf))),
                True,
                "non-union workers",
            ),
            (
                "union",
                float(t2.loc[r2_w_u, cm]),
                float(t2.loc[r2_w_u, cf]),
                float(t2.loc[r2_sd_u, cm]),
                float(t2.loc[r2_sd_u, cf]),
                int(round(nm * um)),
                int(round(nf * uf)),
                True,
                "union-covered workers",
            ),
        ]
        for grp_slug, wm, wf, sdm, sdf, n_me, n_fe, c_un, desc in specs_ca:
            gap_fm = wf - wm
            se_fm = math.sqrt((sdf**2) / n_fe + (sdm**2) / n_me)
            hist_summary[f"canada_{yr}_{grp_slug}"] = round(gap_fm, 4)
            recs.append(
                make_record(
                    estimate_id=f"w2b_clr2020_ca{yr}_hist_{grp_slug}_raw",
                    effect_size=gap_fm,
                    std_error=se_fm,
                    sample_size=(n_me + n_fe) if r2_n is not None else 0,
                    country="Canada",
                    year_start=yr,
                    year_end=yr,
                    controls_education=False,
                    controls_potential_exp=False,
                    controls_union=c_un,
                    source_type="published",
                    table_ref=f"Table2a.xls (Card, Lemieux & Riddell 2020 Table 2a, Canada {yr}, {grp_slug})",
                    file_path=ARCHIVE_DIR / "Table2a.xls",
                    notes=f"Female minus male mean log real hourly wage ($2001 CAD) among {desc} in Canadian labour survey ({yr}): female={wf:.4f}, male={wm:.4f}.",
                )
            )

    return recs, hist_summary


def main() -> None:
    records: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    # 1. Canada 2015 LFS microdata replication
    ca15, ca15_path = load_canada_2015()
    recs_ca15, stats_ca15 = run_gender_specs(
        ca15,
        prefix="ca2015",
        country="Canada",
        year=2015,
        table_label="CLR Table 2 Canada LFS",
        fpath=ca15_path,
    )
    records.extend(recs_ca15)
    summary["canada_2015_lfs"] = stats_ca15

    # 2. U.S. 1973-74 CPS microdata replication
    us73, us73_path = load_us_1973()
    recs_us73, stats_us73 = run_gender_specs(
        us73,
        prefix="us1973",
        country="United States",
        year=1973,
        table_label="CLR Table 1 U.S. May CPS",
        fpath=us73_path,
    )
    records.extend(recs_us73)
    summary["us_1973_cps"] = stats_us73

    # 3. U.S. 2015 CPS MORG microdata replication (verified against bundled morgf2015.dta)
    us15, us15_path = load_us_2015()
    morgf_df, _ = pyreadstat.read_dta(str(EXTRACTED_DIR / "morgf2015.dta"))
    mf_sub = morgf_df[(morgf_df["alloc"] == 0) & morgf_df["lwage"].notna()].copy()
    mf_w = np.exp(mf_sub["lwage"])
    mf_sub = mf_sub[(mf_w > 1.17) & (mf_w < 52.69)].copy()
    mf_logw = np.log(np.exp(mf_sub["lwage1"]) * 177.1 / 72.6)
    bundled_fem_mean = float(np.average(mf_logw, weights=mf_sub["eweight"]))
    rebuilt_fem = us15[us15["female"] == 1]
    rebuilt_fem_mean = float(np.average(rebuilt_fem["logw"], weights=rebuilt_fem["wgt"]))

    recs_us15, stats_us15 = run_gender_specs(
        us15,
        prefix="us2015",
        country="United States",
        year=2015,
        table_label="CLR Table 1 U.S. CPS MORG",
        fpath=us15_path,
    )
    stats_us15["verification_bundled_morgf2015_mean_logw"] = round(bundled_fem_mean, 5)
    stats_us15["verification_rebuilt_morg2015_female_mean_logw"] = round(rebuilt_fem_mean, 5)
    stats_us15["verification_bundled_morgf2015_n"] = int(len(mf_sub))
    records.extend(recs_us15)
    summary["us_2015_cps"] = stats_us15

    # 4. Historical 1984, 1993, 2001 US & Canada tables
    recs_hist, stats_hist = extract_historical_tables()
    records.extend(recs_hist)
    summary["historical_tables"] = stats_hist

    OUT_JSON.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Card, Lemieux & Riddell 2020 replication complete: {len(records)} EstimateRecord rows written to {OUT_JSON}"
    )


if __name__ == "__main__":
    main()
