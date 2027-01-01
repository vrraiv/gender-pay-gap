"""OWW3 Global Occupational Wages Replication Harness (Oostendorp 2009 WBER / Freeman & Oostendorp 2020).

Loads `oww1953_2008_release1.0.dta` (206,449 country-occupation-year cells across
192 territories/countries in 1953-2008; 171 countries across 161 narrow occupations in 1983-2008)
via `pyreadstat`, together with the country-period within-occupation male and female log wage
calibration differentials published in Tables A.2-A.4 of the official NBER OWW3 Technical Document
(`Technical_document_OWW_1953-2008_release1.0.docx`).

Estimates in `pyfixest.feols` (clustered by country):
1. Calibrated within-occupation log female-to-male wage gaps (`log_wage ~ female | country_code + y4 + y0`)
   overall (1983-2008 hourly and monthly, Oostendorp's 1983-1999 window, and historical 1953-1982 hourly),
   by World Bank income group (High-Income OECD vs Developing Economies), and across decades
   (1980s, 1990s, 2000s), both cell-weighted and country-equal-weighted.
2. Between-occupation gender segregation log wage gaps directly across all 206,283 OWW3 cells
   (171 countries in 1983-2008 / 192 countries in 1953-2008), comparing historically female-typed
   occupations against male/mixed occupations within country-year, ISIC-88 industry, and ISCO-88 skill major group.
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
import pyreadstat

ROOT = Path(__file__).resolve().parents[3]
DTA_PATH = (
    ROOT
    / "replications"
    / "oostendorp_2009_wber"
    / "upstream"
    / "extracted"
    / "oww1953_2008_release1.0.dta"
)
HARNESS_DIR = Path(__file__).resolve().parent
DOCX_PATH = HARNESS_DIR / "Technical_document_OWW_1953-2008_release1.0.docx"
CALIB_CSV_PATH = HARNESS_DIR / "oww3_gender_calibration_tables_A2_A4.csv"
OUT_PATH = HARNESS_DIR / "results.json"

# Pre-2008 World Bank High-Income OECD economies
HIGH_INCOME_OECD = {
    "AUS",
    "AUT",
    "BEL",
    "CAN",
    "CHE",
    "DEU",
    "DNK",
    "ESP",
    "FIN",
    "FRA",
    "GBR",
    "GRC",
    "IRL",
    "ISL",
    "ITA",
    "JPN",
    "KOR",
    "LUX",
    "NLD",
    "NOR",
    "NZL",
    "PRT",
    "SWE",
    "USA",
}

# Historically female-dominated ILO October Inquiry narrow occupations (Appendix B of OWW3 Technical Document)
FEMALE_TYPED_OCC_Y4 = {
    25,  # Thread and yarn spinner
    27,  # Cloth weaver (machine)
    30,  # Sewing-machine operator (wearing apparel)
    35,  # Shoe sewer (machine)
    45,  # Stenographer-typist (printing/publishing)
    61,  # Occupational health nurse
    91,  # Stenographer-typist (wholesale trade)
    93,  # Salesperson (wholesale)
    95,  # Cash desk cashier
    96,  # Salesperson (retail grocery)
    97,  # Hotel receptionist
    100,  # Room attendant or chambermaid
    120,  # Airline ground receptionist
    121,  # Aircraft cabin attendant
    128,  # Telephone switchboard operator
    130,  # Stenographer-typist (banks)
    132,  # Book-keeping machine operator
    134,  # Stenographer-typist (insurance)
    140,  # Stenographer-typist (public administration)
    150,  # First-level education teacher
    151,  # Kindergarten teacher
    154,  # Professional nurse (general)
    155,  # Auxiliary nurse
}


def parse_calibration_tables() -> pd.DataFrame:
    """Parse Tables A.2, A.3, and A.4 from official NBER OWW3 Technical Document XML."""
    with zipfile.ZipFile(DOCX_PATH) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    tables = root.findall(".//w:tbl", ns)

    rows_out: list[dict[str, Any]] = []
    specs = [
        (8, "hourly_1953_1982", 1953, 1982, "hourly"),
        (9, "hourly_1983_2008", 1983, 2008, "hourly"),
        (10, "monthly_1983_2008", 1983, 2008, "monthly"),
    ]
    for tidx, table_id, y_start, y_end, pay_period in specs:
        tbl = tables[tidx]
        for tr in tbl.findall(".//w:tr", ns)[1:]:
            cells = tr.findall(".//w:tc", ns)
            if len(cells) < 4:
                continue
            vals, italics = [], []
            for c in cells[:4]:
                txt = "".join(t.text or "" for t in c.findall(".//w:t", ns)).strip()
                has_i = c.find(".//w:i", ns) is not None
                vals.append(txt)
                italics.append(has_i)
            y1, _, male_s, fem_s = vals
            if not y1 or male_s in ("", ".") or fem_s in ("", "."):
                continue
            try:
                m_val, f_val = float(male_s), float(fem_s)
            except ValueError:
                continue
            rows_out.append(
                {
                    "table_id": table_id,
                    "pay_period": pay_period,
                    "period_start": y_start,
                    "period_end": y_end,
                    "y1": y1,
                    "male_factor": m_val,
                    "female_factor": f_val,
                    "female_minus_male_log_gap": round(f_val - m_val, 6),
                    "male_italic_pooled": bool(italics[2]),
                    "female_italic_pooled": bool(italics[3]),
                    "both_country_specific": bool((not italics[2]) and (not italics[3])),
                    "any_country_specific": bool(not (italics[2] and italics[3])),
                }
            )
    calib_df = pd.DataFrame(rows_out)
    calib_df.to_csv(CALIB_CSV_PATH, index=False)
    return calib_df


def run_stacked_within_occ_feols(
    sub_cells: pd.DataFrame,
    wage_col: str,
    calib_sub: pd.DataFrame,
    equal_country_weight: bool = False,
) -> dict[str, Any]:
    """Reconstruct calibrated male and female occupational log wages on OWW3 cells and fit pyfixest."""
    merged = sub_cells.merge(
        calib_sub[["y1", "male_factor", "female_factor"]],
        on="y1",
        how="inner",
    )
    merged = merged.dropna(subset=[wage_col]).copy()
    merged = merged[merged[wage_col] > 0].copy()
    merged["base_log_w"] = np.log(merged[wage_col].astype(float))

    if equal_country_weight:
        counts = merged.groupby("country_code")["base_log_w"].transform("count")
        merged["w_cell"] = 1.0 / counts
    else:
        merged["w_cell"] = 1.0

    male_df = merged[
        ["y0", "country_code", "y4", "isco_major", "w_cell", "base_log_w", "male_factor"]
    ].copy()
    male_df["log_wage"] = male_df["base_log_w"] + male_df["male_factor"]
    male_df["female"] = 0.0

    fem_df = merged[
        ["y0", "country_code", "y4", "isco_major", "w_cell", "base_log_w", "female_factor"]
    ].copy()
    fem_df["log_wage"] = fem_df["base_log_w"] + fem_df["female_factor"]
    fem_df["female"] = 1.0

    stacked = pd.concat(
        [
            male_df[["y0", "country_code", "y4", "isco_major", "w_cell", "log_wage", "female"]],
            fem_df[["y0", "country_code", "y4", "isco_major", "w_cell", "log_wage", "female"]],
        ],
        ignore_index=True,
    )

    if equal_country_weight:
        fit = pf.feols(
            "log_wage ~ female | country_code + y4 + y0",
            data=stacked,
            weights="w_cell",
            vcov={"CRV1": "country_code"},
        )
    else:
        fit = pf.feols(
            "log_wage ~ female | country_code + y4 + y0",
            data=stacked,
            vcov={"CRV1": "country_code"},
        )

    return {
        "coef": float(fit.coef()["female"]),
        "se": float(fit.se()["female"]),
        "n_stacked_obs": int(fit._N),
        "n_country_occ_year_cells": int(len(merged)),
        "n_countries": int(merged["country_code"].nunique()),
    }


def main() -> None:
    calib = parse_calibration_tables()
    df, _ = pyreadstat.read_dta(str(DTA_PATH))

    df["y0"] = df["y0"].astype(int)
    df["y4"] = df["y4"].astype(int)
    df["income_group"] = np.where(
        df["country_code"].isin(HIGH_INCOME_OECD), "high_income_oecd", "developing"
    )
    df["female_typed_occ"] = df["y4"].isin(FEMALE_TYPED_OCC_Y4).astype(float)
    df["isco_major"] = df["isco88"].astype(str).str.strip().str[0].replace({"": "X", "n": "X"})

    country_lookup = df[["y1", "country_code", "country_name", "income_group"]].drop_duplicates(
        "y1"
    )
    calib = calib.merge(country_lookup, on="y1", how="left")

    results: dict[str, Any] = {
        "dataset_summary": {
            "total_rows": int(len(df)),
            "countries_1953_2008": int(df["country_code"].nunique()),
            "countries_1983_2008": int(df.loc[df["y0"] >= 1983, "country_code"].nunique()),
            "occupations_1983_2008": int(df.loc[df["y0"] >= 1983, "y4"].nunique()),
            "occupations_1953_1982": int(df.loc[df["y0"] <= 1982, "y4"].nunique()),
        },
        "within_occupation_calibrated": {},
        "country_level_within_occupation_benchmarks": [],
        "between_occupation_segregation": {},
    }

    # A. Within-occupation calibrated log female-to-male wage gaps via pyfixest.feols
    c_hr_83 = calib[(calib["table_id"] == "hourly_1983_2008") & (calib["both_country_specific"])]
    c_hr_83_any = calib[(calib["table_id"] == "hourly_1983_2008") & (calib["any_country_specific"])]
    c_mo_83 = calib[(calib["table_id"] == "monthly_1983_2008") & (calib["both_country_specific"])]
    c_hr_53 = calib[(calib["table_id"] == "hourly_1953_1982") & (calib["any_country_specific"])]

    df_83_08 = df[df["y0"] >= 1983]
    df_83_99 = df[(df["y0"] >= 1983) & (df["y0"] <= 1999)]
    df_53_82 = df[df["y0"] <= 1982]

    within_specs = [
        (
            "overall_hourly_1983_2008_strict",
            df_83_08,
            "hw3wl_us",
            c_hr_83,
            False,
            1983,
            2008,
            "Global",
        ),
        (
            "overall_hourly_1983_2008_eqcountry",
            df_83_08,
            "hw3wl_us",
            c_hr_83,
            True,
            1983,
            2008,
            "Global",
        ),
        (
            "overall_hourly_1983_2008_broad108",
            df_83_08,
            "hw3wl_us",
            c_hr_83_any,
            True,
            1983,
            2008,
            "Global",
        ),
        (
            "oostendorp_window_hourly_1983_1999",
            df_83_99,
            "hw3wl_us",
            c_hr_83,
            False,
            1983,
            1999,
            "Global",
        ),
        (
            "overall_monthly_1983_2008_strict",
            df_83_08,
            "mw3wl_us",
            c_mo_83,
            False,
            1983,
            2008,
            "Global",
        ),
        ("historical_hourly_1953_1982", df_53_82, "hw3wl_us", c_hr_53, True, 1953, 1982, "Global"),
        (
            "high_income_oecd_hourly_1983_2008",
            df_83_08[df_83_08["income_group"] == "high_income_oecd"],
            "hw3wl_us",
            c_hr_83,
            False,
            1983,
            2008,
            "High-Income OECD",
        ),
        (
            "developing_hourly_1983_2008",
            df_83_08[df_83_08["income_group"] == "developing"],
            "hw3wl_us",
            c_hr_83,
            False,
            1983,
            2008,
            "Developing Economies",
        ),
        (
            "high_income_oecd_monthly_1983_2008",
            df_83_08[df_83_08["income_group"] == "high_income_oecd"],
            "mw3wl_us",
            c_mo_83,
            False,
            1983,
            2008,
            "High-Income OECD",
        ),
        (
            "developing_monthly_1983_2008",
            df_83_08[df_83_08["income_group"] == "developing"],
            "mw3wl_us",
            c_mo_83,
            False,
            1983,
            2008,
            "Developing Economies",
        ),
        (
            "decade_1980s_hourly_1983_1989",
            df[(df["y0"] >= 1983) & (df["y0"] <= 1989)],
            "hw3wl_us",
            c_hr_83,
            False,
            1983,
            1989,
            "Global",
        ),
        (
            "decade_1990s_hourly_1990_1999",
            df[(df["y0"] >= 1990) & (df["y0"] <= 1999)],
            "hw3wl_us",
            c_hr_83,
            False,
            1990,
            1999,
            "Global",
        ),
        (
            "decade_2000s_hourly_2000_2008",
            df[(df["y0"] >= 2000) & (df["y0"] <= 2008)],
            "hw3wl_us",
            c_hr_83,
            False,
            2000,
            2008,
            "Global",
        ),
    ]

    for name, sdf, wcol, csub, eqw, ys, ye, region in within_specs:
        res = run_stacked_within_occ_feols(sdf, wcol, csub, equal_country_weight=eqw)
        res.update(
            {
                "year_start": ys,
                "year_end": ye,
                "region": region,
                "wage_col": wcol,
                "equal_country_weight": eqw,
            }
        )
        results["within_occupation_calibrated"][name] = res

    # Major individual country benchmarks (1983-2008 hourly, non-imputed)
    for iso3 in [
        "USA",
        "GBR",
        "DEU",
        "CAN",
        "SWE",
        "DNK",
        "AUT",
        "AUS",
        "JPN",
        "KOR",
        "BRA",
        "PHL",
        "PER",
        "BGD",
    ]:
        row = c_hr_83[c_hr_83["country_code"] == iso3]
        if not row.empty:
            r0 = row.iloc[0]
            n_cells = int(
                df_83_08[(df_83_08["country_code"] == iso3) & (df_83_08["hw3wl_us"].notna())].shape[
                    0
                ]
            )
            results["country_level_within_occupation_benchmarks"].append(
                {
                    "country_code": iso3,
                    "country_name": str(r0["country_name"]),
                    "income_group": str(r0["income_group"]),
                    "female_minus_male_log_gap": float(r0["female_minus_male_log_gap"]),
                    "n_occ_year_cells": n_cells,
                }
            )

    # B. Between-occupation gender segregation log wage regressions across ALL 171 countries (1983-2008) & 192 countries (1953-2008)
    valid_all = df.dropna(subset=["hw3wl_us", "country_code", "isic88"]).copy()
    valid_all = valid_all[valid_all["hw3wl_us"] > 0].copy()
    valid_all["log_hw"] = np.log(valid_all["hw3wl_us"].astype(float))
    valid_all["cy_fe"] = valid_all["country_code"].astype(str) + "_" + valid_all["y0"].astype(str)

    seg_specs = [
        (
            "all_171_countries_1983_2008_cy_fe",
            valid_all[valid_all["y0"] >= 1983],
            "log_hw ~ female_typed_occ | cy_fe",
            1983,
            2008,
            "Global (171 countries)",
        ),
        (
            "all_171_countries_1983_2008_cy_ind_skill_fe",
            valid_all[valid_all["y0"] >= 1983],
            "log_hw ~ female_typed_occ | cy_fe + isic88 + isco_major",
            1983,
            2008,
            "Global (171 countries)",
        ),
        (
            "all_192_countries_1953_2008_cy_ind_skill_fe",
            valid_all,
            "log_hw ~ female_typed_occ | cy_fe + isic88 + isco_major",
            1953,
            2008,
            "Global (192 countries)",
        ),
        (
            "oecd_1983_2008_cy_ind_skill_fe",
            valid_all[
                (valid_all["y0"] >= 1983) & (valid_all["income_group"] == "high_income_oecd")
            ],
            "log_hw ~ female_typed_occ | cy_fe + isic88 + isco_major",
            1983,
            2008,
            "High-Income OECD",
        ),
        (
            "developing_1983_2008_cy_ind_skill_fe",
            valid_all[(valid_all["y0"] >= 1983) & (valid_all["income_group"] == "developing")],
            "log_hw ~ female_typed_occ | cy_fe + isic88 + isco_major",
            1983,
            2008,
            "Developing Economies",
        ),
        (
            "decade_1980s_segregation",
            valid_all[(valid_all["y0"] >= 1983) & (valid_all["y0"] <= 1989)],
            "log_hw ~ female_typed_occ | cy_fe + isic88 + isco_major",
            1983,
            1989,
            "Global",
        ),
        (
            "decade_1990s_segregation",
            valid_all[(valid_all["y0"] >= 1990) & (valid_all["y0"] <= 1999)],
            "log_hw ~ female_typed_occ | cy_fe + isic88 + isco_major",
            1990,
            1999,
            "Global",
        ),
        (
            "decade_2000s_segregation",
            valid_all[(valid_all["y0"] >= 2000) & (valid_all["y0"] <= 2008)],
            "log_hw ~ female_typed_occ | cy_fe + isic88 + isco_major",
            2000,
            2008,
            "Global",
        ),
    ]

    for sname, sdf, fml, ys, ye, reg in seg_specs:
        fit = pf.feols(fml, data=sdf, vcov={"CRV1": "country_code"})
        results["between_occupation_segregation"][sname] = {
            "coef": float(fit.coef()["female_typed_occ"]),
            "se": float(fit.se()["female_typed_occ"]),
            "n_cells": int(fit._N),
            "n_countries": int(sdf["country_code"].nunique()),
            "year_start": ys,
            "year_end": ye,
            "region": reg,
            "formula": fml,
        }

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote OWW3 global replication results to {OUT_PATH}")
    for k, v in results["within_occupation_calibrated"].items():
        print(
            f"  [within-occ] {k}: coef={v['coef']:.4f} (se={v['se']:.4f}, countries={v['n_countries']}, cells={v['n_country_occ_year_cells']})"
        )
    for k, v in results["between_occupation_segregation"].items():
        print(
            f"  [between-occ] {k}: coef={v['coef']:.4f} (se={v['se']:.4f}, countries={v['n_countries']}, cells={v['n_cells']})"
        )


if __name__ == "__main__":
    main()
