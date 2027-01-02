# SPDX-License-Identifier: MIT
"""Stata-free Python replication of Bailey, Helgerman & Stuart (2024, QJE).

Martha J. Bailey, Thomas Helgerman, and Bryan A. Stuart (2024),
'How the 1963 Equal Pay Act and 1964 Civil Rights Act Shaped the Gender Gap in Pay',
The Quarterly Journal of Economics 139(3): 1827-1878
(Harvard Dataverse doi:10.7910/DVN/PIVKHC).

Executes three Stata-free microdata and digitized-survey components inside
`study_workspace("bailey_helgerman_stuart_2024_qje")`:
1. Digitized 1958-1967 BLS Occupational Wage Surveys (`OWS_Data.xlsx`,
   `epa_state_year.xlsx`, `Appendix Table 3 Replication Data.xlsx`):
   - Exact replication of Appendix Table 4 (1963 OWS `Tier 1` pooled vs.
     `+ city FE` vs. `Tier 4` within-city-and-narrow-job `city + occ` log wage
     gaps across 82 cities and 58 narrow BLS job classifications, Panels A & B).
   - Harmonized within-city-industry-occupation (`city#ind_gen#occ` narrow job
     cells) 1963 OWS estimates, 1958-59 and 1966-67 OWS `Tier 1` vs. `Tier 4`
     estimates, and 1958-1967 OWS Equal Pay Act narrow-job DiD / DDD models.
2. Equal Pay Act & Title VII Microdata Spline and DiD/DDD Policy Models
   (Table 1 Panel A Model 2 State Equal Pay Law design and Table 2 Panel A
   Model 3 1960 Gender Wage Gap design on 1950 & 1960 Decennial Censuses +
   1962-1975 March CPS ASEC; `usa_00058.dat`, `usa_00056.dat`, `cps_00035.dat`).
3. Historical Equal Pay Act Era Decennial Census Causal-Tier Counterfactual
   Ladders (`1940`, `1950`, `1960`, and `1970` Censuses):
   - Full-sample `Tier 1` -> `Tier 2` (schooling + potential experience + race +
     state) -> `Tier 3` (+ hours & weeks worked) -> `Tier 4a` (+ broad NOS job
     cells) -> `Tier 4b` (+ detailed 3-digit `occ1950` + `ind1950` FEs) on the
     1950, 1960, and 1970 Decennial Censuses (`usa_00058.dat`, `usa_00056.dat`,
     `usa_00047.dat`), plus Appendix Table 1 (`an_5060change_v4.do`) and 1960
     within/between job decomposition (`an_decomp60_v2.do`).
   - Memory-bounded chunked streaming (`usecols=[...]`) of the 6.56 GB 1940
     Complete-Count Census (`usa_00361.dta`, 87,438,521 person records) for
     100% complete-count 1940 NOS wage gaps (`process_1940census_v2.do`),
     100% complete-count 1940 `Tier 1` sufficient-statistic OLS, and a
     deterministic 5% household sample (`serial % 20 == 0`) 5-step `Tier 1..4b`
     counterfactual ladder.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf
import pyreadstat

from gpg.schema import EstimateRecord
from gpg.storage import study_workspace

STUDY_ID = "bailey_helgerman_stuart_2024_qje"
STUDY_CITATION = (
    "Bailey, Martha J., Thomas Helgerman, and Bryan A. Stuart (2024), "
    "'How the 1963 Equal Pay Act and 1964 Civil Rights Act Shaped the Gender Gap in Pay', "
    "The Quarterly Journal of Economics 139(3): 1827-1878 (doi:10.7910/DVN/PIVKHC)"
)
MANIFEST_PATH = (
    "C:/projects/gender-pay-gap/replications/bailey_helgerman_stuart_2024_qje/manifest.json"
)

STATEFIP_TO_STATE21: dict[int, int] = {
    6: 1,
    9: 2,
    11: 3,
    12: 4,
    17: 5,
    18: 6,
    48: 7,
    39: 8,
    34: 9,
    42: 10,
    36: 11,
    53: 12,
    41: 12,
    2: 12,
    15: 12,
    55: 13,
    26: 13,
    21: 14,
    47: 14,
    28: 15,
    1: 15,
    40: 16,
    5: 16,
    22: 16,
    37: 17,
    45: 17,
    13: 17,
    10: 18,
    24: 18,
    51: 18,
    54: 18,
    23: 19,
    25: 19,
    33: 19,
    44: 19,
    50: 19,
    19: 20,
    20: 20,
    27: 20,
    29: 20,
    31: 20,
    38: 20,
    46: 20,
    4: 21,
    8: 21,
    16: 21,
    30: 21,
    32: 21,
    35: 21,
    49: 21,
    56: 21,
}

EPA_FIPS: set[int] = {
    2,
    4,
    5,
    6,
    8,
    9,
    15,
    17,
    23,
    25,
    26,
    30,
    33,
    34,
    36,
    39,
    41,
    42,
    44,
    53,
    55,
    56,
}
EPA_STATE_GROUPS: set[int] = {1, 2, 5, 8, 9, 10, 11, 12, 13, 16, 19, 21}

# Mapping of the 82 harmonized BLS OWS metropolitan areas to primary state postal code
OWS_CITY_TO_STATE: dict[str, str] = {
    "Akron": "OH",
    "Albany-Schenectady-Troy": "NY",
    "Albuquerque": "NM",
    "Allentown-Bethlehem-Easton": "PA",
    "Atlanta": "GA",
    "Baltimore": "MD",
    "Beaumont-Port Arthur": "TX",
    "Birmingham": "AL",
    "Boise": "ID",
    "Boise City": "ID",
    "Boston": "MA",
    "Buffalo": "NY",
    "Burlington": "VT",
    "Canton": "OH",
    "Charleston": "WV",
    "Charlotte": "NC",
    "Chattanooga": "TN",
    "Chicago": "IL",
    "Cincinnati": "OH",
    "Cleveland": "OH",
    "Columbus": "OH",
    "Dallas": "TX",
    "Davenport-Rock Island-Moline": "IA",
    "Dayton": "OH",
    "Denver": "CO",
    "Des Moines": "IA",
    "Detroit": "MI",
    "Fort Worth": "TX",
    "Green Bay": "WI",
    "Greenville": "SC",
    "Houston": "TX",
    "Indianapolis": "IN",
    "Jackson": "MS",
    "Jacksonville": "FL",
    "Kansas City": "MO",
    "Lawrence-Haverhill": "MA",
    "Little Rock": "AR",
    "Los Angeles-Long Beach": "CA",
    "Louisville": "KY",
    "Lubbock": "TX",
    "Manchester": "NH",
    "Memphis": "TN",
    "Miami": "FL",
    "Midland and Odessa": "TX",
    "Milwaukee": "WI",
    "Minneapolis-St. Paul": "MN",
    "Muskegon-Muskegon Heights": "MI",
    "New Haven": "CT",
    "New Orleans": "LA",
    "New York": "NY",
    "Newark-Jersey City": "NJ",
    "Norfolk-Portsmouth and Newport News-Hampton": "VA",
    "Oklahoma City": "OK",
    "Omaha": "NB",
    "Paterson-Clifton-Passaic": "NJ",
    "Philadelphia": "PA",
    "Phoenix": "AZ",
    "Pittsburgh": "PA",
    "Portland (ME)": "ME",
    "Portland (OR)": "OR",
    "Providence-Pawtucket": "RI",
    "Raleigh": "NC",
    "Richmond": "VA",
    "Rockford": "IL",
    "Salt Lake City": "UT",
    "San Antonio": "TX",
    "San Bernardino-Riverside-Ontario": "CA",
    "San Diego": "CA",
    "San Francisco-Oakland": "CA",
    "San Jose": "CA",
    "Savannah": "GA",
    "Scranton": "PA",
    "Seattle": "WA",
    "Sioux Falls": "SD",
    "South Bend": "IN",
    "Spokane": "WA",
    "St. Louis": "MO",
    "Tampa-St. Petersburg": "FL",
    "Toledo": "OH",
    "Trenton": "NJ",
    "Washington": "DC",
    "Waterbury": "CT",
    "Waterloo": "IA",
    "Wichita": "KS",
    "Worcester": "MA",
    "York": "PA",
    "Youngstown-Warren": "OH",
}


def _prov(upstream_rel_path: str, spec_label: str) -> dict[str, Any]:
    return {
        "paper_id": STUDY_ID,
        "file_path": MANIFEST_PATH,
        "source_type": "supplement_table",
        "target_text": (
            f"Replicated from {upstream_rel_path} via "
            f"replications/{STUDY_ID}/harness/run_replication.py ({spec_label})"
        ),
    }


def _read_xlsx_rows(xlsx_path: Path, sheet_name: str | None = None) -> list[dict[int, Any]]:
    """Dependency-free OpenXML .xlsx worksheet reader using standard-library zipfile + xml."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {el.attrib["Id"]: el.attrib["Target"] for el in rels}
        target = None
        for sh in wb.findall(".//m:sheet", ns):
            if sheet_name is None or sh.attrib["name"] == sheet_name:
                rid = sh.attrib[
                    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
                ]
                target = rid_to_target[rid]
                if not target.startswith("xl/"):
                    target = "xl/" + target.lstrip("/")
                break
        if target is None:
            raise ValueError(f"Worksheet {sheet_name!r} not found in {xlsx_path}")

        def col_to_idx(cell_ref: str) -> int:
            m = re.match(r"([A-Z]+)", cell_ref)
            assert m is not None
            idx = 0
            for ch in m.group(1):
                idx = idx * 26 + (ord(ch) - 64)
            return idx - 1

        sxml = ET.fromstring(zf.read(target))
        rows_parsed: list[dict[int, Any]] = []
        for row_el in sxml.findall(".//m:sheetData/m:row", ns):
            rdict: dict[int, Any] = {}
            for c_el in row_el.findall("m:c", ns):
                cidx = col_to_idx(c_el.attrib["r"])
                ctype = c_el.attrib.get("t", "")
                v_el = c_el.find("m:v", ns)
                if ctype == "inlineStr":
                    val: Any = "".join(t.text or "" for t in c_el.findall(".//m:t", ns))
                elif v_el is None or v_el.text is None:
                    val = np.nan
                elif ctype == "s":
                    val = shared[int(v_el.text)]
                elif ctype == "str":
                    val = v_el.text
                else:
                    try:
                        val = float(v_el.text)
                    except ValueError:
                        val = v_el.text
                rdict[cidx] = val
            rows_parsed.append(rdict)
        return rows_parsed


def _read_xlsx_df(
    xlsx_path: Path, sheet_name: str | None = None, header_row_idx: int = 0
) -> pd.DataFrame:
    rows = _read_xlsx_rows(xlsx_path, sheet_name)
    max_col = max((max(r.keys(), default=-1) + 1 for r in rows[header_row_idx:]), default=0)
    header = [str(rows[header_row_idx].get(j, f"col_{j}")).strip() for j in range(max_col)]
    data = [[r.get(j, np.nan) for j in range(max_col)] for r in rows[header_row_idx + 1 :]]
    return pd.DataFrame(data, columns=header)


def _load_cpi_u_jan2022(data_dir: Path) -> dict[int, float]:
    """Replicate `process_cpi_u_v7.do` from `SeriesReport-20221003131452_64100f.xlsx`."""
    rows = _read_xlsx_rows(data_dir / "SeriesReport-20221003131452_64100f.xlsx", "BLS Data Series")
    header_idx = next(i for i, r in enumerate(rows) if str(r.get(0, "")).strip() == "Year")
    df = _read_xlsx_df(
        data_dir / "SeriesReport-20221003131452_64100f.xlsx",
        "BLS Data Series",
        header_row_idx=header_idx,
    )
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Jan"] = pd.to_numeric(df["Jan"], errors="coerce")
    df = df[df["Year"].notna() & (df["Year"] >= 1939) & df["Jan"].notna()].copy()
    df["Year"] = df["Year"].astype(int)
    jan_2022 = float(df.loc[df["Year"] == 2022, "Jan"].iloc[0])
    return {int(yr): float(val) / jan_2022 for yr, val in zip(df["Year"], df["Jan"], strict=False)}


def _parse_num(buf2d: np.ndarray, c1: int, c2: int) -> np.ndarray:
    """Parse 1-indexed fixed-width ASCII integer columns [c1, c2] with blanks & negative signs."""
    sub = buf2d[:, c1 - 1 : c2]
    is_blank = (sub == 32).all(axis=1)
    neg = (sub == 45).any(axis=1)
    digits = np.where((sub == 32) | (sub == 45), 0, sub.astype(np.int64) - 48)
    out = digits[:, 0].copy()
    for j in range(1, digits.shape[1]):
        out = out * 10 + digits[:, j]
    signed = np.where(neg, -out, out).astype(np.float64)
    return np.where(is_blank, np.nan, signed)


def _map_occ1950_to_aggocc(occ1950: np.ndarray) -> np.ndarray:
    o = np.full(len(occ1950), np.nan)
    for lo, hi, code in [
        (0, 99, 1),
        (100, 199, 2),
        (200, 299, 3),
        (300, 399, 4),
        (400, 499, 5),
        (500, 599, 6),
        (600, 699, 7),
        (700, 799, 8),
        (800, 899, 9),
        (900, 970, 10),
    ]:
        o = np.where((occ1950 >= lo) & (occ1950 <= hi), code, o)
    o = np.where(occ1950 == 999, 0, o)
    return o


def _map_ind1950_to_sic(ind1950: np.ndarray, *, allow_1940_codes: bool = False) -> np.ndarray:
    ind = np.full(len(ind1950), np.nan)
    for lo, hi, code in [
        (100, 199, 1),
        (206, 236, 2),
        (246, 246, 3),
        (306, 399, 4),
        (406, 499, 5),
        (506, 568, 6),
        (578, 579, 7),
        (586, 598, 8),
        (606, 627, 9),
        (636, 699, 10),
        (716, 756, 11),
        (806, 817, 12),
        (826, 849, 13),
        (856, 859, 14),
        (868, 899, 15),
        (906, 936, 16),
    ]:
        ind = np.where((ind1950 >= lo) & (ind1950 <= hi), code, ind)
    ind = np.where(ind1950 == 0, 0, ind)
    if allow_1940_codes:
        ind = np.where(ind1950 == 239, 2, ind)
        ind = np.where(ind1950 == 946, 16, ind)
    sic = np.full(len(ind1950), np.nan)
    sic = np.where(ind == 0, 0, sic)
    sic = np.where(ind == 1, 1, sic)
    sic = np.where(ind == 2, 2, sic)
    sic = np.where(ind == 3, 3, sic)
    sic = np.where((ind >= 4) & (ind <= 5), 4, sic)
    sic = np.where((ind >= 6) & (ind <= 8), 5, sic)
    sic = np.where(ind == 9, 6, sic)
    sic = np.where(ind == 10, 7, sic)
    sic = np.where(ind == 11, 8, sic)
    sic = np.where((ind >= 12) & (ind <= 15), 9, sic)
    sic = np.where(ind == 16, 10, sic)
    return sic


def _map_educd_census(educd: np.ndarray) -> np.ndarray:
    e = np.full(len(educd), np.nan)
    e = np.where((educd >= 0) & (educd <= 12), 0, e)
    for code, val in [
        (14, 1),
        (15, 2),
        (16, 3),
        (17, 4),
        (22, 5),
        (23, 6),
        (25, 7),
        (26, 8),
        (30, 9),
        (40, 10),
        (50, 11),
        (60, 12),
        (65, 12),
        (70, 13),
        (80, 14),
        (90, 15),
        (100, 16),
        (110, 17),
        (111, 17),
    ]:
        e = np.where(educd == code, val, e)
    return e


def _map_agecat(age: np.ndarray) -> np.ndarray:
    ac = np.full(len(age), np.nan)
    for lo, hi, c in [(16, 25, 1), (26, 35, 2), (36, 45, 3), (46, 55, 4), (56, 64, 5)]:
        ac = np.where((age >= lo) & (age <= hi), c, ac)
    return ac


# ---------------------------------------------------------------------------
# Component 1: Digitized 1958-1967 BLS Occupational Wage Surveys
# ---------------------------------------------------------------------------


def _run_ows_component(
    data_dir: Path, records: list[EstimateRecord]
) -> dict[str, Any]:
    """Replicate 1958-1967 BLS OWS (`OWS_Data.xlsx`), `epa_state_year.xlsx`, & App Table 3."""
    # 1. State equal pay enactment dates (`epa_state_year.xlsx`)
    epa_df = _read_xlsx_df(data_dir / "epa_state_year.xlsx", "Sheet1")
    epa_df["state"] = epa_df["state"].astype(str).str.strip()
    epa_df["year"] = pd.to_numeric(epa_df["year"], errors="coerce")
    epa_df = epa_df[epa_df["year"].notna()].copy()
    epa_df["year"] = epa_df["year"].astype(int)
    pre63_states = set(epa_df.loc[epa_df["year"] < 1963, "state"])

    # 2. 1963 Senate Hearings narrow job evidence (`Appendix Table 3 Replication Data.xlsx`)
    at3_rows = _read_xlsx_rows(data_dir / "Appendix Table 3 Replication Data.xlsx", "Data")
    at3_diffs_1963: list[float] = []
    at3_diffs_2022: list[float] = []
    for r in at3_rows:
        v1 = r.get(1)
        v2 = r.get(2)
        if isinstance(v1, (int, float)) and not np.isnan(v1) and isinstance(v2, (int, float)):
            at3_diffs_1963.append(float(v1))
            at3_diffs_2022.append(float(v2))

    # 3. Harmonize 1958-59, 1963, and 1966-67 BLS OWS (`bls_clean_*.do` & `bls_harmonize.do`)
    cols_map = {
        "Year": "year",
        "City": "city",
        "Region": "region",
        "Table": "tbl",
        "Sex": "sex",
        "Occupation": "occ",
        "Manufacturing/Nonmanufacturing": "ind_gen",
        "Industry division": "ind_div",
        "Number of employees": "emp",
        "Weekly earnings": "wk_wage",
        "Hourly wage": "hr_wage",
    }

    def load_ows_sheet(sname: str) -> pd.DataFrame:
        d = _read_xlsx_df(data_dir / "OWS_Data.xlsx", sname)
        d = d[list(cols_map.keys())].rename(columns=cols_map)
        d["year"] = pd.to_numeric(d["year"], errors="coerce")
        d = d[d["year"].notna()].copy()
        d["year"] = d["year"].astype(int)
        for sc in ("city", "region", "tbl", "sex", "occ", "ind_gen", "ind_div"):
            d[sc] = d[sc].astype(str).str.strip()
        for nc in ("emp", "wk_wage", "hr_wage"):
            d[nc] = pd.to_numeric(d[nc], errors="coerce")
        return d

    d589 = load_ows_sheet("1958-9 OccArea Wage Survey").drop_duplicates()
    d589 = d589[~((d589["city"] == "Boston") & (d589["year"] == 1959))]
    d589 = d589[
        ~(
            d589["city"].isin(
                ["Minneapolis - St. Paul", "Memphis", "New Orleans", "San Francisco - Oakland"]
            )
            & (d589["year"] == 1958)
        )
    ]

    d63 = load_ows_sheet("1963 OccArea Wage Survey")
    d63 = d63[
        ~(
            d63["city"].str.contains("Allentown", na=False)
            & (d63["occ"] == "Tabulating-machine operators, class B")
            & (d63["emp"] == 41)
        )
    ]

    d667 = load_ows_sheet("1966-7 OccArea Wage Survey").drop_duplicates()
    d667 = d667[
        ~(d667["city"].isin(["Milwaukee", "Paterson-Clifton-Passaic"]) & (d667["year"] == 1966))
    ]

    ows = pd.concat([d589, d63, d667], ignore_index=True)
    city_rep = {
        "Beaumont-Port Arthur-Orange": "Beaumont-Port Arthur",
        "Chicago MSA": "Chicago",
        "Lawrence": "Lawrence-Haverhill",
        "Little Rock-North Little Rock": "Little Rock",
        "Los Angeles - Long Beach": "Los Angeles-Long Beach",
        "Los Angeles-Long Beach and Anaheim-Santa Ana-Garden Grove": "Los Angeles-Long Beach",
        "Minneapolis - St. Paul": "Minneapolis-St. Paul",
        "Newark and Jersey City": "Newark-Jersey City",
        "New York (SMSA)": "New York",
        "New York City": "New York",
        "Portland (Maine)": "Portland (ME)",
        "Providence-Pawtucket-Warwick": "Providence-Pawtucket",
        "San Bernardino - Riverside - Ontario": "San Bernardino-Riverside-Ontario",
        "San Francisco - Oakland": "San Francisco-Oakland",
        "San Francisco, Oakland": "San Francisco-Oakland",
        "San Francisco": "San Francisco-Oakland",
        "Seattle-Everett": "Seattle",
        "Youngstown- Warren": "Youngstown-Warren",
    }
    ows["city"] = ows["city"].replace(city_rep)
    ows.loc[(ows["city"] == "Portland") & (ows["region"] == "New England"), "city"] = (
        "Portland (ME)"
    )
    ows.loc[(ows["city"] == "Portland") & (ows["region"] == "Western"), "city"] = "Portland (OR)"
    ows = ows[~((ows["city"] == "Little Rock") & (ows["year"] == 1967))]
    ows.loc[ows["city"] == "Little Rock (Pulaski County)", "city"] = "Little Rock"

    drop_cities = {
        "Buffalo (Erie County)",
        "Buffalo (Niagara County)",
        "Chicago (Cook County)",
        "Philadelphia (Five Inner Counties)",
        "Philadelphia (Three Inner Counties)",
        "New York (5 Boroughs)",
        "New York (Central Offices of 5 Boroughs)",
        "New York (Nassau-Suffolk)",
        "New York (Westchester-Rockland)",
    }
    ows = ows[~ows["city"].isin(drop_cities)].copy()
    ows.loc[ows["city"].isin(["Canton", "Cleveland", "Dayton", "Detroit"]), "region"] = (
        "East Central"
    )

    occ_rep = {
        "Tracers": "Draftsmen, tracers",
        "Draftsmen - tracers": "Draftsmen, tracers",
        "Draftsmen-Tracers": "Draftsmen, tracers",
        "Duplicating-machine operators (mimeograph or ditto)": (
            "Duplicating-machine operators (Mimeograph or Ditto)"
        ),
        "Fireman, stationary boiler": "Firemen, stationary boiler",
        "Firemen, stationary": "Firemen, stationary boiler",
        "Helpers, trades, maintenance": "Helpers, maintenance trades",
        "Office boys": "Office boys/girls",
        "Office boys and girls": "Office boys/girls",
        "Office girls": "Office boys/girls",
        "Switchboard operators-receptionists": "Switchboard operator-receptionists",
        "Key-punch operators, class A": "Keypunch operators, class A",
        "Key-punch operators, class B": "Keypunch operators, class B",
        "Tools and die makers": "Tool and die makers",
    }
    ows["occ"] = ows["occ"].replace(occ_rep)
    gw_mask = ows["year"].isin([1958, 1959]) & ows["occ"].isin(["Guards", "Watchmen"])
    ows.loc[gw_mask, "occ"] = "Guards and watchmen"

    gw_mask2 = (ows["occ"] == "Guards and watchmen") & (ows["year"] < 1963)
    ows_keep = ows[~gw_mask2].copy()
    ows_gw = ows[gw_mask2].copy()
    if len(ows_gw) > 0:
        rows_gw: list[dict[str, Any]] = []
        grp_cols = ["year", "occ", "city", "region", "tbl", "sex", "ind_gen", "ind_div"]
        for keys, g in ows_gw.groupby(grp_cols, sort=False):
            e_sum = float(g["emp"].sum())
            hw = (
                float(np.average(g["hr_wage"], weights=g["emp"]))
                if g["hr_wage"].notna().all()
                else np.nan
            )
            ww = (
                float(np.average(g["wk_wage"], weights=g["emp"]))
                if g["wk_wage"].notna().all()
                else np.nan
            )
            row_d = dict(zip(grp_cols, keys, strict=False))
            row_d.update({"emp": e_sum, "hr_wage": hw, "wk_wage": ww})
            rows_gw.append(row_d)
        ows = pd.concat([pd.DataFrame(rows_gw), ows_keep], ignore_index=True)

    ows = ows[~((ows["year"] == 1963) & ows["ind_div"].isin(["Guards", "Watchmen"]))]
    ows = ows[
        ~(
            (ows["year"] >= 1966)
            & ows["occ"].isin(
                [
                    "Guards",
                    "Watchmen",
                    "Guards and watchmen, guards",
                    "Guards and watchmen, watchmen",
                ]
            )
        )
    ]
    ows["ind_div"] = ows["ind_div"].replace({"Motion Pictures": "Motion pictures"})
    ows["occ"] = ows["occ"].replace(
        {
            "Tabulating-machine operators": "Tabulating-machine operators, class B",
            "Key-punch operators": "Keypunch operators, class B",
            "Draftsmen, leader": "Draftsmen, class A",
            "Draftsmen, senior": "Draftsmen, class B",
            "Draftsmen, junior": "Draftsmen, class C",
        }
    )
    ows = ows[ows["sex"] != "Both"].copy()
    ows["female"] = (ows["sex"] == "Women").astype(int)
    ows["hrly_flag"] = ows["hr_wage"].notna().astype(int)
    ows["wage"] = np.where(ows["wk_wage"].notna(), ows["wk_wage"], ows["hr_wage"] * 40.0)
    ows["lwage"] = np.log(ows["wage"])

    occ_counts = ows.groupby("occ")["occ"].transform("count")
    ows_clean = ows[
        (occ_counts > 3)
        & (~ows["occ"].str.contains("Secretaries, class", na=False))
        & (~ows["occ"].str.contains("Truckdrivers, |Truckers, ", na=False))
    ].copy()
    ows_clean["wave_yr"] = np.where(
        ows_clean["year"] == 1958,
        1959,
        np.where(ows_clean["year"] == 1966, 1967, ows_clean["year"]),
    )

    # --- Replicate Appendix Table 4 (`an_decomp63_v3.do`) ---
    ows63 = ows_clean[
        (ows_clean["wave_yr"] == 1963)
        & (ows_clean["ind_gen"] == "All")
        & (ows_clean["ind_div"] == "All")
    ].copy()
    ows63_hr = ows63[ows63["hrly_flag"] == 1].copy()

    tab_a4: dict[str, Any] = {
        "n_cells_all": int(len(ows63)),
        "n_cells_hourly": int(len(ows63_hr)),
        "unique_occupations": int(ows63["occ"].nunique()),
        "unique_cities": int(ows63["city"].nunique()),
        "estimates": {},
    }

    a4_specs = [
        (
            "bhs_2024_rep_taba4_pna_col1",
            "Appendix Table 4 Panel A Col 1 (1963 OWS pooled, pay-unit flag only)",
            "lwage ~ female + hrly_flag",
            ows63,
            "weekly_log_wage",
            False,
        ),
        (
            "bhs_2024_rep_taba4_pna_col2",
            "Appendix Table 4 Panel A Col 2 (1963 OWS + 82 city FEs)",
            "lwage ~ female + hrly_flag | city",
            ows63,
            "weekly_log_wage",
            False,
        ),
        (
            "bhs_2024_rep_taba4_pna_col3",
            "Appendix Table 4 Panel A Col 3 (1963 OWS + 82 city FEs + 58 narrow BLS job FEs)",
            "lwage ~ female + hrly_flag | city + occ",
            ows63,
            "weekly_log_wage",
            True,
        ),
        (
            "bhs_2024_rep_taba4_pnb_col1",
            "Appendix Table 4 Panel B Col 1 (1963 OWS hourly-paid jobs, unconditional)",
            "lwage ~ female",
            ows63_hr,
            "hourly_log_wage",
            False,
        ),
        (
            "bhs_2024_rep_taba4_pnb_col2",
            "Appendix Table 4 Panel B Col 2 (1963 OWS hourly-paid jobs + city FEs)",
            "lwage ~ female | city",
            ows63_hr,
            "hourly_log_wage",
            False,
        ),
        (
            "bhs_2024_rep_taba4_pnb_col3",
            "Appendix Table 4 Panel B Col 3 (1963 OWS hourly-paid jobs + city + narrow job FEs)",
            "lwage ~ female | city + occ",
            ows63_hr,
            "hourly_log_wage",
            True,
        ),
    ]

    for eid, tbl_ref, fml, sub_df, pconcept, ctrl_occ in a4_specs:
        m = pf.feols(
            fml,
            data=sub_df,
            weights="emp",
            vcov="hetero",
            fixef_rm="none",
            ssc=pf.ssc(k_adj=True, k_fixef="full"),
        )
        b = float(m.coef()["female"])
        se = float(m.se()["female"])
        n_obs = int(m._N)
        tab_a4["estimates"][eid] = {"beta": round(b, 6), "se": round(se, 6), "n": n_obs}
        records.append(
            EstimateRecord(
                estimate_id=eid,
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="peer_reviewed",
                estimand_family="log_wage_gap",
                effect_size=round(b, 6),
                std_error=round(se, 6),
                sample_size=n_obs,
                country="United States",
                year_start=1963,
                year_end=1963,
                pay_concept=pconcept,
                female_minus_male_sign=True,
                controls_occupation=ctrl_occ,
                source_type="replicated_original",
                table_ref=tbl_ref,
                notes=(
                    f"1963 BLS Occupational Wage Survey cell-level WLS weighted by cell employment "
                    f"with HC1 SEs across {ows63['city'].nunique()} metropolitan areas and "
                    f"{ows63['occ'].nunique()} narrow BLS job titles (`an_decomp63_v3.do`)."
                ),
                provenance=_prov("replication/code/an_decomp63_v3.do", tbl_ref),
            )
        )

    # --- Harmonized OWS specifications: exact city x ind x occ job cells & 1958-1967 waves ---
    ows_harm: dict[str, Any] = {}

    # 1963 OWS disaggregated industry subdivision cells (`ind_gen` = Manufacturing / Nonmanufacturing)
    ows63_ind = ows_clean[
        (ows_clean["wave_yr"] == 1963)
        & (ows_clean["ind_gen"] != "All")
        & (ows_clean["ind_div"] == "All")
    ].copy()
    ows63_ind["city_ind_occ"] = (
        ows63_ind["city"] + "__" + ows63_ind["ind_gen"] + "__" + ows63_ind["occ"]
    )
    # Identify exact multi-sex narrow `city x ind_gen x occ` cells so identical N is preserved
    # or run both full disaggregated sample (additive city+ind+occ) and exact within-cell sample!
    for eid, lbl, fml, ctrl_occ, ctrl_ind, f_rm in [
        (
            "bhs_2024_rep_harm_ows63_ind_t1",
            "Harmonized 1963 OWS Disaggregated Industry Sample - Tier 1 Pooled",
            "lwage ~ female + hrly_flag",
            False,
            False,
            "none",
        ),
        (
            "bhs_2024_rep_harm_ows63_ind_add_t4",
            "Harmonized 1963 OWS Disaggregated Industry Sample - Tier 4 (+City +Industry +Occ FEs)",
            "lwage ~ female + hrly_flag | city + ind_gen + occ",
            True,
            True,
            "none",
        ),
        (
            "bhs_2024_rep_harm_ows63_ind_cell_t4",
            "Harmonized 1963 OWS Narrow Job Cells - Tier 4 (Exact City x Industry x Occ Cell FEs)",
            "lwage ~ female | city_ind_occ",
            True,
            True,
            "singleton",
        ),
    ]:
        m = pf.feols(
            fml,
            data=ows63_ind,
            weights="emp",
            vcov="hetero",
            fixef_rm=f_rm,
            ssc=pf.ssc(k_adj=True, k_fixef="full"),
        )
        b = float(m.coef()["female"])
        se = float(m.se()["female"])
        n_obs = int(m._N)
        ows_harm[eid] = {"beta": round(b, 6), "se": round(se, 6), "n": n_obs}
        records.append(
            EstimateRecord(
                estimate_id=eid,
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="harmonized_replication",
                estimand_family="log_wage_gap",
                effect_size=round(b, 6),
                std_error=round(se, 6),
                sample_size=n_obs,
                country="United States",
                year_start=1963,
                year_end=1963,
                pay_concept="weekly_log_wage",
                female_minus_male_sign=True,
                controls_occupation=ctrl_occ,
                controls_industry=ctrl_ind,
                source_type="replicated_harmonized",
                table_ref=lbl,
                notes=(
                    "1963 BLS Occupational Wage Survey disaggregated Manufacturing/Nonmanufacturing "
                    "city-industry-occupation cells (`OWS_Data.xlsx`), weighted by cell employment."
                ),
                provenance=_prov("replication/data/OWS_Data.xlsx", lbl),
            )
        )

    # Multi-wave OWS (`1958-59` pre-EPA, `1963` eve of EPA, `1966-67` post-EPA) Tier 1 vs Tier 4
    ows_pan = ows_clean[
        (ows_clean["ind_gen"] == "All") & (ows_clean["ind_div"] == "All")
    ].copy()
    ows_pan["city_occ"] = ows_pan["city"] + "__" + ows_pan["occ"]

    for wyr, y0, y1, tag in [
        (1959, 1958, 1959, "ows59"),
        (1963, 1963, 1963, "ows63_cell"),
        (1967, 1966, 1967, "ows67"),
    ]:
        sub_w = ows_pan[ows_pan["wave_yr"] == wyr].copy()
        if wyr != 1963:
            m1 = pf.feols(
                "lwage ~ female + hrly_flag",
                data=sub_w,
                weights="emp",
                vcov="hetero",
                fixef_rm="none",
                ssc=pf.ssc(k_adj=True, k_fixef="full"),
            )
            b1, se1, n1 = float(m1.coef()["female"]), float(m1.se()["female"]), int(m1._N)
            eid1 = f"bhs_2024_rep_harm_{tag}_t1"
            ows_harm[eid1] = {"beta": round(b1, 6), "se": round(se1, 6), "n": n1}
            records.append(
                EstimateRecord(
                    estimate_id=eid1,
                    study_id=STUDY_ID,
                    study_citation=STUDY_CITATION,
                    publication_status="harmonized_replication",
                    estimand_family="log_wage_gap",
                    effect_size=round(b1, 6),
                    std_error=round(se1, 6),
                    sample_size=n1,
                    country="United States",
                    year_start=y0,
                    year_end=y1,
                    pay_concept="weekly_log_wage",
                    female_minus_male_sign=True,
                    source_type="replicated_harmonized",
                    table_ref=f"Harmonized {y0}-{y1} BLS OWS - Tier 1 Pooled",
                    notes=f"Digitized {y0}-{y1} BLS OWS pooled log wage gap (`OWS_Data.xlsx`).",
                    provenance=_prov("replication/data/OWS_Data.xlsx", f"{tag}_t1"),
                )
            )
        m4 = pf.feols(
            "lwage ~ female | city_occ",
            data=sub_w,
            weights="emp",
            vcov="hetero",
            fixef_rm="singleton",
            ssc=pf.ssc(k_adj=True, k_fixef="full"),
        )
        b4, se4, n4 = float(m4.coef()["female"]), float(m4.se()["female"]), int(m4._N)
        eid4 = f"bhs_2024_rep_harm_{tag}_t4"
        ows_harm[eid4] = {"beta": round(b4, 6), "se": round(se4, 6), "n": n4}
        records.append(
            EstimateRecord(
                estimate_id=eid4,
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="harmonized_replication",
                estimand_family="log_wage_gap",
                effect_size=round(b4, 6),
                std_error=round(se4, 6),
                sample_size=n4,
                country="United States",
                year_start=y0,
                year_end=y1,
                pay_concept="weekly_log_wage",
                female_minus_male_sign=True,
                controls_occupation=True,
                source_type="replicated_harmonized",
                table_ref=f"Harmonized {y0}-{y1} BLS OWS - Tier 4 Exact City x Occupation Cell FEs",
                notes=(
                    f"Digitized {y0}-{y1} BLS OWS within-city-by-narrow-job (`city#occ` cell FEs) "
                    f"gender log wage gap across dual-sex narrow job cells (`OWS_Data.xlsx`)."
                ),
                provenance=_prov("replication/data/OWS_Data.xlsx", f"{tag}_t4"),
            )
        )

    # OWS 1958-1967 Panel Equal Pay Act Narrow-Job DiD & State-Law DDD
    ows_pan["post_epa"] = (ows_pan["wave_yr"] == 1967).astype(int)
    ows_pan["fem_post"] = ows_pan["female"] * ows_pan["post_epa"]
    ows_pan["state_postal"] = ows_pan["city"].map(OWS_CITY_TO_STATE)
    ows_pan["no_pre63_epl"] = (~ows_pan["state_postal"].isin(pre63_states)).astype(int)
    ows_pan["post_noepl"] = ows_pan["post_epa"] * ows_pan["no_pre63_epl"]
    ows_pan["fem_noepl"] = ows_pan["female"] * ows_pan["no_pre63_epl"]
    ows_pan["fem_post_noepl"] = ows_pan["fem_post"] * ows_pan["no_pre63_epl"]
    ows_pan["city_yr"] = ows_pan["city"] + "__" + ows_pan["wave_yr"].astype(str)
    ows_pan["occ_yr"] = ows_pan["occ"] + "__" + ows_pan["wave_yr"].astype(str)
    ows_pan["sex_city_occ"] = ows_pan["sex"] + "__" + ows_pan["city_occ"]

    m_ows_did = pf.feols(
        "lwage ~ fem_post + female | city_occ + city_yr + occ_yr",
        data=ows_pan,
        weights="emp",
        vcov={"CRV1": "city"},
        fixef_rm="singleton",
        ssc=pf.ssc(k_adj=True, k_fixef="nonnested", G_adj=True),
    )
    b_od, se_od, n_od = (
        float(m_ows_did.coef()["fem_post"]),
        float(m_ows_did.se()["fem_post"]),
        int(m_ows_did._N),
    )
    ows_harm["bhs_2024_rep_harm_ows_post_epa_did"] = {
        "beta": round(b_od, 6),
        "se": round(se_od, 6),
        "n": n_od,
    }
    records.append(
        EstimateRecord(
            estimate_id="bhs_2024_rep_harm_ows_post_epa_did",
            study_id=STUDY_ID,
            study_citation=STUDY_CITATION,
            publication_status="harmonized_replication",
            estimand_family="policy_did_log_gap_change",
            effect_size=round(b_od, 6),
            std_error=round(se_od, 6),
            sample_size=n_od,
            country="United States",
            year_start=1958,
            year_end=1967,
            pay_concept="weekly_log_wage",
            female_minus_male_sign=True,
            controls_occupation=True,
            source_type="replicated_harmonized",
            table_ref="Harmonized 1958-1967 BLS OWS Narrow-Job Post-EPA DiD (`female x post_1964`)",
            notes=(
                "1958-59, 1963, and 1966-67 BLS OWS panel absorbing `city#occ`, `city#wave`, and "
                "`occ#wave` FEs, weighted by cell employment, city-clustered SEs."
            ),
            provenance=_prov("replication/data/OWS_Data.xlsx", "ows_1958_1967_post_epa_did"),
        )
    )

    m_ows_ddd = pf.feols(
        "lwage ~ fem_post_noepl + fem_post | sex_city_occ + city_yr + occ_yr",
        data=ows_pan[ows_pan["state_postal"].notna()],
        weights="emp",
        vcov={"CRV1": "city"},
        fixef_rm="singleton",
        ssc=pf.ssc(k_adj=True, k_fixef="nonnested", G_adj=True),
    )
    b_od3, se_od3, n_od3 = (
        float(m_ows_ddd.coef()["fem_post_noepl"]),
        float(m_ows_ddd.se()["fem_post_noepl"]),
        int(m_ows_ddd._N),
    )
    ows_harm["bhs_2024_rep_harm_ows_nostatelaw_ddd"] = {
        "beta": round(b_od3, 6),
        "se": round(se_od3, 6),
        "n": n_od3,
    }
    records.append(
        EstimateRecord(
            estimate_id="bhs_2024_rep_harm_ows_nostatelaw_ddd",
            study_id=STUDY_ID,
            study_citation=STUDY_CITATION,
            publication_status="harmonized_replication",
            estimand_family="policy_did_log_gap_change",
            effect_size=round(b_od3, 6),
            std_error=round(se_od3, 6),
            sample_size=n_od3,
            country="United States",
            year_start=1958,
            year_end=1967,
            pay_concept="weekly_log_wage",
            female_minus_male_sign=True,
            controls_occupation=True,
            source_type="replicated_harmonized",
            table_ref=(
                "Harmonized 1958-1967 BLS OWS State-Law DDD "
                "(`female x post_1964 x no_pre1963_state_EPL`)"
            ),
            notes=(
                "1958-1967 BLS OWS narrow-job triple-difference comparing post-EPA within-job "
                "gender wage convergence in cities without vs. with pre-1963 state Equal Pay Laws "
                "(`OWS_Data.xlsx` merged with `epa_state_year.xlsx`), absorbing `sex#city#occ`, "
                "`city#wave`, and `occ#wave` FEs."
            ),
            provenance=_prov(
                "replication/data/OWS_Data.xlsx + epa_state_year.xlsx",
                "ows_1958_1967_nostatelaw_ddd",
            ),
        )
    )

    return {
        "epa_state_laws": {
            "total_states_with_enactment_date": int(len(epa_df)),
            "pre_1963_equal_pay_law_states": sorted(pre63_states),
            "n_pre_1963_states": int(len(pre63_states)),
        },
        "appendix_table_3_senate_hearings": {
            "n_narrow_job_cells": len(at3_diffs_1963),
            "n_negative_cells": sum(1 for x in at3_diffs_1963 if x < 0),
            "n_zero_cells": sum(1 for x in at3_diffs_1963 if x == 0),
            "n_positive_cells": sum(1 for x in at3_diffs_1963 if x > 0),
            "mean_diff_1963_usd": round(float(np.mean(at3_diffs_1963)), 4),
            "mean_diff_jan2022_usd": round(float(np.mean(at3_diffs_2022)), 4),
        },
        "appendix_table_4_1963_ows": tab_a4,
        "harmonized_ows_1958_1967": ows_harm,
    }


# ---------------------------------------------------------------------------
# Component 2 & 3 Microdata Loaders (`cps_00035.dat`, `usa_00058/56/47.dat`)
# ---------------------------------------------------------------------------


def _load_cps6279(path: Path) -> pd.DataFrame:
    """Parse `cps_00035.dat` (1962-1979 March CPS ASEC, 181-byte fixed-width) per `process_cps6275_v12.do`."""
    raw = path.read_bytes()
    n = len(raw) // 181
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n, 181)
    year = _parse_num(arr, 1, 4).astype(np.int16)
    age = _parse_num(arr, 69, 70)
    keep16 = (age >= 16) & (age <= 64)
    arr = arr[keep16]
    year = year[keep16]
    age = age[keep16]
    m = len(arr)

    mish = _parse_num(arr, 37, 37)
    rotate_raw = _parse_num(arr, 114, 114)
    rot = np.where(year > 1967, mish, rotate_raw)
    rot = np.where((rotate_raw == 9) & (year < 1968), np.nan, rot)

    sf = _parse_num(arr, 40, 41)
    s6267 = sf.copy()
    s6267 = np.where(np.isin(sf, [23, 33, 50]), 61, s6267)
    s6267 = np.where(np.isin(sf, [30, 16, 56]), 65, s6267)
    s6267 = np.where(np.isin(sf, [2, 15]), 68, s6267)
    s6267 = np.where(np.isin(sf, [38, 46, 31]), 69, s6267)

    s6272 = s6267.copy()
    s6272 = np.where(np.isin(s6267, [61, 25, 44]), 70, s6272)
    s6272 = np.where(np.isin(s6267, [55, 26]), 71, s6272)
    s6272 = np.where(np.isin(s6267, [27, 19]), 72, s6272)
    s6272 = np.where(np.isin(s6267, [69, 20]), 73, s6272)
    s6272 = np.where(np.isin(s6267, [10, 51]), 74, s6272)
    s6272 = np.where(np.isin(s6267, [37, 45]), 75, s6272)
    s6272 = np.where(np.isin(s6267, [28, 1]), 76, s6272)
    s6272 = np.where(np.isin(s6267, [40, 5]), 77, s6272)
    s6272 = np.where(np.isin(s6267, [8, 35, 4]), 78, s6272)
    s6272 = np.where(np.isin(s6267, [65, 49, 32]), 79, s6272)
    s6272 = np.where(np.isin(s6267, [68, 53]), 80, s6272)

    s6275 = s6272.copy()
    s6275 = np.where(s6272 == 81, 70, s6275)
    s6275 = np.where(np.isin(s6272, [13, 83]), 75, s6275)
    s6275 = np.where(np.isin(s6272, [21, 47]), 84, s6275)
    s6275 = np.where(np.isin(s6272, [77, 22]), 85, s6275)
    s6275 = np.where(np.isin(s6272, [73, 72, 29]), 87, s6275)
    s6275 = np.where(np.isin(s6272, [80, 41]), 88, s6275)
    s6275 = np.where(np.isin(s6272, [79, 78]), 89, s6275)
    s6275 = np.where(np.isin(s6272, [74, 24, 54]), 90, s6275)

    st_map = {
        99: np.nan,
        6: 1,
        9: 2,
        11: 3,
        12: 4,
        17: 5,
        18: 6,
        48: 7,
        39: 8,
        34: 9,
        42: 10,
        36: 11,
        88: 12,
        71: 13,
        84: 14,
        76: 15,
        85: 16,
        75: 17,
        90: 18,
        70: 19,
        87: 20,
        89: 21,
    }
    state = pd.Series(s6275).map(st_map).to_numpy(dtype=np.float64)

    asecwt = _parse_num(arr, 59, 68) / 10000.0
    sex = _parse_num(arr, 71, 71)
    race = _parse_num(arr, 72, 74)
    nonwhite = np.where(race == 100, 0.0, np.where(np.isin(race, [200, 700]), 1.0, np.nan))
    marst = _parse_num(arr, 75, 75)
    married = np.where((marst >= 1) & (marst <= 2), 1.0, np.where((marst >= 3) & (marst <= 6), 0.0, np.nan))
    popstat = _parse_num(arr, 76, 76)
    empstat_raw = _parse_num(arr, 79, 80)
    empstat = np.where(
        empstat_raw == 1,
        13,
        np.where(
            (empstat_raw >= 21) & (empstat_raw <= 22),
            20,
            np.where((empstat_raw >= 31) & (empstat_raw <= 35), 30, empstat_raw),
        ),
    )

    occ_raw = _parse_num(arr, 82, 85)
    occ1950 = _parse_num(arr, 86, 88)
    occ6267 = np.full(m, np.nan)
    for lo, hi, c in [
        (1, 6, 1),
        (7, 7, 2),
        (8, 10, 3),
        (11, 12, 4),
        (13, 14, 5),
        (15, 22, 6),
        (23, 28, 7),
        (29, 32, 8),
        (33, 34, 9),
        (35, 37, 10),
        (99, 99, 0),
    ]:
        occ6267 = np.where((occ_raw >= lo) & (occ_raw <= hi), c, occ6267)
    occ6875 = _map_occ1950_to_aggocc(occ1950)
    aggocc = np.where((year >= 1962) & (year <= 1967), occ6267, occ6875)
    occ_clean = np.where((empstat == 30) | (empstat == 13), 0, aggocc)

    ind_raw = _parse_num(arr, 89, 92)
    ind1950 = _parse_num(arr, 93, 95)
    indtemp = np.where((year >= 1963) & (year <= 1967), ind_raw - 1, ind_raw)
    indtemp = np.where(np.isin(indtemp, [98, 99]), 44, indtemp)
    ind6267 = np.full(m, np.nan)
    for lo, hi, c in [
        (0, 1, 1),
        (2, 2, 2),
        (3, 3, 3),
        (4, 14, 4),
        (15, 20, 5),
        (21, 22, 6),
        (23, 23, 7),
        (24, 24, 8),
        (25, 25, 9),
        (26, 27, 10),
        (28, 29, 11),
        (30, 31, 12),
        (32, 33, 13),
        (34, 34, 14),
        (35, 39, 15),
        (40, 43, 16),
        (44, 44, 0),
    ]:
        ind6267 = np.where((indtemp >= lo) & (indtemp <= hi), c, ind6267)
    ind6875 = np.full(m, np.nan)
    for lo, hi, c in [
        (100, 199, 1),
        (206, 236, 2),
        (246, 246, 3),
        (306, 399, 4),
        (406, 499, 5),
        (506, 568, 6),
        (578, 579, 7),
        (586, 598, 8),
        (606, 627, 9),
        (636, 699, 10),
        (716, 746, 11),
        (806, 817, 12),
        (826, 849, 13),
        (856, 859, 14),
        (868, 899, 15),
        (906, 936, 16),
        (0, 0, 0),
    ]:
        ind6875 = np.where((ind1950 >= lo) & (ind1950 <= hi), c, ind6875)
    aggind = np.where((year >= 1962) & (year <= 1967), ind6267, ind6875)
    ind_clean = np.where((empstat == 30) | (empstat == 13), 0, aggind)
    sic = np.full(m, np.nan)
    for cond, sc in [
        (ind_clean == 0, 0),
        (ind_clean == 1, 1),
        (ind_clean == 2, 2),
        (ind_clean == 3, 3),
        ((ind_clean >= 4) & (ind_clean <= 5), 4),
        ((ind_clean >= 6) & (ind_clean <= 8), 5),
        (ind_clean == 9, 6),
        (ind_clean == 10, 7),
        (ind_clean == 11, 8),
        ((ind_clean >= 12) & (ind_clean <= 15), 9),
        (ind_clean == 16, 10),
    ]:
        sic = np.where(cond, sc, sic)

    classwkr_raw = _parse_num(arr, 96, 97)
    classwkr = np.where(
        classwkr_raw == 0,
        0,
        np.where(
            classwkr_raw == 10,
            1,
            np.where(np.isin(classwkr_raw, [21, 24, 26, 29]), 2, np.nan),
        ),
    )

    ahrs = _parse_num(arr, 98, 100)
    qahrs = _parse_num(arr, 104, 105)
    uhrs1 = np.where(ahrs == 99, 98, np.where(ahrs == 999, 0, ahrs))
    uhrs1 = np.where((empstat_raw == 1) | (qahrs == 4), np.nan, uhrs1)
    uhrs2 = np.full(m, np.nan)
    uhrs2 = np.where(uhrs1 == 0, 0, uhrs2)
    for lo, hi, c in [
        (1, 14, 1),
        (15, 29, 2),
        (30, 34, 3),
        (35, 39, 4),
        (40, 40, 5),
        (41, 48, 6),
        (49, 59, 7),
        (60, 99, 8),
    ]:
        uhrs2 = np.where((uhrs1 >= lo) & (uhrs1 <= hi), c, uhrs2)

    febmar = _parse_num(arr, 115, 115)
    wks1 = _parse_num(arr, 128, 129)
    wks2_raw = _parse_num(arr, 130, 130)
    wks2 = np.where((febmar != 1) & (year >= 1962) & (year <= 1967), np.nan, wks2_raw)
    wks2 = np.where(wks2_raw == 9, np.nan, wks2)

    rot48_6263 = np.isin(rot, [4, 8]) & ((year == 1962) | (year == 1963))
    incwage_raw = _parse_num(arr, 156, 163)
    incwage = np.where(rot48_6263 | (incwage_raw >= 99999998), np.nan, incwage_raw)
    incbus_raw = _parse_num(arr, 164, 171)
    incfarm_raw = _parse_num(arr, 172, 179)
    incbus = np.where(rot48_6263 | (incbus_raw >= 99999998), np.nan, incbus_raw)
    incfarm = np.where(rot48_6263 | (incfarm_raw >= 99999998), np.nan, incfarm_raw)
    incbusfm = incbus + incfarm

    return pd.DataFrame(
        {
            "year": year,
            "_year": year - 1,
            "_slind": np.ones(m, dtype=np.int8),
            "statefip": sf,
            "_state": state,
            "_wtsupp": asecwt,
            "_wtnorm": asecwt,
            "_age": age,
            "_agecat": _map_agecat(age),
            "_sex": sex,
            "_race": np.where(race == 100, 1, np.where(race == 200, 2, 3)),
            "_nonwhite": nonwhite,
            "_married": married,
            "_popstat": popstat,
            "_gqtype": np.nan,
            "_classwkr": classwkr,
            "_occ": occ_clean,
            "_sic": sic,
            "_uhrswork1": uhrs1,
            "_uhrswork2": uhrs2,
            "_wkswork1": wks1,
            "_wkswork2": wks2,
            "_incwage": incwage,
            "_incbusfm": incbusfm,
            "occ1950": occ1950,
            "ind1950": ind1950,
            "_educ": np.nan,
        }
    )


def _load_census_50_60_70(path: Path, cyear: int) -> pd.DataFrame:
    """Stream fixed-width 1950 (`usa_00058.dat`), 1960 (`usa_00056.dat`), or 1970 (`usa_00047.dat`) Census."""
    line_len = {1950: 163, 1960: 143, 1970: 165}[cyear]
    chunk_lines = 1_500_000
    chunks: list[pd.DataFrame] = []
    with path.open("rb") as f:
        while True:
            raw = f.read(line_len * chunk_lines)
            if not raw:
                break
            n = len(raw) // line_len
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(n, line_len)
            if cyear == 1950:
                age = _parse_num(arr, 94, 96)
            elif cyear == 1960:
                age = _parse_num(arr, 69, 71)
            else:
                age = _parse_num(arr, 79, 81)
            keep16 = (age >= 16) & (age <= 64)
            idx = np.flatnonzero(keep16)
            if len(idx) == 0:
                continue
            sub = arr[idx]
            age_s = age[idx]
            if cyear == 1950:
                slpernum = _parse_num(sub, 29, 30)
                pernum = _parse_num(sub, 66, 69)
                slind = (slpernum == pernum).astype(np.int8)
                sf = _parse_num(sub, 44, 45)
                gqtype_raw = _parse_num(sub, 60, 60)
                gqtype = np.where(
                    (gqtype_raw >= 2) & (gqtype_raw <= 4),
                    1,
                    np.where(gqtype_raw == 5, 2, gqtype_raw),
                )
                perwt = _parse_num(sub, 70, 79) / 100.0
                slwt = _parse_num(sub, 80, 89) / 100.0
                wtsupp = perwt
                wtnorm = slwt
                sex = _parse_num(sub, 93, 93)
                marst = _parse_num(sub, 97, 97)
                race = _parse_num(sub, 98, 98)
                educd = _parse_num(sub, 104, 106)
                empstatd = _parse_num(sub, 108, 109)
                empstat = np.where(
                    (empstatd >= 21) & (empstatd <= 22),
                    20,
                    np.where((empstatd >= 31) & (empstatd <= 34), 30, empstatd),
                )
                classwkr = _parse_num(sub, 111, 111)
                occ1950 = _parse_num(sub, 118, 120)
                ind1950 = _parse_num(sub, 125, 127)
                wks2_raw = _parse_num(sub, 128, 128)
                wks2 = np.where(slind == 0, np.nan, wks2_raw)
                hrs2 = _parse_num(sub, 129, 129)
                incw_raw = _parse_num(sub, 137, 142)
                incw = np.where((slind == 0) | (incw_raw >= 999998), np.nan, incw_raw)
                incbf_raw = _parse_num(sub, 143, 147)
                incbf = np.where((slind == 0) | (incbf_raw == 99999), np.nan, incbf_raw)
            elif cyear == 1960:
                slind = np.ones(len(sub), dtype=np.int8)
                sf = _parse_num(sub, 42, 43)
                gqtype_raw = _parse_num(sub, 46, 46)
                gqtype = np.where(
                    (gqtype_raw >= 2) & (gqtype_raw <= 4),
                    1,
                    np.where((gqtype_raw >= 6) & (gqtype_raw <= 9), 2, gqtype_raw),
                )
                perwt = _parse_num(sub, 56, 65) / 100.0
                wtsupp = perwt
                wtnorm = perwt
                sex = _parse_num(sub, 68, 68)
                marst = _parse_num(sub, 72, 72)
                race = _parse_num(sub, 73, 73)
                educd = _parse_num(sub, 79, 81)
                empstat = _parse_num(sub, 83, 84)
                classwkr = _parse_num(sub, 86, 86)
                occ1950 = _parse_num(sub, 93, 95)
                ind1950 = _parse_num(sub, 100, 102)
                wks2 = _parse_num(sub, 103, 103)
                hrs2 = _parse_num(sub, 104, 104)
                incw_raw = _parse_num(sub, 116, 121)
                incw = np.where(incw_raw >= 999998, np.nan, incw_raw)
                incbf = _parse_num(sub, 122, 126)
            else:
                slind = np.ones(len(sub), dtype=np.int8)
                sf = _parse_num(sub, 42, 43)
                gqtype_raw = _parse_num(sub, 58, 58)
                gqtype = np.where(
                    (gqtype_raw >= 2) & (gqtype_raw <= 4),
                    1,
                    np.where((gqtype_raw >= 6) & (gqtype_raw <= 9), 2, gqtype_raw),
                )
                perwt = _parse_num(sub, 68, 77) / 100.0
                wtsupp = perwt
                wtnorm = perwt * 0.5
                sex = _parse_num(sub, 78, 78)
                marst = _parse_num(sub, 82, 82)
                race = _parse_num(sub, 83, 83)
                educd = _parse_num(sub, 89, 91)
                empstatd = _parse_num(sub, 93, 94)
                empstat = np.where(np.isin(empstatd, [14, 15]), 13, empstatd)
                classwkr = _parse_num(sub, 96, 96)
                occ1950 = _parse_num(sub, 103, 105)
                ind1950 = _parse_num(sub, 110, 112)
                wks2 = _parse_num(sub, 113, 113)
                hrs2 = _parse_num(sub, 114, 114)
                incw_raw = _parse_num(sub, 125, 130)
                incw = np.where(incw_raw >= 999998, np.nan, incw_raw)
                incbus = _parse_num(sub, 131, 136)
                incfarm = _parse_num(sub, 137, 142)
                incbf = np.where(
                    (incbus == 999999) | (incfarm == 999999), np.nan, incbus + incfarm
                )

            state = pd.Series(sf).map(STATEFIP_TO_STATE21).to_numpy(dtype=np.float64)
            married = np.where(
                (marst >= 1) & (marst <= 2),
                1.0,
                np.where((marst >= 3) & (marst <= 6), 0.0, np.nan),
            )
            aggocc = _map_occ1950_to_aggocc(occ1950)
            occ_clean = np.where((empstat == 30) | (empstat == 13), 0, aggocc)
            sic = _map_ind1950_to_sic(ind1950)
            sic = np.where((empstat == 30) | (empstat == 13), 0, sic)
            uhrs2 = np.where(empstat == 13, np.nan, hrs2)
            popstat = np.where(empstat == 13, 2, 1)

            chunks.append(
                pd.DataFrame(
                    {
                        "year": np.full(len(sub), cyear, dtype=np.int16),
                        "_year": np.full(len(sub), cyear - 1, dtype=np.int16),
                        "_slind": slind,
                        "statefip": sf,
                        "_state": state,
                        "_wtsupp": wtsupp,
                        "_wtnorm": wtnorm,
                        "_age": age_s,
                        "_agecat": _map_agecat(age_s),
                        "_sex": sex,
                        "_race": np.where(race == 1, 1, np.where(race == 2, 2, 3)),
                        "_nonwhite": np.where(race == 1, 0.0, 1.0),
                        "_married": married,
                        "_popstat": popstat,
                        "_gqtype": gqtype,
                        "_classwkr": classwkr,
                        "_occ": occ_clean,
                        "_sic": sic,
                        "_uhrswork1": np.nan,
                        "_uhrswork2": uhrs2,
                        "_wkswork1": np.nan,
                        "_wkswork2": wks2,
                        "_incwage": incw,
                        "_incbusfm": incbf,
                        "occ1950": occ1950,
                        "ind1950": ind1950,
                        "_educ": _map_educd_census(educd),
                    }
                )
            )
    return pd.concat(chunks, ignore_index=True)


def _enrich_micro(
    df_in: pd.DataFrame,
    *,
    is_cps: bool,
    cpi_dec: dict[int, float],
    wks_lookup: pd.Series,
    uhrs_lookup: pd.Series,
    luhrs_lookup: pd.Series,
) -> pd.DataFrame:
    d = df_in.copy()
    incwage_tc_1959 = 25000.0 / cpi_dec[1959]
    cpi_s = d["_year"].map(cpi_dec).to_numpy(dtype=np.float64)
    incw = d["_incwage"].to_numpy(dtype=np.float64)
    real_inc = incw / cpi_s
    real_inc = np.where(real_inc > incwage_tc_1959, incwage_tc_1959 * 1.45, real_inc)
    log_ann = np.full(len(d), np.nan, dtype=np.float64)
    pos_inc = np.isfinite(real_inc) & (real_inc > 0)
    log_ann[pos_inc] = np.log(real_inc[pos_inc])
    d["_logrealannwage"] = log_ann

    idx_wks = pd.MultiIndex.from_arrays(
        [d["_wkswork2"], d["_sex"], d["_nonwhite"], d["_agecat"]]
    )
    lwks = wks_lookup.reindex(idx_wks).to_numpy(dtype=np.float64)
    lwks = np.where((d["_wkswork2"] == 0) | d["_wkswork2"].isna(), np.nan, lwks)
    d["_logwkswork"] = lwks

    if is_cps:
        uhrs1 = d["_uhrswork1"].to_numpy(dtype=np.float64)
        uhrs = np.where(
            d["_uhrswork2"] == 0,
            0.0,
            np.where(d["_uhrswork2"].isin(range(1, 9)), uhrs1, np.nan),
        )
        luhrs = np.full(len(d), np.nan, dtype=np.float64)
        pos_h = np.isfinite(uhrs) & (uhrs > 0)
        luhrs[pos_h] = np.log(uhrs[pos_h])
    else:
        idx_hrs = pd.MultiIndex.from_arrays(
            [d["_uhrswork2"], d["_sex"], d["_nonwhite"], d["_agecat"]]
        )
        uhrs_hat = uhrs_lookup.reindex(idx_hrs).to_numpy(dtype=np.float64)
        luhrs_hat = luhrs_lookup.reindex(idx_hrs).to_numpy(dtype=np.float64)
        uhrs = np.where(
            d["_uhrswork2"] == 0,
            0.0,
            np.where(d["_uhrswork2"].isin(range(1, 9)), uhrs_hat, np.nan),
        )
        luhrs = np.where(d["_uhrswork2"].isin(range(1, 9)), luhrs_hat, np.nan)

    d["_uhrswork"] = uhrs
    d["_loguhrswork"] = luhrs
    d["_reallogwagewk"] = d["_logrealannwage"] - d["_logwkswork"]
    d["_reallogwage"] = d["_logrealannwage"] - d["_loguhrswork"] - d["_logwkswork"]

    incbf = d["_incbusfm"].to_numpy(dtype=np.float64)
    seshare = np.full(len(d), np.nan, dtype=np.float64)
    valid_se = np.isfinite(incw) & (incw != 0) & np.isfinite(incbf)
    np.divide(incbf, incw, out=seshare, where=valid_se)
    se_bad = np.isfinite(seshare) & ((seshare >= 0.1) | (seshare <= -0.1))

    sf0 = (
        (d["_age"] >= 16)
        & (d["_age"] <= 64)
        & (d["_popstat"] != 2)
        & (d["_gqtype"] != 1)
        & (~se_bad)
        & (~(d["_wtsupp"] < 0))
    )
    sf1 = (
        sf0
        & (d["_age"] >= 25)
        & (d["_age"] <= 64)
        & (d["_classwkr"] != 1)
        & d["_occ"].isin([1, 3, 4, 5, 6, 7, 8, 10])
        & d["_sic"].isin([2, 3, 4, 5, 6, 7, 8, 9, 10])
        & d["_state"].isin(range(1, 22))
    )
    sf2 = (
        sf1
        & d["_wkswork2"].isin([3, 4, 5, 6])
        & (d["_uhrswork"] >= 35)
        & d["_uhrswork"].notna()
    )
    d["_sample_flag_0"] = sf0.astype(np.int8)
    d["_sample_flag_1"] = sf1.astype(np.int8)
    d["_sample_flag_2"] = sf2.astype(np.int8)
    return d


# ---------------------------------------------------------------------------
# Component 2: Table 1 & Table 2 Equal Pay Act / Title VII Policy Regressions
# ---------------------------------------------------------------------------


def _run_policy_did_component(
    c50_e: pd.DataFrame,
    c60_e: pd.DataFrame,
    cps_6275: pd.DataFrame,
    records: list[EstimateRecord],
) -> dict[str, Any]:
    """Replicate Table 1 (State EPL design) and Table 2 (1960 Gender Wage Gap design)."""
    c60_sf0 = c60_e[c60_e["_sample_flag_0"] == 1].copy()
    c60_sf0["epa_fips"] = c60_sf0["statefip"].isin(EPA_FIPS).astype(np.float64)
    epa_cont_map = c60_sf0.groupby("_state")["epa_fips"].mean()

    c60_s2 = c60_e[c60_e["_sample_flag_2"] == 1].copy()
    m_cnt = c60_s2[c60_s2["_sex"] == 1].groupby(["_occ", "_sic", "_state"]).size()
    f_cnt = c60_s2[c60_s2["_sex"] == 2].groupby(["_occ", "_sic", "_state"]).size()

    c60_s2_v = c60_s2[c60_s2["_reallogwage"].notna() & (c60_s2["_wtnorm"] > 0)].copy()
    c60_s2_v["wy"] = c60_s2_v["_reallogwage"] * c60_s2_v["_wtnorm"]
    m_wm = c60_s2_v[c60_s2_v["_sex"] == 1].groupby(["_occ", "_sic", "_state"])[["wy", "_wtnorm"]].sum()
    f_wm = c60_s2_v[c60_s2_v["_sex"] == 2].groupby(["_occ", "_sic", "_state"])[["wy", "_wtnorm"]].sum()
    gap59 = ((m_wm["wy"] / m_wm["_wtnorm"]) - (f_wm["wy"] / f_wm["_wtnorm"])).to_frame("gap")
    gap59["mc"] = m_cnt
    gap59["fc"] = f_cnt
    gap59 = gap59[(gap59["mc"] >= 10) & (gap59["fc"] >= 10)]
    gap59_lookup = gap59["gap"]

    keep_cols = [
        "year",
        "_year",
        "_state",
        "_occ",
        "_sic",
        "_sex",
        "_age",
        "_nonwhite",
        "_loguhrswork",
        "_reallogwagewk",
        "_reallogwage",
        "_sample_flag_1",
    ]
    comp = pd.concat(
        [
            c50_e.loc[c50_e["_sample_flag_1"] == 1, keep_cols],
            c60_e.loc[c60_e["_sample_flag_1"] == 1, keep_cols],
            cps_6275.loc[cps_6275["_sample_flag_1"] == 1, keep_cols],
        ],
        ignore_index=True,
    )
    comp = comp[comp["_year"].isin([1949, 1959, *range(1961, 1975)])].copy()
    comp["_state_epa_cont"] = comp["_state"].map(epa_cont_map)
    comp["_state_epa"] = comp["_state"].isin(EPA_STATE_GROUPS).astype(np.int8)
    idx_nos = pd.MultiIndex.from_arrays([comp["_occ"], comp["_sic"], comp["_state"]])
    comp["_relwage59"] = gap59_lookup.reindex(idx_nos).to_numpy(dtype=np.float64)

    ev60 = comp[
        (comp["_year"] == 1959)
        & (comp["_sex"] == 2)
        & comp["_reallogwage"].notna()
        & comp["_relwage59"].notna()
    ]
    mg_all = float(ev60["_relwage59"].mean())
    mg_epa1 = float(ev60.loc[ev60["_state_epa"] == 1, "_relwage59"].mean())
    mg_epa0 = float(ev60.loc[ev60["_state_epa"] == 0, "_relwage59"].mean())

    reg_df = comp[comp["_reallogwagewk"].notna() & comp["_loguhrswork"].notna()].copy()
    reg_df["_age_sq"] = reg_df["_age"] ** 2
    reg_df["female"] = (reg_df["_sex"] == 2).astype(np.int8)
    reg_df["nos"] = (
        reg_df["_sic"].astype(int) * 10000
        + reg_df["_occ"].astype(int) * 100
        + reg_df["_state"].astype(int)
    ).astype(np.int32)
    reg_df["sic_yr"] = (
        reg_df["_sic"].astype(int) * 10000 + reg_df["_year"].astype(int)
    ).astype(np.int32)
    reg_df["occ_yr"] = (
        reg_df["_occ"].astype(int) * 10000 + reg_df["_year"].astype(int)
    ).astype(np.int32)
    reg_df["st_yr"] = (
        reg_df["_state"].astype(int) * 10000 + reg_df["_year"].astype(int)
    ).astype(np.int32)
    reg_df["sex_nos"] = reg_df["_sex"].astype(int) * 10000000 + reg_df["nos"]
    reg_df["sex_sic_yr"] = reg_df["_sex"].astype(int) * 1000000 + reg_df["sic_yr"]
    reg_df["sex_occ_yr"] = reg_df["_sex"].astype(int) * 1000000 + reg_df["occ_yr"]
    reg_df["sex_st_yr"] = reg_df["_sex"].astype(int) * 1000000 + reg_df["st_yr"]

    for c in ("_age", "_age_sq", "_nonwhite", "_loguhrswork"):
        reg_df[f"fem_{c}"] = reg_df["female"] * reg_df[c]

    t = reg_df["_year"].to_numpy(dtype=np.float64) - 1964.0
    pre = t
    post1 = np.maximum(0.0, t)
    post2 = np.maximum(0.0, t - 4.0)
    post_ind = (reg_df["_year"].to_numpy() >= 1964).astype(np.float64)

    # --- Table 1: State Equal Pay Law Design (`micro_regs_es_epl_v21.do`) ---
    treat_epl = 1.0 - reg_df["_state_epa_cont"].to_numpy(dtype=np.float64)
    reg_df["epl_post"] = post_ind * treat_epl
    reg_df["epl_pre"] = pre * treat_epl
    reg_df["epl_post1"] = post1 * treat_epl
    reg_df["epl_post2"] = post2 * treat_epl
    reg_df["fem_epl_post"] = reg_df["female"] * reg_df["epl_post"]
    reg_df["fem_epl_pre"] = reg_df["female"] * reg_df["epl_pre"]
    reg_df["fem_epl_post1"] = reg_df["female"] * reg_df["epl_post1"]
    reg_df["fem_epl_post2"] = reg_df["female"] * reg_df["epl_post2"]

    tab1_out: dict[str, Any] = {}
    for sex_code, sex_key in [(2, "col1_women"), (1, "col2_men")]:
        sub = reg_df[reg_df["_sex"] == sex_code]
        ms = pf.feols(
            "_reallogwagewk ~ epl_pre + epl_post1 + epl_post2 + _age + _age_sq + _nonwhite + _loguhrswork | nos + sic_yr + occ_yr",
            data=sub,
            vcov={"CRV1": "_state"},
            fixef_rm="singleton",
            ssc=pf.ssc(k_adj=True, k_fixef="nonnested", G_adj=True),
        )
        md = pf.feols(
            "_reallogwagewk ~ epl_post + _age + _age_sq + _nonwhite + _loguhrswork | nos + sic_yr + occ_yr",
            data=sub,
            vcov={"CRV1": "_state"},
            fixef_rm="singleton",
            ssc=pf.ssc(k_adj=True, k_fixef="nonnested", G_adj=True),
        )
        tab1_out[sex_key] = {
            "n": int(ms._N),
            "spline_1968": round(4.0 * float(ms.coef()["epl_post1"]), 6),
            "spline_1968_se": round(4.0 * float(ms.se()["epl_post1"]), 6),
            "trend_break_1964": round(float(ms.coef()["epl_post1"]), 6),
            "trend_break_1964_se": round(float(ms.se()["epl_post1"]), 6),
            "pre_trend_slope": round(float(ms.coef()["epl_pre"]), 6),
            "pre_trend_slope_se": round(float(ms.se()["epl_pre"]), 6),
            "simple_post_1964_dd": round(float(md.coef()["epl_post"]), 6),
            "simple_post_1964_dd_se": round(float(md.se()["epl_post"]), 6),
        }

    m1_ddd_spl = pf.feols(
        "_reallogwagewk ~ epl_pre + epl_post1 + epl_post2 + fem_epl_pre + fem_epl_post1 + fem_epl_post2 + _age + _age_sq + _nonwhite + _loguhrswork + fem__age + fem__age_sq + fem__nonwhite + fem__loguhrswork | sex_nos + sex_sic_yr + sex_occ_yr",
        data=reg_df,
        vcov={"CRV1": "_state"},
        fixef_rm="singleton",
        ssc=pf.ssc(k_adj=True, k_fixef="nonnested", G_adj=True),
    )
    m1_ddd_dd = pf.feols(
        "_reallogwagewk ~ epl_post + fem_epl_post + _age + _age_sq + _nonwhite + _loguhrswork + fem__age + fem__age_sq + fem__nonwhite + fem__loguhrswork | sex_nos + sex_sic_yr + sex_occ_yr",
        data=reg_df,
        vcov={"CRV1": "_state"},
        fixef_rm="singleton",
        ssc=pf.ssc(k_adj=True, k_fixef="nonnested", G_adj=True),
    )
    b1_spl = 4.0 * float(m1_ddd_spl.coef()["fem_epl_post1"])
    se1_spl = 4.0 * float(m1_ddd_spl.se()["fem_epl_post1"])
    b1_dd = float(m1_ddd_dd.coef()["fem_epl_post"])
    se1_dd = float(m1_ddd_dd.se()["fem_epl_post"])
    n1_ddd = int(m1_ddd_spl._N)
    tab1_out["col3_women_minus_men_ddd"] = {
        "n": n1_ddd,
        "spline_1968": round(b1_spl, 6),
        "spline_1968_se": round(se1_spl, 6),
        "trend_break_1964": round(float(m1_ddd_spl.coef()["fem_epl_post1"]), 6),
        "trend_break_1964_se": round(float(m1_ddd_spl.se()["fem_epl_post1"]), 6),
        "pre_trend_slope": round(float(m1_ddd_spl.coef()["fem_epl_pre"]), 6),
        "pre_trend_slope_se": round(float(m1_ddd_spl.se()["fem_epl_pre"]), 6),
        "simple_post_1964_ddd": round(b1_dd, 6),
        "simple_post_1964_ddd_se": round(se1_dd, 6),
    }

    records.append(
        EstimateRecord(
            estimate_id="bhs_2024_rep_tab1_col3_spl68",
            study_id=STUDY_ID,
            study_citation=STUDY_CITATION,
            publication_status="peer_reviewed",
            estimand_family="policy_did_log_gap_change",
            effect_size=round(b1_spl, 6),
            std_error=round(se1_spl, 6),
            sample_size=n1_ddd,
            country="United States",
            year_start=1949,
            year_end=1974,
            pay_concept="weekly_log_wage",
            female_minus_male_sign=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            source_type="replicated_original",
            table_ref="Table 1 Panel A Col 3 (State Equal Pay Law DDD, 1968 Spline Estimate)",
            notes=(
                "Women-minus-men triple-difference spline effect in 1968 (`4 * _sex2_post1_treat`) "
                "comparing states without vs. with pre-existing state Equal Pay Laws across 1950/1960 "
                "Censuses and 1962-1975 CPS ASEC, absorbing sex-interacted `sic#occ#state`, `sic#year`, "
                "and `occ#year` FEs, state-group-clustered SEs (`micro_regs_es_epl_v21.do`)."
            ),
            provenance=_prov("replication/code/micro_regs_es_epl_v21.do", "Table 1 Panel A Col 3"),
        )
    )
    records.append(
        EstimateRecord(
            estimate_id="bhs_2024_rep_tab1_col3_dd",
            study_id=STUDY_ID,
            study_citation=STUDY_CITATION,
            publication_status="peer_reviewed",
            estimand_family="policy_did_log_gap_change",
            effect_size=round(b1_dd, 6),
            std_error=round(se1_dd, 6),
            sample_size=int(m1_ddd_dd._N),
            country="United States",
            year_start=1949,
            year_end=1974,
            pay_concept="weekly_log_wage",
            female_minus_male_sign=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            source_type="replicated_original",
            table_ref="Table 1 Design Pooled Post-1964 DDD (`_sex2_post_treat`)",
            notes=(
                "Women-minus-men pooled post-1964 triple-difference effect (`_sex2_post_treat`) "
                "in states without pre-existing state Equal Pay Laws (`micro_regs_es_epl_v21.do`)."
            ),
            provenance=_prov(
                "replication/code/micro_regs_es_epl_v21.do", "Table 1 Design Post-1964 DDD"
            ),
        )
    )

    # --- Table 2: 1960 Gender Wage Gap Design (`micro_regs_es_gap_v21.do` & `table_hetero_law_v11.do`) ---
    rg = reg_df[reg_df["_relwage59"].notna()].copy()
    tg = rg["_relwage59"].to_numpy(dtype=np.float64)
    t_rg = rg["_year"].to_numpy(dtype=np.float64) - 1964.0
    rg["gap_post"] = (rg["_year"].to_numpy() >= 1964).astype(np.float64) * tg
    rg["gap_pre"] = t_rg * tg
    rg["gap_post1"] = np.maximum(0.0, t_rg) * tg
    rg["gap_post2"] = np.maximum(0.0, t_rg - 4.0) * tg
    rg["fem_gap_post"] = rg["female"] * rg["gap_post"]
    rg["fem_gap_pre"] = rg["female"] * rg["gap_pre"]
    rg["fem_gap_post1"] = rg["female"] * rg["gap_post1"]
    rg["fem_gap_post2"] = rg["female"] * rg["gap_post2"]

    tab2_out: dict[str, Any] = {
        "mean_gap_s1": round(mg_all, 6),
        "mean_gap_s1_state_law": round(mg_epa1, 6),
        "mean_gap_s1_no_state_law": round(mg_epa0, 6),
    }

    for sex_code, sex_key in [(2, "col1_women"), (1, "col2_men")]:
        sub = rg[rg["_sex"] == sex_code]
        ms = pf.feols(
            "_reallogwagewk ~ gap_pre + gap_post1 + gap_post2 + _age + _age_sq + _nonwhite + _loguhrswork | nos + st_yr + sic_yr + occ_yr",
            data=sub,
            vcov={"CRV1": "nos"},
            fixef_rm="singleton",
            ssc=pf.ssc(k_adj=True, k_fixef="nonnested", G_adj=True),
        )
        tab2_out[sex_key] = {
            "n": int(ms._N),
            "spline_1968_at_mean_gap": round(4.0 * mg_all * float(ms.coef()["gap_post1"]), 6),
            "spline_1968_at_mean_gap_se": round(4.0 * mg_all * float(ms.se()["gap_post1"]), 6),
            "trend_break_1964_raw": round(float(ms.coef()["gap_post1"]), 6),
            "trend_break_1964_raw_se": round(float(ms.se()["gap_post1"]), 6),
            "pre_trend_slope_raw": round(float(ms.coef()["gap_pre"]), 6),
            "pre_trend_slope_raw_se": round(float(ms.se()["gap_pre"]), 6),
        }

    ddd_specs = [
        (
            "col3_all_states",
            "bhs_2024_rep_tab2_col3_spl68",
            "Table 2 Panel A Col 3 (1960 Gender Wage Gap DDD, All States, 1968 Spline at Mean Gap)",
            rg,
            mg_all,
            True,
        ),
        (
            "col4_preexisting_state_law",
            "bhs_2024_rep_tab2_col4_statelaw_spl68",
            "Table 2 Panel A Col 4 (1960 Gender Wage Gap DDD, Pre-Existing State EPL, 1968 Spline)",
            rg[rg["_state_epa"] == 1],
            mg_epa1,
            False,
        ),
        (
            "col5_no_state_law",
            "bhs_2024_rep_tab2_col5_nostatelaw_spl68",
            "Table 2 Panel A Col 5 (1960 Gender Wage Gap DDD, No Pre-Existing State EPL, 1968 Spline)",
            rg[rg["_state_epa"] == 0],
            mg_epa0,
            False,
        ),
    ]

    for out_key, eid_spl, tbl_ref, sub_df, mg_val, emit_dd in ddd_specs:
        ms = pf.feols(
            "_reallogwagewk ~ gap_pre + gap_post1 + gap_post2 + fem_gap_pre + fem_gap_post1 + fem_gap_post2 + _age + _age_sq + _nonwhite + _loguhrswork + fem__age + fem__age_sq + fem__nonwhite + fem__loguhrswork | sex_nos + sex_st_yr + sex_sic_yr + sex_occ_yr",
            data=sub_df,
            vcov={"CRV1": "nos"},
            fixef_rm="singleton",
            ssc=pf.ssc(k_adj=True, k_fixef="nonnested", G_adj=True),
        )
        md = pf.feols(
            "_reallogwagewk ~ gap_post + fem_gap_post + _age + _age_sq + _nonwhite + _loguhrswork + fem__age + fem__age_sq + fem__nonwhite + fem__loguhrswork | sex_nos + sex_st_yr + sex_sic_yr + sex_occ_yr",
            data=sub_df,
            vcov={"CRV1": "nos"},
            fixef_rm="singleton",
            ssc=pf.ssc(k_adj=True, k_fixef="nonnested", G_adj=True),
        )
        b_spl = 4.0 * mg_val * float(ms.coef()["fem_gap_post1"])
        se_spl = 4.0 * mg_val * float(ms.se()["fem_gap_post1"])
        b_dd = mg_val * float(md.coef()["fem_gap_post"])
        se_dd = mg_val * float(md.se()["fem_gap_post"])
        n_obs = int(ms._N)
        tab2_out[out_key] = {
            "n": n_obs,
            "mean_gap_scale": round(mg_val, 6),
            "spline_1968_at_mean_gap": round(b_spl, 6),
            "spline_1968_at_mean_gap_se": round(se_spl, 6),
            "trend_break_1964_raw": round(float(ms.coef()["fem_gap_post1"]), 6),
            "trend_break_1964_raw_se": round(float(ms.se()["fem_gap_post1"]), 6),
            "simple_post_1964_ddd_at_mean_gap": round(b_dd, 6),
            "simple_post_1964_ddd_at_mean_gap_se": round(se_dd, 6),
        }
        records.append(
            EstimateRecord(
                estimate_id=eid_spl,
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="peer_reviewed",
                estimand_family="policy_did_log_gap_change",
                effect_size=round(b_spl, 6),
                std_error=round(se_spl, 6),
                sample_size=n_obs,
                country="United States",
                year_start=1949,
                year_end=1974,
                pay_concept="weekly_log_wage",
                female_minus_male_sign=True,
                controls_potential_exp=True,
                controls_hours=True,
                controls_occupation=True,
                controls_industry=True,
                source_type="replicated_original",
                table_ref=tbl_ref,
                notes=(
                    f"Women-minus-men Model 3 spline effect in 1968 evaluated at the 1960 mean "
                    f"NOS gender log hourly wage gap ({mg_val:.3f}), absorbing sex-interacted "
                    f"`sic#occ#state`, `state#year`, `sic#year`, and `occ#year` FEs, NOS-clustered "
                    f"SEs (`micro_regs_es_gap_v21.do` / `table_hetero_law_v11.do`)."
                ),
                provenance=_prov("replication/code/micro_regs_es_gap_v21.do", tbl_ref),
            )
        )
        if emit_dd:
            records.append(
                EstimateRecord(
                    estimate_id="bhs_2024_rep_tab2_col3_dd",
                    study_id=STUDY_ID,
                    study_citation=STUDY_CITATION,
                    publication_status="peer_reviewed",
                    estimand_family="policy_did_log_gap_change",
                    effect_size=round(b_dd, 6),
                    std_error=round(se_dd, 6),
                    sample_size=int(md._N),
                    country="United States",
                    year_start=1949,
                    year_end=1974,
                    pay_concept="weekly_log_wage",
                    female_minus_male_sign=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    controls_occupation=True,
                    controls_industry=True,
                    source_type="replicated_original",
                    table_ref=(
                        "Table 2 Design Pooled Post-1964 DDD Scaled at Mean 1960 Gap (`0.374`)"
                    ),
                    notes=(
                        "Women-minus-men pooled post-1964 triple-difference effect "
                        "(`_sex2_post_treat * 0.374`) across NOS job cells (`table_gap_v11.do`)."
                    ),
                    provenance=_prov(
                        "replication/code/table_gap_v11.do", "Table 2 Design Post-1964 DDD"
                    ),
                )
            )

    return {"table_1_state_epl_design": tab1_out, "table_2_1960_gap_design": tab2_out}


# ---------------------------------------------------------------------------
# Component 3: Decennial Census Counterfactual Ladders (1940, 1950, 1960, 1970)
# ---------------------------------------------------------------------------


def _run_census_ladder_for_df(
    df_c: pd.DataFrame,
    *,
    cyear: int,
    earn_year: int,
    outcome_col: str,
    pay_concept: str,
    tag_prefix: str,
    upstream_file: str,
    weighted: bool,
    sample_desc: str,
    records: list[EstimateRecord],
) -> dict[str, Any]:
    """Run 5-step nested `Tier 1 -> Tier 2 -> Tier 3 -> Tier 4a -> Tier 4b` Census ladder."""
    req = [
        outcome_col,
        "_sex",
        "_age",
        "_educ",
        "_race",
        "statefip",
        "_state",
        "_uhrswork2",
        "_wkswork2",
        "_occ",
        "_sic",
        "occ1950",
        "ind1950",
    ]
    sub = df_c[
        (df_c["_sample_flag_1"] == 1)
        & (df_c["_slind"] == 1)
        & df_c[req].notna().all(axis=1)
        & (df_c["_wtnorm"] > 0)
    ].copy()
    sub["female"] = (sub["_sex"] == 2).astype(np.int8)
    sub["pot_exp"] = np.maximum(sub["_age"] - sub["_educ"] - 6.0, 0.0)
    sub["pot_exp_sq"] = sub["pot_exp"] ** 2
    sub["nos"] = (
        sub["_sic"].astype(int) * 10000
        + sub["_occ"].astype(int) * 100
        + sub["_state"].astype(int)
    ).astype(np.int32)
    for ic in ("_educ", "_race", "statefip", "_uhrswork2", "_wkswork2", "occ1950", "ind1950"):
        sub[ic] = sub[ic].astype(np.int32)

    specs = [
        (
            "t1",
            f"Harmonized {cyear} Census ({sample_desc}, {pay_concept}) - Tier 1 Unconditional",
            f"{outcome_col} ~ female",
            dict(
                controls_education=False,
                controls_potential_exp=False,
                controls_hours=False,
                controls_occupation=False,
                controls_industry=False,
            ),
        ),
        (
            "t2",
            f"Harmonized {cyear} Census ({sample_desc}, {pay_concept}) - Tier 2 Pre-Career Human Capital",
            f"{outcome_col} ~ female + pot_exp + pot_exp_sq | _educ + _race + statefip",
            dict(
                controls_education=True,
                controls_potential_exp=True,
                controls_hours=False,
                controls_occupation=False,
                controls_industry=False,
            ),
        ),
        (
            "t3",
            f"Harmonized {cyear} Census ({sample_desc}, {pay_concept}) - Tier 3 (+Hours & Weeks)",
            f"{outcome_col} ~ female + pot_exp + pot_exp_sq | _educ + _race + statefip + _uhrswork2 + _wkswork2",
            dict(
                controls_education=True,
                controls_potential_exp=True,
                controls_hours=True,
                controls_occupation=False,
                controls_industry=False,
            ),
        ),
        (
            "t4a",
            f"Harmonized {cyear} Census ({sample_desc}, {pay_concept}) - Tier 4a (+Broad Occ x Ind x State NOS Cells)",
            f"{outcome_col} ~ female + pot_exp + pot_exp_sq | _educ + _race + statefip + _uhrswork2 + _wkswork2 + nos",
            dict(
                controls_education=True,
                controls_potential_exp=True,
                controls_hours=True,
                controls_occupation=True,
                controls_industry=True,
            ),
        ),
        (
            "t4b",
            f"Harmonized {cyear} Census ({sample_desc}, {pay_concept}) - Tier 4b (+Detailed 1950 Occ & Ind FEs)",
            f"{outcome_col} ~ female + pot_exp + pot_exp_sq | _educ + _race + statefip + _uhrswork2 + _wkswork2 + occ1950 + ind1950",
            dict(
                controls_education=True,
                controls_potential_exp=True,
                controls_hours=True,
                controls_occupation=True,
                controls_industry=True,
            ),
        ),
    ]

    ladder_out: dict[str, Any] = {"n_sample": int(len(sub)), "tiers": {}}
    for tier_key, tbl_ref, fml, flags in specs:
        m = pf.feols(
            fml,
            data=sub,
            weights="_wtnorm" if weighted else None,
            vcov={"CRV1": "statefip"},
            fixef_rm="none",
            ssc=pf.ssc(k_adj=True, k_fixef="nonnested", G_adj=True),
        )
        b = float(m.coef()["female"])
        se = float(m.se()["female"])
        n_obs = int(m._N)
        eid = f"bhs_2024_rep_harm_{tag_prefix}_{tier_key}"
        ladder_out["tiers"][tier_key] = {
            "estimate_id": eid,
            "beta": round(b, 6),
            "se": round(se, 6),
            "n": n_obs,
        }
        records.append(
            EstimateRecord(
                estimate_id=eid,
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="harmonized_replication",
                estimand_family="log_wage_gap",
                effect_size=round(b, 6),
                std_error=round(se, 6),
                sample_size=n_obs,
                country="United States",
                year_start=earn_year,
                year_end=earn_year,
                pay_concept=pay_concept,
                female_minus_male_sign=True,
                source_type="replicated_harmonized",
                table_ref=tbl_ref,
                notes=(
                    f"{cyear} U.S. Decennial Census ({earn_year} earnings, {sample_desc}) "
                    f"non-farm civilian wage/salary workers aged 25-64 (`_sample_flag_1 == 1`), "
                    f"identical estimation sample across Tiers 1-4, state-clustered SEs."
                ),
                provenance=_prov(f"replication/data/{upstream_file}", tbl_ref),
                **flags,
            )
        )
    return ladder_out


def _run_1950_1960_decompositions(
    c50_e: pd.DataFrame,
    c60_e: pd.DataFrame,
    records: list[EstimateRecord],
) -> dict[str, Any]:
    """Replicate Appendix Table 1 (`an_5060change_v4.do`) and 1960 within-between (`an_decomp60_v2.do`)."""
    # 1. Appendix Table 1: unweighted male-coefficient Oaxaca decomposition on 1950 & 1960 Censuses
    # Note: in Oaxaca with male coefficients as reference (`weight(1)` in Stata `oaxaca ... by(_sex)`
    # where `_sex=1` is male and `_sex=2` is female), the unexplained differential is equivalent to
    # evaluating `E[y_f] - X_f' beta_m` (female minus male sign!).
    tab_a1: dict[str, Any] = {}
    for cyear, earn_yr, df_c, tag in [
        (1950, 1949, c50_e, "1950"),
        (1960, 1959, c60_e, "1960"),
    ]:
        req = ["_reallogwagewk", "_loguhrswork", "_educ", "_age", "_married", "_nonwhite"]
        sub = df_c[
            (df_c["_sample_flag_1"] == 1)
            & (df_c["_slind"] == 1)
            & df_c[req].notna().all(axis=1)
        ].copy()
        sub["pot_exp"] = np.maximum(sub["_age"] - sub["_educ"] - 6.0, 0.0)
        sub["female"] = (sub["_sex"] == 2).astype(int)

        men = sub[sub["female"] == 0]
        wom = sub[sub["female"] == 1]
        raw_f_minus_m = float(wom["_reallogwagewk"].mean() - men["_reallogwagewk"].mean())

        # Panel B: without occupation and industry (`_loguhrswork _educ pot_exp _married _nonwhite`)
        m_b = pf.feols(
            "_reallogwagewk ~ _loguhrswork + _educ + pot_exp + _married + _nonwhite",
            data=men,
            vcov="hetero",
        )
        # Predict female counterfactual at male coefficients
        b_vec = m_b.coef()
        yhat_f_at_m = (
            float(b_vec["Intercept"])
            + float(b_vec["_loguhrswork"]) * wom["_loguhrswork"].to_numpy()
            + float(b_vec["_educ"]) * wom["_educ"].to_numpy()
            + float(b_vec["pot_exp"]) * wom["pot_exp"].to_numpy()
            + float(b_vec["_married"]) * wom["_married"].to_numpy()
            + float(b_vec["_nonwhite"]) * wom["_nonwhite"].to_numpy()
        )
        unexp_b = float(wom["_reallogwagewk"].mean() - np.mean(yhat_f_at_m))
        exp_b = raw_f_minus_m - unexp_b

        # Panel C: with detailed `occ1950` and `ind1950` FEs estimated on men
        # Use pooled regression interacting male indicator or predict via men's FE estimates
        m_c_pool = pf.feols(
            "_reallogwagewk ~ female + _loguhrswork + _educ + pot_exp + _married + _nonwhite | occ1950 + ind1950",
            data=sub,
            vcov={"CRV1": "statefip"},
            fixef_rm="none",
        )
        # Also compute exact male-coefficient Oaxaca with common-support occ1950 & ind1950 cells
        men_occ_ind_ok = wom["occ1950"].isin(set(men["occ1950"])) & wom["ind1950"].isin(
            set(men["ind1950"])
        )
        # Exact male OLS via dummy design on common support or pooled OLS SE
        X_cols = ["_loguhrswork", "_educ", "pot_exp", "_married", "_nonwhite"]
        occ_d = pd.get_dummies(sub["occ1950"].astype(int), prefix="o", drop_first=True, dtype=float)
        ind_d = pd.get_dummies(sub["ind1950"].astype(int), prefix="i", drop_first=True, dtype=float)
        X_all = np.column_stack(
            [np.ones(len(sub)), sub[X_cols].to_numpy(dtype=float), occ_d.to_numpy(), ind_d.to_numpy()]
        )
        m_mask = (sub["female"] == 0).to_numpy()
        f_mask = (sub["female"] == 1).to_numpy()
        Xm = X_all[m_mask]
        ym = sub.loc[m_mask, "_reallogwagewk"].to_numpy(dtype=float)
        beta_m, _, _, _ = np.linalg.lstsq(Xm, ym, rcond=None)
        xf_mean = X_all[f_mask].mean(axis=0)
        xm_mean = Xm.mean(axis=0)
        exp_c = float((xf_mean - xm_mean) @ beta_m)
        unexp_c = raw_f_minus_m - exp_c

        # Delta-method SE for unexplained Oaxaca gap (`var(ybar_f) + xf_mean' Cov(beta_m) xf_mean`)
        resid_m = ym - Xm @ beta_m
        # Bread `(Xm'Xm)^+` via SVD for numerical stability with collinear male-absent occ dummies
        u_svd, s_svd, vt_svd = np.linalg.svd(Xm, full_matrices=False)
        tol = 1e-10 * s_svd[0]
        s_inv = np.where(s_svd > tol, 1.0 / s_svd, 0.0)
        # `xf_mean @ (Xm'Xm)^+ @ Xm'` = `(xf_mean @ V @ S^+ ) @ U'`
        w_proj = (xf_mean @ (vt_svd.T * s_inv)) @ u_svd.T
        var_beta_part = float(np.sum((w_proj * resid_m) ** 2))
        yf = sub.loc[f_mask, "_reallogwagewk"].to_numpy(dtype=float)
        var_yf = float(np.var(yf, ddof=1) / len(yf))
        se_unexp_c = float(np.sqrt(var_yf + var_beta_part))

        Xm_b = np.column_stack([np.ones(len(men)), men[X_cols].to_numpy(dtype=float)])
        Xf_b_mean = np.concatenate([[1.0], wom[X_cols].mean().to_numpy(dtype=float)])
        beta_mb, _, _, _ = np.linalg.lstsq(Xm_b, ym, rcond=None)
        res_mb = ym - Xm_b @ beta_mb
        inv_xtx_b = np.linalg.pinv(Xm_b.T @ Xm_b)
        w_proj_b = (Xf_b_mean @ inv_xtx_b) @ Xm_b.T
        se_unexp_b = float(np.sqrt(var_yf + float(np.sum((w_proj_b * res_mb) ** 2))))

        tab_a1[tag] = {
            "n": int(len(sub)),
            "overall_female_minus_male_weekly_log_gap": round(raw_f_minus_m, 6),
            "panel_b_no_occ_ind_explained": round(exp_b, 6),
            "panel_b_no_occ_ind_unexplained": round(unexp_b, 6),
            "panel_b_no_occ_ind_unexplained_se": round(se_unexp_b, 6),
            "panel_c_with_occ1950_ind1950_explained": round(exp_c, 6),
            "panel_c_with_occ1950_ind1950_unexplained": round(unexp_c, 6),
            "panel_c_with_occ1950_ind1950_unexplained_se": round(se_unexp_c, 6),
            "pooled_ols_with_occ1950_ind1950": round(float(m_c_pool.coef()["female"]), 6),
            "female_share_in_male_occ_ind_support": round(float(men_occ_ind_ok.mean()), 6),
        }

        records.append(
            EstimateRecord(
                estimate_id=f"bhs_2024_rep_taba1_pnb_{tag}_unexp",
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="peer_reviewed",
                estimand_family="log_wage_gap",
                effect_size=round(unexp_b, 6),
                std_error=round(se_unexp_b, 6),
                sample_size=int(len(sub)),
                country="United States",
                year_start=earn_yr,
                year_end=earn_yr,
                pay_concept="weekly_log_wage",
                female_minus_male_sign=True,
                controls_education=True,
                controls_potential_exp=True,
                controls_hours=True,
                controls_children_marital=True,
                decomposition_reference="male_coefficients",
                source_type="replicated_original",
                table_ref=(
                    f"Appendix Table 1 Panel B ({cyear} Census Oaxaca Residual Weekly Gap, "
                    f"No Occ/Ind)"
                ),
                notes=(
                    f"Unweighted male-coefficient Oaxaca-Blinder residual weekly log wage "
                    f"differential (`female - male`) in the {cyear} Census adjusting for log hours, "
                    f"education, potential experience, marital status, and race (`an_5060change_v4.do`)."
                ),
                provenance=_prov(
                    "replication/code/an_5060change_v4.do",
                    f"Appendix Table 1 Panel B {cyear}",
                ),
            )
        )
        records.append(
            EstimateRecord(
                estimate_id=f"bhs_2024_rep_taba1_pnc_{tag}_unexp",
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="peer_reviewed",
                estimand_family="log_wage_gap",
                effect_size=round(unexp_c, 6),
                std_error=round(se_unexp_c, 6),
                sample_size=int(len(sub)),
                country="United States",
                year_start=earn_yr,
                year_end=earn_yr,
                pay_concept="weekly_log_wage",
                female_minus_male_sign=True,
                controls_education=True,
                controls_potential_exp=True,
                controls_hours=True,
                controls_occupation=True,
                controls_industry=True,
                controls_children_marital=True,
                decomposition_reference="male_coefficients",
                source_type="replicated_original",
                table_ref=(
                    f"Appendix Table 1 Panel C ({cyear} Census Oaxaca Residual Weekly Gap, "
                    f"+Detailed `occ1950` & `ind1950`)"
                ),
                notes=(
                    f"Unweighted male-coefficient Oaxaca-Blinder residual weekly log wage "
                    f"differential (`female - male`) in the {cyear} Census adding detailed 3-digit "
                    f"`occ1950` and `ind1950` indicators (`an_5060change_v4.do`)."
                ),
                provenance=_prov(
                    "replication/code/an_5060change_v4.do",
                    f"Appendix Table 1 Panel C {cyear}",
                ),
            )
        )

    # 2. 1960 Census within- vs. between-NOS decomposition (`an_decomp60_v2.do`)
    d60 = c60_e[(c60_e["_sample_flag_1"] == 1) & c60_e["_reallogwage"].notna()].copy()
    d60["female"] = (d60["_sex"] == 2).astype(int)
    d60["nos"] = (
        d60["_sic"].astype(int) * 10000
        + d60["_occ"].astype(int) * 100
        + d60["_state"].astype(int)
    )
    cell60 = (
        d60.groupby(["nos", "female"])["_reallogwage"]
        .agg(["mean", "count"])
        .unstack("female")
    )
    emp0 = cell60[("count", 0)].fillna(0.0).to_numpy(dtype=float)
    emp1 = cell60[("count", 1)].fillna(0.0).to_numpy(dtype=float)
    lw0 = cell60[("mean", 0)].to_numpy(dtype=float)
    lw1 = cell60[("mean", 1)].to_numpy(dtype=float)
    sh0 = emp0 / emp0.sum()
    sh1 = emp1 / emp1.sum()
    both = (emp0 > 0) & (emp1 > 0)
    lw_w = float(np.nansum(sh1 * lw1))
    lw_m = float(np.nansum(sh0 * lw0))
    gap_tot = lw_w - lw_m
    sh_only_w = float(sh1[~both].sum())
    sh_only_m = float(sh0[~both].sum())
    sh1_b = sh1[both] / sh1[both].sum()
    sh0_b = sh0[both] / sh0[both].sum()
    within_v1 = float(np.sum((lw1[both] - lw0[both]) * (1.0 - sh_only_w) * sh1_b))
    between_v1 = float(
        np.sum(((1.0 - sh_only_w) * sh1_b - (1.0 - sh_only_m) * sh0_b) * lw0[both])
    )
    within_v2 = float(np.sum((lw1[both] - lw0[both]) * (1.0 - sh_only_m) * sh0_b))
    between_v2 = float(
        np.sum(((1.0 - sh_only_w) * sh1_b - (1.0 - sh_only_m) * sh0_b) * lw1[both])
    )

    return {
        "appendix_table_1_1950_1960_oaxaca": tab_a1,
        "an_decomp60_within_between_nos": {
            "n_earners_1960": int(len(d60)),
            "n_nos_cells_total": int(len(cell60)),
            "n_nos_cells_both_sexes": int(both.sum()),
            "total_hourly_log_gap_female_minus_male": round(gap_tot, 6),
            "within_nos_share_female_weights": round(within_v1 / gap_tot, 6),
            "between_nos_share_female_weights": round(between_v1 / gap_tot, 6),
            "within_nos_share_male_weights": round(within_v2 / gap_tot, 6),
            "between_nos_share_male_weights": round(between_v2 / gap_tot, 6),
        },
    }


def _stream_1940_complete_count_census(
    dta_path: Path, cpi_1939: float, records: list[EstimateRecord]
) -> dict[str, Any]:
    """Stream `usa_00361.dta` (6.56 GB, 87.44M rows) in chunks using `usecols=[...]`."""
    t0 = time.time()
    _, meta = pyreadstat.read_dta(dta_path, metadataonly=True)
    total_rows_meta = int(meta.number_rows)

    usecols = [
        "serial",
        "statefip",
        "gq",
        "sex",
        "age",
        "race",
        "educd",
        "empstatd",
        "classwkr",
        "occ1950",
        "ind1950",
        "wkswork1",
        "hrswork1",
        "incwage",
        "incnonwg",
    ]

    # Accumulators for 100% complete-count 1940 NOS wage gaps (`process_1940census_v2.do`)
    # and 100% complete-count 1940 Tier 1 sufficient statistics (`N, sum_y, sum_y2` by sex & state)
    nos_sum_m: dict[int, float] = {}
    nos_cnt_m: dict[int, int] = {}
    nos_sum_f: dict[int, float] = {}
    nos_cnt_f: dict[int, int] = {}

    full_n_m = 0
    full_n_f = 0
    full_sy_m = 0.0
    full_sy_f = 0.0
    full_sy2_m = 0.0
    full_sy2_f = 0.0

    sub5_chunks: list[pd.DataFrame] = []
    rows_streamed = 0

    reader = pyreadstat.read_file_in_chunks(
        pyreadstat.read_dta, dta_path, chunksize=2_500_000, usecols=usecols
    )
    for chunk, _ in reader:
        rows_streamed += len(chunk)
        age = chunk["age"].to_numpy(dtype=np.float64)
        keep_age = (age >= 25) & (age <= 64)
        if not keep_age.any():
            continue
        c = chunk.loc[keep_age]
        age = age[keep_age]
        empstatd = c["empstatd"].to_numpy(dtype=np.float64)
        empstat = np.where(
            empstatd == 11,
            10,
            np.where(
                (empstatd >= 21) & (empstatd <= 22),
                20,
                np.where((empstatd >= 31) & (empstatd <= 34), 30, empstatd),
            ),
        )
        popstat = np.where(empstat == 13, 2, 1)
        gq = c["gq"].to_numpy(dtype=np.float64)
        incnonwg = c["incnonwg"].to_numpy(dtype=np.float64)
        occ1950 = c["occ1950"].to_numpy(dtype=np.float64)
        ind1950 = c["ind1950"].to_numpy(dtype=np.float64)
        sf = c["statefip"].to_numpy(dtype=np.float64)
        state = pd.Series(sf).map(STATEFIP_TO_STATE21).to_numpy(dtype=np.float64)

        aggocc = _map_occ1950_to_aggocc(occ1950)
        occ_clean = np.where((empstat == 30) | (empstat == 13), 0, aggocc)
        sic = _map_ind1950_to_sic(ind1950, allow_1940_codes=True)
        sic = np.where((empstat == 30) | (empstat == 13), 0, sic)

        incw_raw = c["incwage"].to_numpy(dtype=np.float64)
        incw = np.where(incw_raw >= 999998, np.nan, incw_raw)
        incw = np.where(incw == 5001, 5001.0 * 1.45, incw)
        wks1 = c["wkswork1"].to_numpy(dtype=np.float64)
        hrs1 = c["hrswork1"].to_numpy(dtype=np.float64)

        sf1_author = (
            (popstat != 2)
            & (gq != 3)
            & (incnonwg != 2)
            & np.isin(occ_clean, [1, 3, 4, 5, 6, 7, 8, 10])
            & np.isin(sic, [2, 3, 4, 5, 6, 7, 8, 9, 10])
            & np.isin(state, list(range(1, 22)))
        )

        valid_wage = (
            sf1_author
            & np.isfinite(incw)
            & (incw > 0)
            & (wks1 >= 1)
            & (wks1 <= 52)
            & (hrs1 >= 1)
            & (hrs1 <= 98)
        )
        if not valid_wage.any():
            continue

        idx_v = np.flatnonzero(valid_wage)
        sex_v = c["sex"].to_numpy(dtype=np.int8)[idx_v]
        incw_v = incw[idx_v]
        wks1_v = wks1[idx_v]
        hrs1_v = hrs1[idx_v]
        logwage_nom = np.log(incw_v) - np.log(wks1_v) - np.log(hrs1_v)
        reallogwage = np.log(incw_v / cpi_1939) - np.log(wks1_v) - np.log(hrs1_v)
        occ_v = occ_clean[idx_v].astype(np.int32)
        sic_v = sic[idx_v].astype(np.int32)
        st_v = state[idx_v].astype(np.int32)
        nos_v = sic_v * 10000 + occ_v * 100 + st_v

        # 1. `process_1940census_v2.do` exact `_sample_flag_2` NOS cell accumulation
        sf2_mask = (wks1_v >= 27) & (hrs1_v >= 35)
        if sf2_mask.any():
            df_nos = pd.DataFrame(
                {"nos": nos_v[sf2_mask], "sex": sex_v[sf2_mask], "lw": logwage_nom[sf2_mask]}
            )
            grp_nos = df_nos.groupby(["sex", "nos"])["lw"].agg(["sum", "count"])
            for (sx, nos_id), row_g in grp_nos.iterrows():
                nid = int(nos_id)
                if int(sx) == 1:
                    nos_sum_m[nid] = nos_sum_m.get(nid, 0.0) + float(row_g["sum"])
                    nos_cnt_m[nid] = nos_cnt_m.get(nid, 0) + int(row_g["count"])
                else:
                    nos_sum_f[nid] = nos_sum_f.get(nid, 0.0) + float(row_g["sum"])
                    nos_cnt_f[nid] = nos_cnt_f.get(nid, 0) + int(row_g["count"])

        # 2. Harmonized 1940 wage-earner sample (`classwkr != 1` & valid `educd`)
        classwkr_v = c["classwkr"].to_numpy(dtype=np.float64)[idx_v]
        educ_v = _map_educd_census(c["educd"].to_numpy(dtype=np.float64)[idx_v])
        harm_mask = (classwkr_v != 1) & np.isfinite(educ_v)
        if not harm_mask.any():
            continue

        rw_h = reallogwage[harm_mask]
        sx_h = sex_v[harm_mask]
        m_h = sx_h == 1
        f_h = sx_h == 2
        full_n_m += int(m_h.sum())
        full_n_f += int(f_h.sum())
        full_sy_m += float(rw_h[m_h].sum())
        full_sy_f += float(rw_h[f_h].sum())
        full_sy2_m += float(np.dot(rw_h[m_h], rw_h[m_h]))
        full_sy2_f += float(np.dot(rw_h[f_h], rw_h[f_h]))

        # 3. Deterministic 5% household sample (`serial % 20 == 0`) for Tier 1..4b regression ladder
        serial_h = c["serial"].to_numpy(dtype=np.int64)[idx_v][harm_mask]
        s5 = (serial_h % 20) == 0
        if s5.any():
            wks_s5 = wks1_v[harm_mask][s5]
            hrs_s5 = hrs1_v[harm_mask][s5]
            wks2_s5 = np.where(
                wks_s5 <= 13,
                1,
                np.where(
                    wks_s5 <= 26,
                    2,
                    np.where(wks_s5 <= 39, 3, np.where(wks_s5 <= 47, 4, np.where(wks_s5 <= 49, 5, 6))),
                ),
            )
            uhrs2_s5 = np.where(
                hrs_s5 <= 14,
                1,
                np.where(
                    hrs_s5 <= 29,
                    2,
                    np.where(
                        hrs_s5 <= 34,
                        3,
                        np.where(
                            hrs_s5 <= 39,
                            4,
                            np.where(
                                hrs_s5 == 40,
                                5,
                                np.where(hrs_s5 <= 48, 6, np.where(hrs_s5 <= 59, 7, 8)),
                            ),
                        ),
                    ),
                ),
            )
            race_s5 = c["race"].to_numpy(dtype=np.float64)[idx_v][harm_mask][s5]
            sub5_chunks.append(
                pd.DataFrame(
                    {
                        "_sample_flag_1": np.ones(int(s5.sum()), dtype=np.int8),
                        "_slind": np.ones(int(s5.sum()), dtype=np.int8),
                        "_wtnorm": np.ones(int(s5.sum()), dtype=np.float64),
                        "_reallogwage": rw_h[s5],
                        "_sex": sx_h[s5],
                        "_age": age[idx_v][harm_mask][s5],
                        "_educ": educ_v[harm_mask][s5],
                        "_race": np.where(race_s5 == 1, 1, np.where(race_s5 == 2, 2, 3)),
                        "statefip": sf[idx_v][harm_mask][s5],
                        "_state": st_v[harm_mask][s5],
                        "_uhrswork2": uhrs2_s5,
                        "_wkswork2": wks2_s5,
                        "_occ": occ_v[harm_mask][s5],
                        "_sic": sic_v[harm_mask][s5],
                        "occ1950": occ1950[idx_v][harm_mask][s5],
                        "ind1950": ind1950[idx_v][harm_mask][s5],
                    }
                )
            )

    # Compute 100% complete-count 1940 NOS wage gaps (`>=10` men & `>=10` women per NOS cell)
    nos_gaps_39: list[float] = []
    for nid, cm in nos_cnt_m.items():
        cf = nos_cnt_f.get(nid, 0)
        if cm >= 10 and cf >= 10:
            nos_gaps_39.append((nos_sum_m[nid] / cm) - (nos_sum_f[nid] / cf))

    # Compute exact 100% complete-count 1940 Tier 1 OLS & HC1 SE
    mean_m = full_sy_m / full_n_m
    mean_f = full_sy_f / full_n_f
    b_full_1940 = mean_f - mean_m
    var_m = (full_sy2_m - full_n_m * (mean_m**2)) / (full_n_m - 1)
    var_f = (full_sy2_f - full_n_f * (mean_f**2)) / (full_n_f - 1)
    se_full_1940 = float(np.sqrt(var_m / full_n_m + var_f / full_n_f))
    n_full_1940 = full_n_m + full_n_f

    records.append(
        EstimateRecord(
            estimate_id="bhs_2024_rep_harm_c1940_full_hr_t1",
            study_id=STUDY_ID,
            study_citation=STUDY_CITATION,
            publication_status="harmonized_replication",
            estimand_family="log_wage_gap",
            effect_size=round(b_full_1940, 6),
            std_error=round(se_full_1940, 6),
            sample_size=n_full_1940,
            country="United States",
            year_start=1939,
            year_end=1939,
            pay_concept="hourly_log_wage",
            female_minus_male_sign=True,
            source_type="replicated_harmonized",
            table_ref="Harmonized 1940 Complete-Count Census (100% Population, hourly_log_wage) - Tier 1",
            notes=(
                f"Exact 100% complete-count 1940 Decennial Census ({n_full_1940:,} non-farm "
                f"civilian wage/salary workers aged 25-64 streamed from {total_rows_meta:,} person "
                f"records in `usa_00361.dta`) unconditional hourly log wage gap."
            ),
            provenance=_prov("replication/data/usa_00361.dta", "1940 Complete-Count Tier 1"),
        )
    )

    df_1940_5pct = pd.concat(sub5_chunks, ignore_index=True)
    ladder_1940_5pct = _run_census_ladder_for_df(
        df_1940_5pct,
        cyear=1940,
        earn_year=1939,
        outcome_col="_reallogwage",
        pay_concept="hourly_log_wage",
        tag_prefix="c1940_5pct_hr",
        upstream_file="usa_00361.dta",
        weighted=False,
        sample_desc="5% deterministic household sample",
        records=records,
    )

    return {
        "metadata_total_rows": total_rows_meta,
        "rows_streamed": rows_streamed,
        "stream_elapsed_seconds": round(time.time() - t0, 2),
        "nos_1939_cells_with_10plus_by_sex": len(nos_gaps_39),
        "nos_1939_unweighted_mean_male_minus_female_gap": round(float(np.mean(nos_gaps_39)), 6),
        "complete_count_1940_tier1_hourly": {
            "n_total": n_full_1940,
            "n_men": full_n_m,
            "n_women": full_n_f,
            "beta": round(b_full_1940, 6),
            "se_hc1": round(se_full_1940, 6),
        },
        "sample_5pct_1940_hourly_ladder": ladder_1940_5pct,
    }


def run_replication(*, evict: bool = True, include_1940: bool = True) -> dict[str, Any]:
    t0 = time.time()
    records: list[EstimateRecord] = []

    with study_workspace(
        STUDY_ID,
        evict_extracted=evict,
        evict_archive_under_mb=500 if evict else 0,
    ) as ext_dir:
        rep_dir = ext_dir / "replication" if (ext_dir / "replication").exists() else ext_dir
        data_dir = rep_dir / "data"

        print("[1/4] Replicating digitized 1958-1967 BLS OWS & Senate Hearings data...")
        cpi_dec = _load_cpi_u_jan2022(data_dir)
        ows_results = _run_ows_component(data_dir, records)

        print("[2/4] Streaming CPS ASEC (1962-1979) and 1950/1960/1970 Decennial Censuses...")
        cps = _load_cps6279(data_dir / "cps_00035.dat")

        cps76 = cps[
            (cps["year"] >= 1976)
            & (cps["_wkswork1"] > 0)
            & cps["_wkswork2"].notna()
            & (cps["_wtnorm"] > 0)
        ].copy()
        cps76["wl"] = np.log(cps76["_wkswork1"]) * cps76["_wtnorm"]
        g_wks = cps76.groupby(
            ["_wkswork2", "_sex", "_nonwhite", "_agecat"], as_index=False
        )[["wl", "_wtnorm"]].sum()
        g_wks["hat"] = g_wks["wl"] / g_wks["_wtnorm"]
        wks_lookup = g_wks.set_index(["_wkswork2", "_sex", "_nonwhite", "_agecat"])["hat"]

        cps_hrs = cps[
            (cps["year"] > 1960)
            & (cps["_uhrswork1"] > 0)
            & cps["_uhrswork2"].isin(range(1, 9))
            & (cps["_wtnorm"] > 0)
        ].copy()
        cps_hrs["wh"] = cps_hrs["_uhrswork1"] * cps_hrs["_wtnorm"]
        cps_hrs["wlh"] = np.log(cps_hrs["_uhrswork1"]) * cps_hrs["_wtnorm"]
        g_hrs = cps_hrs.groupby(
            ["_uhrswork2", "_sex", "_nonwhite", "_agecat"], as_index=False
        )[["wh", "wlh", "_wtnorm"]].sum()
        g_hrs["uh"] = g_hrs["wh"] / g_hrs["_wtnorm"]
        g_hrs["luh"] = g_hrs["wlh"] / g_hrs["_wtnorm"]
        uhrs_lookup = g_hrs.set_index(["_uhrswork2", "_sex", "_nonwhite", "_agecat"])["uh"]
        luhrs_lookup = g_hrs.set_index(["_uhrswork2", "_sex", "_nonwhite", "_agecat"])["luh"]

        c50 = _load_census_50_60_70(data_dir / "usa_00058.dat", 1950)
        c60 = _load_census_50_60_70(data_dir / "usa_00056.dat", 1960)
        c70 = _load_census_50_60_70(data_dir / "usa_00047.dat", 1970)

        c50_e = _enrich_micro(
            c50,
            is_cps=False,
            cpi_dec=cpi_dec,
            wks_lookup=wks_lookup,
            uhrs_lookup=uhrs_lookup,
            luhrs_lookup=luhrs_lookup,
        )
        c60_e = _enrich_micro(
            c60,
            is_cps=False,
            cpi_dec=cpi_dec,
            wks_lookup=wks_lookup,
            uhrs_lookup=uhrs_lookup,
            luhrs_lookup=luhrs_lookup,
        )
        c70_e = _enrich_micro(
            c70,
            is_cps=False,
            cpi_dec=cpi_dec,
            wks_lookup=wks_lookup,
            uhrs_lookup=uhrs_lookup,
            luhrs_lookup=luhrs_lookup,
        )
        cps_6275 = _enrich_micro(
            cps[(cps["year"] >= 1962) & (cps["year"] <= 1975)],
            is_cps=True,
            cpi_dec=cpi_dec,
            wks_lookup=wks_lookup,
            uhrs_lookup=uhrs_lookup,
            luhrs_lookup=luhrs_lookup,
        )
        del cps, c50, c60, c70

        print("[3/4] Running Table 1 & Table 2 policy regressions and 1950-1970 Census ladders...")
        policy_results = _run_policy_did_component(c50_e, c60_e, cps_6275, records)
        del cps_6275

        decomp_5060 = _run_1950_1960_decompositions(c50_e, c60_e, records)

        census_ladders: dict[str, Any] = {}
        census_ladders["c1950_hourly"] = _run_census_ladder_for_df(
            c50_e,
            cyear=1950,
            earn_year=1949,
            outcome_col="_reallogwage",
            pay_concept="hourly_log_wage",
            tag_prefix="c1950_hr",
            upstream_file="usa_00058.dat",
            weighted=True,
            sample_desc="1% sample-line weighted",
            records=records,
        )
        del c50_e

        census_ladders["c1960_hourly"] = _run_census_ladder_for_df(
            c60_e,
            cyear=1960,
            earn_year=1959,
            outcome_col="_reallogwage",
            pay_concept="hourly_log_wage",
            tag_prefix="c1960_hr",
            upstream_file="usa_00056.dat",
            weighted=True,
            sample_desc="5% sample weighted",
            records=records,
        )
        census_ladders["c1960_weekly"] = _run_census_ladder_for_df(
            c60_e,
            cyear=1960,
            earn_year=1959,
            outcome_col="_reallogwagewk",
            pay_concept="weekly_log_wage",
            tag_prefix="c1960_wk",
            upstream_file="usa_00056.dat",
            weighted=True,
            sample_desc="5% sample weighted",
            records=records,
        )
        del c60_e

        census_ladders["c1970_hourly"] = _run_census_ladder_for_df(
            c70_e,
            cyear=1970,
            earn_year=1969,
            outcome_col="_reallogwage",
            pay_concept="hourly_log_wage",
            tag_prefix="c1970_hr",
            upstream_file="usa_00047.dat",
            weighted=True,
            sample_desc="2% combined state Form 1 & 2 weighted",
            records=records,
        )
        census_ladders["c1970_weekly"] = _run_census_ladder_for_df(
            c70_e,
            cyear=1970,
            earn_year=1969,
            outcome_col="_reallogwagewk",
            pay_concept="weekly_log_wage",
            tag_prefix="c1970_wk",
            upstream_file="usa_00047.dat",
            weighted=True,
            sample_desc="2% combined state Form 1 & 2 weighted",
            records=records,
        )
        del c70_e

        census_1940_res: dict[str, Any] = {}
        if include_1940:
            print("[4/4] Streaming 1940 Complete-Count Census (`usa_00361.dta`, 87.44M rows)...")
            census_1940_res = _stream_1940_complete_count_census(
                data_dir / "usa_00361.dta", cpi_dec[1939], records
            )

    # Validate every EstimateRecord and check unique estimate_ids
    seen_ids: set[str] = set()
    validated_dicts: list[dict[str, Any]] = []
    for rec in records:
        v = EstimateRecord.model_validate(rec.model_dump())
        if v.estimate_id in seen_ids:
            raise ValueError(f"Duplicate estimate_id: {v.estimate_id}")
        seen_ids.add(v.estimate_id)
        validated_dicts.append(v.model_dump(mode="json"))

    harness_dir = Path(__file__).resolve().parent
    results_payload = {
        "study_id": STUDY_ID,
        "study_citation": STUDY_CITATION,
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_estimates_emitted": len(validated_dicts),
        "n_replicated_original": sum(
            1 for r in validated_dicts if r["source_type"] == "replicated_original"
        ),
        "n_replicated_harmonized": sum(
            1 for r in validated_dicts if r["source_type"] == "replicated_harmonized"
        ),
        "bls_ows_1958_1967": ows_results,
        "policy_did_tables_1_and_2": policy_results,
        "decompositions_1950_1960": decomp_5060,
        "decennial_census_counterfactual_ladders": census_ladders,
        "census_1940_complete_count_stream": census_1940_res,
    }

    (harness_dir / "results.json").write_text(
        json.dumps(results_payload, indent=2) + "\n", encoding="utf-8"
    )
    (harness_dir / "estimates.json").write_text(
        json.dumps(validated_dicts, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Completed {STUDY_ID} in {results_payload['elapsed_seconds']:.1f}s: "
        f"wrote {len(validated_dicts)} EstimateRecords "
        f"({results_payload['n_replicated_original']} original, "
        f"{results_payload['n_replicated_harmonized']} harmonized)."
    )
    return results_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-evict",
        action="store_true",
        help="Keep extracted upstream files on F:\\ after running.",
    )
    parser.add_argument(
        "--skip-1940",
        action="store_true",
        help="Skip streaming the 6.56 GB 1940 Complete-Count Census (`usa_00361.dta`).",
    )
    args = parser.parse_args()
    run_replication(evict=not args.no_evict, include_1940=not args.skip_1940)


if __name__ == "__main__":
    main()
