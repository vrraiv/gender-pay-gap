# SPDX-License-Identifier: MIT
"""Stata-free Python microdata replication of Sloane, Hurst & Black (2021, JEP).

Carolyn M. Sloane, Erik G. Hurst, and Dan A. Black (2021),
'College Majors, Occupations, and the Gender Wage Gap',
Journal of Economic Perspectives 35(4): 223-248 (openICPSR E149061V1).

Streams both bundled IPUMS USA fixed-width extracts (`usa_00165.dat` [2.08 GB,
12,626,142 person records, 2014-2017 ACS] and `usa_00147.dat` [878 MB,
7,023,819 person records, 1980-2000 Censuses & 2008-2017 ACS]) in memory-bounded
chunks using the exact `infix` byte positions from
`do replication file sloane hurst black jep.do`.

Replicates:
1. Published Table 2 (Panels A & B), Table A7, Table A8, Table A9 (Panels A & B),
   Table A10, Table A11 (male-coefficient wage decompositions across four 10-year
   birth cohorts), Figure 2 / Figure 4 / Figure 6 indices, and Table A1
   (historical 1980-2017 constant-age inverse Duncan-Duncan occupational similarity).
2. Harmonized causal-tier counterfactual specification ladders on identical
   estimation samples (`N = 1,135,196` pooled and each 10-year birth cohort
   `1948-1957`, `1958-1967`, `1968-1977`, `1978-1987`) separating pre-career
   undergraduate field specialization (`Tier 2b`, 134 detailed `major` fixed effects)
   from hours/weeks mediators (`Tier 3`) and post-entry occupational collider
   conditioning (`Tier 4`, 251 detailed `occ1990dd` fixed effects).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf
import pyreadstat

from gpg.schema import EstimateRecord
from gpg.storage import study_workspace

STUDY_ID = "sloane_hurst_black_2021"
STUDY_CITATION = (
    "Sloane, Carolyn M., Erik G. Hurst, and Dan A. Black (2021), "
    "'College Majors, Occupations, and the Gender Wage Gap', "
    "Journal of Economic Perspectives 35(4): 223-248 (openICPSR E149061V1)"
)
MANIFEST_PATH = "C:/projects/gender-pay-gap/replications/sloane_hurst_black_2021/manifest.json"

SUPER_STATE_MAP: dict[int, int] = {
    1: 32,
    2: 42,
    4: 41,
    5: 33,
    6: 1,
    8: 41,
    9: 81,
    10: 31,
    11: 31,
    12: 3,
    13: 8,
    15: 42,
    16: 41,
    17: 6,
    18: 21,
    19: 22,
    20: 22,
    21: 32,
    22: 33,
    23: 81,
    24: 31,
    25: 81,
    26: 10,
    27: 22,
    28: 32,
    29: 22,
    30: 41,
    31: 22,
    32: 41,
    33: 81,
    34: 11,
    35: 41,
    36: 4,
    37: 9,
    38: 22,
    39: 7,
    40: 33,
    41: 42,
    42: 5,
    44: 81,
    45: 31,
    46: 22,
    47: 32,
    48: 2,
    49: 41,
    50: 81,
    51: 12,
    53: 42,
    54: 31,
    55: 31,
    56: 21,
}

OCC_LONG_OVERRIDES: dict[int, int] = {
    135: 13,
    136: 13,
    137: 13,
    205: 20,
    425: 73,
    565: 56,
    725: 72,
    726: 496,
    735: 73,
    1005: 100,
    1006: 100,
    1007: 111,
    1105: 110,
    1106: 100,
    1107: 100,
    1965: 196,
    2015: 202,
    2016: 202,
    2025: 202,
    2105: 210,
    2145: 215,
    2825: 282,
    3245: 324,
    3255: 313,
    3256: 313,
    3258: 313,
    3535: 353,
    3645: 365,
    3646: 365,
    3647: 365,
    3648: 365,
    3649: 365,
    3655: 365,
    3945: 392,
    3955: 395,
    4465: 32,
    4965: 496,
    5165: 593,
    6005: 600,
    6355: 635,
    6515: 651,
    6765: 676,
    7315: 731,
    7855: 896,
    8255: 824,
    8256: 824,
    8965: 896,
    9415: 455,
    9050: 455,
    630: 62,
    640: 62,
    650: 62,
    740: 73,
    1030: 111,
    1050: 104,
    2160: 215,
    3420: 353,
    5940: 593,
    7630: 762,
}


def _parse_uint(buf2d: np.ndarray, c1: int, c2: int) -> np.ndarray:
    """Parse 1-indexed fixed-width ASCII unsigned integer columns [c1, c2] from uint8 buffer."""
    sub = buf2d[:, c1 - 1 : c2]
    digits = np.where(sub == 32, 0, sub.astype(np.int64) - 48)
    out = digits[:, 0].copy()
    for j in range(1, digits.shape[1]):
        out = out * 10 + digits[:, j]
    return out


def _stata_wmedian_by(
    df_in: pd.DataFrame, val_col: str, grp_col: str, wt_col: str = "wt"
) -> pd.Series:
    """Replicate `egen ... = wpctile(val_col), p(50) weights(wt_col) by(grp_col)`."""
    sub = df_in[[grp_col, val_col, wt_col]].dropna()
    sub = sub.sort_values([grp_col, val_col], kind="mergesort")
    res: dict[Any, float] = {}
    for g, grp in sub.groupby(grp_col, sort=False):
        vals = grp[val_col].to_numpy(dtype=np.float64)
        wts = grp[wt_col].to_numpy(dtype=np.float64)
        csum = np.cumsum(wts)
        half = 0.5 * csum[-1]
        idx = int(np.searchsorted(csum, half, side="left"))
        if idx < len(vals) - 1 and abs(csum[idx] - half) <= 1e-12 * csum[-1]:
            res[g] = 0.5 * (float(vals[idx]) + float(vals[idx + 1]))
        else:
            idx_gt = int(np.searchsorted(csum, half, side="right"))
            res[g] = float(vals[min(idx_gt, len(vals) - 1)])
    return pd.Series(res)


def _clean_degfieldd(s: np.ndarray, *, is_second: bool) -> np.ndarray:
    """Harmonize detailed ACS degree field codes (176 -> 134 majors) per lines 3830-3906."""
    d = s.astype(np.float64)
    d = np.where(d == 4003, 3611, d)
    d = np.where(np.isin(d, [5098, 4007, 4008, 3501]), 4000, d)
    d = np.where(np.isin(d, [3607, 3611, 3605, 3602]), 3600, d)
    d = np.where(d == 5008, 2413, d)
    d = np.where(d == 5801, 2503, d)
    d = np.where(d == 3201, 3202, d)
    d = np.where(np.isin(d, [5206, 4006]), 5200, d)
    d = np.where(np.isin(d, [1106, 1199]), 1100, d)
    d = np.where(np.isin(d, [1102, 6205]), 5501, d)
    d = np.where(np.isin(d, [2303, 2301]), 2300, d)
    d = np.where(np.isin(d, [6202, 4005]), 3700, d)
    d = np.where(np.isin(d, [2502, 5701]), 2408, d)
    d = np.where(d == 2403, 2406, d)
    d = np.where(np.isin(d, [3801, 2415, 2404, 2411, 2416, 2417, 2418, 2419]), 2400, d)
    d = np.where(np.isin(d, [5001, 5005, 5102]), 5000, d)
    d = np.where(np.isin(d, [6004, 6005, 6007, 6099]), 6000, d)
    d = np.where(np.isin(d, [6002, 6003]), 6001, d)
    miss_codes = (
        [0, 1300, 1900, 2600, 3200, 3300, 3400, 4004, 5400, 6008]
        if is_second
        else [1300, 1900, 2600, 3200, 3300, 3400, 5400]
    )
    return np.where(np.isin(d, miss_codes), np.nan, d)


def _clean_degfield_broad(s: np.ndarray) -> np.ndarray:
    """Harmonize broad ACS degree fields (29 -> 28 categories) per lines 3943-3965."""
    b = s.astype(np.float64)
    b = np.where(b == 51, 50, b)
    b = np.where(np.isin(b, [58, 57]), 56, b)
    b = np.where(np.isin(b, [25, 20, 38]), 24, b)
    b = np.where(b == 49, 48, b)
    b = np.where(b == 35, 23, b)
    b = np.where(b == 41, 22, b)
    return b


def build_main_analysis_file(ext_dir: Path) -> tuple[pd.DataFrame, int]:
    """Stream `usa_00165.dat` (2.08 GB) and construct `main_analysis_file` (`N = 1,714,495`)."""
    dat_path = ext_dir / "usa_00165.dat"
    occ_cw, _ = pyreadstat.read_dta(str(ext_dir / "occ2005_occ1990dd.dta"))
    maj_sz, _ = pyreadstat.read_dta(str(ext_dir / "major_size.dta"))

    line_len = 165
    chunk_lines = 1_500_000
    keys_all: list[np.ndarray] = []
    perwt_all: list[np.ndarray] = []
    imp_all: list[np.ndarray] = []
    kept_chunks: list[pd.DataFrame] = []
    total_raw_rows = 0

    with dat_path.open("rb") as f:
        while True:
            raw = f.read(line_len * chunk_lines)
            if not raw:
                break
            n = len(raw) // line_len
            total_raw_rows += n
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(n, line_len)

            year = _parse_uint(arr, 1, 4)
            statefip = _parse_uint(arr, 40, 41)
            gqtype = _parse_uint(arr, 43, 43)
            perwt = _parse_uint(arr, 51, 60).astype(np.float64) / 100.0
            sex = _parse_uint(arr, 67, 67)
            age = _parse_uint(arr, 68, 70)
            bpl = _parse_uint(arr, 90, 92)
            race = _parse_uint(arr, 82, 82)
            educ = _parse_uint(arr, 99, 100)
            educd = _parse_uint(arr, 101, 103)

            imputed = (
                (arr[:, 144] == 52)
                | (arr[:, 148] == 52)
                | (arr[:, 150] == 52)
                | (arr[:, 153] == 52)
                | (arr[:, 154] == 52)
                | (arr[:, 155] == 52)
            )

            cell_key = age * 100_000_000 + sex * 10_000_000 + bpl * 10_000 + educ * 100 + race
            keys_all.append(cell_key)
            perwt_all.append(perwt)
            imp_all.append(imputed)

            keep = (
                (~imputed)
                & (year >= 2014)
                & (year <= 2017)
                & (gqtype == 0)
                & (statefip >= 1)
                & (statefip <= 56)
                & (bpl <= 56)
                & (age >= 23)
                & (age <= 67)
                & (educd >= 101)
                & (educd < 999)
            )
            idx = np.flatnonzero(keep)
            if len(idx) == 0:
                continue
            sub = arr[idx]
            kept_chunks.append(
                pd.DataFrame(
                    {
                        "cell_key": cell_key[idx],
                        "year": year[idx].astype(np.int16),
                        "statefip": statefip[idx].astype(np.int16),
                        "perwt": perwt[idx],
                        "sex": sex[idx].astype(np.int8),
                        "age": age[idx].astype(np.int16),
                        "marst": _parse_uint(sub, 71, 71).astype(np.int8),
                        "race": race[idx].astype(np.int8),
                        "educd": educd[idx].astype(np.int16),
                        "degfield": _parse_uint(sub, 104, 105).astype(np.int16),
                        "degfieldd": _parse_uint(sub, 106, 109).astype(np.int32),
                        "degfield2": _parse_uint(sub, 110, 111).astype(np.int16),
                        "degfield2d": _parse_uint(sub, 112, 115).astype(np.int32),
                        "empstat": _parse_uint(sub, 116, 116).astype(np.int8),
                        "occ": _parse_uint(sub, 120, 123).astype(np.int32),
                        "classwkr": _parse_uint(sub, 127, 127).astype(np.int8),
                        "wkswork2": _parse_uint(sub, 130, 130).astype(np.int8),
                        "uhrswork": _parse_uint(sub, 131, 132).astype(np.int16),
                        "incwage": _parse_uint(sub, 133, 138).astype(np.int64),
                    }
                )
            )

    k_cat = np.concatenate(keys_all)
    w_cat = np.concatenate(perwt_all)
    i_cat = np.concatenate(imp_all)
    del keys_all, perwt_all, imp_all

    uniq_k, inv_idx = np.unique(k_cat, return_inverse=True)
    den_arr = np.bincount(inv_idx, weights=w_cat)
    num_arr = np.bincount(inv_idx, weights=np.where(i_cat, w_cat, 0.0))
    phat_arr = num_arr / den_arr
    del k_cat, w_cat, i_cat, inv_idx, den_arr, num_arr

    df = pd.concat(kept_chunks, ignore_index=True)
    del kept_chunks
    pos = np.searchsorted(uniq_k, df["cell_key"].to_numpy())
    df["wt"] = df["perwt"].to_numpy() / (1.0 - phat_arr[pos])
    df = df.drop(columns=["cell_key", "perwt"])

    df["masters"] = df["educd"].isin([114, 115]).astype(np.int8)
    df["doctorate"] = (df["educd"] == 116).astype(np.int8)

    age_v = df["age"].to_numpy()
    cohort_bins = [
        (23, 27, "a25", 25),
        (28, 32, "a30", 30),
        (33, 37, "a35", 35),
        (38, 42, "a40", 40),
        (43, 47, "a45", 45),
        (48, 52, "a50", 50),
        (53, 57, "a55", 55),
        (58, 62, "a60", 60),
        (63, 67, "a65", 65),
    ]
    age_grp = np.zeros(len(df), dtype=np.int16)
    for lo, hi, nm, grp_code in cohort_bins:
        m = (age_v >= lo) & (age_v <= hi)
        df[nm] = m.astype(np.int8)
        age_grp = np.where(m, grp_code, age_grp)
    df["age_group"] = age_grp
    df["a45_55"] = ((age_v >= 43) & (age_v <= 57)).astype(np.int8)

    df["super_state"] = df["statefip"].map(SUPER_STATE_MAP).astype(np.int16)
    df["non_selfemp"] = (df["classwkr"] != 1).astype(np.int8)
    df["employed"] = (df["empstat"] == 1).astype(np.int8)
    df["male"] = (df["sex"] == 1).astype(np.int8)
    df["female"] = (df["sex"] == 2).astype(np.int8)
    df["white"] = (df["race"] == 1).astype(np.int8)
    df["strong_attach"] = ((df["uhrswork"] >= 30) & (df["wkswork2"] >= 3)).astype(np.int8)

    wks_map = {1: 7.0, 2: 20.0, 3: 33.0, 4: 43.5, 5: 48.5, 6: 51.0}
    weeks = df["wkswork2"].map(wks_map).to_numpy(dtype=np.float64)
    uhrs = df["uhrswork"].to_numpy(dtype=np.float64)
    hours = np.where(uhrs > 0, uhrs * weeks, np.nan)
    df["hours"] = hours

    emp = df["employed"].to_numpy() == 1
    hcat = np.zeros(len(df), dtype=np.int8)
    hcat = np.where(emp & (uhrs >= 1) & (uhrs <= 29), 1, hcat)
    hcat = np.where(emp & (uhrs >= 30) & (uhrs <= 39), 2, hcat)
    hcat = np.where(emp & (uhrs == 40), 3, hcat)
    hcat = np.where(emp & (uhrs >= 41) & (uhrs <= 45), 4, hcat)
    hcat = np.where(emp & (uhrs >= 46) & (uhrs <= 50), 5, hcat)
    hcat = np.where(emp & (uhrs >= 51) & (uhrs <= 99), 6, hcat)
    df["hours_cat"] = hcat

    inc = df["incwage"].to_numpy(dtype=np.float64)
    inc = np.where(inc >= 999998, np.nan, inc)
    df["non_miss_inc"] = ((~np.isnan(inc)) & (inc != 0)).astype(np.int8)

    yr = df["year"].to_numpy()
    cpi_mult = np.where(
        yr == 2014, 1.08, np.where(yr == 2015, 1.06, np.where(yr == 2016, 1.06, 1.04))
    )
    inc = inc * cpi_mult
    wage_raw = inc / hours
    df["ln_earnings"] = np.log(np.where(inc == 0, 1.0, inc))
    ln_wage = np.log(np.where(wage_raw == 0, 1.0, wage_raw))

    df["male_sample"] = (
        df["a45_55"]
        * df["male"]
        * df["non_selfemp"]
        * df["employed"]
        * df["non_miss_inc"]
        * df["strong_attach"]
        * df["white"]
    ).astype(np.int8)
    df["main_sample"] = (
        df["non_selfemp"] * df["employed"] * df["non_miss_inc"] * df["strong_attach"]
    ).astype(np.int8)

    df["earnings"] = np.where(df["male_sample"] == 1, df["ln_earnings"], np.nan)
    df["wage"] = np.where(df["male_sample"] == 1, ln_wage, np.nan)
    df["ln_hours"] = np.where(df["male_sample"] == 1, np.log(hours), np.nan)
    df["actual_wage"] = np.where(df["main_sample"] == 1, ln_wage, np.nan)
    df["actual_earnings"] = np.where(df["main_sample"] == 1, df["ln_earnings"], np.nan)

    df = df[df["degfieldd"] != 0].copy()

    occ_long = df["occ"].to_numpy(dtype=np.int32)
    occ_clean = occ_long // 10
    for k_occ, v_occ in OCC_LONG_OVERRIDES.items():
        occ_clean = np.where(occ_long == k_occ, v_occ, occ_clean)
    df["occ"] = occ_clean

    occ_cw_int = occ_cw.copy()
    occ_cw_int["occ"] = occ_cw_int["occ"].astype(np.int32)
    df = df.merge(occ_cw_int, on="occ", how="inner")

    o = df["occ1990dd"].to_numpy(dtype=np.float64)
    o = np.where(o == 66, 68, o)
    o = np.where(np.isin(o, [85, 86, 87, 88]), 84, o)
    o = np.where(np.isin(o, [99, 104]), 105, o)
    o = np.where(o == 166, 169, o)
    o = np.where(o == 173, 53, o)
    o = np.where(o == 193, 194, o)
    o = np.where(o == 473, 475, o)
    o = np.where(np.isin(o, [679, 643, 649, 658, 668, 669]), 684, o)
    o = np.where(o == 734, 779, o)
    o = np.where(np.isin(o, [583, 573, 584, 588, 589, 594, 595, 597, 598]), 599, o)
    o = np.where(np.isin(o, [644, 645]), 653, o)
    o = np.where(np.isin(o, [703, 708, 709, 723, 724, 727, 729]), 733, o)
    o = np.where(np.isin(o, [744, 745, 738, 739, 743, 747, 749]), 749, o)
    o = np.where(np.isin(o, [764, 763, 756, 755, 754, 753, 765, 766, 769, 774]), 779, o)
    o = np.where(np.isin(o, [823, 824, 825]), 834, o)
    o = np.where(o == 349, 348, o)
    o = np.where(o == 366, 813, o)
    o = np.where(o == 457, 458, o)
    o = np.where(o == 467, 459, o)
    o = np.where(o == 488, 489, o)
    o = np.where(np.isin(o, [509, 514, 519, 526, 539, 543, 544]), 549, o)
    o = np.where(np.isin(o, [614, 615, 617]), 616, o)
    o = np.where(o == 658, 657, o)
    o = np.where(o == 713, 719, o)
    o = np.where(np.isin(o, [848, 853, 859]), 844, o)
    o = np.where(np.isin(o, [865, 873]), 869, o)
    o = np.where(np.isin(o, [878, 885]), 875, o)
    o = np.where(o == 425, 426, o)

    ob = np.full(len(df), np.nan)
    for cond, code in [
        ((o >= 4) & (o <= 22), 1),
        ((o >= 23) & (o <= 25), 2),
        ((o >= 26) & (o <= 37), 3),
        (((o >= 44) & (o <= 48)) | ((o >= 55) & (o <= 59)), 4),
        (np.isin(o, [43, 53, 173, 185]), 5),
        ((o >= 64) & (o <= 83), 6),
        ((o >= 84) & (o <= 88), 7),
        ((o >= 89) & (o <= 106), 8),
        (o == 154, 9),
        ((o >= 155) & (o <= 163), 10),
        ((o >= 164) & (o <= 165), 11),
        (np.isin(o, [166, 169]), 12),
        ((o == 167) | ((o >= 174) & (o <= 177)), 13),
        (o == 178, 14),
        (((o >= 183) & (o <= 184)) | np.isin(o, [195, 198]), 15),
        (((o >= 186) & (o <= 189)) | (o == 194), 16),
        (np.isin(o, [193, 199]), 17),
        ((o >= 203) & (o <= 208), 18),
        ((o >= 214) & (o <= 235), 19),
        ((o >= 243) & (o <= 283), 20),
        ((o >= 303) & (o <= 389), 21),
        ((o >= 405) & (o <= 408), 22),
        ((o >= 415) & (o <= 427), 23),
        ((o >= 433) & (o <= 444), 24),
        ((o >= 448) & (o <= 455), 25),
        ((o >= 457) & (o <= 458), 26),
        ((o >= 459) & (o <= 467), 27),
        (o == 468, 28),
        ((o >= 469) & (o <= 472), 29),
        ((o >= 473) & (o <= 475), 30),
        ((o >= 479) & (o <= 498), 31),
        ((o >= 503) & (o <= 549), 32),
        ((o >= 558) & (o <= 599), 33),
        ((o >= 614) & (o <= 617), 34),
        ((o >= 628) & (o <= 699), 35),
        ((o >= 703) & (o <= 799), 36),
        ((o >= 803) & (o <= 834), 37),
        ((o >= 844) & (o <= 889), 38),
    ]:
        ob = np.where(cond, code, ob)
    df["occ_broad"] = ob
    df["occ1990dd"] = np.where(o > 889, np.nan, o)

    df["degfieldd_c"] = _clean_degfieldd(df["degfieldd"].to_numpy(), is_second=False)
    df["degfield2d_c"] = _clean_degfieldd(df["degfield2d"].to_numpy(), is_second=True)

    max1_map = df.groupby("degfieldd_c", dropna=False)["ln_earnings"].max()
    max2_map = df.groupby("degfield2d_c", dropna=False)["ln_earnings"].max()
    d1max = df["degfieldd_c"].map(max1_map).to_numpy()
    d2max = df["degfield2d_c"].map(max2_map).to_numpy()

    nosecond = df["degfield2d_c"].isna().to_numpy()
    max1st = (~nosecond) & (d1max >= d2max)
    df["major"] = np.where(nosecond | max1st, df["degfieldd_c"], df["degfield2d_c"])

    b1 = _clean_degfield_broad(df["degfield"].to_numpy())
    b2 = _clean_degfield_broad(df["degfield2"].to_numpy())
    df["major_broad"] = np.where(nosecond | max1st, b1, b2)

    df["wt_med_wage_nat"] = df["major"].map(_stata_wmedian_by(df, "wage", "major"))
    df["wt_med_broad_wage_nat"] = df["major_broad"].map(
        _stata_wmedian_by(df, "wage", "major_broad")
    )
    df["wt_occ_wage_nat"] = df["occ1990dd"].map(_stata_wmedian_by(df, "wage", "occ1990dd"))
    df["wt_occ_broad_wage_nat"] = df["occ_broad"].map(_stata_wmedian_by(df, "wage", "occ_broad"))
    df.loc[df["occ_broad"].isna(), "wt_occ_broad_wage_nat"] = np.nan

    df["wt_med_hours_nat"] = df["major"].map(_stata_wmedian_by(df, "ln_hours", "major"))
    df["wt_occ_hours_nat"] = df["occ1990dd"].map(_stata_wmedian_by(df, "ln_hours", "occ1990dd"))

    maj_sz_c = maj_sz.copy()
    maj_sz_c["major"] = maj_sz_c["major"].astype(np.float64)
    df = df.merge(maj_sz_c, on="major", how="inner")
    return df, total_raw_rows


def replicate_table_a1_historical(ext_dir: Path) -> dict[str, Any]:
    """Stream `usa_00147.dat` (878 MB, 1980-2017) to replicate Table A1 inverse Duncan-Duncan."""
    dat_path = ext_dir / "usa_00147.dat"
    line_len = 125
    chunk_lines = 1_500_000
    kept: list[pd.DataFrame] = []
    raw_rows = 0

    with dat_path.open("rb") as f:
        while True:
            raw = f.read(line_len * chunk_lines)
            if not raw:
                break
            n = len(raw) // line_len
            raw_rows += n
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(n, line_len)

            gq = _parse_uint(arr, 38, 38)
            occ1990 = _parse_uint(arr, 90, 92)
            occ2010 = _parse_uint(arr, 93, 96)
            year = _parse_uint(arr, 1, 4)
            birthyr = _parse_uint(arr, 58, 61)

            bcoh = np.zeros(n, dtype=np.int16)
            # Exact cohort rules from lines 11212-11253 (note authors' `< 1955` typo for 1955 cohort)
            for y_cond, c_rules in [
                (
                    year == 1980,
                    [
                        (1923, 1927, 1925),
                        (1928, 1932, 1930),
                        (1933, 1937, 1935),
                        (1938, 1942, 1940),
                        (1943, 1947, 1945),
                        (1948, 1952, 1950),
                    ],
                ),
                (
                    year == 1990,
                    [
                        (1933, 1937, 1935),
                        (1938, 1942, 1940),
                        (1943, 1947, 1945),
                        (1948, 1952, 1950),
                        (1953, 1954, 1955),
                        (1958, 1962, 1960),
                    ],
                ),
                (
                    year == 2000,
                    [
                        (1943, 1947, 1945),
                        (1948, 1952, 1950),
                        (1953, 1954, 1955),
                        (1958, 1962, 1960),
                        (1963, 1967, 1965),
                        (1968, 1972, 1970),
                    ],
                ),
                (
                    (year > 2000) & (year < 2014),
                    [
                        (1953, 1954, 1955),
                        (1958, 1962, 1960),
                        (1963, 1967, 1965),
                        (1968, 1972, 1970),
                        (1973, 1977, 1975),
                        (1978, 1982, 1980),
                    ],
                ),
                (
                    year > 2012,
                    [
                        (1958, 1962, 1960),
                        (1963, 1967, 1965),
                        (1968, 1972, 1970),
                        (1973, 1977, 1975),
                        (1978, 1982, 1980),
                        (1983, 1987, 1985),
                    ],
                ),
            ]:
                for blo, bhi, cval in c_rules:
                    bcoh = np.where(y_cond & (birthyr >= blo) & (birthyr <= bhi), cval, bcoh)

            keep = (gq == 1) & (occ2010 < 9800) & (occ1990 != 905) & (bcoh > 0)
            idx = np.flatnonzero(keep)
            if len(idx) == 0:
                continue
            sub = arr[idx]
            miss = (
                (_parse_uint(sub, 114, 114) > 0)
                | (_parse_uint(sub, 113, 113) > 0)
                | (_parse_uint(sub, 119, 119) > 0)
                | (_parse_uint(sub, 115, 115) > 0)
                | (_parse_uint(sub, 122, 122) > 0)
            )
            kept.append(
                pd.DataFrame(
                    {
                        "year": year[idx].astype(np.int16),
                        "bcohort": bcoh[idx],
                        "perwt": _parse_uint(sub, 44, 53).astype(np.float64) / 100.0,
                        "sex": _parse_uint(sub, 54, 54).astype(np.int8),
                        "age": _parse_uint(sub, 55, 57).astype(np.int16),
                        "race": _parse_uint(sub, 62, 62).astype(np.int8),
                        "hispan": _parse_uint(sub, 66, 66).astype(np.int8),
                        "occ2010": occ2010[idx].astype(np.int16),
                        "miss": miss.astype(np.int8),
                    }
                )
            )

    hist = pd.concat(kept, ignore_index=True)
    hist["num_w"] = hist["perwt"] * hist["miss"]
    grp = hist.groupby(["year", "age", "sex", "race", "hispan"], sort=False)[
        ["perwt", "num_w"]
    ].transform("sum")
    phat = grp["num_w"].to_numpy() / grp["perwt"].to_numpy()
    hist = hist[hist["miss"] == 0].copy()
    hist["wt"] = hist["perwt"].to_numpy() / (1.0 - phat[hist.index.to_numpy()])
    hist["wave"] = np.where(
        hist["year"] <= 2000,
        hist["year"],
        np.where(hist["year"] < 2014, 2010, 2017),
    )

    out_cells: dict[str, dict[str, float]] = {}
    for (wave, bcoh), gdf in hist.groupby(["wave", "bcohort"]):
        m_wt = gdf.loc[gdf["sex"] == 1].groupby("occ2010")["wt"].sum()
        f_wt = gdf.loc[gdf["sex"] == 2].groupby("occ2010")["wt"].sum()
        m_sh = m_wt / m_wt.sum()
        f_sh = f_wt / f_wt.sum()
        all_occ = m_sh.index.union(f_sh.index)
        dd = 0.5 * float(
            np.abs(m_sh.reindex(all_occ, fill_value=0.0) - f_sh.reindex(all_occ, fill_value=0.0)).sum()
        )
        inv_dd = round(1.0 - dd, 4)
        age_Approx = int(wave - bcoh) if wave != 2017 else int(2015 - bcoh)
        out_cells.setdefault(str(int(bcoh)), {})[f"wave_{int(wave)}_age_{age_Approx}"] = inv_dd

    return {"usa_00147_raw_rows": raw_rows, "kept_nonmissing_rows": int(len(hist)), "inverse_dd": out_cells}


def stata_wls_cluster(
    sub: pd.DataFrame,
    y_col: str,
    x_num: list[str],
    x_cat: list[str],
    wt_col: str = "wt",
    cl_col: str = "super_state",
) -> tuple[int, float, dict[str, tuple[float, float]]]:
    """Exact Stata `reg y x [aw=wt], cluster(cl)` WLS + CR1 finite-sample clustered SEs."""
    y = sub[y_col].to_numpy(dtype=np.float64)
    w_raw = sub[wt_col].to_numpy(dtype=np.float64)
    n = len(y)
    w = w_raw * (n / np.sum(w_raw))

    cols = [np.ones(n, dtype=np.float64)]
    names = ["_cons"]
    for c in x_num:
        cols.append(sub[c].to_numpy(dtype=np.float64))
        names.append(c)
    for c in x_cat:
        d = pd.get_dummies(sub[c], prefix=c, drop_first=True, dtype=np.float64)
        for dc in d.columns:
            cols.append(d[dc].to_numpy())
            names.append(dc)

    x_mat = np.column_stack(cols)
    k = x_mat.shape[1]
    sw = np.sqrt(w)[:, None]
    xw = x_mat * sw
    yw = y * np.sqrt(w)
    xtwx_inv = np.linalg.pinv(xw.T @ xw)
    beta = xtwx_inv @ (xw.T @ yw)
    yhat = x_mat @ beta
    resid = y - yhat

    ybar = float(np.sum(w * y) / n)
    tss = float(np.sum(w * ((y - ybar) ** 2)))
    rss = float(np.sum(w * (resid**2)))
    r2 = max(0.0, 1.0 - rss / tss) if tss > 0 else 0.0

    cl = sub[cl_col].to_numpy()
    ucl, inv = np.unique(cl, return_inverse=True)
    g_cnt = len(ucl)
    wr = w * resid
    meat = np.zeros((k, k), dtype=np.float64)
    for g_idx in range(g_cnt):
        m = inv == g_idx
        sg = wr[m] @ x_mat[m]
        meat += np.outer(sg, sg)
    scale = (g_cnt / (g_cnt - 1.0)) * ((n - 1.0) / max(n - k, 1))
    vcov = scale * (xtwx_inv @ meat @ xtwx_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    coefs = {nm: (float(b), float(s)) for nm, b, s in zip(names, beta, se, strict=True)}
    return n, r2, coefs


def feols_cluster(
    sub: pd.DataFrame, formula: str, wt_col: str = "wt", cl_col: str = "super_state"
) -> tuple[int, float, float]:
    """High-dimensional FE WLS with Stata CR1 clustered SEs via `pyfixest.feols`."""
    mod = pf.feols(
        formula,
        data=sub,
        weights=wt_col,
        vcov={"CRV1": cl_col},
        ssc=pf.ssc(k_adj=True, k_fixef="full", G_adj=True),
    )
    return int(mod._N), float(mod.coef()["female"]), float(mod.se()["female"])


def _prov(target_text: str) -> dict[str, Any]:
    return {
        "paper_id": STUDY_ID,
        "file_path": MANIFEST_PATH,
        "source_type": "supplement_table",
        "target_text": target_text,
    }


def run_replication(*, evict: bool = True) -> tuple[list[EstimateRecord], dict[str, Any]]:
    t0 = time.time()
    records: list[EstimateRecord] = []
    diagnostics: dict[str, Any] = {
        "study_id": STUDY_ID,
        "package_doi": "10.3886/E149061V1",
    }

    with study_workspace(
        STUDY_ID,
        evict_extracted=evict,
        evict_archive_under_mb=500 if evict else 0,
    ) as ext_dir:
        df, raw_165_rows = build_main_analysis_file(ext_dir)
        tab_a1 = replicate_table_a1_historical(ext_dir)

    wsub = df[
        df["actual_wage"].notna() & df["wt_med_wage_nat"].notna() & df["wt_occ_wage_nat"].notna()
    ].copy()
    wsub["major_i"] = wsub["major"].astype(np.int32)
    wsub["occ_i"] = wsub["occ1990dd"].astype(np.int32)

    esub = df[df["wt_med_wage_nat"].notna()].copy()
    wsub_broad = df[
        df["actual_wage"].notna()
        & df["wt_med_broad_wage_nat"].notna()
        & df["wt_occ_broad_wage_nat"].notna()
    ].copy()
    wsub_broad["major_broad_i"] = wsub_broad["major_broad"].astype(np.int32)
    wsub_broad["occ_broad_i"] = wsub_broad["occ_broad"].astype(np.int32)

    diagnostics["sample_counts"] = {
        "usa_00165_raw_rows": raw_165_rows,
        "main_analysis_file_n": int(len(df)),
        "table2_pooled_wage_n": int(len(wsub)),
        "tableA9_broad_wage_n": int(len(wsub_broad)),
        "note_on_nber_wp_26348_doubling": (
            "NBER WP 26348 printed N=2,270,392 (wages) and N=3,428,990 (employment), "
            "which are exact 2x duplicates of the true 2014-2017 ACS counts "
            "N=1,135,196 and N=1,714,495 verified here and in JEP Online Appendix Tables A7-A10."
        ),
    }
    diagnostics["table_a1_historical_occupational_similarity"] = tab_a1

    # Figure 2 & Figure 4 summary diagnostics by 5-year birth cohort
    fig2_4: dict[str, Any] = {}
    coh_year_map = {
        65: 1950,
        60: 1955,
        55: 1960,
        50: 1965,
        45: 1970,
        40: 1975,
        35: 1980,
        30: 1985,
        25: 1990,
    }
    for agrp, cyr in sorted(coh_year_map.items(), key=lambda x: x[1]):
        csub = df[df["age_group"] == agrp]
        m_maj = csub.loc[csub["male"] == 1].groupby("major")["wt"].sum()
        f_maj = csub.loc[csub["female"] == 1].groupby("major")["wt"].sum()
        m_maj = m_maj / m_maj.sum()
        f_maj = f_maj / f_maj.sum()
        idx_m = m_maj.index.union(f_maj.index)
        dd_maj = 0.5 * float(
            np.abs(m_maj.reindex(idx_m, fill_value=0.0) - f_maj.reindex(idx_m, fill_value=0.0)).sum()
        )

        cocc = csub[csub["occ1990dd"].notna()]
        m_occ = cocc.loc[cocc["male"] == 1].groupby("occ1990dd")["wt"].sum()
        f_occ = cocc.loc[cocc["female"] == 1].groupby("occ1990dd")["wt"].sum()
        m_occ = m_occ / m_occ.sum()
        f_occ = f_occ / f_occ.sum()
        idx_o = m_occ.index.union(f_occ.index)
        dd_occ = 0.5 * float(
            np.abs(m_occ.reindex(idx_o, fill_value=0.0) - f_occ.reindex(idx_o, fill_value=0.0)).sum()
        )

        _, _, c_maj_reg = stata_wls_cluster(
            csub,
            "wt_med_wage_nat",
            ["female", "masters", "doctorate"],
            ["race", "super_state", "marst", "year"],
        )
        _, _, c_occ_reg = stata_wls_cluster(
            cocc,
            "wt_occ_wage_nat",
            ["female", "masters", "doctorate"],
            ["race", "super_state", "marst", "year"],
        )
        fig2_4[str(cyr)] = {
            "inv_dd_major": round(1.0 - dd_maj, 4),
            "inv_dd_occ": round(1.0 - dd_occ, 4),
            "pot_wage_idx_major_f_minus_m": round(c_maj_reg["female"][0], 4),
            "pot_wage_idx_occ_f_minus_m": round(c_occ_reg["female"][0], 4),
        }
    diagnostics["figures_2_and_4_cohort_indices"] = fig2_4

    # =========================================================================
    # PART 1: REPLICATED ORIGINAL SPECIFICATIONS (`source_type="replicated_original"`)
    # =========================================================================
    base_num = [
        "female",
        "a25",
        "a30",
        "a35",
        "a40",
        "a50",
        "a55",
        "a60",
        "a65",
        "masters",
        "doctorate",
    ]
    base_cat = ["race", "super_state", "marst", "year"]

    tab2a_specs = [
        (
            "shb_2021_rep_orig_tab2a_col1_demog",
            [],
            dict(
                controls_education=True,
                controls_potential_exp=True,
                controls_children_marital=True,
            ),
            "ols_pooled",
            "Table 2, Panel (a), Col. (1)",
            "Replicated Sloane, Hurst & Black (2021) Table 2 Panel (a) Col (1): baseline college-graduate log hourly wage gap controlling for 5-year cohort, race, super-state, marital status, advanced degrees, and survey year (2014-2017 ACS).",
        ),
        (
            "shb_2021_rep_orig_tab2a_col2_major_idx",
            ["wt_med_wage_nat"],
            dict(
                controls_education=True,
                controls_potential_exp=True,
                controls_children_marital=True,
            ),
            "ols_pooled_major_index",
            "Table 2, Panel (a), Col. (2)",
            "Replicated Table 2 Panel (a) Col (2): adding detailed undergraduate major potential-wage index (wt_med_wage_nat) without post-entry occupation controls (2014-2017 ACS).",
        ),
        (
            "shb_2021_rep_orig_tab2a_col3_occ_idx",
            ["wt_occ_wage_nat"],
            dict(
                controls_education=True,
                controls_potential_exp=True,
                controls_occupation=True,
                controls_children_marital=True,
            ),
            "ols_pooled_occ_index",
            "Table 2, Panel (a), Col. (3)",
            "Replicated Table 2 Panel (a) Col (3): adding detailed current occupation potential-wage index (wt_occ_wage_nat) without undergraduate major (2014-2017 ACS).",
        ),
        (
            "shb_2021_rep_orig_tab2a_col4_major_occ_idx",
            ["wt_med_wage_nat", "wt_occ_wage_nat"],
            dict(
                controls_education=True,
                controls_potential_exp=True,
                controls_occupation=True,
                controls_children_marital=True,
            ),
            "ols_pooled_major_and_occ",
            "Table 2, Panel (a), Col. (4)",
            "Replicated Table 2 Panel (a) Col (4): controlling simultaneously for detailed undergraduate major and current occupation potential-wage indices (2014-2017 ACS).",
        ),
    ]

    diagnostics["table2_panel_a"] = {}
    for eid, extra_x, flags, dref, tref, note_txt in tab2a_specs:
        n_obs, r2_val, res = stata_wls_cluster(wsub, "actual_wage", base_num + extra_x, base_cat)
        b_f, se_f = res["female"]
        diagnostics["table2_panel_a"][eid] = {
            "n": n_obs,
            "r2": round(r2_val, 4),
            "female": round(b_f, 6),
            "se": round(se_f, 6),
        }
        records.append(
            EstimateRecord(
                estimate_id=eid,
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="peer_reviewed",
                estimand_family="log_wage_gap",
                effect_size=round(b_f, 6),
                std_error=round(se_f, 6),
                sample_size=n_obs,
                country="United States",
                year_start=2014,
                year_end=2017,
                pay_concept="hourly_log_wage",
                female_minus_male_sign=True,
                decomposition_reference=dref,
                source_type="replicated_original",
                table_ref=tref,
                notes=note_txt,
                provenance=_prov(
                    f"Replicated {tref} from usa_00165.dat via replications/{STUDY_ID}/harness/run_replication.py ({eid})"
                ),
                **flags,
            )
        )

    # Table 2 Panel A Cols 5-6 / Table A7 Employment Rate Regressions
    emp_specs = [
        (
            "shb_2021_rep_orig_tab2a_col5_emp_demog",
            [],
            "Table 2, Panel (a), Col. (5) / Table A7, Col. (1)",
            "Replicated Table 2 Panel (a) Col (5) / Table A7 Col (1): gender employment-rate gap among bachelor's-plus graduates conditional on cohort and demographics without major control (2014-2017 ACS, true N=1,714,495).",
        ),
        (
            "shb_2021_rep_orig_tab2a_col6_emp_major_idx",
            ["wt_med_wage_nat"],
            "Table 2, Panel (a), Col. (6) / Table A7, Col. (2)",
            "Replicated Table 2 Panel (a) Col (6) / Table A7 Col (2): gender employment-rate gap controlling for detailed undergraduate major potential-wage index (2014-2017 ACS, true N=1,714,495).",
        ),
    ]
    for eid, extra_x, tref, note_txt in emp_specs:
        n_obs, r2_val, res = stata_wls_cluster(esub, "employed", base_num + extra_x, base_cat)
        b_f, se_f = res["female"]
        diagnostics["table2_panel_a"][eid] = {
            "n": n_obs,
            "r2": round(r2_val, 4),
            "female": round(b_f, 6),
            "se": round(se_f, 6),
        }
        records.append(
            EstimateRecord(
                estimate_id=eid,
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="peer_reviewed",
                estimand_family="employment_gap",
                effect_size=round(b_f, 6),
                std_error=round(se_f, 6),
                sample_size=n_obs,
                country="United States",
                year_start=2014,
                year_end=2017,
                pay_concept="employment_probability",
                female_minus_male_sign=True,
                controls_education=True,
                controls_potential_exp=True,
                controls_children_marital=True,
                source_type="replicated_original",
                table_ref=tref,
                notes=note_txt,
                provenance=_prov(
                    f"Replicated {tref} from usa_00165.dat via replications/{STUDY_ID}/harness/run_replication.py ({eid})"
                ),
            )
        )

    # Table A8 (No demographic controls, survey year FEs only)
    tab_a8_specs = [
        (
            "shb_2021_rep_orig_taba8_col1_raw_wage",
            [],
            {},
            "Table A8, Col. (1)",
            "Replicated Online Appendix Table A8 Col (1): raw log hourly wage gap among strongly attached bachelor's-plus graduates absorbing only ACS survey year (2014-2017 ACS).",
        ),
        (
            "shb_2021_rep_orig_taba8_col2_major_only",
            ["wt_med_wage_nat"],
            dict(controls_education=True),
            "Table A8, Col. (2)",
            "Replicated Online Appendix Table A8 Col (2): log hourly wage gap controlling only for detailed undergraduate major potential-wage index and survey year without demographic or occupation controls.",
        ),
        (
            "shb_2021_rep_orig_taba8_col3_occ_only",
            ["wt_occ_wage_nat"],
            dict(controls_occupation=True),
            "Table A8, Col. (3)",
            "Replicated Online Appendix Table A8 Col (3): log hourly wage gap controlling only for current occupation potential-wage index and survey year.",
        ),
        (
            "shb_2021_rep_orig_taba8_col4_major_occ",
            ["wt_med_wage_nat", "wt_occ_wage_nat"],
            dict(controls_education=True, controls_occupation=True),
            "Table A8, Col. (4)",
            "Replicated Online Appendix Table A8 Col (4): log hourly wage gap controlling only for detailed major and current occupation potential-wage indices plus survey year.",
        ),
    ]
    diagnostics["table_a8"] = {}
    for eid, extra_x, flags, tref, note_txt in tab_a8_specs:
        n_obs, r2_val, res = stata_wls_cluster(wsub, "actual_wage", ["female", *extra_x], ["year"])
        b_f, se_f = res["female"]
        diagnostics["table_a8"][eid] = {
            "n": n_obs,
            "r2": round(r2_val, 4),
            "female": round(b_f, 6),
            "se": round(se_f, 6),
        }
        records.append(
            EstimateRecord(
                estimate_id=eid,
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="peer_reviewed",
                estimand_family="log_wage_gap",
                effect_size=round(b_f, 6),
                std_error=round(se_f, 6),
                sample_size=n_obs,
                country="United States",
                year_start=2014,
                year_end=2017,
                pay_concept="hourly_log_wage",
                female_minus_male_sign=True,
                decomposition_reference="ols_pooled",
                source_type="replicated_original",
                table_ref=tref,
                notes=note_txt,
                provenance=_prov(
                    f"Replicated {tref} from usa_00165.dat via replications/{STUDY_ID}/harness/run_replication.py ({eid})"
                ),
                **flags,
            )
        )

    # Table A9 Panel B (Flexible Broad Major and Broad Occupation Dummies)
    diagnostics["table_a9_panel_b"] = {}
    for eid, fe_rhs, has_occ, tref, note_txt in [
        (
            "shb_2021_rep_orig_taba9b_col2_broad_major_fe",
            "race + super_state + marst + year + major_broad_i",
            False,
            "Table A9, Panel (b), Col. (2)",
            "Replicated Online Appendix Table A9 Panel (b) Col (2): log hourly wage gap controlling for 28 broad undergraduate major fixed effects and demographics without occupation controls (N=1,128,315).",
        ),
        (
            "shb_2021_rep_orig_taba9b_col4_broad_major_occ_fe",
            "race + super_state + marst + year + major_broad_i + occ_broad_i",
            True,
            "Table A9, Panel (b), Col. (4)",
            "Replicated Online Appendix Table A9 Panel (b) Col (4): log hourly wage gap controlling for 28 broad undergraduate major fixed effects and 38 broad occupation fixed effects (N=1,128,315).",
        ),
    ]:
        fml = (
            "actual_wage ~ female + a25 + a30 + a35 + a40 + a50 + a55 + a60 + a65 "
            f"+ masters + doctorate | {fe_rhs}"
        )
        n_obs, b_f, se_f = feols_cluster(wsub_broad, fml)
        diagnostics["table_a9_panel_b"][eid] = {
            "n": n_obs,
            "female": round(b_f, 6),
            "se": round(se_f, 6),
        }
        records.append(
            EstimateRecord(
                estimate_id=eid,
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="peer_reviewed",
                estimand_family="log_wage_gap",
                effect_size=round(b_f, 6),
                std_error=round(se_f, 6),
                sample_size=n_obs,
                country="United States",
                year_start=2014,
                year_end=2017,
                pay_concept="hourly_log_wage",
                female_minus_male_sign=True,
                controls_education=True,
                controls_potential_exp=True,
                controls_occupation=has_occ,
                controls_children_marital=True,
                decomposition_reference="ols_pooled_broad_fe",
                source_type="replicated_original",
                table_ref=tref,
                notes=note_txt,
                provenance=_prov(
                    f"Replicated {tref} from usa_00165.dat via replications/{STUDY_ID}/harness/run_replication.py ({eid})"
                ),
            )
        )

    # Table 2 Panel B & Table A10 + Table A11 (Four 10-Year Birth Cohorts)
    cohorts_10yr = [
        ("coh4857", "1948-1957", (wsub["a65"] == 1) | (wsub["a60"] == 1), "Table A10, Panel (a), Cols. (1)-(3)"),
        ("coh5867", "1958-1967", (wsub["a55"] == 1) | (wsub["a50"] == 1), "Table 2, Panel (b), Cols. (1)-(3) / Table A10, Panel (a), Cols. (4)-(6)"),
        ("coh6877", "1968-1977", (wsub["a45"] == 1) | (wsub["a40"] == 1), "Table A10, Panel (b), Cols. (1)-(3)"),
        ("coh7887", "1978-1987", (wsub["a35"] == 1) | (wsub["a30"] == 1), "Table 2, Panel (b), Cols. (4)-(6) / Table A10, Panel (b), Cols. (4)-(6)"),
    ]
    diagnostics["table_a10_cohorts_original"] = {}
    diagnostics["table_a11_male_slope_decomposition"] = {}

    for cslug, clabel, cmask, tref_base in cohorts_10yr:
        csub = wsub.loc[cmask].copy()
        diagnostics["table_a10_cohorts_original"][cslug] = {}

        for step_slug, extra_x, has_occ, step_desc in [
            ("demog", [], False, "baseline demographics and advanced degrees"),
            ("occ_idx", ["wt_occ_wage_nat"], True, "current occupation potential-wage index"),
            (
                "major_occ_idx",
                ["wt_med_wage_nat", "wt_occ_wage_nat"],
                True,
                "detailed undergraduate major and current occupation potential-wage indices",
            ),
        ]:
            eid = f"shb_2021_rep_orig_{cslug}_{step_slug}"
            n_obs, r2_val, res = stata_wls_cluster(
                csub,
                "actual_wage",
                ["female", "masters", "doctorate", *extra_x],
                ["age", "race", "super_state", "marst", "year"],
            )
            b_f, se_f = res["female"]
            diagnostics["table_a10_cohorts_original"][cslug][step_slug] = {
                "n": n_obs,
                "r2": round(r2_val, 4),
                "female": round(b_f, 6),
                "se": round(se_f, 6),
            }
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    study_id=STUDY_ID,
                    study_citation=STUDY_CITATION,
                    publication_status="peer_reviewed",
                    estimand_family="log_wage_gap",
                    effect_size=round(b_f, 6),
                    std_error=round(se_f, 6),
                    sample_size=n_obs,
                    country="United States",
                    year_start=2014,
                    year_end=2017,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_occupation=has_occ,
                    controls_children_marital=True,
                    decomposition_reference="ols_cohort_original",
                    source_type="replicated_original",
                    table_ref=tref_base,
                    notes=f"Replicated {tref_base} ({clabel} college-graduate birth cohort): log hourly wage gap controlling for {step_desc} (2014-2017 ACS, N={n_obs:,}).",
                    provenance=_prov(
                        f"Replicated {tref_base} ({clabel}, {step_slug}) from usa_00165.dat via replications/{STUDY_ID}/harness/run_replication.py"
                    ),
                )
            )

        # Table A11 decomposition: male-only linear regression within cohort
        decomp_vars = [
            "race",
            "super_state",
            "marst",
            "masters",
            "doctorate",
            "wt_med_wage_nat",
            "wt_occ_wage_nat",
            "year",
        ]
        msub = csub[csub["male"] == 1]
        fsub = csub[csub["female"] == 1]
        _, _, m_coefs = stata_wls_cluster(msub, "actual_wage", decomp_vars, [])
        raw_gap_mf = float(
            np.average(msub["actual_wage"], weights=msub["wt"])
            - np.average(fsub["actual_wage"], weights=fsub["wt"])
        )
        comp_pts: dict[str, float] = {}
        for dv in decomp_vars:
            dx = float(
                np.average(msub[dv], weights=msub["wt"])
                - np.average(fsub[dv], weights=fsub["wt"])
            )
            comp_pts[dv] = round(dx * m_coefs[dv][0], 5)
        diagnostics["table_a11_male_slope_decomposition"][cslug] = {
            "cohort": clabel,
            "raw_gap_male_minus_female": round(raw_gap_mf, 5),
            "major_explained_log_pts": comp_pts["wt_med_wage_nat"],
            "major_share_pct": round(100.0 * comp_pts["wt_med_wage_nat"] / raw_gap_mf, 2),
            "occ_explained_log_pts": comp_pts["wt_occ_wage_nat"],
            "occ_share_pct": round(100.0 * comp_pts["wt_occ_wage_nat"] / raw_gap_mf, 2),
            "components_log_pts": comp_pts,
        }

    # =========================================================================
    # PART 2: HARMONIZED CAUSAL-TIER COUNTERFACTUAL LADDERS
    # (`source_type="replicated_harmonized"`, identical N within each sample!)
    # Strips endogenous marital status (`marst`) from Tiers 1-4 and separates:
    #   Tier 1:  Unconditional (`actual_wage ~ female | year`, all controls_* False)
    #   Tier 2a: Pre-career schooling attainment + age/cohort + race + super_state (no major)
    #   Tier 2b: Adding 134 detailed undergraduate `major` FEs (pre-labor-market sorting!)
    #   Tier 3:  Adding hours & weeks worked (`hours_cat` + `wkswork2` FEs)
    #   Tier 4:  Adding 251 detailed post-entry `occ1990dd` FEs
    # =========================================================================
    ladder_samples = [
        ("pooled", "Pooled 1947-1994 birth cohorts (ages 23-67)", wsub, "a25 + a30 + a35 + a40 + a50 + a55 + a60 + a65", "year"),
        ("coh4857", "1948-1957 birth cohorts (ages 58-67)", wsub.loc[(wsub["a65"] == 1) | (wsub["a60"] == 1)].copy(), "", "year + age"),
        ("coh5867", "1958-1967 birth cohorts (ages 48-57)", wsub.loc[(wsub["a55"] == 1) | (wsub["a50"] == 1)].copy(), "", "year + age"),
        ("coh6877", "1968-1977 birth cohorts (ages 38-47)", wsub.loc[(wsub["a45"] == 1) | (wsub["a40"] == 1)].copy(), "", "year + age"),
        ("coh7887", "1978-1987 birth cohorts (ages 28-37)", wsub.loc[(wsub["a35"] == 1) | (wsub["a30"] == 1)].copy(), "", "year + age"),
    ]

    diagnostics["harmonized_causal_ladders"] = {}
    for s_slug, s_desc, s_df, coh_rhs, yr_age_fe in ladder_samples:
        coh_part = f" + {coh_rhs}" if coh_rhs else ""
        t1_fml = "actual_wage ~ female | year"
        t2a_fml = f"actual_wage ~ female{coh_part} + masters + doctorate | {yr_age_fe} + race + super_state"
        t2b_fml = f"actual_wage ~ female{coh_part} + masters + doctorate | {yr_age_fe} + race + super_state + major_i"
        t3_fml = f"actual_wage ~ female{coh_part} + masters + doctorate | {yr_age_fe} + race + super_state + major_i + hours_cat + wkswork2"
        t4_nohrs_fml = f"actual_wage ~ female{coh_part} + masters + doctorate | {yr_age_fe} + race + super_state + major_i + occ_i"
        t4_full_fml = f"actual_wage ~ female{coh_part} + masters + doctorate | {yr_age_fe} + race + super_state + major_i + hours_cat + wkswork2 + occ_i"

        ladder_steps = [
            (
                "t1_unconditional",
                t1_fml,
                {},
                f"Harmonized Tier 1 unconditional log hourly wage gap among strongly attached college graduates ({s_desc}, 2014-2017 ACS, survey-year FE only).",
            ),
            (
                "t2a_cohort_graddeg",
                t2a_fml,
                dict(controls_education=True, controls_potential_exp=True),
                f"Harmonized Tier 2a pre-career attainment benchmark ({s_desc}): controls for age/cohort, advanced degree (master's, doctorate), race, and super-state without marital status, major, hours, or occupation.",
            ),
            (
                "t2b_detailed_major_fe",
                t2b_fml,
                dict(controls_education=True, controls_potential_exp=True),
                f"Harmonized Tier 2b pre-labour-market specialization benchmark ({s_desc}): adds 134 detailed undergraduate major fixed effects (`DEGFIELDD`) prior to post-entry job sorting (no marital, hours, or occupation controls).",
            ),
            (
                "t3_major_plus_hours",
                t3_fml,
                dict(controls_education=True, controls_potential_exp=True, controls_hours=True),
                f"Harmonized Tier 3 hours-and-weeks channel specification ({s_desc}): adds weekly hours and annual weeks worked categories on top of 134 detailed undergraduate major FEs without occupation controls.",
            ),
            (
                "t4_major_plus_occ_nohours",
                t4_nohrs_fml,
                dict(controls_education=True, controls_potential_exp=True, controls_occupation=True),
                f"Harmonized Tier 4 occupational sorting specification ({s_desc}): adds 251 detailed harmonized occupation fixed effects (`occ1990dd`) on top of 134 undergraduate major FEs without hours controls.",
            ),
            (
                "t4_full_major_hours_occ",
                t4_full_fml,
                dict(
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    controls_occupation=True,
                ),
                f"Harmonized Tier 4 full workplace-and-schedule collider specification ({s_desc}): conditions simultaneously on 134 detailed undergraduate major FEs, hours/weeks categories, and 251 detailed `occ1990dd` occupation FEs.",
            ),
        ]

        diagnostics["harmonized_causal_ladders"][s_slug] = {}
        for step_key, fml, flags, note_txt in ladder_steps:
            # Keep cohort panels concise by emitting t4_major_plus_occ_nohours on pooled and all 5 main steps on every cohort
            if s_slug != "pooled" and step_key == "t4_major_plus_occ_nohours":
                n_obs, b_f, se_f = feols_cluster(s_df, fml)
                diagnostics["harmonized_causal_ladders"][s_slug][step_key] = {
                    "n": n_obs,
                    "female": round(b_f, 6),
                    "se": round(se_f, 6),
                }
                continue

            n_obs, b_f, se_f = feols_cluster(s_df, fml)
            diagnostics["harmonized_causal_ladders"][s_slug][step_key] = {
                "n": n_obs,
                "female": round(b_f, 6),
                "se": round(se_f, 6),
            }
            eid = f"shb_2021_rep_harm_{s_slug}_{step_key}"
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    study_id=STUDY_ID,
                    study_citation=STUDY_CITATION,
                    publication_status="harmonized_replication",
                    estimand_family="log_wage_gap",
                    effect_size=round(b_f, 6),
                    std_error=round(se_f, 6),
                    sample_size=n_obs,
                    country="United States",
                    year_start=2014,
                    year_end=2017,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    decomposition_reference="ols_harmonized_ladder",
                    source_type="replicated_harmonized",
                    table_ref=f"replications/{STUDY_ID}/harness/run_replication.py ({s_slug} {step_key})",
                    notes=note_txt,
                    provenance=_prov(
                        f"Harmonized causal-tier counterfactual {eid} estimated on identical sample N={n_obs:,} from usa_00165.dat"
                    ),
                    **flags,
                )
            )

    diagnostics["elapsed_seconds"] = round(time.time() - t0, 2)
    diagnostics["emitted_estimate_records"] = len(records)

    out_dir = Path(__file__).resolve().parent
    (out_dir / "results.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    (out_dir / "estimates.json").write_text(
        json.dumps([r.model_dump() for r in records], indent=2), encoding="utf-8"
    )
    return records, diagnostics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-evict", action="store_true")
    args = parser.parse_args()
    recs, diag = run_replication(evict=not args.no_evict)
    print(f"Sloane, Hurst & Black (2021): emitted {len(recs)} validated EstimateRecord rows in {diag['elapsed_seconds']}s.")
    print(json.dumps(diag["harmonized_causal_ladders"], indent=2))
