"""Tang & Wang (2026, CJE) Gender-Specific Export Shocks Replication Harness.

Replicates the primary gender wage gap, female labour force participation, and
intra-household expenditure-share regressions in Python (`pyreadstat` + `pyfixest`)
from the processed Borealis replication datasets:
- `income.dta` (`income.do` / Appendix Table A9): Prefecture-year Mincer-adjusted
  female-minus-male log annual income gaps (`relatinc`, controlling for education
  and actual work experience quadratic in CUHS 1990, 1995, 2000) and first-difference
  effects of female-intensive vs male-intensive Bartik export shocks (`d.export_female_c`,
  `d.export_male_c`).
- `FLFP.dta` (`reg_FLFP.do` / Table 6): First-difference prefecture regressions of
  female labour force participation (`d.loc_lfp_rate_female_16`, 1990-2000 Censuses)
  on gender-specific export and import shocks.
- `CUHS_region.dta` (`reg_exp_share.do` / Table 3): First-difference regressions of
  female-favoured (`d.fem_fav_new_exp`) and male-favoured (`d.male_fav_exp`) household
  expenditure shares on gender-specific export shocks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf
import pyreadstat

ROOT = Path(__file__).resolve().parents[3]
EXT_DIR = ROOT / "replications" / "tang_wang_2026_cje" / "upstream" / "extracted"
OUT_PATH = Path(__file__).resolve().parent / "results.json"


def make_panel_diffs(df: pd.DataFrame, id_col: str, t_col: str, cols: list[str]) -> pd.DataFrame:
    """Compute Stata `xtset id t; d.var` consecutive time differences (`t - lag_t == 1`)."""
    out = df.sort_values([id_col, t_col]).copy()
    dt = out.groupby(id_col)[t_col].diff()
    for c in cols:
        diff_vals = out.groupby(id_col)[c].diff()
        out[f"d_{c}"] = np.where(dt == 1, diff_vals, np.nan)
    return out


def extract_terms(fit: Any, terms: list[str]) -> dict[str, Any]:
    res: dict[str, Any] = {"n": int(fit._N)}
    for t in terms:
        res[t] = {"coef": float(fit.coef()[t]), "se": float(fit.se()[t])}
    return res


def main() -> None:
    results: dict[str, Any] = {}

    # 1. Urban China Mincer-adjusted log gender earnings gap levels & Table A9 (`income.dta`)
    inc, _ = pyreadstat.read_dta(str(EXT_DIR / "income.dta"))
    inc["year_int"] = inc["year"].astype(int)
    inc["pseudoyear_int"] = inc["pseudoyear"].astype(int)
    inc["census_90_str"] = inc["census_90"].astype(int).astype(str)
    inc["prov_str"] = inc["province"].astype(int).astype(str)
    inc["proyear_str"] = inc["proyear"].astype(int).astype(str)
    inc["year_str"] = inc["year_int"].astype(str)

    mincer_levels = []
    for yr in [1990, 1995, 2000]:
        sub = (
            inc[(inc["year_int"] == yr) & (inc["once_group"] != 1)]
            .dropna(subset=["relatinc", "weight"])
            .copy()
        )
        fit_w = pf.feols("relatinc ~ 1", data=sub, weights="weight", vcov="hetero")
        fit_u = pf.feols("relatinc ~ 1", data=sub, vcov="hetero")
        mincer_levels.append(
            {
                "year": yr,
                "n_prefectures": int(len(sub)),
                "weighted_coef": float(fit_w.coef()["Intercept"]),
                "weighted_se": float(fit_w.se()["Intercept"]),
                "unweighted_coef": float(fit_u.coef()["Intercept"]),
                "unweighted_se": float(fit_u.se()["Intercept"]),
            }
        )
    results["urban_mincer_log_gap_by_year"] = mincer_levels

    inc_d = make_panel_diffs(
        inc[inc["once_group"] != 1],
        "census_90",
        "pseudoyear_int",
        ["relatinc", "export_female_c", "export_male_c", "lgdp_per_capital", "age_fam", "lpop"],
    )
    inc_d1 = inc_d.dropna(
        subset=["d_relatinc", "d_export_female_c", "d_export_male_c", "weight"]
    ).copy()
    inc_d2 = inc_d.dropna(
        subset=[
            "d_relatinc",
            "d_export_female_c",
            "d_export_male_c",
            "d_lgdp_per_capital",
            "d_age_fam",
            "d_lpop",
            "weight",
        ]
    ).copy()

    f_a9_1 = pf.feols(
        "d_relatinc ~ d_export_female_c + d_export_male_c | year_str + prov_str",
        data=inc_d1,
        weights="weight",
        vcov={"CRV1": "census_90_str"},
    )
    f_a9_2 = pf.feols(
        "d_relatinc ~ d_export_female_c + d_export_male_c + d_lgdp_per_capital + d_age_fam + d_lpop | year_str + prov_str",
        data=inc_d2,
        weights="weight",
        vcov={"CRV1": "census_90_str"},
    )
    f_a9_3 = pf.feols(
        "d_relatinc ~ d_export_female_c + d_export_male_c + d_lgdp_per_capital + d_age_fam + d_lpop | proyear_str",
        data=inc_d2,
        weights="weight",
        vcov={"CRV1": "census_90_str"},
    )
    results["table_A9_relative_income"] = {
        "col1_prov_year_fe": extract_terms(f_a9_1, ["d_export_female_c", "d_export_male_c"]),
        "col2_controls_prov_year_fe": extract_terms(
            f_a9_2, ["d_export_female_c", "d_export_male_c"]
        ),
        "col3_controls_prov_x_year_fe": extract_terms(
            f_a9_3, ["d_export_female_c", "d_export_male_c"]
        ),
    }

    # 2. Table 6 Female Labour Force Participation (`FLFP.dta`, 1990-2000 Census difference)
    flfp, _ = pyreadstat.read_dta(str(EXT_DIR / "FLFP.dta"))
    flfp["pseudoyear_int"] = flfp["pseudoyear"].astype(int)
    flfp["census_90_str"] = flfp["census_90"].astype(int).astype(str)
    flfp["prov_str"] = flfp["province"].astype(int).astype(str)

    flfp_d = make_panel_diffs(
        flfp,
        "census_90",
        "pseudoyear_int",
        [
            "loc_lfp_rate_female_16",
            "export_female_c",
            "export_male_c",
            "import_female_c",
            "import_male_c",
            "lgdp_per_capital",
            "average_age",
            "l_localpop",
            "share_fem",
        ],
    )
    flfp_sub = flfp_d.dropna(
        subset=[
            "d_loc_lfp_rate_female_16",
            "d_export_female_c",
            "d_export_male_c",
            "d_lgdp_per_capital",
            "d_average_age",
            "d_l_localpop",
            "d_share_fem",
            "weight",
        ]
    ).copy()

    f_t6_1 = pf.feols(
        "d_loc_lfp_rate_female_16 ~ d_export_female_c + d_export_male_c + d_lgdp_per_capital + d_average_age + d_l_localpop + d_share_fem | prov_str",
        data=flfp_sub,
        weights="weight",
        vcov={"CRV1": "census_90_str"},
    )
    f_t6_2 = pf.feols(
        "d_loc_lfp_rate_female_16 ~ d_export_female_c + d_export_male_c + d_lgdp_per_capital + d_average_age + d_l_localpop + d_share_fem + RMI_c + RFI_c | prov_str",
        data=flfp_sub.dropna(subset=["RMI_c", "RFI_c"]),
        weights="weight",
        vcov={"CRV1": "census_90_str"},
    )
    f_t6_3 = pf.feols(
        "d_loc_lfp_rate_female_16 ~ d_export_female_c + d_export_male_c + d_import_female_c + d_import_male_c + d_lgdp_per_capital + d_average_age + d_l_localpop + d_share_fem | prov_str",
        data=flfp_sub.dropna(subset=["d_import_female_c", "d_import_male_c"]),
        weights="weight",
        vcov={"CRV1": "census_90_str"},
    )
    results["table_6_female_lfp"] = {
        "col1_baseline": extract_terms(f_t6_1, ["d_export_female_c", "d_export_male_c"]),
        "col2_soe_reform_controls": extract_terms(f_t6_2, ["d_export_female_c", "d_export_male_c"]),
        "col3_import_shock_controls": extract_terms(
            f_t6_3, ["d_export_female_c", "d_export_male_c"]
        ),
    }

    # 3. Table 3 Intra-household Female vs Male Expenditure Shares (`CUHS_region.dta`)
    reg, _ = pyreadstat.read_dta(str(EXT_DIR / "CUHS_region.dta"))
    reg["pseudoyear_int"] = reg["pseudoyear"].astype(int)
    reg["census_90_str"] = reg["census_90"].astype(int).astype(str)
    reg["prov_str"] = reg["province"].astype(int).astype(str)
    reg["year_str"] = reg["year"].astype(int).astype(str)
    reg["proyear_str"] = reg["proyear"].astype(int).astype(str)

    reg_d = make_panel_diffs(
        reg[reg["once_group"] != 1],
        "census_90",
        "pseudoyear_int",
        [
            "fem_fav_new_exp",
            "male_fav_exp",
            "export_female_c",
            "export_male_c",
            "lgdp_per_capital",
            "age_fam",
            "lpop",
        ],
    )
    reg_sub = reg_d.dropna(
        subset=[
            "d_fem_fav_new_exp",
            "d_male_fav_exp",
            "d_export_female_c",
            "d_export_male_c",
            "d_lgdp_per_capital",
            "d_age_fam",
            "d_lpop",
            "weight",
        ]
    ).copy()

    f_t3_fem = pf.feols(
        "d_fem_fav_new_exp ~ d_export_female_c + d_export_male_c + d_lgdp_per_capital + d_age_fam + d_lpop | proyear_str",
        data=reg_sub,
        weights="weight",
        vcov={"CRV1": "census_90_str"},
    )
    f_t3_male = pf.feols(
        "d_male_fav_exp ~ d_export_female_c + d_export_male_c + d_lgdp_per_capital + d_age_fam + d_lpop | proyear_str",
        data=reg_sub,
        weights="weight",
        vcov={"CRV1": "census_90_str"},
    )
    results["table_3_expenditure_shares"] = {
        "col3_female_favoured_exp_share": extract_terms(
            f_t3_fem, ["d_export_female_c", "d_export_male_c"]
        ),
        "col6_male_favoured_exp_share": extract_terms(
            f_t3_male, ["d_export_female_c", "d_export_male_c"]
        ),
    }

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote Tang & Wang (2026) replication results to {OUT_PATH}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
