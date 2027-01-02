# SPDX-License-Identifier: MIT
"""Phase B Shard w4d: Cross-National Harmonized Methodological Benchmark Suite.

Resolves three central methodological and identification questions across public microdata staged in
`data/raw/` (`cps_morg` 1980-2023, `statscan_lfs_pumf` 1997-2017, and `uk_gpg_reporting_service` 2017/18-2024/25):

1. Borjas (1980) Hours Division-Bias & Pay-Concept Sensitivity (U.S. CPS MORG 1980-2023):
   - Compares direct reported hourly wages `ln(earnhre / 100)` against imputed `ln(earnwke / uhourse)`
     on the exact same hourly-paid individuals (`paidhre == 1`) across all 4 causal conditioning tiers,
     alongside inverse-probability-weighted (`1 / P(paidhre=1 | female, age, educ, race)`) direct hourly
     wages representing the full wage-and-salary workforce without hours division bias.
2. Endogenous Sample-Cutoff & Full-Time Restriction Sensitivity (U.S. CPS MORG & Canadian StatCan LFS):
   - Evaluates `All wage-and-salary 18-64`, `Prime-age 25-54 all hours`, `Prime-age 25-54 Full-Time (35+ / 30+ hrs)`,
     `Early-career 25-29`, and `Mid/late-career 40-54` across `log hourly wage` vs `log weekly earnings`,
     outlier rules (`Untrimmed positive`, `1%-99% wave-winsorized`, `Lemieux real PCE bounds`), and
     strictly nested causal conditioning `Tier 1` through `Tier 4`.
3. Within-Employer Panel Fixed Effects, 6-Tier Statutory Size Gradients, & Vertical Pay-Quartile Rank Sorting
   in the UK Mandatory Employer GPG Panel (`2017/18`-`2024/25`, plus 9-wave `2025/26` cross-check):
   - Decomposes aggregate pay-gap narrowing into within-employer compression (`EmployerId` FE) vs firm entry/exit,
     maps size gradients across `<250` voluntary through `20,000+` filers, and runs horse-race regressions of
     firm mean/median gaps on `FemaleShareMean` vs vertical rank skew `(TopQuartile - LowerQuartile) / 100`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyfixest as pf
import pyreadstat
from w2a_us_cps_ladder import PCE_2012_INDEX, _harmonize_education, _harmonize_race_wbho

from gpg.paths import CATALOG_DIR, DATA_DIR, REPO_ROOT
from gpg.schema import EstimateRecord
from gpg.storage import study_workspace

OUT_JSON = DATA_DIR / "processed" / "phase_b_cutoff_and_division_bias.json"
OUT_SHARD = CATALOG_DIR / "estimate_shards" / "w4d_harmonized_benchmarks.jsonl"

CPS_DIVBIAS_WAVES = [1980, 1990, 2000, 2010, 2015, 2019, 2023]
CPS_CUTOFF_WAVES = [1980, 1990, 2000, 2010, 2019, 2023]

UK_WAVES_8 = [
    ("2017_2018", 2017),
    ("2018_2019", 2018),
    ("2019_2020", 2019),
    ("2020_2021", 2020),
    ("2021_2022", 2021),
    ("2022_2023", 2022),
    ("2023_2024", 2023),
    ("2024_2025", 2024),
]
UK_WAVES_9 = [*UK_WAVES_8, ("2025_2026", 2025)]


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: list[float]) -> list[float]:
    """Compute survey-weighted quantiles via linear interpolation of the empirical CDF."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order]
    cdf = np.cumsum(w_s) / np.sum(w_s)
    return [float(np.interp(p, cdf, v_s)) for p in probs]


def feols_term(
    formula: str,
    data: pd.DataFrame,
    term: str = "female",
    *,
    weights: str | None = None,
    vcov: Any = "hetero",
) -> tuple[float, float, int]:
    """Run pyfixest.feols and extract (coef, se, n_obs) for `term`."""
    kwargs: dict[str, Any] = {"data": data, "vcov": vcov}
    if weights is not None:
        kwargs["weights"] = weights
    fit = pf.feols(formula, **kwargs)
    return float(fit.coef()[term]), float(fit.se()[term]), int(fit._N)


# ==============================================================================
# 1. U.S. CPS MORG LOADER, BORJAS DIVISION BIAS, & SAMPLE-CUTOFF GRID
# ==============================================================================


def load_cps_wave_full(dta_path: Path, year: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load civilian wage-and-salary workers aged 18-64 with positive earnings and complete covariates."""
    _, meta = pyreadstat.read_dta(str(dta_path), metadataonly=True)
    avail = set(meta.column_names)
    candidates = [
        "age",
        "sex",
        "earnwt",
        "gradeat",
        "gradecp",
        "grade92",
        "race",
        "ethnic",
        "classer",
        "classer2",
        "class94",
        "class94p",
        "uhourse",
        "hourslw",
        "earnwke",
        "earnhre",
        "paidhre",
        "paidhr",
        "stfips",
        "state",
        "occ18",
        "occ2012",
        "occ00",
        "occ80",
        "occ70",
        "ind17",
        "ind02",
        "ind80",
        "ind70",
        "unionmme",
        "unioncov",
    ]
    usecols = [c for c in candidates if c in avail]
    df, _ = pyreadstat.read_dta(str(dta_path), usecols=usecols)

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

    uhourse_raw = pd.to_numeric(df["uhourse"], errors="coerce")
    hourslw_raw = (
        pd.to_numeric(df["hourslw"], errors="coerce")
        if "hourslw" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    uhourse_strict = uhourse_raw.where((uhourse_raw >= 1) & (uhourse_raw <= 98), np.nan)
    whourse = uhourse_strict.fillna(hourslw_raw.where((hourslw_raw >= 1) & (hourslw_raw <= 98), np.nan))

    earnwke = pd.to_numeric(df["earnwke"], errors="coerce")
    tc_thresh = 999.0 if year <= 1988 else (1923.0 if year <= 1997 else 2884.0)
    earnwke_tc = pd.Series(
        np.where(earnwke >= tc_thresh, earnwke * 1.4, earnwke),
        index=df.index,
        dtype=float,
    )

    earnhre_raw = pd.to_numeric(df["earnhre"], errors="coerce")
    paidhr_col = "paidhre" if "paidhre" in df.columns else ("paidhr" if "paidhr" in df.columns else None)
    paid_hourly = (
        (pd.to_numeric(df[paidhr_col], errors="coerce") == 1)
        if paidhr_col
        else pd.Series(False, index=df.index)
    )

    # Verify cents scaling dynamically before dividing by 100.0
    pos_eh = earnhre_raw.loc[paid_hourly & (earnhre_raw > 0)]
    med_earnhre_raw = float(pos_eh.median())
    if not (200.0 <= med_earnhre_raw <= 5000.0):
        raise ValueError(f"Unexpected earnhre median {med_earnhre_raw} in CPS {year}; check cents scaling!")
    direct_hr = earnhre_raw / 100.0

    imputed_hr_strict = earnwke_tc / uhourse_strict
    imputed_hr_all = earnwke_tc / whourse
    hybrid_hr = pd.Series(
        np.where(paid_hourly & (earnhre_raw > 0), direct_hr, imputed_hr_all),
        index=df.index,
        dtype=float,
    )

    ratio_1979 = PCE_2012_INDEX[year] / PCE_2012_INDEX[1979]
    min_wage = 1.0 * ratio_1979
    max_wage = 100.0 * ratio_1979

    educ_years, educ_cat = _harmonize_education(df, year)
    pot_exp = (age - educ_years - 6.0).clip(lower=0.0)
    pot_exp_sq = (pot_exp**2) / 100.0
    wbho = _harmonize_race_wbho(df, year)

    state_col = "stfips" if "stfips" in df.columns else "state"
    state_id = pd.to_numeric(df[state_col], errors="coerce")

    occ_col = next(oc for oc in ("occ18", "occ2012", "occ00", "occ80", "occ70") if oc in df.columns)
    ind_col = next(ic for ic in ("ind17", "ind02", "ind80", "ind70") if ic in df.columns)
    occ_id = pd.to_numeric(df[occ_col], errors="coerce")
    ind_id = pd.to_numeric(df[ind_col], errors="coerce")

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

    # Base untrimmed positive-wage sample aged 18-64
    keep = (
        age.between(18, 64)
        & sex.isin([1, 2])
        & is_ws
        & not_military
        & (earnwt > 0)
        & (whourse >= 1)
        & (earnwke_tc > 0)
        & (hybrid_hr > 0)
        & educ_years.notna()
        & educ_cat.notna()
        & state_id.notna()
        & occ_id.notna()
        & ind_id.notna()
        & union_valid
    )

    out = pd.DataFrame(
        {
            "year": year,
            "age": age.loc[keep].astype(int).to_numpy(),
            "female": (sex.loc[keep] == 2).astype(int).to_numpy(),
            "earnwt": earnwt.loc[keep].to_numpy(dtype=float),
            "paid_hourly": paid_hourly.loc[keep].astype(int).to_numpy(),
            "direct_hr": direct_hr.loc[keep].to_numpy(dtype=float),
            "imputed_hr_strict": imputed_hr_strict.loc[keep].to_numpy(dtype=float),
            "imputed_hr_no_tc_strict": (earnwke.loc[keep] / uhourse_strict.loc[keep]).to_numpy(dtype=float),
            "imputed_hr_all": imputed_hr_all.loc[keep].to_numpy(dtype=float),
            "hybrid_hr": hybrid_hr.loc[keep].to_numpy(dtype=float),
            "earnwke_tc": earnwke_tc.loc[keep].to_numpy(dtype=float),
            "uhourse_strict": uhourse_strict.loc[keep].to_numpy(dtype=float),
            "whourse": whourse.loc[keep].to_numpy(dtype=float),
            "fulltime": (whourse.loc[keep] >= 35).astype(float).to_numpy(),
            "ln_hours": np.log(whourse.loc[keep].to_numpy(dtype=float)),
            "in_pce_bounds": ((hybrid_hr.loc[keep] >= min_wage) & (hybrid_hr.loc[keep] <= max_wage)).to_numpy(),
            "min_wage_pce": min_wage,
            "max_wage_pce": max_wage,
            "educ_years": educ_years.loc[keep].to_numpy(dtype=float),
            "educ_cat": educ_cat.loc[keep].astype(int).to_numpy(),
            "pot_exp": pot_exp.loc[keep].to_numpy(dtype=float),
            "pot_exp_sq": pot_exp_sq.loc[keep].to_numpy(dtype=float),
            "wbho": wbho.loc[keep].astype(int).to_numpy(),
            "public_sector": public_sector.loc[keep].to_numpy(dtype=float),
            "union_cov": union_cov.loc[keep].to_numpy(dtype=float),
            "has_union": int(has_union_var),
            "state_id": state_id.loc[keep].astype(int).to_numpy(),
            "occ_id": occ_id.loc[keep].astype(int).to_numpy(),
            "ind_id": ind_id.loc[keep].astype(int).to_numpy(),
        }
    )

    unit_diag = {
        "year": year,
        "paidhr_col": paidhr_col,
        "raw_earnhre_median_cents": round(med_earnhre_raw, 2),
        "direct_hr_median_usd": round(med_earnhre_raw / 100.0, 2),
        "pce_min_bound_usd": round(min_wage, 3),
        "pce_max_bound_usd": round(max_wage, 2),
        "n_untrimmed_18_64": int(len(out)),
        "n_pce_trimmed_18_64": int(out["in_pce_bounds"].sum()),
    }
    return out, unit_diag


def run_cps_four_tiers(
    df: pd.DataFrame,
    outcome_col: str,
    weight_col: str = "earnwt",
    hours_col: str = "ln_hours",
    ft_col: str = "fulltime",
) -> dict[str, dict[str, float | int]]:
    """Estimate strictly nested Causal Tiers 1, 2, 3, and 4 on an identical CPS sample."""
    has_union = bool(df["has_union"].iloc[0] == 1)
    has_ft_var = df[ft_col].nunique() > 1
    hrs_terms = f"+ {ft_col} + {hours_col}" if has_ft_var else f"+ {hours_col}"
    union_term = " + union_cov" if has_union else ""

    formulas = {
        "tier1": f"{outcome_col} ~ female",
        "tier2": f"{outcome_col} ~ female + educ_years + C(educ_cat) + pot_exp + pot_exp_sq + C(wbho) | state_id",
        "tier3": (
            f"{outcome_col} ~ female + educ_years + C(educ_cat) + pot_exp + pot_exp_sq + C(wbho) "
            f"{hrs_terms} | state_id"
        ),
        "tier4": (
            f"{outcome_col} ~ female + educ_years + C(educ_cat) + pot_exp + pot_exp_sq + C(wbho) "
            f"{hrs_terms} + public_sector{union_term} | state_id + occ_id + ind_id"
        ),
    }

    res: dict[str, dict[str, float | int]] = {}
    for tkey, fml in formulas.items():
        b, se, n = feols_term(fml, df, "female", weights=weight_col, vcov="hetero")
        res[tkey] = {"coef": round(b, 6), "se": round(se, 6), "n": n}
    return res


def make_cps_tier_flags(tier_key: str, has_union: bool) -> dict[str, Any]:
    """Return exact boolean control flags for Causal Tiers 1-4 on U.S. CPS MORG."""
    if tier_key == "tier1":
        return dict(
            controls_education=False,
            controls_potential_exp=False,
            controls_hours=False,
            controls_occupation=False,
            controls_industry=False,
            controls_union=False,
            decomposition_reference=None,
        )
    if tier_key == "tier2":
        return dict(
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=False,
            controls_occupation=False,
            controls_industry=False,
            controls_union=False,
            decomposition_reference="ols_pooled",
        )
    if tier_key == "tier3":
        return dict(
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=False,
            controls_industry=False,
            controls_union=False,
            decomposition_reference="ols_pooled",
        )
    if tier_key == "tier4":
        return dict(
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_occupation=True,
            controls_industry=True,
            controls_union=has_union,
            decomposition_reference="ols_pooled",
        )
    raise ValueError(tier_key)


def run_us_cps_benchmarks() -> tuple[list[EstimateRecord], dict[str, Any]]:
    """Execute U.S. CPS MORG Borjas division-bias and sample-cutoff grids."""
    cps_dir = DATA_DIR / "raw" / "cps_morg"
    manifest_posix = (cps_dir / "manifest.json").resolve().as_posix()

    records: list[EstimateRecord] = []
    unit_checks: list[dict[str, Any]] = []
    divbias_grid: list[dict[str, Any]] = []
    cutoff_grid: list[dict[str, Any]] = []
    outlier_grid: list[dict[str, Any]] = []
    ft_filter_diagnostics: list[dict[str, Any]] = []

    all_waves = sorted(set(CPS_DIVBIAS_WAVES) | set(CPS_CUTOFF_WAVES))

    for year in all_waves:
        dta_path = cps_dir / f"morg{year}.dta"
        df_all, udiag = load_cps_wave_full(dta_path, year)
        unit_checks.append(udiag)
        has_union = bool(df_all["has_union"].iloc[0] == 1)

        min_w = float(df_all["min_wage_pce"].iloc[0])
        max_w = float(df_all["max_wage_pce"].iloc[0])
        df_pce = df_all[df_all["in_pce_bounds"]].copy()

        # ------------------------------------------------------------------
        # 1A. Borjas (1980) Hours Division-Bias & IPW Hourly-Wage Benchmark
        # ------------------------------------------------------------------
        if year in CPS_DIVBIAS_WAVES:
            # Identify hourly-paid workers with BOTH valid direct earnhre and imputed earnwke/uhourse in PCE bounds
            valid_both_mask = (
                (df_pce["paid_hourly"] == 1)
                & df_pce["direct_hr"].between(min_w, max_w)
                & df_pce["imputed_hr_strict"].between(min_w, max_w)
                & df_pce["uhourse_strict"].between(1.0, 98.0)
            )
            df_pce["in_hrly_panel"] = valid_both_mask.astype(float)
            df_pce["age_bin5"] = pd.cut(
                df_pce["age"], bins=[17, 24, 34, 44, 54, 64], labels=False
            ).astype(int)

            # Nonparametric cell propensity P(in_hrly_panel=1 | female, age_bin5, educ_cat, wbho)
            df_pce["wt_hrly_num"] = df_pce["earnwt"] * df_pce["in_hrly_panel"]
            cell_keys = ["female", "age_bin5", "educ_cat", "wbho"]
            cell_agg = (
                df_pce.groupby(cell_keys, as_index=False)
                .agg(
                    w_num=("wt_hrly_num", "sum"),
                    w_den=("earnwt", "sum"),
                    n_cell=("in_hrly_panel", "count"),
                )
            )
            cell_agg["p_cell"] = cell_agg["w_num"] / cell_agg["w_den"]

            marg_agg = (
                df_pce.groupby(["female", "educ_cat"], as_index=False)
                .agg(m_num=("wt_hrly_num", "sum"), m_den=("earnwt", "sum"))
            )
            marg_agg["p_marg"] = marg_agg["m_num"] / marg_agg["m_den"]

            cell_agg = cell_agg.merge(marg_agg[["female", "educ_cat", "p_marg"]], on=["female", "educ_cat"])
            cell_agg["p_hat"] = np.where(
                cell_agg["n_cell"] >= 30, cell_agg["p_cell"], cell_agg["p_marg"]
            ).clip(0.05, 0.99)

            hrly = df_pce[valid_both_mask].merge(
                cell_agg[[*cell_keys, "p_hat"]], on=cell_keys, how="left"
            )
            hrly["ipw_wt"] = hrly["earnwt"] / hrly["p_hat"]
            hrly["ln_direct"] = np.log(hrly["direct_hr"])
            hrly["ln_imputed"] = np.log(hrly["imputed_hr_strict"])
            hrly["ln_imputed_no_tc"] = np.log(hrly["imputed_hr_no_tc_strict"])
            hrly["ln_wedge_imp_minus_dir"] = hrly["ln_imputed"] - hrly["ln_direct"]
            hrly["ln_uhourse_strict"] = np.log(hrly["uhourse_strict"])
            hrly["ft_strict"] = (hrly["uhourse_strict"] >= 35.0).astype(float)

            # Verify IPW covariate balance against full 18-64 wage-and-salary workforce
            full_fem_share = float(np.average(df_pce["female"], weights=df_pce["earnwt"]))
            hrly_fem_share = float(np.average(hrly["female"], weights=hrly["earnwt"]))
            ipw_fem_share = float(np.average(hrly["female"], weights=hrly["ipw_wt"]))
            full_ba_share = float(np.average(df_pce["educ_cat"] >= 4, weights=df_pce["earnwt"]))
            hrly_ba_share = float(np.average(hrly["educ_cat"] >= 4, weights=hrly["earnwt"]))
            ipw_ba_share = float(np.average(hrly["educ_cat"] >= 4, weights=hrly["ipw_wt"]))

            t_direct = run_cps_four_tiers(
                hrly, "ln_direct", "earnwt", hours_col="ln_uhourse_strict", ft_col="ft_strict"
            )
            t_imputed = run_cps_four_tiers(
                hrly, "ln_imputed", "earnwt", hours_col="ln_uhourse_strict", ft_col="ft_strict"
            )
            t_wedge = run_cps_four_tiers(
                hrly, "ln_wedge_imp_minus_dir", "earnwt", hours_col="ln_uhourse_strict", ft_col="ft_strict"
            )
            t_ipw = run_cps_four_tiers(
                hrly, "ln_direct", "ipw_wt", hours_col="ln_uhourse_strict", ft_col="ft_strict"
            )

            # Also compute full-workforce hybrid vs pure-imputed on all 18-64 workers for benchmark comparison
            df_pce_imp = df_pce[df_pce["imputed_hr_all"].between(min_w, max_w)].copy()
            df_pce_imp["ln_hybrid_all"] = np.log(df_pce_imp["hybrid_hr"])
            df_pce_imp["ln_imputed_all"] = np.log(df_pce_imp["imputed_hr_all"])
            t_full_hybrid = run_cps_four_tiers(df_pce_imp, "ln_hybrid_all", "earnwt")
            t_full_imputed = run_cps_four_tiers(df_pce_imp, "ln_imputed_all", "earnwt")

            divbias_entry = {
                "year": year,
                "n_all_ws_18_64": int(len(df_pce)),
                "n_hourly_paid_exact_same": int(len(hrly)),
                "hourly_paid_weighted_share": round(
                    float(np.average(df_pce["in_hrly_panel"], weights=df_pce["earnwt"])), 4
                ),
                "balance_check": {
                    "female_share_full_ws": round(full_fem_share, 4),
                    "female_share_hourly_unadj": round(hrly_fem_share, 4),
                    "female_share_hourly_ipw": round(ipw_fem_share, 4),
                    "ba_plus_share_full_ws": round(full_ba_share, 4),
                    "ba_plus_share_hourly_unadj": round(hrly_ba_share, 4),
                    "ba_plus_share_hourly_ipw": round(ipw_ba_share, 4),
                },
                "hourly_workers_direct_earnhre": t_direct,
                "hourly_workers_imputed_earnwke_div_uhourse": t_imputed,
                "paired_borjas_wedge_imputed_minus_direct": t_wedge,
                "ipw_reweighted_direct_earnhre_full_workforce": t_ipw,
                "full_workforce_hybrid_hrwage": t_full_hybrid,
                "full_workforce_pure_imputed_earnwke_div_whourse": t_full_imputed,
            }
            divbias_grid.append(divbias_entry)
            print(
                f"[CPS {year} DivBias] N_hrly={len(hrly):,} | Direct T1={t_direct['tier1']['coef']:.4f} vs Imp T1={t_imputed['tier1']['coef']:.4f} "
                f"(wedge={t_wedge['tier1']['coef']:+.4f}) | Direct T3={t_direct['tier3']['coef']:.4f} vs Imp T3={t_imputed['tier3']['coef']:.4f} "
                f"(wedge={t_wedge['tier3']['coef']:+.4f}) | IPW T2={t_ipw['tier2']['coef']:.4f} vs FullHyb T2={t_full_hybrid['tier2']['coef']:.4f}"
            )

            # Emit EstimateRecord rows on benchmark waves 1980, 2000, 2015, and 2023
            # Full 4 tiers on 1980 & 2023 (24 rows), plus Tier 2 & Tier 3 on 2000 & 2015 (12 rows) = 36 rows
            tiers_to_emit = (
                ["tier1", "tier2", "tier3", "tier4"]
                if year in (1980, 2023)
                else (["tier2", "tier3"] if year in (2000, 2015) else [])
            )
            for tkey in tiers_to_emit:
                tnum = tkey[-1]
                flags = make_cps_tier_flags(tkey, has_union)
                for est_slug, pay_c, res_dict, est_desc in [
                    (
                        "hrly_direct",
                        "hourly_log_wage",
                        t_direct[tkey],
                        f"Direct reported log hourly wage ln(earnhre/100) on hourly-paid workers (paidhre==1, CPS MORG {year}, Causal Tier {tnum})",
                    ),
                    (
                        "hrly_imputed",
                        "hourly_log_wage",
                        t_imputed[tkey],
                        (
                            f"Imputed log hourly wage ln(earnwke/uhourse) on the exact same hourly-paid workers "
                            f"(CPS MORG {year}, Causal Tier {tnum}; paired Borjas wedge vs direct earnhre = "
                            f"{t_wedge[tkey]['coef']:+.4f}, SE {t_wedge[tkey]['se']:.4f})"
                        ),
                    ),
                    (
                        "hrly_ipw_fullwf",
                        "hourly_log_wage",
                        t_ipw[tkey],
                        (
                            f"IPW-reweighted direct log hourly wage ln(earnhre/100) weighted by earnwt / P(paidhre=1 | female, age, educ, race) "
                            f"to represent full 18-64 wage-and-salary workforce without hours division bias (CPS MORG {year}, Causal Tier {tnum})"
                        ),
                    ),
                ]:
                    eid = f"w4d_cps_{year}_{est_slug}_{tkey}"
                    records.append(
                        EstimateRecord(
                            estimate_id=eid,
                            study_id="phase_b_benchmark_cps_morg",
                            study_citation=f"Harmonized NBER CPS MORG {year} Borjas (1980) division-bias benchmark suite",
                            publication_status="harmonized_replication",
                            estimand_family="log_wage_gap",
                            effect_size=float(res_dict["coef"]),
                            std_error=float(res_dict["se"]),
                            sample_size=int(res_dict["n"]),
                            country="United States",
                            year_start=year,
                            year_end=year,
                            pay_concept=pay_c,
                            female_minus_male_sign=True,
                            source_type="replicated_harmonized",
                            table_ref="scripts/w4d_harmonized_benchmarks.py (Module 1A: Borjas Division Bias)",
                            notes=est_desc,
                            provenance={
                                "paper_id": "phase_b_benchmark_cps_morg",
                                "file_path": manifest_posix,
                                "source_type": "public_microdata_benchmark",
                                "target_text": f"Computed {eid} on data/raw/cps_morg/morg{year}.dta via scripts/w4d_harmonized_benchmarks.py",
                            },
                            **flags,
                        )
                    )

        # ------------------------------------------------------------------
        # 1B. Endogenous Sample-Cutoff x Pay-Concept x Outlier-Rule Grid
        # ------------------------------------------------------------------
        if year in CPS_CUTOFF_WAVES:
            df_pce["ln_hrwage"] = np.log(df_pce["hybrid_hr"])
            df_pce["ln_wkearn"] = np.log(df_pce["earnwke_tc"])

            p2554 = df_pce[df_pce["age"].between(25, 54)]
            f2554 = p2554[p2554["female"] == 1]
            m2554 = p2554[p2554["female"] == 0]
            ft_excl_f = float(np.average(f2554["whourse"] < 35.0, weights=f2554["earnwt"]))
            ft_excl_m = float(np.average(m2554["whourse"] < 35.0, weights=m2554["earnwt"]))
            ft_filter_diagnostics.append(
                {
                    "year": year,
                    "n_prime_25_54_all": int(len(p2554)),
                    "n_prime_25_54_ft35": int((p2554["whourse"] >= 35.0).sum()),
                    "female_share_excluded_by_ft35": round(ft_excl_f, 4),
                    "male_share_excluded_by_ft35": round(ft_excl_m, 4),
                    "differential_female_exclusion_pp": round((ft_excl_f - ft_excl_m) * 100.0, 2),
                }
            )

            sample_specs = [
                ("all_18_64", df_pce, "All wage-and-salary workers aged 18-64 (all hours)"),
                ("prime_25_54_all", p2554, "Prime-age 25-54 wage-and-salary workers (all hours)"),
                (
                    "prime_25_54_ft35",
                    p2554[p2554["whourse"] >= 35.0].copy(),
                    "Prime-age 25-54 Full-Time only (usual hours >= 35)",
                ),
                (
                    "early_25_29_all",
                    df_pce[df_pce["age"].between(25, 29)].copy(),
                    "Early-career 25-29 wage-and-salary workers (all hours)",
                ),
                (
                    "midlate_40_54_all",
                    df_pce[df_pce["age"].between(40, 54)].copy(),
                    "Mid/late-career 40-54 wage-and-salary workers (all hours)",
                ),
            ]

            for s_slug, s_df, s_label in sample_specs:
                for p_col, p_concept, p_short in [
                    ("ln_hrwage", "hourly_log_wage", "hourly"),
                    ("ln_wkearn", "weekly_log_earnings", "weekly"),
                ]:
                    t_res = run_cps_four_tiers(s_df, p_col, "earnwt")
                    cutoff_grid.append(
                        {
                            "year": year,
                            "sample": s_slug,
                            "sample_label": s_label,
                            "pay_concept": p_concept,
                            "outlier_rule": "lemieux_pce",
                            "tiers": t_res,
                        }
                    )

                    # Emit curated non-redundant EstimateRecord benchmarks on 1980 and 2023
                    emit_tiers: list[str] = []
                    if year in (1980, 2023):
                        if p_short == "hourly" and s_slug in (
                            "all_18_64",
                            "prime_25_54_all",
                            "prime_25_54_ft35",
                        ):
                            emit_tiers = ["tier1", "tier2", "tier4"] if year == 1980 else ["tier1", "tier2", "tier3", "tier4"]
                        elif p_short == "weekly" and s_slug in ("prime_25_54_all", "prime_25_54_ft35"):
                            emit_tiers = ["tier1", "tier4"] if year == 1980 else ["tier1", "tier3", "tier4"]
                        elif p_short == "hourly" and s_slug in ("early_25_29_all", "midlate_40_54_all"):
                            emit_tiers = ["tier2", "tier4"]

                    for tkey in emit_tiers:
                        tnum = tkey[-1]
                        flags = make_cps_tier_flags(tkey, has_union)
                        eid = f"w4d_cps_{year}_{s_slug}_{p_short}_{tkey}"
                        extra_note = ""
                        if s_slug == "prime_25_54_ft35":
                            extra_note = (
                                f" Endogenous FT>=35 filter excludes {ft_excl_f*100:.1f}% of employed prime-age women "
                                f"vs {ft_excl_m*100:.1f}% of men."
                            )
                        records.append(
                            EstimateRecord(
                                estimate_id=eid,
                                study_id="phase_b_benchmark_cps_morg",
                                study_citation=f"Harmonized NBER CPS MORG {year} sample-cutoff and pay-concept grid",
                                publication_status="harmonized_replication",
                                estimand_family="log_wage_gap",
                                effect_size=float(t_res[tkey]["coef"]),
                                std_error=float(t_res[tkey]["se"]),
                                sample_size=int(t_res[tkey]["n"]),
                                country="United States",
                                year_start=year,
                                year_end=year,
                                pay_concept=p_concept,
                                female_minus_male_sign=True,
                                source_type="replicated_harmonized",
                                table_ref="scripts/w4d_harmonized_benchmarks.py (Module 1B: Cutoff & Pay Grid)",
                                notes=f"{s_label}, {p_concept}, Lemieux PCE real bounds, Causal Tier {tnum} (CPS MORG {year}).{extra_note}",
                                provenance={
                                    "paper_id": "phase_b_benchmark_cps_morg",
                                    "file_path": manifest_posix,
                                    "source_type": "public_microdata_benchmark",
                                    "target_text": f"Computed {eid} on data/raw/cps_morg/morg{year}.dta via scripts/w4d_harmonized_benchmarks.py",
                                },
                                **flags,
                            )
                        )

            # Outlier cutoff sensitivity on Prime-Age 25-54 all hours (Untrimmed vs 1%-99% Winsorized vs Lemieux PCE)
            u2554 = df_all[df_all["age"].between(25, 54)].copy()
            u2554["ln_hr_untrim"] = np.log(u2554["hybrid_hr"])
            q01, q99 = weighted_quantiles(
                u2554["hybrid_hr"].to_numpy(), u2554["earnwt"].to_numpy(), [0.01, 0.99]
            )
            u2554["ln_hr_win199"] = np.log(u2554["hybrid_hr"].clip(lower=q01, upper=q99))

            t_untrim = run_cps_four_tiers(u2554, "ln_hr_untrim", "earnwt")
            t_win199 = run_cps_four_tiers(u2554, "ln_hr_win199", "earnwt")
            t_pce_ref = next(
                x["tiers"]
                for x in cutoff_grid
                if x["year"] == year and x["sample"] == "prime_25_54_all" and x["pay_concept"] == "hourly_log_wage"
            )
            outlier_grid.append(
                {
                    "year": year,
                    "sample": "prime_25_54_all",
                    "winsor_bounds_usd": [round(q01, 3), round(q99, 2)],
                    "pce_bounds_usd": [round(min_w, 3), round(max_w, 2)],
                    "untrimmed_positive": t_untrim,
                    "winsorized_1_99": t_win199,
                    "lemieux_pce_trimmed": t_pce_ref,
                }
            )

            if year == 2023:
                for o_slug, o_res, o_desc in [
                    ("untrimmed", t_untrim, "Untrimmed positive hourly wages"),
                    ("winsor199", t_win199, f"1%-99% wave-winsorized hourly wages ([${q01:.2f}, ${q99:.2f}])"),
                ]:
                    for tkey in ("tier1", "tier4"):
                        flags = make_cps_tier_flags(tkey, has_union)
                        eid = f"w4d_cps_2023_prime_25_54_all_hourly_{o_slug}_{tkey}"
                        records.append(
                            EstimateRecord(
                                estimate_id=eid,
                                study_id="phase_b_benchmark_cps_morg",
                                study_citation="Harmonized NBER CPS MORG 2023 outlier-cutoff sensitivity grid",
                                publication_status="harmonized_replication",
                                estimand_family="log_wage_gap",
                                effect_size=float(o_res[tkey]["coef"]),
                                std_error=float(o_res[tkey]["se"]),
                                sample_size=int(o_res[tkey]["n"]),
                                country="United States",
                                year_start=2023,
                                year_end=2023,
                                pay_concept="hourly_log_wage",
                                female_minus_male_sign=True,
                                source_type="replicated_harmonized",
                                table_ref="scripts/w4d_harmonized_benchmarks.py (Module 1B: Outlier Sensitivity)",
                                notes=f"Prime-age 25-54 all hours, {o_desc}, Causal Tier {tkey[-1]} (CPS MORG 2023).",
                                provenance={
                                    "paper_id": "phase_b_benchmark_cps_morg",
                                    "file_path": manifest_posix,
                                    "source_type": "public_microdata_benchmark",
                                    "target_text": f"Computed {eid} on data/raw/cps_morg/morg2023.dta via scripts/w4d_harmonized_benchmarks.py",
                                },
                                **flags,
                            )
                        )

    cps_summary = {
        "earnhre_unit_verification": unit_checks,
        "borjas_division_bias_grid": divbias_grid,
        "endogenous_ft35_exclusion_by_gender": ft_filter_diagnostics,
        "sample_cutoff_and_pay_concept_grid": cutoff_grid,
        "outlier_cutoff_sensitivity_prime_25_54": outlier_grid,
    }
    return records, cps_summary


# ==============================================================================
# 2. CANADIAN STATCAN LFS HARMONIZED COUNTERFACTUAL & CUTOFF GRID
# ==============================================================================


def audit_canadian_historical_hours_cutoffs() -> tuple[list[EstimateRecord], list[dict[str, Any]]]:
    """Scan temp76_17.dta (35.67M rows) for 1997, 2005, 2015, 2017 prime-age 25-54 hours & FT-filter rates."""
    lfs_dir = DATA_DIR / "raw" / "statscan_lfs_pumf"
    fpath = lfs_dir / "temp76_17.dta"
    manifest_posix = (lfs_dir / "manifest.json").resolve().as_posix()
    target_years = {1997, 2005, 2015, 2017}

    chunks_kept: dict[int, list[pd.DataFrame]] = {y: [] for y in target_years}
    reader = pyreadstat.read_file_in_chunks(
        pyreadstat.read_dta,
        str(fpath),
        chunksize=5_000_000,
        usecols=["year", "prov", "age_12", "sex", "ilfs", "utothrs", "sample_weight"],
    )
    for chunk, _ in reader:
        sub = chunk[
            chunk["year"].isin(target_years)
            & chunk["age_12"].between(3, 8)
            & (chunk["ilfs"] == 1)
        ].copy()
        if sub.empty:
            continue
        yr_arr = sub["year"].astype(int).to_numpy()
        hrs = pd.to_numeric(sub["utothrs"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        hrs = np.where((yr_arr < 1997) | (hrs > 99.0), np.floor(hrs) / 10.0, hrs)
        sub["hrs"] = hrs
        sub = sub[(sub["hrs"] > 0.0) & (sub["hrs"] < 99.0) & (sub["sample_weight"] > 0)].copy()
        for y in target_years:
            sy = sub[sub["year"] == y]
            if not sy.empty:
                chunks_kept[y].append(
                    sy[["prov", "age_12", "sex", "hrs", "sample_weight"]].copy()
                )

    recs: list[EstimateRecord] = []
    hist_rows: list[dict[str, Any]] = []
    for y in sorted(target_years):
        dfy = pd.concat(chunks_kept[y], ignore_index=True)
        dfy["female"] = (dfy["sex"] == 2).astype(float)
        dfy["ln_hrs"] = np.log(dfy["hrs"])
        dfy["w"] = dfy["sample_weight"].astype(float)

        fem = dfy[dfy["female"] == 1.0]
        mal = dfy[dfy["female"] == 0.0]
        excl30_f = float(np.average(fem["hrs"] < 30.0, weights=fem["w"]))
        excl30_m = float(np.average(mal["hrs"] < 30.0, weights=mal["w"]))
        excl35_f = float(np.average(fem["hrs"] < 35.0, weights=fem["w"]))
        excl35_m = float(np.average(mal["hrs"] < 35.0, weights=mal["w"]))

        b_all, se_all, n_all = feols_term("ln_hrs ~ female", dfy, "female", weights="w", vcov="hetero")
        b_ft30, se_ft30, n_ft30 = feols_term(
            "ln_hrs ~ female", dfy[dfy["hrs"] >= 30.0], "female", weights="w", vcov="hetero"
        )
        b_ft35, se_ft35, n_ft35 = feols_term(
            "ln_hrs ~ female", dfy[dfy["hrs"] >= 35.0], "female", weights="w", vcov="hetero"
        )

        hist_rows.append(
            {
                "year": y,
                "n_employed_25_54": n_all,
                "female_share_excluded_ft30": round(excl30_f, 4),
                "male_share_excluded_ft30": round(excl30_m, 4),
                "female_share_excluded_ft35": round(excl35_f, 4),
                "male_share_excluded_ft35": round(excl35_m, 4),
                "log_hours_gap_all": round(b_all, 6),
                "log_hours_gap_all_se": round(se_all, 6),
                "log_hours_gap_ft30": round(b_ft30, 6),
                "log_hours_gap_ft30_se": round(se_ft30, 6),
                "n_ft30": n_ft30,
                "log_hours_gap_ft35": round(b_ft35, 6),
                "log_hours_gap_ft35_se": round(se_ft35, 6),
                "n_ft35": n_ft35,
            }
        )
        print(
            f"[StatCan LFS temp76_17 {y}] N_25_54={n_all:,} | FT30 excl F={excl30_f*100:.1f}% vs M={excl30_m*100:.1f}% "
            f"| FT35 excl F={excl35_f*100:.1f}% vs M={excl35_m*100:.1f}% | ln_hrs gap={b_all:.4f}"
        )

        eid = f"w4d_lfs_{y}_p2554_all_log_hours_tier1"
        recs.append(
            EstimateRecord(
                estimate_id=eid,
                study_id="phase_b_benchmark_statcan_lfs",
                study_citation=f"Harmonized Statistics Canada LFS {y} historical hours and FT-cutoff benchmark (Fortin 2019 extract)",
                publication_status="harmonized_replication",
                estimand_family="log_hours_gap",
                effect_size=round(b_all, 6),
                std_error=round(se_all, 6),
                sample_size=n_all,
                country="Canada",
                year_start=y,
                year_end=y,
                pay_concept="weekly_log_hours",
                female_minus_male_sign=True,
                source_type="replicated_harmonized",
                table_ref="scripts/w4d_harmonized_benchmarks.py (Module 2A: Historical LFS Hours & Cutoffs)",
                notes=(
                    f"Prime-age 25-54 employed workers female-minus-male log usual weekly hours gap in {y} Canadian LFS "
                    f"(temp76_17.dta; wage column not bundled pre-2015). Restricting to FT>=30h drops {excl30_f*100:.1f}% of women "
                    f"vs {excl30_m*100:.1f}% of men; FT>=35h drops {excl35_f*100:.1f}% of women vs {excl35_m*100:.1f}% of men."
                ),
                provenance={
                    "paper_id": "phase_b_benchmark_statcan_lfs",
                    "file_path": manifest_posix,
                    "source_type": "public_microdata_benchmark",
                    "target_text": f"Computed {eid} on data/raw/statscan_lfs_pumf/temp76_17.dta via scripts/w4d_harmonized_benchmarks.py",
                },
            )
        )

    return recs, hist_rows


def _clean_lfs_wage_df(df: pd.DataFrame, year: int, mw_df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Harmonize a single annual StatCan LFS PUMF wage DataFrame (2015, 2016, or 2017)."""
    out = df.copy()
    out["year"] = year
    if year == 2017:
        employed = out["lfsstat17"].isin([1, 2])
        out["educ_cat"] = pd.to_numeric(out["educ90"], errors="coerce").fillna(-1).astype(int)
        out["occ_cat"] = pd.to_numeric(out["noc_40"], errors="coerce").fillna(-1).astype(int)
        out["ind_cat"] = pd.to_numeric(out["naics_21"], errors="coerce").fillna(-1).astype(int)
        has_occ = True
    elif year == 2016:
        employed = out["lfsstat"].isin([1, 2])
        out["educ_cat"] = pd.to_numeric(out["educ90"], errors="coerce").fillna(-1).astype(int)
        out["occ_cat"] = 0
        out["ind_cat"] = pd.to_numeric(out["naics_18"], errors="coerce").fillna(-1).astype(int)
        has_occ = False
    elif year == 2015:
        employed = out["lfsstat"].isin([1, 2])
        out["educ_cat"] = pd.to_numeric(out["educ"], errors="coerce").fillna(-1).astype(int)
        out["occ_cat"] = pd.to_numeric(out["soc91_47"], errors="coerce").fillna(-1).astype(int)
        out["ind_cat"] = pd.to_numeric(out["naics_43"], errors="coerce").fillna(-1).astype(int)
        has_occ = True
    else:
        raise ValueError(year)

    wage_raw = pd.to_numeric(out["wage"], errors="coerce")
    med_w = float(wage_raw.dropna().median())
    out["nom_wage"] = wage_raw / 100.0 if med_w > 200.0 else wage_raw

    out["month"] = pd.to_numeric(out["month"], errors="coerce").fillna(-1).astype(int)
    out["prov"] = pd.to_numeric(out["prov"], errors="coerce").fillna(-1).astype(int)
    out["age_12"] = pd.to_numeric(out["age_12"], errors="coerce")
    out["fweight"] = pd.to_numeric(out["fweight"], errors="coerce")
    out["cowmain"] = pd.to_numeric(out["cowmain"], errors="coerce")
    tenure_raw = pd.to_numeric(out["tenure"], errors="coerce")
    med_ten = float(tenure_raw.dropna().median())
    out["tenure_yrs"] = tenure_raw / 12.0 if med_ten > 20.0 else tenure_raw

    sub = out[
        employed
        & out["age_12"].between(1, 10)
        & out["nom_wage"].notna()
        & (out["nom_wage"] > 0)
        & out["fweight"].notna()
        & (out["fweight"] > 0)
        & out["cowmain"].isin([1, 2])
        & out["tenure_yrs"].notna()
    ].copy()

    sub = sub.merge(mw_df, on=["year", "month", "prov"], how="left")
    sub = sub[sub["mw"].notna() & sub["cpi"].notna()].copy()
    sub = sub[sub["nom_wage"] >= (sub["mw"].astype(float) / 2.0)].copy()

    cpi_2010 = (sub["cpi"].astype(float) / 116.5) * 100.0
    sub["realwage"] = (sub["nom_wage"].astype(float) / cpi_2010) * 100.0

    uhrs_raw = pd.to_numeric(sub["uhrsmain"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    sub["uhrs"] = np.where(uhrs_raw > 99.0, np.floor(uhrs_raw) / 10.0, uhrs_raw)
    ahrs_raw = pd.to_numeric(sub["ahrsmain"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    sub["ahrs"] = np.where(ahrs_raw > 99.0, np.floor(ahrs_raw) / 10.0, ahrs_raw)

    sub = sub[(sub["uhrs"] > 0.0) & (sub["uhrs"] <= 98.0)].copy()
    sub["lwage"] = np.log(sub["realwage"])
    sub["lweekly"] = np.log(sub["realwage"] * sub["uhrs"])
    sub["ln_uhrs"] = np.log(sub["uhrs"])
    sub["ft30"] = (sub["uhrs"] >= 30.0).astype(float)
    sub["ft35"] = (sub["uhrs"] >= 35.0).astype(float)
    sub["female"] = (pd.to_numeric(sub["sex"], errors="coerce") == 2).astype(float)
    sub["union_cov"] = (pd.to_numeric(sub["covered"], errors="coerce") == 1).astype(float)
    sub["public_sec"] = (sub["cowmain"] == 1).astype(float)
    sub["age_cat"] = sub["age_12"].astype(int)
    return sub, has_occ


def run_lfs_four_tiers(df: pd.DataFrame, outcome_col: str, has_occ: bool) -> dict[str, dict[str, float | int]]:
    """Estimate strictly nested Causal Tiers 1, 2, 3 (hours + tenure), and 4 (occ + NAICS + union/public)."""
    has_ft30 = df["ft30"].nunique() > 1
    hrs_ten_terms = "+ ft30 + ln_uhrs + tenure_yrs" if has_ft30 else "+ ln_uhrs + tenure_yrs"
    t4_fe = "educ_cat + age_cat + prov + occ_cat + ind_cat" if has_occ else "educ_cat + age_cat + prov + ind_cat"

    formulas = {
        "tier1": f"{outcome_col} ~ female",
        "tier2": f"{outcome_col} ~ female | educ_cat + age_cat + prov",
        "tier3": f"{outcome_col} ~ female {hrs_ten_terms} | educ_cat + age_cat + prov",
        "tier4": f"{outcome_col} ~ female {hrs_ten_terms} + union_cov + public_sec | {t4_fe}",
    }
    res: dict[str, dict[str, float | int]] = {}
    for tkey, fml in formulas.items():
        b, se, n = feols_term(fml, df, "female", weights="fweight", vcov="hetero")
        res[tkey] = {"coef": round(b, 6), "se": round(se, 6), "n": n}
    return res


def make_lfs_tier_flags(tier_key: str, has_occ: bool) -> dict[str, Any]:
    """Return exact boolean control flags for Causal Tiers 1-4 on Canadian LFS."""
    if tier_key == "tier1":
        return dict(
            controls_education=False,
            controls_potential_exp=False,
            controls_tenure=False,
            controls_hours=False,
            controls_occupation=False,
            controls_industry=False,
            controls_union=False,
            decomposition_reference=None,
        )
    if tier_key == "tier2":
        return dict(
            controls_education=True,
            controls_potential_exp=True,
            controls_tenure=False,
            controls_hours=False,
            controls_occupation=False,
            controls_industry=False,
            controls_union=False,
            decomposition_reference="ols_pooled",
        )
    if tier_key == "tier3":
        return dict(
            controls_education=True,
            controls_potential_exp=True,
            controls_tenure=True,
            controls_hours=True,
            controls_occupation=False,
            controls_industry=False,
            controls_union=False,
            decomposition_reference="ols_pooled",
        )
    if tier_key == "tier4":
        return dict(
            controls_education=True,
            controls_potential_exp=True,
            controls_tenure=True,
            controls_hours=True,
            controls_occupation=has_occ,
            controls_industry=True,
            controls_union=True,
            decomposition_reference="ols_pooled",
        )
    raise ValueError(tier_key)


def run_canadian_lfs_benchmarks() -> tuple[list[EstimateRecord], dict[str, Any]]:
    """Run historical hours/cutoff audit (1997-2017) and full 4-tier wage counterfactual grid (2015-2017)."""
    hist_recs, hist_rows = audit_canadian_historical_hours_cutoffs()
    records: list[EstimateRecord] = list(hist_recs)

    # Load provincial CPI & minimum wage lookup (43 KB) from fortin_2019_cje and auto-evict
    with study_workspace("fortin_2019_cje", evict_extracted=True, evict_archive_under_mb=500) as ext_fortin:
        mw_df, _ = pyreadstat.read_dta(str(ext_fortin / "minwage2017.dta"))
        mw_df["year"] = mw_df["year"].astype(int)
        mw_df["month"] = mw_df["month"].astype(int)
        mw_df["prov"] = mw_df["prov"].astype(int)

    # Load 2015 full-year LFS PUMF from card_lemieux_riddell_2020_cje and auto-evict immediately
    with study_workspace(
        "card_lemieux_riddell_2020_cje", evict_extracted=True, evict_archive_under_mb=500
    ) as ext_clr:
        raw_15, _ = pyreadstat.read_dta(str(ext_clr / "lfs15.dta"))

    lfs_raw_dir = DATA_DIR / "raw" / "statscan_lfs_pumf"
    raw_16, _ = pyreadstat.read_dta(str(lfs_raw_dir / "lfs16.dta"))
    raw_17, _ = pyreadstat.read_dta(str(lfs_raw_dir / "lfs17.dta"))

    lfs_manifest_posix = (lfs_raw_dir / "manifest.json").resolve().as_posix()
    clr_manifest_posix = (
        REPO_ROOT / "replications" / "card_lemieux_riddell_2020_cje" / "manifest.json"
    ).resolve().as_posix()

    wage_grid: list[dict[str, Any]] = []
    actual_vs_usual_hours_check: list[dict[str, Any]] = []

    for yr, raw_df, prov_path, src_file in [
        (2015, raw_15, clr_manifest_posix, "lfs15.dta"),
        (2016, raw_16, lfs_manifest_posix, "data/raw/statscan_lfs_pumf/lfs16.dta"),
        (2017, raw_17, lfs_manifest_posix, "data/raw/statscan_lfs_pumf/lfs17.dta"),
    ]:
        clean_df, has_occ = _clean_lfs_wage_df(raw_df, yr, mw_df)
        p2554 = clean_df[clean_df["age_12"].between(3, 8)].copy()

        # Actual reference-week hours vs usual hours imputed hourly wage check (at-work employees ahrs >= 1)
        atw = p2554[(p2554["ahrs"] >= 1.0) & (p2554["ahrs"] <= 98.0)].copy()
        atw["lwage_imputed_ahrs"] = np.log((atw["realwage"] * atw["uhrs"]) / atw["ahrs"])
        atw["ln_ahrs"] = np.log(atw["ahrs"])
        b_dir_atw, se_dir_atw, n_atw = feols_term("lwage ~ female", atw, "female", weights="fweight")
        b_imp_atw, se_imp_atw, _ = feols_term("lwage_imputed_ahrs ~ female", atw, "female", weights="fweight")
        b_dir_t3_ahrs, _, _ = feols_term(
            "lwage ~ female + ln_ahrs + tenure_yrs | educ_cat + age_cat + prov",
            atw,
            "female",
            weights="fweight",
        )
        b_imp_t3_ahrs, _, _ = feols_term(
            "lwage_imputed_ahrs ~ female + ln_ahrs + tenure_yrs | educ_cat + age_cat + prov",
            atw,
            "female",
            weights="fweight",
        )
        actual_vs_usual_hours_check.append(
            {
                "year": yr,
                "n_atwork_25_54": n_atw,
                "direct_lwage_tier1": round(b_dir_atw, 6),
                "actual_hrs_imputed_lwage_tier1": round(b_imp_atw, 6),
                "direct_lwage_tier3_with_ln_ahrs": round(b_dir_t3_ahrs, 6),
                "actual_hrs_imputed_lwage_tier3_with_ln_ahrs": round(b_imp_t3_ahrs, 6),
                "tier3_division_bias_wedge": round(b_imp_t3_ahrs - b_dir_t3_ahrs, 6),
            }
        )

        samples = [
            ("p2554_all", p2554, "All paid employees aged 25-54 (all hours)"),
            ("p2554_ft30", p2554[p2554["uhrs"] >= 30.0].copy(), "Prime-age 25-54 Full-Time 30+ usual hours (StatCan definition)"),
            ("p2554_ft35", p2554[p2554["uhrs"] >= 35.0].copy(), "Prime-age 25-54 Full-Time 35+ usual hours (U.S. BLS harmonized cutoff)"),
            ("all_15_64", clean_df, "All paid employees aged 15-64 (all hours)"),
        ]

        for s_slug, s_df, s_label in samples:
            for p_col, p_concept, p_short in [
                ("lwage", "hourly_log_wage", "hourly"),
                ("lweekly", "weekly_log_earnings", "weekly"),
            ]:
                if s_slug == "all_15_64" and p_short == "weekly":
                    continue
                t_res = run_lfs_four_tiers(s_df, p_col, has_occ)
                wage_grid.append(
                    {
                        "year": yr,
                        "has_occupation_fe": has_occ,
                        "sample": s_slug,
                        "sample_label": s_label,
                        "pay_concept": p_concept,
                        "tiers": t_res,
                    }
                )

                # Emit complete 4-tier counterfactual ladders on 2015 and 2017 (both have full NOC + NAICS!)
                if yr in (2015, 2017) and (
                    (p_short == "hourly" and s_slug in ("p2554_all", "p2554_ft30", "p2554_ft35"))
                    or (p_short == "weekly" and s_slug == "p2554_all")
                ):
                    for tkey in ("tier1", "tier2", "tier3", "tier4"):
                        tnum = tkey[-1]
                        flags = make_lfs_tier_flags(tkey, has_occ)
                        eid = f"w4d_lfs_{yr}_{s_slug}_{p_short}_{tkey}"
                        records.append(
                            EstimateRecord(
                                estimate_id=eid,
                                study_id="phase_b_benchmark_statcan_lfs",
                                study_citation=f"Harmonized Statistics Canada LFS {yr} causal-tier and cutoff grid",
                                publication_status="harmonized_replication",
                                estimand_family="log_wage_gap",
                                effect_size=float(t_res[tkey]["coef"]),
                                std_error=float(t_res[tkey]["se"]),
                                sample_size=int(t_res[tkey]["n"]),
                                country="Canada",
                                year_start=yr,
                                year_end=yr,
                                pay_concept=p_concept,
                                female_minus_male_sign=True,
                                source_type="replicated_harmonized",
                                table_ref="scripts/w4d_harmonized_benchmarks.py (Module 2B: Canadian LFS Grid)",
                                notes=(
                                    f"{s_label}, {p_concept} (2010 CAD, >=0.5x provincial min wage), "
                                    f"Causal Tier {tnum} (Canadian LFS {yr}; Tier 2=educ+age+prov without marital status, "
                                    f"Tier 3=+usual hours+job tenure, Tier 4=+NOC occupation+NAICS industry+union+public)."
                                ),
                                provenance={
                                    "paper_id": "phase_b_benchmark_statcan_lfs",
                                    "file_path": prov_path,
                                    "source_type": "public_microdata_benchmark",
                                    "target_text": f"Computed {eid} on {src_file} via scripts/w4d_harmonized_benchmarks.py",
                                },
                                **flags,
                            )
                        )

        p2554_hr = next(
            x["tiers"]
            for x in wage_grid
            if x["year"] == yr and x["sample"] == "p2554_all" and x["pay_concept"] == "hourly_log_wage"
        )
        print(
            f"[StatCan LFS {yr} 25-54 All Hourly] N={p2554_hr['tier1']['n']:,} | "
            f"T1={p2554_hr['tier1']['coef']:.4f} -> T2={p2554_hr['tier2']['coef']:.4f} -> "
            f"T3(hrs+ten)={p2554_hr['tier3']['coef']:.4f} -> T4(occ+ind+un)={p2554_hr['tier4']['coef']:.4f}"
        )

    lfs_summary = {
        "schema_audit_note": (
            "data/raw/statscan_lfs_pumf/ stages lfs16.dta (2016, 1.23M rows), lfs17.dta (2017, 1.24M rows, latest wave on disk), "
            "and temp76_17.dta (1976-2017, 35.67M rows with hours/LFP but no wage column); 2015 individual wage microdata (lfs15.dta, "
            "1.22M rows) is materialized on-demand from replications/card_lemieux_riddell_2020_cje and auto-evicted."
        ),
        "historical_1997_2017_hours_and_ft_exclusion": hist_rows,
        "wage_and_weekly_cutoff_grid_2015_2017": wage_grid,
        "actual_vs_usual_hours_division_bias_check": actual_vs_usual_hours_check,
    }
    return records, lfs_summary


# ==============================================================================
# 3. UK MANDATORY EMPLOYER PAY-GAP PANEL (2017/18 - 2024/25 + 2025/26 CHECK)
# ==============================================================================


def map_sic_section(sic_raw: Any) -> str:
    """Map first UK SIC 2007 numeric code to broad industry section."""
    if sic_raw is None or (isinstance(sic_raw, float) and np.isnan(sic_raw)):
        return "Missing"
    tokens = re.findall(r"\d+", str(sic_raw))
    if not tokens:
        return "Missing"
    first = tokens[0]
    if first == "1":
        return "Public_Admin"
    val = int(first)
    div = val // 1000 if val >= 1000 else val
    if 1 <= div <= 3:
        return "Agriculture"
    if 5 <= div <= 9:
        return "Mining_Quarrying"
    if 10 <= div <= 33:
        return "Manufacturing"
    if 35 <= div <= 39:
        return "Utilities_Water"
    if 41 <= div <= 43:
        return "Construction"
    if 45 <= div <= 47:
        return "Wholesale_Retail"
    if 49 <= div <= 53:
        return "Transport_Storage"
    if 55 <= div <= 56:
        return "Accommodation_Food"
    if 58 <= div <= 63:
        return "Info_Comm"
    if 64 <= div <= 66:
        return "Finance_Insurance"
    if 68 <= div <= 68:
        return "Real_Estate"
    if 69 <= div <= 75:
        return "Prof_Sci_Tech"
    if 77 <= div <= 82:
        return "Admin_Support"
    if div == 84:
        return "Public_Admin"
    if div == 85:
        return "Education"
    if 86 <= div <= 88:
        return "Health_Social"
    if 90 <= div <= 93:
        return "Arts_Recreation"
    return "Other_Services"


def load_uk_panel(waves: list[tuple[str, int]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and deduplicate annual UK GPG employer CSV filings via DuckDB."""
    uk_dir = DATA_DIR / "raw" / "uk_gpg_reporting_service"
    con = duckdb.connect()
    parts = []
    for slug, yr in waves:
        cpath = (uk_dir / f"uk_gpg_{slug}.csv").as_posix()
        parts.append(
            f"""
            SELECT
                '{slug}' AS wave_slug,
                {yr} AS wave_year,
                CAST(EmployerId AS VARCHAR) AS employer_id,
                CAST(CompanyNumber AS VARCHAR) AS company_number,
                CAST(EmployerSize AS VARCHAR) AS employer_size_raw,
                CAST(SicCodes AS VARCHAR) AS sic_codes,
                TRY_CAST(DiffMeanHourlyPercent AS DOUBLE) AS diff_mean_pct,
                TRY_CAST(DiffMedianHourlyPercent AS DOUBLE) AS diff_median_pct,
                TRY_CAST(FemaleLowerQuartile AS DOUBLE) AS fem_q1,
                TRY_CAST(FemaleLowerMiddleQuartile AS DOUBLE) AS fem_q2,
                TRY_CAST(FemaleUpperMiddleQuartile AS DOUBLE) AS fem_q3,
                TRY_CAST(FemaleTopQuartile AS DOUBLE) AS fem_q4,
                CAST(DateSubmitted AS VARCHAR) AS date_submitted
            FROM read_csv_auto('{cpath}', all_varchar=true)
            """
        )
    u_sql = " UNION ALL ".join(parts)
    dedup_sql = f"""
        WITH raw_u AS ({u_sql}),
        ranked AS (
            SELECT *,
                ROW_NUMBER() OVER (
                    PARTITION BY employer_id, wave_year
                    ORDER BY date_submitted DESC NULLS LAST
                ) AS rn
            FROM raw_u
            WHERE employer_id IS NOT NULL
        )
        SELECT * EXCLUDE (rn) FROM ranked WHERE rn = 1
    """
    df = con.execute(dedup_sql).df()
    n_raw = int(con.execute(f"SELECT COUNT(*) FROM ({u_sql})").fetchone()[0])

    # Trim impossible clerical data-entry outliers outside [-100%, +100%]
    n_trim_mean = int((df["diff_mean_pct"].abs() > 100.0).sum())
    n_trim_med = int((df["diff_median_pct"].abs() > 100.0).sum())
    df.loc[df["diff_mean_pct"].abs() > 100.0, "diff_mean_pct"] = np.nan
    df.loc[df["diff_median_pct"].abs() > 100.0, "diff_median_pct"] = np.nan

    # Convert male-minus-female % to female-minus-male proportion (-Diff/100)
    df["mean_gap"] = -df["diff_mean_pct"] / 100.0
    df["median_gap"] = -df["diff_median_pct"] / 100.0

    # Quartile shares and vertical pay-rank skew (TopQuartile - LowerQuartile)/100
    df["fem_share"] = (df["fem_q1"] + df["fem_q2"] + df["fem_q3"] + df["fem_q4"]) / 400.0
    df["rank_skew"] = (df["fem_q4"] - df["fem_q1"]) / 100.0

    size_map = {
        "Less than 250": "lt_250",
        "250 to 499": "250_499",
        "500 to 999": "500_999",
        "1,000 to 4,999": "1000_4999",
        "5,000 to 19,999": "5000_19999",
        "20,000 or more": "20000_plus",
        "Not Provided": "not_provided",
    }
    df["size_tier"] = df["employer_size_raw"].map(size_map).fillna("not_provided")
    df["sic_section"] = [map_sic_section(x) for x in df["sic_codes"]]

    meta = {
        "waves_included": [s for s, _ in waves],
        "n_raw_filings": n_raw,
        "n_dedup_filings": int(len(df)),
        "n_unique_employers": int(df["employer_id"].nunique()),
        "n_with_company_number": int(df["company_number"].notna().sum()),
        "trimmed_abs_gt_100_mean": n_trim_mean,
        "trimmed_abs_gt_100_median": n_trim_med,
    }
    return df, meta


def run_uk_gpg_benchmarks() -> tuple[list[EstimateRecord], dict[str, Any]]:
    """Run UK GPG 2017/18-2024/25 convergence decomposition, 6-tier size gradients, and rank-sorting models."""
    uk_manifest_posix = (DATA_DIR / "raw" / "uk_gpg_reporting_service" / "manifest.json").resolve().as_posix()
    df8, meta8 = load_uk_panel(UK_WAVES_8)
    df9, meta9 = load_uk_panel(UK_WAVES_9)

    records: list[EstimateRecord] = []

    # ------------------------------------------------------------------
    # 3A. Within-Employer FE Convergence vs Compositional Entry/Exit (2017/18 to 2024/25)
    # ------------------------------------------------------------------
    conv_summary: dict[str, Any] = {}
    emp_2017 = set(df8.loc[df8["wave_year"] == 2017, "employer_id"])
    emp_2024 = set(df8.loc[df8["wave_year"] == 2024, "employer_id"])
    emp_both_17_24 = emp_2017 & emp_2024
    non_covid_years = {2017, 2018, 2020, 2021, 2022, 2023, 2024}
    yr_counts = (
        df8[df8["wave_year"].isin(non_covid_years)]
        .groupby("employer_id")["wave_year"]
        .nunique()
    )
    emp_strict_bal7 = set(yr_counts[yr_counts == 7].index)

    for col, tag, pay_c in [
        ("mean_gap", "mean", "employer_mean_hourly_gpg_proportion"),
        ("median_gap", "median", "employer_median_hourly_gpg_proportion"),
    ]:
        sub = df8.dropna(subset=[col, "employer_id"]).copy()
        sub1724 = sub[sub["wave_year"].isin([2017, 2024])].copy()
        sub1724["post_2024"] = (sub1724["wave_year"] == 2024).astype(float)

        # (i) Pooled cross-sectional change 2017/18 -> 2024/25 (includes entry & exit)
        b_cs, se_cs, n_cs = feols_term(
            f"{col} ~ post_2024", sub1724, "post_2024", vcov={"CRV1": "employer_id"}
        )

        # (ii) Unbalanced 8-wave panel EmployerId FE change 2024/25 vs 2017/18
        fit_unbal = pf.feols(
            f"{col} ~ i(wave_year, ref=2017) | employer_id",
            data=sub,
            vcov={"CRV1": "employer_id"},
        )
        t24 = next(k for k in fit_unbal.coef().index if "2024" in str(k))
        b_unbal, se_unbal, n_unbal = (
            float(fit_unbal.coef()[t24]),
            float(fit_unbal.se()[t24]),
            int(fit_unbal._N),
        )

        # (iii) Balanced survivor panel (employers filing in both 2017/18 and 2024/25)
        bal1724 = sub1724[sub1724["employer_id"].isin(emp_both_17_24)].copy()
        b_bal, se_bal, n_bal = feols_term(
            f"{col} ~ post_2024 | employer_id",
            bal1724,
            "post_2024",
            vcov={"CRV1": "employer_id"},
        )

        # Strict 7-wave continuous panel check + entry/exit means
        bal7_1724 = sub1724[sub1724["employer_id"].isin(emp_strict_bal7)].copy()
        b_bal7, se_bal7, n_bal7 = feols_term(
            f"{col} ~ post_2024 | employer_id",
            bal7_1724,
            "post_2024",
            vcov={"CRV1": "employer_id"},
        )

        mean_17_all = float(sub1724.loc[sub1724["wave_year"] == 2017, col].mean())
        mean_24_all = float(sub1724.loc[sub1724["wave_year"] == 2024, col].mean())
        mean_17_exiters = float(
            sub1724.loc[(sub1724["wave_year"] == 2017) & (~sub1724["employer_id"].isin(emp_2024)), col].mean()
        )
        mean_24_entrants = float(
            sub1724.loc[(sub1724["wave_year"] == 2024) & (~sub1724["employer_id"].isin(emp_2017)), col].mean()
        )

        # Also check 9-wave 2025/26 FE change for continuity
        sub9 = df9.dropna(subset=[col, "employer_id"]).copy()
        fit9 = pf.feols(
            f"{col} ~ i(wave_year, ref=2017) | employer_id",
            data=sub9,
            vcov={"CRV1": "employer_id"},
        )
        t25 = next(k for k in fit9.coef().index if "2025" in str(k))
        b_unbal_2025 = float(fit9.coef()[t25])

        conv_summary[tag] = {
            "level_2017_18_all": round(mean_17_all, 6),
            "level_2024_25_all": round(mean_24_all, 6),
            "cs_change_2017_to_2024": {"coef": round(b_cs, 6), "se": round(se_cs, 6), "n": n_cs},
            "unbalanced_employer_fe_2017_to_2024": {
                "coef": round(b_unbal, 6),
                "se": round(se_unbal, 6),
                "n": n_unbal,
            },
            "balanced_17_24_employer_fe": {
                "coef": round(b_bal, 6),
                "se": round(se_bal, 6),
                "n": n_bal,
                "n_employers": int(len(emp_both_17_24)),
            },
            "strict_7wave_balanced_employer_fe": {
                "coef": round(b_bal7, 6),
                "se": round(se_bal7, 6),
                "n": n_bal7,
                "n_employers": int(len(emp_strict_bal7)),
            },
            "compositional_wedge_cs_minus_unbal_fe": round(b_cs - b_unbal, 6),
            "within_employer_share_of_cs_change": round(b_unbal / b_cs, 4) if abs(b_cs) > 1e-8 else None,
            "exiters_2017_18_mean": round(mean_17_exiters, 6),
            "entrants_2024_25_mean": round(mean_24_entrants, 6),
            "unbalanced_employer_fe_2017_to_2025_9wave_check": round(b_unbal_2025, 6),
        }
        print(
            f"[UK GPG 2017->2024 {tag}] CS={b_cs:+.4f} vs Unbal EmployerFE={b_unbal:+.4f} vs Bal17-24 FE={b_bal:+.4f} "
            f"(exiters17={mean_17_exiters:.4f}, entrants24={mean_24_entrants:.4f})"
        )

        for m_slug, m_b, m_se, m_n, firm_fe_flag, m_desc in [
            (
                "cs",
                b_cs,
                se_cs,
                n_cs,
                False,
                f"Pooled cross-sectional change in UK {tag} hourly GPG (-Diff/100) from 2017/18 to 2024/25 across all filers",
            ),
            (
                "unbal_fe",
                b_unbal,
                se_unbal,
                n_unbal,
                True,
                (
                    f"Within-employer (`EmployerId` FE) change in UK {tag} hourly GPG (-Diff/100) from 2017/18 to 2024/25 "
                    f"across 8-wave unbalanced panel (within-employer compression = {b_unbal:+.4f} vs cross-sectional {b_cs:+.4f})"
                ),
            ),
            (
                "bal_fe",
                b_bal,
                se_bal,
                n_bal,
                True,
                (
                    f"Balanced-panel within-employer (`EmployerId` FE) change in UK {tag} hourly GPG (-Diff/100) from 2017/18 to 2024/25 "
                    f"on {len(emp_both_17_24):,} continuing employers present in both waves"
                ),
            ),
        ]:
            eid = f"w4d_uk_conv_2017_2024_{m_slug}_{tag}"
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    study_id="phase_b_benchmark_uk_gpg_panel",
                    study_citation="UK Government Gender Pay Gap Reporting Service 8-wave employer panel (2017/18-2024/25)",
                    publication_status="harmonized_replication",
                    estimand_family="firm_level_gpg_convergence_change",
                    effect_size=round(m_b, 6),
                    std_error=round(m_se, 6),
                    sample_size=m_n,
                    country="United Kingdom",
                    year_start=2017,
                    year_end=2024,
                    pay_concept=pay_c,
                    female_minus_male_sign=True,
                    controls_firm_fe=firm_fe_flag,
                    source_type="replicated_harmonized",
                    table_ref="scripts/w4d_harmonized_benchmarks.py (Module 3A: Within-Employer Convergence)",
                    notes=m_desc,
                    provenance={
                        "paper_id": "phase_b_benchmark_uk_gpg_panel",
                        "file_path": uk_manifest_posix,
                        "source_type": "public_microdata_panel",
                        "target_text": f"Computed {eid} across uk_gpg_2017_2018.csv..uk_gpg_2024_2025.csv via scripts/w4d_harmonized_benchmarks.py",
                    },
                )
            )

    # ------------------------------------------------------------------
    # 3B. 6-Tier Statutory Employer Size-Cutoff Gradients (2017/18 - 2024/25)
    # ------------------------------------------------------------------
    size_tiers = [
        ("lt_250", "Less than 250 employees (voluntary below-cutoff filers)"),
        ("250_499", "250 to 499 employees (just above statutory 250 cutoff)"),
        ("500_999", "500 to 999 employees"),
        ("1000_4999", "1,000 to 4,999 employees"),
        ("5000_19999", "5,000 to 19,999 employees"),
        ("20000_plus", "20,000 or more employees"),
    ]
    size_grid: list[dict[str, Any]] = []
    df_known_sz = df8[df8["size_tier"] != "not_provided"].copy()

    # SIC + year adjusted size-tier differences relative to 250-499 threshold tier
    fit_sz_sic_mean = pf.feols(
        "mean_gap ~ i(size_tier, ref='250_499') | sic_section + wave_year",
        data=df_known_sz.dropna(subset=["mean_gap"]),
        vcov={"CRV1": "employer_id"},
    )
    fit_sz_sic_med = pf.feols(
        "median_gap ~ i(size_tier, ref='250_499') | sic_section + wave_year",
        data=df_known_sz.dropna(subset=["median_gap"]),
        vcov={"CRV1": "employer_id"},
    )

    for st_slug, st_label in size_tiers:
        sdf = df8[df8["size_tier"] == st_slug]
        bm, sem, nm = feols_term(
            "mean_gap ~ 1",
            sdf.dropna(subset=["mean_gap", "employer_id"]),
            "Intercept",
            vcov={"CRV1": "employer_id"},
        )
        bmd, semd, nmd = feols_term(
            "median_gap ~ 1",
            sdf.dropna(subset=["median_gap", "employer_id"]),
            "Intercept",
            vcov={"CRV1": "employer_id"},
        )

        # Within-employer 2017/18 -> 2024/25 FE convergence holding baseline 2017/18 size tier fixed
        emp_17_sz = set(df8.loc[(df8["wave_year"] == 2017) & (df8["size_tier"] == st_slug), "employer_id"])
        s1724 = (
            df8[df8["employer_id"].isin(emp_17_sz) & df8["wave_year"].isin([2017, 2024])]
            .dropna(subset=["mean_gap"])
            .copy()
        )
        s1724["post_2024"] = (s1724["wave_year"] == 2024).astype(float)
        b_chg_m, se_chg_m, n_chg_m = feols_term(
            "mean_gap ~ post_2024 | employer_id", s1724, "post_2024", vcov={"CRV1": "employer_id"}
        )

        diff_vs_250_mean = 0.0
        diff_vs_250_med = 0.0
        if st_slug != "250_499":
            km = next(k for k in fit_sz_sic_mean.coef().index if st_slug in str(k))
            kmd = next(k for k in fit_sz_sic_med.coef().index if st_slug in str(k))
            diff_vs_250_mean = float(fit_sz_sic_mean.coef()[km])
            diff_vs_250_med = float(fit_sz_sic_med.coef()[kmd])

        size_grid.append(
            {
                "size_tier": st_slug,
                "label": st_label,
                "n_filings_mean": nm,
                "mean_hourly_gap": round(bm, 6),
                "mean_hourly_se": round(sem, 6),
                "median_hourly_gap": round(bmd, 6),
                "median_hourly_se": round(semd, 6),
                "sic_year_adj_diff_vs_250_499_mean": round(diff_vs_250_mean, 6),
                "sic_year_adj_diff_vs_250_499_median": round(diff_vs_250_med, 6),
                "within_emp_fe_change_2017_2024_mean": round(b_chg_m, 6),
                "within_emp_fe_change_2017_2024_se": round(se_chg_m, 6),
                "n_17_24_pair_obs": n_chg_m,
                "fem_share_mean": round(float(sdf["fem_share"].mean()), 4),
                "rank_skew_mean": round(float(sdf["rank_skew"].mean()), 4),
            }
        )

        for tag, b_val, se_val, n_val, pay_c in [
            ("mean", bm, sem, nm, "employer_mean_hourly_gpg_proportion"),
            ("median", bmd, semd, nmd, "employer_median_hourly_gpg_proportion"),
        ]:
            eid = f"w4d_uk_size_{st_slug}_{tag}_2017_2024"
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    study_id="phase_b_benchmark_uk_gpg_panel",
                    study_citation="UK Government Gender Pay Gap Reporting Service 8-wave size-tier benchmark (2017/18-2024/25)",
                    publication_status="harmonized_replication",
                    estimand_family="firm_level_gender_pay_gap",
                    effect_size=round(b_val, 6),
                    std_error=round(se_val, 6),
                    sample_size=n_val,
                    country="United Kingdom",
                    year_start=2017,
                    year_end=2024,
                    pay_concept=pay_c,
                    female_minus_male_sign=True,
                    source_type="replicated_harmonized",
                    table_ref="scripts/w4d_harmonized_benchmarks.py (Module 3B: 6-Tier Size Gradients)",
                    notes=(
                        f"Pooled 2017/18-2024/25 UK employer {tag} hourly GPG (-Diff/100) for size tier '{st_label}'; "
                        f"SE clustered by EmployerId (within-employer 2017->2024 mean gap change = {b_chg_m:+.4f})."
                    ),
                    provenance={
                        "paper_id": "phase_b_benchmark_uk_gpg_panel",
                        "file_path": uk_manifest_posix,
                        "source_type": "public_microdata_panel",
                        "target_text": f"Computed {eid} across uk_gpg_2017_2018.csv..uk_gpg_2024_2025.csv via scripts/w4d_harmonized_benchmarks.py",
                    },
                )
            )

    # ------------------------------------------------------------------
    # 3C. Within-Firm Vertical Pay-Quartile Rank Sorting vs FemaleShareMean
    # ------------------------------------------------------------------
    rank_sub = df8.dropna(
        subset=["mean_gap", "median_gap", "fem_share", "rank_skew", "employer_id", "sic_section"]
    ).copy()
    sorting_models: dict[str, Any] = {}

    for col, tag, pay_c in [
        ("mean_gap", "mean", "employer_mean_hourly_gpg_slope"),
        ("median_gap", "median", "employer_median_hourly_gpg_slope"),
    ]:
        m_fshare_only = pf.feols(
            f"{col} ~ fem_share | wave_year", data=rank_sub, vcov={"CRV1": "employer_id"}
        )
        m_skew_only = pf.feols(
            f"{col} ~ rank_skew | wave_year", data=rank_sub, vcov={"CRV1": "employer_id"}
        )
        m_joint_yr = pf.feols(
            f"{col} ~ fem_share + rank_skew | wave_year", data=rank_sub, vcov={"CRV1": "employer_id"}
        )
        m_joint_sic = pf.feols(
            f"{col} ~ fem_share + rank_skew | sic_section + wave_year",
            data=rank_sub,
            vcov={"CRV1": "employer_id"},
        )
        m_joint_fe = pf.feols(
            f"{col} ~ fem_share + rank_skew | employer_id + wave_year",
            data=rank_sub,
            vcov={"CRV1": "employer_id"},
        )

        sorting_models[tag] = {
            "n_obs": int(m_joint_yr._N),
            "bivariate_fem_share_year_fe": {
                "fem_share_coef": round(float(m_fshare_only.coef()["fem_share"]), 6),
                "fem_share_se": round(float(m_fshare_only.se()["fem_share"]), 6),
                "r2_within": round(float(m_fshare_only._r2_within), 4),
            },
            "bivariate_rank_skew_year_fe": {
                "rank_skew_coef": round(float(m_skew_only.coef()["rank_skew"]), 6),
                "rank_skew_se": round(float(m_skew_only.se()["rank_skew"]), 6),
                "r2_within": round(float(m_skew_only._r2_within), 4),
            },
            "horse_race_year_fe": {
                "fem_share_coef": round(float(m_joint_yr.coef()["fem_share"]), 6),
                "fem_share_se": round(float(m_joint_yr.se()["fem_share"]), 6),
                "rank_skew_coef": round(float(m_joint_yr.coef()["rank_skew"]), 6),
                "rank_skew_se": round(float(m_joint_yr.se()["rank_skew"]), 6),
                "r2_within": round(float(m_joint_yr._r2_within), 4),
            },
            "horse_race_sic_and_year_fe": {
                "fem_share_coef": round(float(m_joint_sic.coef()["fem_share"]), 6),
                "fem_share_se": round(float(m_joint_sic.se()["fem_share"]), 6),
                "rank_skew_coef": round(float(m_joint_sic.coef()["rank_skew"]), 6),
                "rank_skew_se": round(float(m_joint_sic.se()["rank_skew"]), 6),
                "r2_within": round(float(m_joint_sic._r2_within), 4),
            },
            "horse_race_employer_and_year_fe": {
                "fem_share_coef": round(float(m_joint_fe.coef()["fem_share"]), 6),
                "fem_share_se": round(float(m_joint_fe.se()["fem_share"]), 6),
                "rank_skew_coef": round(float(m_joint_fe.coef()["rank_skew"]), 6),
                "rank_skew_se": round(float(m_joint_fe.se()["rank_skew"]), 6),
                "r2_within": round(float(m_joint_fe._r2_within), 4),
            },
        }
        print(
            f"[UK RankSorting {tag}] R2_within(fem_share)={m_fshare_only._r2_within:.3f} vs R2_within(rank_skew)={m_skew_only._r2_within:.3f} | "
            f"Joint YrFE: fem_share={m_joint_yr.coef()['fem_share']:+.4f}, rank_skew={m_joint_yr.coef()['rank_skew']:+.4f} | "
            f"EmployerFE: fem_share={m_joint_fe.coef()['fem_share']:+.4f}, rank_skew={m_joint_fe.coef()['rank_skew']:+.4f}"
        )

        emit_specs = [
            (
                "biv_femshare_yrfe",
                float(m_fshare_only.coef()["fem_share"]),
                float(m_fshare_only.se()["fem_share"]),
                int(m_fshare_only._N),
                False,
                False,
                f"Bivariate slope of UK employer {tag} hourly GPG (-Diff/100) on overall FemaleShareMean (year FE; within-R2={m_fshare_only._r2_within:.3f})",
            ),
            (
                "joint_femshare_yrfe",
                float(m_joint_yr.coef()["fem_share"]),
                float(m_joint_yr.se()["fem_share"]),
                int(m_joint_yr._N),
                False,
                False,
                f"Horse-race partial slope of UK employer {tag} hourly GPG (-Diff/100) on overall FemaleShareMean holding vertical rank skew (TopQ-LowQ)/100 constant (year FE)",
            ),
            (
                "joint_rankskew_yrfe",
                float(m_joint_yr.coef()["rank_skew"]),
                float(m_joint_yr.se()["rank_skew"]),
                int(m_joint_yr._N),
                False,
                False,
                (
                    f"Horse-race partial slope of UK employer {tag} hourly GPG (-Diff/100) on vertical pay-rank skew (TopQuartile-LowerQuartile)/100 "
                    f"controlling for FemaleShareMean (year FE; within-R2={m_joint_yr._r2_within:.3f})"
                ),
            ),
            (
                "joint_rankskew_sicfe",
                float(m_joint_sic.coef()["rank_skew"]),
                float(m_joint_sic.se()["rank_skew"]),
                int(m_joint_sic._N),
                True,
                False,
                f"Horse-race partial slope of UK employer {tag} hourly GPG (-Diff/100) on vertical pay-rank skew (TopQuartile-LowerQuartile)/100 controlling for FemaleShareMean, SIC section FE, and year FE",
            ),
            (
                "joint_rankskew_empfe",
                float(m_joint_fe.coef()["rank_skew"]),
                float(m_joint_fe.se()["rank_skew"]),
                int(m_joint_fe._N),
                False,
                True,
                (
                    f"Within-employer (`EmployerId` + year FE) slope of UK employer {tag} hourly GPG (-Diff/100) on vertical pay-rank skew "
                    f"(TopQuartile-LowerQuartile)/100 controlling for FemaleShareMean (2017/18-2024/25)"
                ),
            ),
        ]
        for s_slug, b_val, se_val, n_val, ind_flag, fe_flag, desc in emit_specs:
            eid = f"w4d_uk_sort_{tag}_{s_slug}"
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    study_id="phase_b_benchmark_uk_gpg_panel",
                    study_citation="UK Government Gender Pay Gap Reporting Service 8-wave vertical sorting benchmark (2017/18-2024/25)",
                    publication_status="harmonized_replication",
                    estimand_family="firm_vertical_rank_sorting_slope",
                    effect_size=round(b_val, 6),
                    std_error=round(se_val, 6),
                    sample_size=n_val,
                    country="United Kingdom",
                    year_start=2017,
                    year_end=2024,
                    pay_concept=pay_c,
                    female_minus_male_sign=True,
                    controls_industry=ind_flag,
                    controls_firm_fe=fe_flag,
                    source_type="replicated_harmonized",
                    table_ref="scripts/w4d_harmonized_benchmarks.py (Module 3C: Vertical Rank Sorting)",
                    notes=desc,
                    provenance={
                        "paper_id": "phase_b_benchmark_uk_gpg_panel",
                        "file_path": uk_manifest_posix,
                        "source_type": "public_microdata_panel",
                        "target_text": f"Computed {eid} across uk_gpg_2017_2018.csv..uk_gpg_2024_2025.csv via scripts/w4d_harmonized_benchmarks.py",
                    },
                )
            )

    uk_summary = {
        "panel_8wave_2017_2024": meta8,
        "panel_9wave_2017_2025_check": meta9,
        "convergence_vs_entry_exit_2017_2024": conv_summary,
        "size_tier_6band_gradients_2017_2024": size_grid,
        "vertical_rank_sorting_vs_female_share_2017_2024": sorting_models,
    }
    return records, uk_summary


def verify_no_collisions_and_write(records: list[EstimateRecord], payload: dict[str, Any]) -> None:
    """Validate every EstimateRecord, assert zero collisions with existing shards, and write outputs."""
    seen_new: set[str] = set()
    for r in records:
        EstimateRecord.model_validate(r.model_dump())
        if r.estimate_id in seen_new:
            raise ValueError(f"Duplicate estimate_id inside w4d shard: {r.estimate_id}")
        seen_new.add(r.estimate_id)
        if not r.provenance or not Path(r.provenance["file_path"]).exists():
            raise FileNotFoundError(f"Missing persistent provenance path on {r.estimate_id}: {r.provenance}")

    shards_dir = CATALOG_DIR / "estimate_shards"
    existing_ids: set[str] = set()
    for sp in sorted(shards_dir.glob("*.jsonl")):
        if sp.name == OUT_SHARD.name:
            continue
        for line in sp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing_ids.add(json.loads(line)["estimate_id"])

    collisions = seen_new & existing_ids
    if collisions:
        raise ValueError(f"Collision with existing estimate_shards IDs: {sorted(collisions)}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json_txt = json.dumps(payload, indent=2, ensure_ascii=False)
    OUT_JSON.write_text(json_txt, encoding="utf-8")

    OUT_SHARD.parent.mkdir(parents=True, exist_ok=True)
    jsonl_lines = [json.dumps(r.model_dump(), ensure_ascii=False) for r in records]
    OUT_SHARD.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

    print(
        f"[DONE] Wrote {len(records)} validated EstimateRecord rows to {OUT_SHARD} "
        f"(zero collisions against {len(existing_ids)} existing shard rows) and "
        f"{len(json_txt)/1024:.1f} KB summary JSON to {OUT_JSON}."
    )


def main() -> None:
    cps_recs, cps_sum = run_us_cps_benchmarks()
    lfs_recs, lfs_sum = run_canadian_lfs_benchmarks()
    uk_recs, uk_sum = run_uk_gpg_benchmarks()

    all_recs = [*cps_recs, *lfs_recs, *uk_recs]
    payload = {
        "shard_id": "w4d_harmonized_benchmarks",
        "total_emitted_estimate_records": len(all_recs),
        "counts_by_module": {
            "us_cps_morg": len(cps_recs),
            "canada_statscan_lfs": len(lfs_recs),
            "uk_gpg_employer_panel": len(uk_recs),
        },
        "us_cps_morg": cps_sum,
        "canada_statscan_lfs": lfs_sum,
        "uk_gpg_employer_panel": uk_sum,
    }
    verify_no_collisions_and_write(all_recs, payload)


if __name__ == "__main__":
    main()
