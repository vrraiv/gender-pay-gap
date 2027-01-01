"""UK Mandatory Gender Pay Gap Employer Panel (2017/18-2025/26) & Galanakis-Gosling (2026) Harness.

Harmonizes all 9 annual employer-level UK Gender Pay Gap Reporting Service waves
(`data/raw/uk_gpg_reporting_service/uk_gpg_2017_2018.csv` .. `uk_gpg_2025_2026.csv`)
using DuckDB, pandas, and pyfixest, converting male-minus-female percentage gaps
into female-minus-male proportions (`-DiffMeanHourlyPercent / 100.0`).

Estimates:
1. Pooled 9-wave cross-sectional benchmarks (mean hourly, median hourly, mean bonus,
   and top-quartile female representation / Galanakis-Gosling internal promotion gradient).
2. Annual cross-sectional mean and median hourly pay gap trajectories (2017/18-2025/26).
3. Within-employer fixed-effects (`EmployerId` FE) trajectories (2017/18-2025/26),
   controlling for compositional turnover and the 2019/20 COVID-19 reporting holiday.
4. Heterogeneity by employer size band (250-499 right above the disclosure cutoff,
   500-999, 1,000-4,999, and 5,000+ employees) in both levels and within-employer FE convergence.
5. Heterogeneity across UK SIC 2007 industry sections and Galanakis-Gosling upper-quartile
   female leadership regressions with firm and year fixed effects.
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

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw" / "uk_gpg_reporting_service"
OUT_PATH = Path(__file__).resolve().parent / "results.json"

WAVES = [
    ("2017_2018", 2017),
    ("2018_2019", 2018),
    ("2019_2020", 2019),
    ("2020_2021", 2020),
    ("2021_2022", 2021),
    ("2022_2023", 2022),
    ("2023_2024", 2023),
    ("2024_2025", 2024),
    ("2025_2026", 2025),
]


def map_sic_to_section(sic_raw: Any) -> tuple[str, str]:
    """Extract first valid UK SIC 2007 code and map to (sic2_str, broad_section)."""
    if sic_raw is None or (isinstance(sic_raw, float) and np.isnan(sic_raw)):
        return ("missing", "Missing")
    tokens = re.findall(r"\d+", str(sic_raw))
    if not tokens:
        return ("missing", "Missing")
    first = tokens[0]
    if first == "1":
        return ("84", "Public_Sector")
    val = int(first)
    div = val // 1000 if val >= 1000 else val
    sic2 = f"{div:02d}"
    if 10 <= div <= 33:
        sec = "Manufacturing"
    elif 41 <= div <= 43:
        sec = "Construction"
    elif 45 <= div <= 47:
        sec = "Wholesale_Retail"
    elif 58 <= div <= 63:
        sec = "Info_Comm"
    elif 64 <= div <= 66:
        sec = "Finance_Insurance"
    elif 69 <= div <= 75:
        sec = "Prof_Sci_Tech"
    elif div == 84:
        sec = "Public_Sector"
    elif div == 85:
        sec = "Education"
    elif 86 <= div <= 88:
        sec = "Health_Social"
    else:
        sec = "Other_Services"
    return (sic2, sec)


def load_harmonized_panel() -> tuple[pd.DataFrame, dict[str, int]]:
    """Load and deduplicate all 9 UK GPG CSV waves via DuckDB."""
    con = duckdb.connect()
    union_parts = []
    for slug, yr in WAVES:
        csv_path = (RAW_DIR / f"uk_gpg_{slug}.csv").as_posix()
        union_parts.append(
            f"""
            SELECT
                '{slug}' AS wave_slug,
                {yr} AS wave_year,
                CAST(EmployerId AS VARCHAR) AS employer_id,
                CAST(CompanyNumber AS VARCHAR) AS company_number,
                CAST(EmployerSize AS VARCHAR) AS employer_size_raw,
                CAST(SicCodes AS VARCHAR) AS sic_codes,
                TRY_CAST(DiffMeanHourlyPercent AS DOUBLE) AS diff_mean_hourly_pct,
                TRY_CAST(DiffMedianHourlyPercent AS DOUBLE) AS diff_median_hourly_pct,
                TRY_CAST(DiffMeanBonusPercent AS DOUBLE) AS diff_mean_bonus_pct,
                TRY_CAST(DiffMedianBonusPercent AS DOUBLE) AS diff_median_bonus_pct,
                TRY_CAST(MaleBonusPercent AS DOUBLE) AS male_bonus_pct,
                TRY_CAST(FemaleBonusPercent AS DOUBLE) AS female_bonus_pct,
                TRY_CAST(FemaleLowerQuartile AS DOUBLE) AS fem_q1,
                TRY_CAST(FemaleLowerMiddleQuartile AS DOUBLE) AS fem_q2,
                TRY_CAST(FemaleUpperMiddleQuartile AS DOUBLE) AS fem_q3,
                TRY_CAST(FemaleTopQuartile AS DOUBLE) AS fem_q4,
                CAST(DateSubmitted AS VARCHAR) AS date_submitted
            FROM read_csv_auto('{csv_path}', all_varchar=true)
            """
        )
    union_sql = " UNION ALL ".join(union_parts)
    dedup_sql = f"""
        WITH raw_all AS ({union_sql}),
        ranked AS (
            SELECT *,
                ROW_NUMBER() OVER (
                    PARTITION BY employer_id, wave_year
                    ORDER BY date_submitted DESC NULLS LAST
                ) AS rn
            FROM raw_all
            WHERE employer_id IS NOT NULL
        )
        SELECT * EXCLUDE (rn) FROM ranked WHERE rn = 1
    """
    df = con.execute(dedup_sql).df()
    n_raw_total = int(con.execute(f"SELECT COUNT(*) FROM ({union_sql})").fetchone()[0])
    n_dedup = len(df)

    # Trim impossible clerical typos outside [-100, 100] on hourly percent gap
    outlier_mean = int((df["diff_mean_hourly_pct"].abs() > 100).sum())
    outlier_med = int((df["diff_median_hourly_pct"].abs() > 100).sum())
    df.loc[df["diff_mean_hourly_pct"].abs() > 100, "diff_mean_hourly_pct"] = np.nan
    df.loc[df["diff_median_hourly_pct"].abs() > 100, "diff_median_hourly_pct"] = np.nan
    df.loc[df["diff_mean_bonus_pct"].abs() > 100, "diff_mean_bonus_pct"] = np.nan

    # Convert male-minus-female % gaps into female-minus-male proportions (-gap / 100)
    df["mean_hourly_gap"] = -df["diff_mean_hourly_pct"] / 100.0
    df["median_hourly_gap"] = -df["diff_median_hourly_pct"] / 100.0
    df["mean_bonus_gap"] = -df["diff_mean_bonus_pct"] / 100.0
    # Bonus gap only meaningful where employer actually paid bonuses to men or women
    no_bonus_mask = (df["male_bonus_pct"].fillna(0) == 0) & (df["female_bonus_pct"].fillna(0) == 0)
    df.loc[no_bonus_mask, "mean_bonus_gap"] = np.nan

    df["fem_low_q"] = df["fem_q1"] / 100.0
    df["fem_top_q"] = df["fem_q4"] / 100.0
    df["fem_share"] = (df["fem_q1"] + df["fem_q2"] + df["fem_q3"] + df["fem_q4"]) / 400.0
    df["top_q_deficit"] = df["fem_top_q"] - df["fem_share"]

    # Galanakis & Gosling (2026) FBias internal promotion representation index
    fl1 = (df["fem_q2"] - df["fem_q1"]) / (df["fem_q1"] + 1.0)
    fl2 = (df["fem_q3"] - df["fem_q2"]) / (df["fem_q2"] + 1.0)
    fl3 = (df["fem_q4"] - df["fem_q3"]) / (df["fem_q3"] + 1.0)
    df["fbias"] = (fl1 + fl2 + fl3) / 3.0

    # Harmonize size bands
    size_map = {
        "Less than 250": "lt_250",
        "250 to 499": "250_499",
        "500 to 999": "500_999",
        "1,000 to 4,999": "1000_4999",
        "5,000 to 19,999": "5000_plus",
        "20,000 or more": "5000_plus",
        "Not Provided": "not_provided",
    }
    df["size_band"] = df["employer_size_raw"].map(size_map).fillna("not_provided")

    sic_parsed = [map_sic_to_section(x) for x in df["sic_codes"]]
    df["sic2"] = [p[0] for p in sic_parsed]
    df["sector"] = [p[1] for p in sic_parsed]

    stats = {
        "n_raw_filings": n_raw_total,
        "n_dedup_employer_years": n_dedup,
        "n_unique_employers": int(df["employer_id"].nunique()),
        "trimmed_mean_hourly_gt100": outlier_mean,
        "trimmed_median_hourly_gt100": outlier_med,
    }
    return df, stats


def extract_coef(fit: Any, term: str) -> tuple[float, float, int]:
    """Extract (coef, se, nobs) from a pyfixest model."""
    b = float(fit.coef()[term])
    se = float(fit.se()[term])
    n = int(fit._N)
    return b, se, n


def main() -> None:
    df, stats = load_harmonized_panel()
    results: dict[str, Any] = {"panel_summary": stats, "estimates": []}

    # 1. Pooled 9-wave cross-sectional benchmarks (clustered by EmployerId)
    for col, key, label in [
        (
            "mean_hourly_gap",
            "pooled_mean_hourly_2017_2025",
            "Pooled mean hourly gap (2017/18-2025/26)",
        ),
        (
            "median_hourly_gap",
            "pooled_median_hourly_2017_2025",
            "Pooled median hourly gap (2017/18-2025/26)",
        ),
        (
            "mean_bonus_gap",
            "pooled_mean_bonus_2017_2025",
            "Pooled mean bonus gap among bonus-paying employers (2017/18-2025/26)",
        ),
        (
            "top_q_deficit",
            "pooled_top_quartile_fem_deficit",
            "Female top-quartile share minus overall female workforce share",
        ),
        (
            "fbias",
            "pooled_galanakis_gosling_fbias",
            "Galanakis-Gosling internal female quartile progression index (FBias)",
        ),
    ]:
        sub = df.dropna(subset=[col, "employer_id"]).copy()
        fit = pf.feols(f"{col} ~ 1", data=sub, vcov={"CRV1": "employer_id"})
        b, se, n = extract_coef(fit, "Intercept")
        results["estimates"].append(
            {
                "id": key,
                "label": label,
                "coef": b,
                "se": se,
                "n": n,
                "year_start": 2017,
                "year_end": 2025,
            }
        )

    # 2. Annual cross-sectional mean & median hourly trajectories (2017/18 to 2025/26)
    annual_cs = []
    for slug, yr in WAVES:
        wdf = df[df["wave_year"] == yr]
        for col, tag in [("mean_hourly_gap", "mean"), ("median_hourly_gap", "median")]:
            sub = wdf.dropna(subset=[col]).copy()
            b = float(sub[col].mean())
            se = float(sub[col].std(ddof=1) / np.sqrt(len(sub)))
            n = int(len(sub))
            rec = {
                "id": f"cs_{tag}_hourly_{slug}",
                "wave": slug,
                "year": yr,
                "measure": tag,
                "coef": b,
                "se": se,
                "n": n,
                "fem_top_q_mean": float(sub["fem_top_q"].mean()),
                "fem_low_q_mean": float(sub["fem_low_q"].mean()),
            }
            annual_cs.append(rec)
            results["estimates"].append(rec)
    results["annual_cross_section"] = annual_cs

    # 3. Within-employer fixed-effects (EmployerId FE) trajectories relative to 2017/18
    within_fe = []
    for col, tag in [("mean_hourly_gap", "mean"), ("median_hourly_gap", "median")]:
        sub = df.dropna(subset=[col, "employer_id"]).copy()
        base_2017 = float(sub.loc[sub["wave_year"] == 2017, col].mean())
        fit = pf.feols(
            f"{col} ~ i(wave_year, ref=2017) | employer_id",
            data=sub,
            vcov={"CRV1": "employer_id"},
        )
        coefs = fit.coef()
        ses = fit.se()
        n_obs = int(fit._N)
        for slug, yr in WAVES:
            if yr == 2017:
                continue
            term = [k for k in coefs.index if str(yr) in k][0]
            b = float(coefs[term])
            se = float(ses[term])
            rec = {
                "id": f"fe_change_{tag}_hourly_{slug}_vs_2017",
                "wave": slug,
                "year": yr,
                "measure": tag,
                "coef_change_vs_2017": b,
                "implied_fe_level": base_2017 + b,
                "se": se,
                "n": n_obs,
            }
            within_fe.append(rec)
    results["within_employer_fe_trajectory"] = within_fe

    # 4. Heterogeneity by Employer Size Band (levels and within-employer 2017 -> 2025 FE change)
    size_results = []
    for sband, slabel in [
        ("250_499", "250-499 employees (just above disclosure threshold)"),
        ("500_999", "500-999 employees"),
        ("1000_4999", "1,000-4,999 employees"),
        ("5000_plus", "5,000+ employees"),
        ("lt_250", "<250 employees (voluntary/below-threshold filers)"),
    ]:
        sdf = df[df["size_band"] == sband].dropna(subset=["mean_hourly_gap", "employer_id"]).copy()
        fit_lvl = pf.feols("mean_hourly_gap ~ 1", data=sdf, vcov={"CRV1": "employer_id"})
        b_lvl, se_lvl, n_lvl = extract_coef(fit_lvl, "Intercept")

        fit_med = pf.feols(
            "median_hourly_gap ~ 1",
            data=df[df["size_band"] == sband].dropna(subset=["median_hourly_gap", "employer_id"]),
            vcov={"CRV1": "employer_id"},
        )
        b_med, se_med, _ = extract_coef(fit_med, "Intercept")

        # Fix baseline 2017/18 size band for clean within-employer convergence comparison (2017 vs 2025)
        emp_2017_size = set(
            df.loc[(df["wave_year"] == 2017) & (df["size_band"] == sband), "employer_id"]
        )
        sub_2yr = (
            df[df["employer_id"].isin(emp_2017_size) & df["wave_year"].isin([2017, 2025])]
            .dropna(subset=["mean_hourly_gap"])
            .copy()
        )
        sub_2yr["post_2025"] = (sub_2yr["wave_year"] == 2025).astype(float)
        fit_chg = pf.feols(
            "mean_hourly_gap ~ post_2025 | employer_id",
            data=sub_2yr,
            vcov={"CRV1": "employer_id"},
        )
        b_chg, se_chg, n_chg = extract_coef(fit_chg, "post_2025")
        size_results.append(
            {
                "size_band": sband,
                "label": slabel,
                "mean_hourly_gap": b_lvl,
                "mean_hourly_se": se_lvl,
                "median_hourly_gap": b_med,
                "median_hourly_se": se_med,
                "n_filings": n_lvl,
                "within_emp_change_2017_to_2025": b_chg,
                "within_emp_change_se": se_chg,
                "n_2017_2025_pair_obs": n_chg,
            }
        )
    results["heterogeneity_by_size"] = size_results

    # 5. Heterogeneity by Industry Sector
    sector_results = []
    for sec in [
        "Finance_Insurance",
        "Construction",
        "Info_Comm",
        "Prof_Sci_Tech",
        "Manufacturing",
        "Wholesale_Retail",
        "Education",
        "Public_Sector",
        "Health_Social",
    ]:
        sec_df = (
            df[df["sector"] == sec]
            .dropna(subset=["mean_hourly_gap", "median_hourly_gap", "employer_id"])
            .copy()
        )
        fit_m = pf.feols("mean_hourly_gap ~ 1", data=sec_df, vcov={"CRV1": "employer_id"})
        bm, sem, nm = extract_coef(fit_m, "Intercept")
        fit_md = pf.feols("median_hourly_gap ~ 1", data=sec_df, vcov={"CRV1": "employer_id"})
        bmd, semd, _ = extract_coef(fit_md, "Intercept")
        sector_results.append(
            {
                "sector": sec,
                "mean_hourly_gap": bm,
                "mean_hourly_se": sem,
                "median_hourly_gap": bmd,
                "median_hourly_se": semd,
                "n_filings": nm,
                "fem_top_q_mean": float(sec_df["fem_top_q"].mean()),
                "fem_share_mean": float(sec_df["fem_share"].mean()),
            }
        )
    results["heterogeneity_by_sector"] = sector_results

    # 6. Galanakis & Gosling (2026) upper-tier female representation & firm-FE specifications
    gg_sub = df.dropna(
        subset=[
            "median_hourly_gap",
            "mean_hourly_gap",
            "fem_top_q",
            "fem_share",
            "sic2",
            "size_band",
            "employer_id",
        ]
    ).copy()
    fit_gg_cs = pf.feols(
        "median_hourly_gap ~ fem_top_q + fem_share | sic2 + size_band + wave_year",
        data=gg_sub,
        vcov={"CRV1": "employer_id"},
    )
    fit_gg_fe = pf.feols(
        "median_hourly_gap ~ fem_top_q + fem_share | employer_id + wave_year",
        data=gg_sub,
        vcov={"CRV1": "employer_id"},
    )
    fit_gg_mean_fe = pf.feols(
        "mean_hourly_gap ~ fem_top_q + fem_share | employer_id + wave_year",
        data=gg_sub,
        vcov={"CRV1": "employer_id"},
    )
    results["galanakis_gosling_upper_tier_models"] = {
        "cs_median_on_fem_top_q": {
            "coef": float(fit_gg_cs.coef()["fem_top_q"]),
            "se": float(fit_gg_cs.se()["fem_top_q"]),
            "n": int(fit_gg_cs._N),
        },
        "firm_fe_median_on_fem_top_q": {
            "coef": float(fit_gg_fe.coef()["fem_top_q"]),
            "se": float(fit_gg_fe.se()["fem_top_q"]),
            "n": int(fit_gg_fe._N),
        },
        "firm_fe_mean_on_fem_top_q": {
            "coef": float(fit_gg_mean_fe.coef()["fem_top_q"]),
            "se": float(fit_gg_mean_fe.se()["fem_top_q"]),
            "n": int(fit_gg_mean_fe._N),
        },
    }

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote UK GPG replication results to {OUT_PATH}")
    print("Panel summary:", json.dumps(stats))
    print(
        "Mean hourly gap 2017/18 -> 2025/26 (CS):",
        f"{annual_cs[0]['coef']:.4f} -> {annual_cs[-2]['coef']:.4f}",
    )
    print(
        "Within-employer FE change 2017/18 -> 2025/26 (mean / median):",
        f"{[r for r in within_fe if r['year'] == 2025 and r['measure'] == 'mean'][0]['coef_change_vs_2017']:+.4f}",
        f"{[r for r in within_fe if r['year'] == 2025 and r['measure'] == 'median'][0]['coef_change_vs_2017']:+.4f}",
    )


if __name__ == "__main__":
    main()
