"""Stata-free Python replication of Fortin (2019, CJE Presidential Address):
'Increasing earnings inequality and the gender pay gap in Canada: Prospects for convergence',
plus a 4-step harmonized Canadian Labour Force Survey (LFS) specification ladder across
years (2015-2017) and provinces (resource-boom AB/SK/NL vs ON/QC/BC, testing Schirle 2015
and Baker & Drolet 2010).

Audit finding documented & handled explicitly:
- `lfs15.dta` (2015, 1.22M rows) has 100% populated 43-category NAICS (`naics_43`) and
  47-category occupation (`soc91_47`) codes, matching Fortin's 2014-2016 Table A1 schema.
- `lfs17.dta` (2017, 1.24M rows) has 100% populated 21-category NAICS (`naics_21`) and
  40-category NOC (`noc_40`) codes.
- `lfs16.dta` (2016, 1.23M rows) has 100% populated 18-category NAICS (`naics_18`), whereas
  `naics_43` and `noc01_47` are unpopulated in Fortin's 2016 Table 1 extract during
  Statistics Canada's NOC 2016 transition; 2016 regressions therefore set
  `controls_industry=True` (`naics_18`) and `controls_occupation=False`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf
import pyreadstat

from gpg.stata_tools import audit_study_stata_scripts, oaxaca_blinder, rif_quantile

REPO_ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = Path(__file__).resolve().parents[1]
EXTRACTED_DIR = STUDY_DIR / "upstream" / "extracted"
RAW_LFS_DIR = REPO_ROOT / "data" / "raw" / "statscan_lfs_pumf"
CLR_LFS15_PATH = (
    REPO_ROOT
    / "replications"
    / "card_lemieux_riddell_2020_cje"
    / "upstream"
    / "extracted"
    / "lfs15.dta"
)
OUT_JSON = Path(__file__).resolve().parent / "results.json"

FORTIN_CITATION = (
    "Fortin, Nicole M. (2019), 'Increasing earnings inequality and the gender pay gap in Canada: "
    "Prospects for convergence', Canadian Journal of Economics, 52(2), 407-440, doi:10.1111/caje.12386."
)

PROV_MAP = {
    10: ("nl", "Newfoundland and Labrador", True),
    11: ("pe", "Prince Edward Island", False),
    12: ("ns", "Nova Scotia", False),
    13: ("nb", "New Brunswick", False),
    24: ("qc", "Quebec", False),
    35: ("on", "Ontario", False),
    46: ("mb", "Manitoba", False),
    47: ("sk", "Saskatchewan", True),
    48: ("ab", "Alberta", True),
    59: ("bc", "British Columbia", False),
}


def recode_naics43_to_11(series: pd.Series) -> pd.Series:
    s = series.fillna(-1).astype(int)
    out = pd.Series(0, index=series.index, dtype=int)
    out = np.where(s.between(1, 3), 1, out)
    out = np.where(s.between(4, 7), 2, out)
    out = np.where(s.between(8, 25), 3, out)
    out = np.where(s.isin([26, 28, 29]), 4, out)
    out = np.where(s == 27, 5, out)
    out = np.where(s.between(30, 33), 6, out)
    out = np.where(s.isin([34, 35]), 7, out)
    out = np.where(s == 36, 8, out)
    out = np.where(s == 37, 9, out)
    out = np.where(s.between(38, 40), 10, out)
    out = np.where(s.between(41, 43), 11, out)
    return pd.Series(out, index=series.index)


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: list[float]) -> list[float]:
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    sorter = np.argsort(v)
    v_s = v[sorter]
    w_s = w[sorter]
    cdf = np.cumsum(w_s) / np.sum(w_s)
    return [float(np.interp(p, cdf, v_s)) for p in probs]


def load_and_clean_lfs_year(year: int, mw_df: pd.DataFrame) -> tuple[pd.DataFrame, Path, bool]:
    """Return (cleaned_df, source_path, has_occupation)."""
    if year == 2016:
        fpath = RAW_LFS_DIR / "lfs16.dta"
        df, _ = pyreadstat.read_dta(str(fpath))
        df["year"] = 2016
        df["employed"] = df["lfsstat"].isin([1, 2])
        df["educ_cat"] = pd.to_numeric(df["educ90"], errors="coerce").fillna(-1).astype(int)
        df["occ_cat"] = 0
        df["ind_cat"] = pd.to_numeric(df["naics_18"], errors="coerce").fillna(-1).astype(int)
        df["naics_11"] = df["ind_cat"]
        df["nom_wage"] = pd.to_numeric(df["wage"], errors="coerce")
        has_occ = False
    elif year == 2017:
        fpath = RAW_LFS_DIR / "lfs17.dta"
        df, _ = pyreadstat.read_dta(str(fpath))
        df["year"] = 2017
        df["employed"] = df["lfsstat17"].isin([1, 2])
        df["educ_cat"] = pd.to_numeric(df["educ90"], errors="coerce").fillna(-1).astype(int)
        df["occ_cat"] = pd.to_numeric(df["noc_40"], errors="coerce").fillna(-1).astype(int)
        df["ind_cat"] = pd.to_numeric(df["naics_21"], errors="coerce").fillna(-1).astype(int)
        df["naics_11"] = df["ind_cat"]
        df["nom_wage"] = pd.to_numeric(df["wage"], errors="coerce")
        has_occ = True
    elif year == 2015:
        fpath = CLR_LFS15_PATH
        df, _ = pyreadstat.read_dta(str(fpath))
        df["year"] = 2015
        df["employed"] = df["lfsstat"].isin([1, 2])
        df["educ_cat"] = pd.to_numeric(df["educ"], errors="coerce").fillna(-1).astype(int)
        df["occ_cat"] = pd.to_numeric(df["soc91_47"], errors="coerce").fillna(-1).astype(int)
        df["ind_cat"] = pd.to_numeric(df["naics_43"], errors="coerce").fillna(-1).astype(int)
        df["naics_11"] = recode_naics43_to_11(pd.to_numeric(df["naics_43"], errors="coerce"))
        df["nom_wage"] = pd.to_numeric(df["wage"], errors="coerce") / 100.0
        has_occ = True
    else:
        raise ValueError(f"Unsupported LFS year: {year}")

    df["month"] = pd.to_numeric(df["month"], errors="coerce").fillna(-1).astype(int)
    df["prov"] = pd.to_numeric(df["prov"], errors="coerce").fillna(-1).astype(int)
    df["age_12"] = pd.to_numeric(df["age_12"], errors="coerce")
    df["fweight"] = pd.to_numeric(df["fweight"], errors="coerce")
    df["cowmain"] = pd.to_numeric(df["cowmain"], errors="coerce")

    sub = df[
        df["employed"]
        & (df["age_12"] >= 3)
        & (df["age_12"] <= 10)
        & df["nom_wage"].notna()
        & df["fweight"].notna()
        & (df["fweight"] > 0)
        & df["cowmain"].isin([1, 2])
    ].copy()

    sub["fweight"] = sub["fweight"].astype(float)
    sub = sub.merge(mw_df, on=["year", "month", "prov"], how="left")
    sub = sub[sub["mw"].notna() & sub["cpi"].notna()].copy()
    sub = sub[sub["nom_wage"] >= (sub["mw"].astype(float) / 2.0)].copy()

    cpi_2010 = (sub["cpi"].astype(float) / 116.5) * 100.0
    sub["realwage"] = (sub["nom_wage"].astype(float) / cpi_2010) * 100.0
    sub["lwage"] = np.log(sub["realwage"])

    uhrs_raw = pd.to_numeric(sub["uhrsmain"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    sub["uhrs"] = np.where(uhrs_raw > 99.0, np.floor(uhrs_raw) / 10.0, uhrs_raw)
    sub = sub[sub["uhrs"] > 0].copy()
    sub["partt"] = (sub["uhrs"] < 30.0).astype(float)
    sub["fulltime"] = (sub["uhrs"] >= 30.0).astype(float)
    sub["lweekly"] = np.log(sub["realwage"] * sub["uhrs"])

    sub["female"] = (pd.to_numeric(sub["sex"], errors="coerce") == 2).astype(float)
    sub["union_cov"] = (pd.to_numeric(sub["covered"], errors="coerce") == 1).astype(float)
    sub["public_sec"] = (sub["cowmain"] == 1).astype(float)
    sub["tenure_yrs"] = pd.to_numeric(sub["tenure"], errors="coerce").astype(float)
    sub["age_cat"] = sub["age_12"].astype(int)

    ms = pd.to_numeric(sub["marstat"], errors="coerce").fillna(6).astype(int)
    sub["mar_cat"] = np.select([ms.isin([1, 2]), ms == 6, ms == 3], [1, 2, 3], default=4)

    q90, q99, q999 = weighted_quantiles(
        sub["realwage"].to_numpy(dtype=float),
        sub["fweight"].to_numpy(dtype=float),
        [0.90, 0.99, 0.999],
    )
    sub["fourcent"] = np.select(
        [
            sub["realwage"] < q90,
            (sub["realwage"] >= q90) & (sub["realwage"] < q99),
            (sub["realwage"] >= q99) & (sub["realwage"] <= q999),
        ],
        [1, 2, 3],
        default=4,
    )
    return sub, fpath, has_occ


def summarize_temp76_17() -> dict[str, Any]:
    """Replicate Fortin (2019) Figs 1 & 3 42-year LFP and weekly hours trends from temp76_17.dta."""
    fpath = RAW_LFS_DIR / "temp76_17.dta"
    target_years = {1976, 1986, 1997, 2005, 2017}
    acc: dict[tuple[int, int, str], list[float]] = {}

    reader = pyreadstat.read_file_in_chunks(
        pyreadstat.read_dta,
        str(fpath),
        chunksize=5_000_000,
        usecols=["year", "prov", "sex", "ilfs", "utothrs", "sample_weight"],
    )
    total_rows = 0
    for chunk, _ in reader:
        total_rows += len(chunk)
        sub = chunk[chunk["year"].isin(target_years)].copy()
        if sub.empty:
            continue
        yr_arr = pd.to_numeric(sub["year"], errors="coerce").to_numpy(dtype=int)
        sx_arr = pd.to_numeric(sub["sex"], errors="coerce").to_numpy(dtype=int)
        pr_arr = pd.to_numeric(sub["prov"], errors="coerce").to_numpy(dtype=int)
        ilfs_arr = pd.to_numeric(sub["ilfs"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        w_arr = (
            pd.to_numeric(sub["sample_weight"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        )
        hrs = pd.to_numeric(sub["utothrs"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        hrs = np.where((yr_arr < 1997) | (hrs > 99.0), np.floor(hrs) / 10.0, hrs)
        valid_h = (ilfs_arr == 1.0) & (hrs > 0.0) & (hrs < 99.0)

        work = pd.DataFrame(
            {
                "year": yr_arr,
                "sex": sx_arr,
                "is_qc": pr_arr == 24,
                "w_ilfs": w_arr * ilfs_arr,
                "w": w_arr,
                "wh_hrs": np.where(valid_h, w_arr * hrs, 0.0),
                "wh": np.where(valid_h, w_arr, 0.0),
            }
        )
        g_can = work.groupby(["year", "sex"], as_index=False)[["w_ilfs", "w", "wh_hrs", "wh"]].sum()
        for _, r in g_can.iterrows():
            k = (int(r["year"]), int(r["sex"]), "canada")
            acc.setdefault(k, [0.0, 0.0, 0.0, 0.0])
            acc[k][0] += float(r["w_ilfs"])
            acc[k][1] += float(r["w"])
            acc[k][2] += float(r["wh_hrs"])
            acc[k][3] += float(r["wh"])

        g_qc = (
            work[work["is_qc"]]
            .groupby(["year", "sex"], as_index=False)[["w_ilfs", "w", "wh_hrs", "wh"]]
            .sum()
        )
        for _, r in g_qc.iterrows():
            k = (int(r["year"]), int(r["sex"]), "quebec")
            acc.setdefault(k, [0.0, 0.0, 0.0, 0.0])
            acc[k][0] += float(r["w_ilfs"])
            acc[k][1] += float(r["w"])
            acc[k][2] += float(r["wh_hrs"])
            acc[k][3] += float(r["wh"])

    trends = []
    for yr in sorted(target_years):
        for reg in ["canada", "quebec"]:
            m = acc[(yr, 1, reg)]
            f = acc[(yr, 2, reg)]
            lfp_m = m[0] / m[1]
            lfp_f = f[0] / f[1]
            hrs_m = m[2] / m[3]
            hrs_f = f[2] / f[3]
            trends.append(
                {
                    "year": yr,
                    "region": reg,
                    "lfp_male": round(lfp_m, 4),
                    "lfp_female": round(lfp_f, 4),
                    "lfp_gap_fm": round(lfp_f - lfp_m, 4),
                    "weekly_hrs_male": round(hrs_m, 2),
                    "weekly_hrs_female": round(hrs_f, 2),
                    "weekly_hrs_ratio_fm": round(hrs_f / hrs_m, 4),
                }
            )
    return {"temp76_17_total_rows_scanned": total_rows, "lfp_and_hours_trends": trends}


def build_dummy_matrix(
    sub: pd.DataFrame, cat_cols: list[str], cont_cols: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    parts = [sub[["lwage", "female", "fweight", *cont_cols]].reset_index(drop=True)]
    cov_names = list(cont_cols)
    for col in cat_cols:
        dums = pd.get_dummies(
            sub[col].reset_index(drop=True), prefix=col, drop_first=True, dtype=float
        )
        parts.append(dums)
        cov_names.extend(list(dums.columns))
    mat = pd.concat(parts, axis=1)
    return mat, cov_names


def make_record(
    *,
    estimate_id: str,
    study_id: str,
    study_citation: str,
    publication_status: str,
    estimand_family: str,
    effect_size: float,
    std_error: float,
    sample_size: int,
    year_start: int,
    year_end: int,
    pay_concept: str,
    controls_education: bool,
    controls_potential_exp: bool,
    controls_tenure: bool,
    controls_hours: bool,
    controls_occupation: bool,
    controls_industry: bool,
    controls_union: bool,
    controls_children_marital: bool,
    decomposition_reference: str | None,
    source_type: str,
    table_ref: str,
    file_path: Path,
    notes: str,
) -> dict[str, Any]:
    return {
        "estimate_id": estimate_id,
        "study_id": study_id,
        "study_citation": study_citation,
        "publication_status": publication_status,
        "estimand_family": estimand_family,
        "effect_size": round(float(effect_size), 6),
        "std_error": round(float(std_error), 6),
        "sample_size": int(sample_size),
        "country": "Canada",
        "year_start": year_start,
        "year_end": year_end,
        "pay_concept": pay_concept,
        "female_minus_male_sign": True,
        "controls_education": controls_education,
        "controls_actual_exp": False,
        "controls_potential_exp": controls_potential_exp,
        "controls_tenure": controls_tenure,
        "controls_hours": controls_hours,
        "controls_occupation": controls_occupation,
        "controls_industry": controls_industry,
        "controls_union": controls_union,
        "controls_firm_fe": False,
        "controls_children_marital": controls_children_marital,
        "controls_selection": False,
        "decomposition_reference": decomposition_reference,
        "source_type": source_type,
        "table_ref": table_ref,
        "notes": notes,
        "provenance": {
            "paper_id": study_id,
            "file_path": file_path.as_posix(),
            "source_type": "supplement_table",
            "target_text": f"Computed via replications/fortin_2019_cje/harness/run_replication.py on {file_path.name}",
        },
    }


def run_feols_female(formula: str, data: pd.DataFrame) -> tuple[float, float, int]:
    fit = pf.feols(formula, data=data, weights="fweight", vcov="hetero")
    return float(fit.coef()["female"]), float(fit.se()["female"]), int(fit._N)


def main() -> None:
    audit = audit_study_stata_scripts(STUDY_DIR)
    mw_df, _ = pyreadstat.read_dta(str(EXTRACTED_DIR / "minwage2017.dta"))
    mw_df["year"] = mw_df["year"].astype(int)
    mw_df["month"] = mw_df["month"].astype(int)
    mw_df["prov"] = mw_df["prov"].astype(int)

    records: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "stata_audit": {
            "do_files_scanned": audit["do_files_scanned"],
            "estimation_commands_found": audit["estimation_commands_found"],
            "macro_and_sample_rules_found": audit["macro_and_sample_rules_found"],
        }
    }

    # 1. Replicate 42-year LFP and weekly hours series on temp76_17.dta
    summary["historical_76_17"] = summarize_temp76_17()

    # Load 2015, 2016, and 2017 LFS wage microdata
    dfs: dict[int, tuple[pd.DataFrame, Path, bool]] = {}
    for yr in [2015, 2016, 2017]:
        dfs[yr] = load_and_clean_lfs_year(yr, mw_df)

    # 2. Fortin (2019) Table 1 Top-Centile Representation & Real Hourly Wages (2015-2017 pooled)
    pooled_1517 = pd.concat([dfs[2015][0], dfs[2016][0], dfs[2017][0]], ignore_index=True)
    cent_summary = []
    for c_idx, c_label in [
        (1, "Bottom 90% (<P90)"),
        (2, "Next 9% (P90-P99)"),
        (3, "Next 0.9% (P99-P99.9)"),
        (4, "Top 0.1% (>P99.9)"),
    ]:
        for sx, sx_lbl in [(0.0, "male"), (1.0, "female")]:
            g = pooled_1517[pooled_1517["female"] == sx]
            w_all = g["fweight"].to_numpy()
            in_c = (g["fourcent"] == c_idx).to_numpy(dtype=float)
            share = float(np.sum(w_all * in_c) / np.sum(w_all))
            gc = g[g["fourcent"] == c_idx]
            mean_rw = float(np.average(gc["realwage"], weights=gc["fweight"]))
            cent_summary.append(
                {
                    "centile_group": c_label,
                    "gender": sx_lbl,
                    "share_of_gender": round(share, 5),
                    "mean_realwage_2010": round(mean_rw, 2),
                }
            )
    summary["fortin_table1_centiles_2015_2017"] = cent_summary

    # 3. Fortin (2019) Table A1 / Figure 7 Oaxaca-Blinder Decompositions on 2015 (exact NAICS_11 + 47 NOCs) & 2017 (21 NAICS + 40 NOCs)
    oaxaca_table_a1 = []
    for yr_ob in [2015, 2017]:
        df_ob, path_ob, _ = dfs[yr_ob]
        fortin_regions = [
            ("canada", df_ob, "Canada (all 10 provinces)", True),
            ("qc", df_ob[df_ob["prov"] == 24], "Quebec (prov=24)", False),
            ("on", df_ob[df_ob["prov"] == 35], "Ontario (prov=35)", False),
            ("bc", df_ob[df_ob["prov"] == 59], "British Columbia (prov=59)", False),
            (
                "roc",
                df_ob[~df_ob["prov"].isin([24, 35, 59])],
                "Rest of Canada (excluding QC, ON, BC)",
                True,
            ),
        ]
        for r_slug, r_df, r_label, include_prov in fortin_regions:
            r_clean = r_df.dropna(subset=["tenure_yrs"]).copy()
            cats_m1 = ["age_cat", "educ_cat", "mar_cat", "naics_11", "occ_cat"] + (
                ["prov"] if include_prov else []
            )
            mat1, covs1 = build_dummy_matrix(r_clean, cats_m1, ["partt", "union_cov", "tenure_yrs"])
            ob1 = oaxaca_blinder(
                mat1,
                outcome="lwage",
                group_col="female",
                covariates=covs1,
                group_a_val=0.0,
                group_b_val=1.0,
                reference="pooled",
                weight_col="fweight",
            )
            cats_m2 = ["fourcent", *cats_m1]
            mat2, covs2 = build_dummy_matrix(r_clean, cats_m2, ["partt", "union_cov", "tenure_yrs"])
            ob2 = oaxaca_blinder(
                mat2,
                outcome="lwage",
                group_col="female",
                covariates=covs2,
                group_a_val=0.0,
                group_b_val=1.0,
                reference="pooled",
                weight_col="fweight",
            )

            ind_exp = sum(
                v for k, v in ob1.covariate_explained.items() if k.startswith("naics_11_")
            )
            occ_exp = sum(v for k, v in ob1.covariate_explained.items() if k.startswith("occ_cat_"))
            ed_exp = sum(v for k, v in ob1.covariate_explained.items() if k.startswith("educ_cat_"))
            wks_exp = sum(
                ob1.covariate_explained.get(k, 0.0) for k in ("partt", "union_cov", "tenure_yrs")
            )
            cent_exp_m2 = sum(
                v for k, v in ob2.covariate_explained.items() if k.startswith("fourcent_")
            )

            oaxaca_table_a1.append(
                {
                    "year": yr_ob,
                    "region": r_label,
                    "n": ob1.n_total,
                    "raw_gap_fm": round(-ob1.raw_diff, 4),
                    "m1_unexplained_fm": round(-ob1.unexplained, 4),
                    "m1_unexplained_se": round(ob1.unexplained_se, 4),
                    "m1_industry_explained_fm": round(-ind_exp, 4),
                    "m1_occupation_explained_fm": round(-occ_exp, 4),
                    "m1_education_explained_fm": round(-ed_exp, 4),
                    "m1_jobstatus_explained_fm": round(-wks_exp, 4),
                    "m2_with_centiles_unexplained_fm": round(-ob2.unexplained, 4),
                    "m2_centiles_explained_fm": round(-cent_exp_m2, 4),
                }
            )

            records.append(
                make_record(
                    estimate_id=f"w2b_fortin2019_tablea1_{yr_ob}_{r_slug}_m1_oaxaca",
                    study_id="fortin_2019_cje",
                    study_citation=FORTIN_CITATION,
                    publication_status="peer_reviewed",
                    estimand_family="log_wage_gap",
                    effect_size=-ob1.unexplained,
                    std_error=ob1.unexplained_se,
                    sample_size=ob1.n_total,
                    year_start=yr_ob,
                    year_end=yr_ob,
                    pay_concept="hourly_log_wage",
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_tenure=True,
                    controls_hours=True,
                    controls_occupation=True,
                    controls_industry=True,
                    controls_union=True,
                    controls_children_marital=True,
                    decomposition_reference="pooled",
                    source_type="replicated_original",
                    table_ref=f"Fortin (2019 CJE) Table A1 / Fig 7 Model 1 ({r_label}, {yr_ob} LFS)",
                    file_path=path_ob,
                    notes=(
                        f"Pooled Oaxaca-Blinder unexplained female-minus-male log real hourly wage gap in {r_label} "
                        f"({yr_ob} LFS; negated from male-minus-female {ob1.unexplained:+.4f}; raw gap={-ob1.raw_diff:+.4f}, "
                        f"industry sorting={-ind_exp:+.4f}, occupation sorting={-occ_exp:+.4f}, "
                        f"education={-ed_exp:+.4f}, job status={-wks_exp:+.4f})."
                    ),
                )
            )

            if yr_ob == 2015:
                records.append(
                    make_record(
                        estimate_id=f"w2b_fortin2019_tablea1_{yr_ob}_{r_slug}_m2_centiles_oaxaca",
                        study_id="fortin_2019_cje",
                        study_citation=FORTIN_CITATION,
                        publication_status="peer_reviewed",
                        estimand_family="log_wage_gap",
                        effect_size=-ob2.unexplained,
                        std_error=ob2.unexplained_se,
                        sample_size=ob2.n_total,
                        year_start=yr_ob,
                        year_end=yr_ob,
                        pay_concept="hourly_log_wage",
                        controls_education=True,
                        controls_potential_exp=True,
                        controls_tenure=True,
                        controls_hours=True,
                        controls_occupation=True,
                        controls_industry=True,
                        controls_union=True,
                        controls_children_marital=True,
                        decomposition_reference="pooled",
                        source_type="replicated_original",
                        table_ref=f"Fortin (2019 CJE) Table A1 / Fig 7 Model 2 with centile groups ({r_label}, {yr_ob} LFS)",
                        file_path=path_ob,
                        notes=(
                            f"Pooled Oaxaca-Blinder unexplained female-minus-male log real hourly wage gap in {r_label} "
                            f"({yr_ob} LFS) adding Fortin top-centile indicators (P90-99, P99-99.9, Top 0.1%): "
                            f"unexplained={-ob2.unexplained:+.4f}, top-centile sorting={-cent_exp_m2:+.4f}."
                        ),
                    )
                )
    summary["fortin_table_a1_oaxaca"] = oaxaca_table_a1

    # 4. Firpo, Fortin & Lemieux (2009) Unconditional & Conditional Quantile RIF Regressions (p10, p50, p90, p99)
    rif_summary = []
    for yr in [2015, 2016, 2017]:
        df_y, path_y, has_occ = dfs[yr]
        sub_y = df_y.dropna(subset=["tenure_yrs"]).copy()
        fe_str = (
            "age_cat + educ_cat + mar_cat + prov + occ_cat + ind_cat"
            if has_occ
            else "age_cat + educ_cat + mar_cat + prov + ind_cat"
        )
        for tau, p_lbl in [(0.10, "p10"), (0.50, "p50"), (0.90, "p90"), (0.99, "p99")]:
            col_rif = f"rif_{p_lbl}"
            sub_y[col_rif] = rif_quantile(sub_y["lwage"], tau, weights=sub_y["fweight"])

            b_unc, se_unc, n_unc = run_feols_female(f"{col_rif} ~ female", sub_y)
            b_ctl, se_ctl, n_ctl = run_feols_female(
                f"{col_rif} ~ female + union_cov + public_sec + tenure_yrs + partt | {fe_str}",
                sub_y,
            )

            rif_summary.append(
                {
                    "year": yr,
                    "quantile": p_lbl,
                    "has_occupation_fe": has_occ,
                    "unconditional_gap_fm": round(b_unc, 4),
                    "unconditional_se": round(se_unc, 4),
                    "controlled_gap_fm": round(b_ctl, 4),
                    "controlled_se": round(se_ctl, 4),
                    "n": n_ctl,
                }
            )

            records.append(
                make_record(
                    estimate_id=f"w2b_fortin2019_rif_{yr}_{p_lbl}_unconditional",
                    study_id="fortin_2019_cje",
                    study_citation=FORTIN_CITATION,
                    publication_status="peer_reviewed",
                    estimand_family="quantile_log_wage_gap",
                    effect_size=b_unc,
                    std_error=se_unc,
                    sample_size=n_unc,
                    year_start=yr,
                    year_end=yr,
                    pay_concept=f"hourly_log_wage_rif_{p_lbl}",
                    controls_education=False,
                    controls_potential_exp=False,
                    controls_tenure=False,
                    controls_hours=False,
                    controls_occupation=False,
                    controls_industry=False,
                    controls_union=False,
                    controls_children_marital=False,
                    decomposition_reference=None,
                    source_type="replicated_original",
                    table_ref=f"FFL Unconditional Quantile RIF Regression ({p_lbl.upper()}, Canada {yr} LFS)",
                    file_path=path_y,
                    notes=(
                        f"Unconditional Firpo-Fortin-Lemieux RIF log real hourly wage gap at {p_lbl.upper()} "
                        f"(tau={tau:.2f}) in {yr} Canadian LFS (ages 25-64, survey-weighted WLS with HC1 robust SE)."
                    ),
                )
            )

            if has_occ:
                records.append(
                    make_record(
                        estimate_id=f"w2b_fortin2019_rif_{yr}_{p_lbl}_controlled",
                        study_id="fortin_2019_cje",
                        study_citation=FORTIN_CITATION,
                        publication_status="peer_reviewed",
                        estimand_family="quantile_log_wage_gap",
                        effect_size=b_ctl,
                        std_error=se_ctl,
                        sample_size=n_ctl,
                        year_start=yr,
                        year_end=yr,
                        pay_concept=f"hourly_log_wage_rif_{p_lbl}",
                        controls_education=True,
                        controls_potential_exp=True,
                        controls_tenure=True,
                        controls_hours=True,
                        controls_occupation=True,
                        controls_industry=True,
                        controls_union=True,
                        controls_children_marital=True,
                        decomposition_reference="pooled",
                        source_type="replicated_original",
                        table_ref=f"FFL Conditional Quantile RIF Regression ({p_lbl.upper()}, Canada {yr} LFS)",
                        file_path=path_y,
                        notes=(
                            f"Conditional FFL RIF log real hourly wage gap at {p_lbl.upper()} (tau={tau:.2f}) "
                            f"in {yr} Canadian LFS controlling for age, education, marital status, province, "
                            "detailed occupation & industry FE, union coverage, public sector, tenure, and part-time status."
                        ),
                    )
                )
    summary["rif_quantiles"] = rif_summary

    # 5. 4-Step Harmonized National Canadian LFS Specification Ladder (2015, 2016, 2017)
    nat_ladder = []
    for yr in [2015, 2016, 2017]:
        df_y, path_y, has_occ = dfs[yr]
        sub_y = df_y.dropna(subset=["tenure_yrs"]).copy()
        cit_harm = f"Harmonized Canadian LFS {yr} replication (4-step Fortin specification ladder)"
        fe_s3 = (
            "age_cat + educ_cat + mar_cat + prov + occ_cat + ind_cat"
            if has_occ
            else "age_cat + educ_cat + mar_cat + prov + ind_cat"
        )
        ob_cats = (
            ["age_cat", "educ_cat", "mar_cat", "prov", "occ_cat", "ind_cat"]
            if has_occ
            else ["age_cat", "educ_cat", "mar_cat", "prov", "ind_cat"]
        )

        s1_b, s1_se, n_obs = run_feols_female("lwage ~ female", sub_y)
        s2_b, s2_se, _ = run_feols_female(
            "lwage ~ female | age_cat + educ_cat + mar_cat + prov", sub_y
        )
        s3_b, s3_se, _ = run_feols_female(f"lwage ~ female | {fe_s3}", sub_y)
        s4_b, s4_se, _ = run_feols_female(
            f"lwage ~ female + union_cov + public_sec + tenure_yrs + fulltime | {fe_s3}",
            sub_y,
        )

        mat_ob, covs_ob = build_dummy_matrix(
            sub_y, ob_cats, ["union_cov", "public_sec", "tenure_yrs", "fulltime"]
        )
        ob_res = oaxaca_blinder(
            mat_ob,
            outcome="lwage",
            group_col="female",
            covariates=covs_ob,
            group_a_val=0.0,
            group_b_val=1.0,
            reference="group_a",
            weight_col="fweight",
        )

        nat_ladder.append(
            {
                "year": yr,
                "n": n_obs,
                "has_occupation_fe": has_occ,
                "step1_raw": round(s1_b, 4),
                "step2_humcap_prov": round(s2_b, 4),
                "step3_occ_ind": round(s3_b, 4),
                "step4_full_inst_feols": round(s4_b, 4),
                "step4_oaxaca_male_ref_unexp": round(-ob_res.unexplained, 4),
            }
        )

        occ_note = (
            ""
            if has_occ
            else " (18-category NAICS industry FE only; occupation unpopulated in 2016 extract)"
        )
        step_defs = [
            (
                "step1_raw",
                s1_b,
                s1_se,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                None,
                "Step 1 raw survey-weighted log real hourly wage gap",
            ),
            (
                "step2_humcap_prov",
                s2_b,
                s2_se,
                True,
                True,
                False,
                False,
                False,
                False,
                False,
                True,
                "pooled",
                "Step 2 + age, education, marital status, and province FE",
            ),
            (
                "step3_occ_ind",
                s3_b,
                s3_se,
                True,
                True,
                False,
                False,
                has_occ,
                True,
                False,
                True,
                "pooled",
                f"Step 3 + sector sorting FE{occ_note}",
            ),
            (
                "step4_full_inst",
                s4_b,
                s4_se,
                True,
                True,
                True,
                True,
                has_occ,
                True,
                True,
                True,
                "pooled",
                f"Step 4 + union coverage, public sector, job tenure, and full-time indicator{occ_note}",
            ),
            (
                "step4_oaxaca_male_ref",
                -ob_res.unexplained,
                ob_res.unexplained_se,
                True,
                True,
                True,
                True,
                has_occ,
                True,
                True,
                True,
                "male",
                f"Step 4 Oaxaca-Blinder unexplained log hourly wage gap using male reference slopes{occ_note}",
            ),
        ]
        for (
            slug_s,
            b_val,
            se_val,
            c_ed,
            c_exp,
            c_ten,
            c_hr,
            c_occ,
            c_ind,
            c_un,
            c_mar,
            d_ref,
            desc_s,
        ) in step_defs:
            records.append(
                make_record(
                    estimate_id=f"w2b_can_lfs_{yr}_{slug_s}",
                    study_id="fortin_2019_cje",
                    study_citation=cit_harm,
                    publication_status="harmonized_replication",
                    estimand_family="log_wage_gap",
                    effect_size=b_val,
                    std_error=se_val,
                    sample_size=n_obs,
                    year_start=yr,
                    year_end=yr,
                    pay_concept="hourly_log_wage",
                    controls_education=c_ed,
                    controls_potential_exp=c_exp,
                    controls_tenure=c_ten,
                    controls_hours=c_hr,
                    controls_occupation=c_occ,
                    controls_industry=c_ind,
                    controls_union=c_un,
                    controls_children_marital=c_mar,
                    decomposition_reference=d_ref,
                    source_type="replicated_harmonized",
                    table_ref=f"replications/fortin_2019_cje/harness/run_replication.py (Canada {yr} {slug_s})",
                    file_path=path_y,
                    notes=f"{desc_s} on {yr} Canadian LFS paid employees aged 25-64 (HC1 robust SE).",
                )
            )
    summary["national_ladder_2015_2017"] = nat_ladder

    # 6. Provincial Resource-Boom (AB, SK, NL) vs Non-Resource (ON, QC, BC) 4-Step Ladder on 2015 & 2017 (full occ + ind FE!)
    schirle_cit = (
        "Harmonized Canadian LFS provincial replication of Schirle (2015, Canadian Public Policy), "
        "'The Gender Wage Gap in the Canadian Provinces, 1997-2014' (resource-boom vs non-resource provinces)."
    )
    prov_ladder_summary = []
    for yr_p in [2015, 2017]:
        df_p_all, path_p, _ = dfs[yr_p]
        for p_code in [48, 47, 10, 35, 24, 59]:
            p_slug, p_name, is_res = PROV_MAP[p_code]
            p_df = df_p_all[df_p_all["prov"] == p_code].dropna(subset=["tenure_yrs"]).copy()
            s1_b, s1_se, n_p = run_feols_female("lwage ~ female", p_df)
            s2_b, s2_se, _ = run_feols_female("lwage ~ female | age_cat + educ_cat + mar_cat", p_df)
            s3_b, s3_se, _ = run_feols_female(
                "lwage ~ female | age_cat + educ_cat + mar_cat + occ_cat + ind_cat", p_df
            )
            s4_b, s4_se, _ = run_feols_female(
                "lwage ~ female + union_cov + public_sec + tenure_yrs + fulltime | age_cat + educ_cat + mar_cat + occ_cat + ind_cat",
                p_df,
            )

            mat_p, covs_p = build_dummy_matrix(
                p_df,
                ["age_cat", "educ_cat", "mar_cat", "occ_cat", "ind_cat"],
                ["union_cov", "public_sec", "tenure_yrs", "fulltime"],
            )
            ob_p = oaxaca_blinder(
                mat_p,
                outcome="lwage",
                group_col="female",
                covariates=covs_p,
                group_a_val=0.0,
                group_b_val=1.0,
                reference="pooled",
                weight_col="fweight",
            )
            ind_p = -sum(v for k, v in ob_p.covariate_explained.items() if k.startswith("ind_cat_"))
            occ_p = -sum(v for k, v in ob_p.covariate_explained.items() if k.startswith("occ_cat_"))

            prov_ladder_summary.append(
                {
                    "year": yr_p,
                    "prov_code": p_code,
                    "province": p_name,
                    "resource_province": is_res,
                    "n": n_p,
                    "step1_raw": round(s1_b, 4),
                    "step2_humcap": round(s2_b, 4),
                    "step3_occ_ind": round(s3_b, 4),
                    "step4_full": round(s4_b, 4),
                    "oaxaca_industry_sorting_fm": round(ind_p, 4),
                    "oaxaca_occupation_sorting_fm": round(occ_p, 4),
                }
            )

            res_tag = (
                "resource-intensive province" if is_res else "diversified non-resource province"
            )
            steps_to_emit = (
                [
                    (
                        "step1_raw",
                        s1_b,
                        s1_se,
                        False,
                        False,
                        False,
                        False,
                        False,
                        False,
                        False,
                        False,
                        None,
                        "Step 1 raw log hourly wage gap",
                    ),
                    (
                        "step2_humcap",
                        s2_b,
                        s2_se,
                        True,
                        True,
                        False,
                        False,
                        False,
                        False,
                        False,
                        True,
                        "pooled",
                        "Step 2 + age, education, marital status FE",
                    ),
                    (
                        "step3_occ_ind",
                        s3_b,
                        s3_se,
                        True,
                        True,
                        False,
                        False,
                        True,
                        True,
                        False,
                        True,
                        "pooled",
                        "Step 3 + detailed occupation and industry FE",
                    ),
                    (
                        "step4_full_inst",
                        s4_b,
                        s4_se,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        "pooled",
                        f"Step 4 full specification (Oaxaca industry sorting={ind_p:+.4f}, occupation sorting={occ_p:+.4f})",
                    ),
                ]
                if yr_p == 2017
                else [
                    (
                        "step1_raw",
                        s1_b,
                        s1_se,
                        False,
                        False,
                        False,
                        False,
                        False,
                        False,
                        False,
                        False,
                        None,
                        "Step 1 raw log hourly wage gap",
                    ),
                    (
                        "step4_full_inst",
                        s4_b,
                        s4_se,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                        "pooled",
                        f"Step 4 full specification (Oaxaca industry sorting={ind_p:+.4f}, occupation sorting={occ_p:+.4f})",
                    ),
                ]
            )
            for (
                slug_s,
                b_val,
                se_val,
                c_ed,
                c_exp,
                c_ten,
                c_hr,
                c_occ,
                c_ind,
                c_un,
                c_mar,
                d_ref,
                desc_s,
            ) in steps_to_emit:
                records.append(
                    make_record(
                        estimate_id=f"w2b_schirle_lfs{yr_p}_{p_slug}_{slug_s}",
                        study_id="schirle_2015_cpp",
                        study_citation=schirle_cit,
                        publication_status="harmonized_replication",
                        estimand_family="log_wage_gap",
                        effect_size=b_val,
                        std_error=se_val,
                        sample_size=n_p,
                        year_start=yr_p,
                        year_end=yr_p,
                        pay_concept="hourly_log_wage",
                        controls_education=c_ed,
                        controls_potential_exp=c_exp,
                        controls_tenure=c_ten,
                        controls_hours=c_hr,
                        controls_occupation=c_occ,
                        controls_industry=c_ind,
                        controls_union=c_un,
                        controls_children_marital=c_mar,
                        decomposition_reference=d_ref,
                        source_type="replicated_harmonized",
                        table_ref=f"replications/fortin_2019_cje/harness/run_replication.py ({p_name} {yr_p} {slug_s})",
                        file_path=path_p,
                        notes=f"{p_name} ({res_tag}): {desc_s} on {yr_p} Canadian LFS paid employees aged 25-64.",
                    )
                )
    summary["provincial_resource_vs_nonresource_ladder"] = prov_ladder_summary

    # 7. Baker & Drolet (2010, CPP) Test: Full-Time Hourly Wage Gap vs Full-Time Weekly Earnings Gap (2015 & 2017, full occ+ind!)
    bd_cit = (
        "Harmonized Canadian LFS replication of Baker and Drolet (2010, Canadian Public Policy), "
        "'A New View of the Male/Female Pay Gap' (full-time hourly wage vs weekly earnings)."
    )
    bd_summary = []
    for yr in [2015, 2017]:
        df_y, path_y, _ = dfs[yr]
        ft = df_y[(df_y["fulltime"] == 1.0) & df_y["tenure_yrs"].notna()].copy()
        hr_raw, hr_raw_se, n_ft = run_feols_female("lwage ~ female", ft)
        hr_ctl, hr_ctl_se, _ = run_feols_female(
            "lwage ~ female + union_cov + public_sec + tenure_yrs | age_cat + educ_cat + mar_cat + prov + occ_cat + ind_cat",
            ft,
        )
        wk_raw, wk_raw_se, _ = run_feols_female("lweekly ~ female", ft)
        wk_ctl, wk_ctl_se, _ = run_feols_female(
            "lweekly ~ female + union_cov + public_sec + tenure_yrs | age_cat + educ_cat + mar_cat + prov + occ_cat + ind_cat",
            ft,
        )
        bd_summary.append(
            {
                "year": yr,
                "n_fulltime": n_ft,
                "ft_hourly_raw": round(hr_raw, 4),
                "ft_hourly_controlled": round(hr_ctl, 4),
                "ft_weekly_raw": round(wk_raw, 4),
                "ft_weekly_controlled": round(wk_ctl, 4),
                "within_ft_hours_wedge_raw": round(wk_raw - hr_raw, 4),
            }
        )

        for slug_s, b_val, se_val, concept, c_all, desc_s in [
            (
                "ft_hourly_raw",
                hr_raw,
                hr_raw_se,
                "hourly_log_wage",
                False,
                "Full-time (>=30 hrs/wk) raw log hourly wage gap",
            ),
            (
                "ft_hourly_controlled",
                hr_ctl,
                hr_ctl_se,
                "hourly_log_wage",
                True,
                "Full-time (>=30 hrs/wk) controlled log hourly wage gap (with detailed occupation & industry FE)",
            ),
            (
                "ft_weekly_raw",
                wk_raw,
                wk_raw_se,
                "weekly_log_earnings",
                False,
                "Full-time (>=30 hrs/wk) raw log weekly earnings gap (captures within-FT hours differential)",
            ),
            (
                "ft_weekly_controlled",
                wk_ctl,
                wk_ctl_se,
                "weekly_log_earnings",
                True,
                "Full-time (>=30 hrs/wk) controlled log weekly earnings gap (with detailed occupation & industry FE)",
            ),
        ]:
            records.append(
                make_record(
                    estimate_id=f"w2b_baker_drolet_lfs{yr}_{slug_s}",
                    study_id="baker_drolet_2010_cpp",
                    study_citation=bd_cit,
                    publication_status="harmonized_replication",
                    estimand_family="log_wage_gap",
                    effect_size=b_val,
                    std_error=se_val,
                    sample_size=n_ft,
                    year_start=yr,
                    year_end=yr,
                    pay_concept=concept,
                    controls_education=c_all,
                    controls_potential_exp=c_all,
                    controls_tenure=c_all,
                    controls_hours=True,
                    controls_occupation=c_all,
                    controls_industry=c_all,
                    controls_union=c_all,
                    controls_children_marital=c_all,
                    decomposition_reference="pooled" if c_all else None,
                    source_type="replicated_harmonized",
                    table_ref=f"replications/fortin_2019_cje/harness/run_replication.py (Baker-Drolet {yr} {slug_s})",
                    file_path=path_y,
                    notes=f"{desc_s} on {yr} Canadian LFS full-time paid employees aged 25-64.",
                )
            )
    summary["baker_drolet_fulltime_hourly_vs_weekly"] = bd_summary

    OUT_JSON.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Fortin 2019 & Canadian LFS replication complete: {len(records)} EstimateRecord rows written to {OUT_JSON}"
    )


if __name__ == "__main__":
    main()
