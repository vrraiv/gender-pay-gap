"""Doering, Doering, and Tilcsik (2023, Sociological Science) Survey Replication Harness.

Replicates Table 1 (p. 514), demographic benchmarks (p. 512), subgroup robustness checks
(p. 514), and Note 3 pre-pandemic (2019) vs. pandemic (2020) longitudinal comparisons (p. 526)
directly from the Borealis Dataverse CC0 microdata bundle:
`upstream/extracted/Ambiguous Incidents Survey_Soc Sci_Open_Short.xlsx` (N = 600 U.S.
college-educated professional women).

Uses Python's standard-library `zipfile` + `xml.etree.ElementTree` OOXML reader so the
harness runs deterministically without third-party Excel reader dependencies, paired with
`pyfixest` respondent-clustered fixed-effects models (`vcov={"CRV1": "resp_id"}`).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pyfixest as pf

ROOT = Path(__file__).resolve().parents[3]
XLSX_PATH = (
    ROOT
    / "replications"
    / "doering_doering_tilcsik_2023"
    / "upstream"
    / "extracted"
    / "Ambiguous Incidents Survey_Soc Sci_Open_Short.xlsx"
)
OUT_PATH = Path(__file__).resolve().parent / "results.json"

LIKERT_MAP: dict[str, int] = {
    "Never": 0,
    "One time": 1,
    "A few times": 2,
    "Often": 3,
    "Very often": 4,
}


def read_xlsx_stdlib(path: Path) -> pd.DataFrame:
    """Parse first worksheet of an OOXML .xlsx workbook using Python stdlib only."""
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.findall("a:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//a:t", ns)))
        wroot = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))

        def col_to_idx(cell_ref: str) -> int:
            letters = "".join(ch for ch in cell_ref if ch.isalpha())
            idx = 0
            for ch in letters:
                idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
            return idx - 1

        rows_data: list[dict[int, str | None]] = []
        max_col = 0
        for row in wroot.findall(".//a:sheetData/a:row", ns):
            rdict: dict[int, str | None] = {}
            for cell in row.findall("a:c", ns):
                cidx = col_to_idx(cell.attrib.get("r", "A1"))
                max_col = max(max_col, cidx + 1)
                ctype = cell.attrib.get("t", "")
                v_el = cell.find("a:v", ns)
                is_el = cell.find("a:is", ns)
                val: str | None = None
                if ctype == "s" and v_el is not None and v_el.text is not None:
                    val = shared[int(v_el.text)]
                elif ctype == "inlineStr" and is_el is not None:
                    val = "".join(t.text or "" for t in is_el.findall(".//a:t", ns))
                elif v_el is not None and v_el.text is not None:
                    val = v_el.text
                rdict[cidx] = val
            rows_data.append(rdict)

    matrix = [[r.get(i) for i in range(max_col)] for r in rows_data]
    headers = [str(h) if h is not None else f"col_{i}" for i, h in enumerate(matrix[0])]
    return pd.DataFrame(matrix[1:], columns=headers)


def fit_paired_diff(long_df: pd.DataFrame, outcome: str, rhs: str) -> dict[str, Any]:
    """Estimate within-woman FE model with respondent-clustered CRV1 standard errors."""
    fit = pf.feols(
        f"{outcome} ~ {rhs} | resp_id",
        data=long_df,
        vcov={"CRV1": "resp_id"},
    )
    term = rhs.split("+")[0].strip()
    return {
        "coef": float(fit.coef()[term]),
        "se": float(fit.se()[term]),
        "pval": float(fit.pvalue()[term]),
        "n_obs": int(fit._N),
        "n_women": int(long_df["resp_id"].nunique()),
    }


def main() -> None:
    df = read_xlsx_stdlib(XLSX_PATH)
    df["resp_id"] = [f"w_{i:04d}" for i in range(len(df))]

    # Clean covariates
    df["nonwhite"] = (df["race"] != "White/Caucasian").astype(float)
    df["conservative"] = (
        df["political_views"]
        .isin(["Slightly conservative", "Conservative", "Extremely conservative"])
        .astype(float)
    )
    df["male_colleagues"] = (
        df["gender_of_colleagues"].isin(["Only or mostly men", "Slightly more men"]).astype(float)
    )
    df["is_manager"] = (
        df["role_at_work"]
        .isin(["Upper management", "Middle management", "Junior management"])
        .astype(float)
    )
    df["grad_degree"] = (df["education"] != "Bachelor's degree (for example: BA, BS)").astype(float)
    df["has_children"] = (df["children"] != "0").astype(float)
    df["married_partnered"] = (
        df["marital_status"].isin(["Married", "Common-law marriage"]).astype(float)
    )

    # Verify Table 1 exact percentages (2019, N = 600)
    c_obv19 = "Obvious:frequency of incidents in 2019"
    c_amb19 = "Ambiguous:frequency of incidents in 2019"
    c_obv20 = "Obvious:frequency of incidents in 2020"
    c_amb20 = "Ambiguous:frequency of incidents in 2020"

    table1_2019: dict[str, dict[str, float]] = {}
    for label in ["Never", "One time", "A few times", "Often", "Very often"]:
        table1_2019[label] = {
            "obvious_pct": round(100.0 * float((df[c_obv19] == label).mean()), 2),
            "ambiguous_pct": round(100.0 * float((df[c_amb19] == label).mean()), 2),
        }

    # Build stacked panel (600 women x 2 types x 2 years = 2,400 observations)
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        for yr, col_obv, col_amb in [
            (2019, c_obv19, c_amb19),
            (2020, c_obv20, c_amb20),
        ]:
            for is_amb, raw_val in [(0, row[col_obv]), (1, row[col_amb])]:
                score = LIKERT_MAP[str(raw_val)]
                records.append(
                    {
                        "resp_id": row["resp_id"],
                        "year": yr,
                        "year_2020": float(yr == 2020),
                        "ambiguous": float(is_amb),
                        "amb_x_2020": float(is_amb == 1 and yr == 2020),
                        "likert_score": float(score),
                        "any_incident": float(score >= 1),
                        "frequent_incident": float(score >= 3),
                        "nonwhite": row["nonwhite"],
                        "conservative": row["conservative"],
                        "male_colleagues": row["male_colleagues"],
                        "is_manager": row["is_manager"],
                        "grad_degree": row["grad_degree"],
                        "has_children": row["has_children"],
                        "married_partnered": row["married_partnered"],
                    }
                )
    panel = pd.DataFrame(records)

    p2019 = panel[panel["year"] == 2019].copy()
    p2020 = panel[panel["year"] == 2020].copy()
    p_obv = panel[panel["ambiguous"] == 0].copy()
    p_amb = panel[panel["ambiguous"] == 1].copy()

    # Cross-sectional workplace colleague composition regressions (2019, N = 600 women)
    w2019_amb = p2019[p2019["ambiguous"] == 1].copy()
    w2019_obv = p2019[p2019["ambiguous"] == 0].copy()
    fit_mc_amb_raw = pf.feols("any_incident ~ male_colleagues", data=w2019_amb, vcov="hetero")
    fit_mc_amb_ctrl = pf.feols(
        "any_incident ~ male_colleagues + grad_degree + nonwhite + has_children + married_partnered + is_manager",
        data=w2019_amb,
        vcov="hetero",
    )
    fit_mc_obv_raw = pf.feols("any_incident ~ male_colleagues", data=w2019_obv, vcov="hetero")
    fit_mc_obv_ctrl = pf.feols(
        "any_incident ~ male_colleagues + grad_degree + nonwhite + has_children + married_partnered + is_manager",
        data=w2019_obv,
        vcov="hetero",
    )

    # Pooled 2019-2020 DiD (ambiguous x year_2020 with woman FE)
    fit_did = pf.feols(
        "any_incident ~ amb_x_2020 + ambiguous + year_2020 | resp_id",
        data=panel,
        vcov={"CRV1": "resp_id"},
    )

    results: dict[str, Any] = {
        "sample_demographics": {
            "n_women": int(len(df)),
            "nonwhite_share": float(df["nonwhite"].mean()),
            "conservative_share": float(df["conservative"].mean()),
            "n_states": int(df["location: state"].nunique()),
            "male_colleagues_share": float(df["male_colleagues"].mean()),
            "manager_share": float(df["is_manager"].mean()),
        },
        "table1_2019_verification": table1_2019,
        "means_by_year_and_type": {
            "2019_obvious_any": float(w2019_obv["any_incident"].mean()),
            "2019_ambiguous_any": float(w2019_amb["any_incident"].mean()),
            "2019_obvious_frequent": float(w2019_obv["frequent_incident"].mean()),
            "2019_ambiguous_frequent": float(w2019_amb["frequent_incident"].mean()),
            "2019_obvious_likert": float(w2019_obv["likert_score"].mean()),
            "2019_ambiguous_likert": float(w2019_amb["likert_score"].mean()),
            "2020_obvious_any": float(p2020[p2020["ambiguous"] == 0]["any_incident"].mean()),
            "2020_ambiguous_any": float(p2020[p2020["ambiguous"] == 1]["any_incident"].mean()),
        },
        "within_woman_2019_ambiguous_minus_obvious": {
            "any_incident": fit_paired_diff(p2019, "any_incident", "ambiguous"),
            "frequent_incident": fit_paired_diff(p2019, "frequent_incident", "ambiguous"),
            "likert_score_0to4": fit_paired_diff(p2019, "likert_score", "ambiguous"),
            "any_incident_male_colleagues_subsample": fit_paired_diff(
                p2019[p2019["male_colleagues"] == 1], "any_incident", "ambiguous"
            ),
            "any_incident_nonwhite_subsample": fit_paired_diff(
                p2019[p2019["nonwhite"] == 1], "any_incident", "ambiguous"
            ),
            "any_incident_managers_subsample": fit_paired_diff(
                p2019[p2019["is_manager"] == 1], "any_incident", "ambiguous"
            ),
        },
        "within_woman_2020_pandemic_shifts": {
            "2020_ambiguous_minus_obvious_any": fit_paired_diff(p2020, "any_incident", "ambiguous"),
            "obvious_2020_minus_2019_any": fit_paired_diff(p_obv, "any_incident", "year_2020"),
            "ambiguous_2020_minus_2019_any": fit_paired_diff(p_amb, "any_incident", "year_2020"),
            "did_ambiguous_x_2020_any": {
                "coef": float(fit_did.coef()["amb_x_2020"]),
                "se": float(fit_did.se()["amb_x_2020"]),
                "pval": float(fit_did.pvalue()["amb_x_2020"]),
                "n_obs": int(fit_did._N),
                "n_women": int(panel["resp_id"].nunique()),
            },
        },
        "male_dominated_workplace_gradients_2019": {
            "ambiguous_any_raw": {
                "coef": float(fit_mc_amb_raw.coef()["male_colleagues"]),
                "se": float(fit_mc_amb_raw.se()["male_colleagues"]),
                "n_obs": int(fit_mc_amb_raw._N),
            },
            "ambiguous_any_controlled": {
                "coef": float(fit_mc_amb_ctrl.coef()["male_colleagues"]),
                "se": float(fit_mc_amb_ctrl.se()["male_colleagues"]),
                "n_obs": int(fit_mc_amb_ctrl._N),
            },
            "obvious_any_raw": {
                "coef": float(fit_mc_obv_raw.coef()["male_colleagues"]),
                "se": float(fit_mc_obv_raw.se()["male_colleagues"]),
                "n_obs": int(fit_mc_obv_raw._N),
            },
            "obvious_any_controlled": {
                "coef": float(fit_mc_obv_ctrl.coef()["male_colleagues"]),
                "se": float(fit_mc_obv_ctrl.se()["male_colleagues"]),
                "n_obs": int(fit_mc_obv_ctrl._N),
            },
        },
    }

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote Doering, Doering & Tilcsik (2023) replication results to {OUT_PATH}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
