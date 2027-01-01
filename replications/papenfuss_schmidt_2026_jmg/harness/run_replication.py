"""Papenfuss & Schmidt (2026, JMG) Executive Gender Pay Gap Replication Harness.

Reads `01a_analysis_dataset.xlsx` natively with full IEEE-754 precision via stdlib XML,
executes R 4.5.1 multilevel mixed-effects (`nlme::lme`) matching `03_analysis_code.do`
Table 3 (Models 2-5) and Table 4 (Model 9), and runs harmonized Python `pyfixest.feols`
specifications (raw, Year+City FE, human-capital controls, full governance controls,
and within-enterprise `GovernmentownedenterpriseID` FE, clustered at enterprise level).
"""

from __future__ import annotations

import json
import re
import subprocess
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
    / "papenfuss_schmidt_2026_jmg"
    / "upstream"
    / "extracted"
    / "01_Data"
    / "01a_analysis_dataset.xlsx"
)
HARNESS_DIR = Path(__file__).resolve().parent
R_SCRIPT = HARNESS_DIR / "run_mixed_models.R"
R_JSON = HARNESS_DIR / "r_mixed_results.json"
OUT_PATH = HARNESS_DIR / "results.json"
RSCRIPT_EXE = Path(r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe")


def read_xlsx_first_sheet(path: Path) -> pd.DataFrame:
    """Pure-Python stdlib .xlsx reader returning full-precision numeric values."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        sheet_root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))

    def col_idx(cell_ref: str) -> int:
        letters = re.match(r"([A-Z]+)", cell_ref).group(1)
        idx = 0
        for ch in letters:
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
        return idx - 1

    rows_parsed: list[list[Any]] = []
    max_col = 0
    for row_el in sheet_root.findall(".//m:sheetData/m:row", ns):
        row_dict: dict[int, Any] = {}
        for c_el in row_el.findall("m:c", ns):
            ref = c_el.attrib.get("r", "A1")
            c_i = col_idx(ref)
            max_col = max(max_col, c_i)
            ctype = c_el.attrib.get("t", "")
            v_el = c_el.find("m:v", ns)
            if v_el is None or v_el.text is None:
                val = None
            elif ctype == "s":
                val = shared[int(v_el.text)]
            else:
                txt = v_el.text
                try:
                    val = float(txt)
                except ValueError:
                    val = txt
            row_dict[c_i] = val
        rows_parsed.append([row_dict.get(i) for i in range(max_col + 1)])

    header = [
        re.sub(r"[^A-Za-z0-9]", "", str(h or f"col{i}")) for i, h in enumerate(rows_parsed[0])
    ]
    return pd.DataFrame(rows_parsed[1:], columns=header)


def extract_pf(fit: Any, term: str) -> dict[str, Any]:
    return {
        "coef": float(fit.coef()[term]),
        "se": float(fit.se()[term]),
        "n": int(fit._N),
    }


def main() -> None:
    subprocess.run([str(RSCRIPT_EXE), str(R_SCRIPT)], check=True)
    r_res = json.loads(R_JSON.read_text(encoding="utf-8"))

    raw = read_xlsx_first_sheet(XLSX_PATH)
    df = pd.DataFrame(
        {
            "city_id": raw["CityID"].astype("Int64").astype(str),
            "goe_id": raw["GovernmentownedenterpriseID"].astype("Int64").astype(str),
            "year": raw["Year"].astype("Int64").astype(str),
            "year_int": raw["Year"].astype(int),
            "ed_id": raw["ExecutivedirectorID"].astype("Int64").astype(str),
            "log_pay": pd.to_numeric(raw["Executivedirectorpaylevellogarithm"], errors="coerce"),
            "female_ed": pd.to_numeric(raw["Femaleexecutivedirector"], errors="coerce"),
            "age": pd.to_numeric(raw["Executivedirectorageinyears"], errors="coerce"),
            "age_sq": pd.to_numeric(raw["Executivedirectoragesquared"], errors="coerce"),
            "tenure": pd.to_numeric(raw["Executivedirectortenureinyears"], errors="coerce"),
            "internal": pd.to_numeric(raw["Executivedirectorinternal"], errors="coerce"),
            "phd": pd.to_numeric(raw["Executivedirectordoctoraldegree"], errors="coerce"),
            "politic": pd.to_numeric(raw["Executivedirectorpoliticization"], errors="coerce"),
            "ceo": pd.to_numeric(raw["Chiefexecutiveofficer"], errors="coerce"),
            "market_goe": pd.to_numeric(
                raw["Marketproducinggovernmentownedenterprise"], errors="coerce"
            ),
            "city_share": pd.to_numeric(raw["Cityownershipsharesin"], errors="coerce"),
            "priv_share": pd.to_numeric(raw["Privateshareholder"], errors="coerce"),
            "ind_share": pd.to_numeric(raw["Indirectsharehoding"], errors="coerce"),
            "pub_legal": pd.to_numeric(raw["Publiclegalform"], errors="coerce"),
            "log_assets": pd.to_numeric(raw["Balancesheettotallogarithm"], errors="coerce"),
            "industry": raw["Publicserviceindustries"].astype("Int64").astype(str),
            "female_chair": pd.to_numeric(raw["Femaleboardchair"], errors="coerce"),
        }
    )

    year_min, year_max = int(df["year_int"].min()), int(df["year_int"].max())

    # Harmonized pyfixest specification ladder (clustered by GovernmentownedenterpriseID)
    f_raw = pf.feols(
        "log_pay ~ female_ed",
        data=df.dropna(subset=["log_pay", "female_ed"]),
        vcov={"CRV1": "goe_id"},
    )
    f_m2 = pf.feols(
        "log_pay ~ female_ed | year + city_id",
        data=df.dropna(subset=["log_pay", "female_ed", "year", "city_id"]),
        vcov={"CRV1": "goe_id"},
    )
    f_m3 = pf.feols(
        "log_pay ~ female_ed + age + age_sq + tenure + internal + phd + politic + ceo | year + city_id",
        data=df.dropna(
            subset=[
                "log_pay",
                "female_ed",
                "age",
                "age_sq",
                "tenure",
                "internal",
                "phd",
                "politic",
                "ceo",
            ]
        ),
        vcov={"CRV1": "goe_id"},
    )
    d4 = df.dropna(
        subset=[
            "log_pay",
            "female_ed",
            "female_chair",
            "age",
            "age_sq",
            "tenure",
            "internal",
            "phd",
            "politic",
            "ceo",
            "market_goe",
            "city_share",
            "priv_share",
            "ind_share",
            "pub_legal",
            "log_assets",
            "industry",
        ]
    ).copy()
    d4["fem_x_chair"] = d4["female_ed"] * d4["female_chair"]

    f_m4 = pf.feols(
        "log_pay ~ female_ed + female_chair + age + age_sq + tenure + internal + phd + politic + ceo "
        "+ market_goe + city_share + priv_share + ind_share + pub_legal + log_assets | year + city_id + industry",
        data=d4,
        vcov={"CRV1": "goe_id"},
    )
    f_goe_fe = pf.feols(
        "log_pay ~ female_ed + female_chair + age + age_sq + tenure + internal + phd + politic + ceo "
        "+ log_assets | goe_id + year",
        data=d4,
        vcov={"CRV1": "goe_id"},
    )
    f_m5 = pf.feols(
        "log_pay ~ female_ed + female_chair + fem_x_chair + age + age_sq + tenure + internal + phd + politic + ceo "
        "+ market_goe + city_share + priv_share + ind_share + pub_legal + log_assets | year + city_id + industry",
        data=d4,
        vcov={"CRV1": "goe_id"},
    )

    results = {
        "sample_summary": {
            "total_rows": int(len(df)),
            "year_start": year_min,
            "year_end": year_max,
            "n_enterprises": int(df["goe_id"].nunique()),
            "n_executives": int(df["ed_id"].nunique()),
            "female_ed_share": float(df["female_ed"].mean()),
        },
        "r_multilevel_lme": r_res,
        "pyfixest_feols": {
            "step0_raw_ols": extract_pf(f_raw, "female_ed"),
            "model2_city_year_fe": extract_pf(f_m2, "female_ed"),
            "model3_human_capital_fe": extract_pf(f_m3, "female_ed"),
            "model4_full_controls_fe": extract_pf(f_m4, "female_ed"),
            "within_enterprise_goe_fe": extract_pf(f_goe_fe, "female_ed"),
            "model5_male_chair_fe": extract_pf(f_m5, "female_ed"),
            "model5_female_chair_interaction_fe": extract_pf(f_m5, "fem_x_chair"),
        },
    }

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote Papenfuss & Schmidt (2026) results to {OUT_PATH}")
    print("R multilevel lme:", json.dumps(r_res, indent=2))
    print("pyfixest feols:", json.dumps(results["pyfixest_feols"], indent=2))


if __name__ == "__main__":
    main()
