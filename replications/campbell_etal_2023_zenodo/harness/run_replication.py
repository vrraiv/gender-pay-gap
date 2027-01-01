"""Campbell, Badgett & Dalton-Quartz (2023) Beyond the Gender Binary Replication Harness.

Loads the bundled 48.1 MB `final.dta` (717,576 U.S. BRFSS respondents, 2014-2017)
via `pyreadstat` and replicates the Stata `reghdfe` benchmark specifications in
`pyfixest.feols` (`weights="_llcpwt"`, `vcov={"CRV1": "_psu"}`):
1. `4 - Benchmark identity.do`: Employment (`employed`), Labour Force Participation
   (`laborforce`), Unemployment (`unemployed`), and Household Poverty (`poverty`)
   gaps for Cisgender Women (`ciswomen`), Transgender Women (`m2f`), Transgender Men
   (`f2m`), and Gender-Nonconforming Respondents (`non`) relative to Cisgender Men (`cismen`),
   absorbing `$X` (`race + sexuality + age + marital + education + state + time + metro + numadult#cellphone`).
2. Unadjusted weighted gaps (`outcome ~ ciswomen + m2f + f2m + non`) for comparison.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyfixest as pf
import pyreadstat

ROOT = Path(__file__).resolve().parents[3]
DTA_PATH = (
    ROOT
    / "replications"
    / "campbell_etal_2023_zenodo"
    / "upstream"
    / "extracted"
    / "tcampbell3-Beyond-the-Gender-Binary-c65ae2d"
    / "data"
    / "final.dta"
)
OUT_PATH = Path(__file__).resolve().parent / "results.json"

GROUPS = ["ciswomen", "m2f", "f2m", "non"]
OUTCOMES = ["employed", "laborforce", "unemployed", "poverty"]
FE_COLS = ["race", "sexuality", "age", "marital", "education", "state", "time", "metro"]


def main() -> None:
    df, _ = pyreadstat.read_dta(str(DTA_PATH))
    df["_psu_str"] = df["_psu"].astype("Int64").astype(str)
    for g in ["cismen", *GROUPS]:
        df[g] = pd.to_numeric(df[g], errors="coerce").astype(float)
    for out_col in OUTCOMES:
        df[out_col] = pd.to_numeric(df[out_col], errors="coerce").astype(float)
    for col in FE_COLS:
        df[f"{col}_fe"] = df[col].astype("Int64").astype(str)
    df["numadult_cell_fe"] = (
        df["numadult"].astype("Int64").astype(str)
        + "_"
        + df["cellphone"].astype("Int64").astype(str)
    )

    fe_rhs = " + ".join([*(f"{c}_fe" for c in FE_COLS), "numadult_cell_fe"])
    results: dict[str, Any] = {
        "sample_summary": {
            "total_rows": int(len(df)),
            "year_start": int(df["year"].min()),
            "year_end": int(df["year"].max()),
            "group_counts": {g: int((df[g] == 1).sum()) for g in ["cismen", *GROUPS]},
        },
        "benchmark_identity_hdfe": {},
        "unadjusted_weighted": {},
    }

    for out_col in OUTCOMES:
        sub = df.dropna(
            subset=[out_col, "_llcpwt", "_psu", *GROUPS, *FE_COLS, "numadult", "cellphone"]
        ).copy()
        sub = sub[sub["_llcpwt"] > 0].copy()

        fit_raw = pf.feols(
            f"{out_col} ~ ciswomen + m2f + f2m + non",
            data=sub,
            weights="_llcpwt",
            vcov={"CRV1": "_psu_str"},
        )
        fit_fe = pf.feols(
            f"{out_col} ~ ciswomen + m2f + f2m + non | {fe_rhs}",
            data=sub,
            weights="_llcpwt",
            vcov={"CRV1": "_psu_str"},
        )

        results["unadjusted_weighted"][out_col] = {
            "n": int(fit_raw._N),
            **{g: {"coef": float(fit_raw.coef()[g]), "se": float(fit_raw.se()[g])} for g in GROUPS},
        }
        results["benchmark_identity_hdfe"][out_col] = {
            "n": int(fit_fe._N),
            **{g: {"coef": float(fit_fe.coef()[g]), "se": float(fit_fe.se()[g])} for g in GROUPS},
        }

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote Campbell et al. (2023) replication results to {OUT_PATH}")
    print(json.dumps(results["benchmark_identity_hdfe"], indent=2))


if __name__ == "__main__":
    main()
