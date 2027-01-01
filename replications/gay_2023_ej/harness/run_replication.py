"""Victor Gay (2023, EJ) Intergenerational Transmission of WWI on Female Labour Harness.

1. Direct Python (`pyreadstat` + `pyfixest`) micro-panel replication on the bundled
   French departmental census panel (`flfp_01_46.dta` merged with `boehnke_gay_2022.dta`,
   87 French departments across 1901, 1906, 1911, 1921, 1926, 1931, 1936, and 1946):
   - Verifies Table 1 pre-war balance (1911 FLFP on WWI military death rate with military region FE).
   - Estimates difference-in-differences effect of WWI male military death rate (`deathrate * post_wwi`)
     on adult female labour force participation rate (`actpop_f / (prpop_f - prpop_f_0t14)`)
     with department and census-year fixed effects, clustered by department.
2. Direct file extraction of second-generation intergenerational estimates from the
   author-generated LaTeX output tables bundled in
   `upstream/extracted/3 Replication package/script/output/tables/gay_2023_table_3.tex`,
   `gay_2023_table_4.tex`, and `gay_2023_table_A2.tex` (where underlying 2005-2012 INSEE
   extended LFS microdata reside in CASD `4 Confidential data not for publication`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf
import pyreadstat

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = ROOT / "replications" / "gay_2023_ej" / "upstream" / "extracted" / "3 Replication package"
OUT_PATH = Path(__file__).resolve().parent / "results.json"


def parse_tex_first_row_coefs(tex_path: Path, row_prefix: str) -> dict[str, Any]:
    """Parse coefficient row, bracketed SE row, and Observations row from Gay (2023) LaTeX tables."""
    lines = tex_path.read_text(encoding="utf-8").splitlines()
    coefs: list[float] = []
    ses: list[float] = []
    nobs: list[int] = []

    for i, line in enumerate(lines):
        if line.strip().startswith(row_prefix):
            parts = line.split("&")[1:]
            for p in parts:
                m = re.search(r"(-?\d+\.\d+)", p)
                if m:
                    coefs.append(float(m.group(1)))
            if i + 1 < len(lines):
                se_parts = lines[i + 1].split("&")[1:]
                for sp in se_parts:
                    m = re.search(r"(\d+\.\d+)", sp)
                    if m:
                        ses.append(float(m.group(1)))
        if line.strip().startswith("Observations"):
            obs_parts = line.split("&")[1:]
            for op in obs_parts:
                cleaned = op.replace(",", "").strip()
                m = re.search(r"(\d+)", cleaned)
                if m:
                    nobs.append(int(m.group(1)))

    return {"file": tex_path.name, "coefs": coefs, "ses": ses, "nobs": nobs}


def main() -> None:
    flfp, _ = pyreadstat.read_dta(str(PKG_DIR / "raw_data" / "FLFP" / "flfp_01_46.dta"))
    hist, _ = pyreadstat.read_dta(str(PKG_DIR / "raw_data" / "HIST" / "boehnke_gay_2022.dta"))

    # Table 1 col 3 verification on boehnke_gay_2022.dta (87 departments)
    hist["regm_str"] = hist["regm"].astype(str)
    f_t1 = pf.feols(
        "deathrate ~ rural + sh_bindep + flfp + educ + tfr + wealth + height + pop + sh_m_ind + sh_lit + taxes | regm_str",
        data=hist,
        vcov="hetero",
    )

    # Harmonize department IDs and merge historical FLFP 1901-1946 with WWI deathrate
    hist["dep_str"] = hist["dep"].astype(str).str.strip().str.zfill(2)
    flfp["dep_str"] = flfp["dep_id"].astype(str).str.strip().str.zfill(2)
    for c in ["prpop_f", "prpop_f_0t14", "actpop_f"]:
        flfp[c] = pd.to_numeric(flfp[c], errors="coerce").astype(float)
    panel = flfp.merge(
        hist[["dep_str", "regm_str", "deathrate", "rural", "flfp"]], on="dep_str", how="inner"
    )
    panel["year_int"] = pd.to_numeric(panel["year"], errors="coerce").astype(int)
    panel["year_str"] = panel["year_int"].astype(str)
    panel["adult_fem_pop"] = panel["prpop_f"] - panel["prpop_f_0t14"]
    panel["flfp_rate"] = np.where(
        panel["adult_fem_pop"] > 0, panel["actpop_f"] / panel["adult_fem_pop"], np.nan
    ).astype(float)
    panel["post_wwi"] = (panel["year_int"] >= 1921).astype(float)
    panel["deathrate_x_post"] = panel["deathrate"].astype(float) * panel["post_wwi"]
    panel["reg_year_fe"] = panel["regm_str"] + "_" + panel["year_str"]

    sub_p = panel.dropna(subset=["flfp_rate", "deathrate_x_post"]).copy()
    f_did_base = pf.feols(
        "flfp_rate ~ deathrate_x_post | dep_str + year_str",
        data=sub_p,
        vcov={"CRV1": "dep_str"},
    )
    f_did_regyr = pf.feols(
        "flfp_rate ~ deathrate_x_post | dep_str + reg_year_fe",
        data=sub_p,
        vcov={"CRV1": "dep_str"},
    )

    # Parse bundled output tables for intergenerational transmission (Tables 3, 4, A2)
    t3 = parse_tex_first_row_coefs(
        PKG_DIR / "script" / "output" / "tables" / "gay_2023_table_3.tex",
        "Military death rate (mother)",
    )
    t4 = parse_tex_first_row_coefs(
        PKG_DIR / "script" / "output" / "tables" / "gay_2023_table_4.tex",
        "Military death rate (mother-in-law)",
    )
    ta2 = parse_tex_first_row_coefs(
        PKG_DIR / "script" / "output" / "tables" / "gay_2023_table_A2.tex",
        "Military death rate (mother)",
    )

    results: dict[str, Any] = {
        "first_gen_departmental_panel_1901_1946": {
            "prewar_balance_flfp_on_deathrate": {
                "coef": float(f_t1.coef()["flfp"]),
                "se": float(f_t1.se()["flfp"]),
                "n": int(f_t1._N),
            },
            "did_flfp_1901_1946_dep_year_fe": {
                "coef": float(f_did_base.coef()["deathrate_x_post"]),
                "se": float(f_did_base.se()["deathrate_x_post"]),
                "n": int(f_did_base._N),
                "n_departments": int(sub_p["dep_str"].nunique()),
            },
            "did_flfp_1901_1946_dep_regyear_fe": {
                "coef": float(f_did_regyr.coef()["deathrate_x_post"]),
                "se": float(f_did_regyr.se()["deathrate_x_post"]),
                "n": int(f_did_regyr._N),
                "n_departments": int(sub_p["dep_str"].nunique()),
            },
        },
        "second_gen_bundled_tables": {
            "table_3_daughter_employed": t3,
            "table_4_daughter_in_law_employed": t4,
            "table_A2_daughter_active": ta2,
        },
    }

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote Gay (2023, EJ) replication results to {OUT_PATH}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
