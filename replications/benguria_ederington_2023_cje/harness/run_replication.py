"""Benguria & Ederington (2023, CJE) Trade Shocks & Brazilian Gender Wage Gap Audit/Verification Harness.

Audits all 31 Stata scripts via `gpg.stata_tools.audit_study_stata_scripts` and executes
first-stage shift-share instrumental-variable regressions in `pyfixest.feols` on the bundled
auxiliary trade-exposure `.dta` files:
1. `Censo_2000_ISXD_Costa_et_al_2016.dta` (412 Brazilian microregions): regional Chinese import
   supply shock `IS_mt` and export demand shock `XD_mt` instrumented by `ivAutor_IS_mt` and `ivAutor_XD_mt`
   (first stage of `table_2.do` and `table_5.do`).
2. `trade exposure cnae_d3 NO_INST v1.dta` + `trade exposure cnae_d3 INST v1.dta` (98 3-digit CNAE
   industries): industry Chinese import penetration growth `D_BiCHN_1998_2010_DC_1998` instrumented
   by South American (`D_SAiCHN_1998_2010_DC_1998`) and Rest-of-World (`D_ROWiCHN_1998_2010_DC_1998`)
   Chinese import growth (first stage of longitudinal RAIS regressions in `tables_7_8_9.do`).

Note: Per upstream `readme.pdf` (page 1), second-stage wage regressions require external IBGE
Demographic Census (1991, 2000, 2010) extracts from PUC-Rio DATAZOOM and confidential linked RAIS
records under a Ministry of Labour data agreement, which are not redistributed in the Borealis archive.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyfixest as pf
import pyreadstat

from gpg.stata_tools import audit_study_stata_scripts

ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = ROOT / "replications" / "benguria_ederington_2023_cje"
EXT_DIR = STUDY_DIR / "upstream" / "extracted"
OUT_PATH = Path(__file__).resolve().parent / "results.json"


def main() -> None:
    audit = audit_study_stata_scripts(STUDY_DIR)

    # 1. Microregion trade shock first stage (412 Brazilian microregions, Costa et al. 2016 extract)
    censo, _ = pyreadstat.read_dta(str(EXT_DIR / "Censo_2000_ISXD_Costa_et_al_2016.dta"))
    fs_is = pf.feols("IS_mt ~ ivAutor_IS_mt + ivAutor_XD_mt", data=censo, vcov="hetero")
    fs_xd = pf.feols("XD_mt ~ ivAutor_IS_mt + ivAutor_XD_mt", data=censo, vcov="hetero")

    # 2. 3-digit CNAE manufacturing industry China import penetration first stage (98 industries)
    no_inst, _ = pyreadstat.read_dta(str(EXT_DIR / "trade exposure cnae_d3 NO_INST v1.dta"))
    inst, _ = pyreadstat.read_dta(str(EXT_DIR / "trade exposure cnae_d3 INST v1.dta"))
    ind = no_inst.merge(inst, left_on="cnae_d3", right_on="cnae_d3_inst", how="inner")

    fs_sa = pf.feols(
        "D_BiCHN_1998_2010_DC_1998 ~ D_SAiCHN_1998_2010_DC_1998 + L_IP_CHN_1998 + L_IP_ROW_1998",
        data=ind,
        vcov="hetero",
    )
    fs_row = pf.feols(
        "D_BiCHN_1998_2010_DC_1998 ~ D_ROWiCHN_1998_2010_DC_1998 + L_IP_CHN_1998 + L_IP_ROW_1998",
        data=ind,
        vcov="hetero",
    )

    results: dict[str, Any] = {
        "tier_classification": "tier2_public_microdata_rebuild_census_tier3_linked_rais",
        "missing_primary_microdata": [
            "IBGE Demographic Census 1991, 2000, 2010 (PUC-Rio DATAZOOM)",
            "Linked longitudinal RAIS 1998-2010 (Ministry of Labour confidentiality agreement)",
            "IBGE PME 2003-2005 (PUC-Rio DATAZOOM)",
        ],
        "stata_code_audit": {
            "do_files_scanned": audit["do_files_scanned"],
            "estimation_commands_found": audit["estimation_commands_found"],
            "macro_and_sample_rules_found": audit["macro_and_sample_rules_found"],
        },
        "verified_first_stage_instruments": {
            "microregion_IS_on_ivAutor_IS": {
                "coef": float(fs_is.coef()["ivAutor_IS_mt"]),
                "se": float(fs_is.se()["ivAutor_IS_mt"]),
                "t_stat": float(fs_is.tstat()["ivAutor_IS_mt"]),
                "n_microregions": int(fs_is._N),
            },
            "microregion_XD_on_ivAutor_XD": {
                "coef": float(fs_xd.coef()["ivAutor_XD_mt"]),
                "se": float(fs_xd.se()["ivAutor_XD_mt"]),
                "t_stat": float(fs_xd.tstat()["ivAutor_XD_mt"]),
                "n_microregions": int(fs_xd._N),
            },
            "cnae3_import_penetration_on_SA_instrument": {
                "coef": float(fs_sa.coef()["D_SAiCHN_1998_2010_DC_1998"]),
                "se": float(fs_sa.se()["D_SAiCHN_1998_2010_DC_1998"]),
                "t_stat": float(fs_sa.tstat()["D_SAiCHN_1998_2010_DC_1998"]),
                "n_industries": int(fs_sa._N),
            },
            "cnae3_import_penetration_on_ROW_instrument": {
                "coef": float(fs_row.coef()["D_ROWiCHN_1998_2010_DC_1998"]),
                "se": float(fs_row.se()["D_ROWiCHN_1998_2010_DC_1998"]),
                "t_stat": float(fs_row.tstat()["D_ROWiCHN_1998_2010_DC_1998"]),
                "n_industries": int(fs_row._N),
            },
        },
    }

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote Benguria & Ederington (2023) audit and first-stage verification to {OUT_PATH}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
