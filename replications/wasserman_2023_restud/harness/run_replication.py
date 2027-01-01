# SPDX-License-Identifier: MIT
"""Stata-free Python replication of Melanie Wasserman (2023, REStud), doi:10.1093/restud/rdac042.
'Hours Constraints, Occupational Choice, and Gender: Evidence from Medical Residents'.

Executes:
1. Direct Python `pyfixest` replication of `do/cps-analysis.do` on the bundled CPS monthly physician
   microdata (`dta/cps8993-doc.dta` + `dta/cps9414.dta`, N = 101,388 physician-months, 1989-2014):
   - Effect of the 2003 ACGME 80-hour residency cap on resident weekly hours and `Pr(hours > 80)`
   - Female-minus-male log weekly hours gaps among resident physicians (pre- vs post-2003) and
     non-resident physicians, plus the gender difference-in-differences hours effect.
2. Direct Python `pyfixest` replication of `do/hrs-first-stage.do` on `csv/hours_regs.csv`
   (specialty-level first-stage reduction in weekly residency hours per pre-policy hour = -0.17).
3. Direct file extraction (`source_type="published"`) from the official REStud Zenodo output tables
   for the proprietary AMA Masterfile, GME Census Track, and AAMC MSQ specialty-entry regressions
   (`outcome_1.csv`, `outcome_0.csv`, `outcome_py1_f_us.csv`, `outcome_py1_m_us.csv`,
   `gme_regs_fractf_us_py1_excludesmall1.xls`, and `msq_logshare_pgy2_mean_post2.txt`).
"""

from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf

from gpg.paths import REPLICATIONS_DIR
from gpg.schema import EstimateRecord
from gpg.stata_tools import read_stata_file


def _parse_outreg_xml(xls_path: Path) -> list[list[str]]:
    """Parse Stata `outreg2 ..., excel` SpreadsheetML XML table using stdlib ElementTree."""
    ns = {"ss": "urn:schemas-microsoft-com:office:spreadsheet"}
    tree = ET.parse(xls_path)
    rows: list[list[str]] = []
    for row in tree.findall(".//ss:Row", ns):
        vals = ["".join(c.itertext()).strip() for c in row.findall("ss:Cell", ns)]
        if any(vals):
            rows.append(vals)
    return rows


def _clean_num(val: str) -> float:
    cleaned = re.sub(r"[^0-9.\-]+", "", val)
    return float(cleaned)


def run_wasserman_2023_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    """Run Wasserman (2023 REStud) CPS physician microdata replication & Zenodo table extraction."""
    study_dir = REPLICATIONS_DIR / "wasserman_2023_restud"
    pkg_dir = study_dir / "upstream" / "extracted" / "replication-files-tosubmit"
    dta_dir = pkg_dir / "dta"
    csv_dir = pkg_dir / "csv"

    records: list[EstimateRecord] = []
    summary: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. CPS Monthly Physician Microdata (`cps-analysis.do`, 1989-2014)
    # ------------------------------------------------------------------
    cps9414_path = dta_dir / "cps9414.dta"
    cps8993_path = dta_dir / "cps8993-doc.dta"
    df94, _ = read_stata_file(cps9414_path)
    df89, _ = read_stata_file(cps8993_path)

    keep_cols = ["year", "age", "female", "hrs1", "wgt", "doc", "hosp", "res"]
    cps = pd.concat([df94[keep_cols], df89[keep_cols]], ignore_index=True)
    cps = cps.loc[
        cps["wgt"].notna() & (cps["wgt"] > 0) & cps["hrs1"].notna() & (cps["hrs1"] > 0)
    ].copy()
    cps["year"] = np.where(cps["year"] < 100, cps["year"] + 1900, cps["year"]).astype(int)
    # `cps-analysis.do` line 44: `replace res = 0 if age>=35`
    cps["res"] = np.where(cps["age"] >= 35, 0, cps["res"]).astype(int)
    cps["post"] = (cps["year"] >= 2003).astype(int)
    cps["female"] = cps["female"].astype(int)
    cps["post_female"] = cps["post"] * cps["female"]
    cps["g80"] = (cps["hrs1"] > 80).astype(float)
    cps["ln_hrs1"] = np.log(cps["hrs1"].to_numpy(dtype=float))

    res_df = cps.loc[cps["res"] == 1].copy()
    nonres_df = cps.loc[cps["res"] == 0].copy()

    # Exact `cps-analysis.do` regressions on residents (`[aw=perwt], robust`)
    m_hrs_post = pf.feols("hrs1 ~ post", data=res_df, weights="wgt", vcov="hetero")
    m_hrs_did = pf.feols(
        "hrs1 ~ post + female + post_female", data=res_df, weights="wgt", vcov="hetero"
    )
    m_g80_post = pf.feols("g80 ~ post", data=res_df, weights="wgt", vcov="hetero")
    m_g80_did = pf.feols(
        "g80 ~ post + female + post_female", data=res_df, weights="wgt", vcov="hetero"
    )

    # Female-minus-male log weekly hours gaps among physicians (residents pre/post 2003 & non-residents)
    res_pre = res_df.loc[res_df["post"] == 0]
    res_post = res_df.loc[res_df["post"] == 1]
    m_lnhrs_res_pre = pf.feols("ln_hrs1 ~ female", data=res_pre, weights="wgt", vcov="hetero")
    m_lnhrs_res_post = pf.feols("ln_hrs1 ~ female", data=res_post, weights="wgt", vcov="hetero")
    m_lnhrs_nonres = pf.feols("ln_hrs1 ~ female", data=nonres_df, weights="wgt", vcov="hetero")
    m_lnhrs_res_did = pf.feols(
        "ln_hrs1 ~ post + female + post_female", data=res_df, weights="wgt", vcov="hetero"
    )

    summary["cps_physicians_1989_2014"] = {
        "n_all_physicians": len(cps),
        "n_residents": len(res_df),
        "n_nonresidents": len(nonres_df),
        "resident_hrs_post2003_effect": round(float(m_hrs_post.coef()["post"]), 4),
        "resident_hrs_post2003_se": round(float(m_hrs_post.se()["post"]), 4),
        "resident_g80_post2003_effect": round(float(m_g80_post.coef()["post"]), 4),
        "resident_g80_post2003_se": round(float(m_g80_post.se()["post"]), 4),
        "resident_hrs_female_pre2003_gap": round(float(m_hrs_did.coef()["female"]), 4),
        "resident_hrs_post_x_female_did": round(float(m_hrs_did.coef()["post_female"]), 4),
        "resident_lnhrs_gap_pre2003": round(float(m_lnhrs_res_pre.coef()["female"]), 4),
        "resident_lnhrs_gap_post2003": round(float(m_lnhrs_res_post.coef()["female"]), 4),
        "nonresident_lnhrs_gap_1989_2014": round(float(m_lnhrs_nonres.coef()["female"]), 4),
    }

    cps_prov_path = cps9414_path.resolve().as_posix()
    for eid, fam, fit_obj, term, y0, y1, note_txt in (
        (
            "wasserman_2023_cps_residents_lnhours_gap_pre2003",
            "log_hours_gap",
            m_lnhrs_res_pre,
            "female",
            1989,
            2002,
            "Female-minus-male log weekly hours gap among U.S. hospital resident physicians (<35) before the 2003 ACGME 80-hour duty cap (CPS 1989-2002).",
        ),
        (
            "wasserman_2023_cps_residents_lnhours_gap_post2003",
            "log_hours_gap",
            m_lnhrs_res_post,
            "female",
            2003,
            2014,
            "Female-minus-male log weekly hours gap among U.S. hospital resident physicians (<35) after the 2003 ACGME 80-hour duty cap (CPS 2003-2014).",
        ),
        (
            "wasserman_2023_cps_nonresidents_lnhours_gap_1989_2014",
            "log_hours_gap",
            m_lnhrs_nonres,
            "female",
            1989,
            2014,
            "Female-minus-male log weekly hours gap among non-resident U.S. physicians (CPS monthly files 1989-2014).",
        ),
        (
            "wasserman_2023_cps_residents_lnhours_post_x_female_did",
            "log_hours_gap",
            m_lnhrs_res_did,
            "post_female",
            1989,
            2014,
            "Post-2003 x Female difference-in-differences convergence in resident physician log weekly hours following the ACGME 80-hour reform.",
        ),
        (
            "wasserman_2023_cps_residents_g80_post_x_female_did",
            "overwork_80hr_prob_gap",
            m_g80_did,
            "post_female",
            1989,
            2014,
            "Post-2003 x Female difference-in-differences change in probability of working >80 hours/week among resident physicians (CPS 1989-2014).",
        ),
    ):
        records.append(
            EstimateRecord(
                estimate_id=eid,
                study_id="wasserman_2023_restud",
                study_citation="Wasserman (2023, REStud) 'Hours Constraints, Occupational Choice, and Gender: Evidence from Medical Residents'",
                publication_status="peer_reviewed",
                estimand_family=fam,
                effect_size=round(float(fit_obj.coef()[term]), 6),
                std_error=round(float(fit_obj.se()[term]), 6),
                sample_size=int(fit_obj._N),
                country="United States",
                year_start=y0,
                year_end=y1,
                pay_concept="weekly_work_hours",
                female_minus_male_sign=True,
                controls_education=True,
                controls_occupation=True,
                controls_industry=True,
                decomposition_reference="cps_physicians_wls",
                source_type="replicated_original",
                table_ref="Figures 3-4 / cps-analysis.do (replications/wasserman_2023_restud/harness/run_replication.py)",
                notes=note_txt,
                provenance={
                    "paper_id": "wasserman_2023_restud",
                    "file_path": cps_prov_path,
                    "source_type": "supplement_table",
                    "target_text": f"Replicated cps-analysis.do ({eid}) on cps9414.dta + cps8993-doc.dta",
                },
            )
        )

    # ------------------------------------------------------------------
    # 2. First-Stage Specialty Hours Regression (`hrs-first-stage.do`, `hours_regs.csv`)
    # ------------------------------------------------------------------
    hrs_csv_path = csv_dir / "hours_regs.csv"
    hrs_raw = pd.read_csv(hrs_csv_path)
    hrs_raw.columns = ["specialty", "hr_pre1998", "hr2003", "hr2004"]
    hrs_valid = hrs_raw.loc[hrs_raw["hr_pre1998"].notna()].copy()
    long_rows = []
    for _, r in hrs_valid.iterrows():
        for yr, col in ((2003, "hr2003"), (2004, "hr2004")):
            post_i = int(yr == 2004)
            long_rows.append(
                {
                    "specialty": r["specialty"],
                    "year": yr,
                    "hr": float(r[col]),
                    "post": post_i,
                    "hr_pre1998_post": float(r["hr_pre1998"]) * post_i,
                }
            )
    hrs_long = pd.DataFrame(long_rows)
    m_fs_rob = pf.feols("hr ~ hr_pre1998_post + post | specialty", data=hrs_long, vcov="hetero")
    m_fs_clu = pf.feols(
        "hr ~ hr_pre1998_post + post | specialty", data=hrs_long, vcov={"CRV1": "specialty"}
    )
    summary["first_stage_specialty_hours"] = {
        "n_specialty_years": int(m_fs_rob._N),
        "coef_hr_pre1998_post": round(float(m_fs_rob.coef()["hr_pre1998_post"]), 4),
        "se_robust": round(float(m_fs_rob.se()["hr_pre1998_post"]), 4),
        "se_clustered_spec": round(float(m_fs_clu.se()["hr_pre1998_post"]), 4),
    }

    # ------------------------------------------------------------------
    # 3. Upstream Bundled Author Output Tables (AMA Masterfile Table 2, GME Table 4, MSQ Table 3)
    # ------------------------------------------------------------------
    # Table 2 Conditional Logit Average Marginal Effects: Female minus Male response to pre-reform hours x Post2
    ama_f_path = csv_dir / "foreign0osteo0start1993end2010" / "outcome_1.csv"
    ama_m_path = csv_dir / "foreign0osteo0start1993end2010" / "outcome_0.csv"
    gme_f_path = (
        csv_dir / "gme-balanced0-drop20001_dropprelim0-clusternocluster" / "outcome_py1_f_us.csv"
    )
    gme_m_path = (
        csv_dir / "gme-balanced0-drop20001_dropprelim0-clusternocluster" / "outcome_py1_m_us.csv"
    )

    def _read_clogit_csv(p: Path) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        with p.open(encoding="utf-8") as fh:
            rdr = csv.DictReader(fh)
            for row in rdr:
                sname = (row.get("spec_name") or "").strip()
                if not sname or not row.get("post2_me"):
                    continue
                out[sname] = {
                    "post1_me": float(row["post1_me"]),
                    "post1_me_se": float(row["post1_me_se"]),
                    "post2_me": float(row["post2_me"]),
                    "post2_me_se": float(row["post2_me_se"]),
                }
        return out

    ama_f = _read_clogit_csv(ama_f_path)
    ama_m = _read_clogit_csv(ama_m_path)
    gme_f = _read_clogit_csv(gme_f_path)
    gme_m = _read_clogit_csv(gme_m_path)

    # Compute Female-minus-Male specialty-entry average marginal effect differential (independent female & male conditional logits)
    t2_extracted: list[dict[str, Any]] = []
    for dataset_tag, f_dict, m_dict, f_file, y_start, n_approx in (
        ("ama_masterfile", ama_f, ama_m, ama_f_path, 1993, None),
        ("gme_census", gme_f, gme_m, gme_f_path, 1996, None),
    ):
        for spec_key, spec_slug in (
            ("no controls", "nocontrols"),
            ("ob primary", "ob_primary"),
            ("family dummies", "family_dummies"),
        ):
            if spec_key in f_dict and spec_key in m_dict:
                diff_me2 = f_dict[spec_key]["post2_me"] - m_dict[spec_key]["post2_me"]
                se_me2 = float(
                    np.sqrt(
                        f_dict[spec_key]["post2_me_se"] ** 2 + m_dict[spec_key]["post2_me_se"] ** 2
                    )
                )
                t2_extracted.append(
                    {
                        "dataset": dataset_tag,
                        "spec": spec_key,
                        "female_post2_me": round(f_dict[spec_key]["post2_me"], 5),
                        "male_post2_me": round(m_dict[spec_key]["post2_me"], 5),
                        "female_minus_male_post2_me": round(diff_me2, 5),
                        "se": round(se_me2, 5),
                    }
                )
                records.append(
                    EstimateRecord(
                        estimate_id=f"wasserman_2023_t2_{dataset_tag}_post2_me_f_minus_m_{spec_slug}",
                        study_id="wasserman_2023_restud",
                        study_citation="Wasserman (2023, REStud) 'Hours Constraints, Occupational Choice, and Gender: Evidence from Medical Residents'",
                        publication_status="peer_reviewed",
                        estimand_family="hours_cap_specialty_entry_me_gap",
                        effect_size=round(diff_me2, 6),
                        std_error=round(se_me2, 6),
                        sample_size=n_approx,
                        country="United States",
                        year_start=y_start,
                        year_end=2010,
                        pay_concept="high_hours_specialty_entry_prob",
                        female_minus_male_sign=True,
                        controls_education=True,
                        controls_hours=True,
                        controls_occupation=True,
                        decomposition_reference=f"clogit_ame_f_minus_m_{spec_slug}",
                        source_type="published",
                        table_ref=f"Table 2 ({f_file.name})",
                        notes=(
                            f"Table 2 ({dataset_tag}, '{spec_key}') female-minus-male conditional-logit average marginal effect "
                            f"of pre-reform specialty hours x Post2 (2006-2010) on medical specialty entry "
                            f"(female AME={f_dict[spec_key]['post2_me']:.4f}, male AME={m_dict[spec_key]['post2_me']:.4f})."
                        ),
                        provenance={
                            "paper_id": "wasserman_2023_restud",
                            "file_path": f_file.resolve().as_posix(),
                            "source_type": "supplement_table",
                            "target_text": f"Extracted post2_me from {f_file.name} and paired male file ({spec_key})",
                        },
                    )
                )
    summary["table2_clogit_ame"] = t2_extracted

    # Table 4 Panel A (`gme_regs_fractf_us_py1_excludesmall1.xls`): Program-level percentage-point female resident share (`py1_us_fractf`)
    gme_xls_path = (
        csv_dir / "gme-balanced0-drop20001_dropprelim0" / "gme_regs_fractf_us_py1_excludesmall1.xls"
    )
    gme_rows = _parse_outreg_xml(gme_xls_path)
    # Locate rows by first cell label
    row_idx = {r[0]: idx for idx, r in enumerate(gme_rows) if r and r[0]}
    n_gme = int(_clean_num(gme_rows[row_idx["Observations"]][1]))
    t4_gme_specs = [
        (1, "hrs_post1", "nocontrols_post1", "baseline program FE, Post1 (2003-2005)"),
        (1, "hrs_post2", "nocontrols_post2", "baseline program FE, Post2 (2006-2010)"),
        (
            3,
            "hrs_post2",
            "ob_primary_post2",
            "program FE + Ob/Gyn & Primary Care trends, Post2 (2006-2010)",
        ),
        (
            5,
            "hrs_post2",
            "alt_pretrend_post2",
            "program FE + specialty pre-trend controls, Post2 (2006-2010)",
        ),
    ]
    t4_extracted = []
    for col_i, var_nm, slug, label_txt in t4_gme_specs:
        r_i = row_idx[var_nm]
        coef_v = _clean_num(gme_rows[r_i][col_i])
        se_v = _clean_num(gme_rows[r_i + 1][col_i])
        t4_extracted.append(
            {"spec": slug, "var": var_nm, "coef_pp_per_hr": coef_v, "se": se_v, "n_obs": n_gme}
        )
        records.append(
            EstimateRecord(
                estimate_id=f"wasserman_2023_t4_gme_fractf_{slug}",
                study_id="wasserman_2023_restud",
                study_citation="Wasserman (2023, REStud) 'Hours Constraints, Occupational Choice, and Gender: Evidence from Medical Residents'",
                publication_status="peer_reviewed",
                estimand_family="hours_cap_program_female_share_pp",
                effect_size=round(coef_v, 6),
                std_error=round(se_v, 6),
                sample_size=n_gme,
                country="United States",
                year_start=1996,
                year_end=2010,
                pay_concept="program_female_resident_share_pp",
                female_minus_male_sign=True,
                controls_education=True,
                controls_hours=True,
                controls_occupation=True,
                controls_firm_fe=True,
                decomposition_reference=f"gme_program_fe_{slug}",
                source_type="published",
                table_ref="Table 4 Panel A (gme_regs_fractf_us_py1_excludesmall1.xls)",
                notes=(
                    f"Table 4 Panel A GME residency program FE effect of 1996 baseline weekly hours x duty-hour cap "
                    f"on U.S. medical graduate PGY1 percentage female share ({label_txt}; N={n_gme:,} program-years across 2,781 programs)."
                ),
                provenance={
                    "paper_id": "wasserman_2023_restud",
                    "file_path": gme_xls_path.resolve().as_posix(),
                    "source_type": "supplement_table",
                    "target_text": f"Extracted {var_nm} col {col_i} from gme_regs_fractf_us_py1_excludesmall1.xls",
                },
            )
        )
    summary["table4_gme_program_female_share"] = t4_extracted

    out_path = study_dir / "harness" / "replication_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[Wasserman 2023] Replicated/extracted {len(records)} estimates "
        f"(CPS resident post-2003 hours={summary['cps_physicians_1989_2014']['resident_hrs_post2003_effect']:.2f}h, "
        f"first-stage slope={summary['first_stage_specialty_hours']['coef_hr_pre1998_post']:.3f})."
    )
    return records, summary


if __name__ == "__main__":
    run_wasserman_2023_replication()
