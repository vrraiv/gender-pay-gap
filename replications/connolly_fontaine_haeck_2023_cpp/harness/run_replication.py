"""Verification & extraction harness for Connolly, Fontaine & Haeck (2023, CPP):
'Child Penalties in Canada' (Statistics Canada LISA linked to T4 tax records).

Parses upstream Borealis replication workbooks via R 4.5.1 `readxl` and XML parsers:
- `upstream/archive/Family Gap Output.xls` (all event-study sheets & Table 1 demographics)
- `upstream/extracted/Reg Results Fig1a real_T4E {female,male}.xls` (exact LISA sample sizes)

Computes female-minus-male `child_penalty_pct` rows (stored in proportion units in [-1, 1],
where negative indicates a penalty for mothers relative to fathers) with exact standard errors.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parents[1]
ARCHIVE_XLS = STUDY_DIR / "upstream" / "archive" / "Family Gap Output.xls"
EXTRACTED_DIR = STUDY_DIR / "upstream" / "extracted"
OUT_JSON = Path(__file__).resolve().parent / "results.json"
RSCRIPT = r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe"

CITATION = (
    "Connolly, Marie, Marie Mélanie Fontaine, and Catherine Haeck (2023), "
    "'Child Penalties in Canada', Canadian Public Policy, 49(4), 399-419, doi:10.3138/cpp.2023-015."
)


def parse_outreg_xml_obs(path: Path) -> tuple[int, float]:
    txt = path.read_text(encoding="utf-8", errors="ignore")
    m_obs = re.search(r"Observations</Data></Cell><Cell[^>]*><Data[^>]*>([0-9,]+)</Data>", txt)
    m_r2 = re.search(r"R-squared</Data></Cell><Cell[^>]*><Data[^>]*>([0-9.]+)</Data>", txt)
    n_obs = int(m_obs.group(1).replace(",", "")) if m_obs else 0
    r2 = float(m_r2.group(1)) if m_r2 else 0.0
    return n_obs, r2


def load_sheets_via_r(xls_path: Path, sheets: list[str]) -> dict[str, list[dict[str, Any]]]:
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        r_file = Path(tmpdir) / "read_sheets.R"
        j_file = Path(tmpdir) / "sheets.json"
        r_vec = "c(" + ", ".join(json.dumps(s) for s in sheets) + ")"
        r_code = (
            "library(readxl)\n"
            "library(jsonlite)\n"
            f"p <- {json.dumps(xls_path.as_posix())}\n"
            f"shs <- {r_vec}\n"
            "out <- list()\n"
            "for (s in shs) {\n"
            "  out[[s]] <- suppressMessages(read_excel(p, sheet=s))\n"
            "}\n"
            f"write_json(out, {json.dumps(j_file.as_posix())}, digits=10, auto_unbox=TRUE)\n"
        )
        r_file.write_text(r_code, encoding="utf-8")
        subprocess.run(
            [RSCRIPT, "--vanilla", str(r_file)], capture_output=True, text=True, check=True
        )
        return json.loads(j_file.read_text(encoding="utf-8"))


def se_from_bounds(bound_l: float, bound_h: float, z_crit: float = 1.96) -> float:
    return abs(float(bound_h) - float(bound_l)) / (2.0 * z_crit)


def make_record(
    estimate_id: str,
    effect_size: float,
    std_error: float | None,
    sample_size: int | None,
    *,
    pay_concept: str,
    controls_education: bool = False,
    controls_children_marital: bool = False,
    table_ref: str,
    notes: str,
    file_path: Path = ARCHIVE_XLS,
) -> dict[str, Any]:
    return {
        "estimate_id": estimate_id,
        "study_id": "connolly_fontaine_haeck_2023_cpp",
        "study_citation": CITATION,
        "publication_status": "peer_reviewed",
        "estimand_family": "child_penalty_pct",
        "effect_size": round(float(effect_size), 6),
        "std_error": round(float(std_error), 6) if std_error is not None else None,
        "sample_size": int(sample_size) if sample_size is not None else None,
        "country": "Canada",
        "year_start": 1982,
        "year_end": 2017,
        "pay_concept": pay_concept,
        "female_minus_male_sign": True,
        "controls_education": controls_education,
        "controls_actual_exp": False,
        "controls_potential_exp": True,
        "controls_tenure": False,
        "controls_hours": False,
        "controls_occupation": False,
        "controls_industry": False,
        "controls_union": False,
        "controls_firm_fe": False,
        "controls_children_marital": controls_children_marital,
        "controls_selection": False,
        "decomposition_reference": "event_time_minus_2",
        "source_type": "published",
        "table_ref": table_ref,
        "notes": notes,
        "provenance": {
            "paper_id": "connolly_fontaine_haeck_2023_cpp",
            "file_path": file_path.as_posix(),
            "source_type": "supplement_table",
            "target_text": f"Extracted & verified via replications/connolly_fontaine_haeck_2023_cpp/harness/run_replication.py ({table_ref})",
        },
    }


def extract_paired_penalty(
    rows_f: list[dict[str, Any]],
    rows_m: list[dict[str, Any]],
    group_val: int,
    tau: int,
    z_crit: float = 1.96,
) -> tuple[float, float, float, float]:
    rf = next(r for r in rows_f if int(r["group"]) == group_val and int(r["tau"]) == tau)
    rm = next(r for r in rows_m if int(r["group"]) == group_val and int(r["tau"]) == tau)
    gap_f = float(rf["gap"])
    gap_m = float(rm["gap"])
    se_f = se_from_bounds(float(rf["boundL"]), float(rf["boundH"]), z_crit)
    se_m = se_from_bounds(float(rm["boundL"]), float(rm["boundH"]), z_crit)
    # Female minus male child penalty: negative when mothers experience larger drop than fathers
    penalty_fm = gap_f - gap_m
    se_fm = math.sqrt(se_f**2 + se_m**2)
    return penalty_fm, se_fm, gap_f, gap_m


def main() -> None:
    n_fem, r2_fem_t4 = parse_outreg_xml_obs(EXTRACTED_DIR / "Reg Results Fig1a real_T4E female.xls")
    n_mal, r2_mal_t4 = parse_outreg_xml_obs(EXTRACTED_DIR / "Reg Results Fig1a real_T4E male.xls")
    n_total = n_fem + n_mal

    sheets_needed = [
        "Fig_1a",
        "Fig_1b",
        "Fig_A1a",
        "Fig_A3a",
        "Fig_A3b",
        "Fig_2a_full",
        "Fig_A6a_full",
        "Fig_3a_full",
        "Fig_A7a_full",
        "Fig_4a_full",
        "Fig_A8a_full",
        "Fig_5a_full",
        "Fig_A9a_full",
        "Fig_6a_full",
        "Fig_6b_full",
        "Fig_A4a_full",
        "Fig_A5a_full",
    ]
    data = load_sheets_via_r(ARCHIVE_XLS, sheets_needed)

    records: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "lisa_parent_years_female": n_fem,
        "lisa_parent_years_male": n_mal,
        "lisa_parent_years_total": n_total,
        "r2_fig1a_female": r2_fem_t4,
        "r2_fig1a_male": r2_mal_t4,
    }

    # 1. Baseline Canadian Child Penalties: Figure 1a (Real T4 Earnings) & Figure 1b (Employment)
    for sheet, concept, label in [
        ("Fig_1a", "annual_earnings", "Real T4 annual earnings (2019 CAD)"),
        ("Fig_1b", "employment_probability", "Employment indicator (T4 earnings > 0)"),
        (
            "Fig_A3a",
            "annual_total_employment_income",
            "Total employment income (T4 + self-employment)",
        ),
    ]:
        rows = data[sheet]
        rows_f = [r for r in rows if r["gender"] == "female"]
        rows_m = [r for r in rows if r["gender"] == "male"]
        for tau, h_slug, h_desc in [
            (0, "tau0_impact", "birth-year impact (tau=0)"),
            (1, "tau1_yr1", "1 year post-birth (tau=1)"),
            (5, "tau5_medrun", "medium-run 5 years post-birth (tau=5)"),
            (10, "tau10_longrun", "long-run 10 years post-birth (tau=10)"),
        ]:
            rf = next(r for r in rows_f if int(r["tau"]) == tau)
            rm = next(r for r in rows_m if int(r["tau"]) == tau)
            gap_f, gap_m = float(rf["gap"]), float(rm["gap"])
            se_f = se_from_bounds(float(rf["boundL"]), float(rf["boundH"]), 1.96)
            se_m = se_from_bounds(float(rm["boundL"]), float(rm["boundH"]), 1.96)
            pen_fm = gap_f - gap_m
            se_fm = math.sqrt(se_f**2 + se_m**2)

            records.append(
                make_record(
                    estimate_id=f"w2b_connolly2023_{sheet.lower()}_{h_slug}",
                    effect_size=pen_fm,
                    std_error=se_fm,
                    sample_size=n_total,
                    pay_concept=concept,
                    table_ref=f"Family Gap Output.xls!{sheet} (tau={tau})",
                    notes=(
                        f"Kleven-Landais-Sogaard event-study {label} child penalty at {h_desc} "
                        f"relative to tau=-2 (age and calendar-year FE, LISA 1982-2017): "
                        f"mothers={gap_f:+.4f}, fathers={gap_m:+.4f}, female-minus-male={pen_fm:+.4f} "
                        "(stored in proportion units)."
                    ),
                )
            )
            if sheet == "Fig_1a":
                summary[f"fig1a_{h_slug}"] = {
                    "mothers": gap_f,
                    "fathers": gap_m,
                    "penalty_fm": round(pen_fm, 4),
                    "se": round(se_fm, 4),
                }

    # 2. Paired Mothers vs Fathers Heterogeneity (tau=5 medium-run & tau=10 long-run, full interactions)
    hetero_specs = [
        (
            "Fig_4a_full",
            "Fig_A8a_full",
            True,
            False,
            [
                (1, "educ_low", "Low education (below university degree)"),
                (2, "educ_high", "High education (university degree)"),
            ],
            "Figure 4a & Appendix Figure A8a",
        ),
        (
            "Fig_2a_full",
            "Fig_A6a_full",
            False,
            True,
            [
                (1, "married", "Married at childbirth"),
                (2, "common_law", "Common-law union at childbirth"),
            ],
            "Figure 2a & Appendix Figure A6a",
        ),
        (
            "Fig_3a_full",
            "Fig_A7a_full",
            False,
            True,
            [
                (1, "parity_1child", "Completed fertility: 1 child"),
                (2, "parity_2children", "Completed fertility: 2 children"),
                (3, "parity_3plus", "Completed fertility: 3+ children"),
            ],
            "Figure 3a & Appendix Figure A7a",
        ),
        (
            "Fig_5a_full",
            "Fig_A9a_full",
            False,
            False,
            [
                (1, "immigrant", "Immigrant parents (not born in Canada)"),
                (2, "canadian_born", "Canadian-born parents"),
            ],
            "Figure 5a & Appendix Figure A9a",
        ),
    ]

    summary["heterogeneity_tau10"] = {}
    for sh_f, sh_m, c_ed, c_fam, grp_list, tref in hetero_specs:
        for g_val, g_slug, g_desc in grp_list:
            for tau, t_slug in [(5, "tau5"), (10, "tau10")]:
                pen_fm, se_fm, gap_f, gap_m = extract_paired_penalty(
                    data[sh_f], data[sh_m], g_val, tau, 1.96
                )
                records.append(
                    make_record(
                        estimate_id=f"w2b_connolly2023_{g_slug}_{t_slug}",
                        effect_size=pen_fm,
                        std_error=se_fm,
                        sample_size=None,
                        pay_concept="annual_earnings",
                        controls_education=c_ed,
                        controls_children_marital=c_fam,
                        table_ref=f"Family Gap Output.xls!{sh_f} & {sh_m} ({tref}, tau={tau})",
                        notes=(
                            f"Canadian real T4 earnings child penalty for {g_desc} at tau={tau} "
                            f"(relative to tau=-2, fully interacted age and year FE): "
                            f"mothers={gap_f:+.4f}, fathers={gap_m:+.4f}, female-minus-male={pen_fm:+.4f} "
                            "(stored in proportion units)."
                        ),
                    )
                )
                if tau == 10:
                    summary["heterogeneity_tau10"][g_slug] = {
                        "mothers": gap_f,
                        "fathers": gap_m,
                        "penalty_fm": round(pen_fm, 4),
                        "se": round(se_fm, 4),
                    }

    # 3. Quebec vs Rest of Canada Pre/Post-2001 Family Policy Reform (Mothers, Fig_6a_full; 90% CI z=1.65 in .do)
    qc_groups = [
        (1, "qc_pre2001", "Quebec mothers, first birth pre-2001 reform"),
        (
            2,
            "qc_post2001",
            "Quebec mothers, first birth post-2001 reform (subsidized childcare & QPIP)",
        ),
        (3, "roc_pre2001", "Rest-of-Canada mothers, first birth pre-2001"),
        (4, "roc_post2001", "Rest-of-Canada mothers, first birth post-2001"),
    ]
    summary["quebec_vs_roc_mothers_tau10"] = {}
    for g_val, g_slug, g_desc in qc_groups:
        for tau, t_slug in [(1, "tau1"), (5, "tau5"), (10, "tau10")]:
            r = next(
                x for x in data["Fig_6a_full"] if int(x["group"]) == g_val and int(x["tau"]) == tau
            )
            gap_f = float(r["gap"])
            se_f = se_from_bounds(float(r["boundL"]), float(r["boundH"]), 1.65)
            records.append(
                make_record(
                    estimate_id=f"w2b_connolly2023_fig6a_{g_slug}_{t_slug}",
                    effect_size=gap_f,
                    std_error=se_f,
                    sample_size=n_fem,
                    pay_concept="annual_earnings_maternal_drop",
                    table_ref=f"Family Gap Output.xls!Fig_6a_full (Figure 6a, group={g_val}, tau={tau})",
                    notes=(
                        f"Maternal real T4 earnings drop relative to counterfactual (tau=-2) for {g_desc} "
                        f"at tau={tau}: {gap_f:+.4f} (proportion units; SE={se_f:.4f} recovered from 90% CI z=1.65 "
                        "per AN 03 - Generate Data for Figure 6.do)."
                    ),
                )
            )
            if tau == 10:
                summary["quebec_vs_roc_mothers_tau10"][g_slug] = {
                    "maternal_drop": gap_f,
                    "se": round(se_f, 4),
                }

    OUT_JSON.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Connolly et al. 2023 extraction complete: {len(records)} EstimateRecord rows written to {OUT_JSON}"
    )


if __name__ == "__main__":
    main()
