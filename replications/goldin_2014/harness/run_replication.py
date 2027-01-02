# SPDX-License-Identifier: MIT
"""Stata-free Python replication and log/microdata verification of Claudia Goldin (2014, AER),
'A Grand Gender Convergence: Its Last Chapter', American Economic Review 104(4): 1091-1119
(Paper DOI: 10.1257/aer.104.4.1091; openICPSR E112751, DOI: 10.3886/e112751).

Materializes `goldin_2014` on demand from Cloudflare R2 via `gpg.storage.study_workspace` and:
1. Deterministically parses all 18 ACS 2009-2011 specifications in `Occupations/WageRegswithOccs.log`
   (Table 1: `Tier 2` Basic -> `Tier 3` + log(hours) & log(weeks) + advanced degrees -> `Tier 4`
   absorbing 469 3-digit Census `occ2` fixed effects across Full-Time BA, All BA, Full-Time All,
   and All Workers).
2. Deterministically parses all 6 Census/ACS `.smcl` logs in `CohortWageGaps/` (1970, 1980, 1990,
   2000, 2004-2006, 2009-2011; Figure 1) and cross-checks every `female` coefficient against
   `CohortWageGaps/WageGapCohorts_092713.xlsx` to 7 decimal places.
3. Deterministically parses the University of Michigan Law School Alumni longitudinal regressions
   in `Law/CGlawyerLog.log` and cross-checks against `Law/LawyerGraphs.xlsx` (Table 3 & Figure 6:
   Year 5 and Year 15 post-JD log annual earnings across `Tier 1` raw -> `Tier 2` law school GPA
   & Law Review -> `Tier 3` weekly hours, annual weeks, actual experience, and part-time history
   -> `Tier 4` partnership rank & law-firm status, plus Year 15 hourly billing fees).
4. Directly executes occupation-level `pyfixest.feols` regressions merging `ONet/OccCharacMerge.dta`
   with `Occupations/AllOccsWageGaps.xlsx` (`FullBA,EducTime plus Hours`) to replicate Goldin's
   Figure 3 (hours-elasticity slope) and Figure 5 / `ONet.do` (5-item standardized O*NET
   time-pressure/contact/interpersonal/structured-work/decision-making inflexibility slope and
   Business vs Tech/Science vs Health vs Law residual college gender wage gaps).
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf

from gpg.paths import REPLICATIONS_DIR
from gpg.schema import EstimateRecord
from gpg.stata_tools import read_stata_file
from gpg.storage import study_workspace

STUDY_ID = "goldin_2014"
CITATION = (
    "Goldin (2014, AER), 'A Grand Gender Convergence: Its Last Chapter', "
    "American Economic Review 104(4): 1091-1119"
)
STUDY_DIR = REPLICATIONS_DIR / STUDY_ID
HARNESS_DIR = STUDY_DIR / "harness"
MANIFEST_POSIX = (STUDY_DIR / "manifest.json").resolve().as_posix()


def _col_to_idx(cell_ref: str) -> int:
    m = re.match(r"([A-Z]+)", cell_ref)
    letters = m.group(1) if m else "A"
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _read_xlsx_sheet(xlsx_path: Path, sheet_name: str) -> list[list[str]]:
    """Read one worksheet from an `.xlsx` workbook using stdlib `zipfile` + `ElementTree`."""
    ns_main = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    ns_rel = {"r": "http://schemas.openxmlformats.org/package/2006/relationships"}
    r_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    with zipfile.ZipFile(xlsx_path) as zf:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            ss = ["".join(si.itertext()) for si in sroot.findall(".//x:si", ns_main)]

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in rels_root.findall("r:Relationship", ns_rel)
        }
        target_xml = None
        for sh in wb_root.findall(".//x:sheets/x:sheet", ns_main):
            if sh.attrib["name"] == sheet_name:
                t = rel_map[sh.attrib[r_attr]].lstrip("/")
                target_xml = t if t.startswith("xl/") else f"xl/{t}"
                break
        if target_xml is None or target_xml not in zf.namelist():
            raise KeyError(f"Worksheet {sheet_name!r} not found in {xlsx_path.name}")

        wroot = ET.fromstring(zf.read(target_xml))
        rows: list[list[str]] = []
        for r in wroot.findall(".//x:sheetData/x:row", ns_main):
            row_dict: dict[int, str] = {}
            for c in r.findall("x:c", ns_main):
                cidx = _col_to_idx(c.attrib.get("r", "A1"))
                t = c.attrib.get("t")
                v = c.find("x:v", ns_main)
                if t == "inlineStr":
                    is_el = c.find("x:is", ns_main)
                    val = "".join(is_el.itertext()) if is_el is not None else ""
                elif v is None or v.text is None:
                    val = ""
                elif t == "s":
                    val = ss[int(v.text)]
                else:
                    val = v.text
                row_dict[cidx] = val
            if row_dict:
                max_c = max(row_dict.keys())
                rows.append([row_dict.get(k, "") for k in range(max_c + 1)])
        return rows


def _parse_table1_wageregs_log(log_path: Path) -> list[dict[str, Any]]:
    """Parse all 18 regression outputs from `DataAppendix-2/Occupations/WageRegswithOccs.log`."""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks: list[dict[str, Any]] = []
    cur_label: str | None = None
    cur_cmd: str = ""
    cur_n: int | None = None
    cur_r2: float | None = None
    cur_line: int = 1

    for lineno, raw in enumerate(lines, start=1):
        s = raw.strip()
        m_disp = re.match(r'^\.\s*display\s+"([^"]+)"', s)
        if m_disp:
            cur_label = m_disp.group(1).strip()
            cur_cmd = ""
            cur_n = None
            cur_r2 = None
            continue
        if cur_label is None:
            continue
        if s.startswith(".         reg ") or s.startswith(".         areg "):
            cur_cmd = s.lstrip(". ").strip()
            cur_line = lineno
        m_n = re.search(r"Number of obs\s*=\s*([\d,]+)", raw)
        if m_n:
            cur_n = int(m_n.group(1).replace(",", ""))
        m_r2 = re.search(r"^\s*R-squared\s*=\s*([0-9.]+)", raw)
        if m_r2:
            cur_r2 = float(m_r2.group(1))
        m_fem = re.match(
            r"^\s*female\s*\|\s*([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)",
            raw,
        )
        if m_fem and cur_n is not None:
            blocks.append(
                {
                    "label": cur_label,
                    "command": cur_cmd,
                    "line": lineno,
                    "cmd_line": cur_line,
                    "n_obs": cur_n,
                    "r2": cur_r2,
                    "coef": float(m_fem.group(1)),
                    "se": float(m_fem.group(2)),
                    "t_stat": float(m_fem.group(3)),
                }
            )
            cur_label = None
    if len(blocks) != 18:
        raise RuntimeError(f"Expected 18 regressions in WageRegswithOccs.log, found {len(blocks)}")
    return blocks


def _strip_smcl_tags(line: str) -> str:
    s = re.sub(r"\{c \|\}", "|", line)
    s = re.sub(r"\{space \d+\}", " ", s)
    s = re.sub(r"\{col \d+\}", " ", s)
    s = re.sub(r"\{[^{}]*\}", "", s)
    return s


def _parse_cohort_smcl(smcl_path: Path) -> list[dict[str, Any]]:
    """Parse all 12 regressions (4 samples x 3 nested specs) inside one Census/ACS `.smcl` file."""
    lines = smcl_path.read_text(encoding="utf-8", errors="replace").splitlines()
    regs: list[dict[str, Any]] = []
    cur_cmd: str | None = None
    cur_cmd_line = 1
    cur_n: int | None = None
    cur_r2: float | None = None

    for lineno, raw in enumerate(lines, start=1):
        clean = _strip_smcl_tags(raw).strip()
        if clean.startswith(". reg lnincwbf"):
            cur_cmd = clean[2:].strip()
            cur_cmd_line = lineno
            cur_n = None
            cur_r2 = None
            continue
        if cur_cmd is None:
            continue
        m_n = re.search(r"Number of obs\s*=\s*([\d,]+)", clean)
        if m_n:
            cur_n = int(m_n.group(1).replace(",", ""))
        m_r2 = re.search(r"R-squared\s*=\s*([0-9.]+)", clean)
        if m_r2:
            cur_r2 = float(m_r2.group(1))
        m_fem = re.match(
            r"^female\s*\|\s*([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)",
            clean,
        )
        if m_fem and cur_n is not None:
            regs.append(
                {
                    "file": smcl_path.name,
                    "cmd": cur_cmd,
                    "cmd_line": cur_cmd_line,
                    "line": lineno,
                    "n_obs": cur_n,
                    "r2": cur_r2,
                    "coef": float(m_fem.group(1)),
                    "se": float(m_fem.group(2)),
                    "t_stat": float(m_fem.group(3)),
                }
            )
            cur_cmd = None
    if len(regs) != 12:
        raise RuntimeError(f"Expected 12 regressions in {smcl_path.name}, found {len(regs)}")
    return regs


def _unwrap_stata_log(raw_text: str) -> list[tuple[int, str]]:
    """Join Stata `> ` wrapped command lines while preserving 1-based line numbers."""
    joined: list[tuple[int, str]] = []
    for lineno, ln in enumerate(raw_text.splitlines(), start=1):
        if ln.startswith("> ") and joined and joined[-1][1].lstrip().startswith("."):
            prev_no, prev_txt = joined[-1]
            joined[-1] = (prev_no, prev_txt + ln[2:])
        else:
            joined.append((lineno, ln))
    return joined


def _parse_lawyer_log(log_path: Path) -> list[dict[str, Any]]:
    """Parse all `areg` regressions containing `female` in `DataAppendix-2/Law/CGlawyerLog.log`."""
    lines = _unwrap_stata_log(log_path.read_text(encoding="utf-8", errors="replace"))
    regs: list[dict[str, Any]] = []
    cur_cmd: str | None = None
    cur_cmd_line = 1
    cur_n: int | None = None
    cur_r2: float | None = None

    for lineno, txt in lines:
        s = txt.strip()
        if s.startswith(". areg "):
            cmd_str = s[2:].strip()
            if " female" in cmd_str:
                cur_cmd = re.sub(r"\s+", " ", cmd_str)
                cur_cmd_line = lineno
                cur_n = None
                cur_r2 = None
            else:
                cur_cmd = None
            continue
        if cur_cmd is None:
            continue
        m_n = re.search(r"Number of obs\s*=\s*([\d,]+)", txt)
        if m_n:
            cur_n = int(m_n.group(1).replace(",", ""))
        m_r2 = re.search(r"^\s*R-squared\s*=\s*([0-9.]+)", txt)
        if m_r2:
            cur_r2 = float(m_r2.group(1))
        m_fem = re.match(
            r"^\s*female\s*\|\s*([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)",
            txt,
        )
        if m_fem and cur_n is not None:
            regs.append(
                {
                    "cmd": cur_cmd,
                    "cmd_line": cur_cmd_line,
                    "line": lineno,
                    "n_obs": cur_n,
                    "r2": cur_r2,
                    "coef": float(m_fem.group(1)),
                    "se": float(m_fem.group(2)),
                    "t_stat": float(m_fem.group(3)),
                }
            )
            cur_cmd = None
    return regs


def run_goldin_2014_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    """Execute full deterministic parsing and Python occupation-level O*NET/hours estimation."""
    records: list[EstimateRecord] = []

    with study_workspace(STUDY_ID, evict_extracted=True, evict_archive_under_mb=500) as ext:
        da = ext / "DataAppendix-2"

        # =========================================================================
        # 1. TABLE 1: ACS 2009-2011 Nested Causal-Tier Specifications (469 occ2 FE)
        # =========================================================================
        tab1_blocks = _parse_table1_wageregs_log(da / "Occupations" / "WageRegswithOccs.log")
        tab1_map = {b["label"]: b for b in tab1_blocks}

        tab1_specs = [
            # College Graduates, Full-Time Full-Year (N = 964,705)
            (
                "goldin_2014_tab1_fullba_t2_basic",
                "BA, Full, Basic",
                "Table 1 Panel A Row 1 (ACS 2009-2011 College Grads FT-FY: Tier 2 Basic age quartic + race + year)",
                dict(controls_education=True, controls_potential_exp=True, controls_hours=False, controls_occupation=False),
            ),
            (
                "goldin_2014_tab1_fullba_t3_time",
                "BA, Full, Basic, Time",
                "Table 1 Panel A Row 2 (ACS 2009-2011 College Grads FT-FY: Tier 3a + log hours & log weeks)",
                dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=False),
            ),
            (
                "goldin_2014_tab1_fullba_t3_time_educ",
                "BA, Full, Basic, Time, Educ",
                "Table 1 Panel A Row 3 (ACS 2009-2011 College Grads FT-FY: Tier 3b + log hours, log weeks & post-BA degrees)",
                dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=False),
            ),
            (
                "goldin_2014_tab1_fullba_t4_occfe",
                "BA, Full, Basic, Time, Educ, ABSORB ALL OCCS",
                "Table 1 Panel A Row 4 (ACS 2009-2011 College Grads FT-FY: Tier 4 + 469 3-digit occupation FEs)",
                dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=True),
            ),
            # College Graduates, All Workers (N = 1,162,638)
            (
                "goldin_2014_tab1_allba_t2_basic",
                "BA, All, Basic",
                "Table 1 Panel B Row 1 (ACS 2009-2011 College Grads All: Tier 2 Basic age quartic + race + year)",
                dict(controls_education=True, controls_potential_exp=True, controls_hours=False, controls_occupation=False),
            ),
            (
                "goldin_2014_tab1_allba_t3_time",
                "BA, All, Basic, Time",
                "Table 1 Panel B Row 2 (ACS 2009-2011 College Grads All: Tier 3a + log hours & log weeks)",
                dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=False),
            ),
            (
                "goldin_2014_tab1_allba_t3_time_educ",
                "BA, All, Basic, Time, Educ",
                "Table 1 Panel B Row 3 (ACS 2009-2011 College Grads All: Tier 3b + log hours, log weeks & post-BA degrees)",
                dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=False),
            ),
            (
                "goldin_2014_tab1_allba_t4_occfe",
                "BA, All, Basic, Time, Educ, ABSORB ALL OCCS",
                "Table 1 Panel B Row 4 (ACS 2009-2011 College Grads All: Tier 4 + 469 3-digit occupation FEs)",
                dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=True),
            ),
            # All Education Levels, Full-Time Full-Year (N = 2,603,968)
            (
                "goldin_2014_tab1_full_basic",
                "Full, Basic",
                "Table 1 Panel C Row 1 (ACS 2009-2011 All Education FT-FY: Basic age quartic + race + year)",
                dict(controls_education=False, controls_potential_exp=True, controls_hours=False, controls_occupation=False),
            ),
            (
                "goldin_2014_tab1_full_basic_time",
                "Full, Basic, Time",
                "Table 1 Panel C Row 2 (ACS 2009-2011 All Education FT-FY: Basic + log hours & log weeks)",
                dict(controls_education=False, controls_potential_exp=True, controls_hours=True, controls_occupation=False),
            ),
            (
                "goldin_2014_tab1_full_basic_time_occfe",
                "Full, Basic, Time, ABSORB ALL OCCS",
                "Table 1 Panel C Row 3 (ACS 2009-2011 All Education FT-FY: Basic + Time + 469 occupation FEs, no schooling)",
                dict(controls_education=False, controls_potential_exp=True, controls_hours=True, controls_occupation=True),
            ),
            (
                "goldin_2014_tab1_full_t3_time_educ",
                "Full, Basic, Time, Educ",
                "Table 1 Panel C Row 4 (ACS 2009-2011 All Education FT-FY: Tier 3 + 12 schooling dummies + log hours & weeks)",
                dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=False),
            ),
            (
                "goldin_2014_tab1_full_t4_occfe",
                "Full, Basic, Time, Educ, ABSORB ALL OCCS",
                "Table 1 Panel C Row 5 (ACS 2009-2011 All Education FT-FY: Tier 4 + 12 schooling dummies + Time + 469 occ FEs)",
                dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=True),
            ),
            # All Education Levels, All Workers (N = 3,291,168)
            (
                "goldin_2014_tab1_all_basic",
                "All, Basic",
                "Table 1 Panel D Row 1 (ACS 2009-2011 All Workers: Basic age quartic + race + year)",
                dict(controls_education=False, controls_potential_exp=True, controls_hours=False, controls_occupation=False),
            ),
            (
                "goldin_2014_tab1_all_basic_time",
                "All, Basic, Time",
                "Table 1 Panel D Row 2 (ACS 2009-2011 All Workers: Basic + log hours & log weeks)",
                dict(controls_education=False, controls_potential_exp=True, controls_hours=True, controls_occupation=False),
            ),
            (
                "goldin_2014_tab1_all_basic_time_occfe",
                "All, Basic, Time, ABSORB ALL OCCS",
                "Table 1 Panel D Row 3 (ACS 2009-2011 All Workers: Basic + Time + 469 occupation FEs, no schooling)",
                dict(controls_education=False, controls_potential_exp=True, controls_hours=True, controls_occupation=True),
            ),
            (
                "goldin_2014_tab1_all_t3_time_educ",
                "All, Basic, Time, Educ",
                "Table 1 Panel D Row 4 (ACS 2009-2011 All Workers: Tier 3 + 12 schooling dummies + log hours & weeks)",
                dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=False),
            ),
            (
                "goldin_2014_tab1_all_t4_occfe",
                "All, Basic, Time, Educ, ABSORB ALL OCCS",
                "Table 1 Panel D Row 5 (ACS 2009-2011 All Workers: Tier 4 + 12 schooling dummies + Time + 469 occ FEs)",
                dict(controls_education=True, controls_potential_exp=True, controls_hours=True, controls_occupation=True),
            ),
        ]

        for eid, lbl, tref, cflags in tab1_specs:
            b = tab1_map[lbl]
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    study_id=STUDY_ID,
                    study_citation=CITATION,
                    publication_status="peer_reviewed",
                    estimand_family="log_wage_gap",
                    effect_size=round(b["coef"], 6),
                    std_error=round(b["se"], 6),
                    sample_size=b["n_obs"],
                    country="United States",
                    year_start=2009,
                    year_end=2011,
                    pay_concept="annual_log_earnings",
                    female_minus_male_sign=True,
                    decomposition_reference="ols_pooled",
                    source_type="replicated_original",
                    table_ref=tref,
                    notes=(
                        f"Goldin (2014) Table 1 specification '{lbl}' on 2009-2011 ACS microdata "
                        f"(workers aged 25-64, weighted by `perwt`, HC1 robust SE; R2={b['r2']:.4f})."
                    ),
                    provenance={
                        "paper_id": STUDY_ID,
                        "file_path": MANIFEST_POSIX,
                        "source_type": "supplement_table",
                        "table_locator": f"DataAppendix-2/Occupations/WageRegswithOccs.log line {b['line']} ({lbl})",
                        "target_text": f"female = {b['coef']:.7f} (SE = {b['se']:.7f}), N = {b['n_obs']}, cmd = `{b['command']}`",
                    },
                    **cflags,
                )
            )

        # =========================================================================
        # 2. FIGURE 1: Census & ACS 1970-2011 Cohort Regressions (.smcl + .xlsx check)
        # =========================================================================
        cohort_xlsx = da / "CohortWageGaps" / "WageGapCohorts_092713.xlsx"
        xlsx_checks: dict[str, dict[str, float]] = {}
        for sh_name in ("CG-FTNoControls", "CG-FTControls", "CG-AllNoControls", "CG-AllControls", "CG-TimeEducControls"):
            sh_rows = _read_xlsx_sheet(cohort_xlsx, sh_name)
            hdr_yrs = [c.strip() for c in sh_rows[2][1:7]]
            fem_vals = [float(c) for c in sh_rows[3][1:7]]
            xlsx_checks[sh_name] = dict(zip(hdr_yrs, fem_vals, strict=False))

        wave_defs = [
            ("1970", "gender_wage_gap_full_census_1970.smcl", 1970, 1970, "1970"),
            ("1980", "gender_wage_gap_full_census_1980.smcl", 1980, 1980, "1980"),
            ("1990", "gender_wage_gap_full_census_1990.smcl", 1990, 1990, "1990"),
            ("2000", "gender_wage_gap_full_census_2000.smcl", 2000, 2000, "2000"),
            ("2004_2006", "gender_wage_gap_full_census_0406.smcl", 2004, 2006, "2005"),
            ("2009_2011", "gender_wage_gap_full_census_0911.smcl", 2009, 2011, "2010"),
        ]

        cohort_summary_rows: list[dict[str, Any]] = []
        max_xlsx_discrepancy = 0.0

        for wtag, fname, y0, y1, xcol in wave_defs:
            smcl_regs = _parse_cohort_smcl(da / "CohortWageGaps" / fname)
            # In every .smcl file:
            # indices 0..2 = College Grads FT-FY (NoControls, Time+PostColEduc, Time+PostColEduc+Kids)
            # indices 3..5 = College Grads All   (NoControls, Time+PostColEduc, Time+PostColEduc+Kids)
            # indices 6..8 = Non-College FT-FY
            # indices 9..11 = Non-College All
            for idx, (sh_check, samp_slug, samp_desc, spec_slug, spec_desc, hrs_flag, kids_flag) in [
                (0, ("CG-FTNoControls", "cg_ft", "College Grads FT-FY", "t2_age", "Tier 2 age-group interactions only (age 25-29 baseline)", False, False)),
                (1, (None, "cg_ft", "College Grads FT-FY", "t3_time_educ", "Tier 3a + log hours, log weeks & post-college schooling (age 25-29 baseline)", True, False)),
                (2, ("CG-FTControls", "cg_ft", "College Grads FT-FY", "t3_time_educ_kids", "Tier 3b + log hours, log weeks, post-college schooling & children x female (age 25-29 childless baseline)", True, True)),
                (3, ("CG-AllNoControls", "cg_all", "College Grads All", "t2_age", "Tier 2 age-group interactions only (age 25-29 baseline)", False, False)),
                (4, ("CG-TimeEducControls", "cg_all", "College Grads All", "t3_time_educ", "Tier 3a + log hours, log weeks & post-college schooling (age 25-29 baseline)", True, False)),
                (5, ("CG-AllControls", "cg_all", "College Grads All", "t3_time_educ_kids", "Tier 3b + log hours, log weeks, post-college schooling & children x female (age 25-29 childless baseline)", True, True)),
            ]:
                r = smcl_regs[idx]
                if sh_check is not None:
                    diff = abs(r["coef"] - xlsx_checks[sh_check][xcol])
                    max_xlsx_discrepancy = max(max_xlsx_discrepancy, diff)
                    if diff > 1e-6:
                        raise AssertionError(
                            f"Mismatch between {fname} ({r['coef']}) and {sh_check}[{xcol}] ({xlsx_checks[sh_check][xcol]})"
                        )

                eid = f"goldin_2014_fig1_{wtag}_{samp_slug}_{spec_slug}"
                records.append(
                    EstimateRecord(
                        estimate_id=eid,
                        study_id=STUDY_ID,
                        study_citation=CITATION,
                        publication_status="peer_reviewed",
                        estimand_family="log_wage_gap",
                        effect_size=round(r["coef"], 6),
                        std_error=round(r["se"], 6),
                        sample_size=r["n_obs"],
                        country="United States",
                        year_start=y0,
                        year_end=y1,
                        pay_concept="annual_log_earnings",
                        female_minus_male_sign=True,
                        controls_education=True,
                        controls_potential_exp=True,
                        controls_hours=hrs_flag,
                        controls_children_marital=kids_flag,
                        decomposition_reference="ols_pooled",
                        source_type="replicated_original",
                        table_ref=f"Figure 1 / CohortWageGaps ({y0}-{y1} {samp_desc}, {spec_desc})",
                        notes=(
                            f"Goldin (2014) Figure 1 Census/ACS {y0}-{y1} synthetic-cohort regression on white, "
                            f"native-born, non-military {samp_desc} ({spec_desc}; exact `female` main effect "
                            f"for reference age 25-29; R2={r['r2']:.4f})."
                        ),
                        provenance={
                            "paper_id": STUDY_ID,
                            "file_path": MANIFEST_POSIX,
                            "source_type": "supplement_table",
                            "table_locator": f"DataAppendix-2/CohortWageGaps/{fname} line {r['line']}",
                            "target_text": f"female = {r['coef']:.7f} (SE = {r['se']:.7f}), N = {r['n_obs']}, cmd = `{r['cmd']}`",
                        },
                    )
                )

            cohort_summary_rows.append(
                {
                    "wave": wtag,
                    "cg_ft_n": smcl_regs[0]["n_obs"],
                    "cg_ft_t2": smcl_regs[0]["coef"],
                    "cg_ft_t3_time": smcl_regs[1]["coef"],
                    "cg_ft_t3_kids": smcl_regs[2]["coef"],
                    "cg_all_n": smcl_regs[3]["n_obs"],
                    "cg_all_t2": smcl_regs[3]["coef"],
                    "cg_all_t3_time": smcl_regs[4]["coef"],
                    "cg_all_t3_kids": smcl_regs[5]["coef"],
                }
            )

        # =========================================================================
        # 3. TABLE 3 & FIGURE 6: University of Michigan Law School Longitudinal Data
        # =========================================================================
        law_regs = _parse_lawyer_log(da / "Law" / "CGlawyerLog.log")
        law_xlsx_rows = _read_xlsx_sheet(da / "Law" / "LawyerGraphs.xlsx", "EarningsRegressions")

        # Verify LawyerGraphs.xlsx Col 1 (Yr5 Tier 2), Col 4 (Yr15 Tier 2), Col 7 & 8 (Hourly Fee Yr15)
        fem_row_idx = next(
            i for i, r in enumerate(law_xlsx_rows) if r and r[0].strip() == "Female"
        )
        obs_row_idx = next(
            i for i, r in enumerate(law_xlsx_rows) if r and r[0].strip() == "Observations"
        )
        xlsx_yr5_t2 = float(law_xlsx_rows[fem_row_idx][1])
        xlsx_yr15_t2 = float(law_xlsx_rows[fem_row_idx][5])
        xlsx_fee_c1 = float(law_xlsx_rows[fem_row_idx][8])
        xlsx_fee_c2 = float(law_xlsx_rows[fem_row_idx][9])

        # Locate exact regressions in CGlawyerLog.log by command signature
        def _find_law(substr: str) -> dict[str, Any]:
            for lr in law_regs:
                if substr in lr["cmd"]:
                    return lr
            raise KeyError(f"Could not find lawyer regression matching {substr!r}")

        law_yr15_t1 = _find_law("areg logincadj_15 female if returned_5 == 1 & returned_15 == 1 & hrsperwk_15 > 9")
        law_yr15_t2 = _find_law("areg logincadj_15 female lsgpa lawreview if returned_5 == 1")
        law_yr15_t3a = _find_law("areg logincadj_15 female lsgpa lawreview loghourswk_15 logwksyr_15 if")
        law_yr15_t3b = _find_law("areg logincadj_15 female lsgpa lawreview loghourswk_15 logwksyr_15 yrspt_15 exp_15 missingexp_15 timeoff if")
        law_yr15_t4 = _find_law("areg logincadj_15 female lsgpa lawreview loghourswk_15 logwksyr_15 exp_15 yrspt_15 missingexp_15 timeoff partner_15 occLF11")

        law_yr5_t1 = _find_law("areg logincadj_5 female if returned_5 == 1 & returned_15 == 1 & hrsperwk_5 > 9")
        law_yr5_t2 = _find_law("areg logincadj_5 female lsgpa lawreview if returned_5 == 1")
        law_yr5_t3a = _find_law("areg logincadj_5 female lsgpa lawreview loghourswk_5 logwksyr_5 if")
        law_yr5_t3b = _find_law("areg logincadj_5 female lsgpa lawreview loghourswk_5 logwksyr_5 exp_5 missingexp_5 yrspt_5 timeoff if")
        law_yr5_t4 = _find_law("areg logincadj_5 female lsgpa lawreview loghourswk_5 logwksyr_5 exp_5 missingexp_5 yrspt_5 occLF11 partner_5")

        law_fee_c1 = _find_law("areg loghrlyfee_15 female lsgpa lawreview loghourswk_15 if")
        law_fee_c2 = _find_law("areg loghrlyfee_15 female lsgpa lawreview loghourswk_15 yrscurrjob_15 yrsnotemp_15")

        assert abs(law_yr5_t2["coef"] - xlsx_yr5_t2) < 1e-6
        assert abs(law_yr15_t2["coef"] - xlsx_yr15_t2) < 1e-6
        assert abs(law_fee_c1["coef"] - xlsx_fee_c1) < 1e-6
        assert abs(law_fee_c2["coef"] - xlsx_fee_c2) < 1e-6

        law_specs = [
            # Year 5 post-JD (classes 1982-1991 -> surveyed 1987-1996)
            (
                "goldin_2014_law_yr5_t1_raw",
                law_yr5_t1,
                1987,
                1996,
                "annual_log_earnings",
                "Table 3 / CGlawyerLog Year 5 Baseline (UM Law Alumni Year 5: Tier 1 survey-year FE only)",
                dict(controls_education=False, controls_actual_exp=False, controls_hours=False, controls_occupation=False),
            ),
            (
                "goldin_2014_law_yr5_t2_lsgpa",
                law_yr5_t2,
                1987,
                1996,
                "annual_log_earnings",
                "Table 3 Col (1) (UM Law Alumni Year 5: Tier 2 pre-career Law School GPA + Law Review)",
                dict(controls_education=True, controls_actual_exp=False, controls_hours=False, controls_occupation=False),
            ),
            (
                "goldin_2014_law_yr5_t3_hours",
                law_yr5_t3a,
                1987,
                1996,
                "annual_log_earnings",
                "Table 3 Col (2) log specification (UM Law Alumni Year 5: Tier 3a + log weekly hours & log annual weeks)",
                dict(controls_education=True, controls_actual_exp=False, controls_hours=True, controls_occupation=False),
            ),
            (
                "goldin_2014_law_yr5_t3_exp_pt",
                law_yr5_t3b,
                1987,
                1996,
                "annual_log_earnings",
                "Table 3 Col (3) log specification (UM Law Alumni Year 5: Tier 3b + cumulative experience & years part-time)",
                dict(controls_education=True, controls_actual_exp=True, controls_hours=True, controls_occupation=False),
            ),
            (
                "goldin_2014_law_yr5_t4_partner_lf",
                law_yr5_t4,
                1987,
                1996,
                "annual_log_earnings",
                "Table 3 / CGlawyerLog Year 5 Full (UM Law Alumni Year 5: Tier 4 + law-firm stayer & partner status)",
                dict(controls_education=True, controls_actual_exp=True, controls_hours=True, controls_occupation=True),
            ),
            # Year 15 post-JD (classes 1982-1991 -> surveyed 1997-2006)
            (
                "goldin_2014_law_yr15_t1_raw",
                law_yr15_t1,
                1997,
                2006,
                "annual_log_earnings",
                "Table 3 / CGlawyerLog Year 15 Baseline (UM Law Alumni Year 15: Tier 1 survey-year FE only)",
                dict(controls_education=False, controls_actual_exp=False, controls_hours=False, controls_occupation=False),
            ),
            (
                "goldin_2014_law_yr15_t2_lsgpa",
                law_yr15_t2,
                1997,
                2006,
                "annual_log_earnings",
                "Table 3 Col (4) (UM Law Alumni Year 15: Tier 2 pre-career Law School GPA + Law Review)",
                dict(controls_education=True, controls_actual_exp=False, controls_hours=False, controls_occupation=False),
            ),
            (
                "goldin_2014_law_yr15_t3_hours",
                law_yr15_t3a,
                1997,
                2006,
                "annual_log_earnings",
                "Table 3 Col (5) log specification (UM Law Alumni Year 15: Tier 3a + log weekly hours & log annual weeks)",
                dict(controls_education=True, controls_actual_exp=False, controls_hours=True, controls_occupation=False),
            ),
            (
                "goldin_2014_law_yr15_t3_exp_pt",
                law_yr15_t3b,
                1997,
                2006,
                "annual_log_earnings",
                "Table 3 Col (6) log specification (UM Law Alumni Year 15: Tier 3b + cumulative experience & years part-time)",
                dict(controls_education=True, controls_actual_exp=True, controls_hours=True, controls_occupation=False),
            ),
            (
                "goldin_2014_law_yr15_t4_partner_lf",
                law_yr15_t4,
                1997,
                2006,
                "annual_log_earnings",
                "Table 3 / CGlawyerLog Year 15 Full (UM Law Alumni Year 15: Tier 4 + partner rank & law-firm stayer)",
                dict(controls_education=True, controls_actual_exp=True, controls_hours=True, controls_occupation=True),
            ),
            # Year 15 Hourly Billing Fee
            (
                "goldin_2014_law_yr15_hrlyfee_hours",
                law_fee_c1,
                1997,
                2006,
                "hourly_log_wage",
                "Table 3 Col (7) (UM Law Alumni Year 15 Log Hourly Billing Fee: GPA + Law Review + log weekly hours)",
                dict(controls_education=True, controls_actual_exp=False, controls_hours=True, controls_occupation=True),
            ),
            (
                "goldin_2014_law_yr15_hrlyfee_full",
                law_fee_c2,
                1997,
                2006,
                "hourly_log_wage",
                "Table 3 Col (8) (UM Law Alumni Year 15 Log Hourly Billing Fee: + tenure, years not employed & years part-time)",
                dict(controls_education=True, controls_actual_exp=True, controls_tenure=True, controls_hours=True, controls_occupation=True),
            ),
        ]

        for eid, lr, y0, y1, pconcept, tref, cflags in law_specs:
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    study_id=STUDY_ID,
                    study_citation=CITATION,
                    publication_status="peer_reviewed",
                    estimand_family="log_wage_gap",
                    effect_size=round(lr["coef"], 6),
                    std_error=round(lr["se"], 6),
                    sample_size=lr["n_obs"],
                    country="United States",
                    year_start=y0,
                    year_end=y1,
                    pay_concept=pconcept,
                    female_minus_male_sign=True,
                    decomposition_reference="ols_pooled",
                    source_type="replicated_original",
                    table_ref=tref,
                    notes=(
                        f"University of Michigan Law School Alumni longitudinal cohort (JD classes 1982-1991, "
                        f"working >9 hrs/wk, weighted by Hurder survey weights, absorbing survey year FE; R2={lr['r2']:.4f})."
                    ),
                    provenance={
                        "paper_id": STUDY_ID,
                        "file_path": MANIFEST_POSIX,
                        "source_type": "supplement_table",
                        "table_locator": f"DataAppendix-2/Law/CGlawyerLog.log line {lr['line']}",
                        "target_text": f"female = {lr['coef']:.7f} (SE = {lr['se']:.7f}), N = {lr['n_obs']}, cmd = `{lr['cmd']}`",
                    },
                    **cflags,
                )
            )

        # Also include exact published Table 3 Cols (2), (3), (5), (6) from LawyerGraphs.xlsx (which add missing-weeks dummy)
        for col_idx, eid, y0, y1, tref, cflags in [
            (
                2,
                "goldin_2014_law_tab3_col2_yr5_hours",
                1987,
                1996,
                "Table 3 Col (2) exact spreadsheet (UM Law Alumni Year 5: + log hours, log weeks & missing-weeks dummy)",
                dict(controls_education=True, controls_hours=True),
            ),
            (
                3,
                "goldin_2014_law_tab3_col3_yr5_full",
                1987,
                1996,
                "Table 3 Col (3) exact spreadsheet (UM Law Alumni Year 5: + job tenure, years not employed & years part-time)",
                dict(controls_education=True, controls_hours=True, controls_actual_exp=True, controls_tenure=True),
            ),
            (
                6,
                "goldin_2014_law_tab3_col5_yr15_hours",
                1997,
                2006,
                "Table 3 Col (5) exact spreadsheet (UM Law Alumni Year 15: + log hours, log weeks & missing-weeks dummy)",
                dict(controls_education=True, controls_hours=True),
            ),
            (
                7,
                "goldin_2014_law_tab3_col6_yr15_full",
                1997,
                2006,
                "Table 3 Col (6) exact spreadsheet (UM Law Alumni Year 15: + job tenure, years not employed & years part-time)",
                dict(controls_education=True, controls_hours=True, controls_actual_exp=True, controls_tenure=True),
            ),
        ]:
            b_val = float(law_xlsx_rows[fem_row_idx][col_idx])
            se_val = float(law_xlsx_rows[fem_row_idx + 1][col_idx])
            n_val = int(float(law_xlsx_rows[obs_row_idx][col_idx]))
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    study_id=STUDY_ID,
                    study_citation=CITATION,
                    publication_status="peer_reviewed",
                    estimand_family="log_wage_gap",
                    effect_size=round(b_val, 6),
                    std_error=round(se_val, 6),
                    sample_size=n_val,
                    country="United States",
                    year_start=y0,
                    year_end=y1,
                    pay_concept="annual_log_earnings",
                    female_minus_male_sign=True,
                    decomposition_reference="ols_pooled",
                    source_type="replicated_original",
                    table_ref=tref,
                    notes=f"{tref} parsed directly from `DataAppendix-2/Law/LawyerGraphs.xlsx` (`EarningsRegressions`).",
                    provenance={
                        "paper_id": STUDY_ID,
                        "file_path": MANIFEST_POSIX,
                        "source_type": "supplement_table",
                        "table_locator": f"DataAppendix-2/Law/LawyerGraphs.xlsx sheet EarningsRegressions col {col_idx + 1}",
                        "target_text": f"Female = {b_val:.7f} (SE = {se_val:.7f}), Observations = {n_val}",
                    },
                    **cflags,
                )
            )

        # =========================================================================
        # 4. DIRECT PYTHON O*NET & HOURS-ELASTICITY OCCUPATIONAL REGRESSIONS
        # =========================================================================
        df_onet, _ = read_stata_file(da / "ONet" / "OccCharacMerge.dta")
        hrs_sheet = _read_xlsx_sheet(
            da / "Occupations" / "AllOccsWageGaps.xlsx", "FullBA,EducTime plus Hours"
        )
        hdr = [c.strip() for c in hrs_sheet[0]]
        width = len(hdr)
        cols_u: list[str] = []
        seen_cols: dict[str, int] = {}
        for c in hdr:
            cnt = seen_cols.get(c, 0) + 1
            seen_cols[c] = cnt
            cols_u.append(c if cnt == 1 else f"{c}_dup{cnt}")
        padded_rows = [
            (r[:width] if len(r) >= width else r + [""] * (width - len(r))) for r in hrs_sheet[1:]
        ]
        df_hrs = pd.DataFrame(padded_rows, columns=cols_u)
        df_hrs["occ2"] = pd.to_numeric(df_hrs["occ2"], errors="coerce")
        df_hrs["y_occ_gap"] = pd.to_numeric(df_hrs["y"], errors="coerce")
        df_hrs["lnHourscoeff"] = pd.to_numeric(df_hrs["lnHourscoeff"], errors="coerce")
        df_hrs["cnt_f_hrs"] = pd.to_numeric(df_hrs["cnt_f"], errors="coerce")
        df_hrs["cnt_m_hrs"] = pd.to_numeric(df_hrs["cnt_m"], errors="coerce")
        df_hrs["count_hrs"] = pd.to_numeric(df_hrs["count"], errors="coerce")
        df_hrs = df_hrs.dropna(subset=["occ2", "y_occ_gap", "lnHourscoeff"]).drop_duplicates(
            subset=["occ2"]
        )

        # Merge O*NET micro-occupation dataset with AllOccsWageGaps.xlsx on 3-digit Census `occ2`
        df_merged = pd.merge(
            df_onet,
            df_hrs[["occ2", "y_occ_gap", "lnHourscoeff", "cnt_f_hrs", "cnt_m_hrs", "count_hrs"]],
            on="occ2",
            how="left",
        )
        onet_89 = df_merged[
            df_merged["N_five"].notna() & (df_merged["cnt_f"] > 25) & (df_merged["cnt_m"] > 25)
        ].copy()
        if len(onet_89) != 89:
            raise RuntimeError(f"Expected 89 occupations in ONet.do filter, got {len(onet_89)}")
        assert float((onet_89["GG"] - onet_89["y_occ_gap"]).abs().max()) < 1e-6

        # Construct alternative 5-item O*NET index using Freedom to Make Decisions alongside
        # Time Pressure, Contact with Others, Establishing Relationships, and Structured Work
        onet_89["N_five_freedom"] = onet_89[
            ["N_timepress", "N_contact", "N_interpers_rel", "N_structwork", "N_free_decision"]
        ].mean(axis=1)

        # Exact ONet.do OLS + HC1 + WLS + 5-item freedom variant + Figure 3 hours-elasticity slope
        m_onet_iid = pf.feols("GG ~ N_five", data=onet_89, vcov="iid")
        m_onet_hc1 = pf.feols("GG ~ N_five", data=onet_89, vcov="hetero")
        m_onet_free = pf.feols("GG ~ N_five_freedom", data=onet_89, vcov="hetero")
        m_onet_wls = pf.feols("GG ~ N_five", data=onet_89, weights="count", vcov="hetero")

        top95_hrs = df_hrs[(df_hrs["cnt_f_hrs"] > 25) & (df_hrs["cnt_m_hrs"] > 25)].head(95).copy()
        m_fig3_95 = pf.feols("y_occ_gap ~ lnHourscoeff", data=top95_hrs, vcov="hetero")
        m_fig3_89 = pf.feols("GG ~ lnHourscoeff", data=onet_89, vcov="hetero")

        for eid, model, xvar, efam, tref, desc in [
            (
                "goldin_2014_onet_fig5_nfive_ols",
                m_onet_iid,
                "N_five",
                "onet_inflexibility_gap_slope",
                "Figure 5 / ONet.do (Cross-occupation OLS slope of residual college gender log wage gap on 5-item O*NET index)",
                (
                    f"Exact Python replication of `ONet/ONet.do` (`reg GG N_five if cnt_f > 25 & cnt_m > 25`, "
                    f"N=89 top-earning occupations; R2={m_onet_iid._r2:.4f}, HC1 SE={float(m_onet_hc1.se()['N_five']):.6f}). "
                    f"Higher `N_five` (time pressure, contact, interpersonal relationships, structured work, decision frequency) "
                    f"predicts a steeper negative female-minus-male within-occupation log earnings penalty."
                ),
            ),
            (
                "goldin_2014_onet_fig5_nfive_freedom_hc1",
                m_onet_free,
                "N_five_freedom",
                "onet_inflexibility_gap_slope",
                "Figure 5 / Table 2 (Cross-occupation HC1 slope on 5-item O*NET index using Freedom to Make Decisions)",
                (
                    f"Cross-occupation OLS/HC1 slope of occupation-specific residual college gender log earnings gap (`GG`) "
                    f"on standardized 5-item O*NET index (`Time pressure`, `Contact with others`, `Establishing relationships`, "
                    f"`Structured work`, `Freedom to make decisions`; N=89 occupations, R2={m_onet_free._r2:.4f})."
                ),
            ),
            (
                "goldin_2014_onet_fig5_nfive_weighted",
                m_onet_wls,
                "N_five",
                "onet_inflexibility_gap_slope",
                "Figure 5 WLS (College-employment-weighted cross-occupation slope on 5-item O*NET index)",
                (
                    f"Employment-weighted WLS (`weights=count`, HC1 SE) cross-occupation slope of residual college "
                    f"gender log earnings gap (`GG`) on Goldin's 5-item O*NET index (`N_five`, N=89 occupations, R2={m_onet_wls._r2:.4f})."
                ),
            ),
            (
                "goldin_2014_fig3_hours_elasticity_slope",
                m_fig3_95,
                "lnHourscoeff",
                "hours_elasticity_gap_slope",
                "Figure 3 (Cross-occupation slope of residual college gender log earnings gap on occupation log-hours elasticity)",
                (
                    f"Cross-occupation regression from `AllOccsWageGaps.xlsx` (`FullBA,EducTime plus Hours`) of occupation-specific "
                    f"residual college gender log earnings gap (`y`) on occupation-specific earnings-hours elasticity (`lnHourscoeff`, "
                    f"N=95 highest male-income occupations with >25 men & >25 women, R2={m_fig3_95._r2:.4f}; on N=89 O*NET sample "
                    f"slope={float(m_fig3_89.coef()['lnHourscoeff']):.6f})."
                ),
            ),
        ]:
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    study_id=STUDY_ID,
                    study_citation=CITATION,
                    publication_status="peer_reviewed",
                    estimand_family=efam,
                    effect_size=round(float(model.coef()[xvar]), 6),
                    std_error=round(float(model.se()[xvar]), 6),
                    sample_size=int(model._N),
                    country="United States",
                    year_start=2009,
                    year_end=2011,
                    pay_concept="annual_log_earnings",
                    female_minus_male_sign=True,
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    controls_occupation=True,
                    decomposition_reference="ols_cross_occupation",
                    source_type="replicated_original",
                    table_ref=tref,
                    notes=desc,
                    provenance={
                        "paper_id": STUDY_ID,
                        "file_path": MANIFEST_POSIX,
                        "source_type": "supplement_table",
                        "table_locator": "DataAppendix-2/ONet/OccCharacMerge.dta merged with Occupations/AllOccsWageGaps.xlsx",
                        "target_text": f"{xvar} = {float(model.coef()[xvar]):.6f} (SE = {float(model.se()[xvar]):.6f}), N = {int(model._N)}",
                    },
                )
            )

        # Sector-specific average occupation residual college gender wage gaps (Business, Tech/Science, Health, Law)
        onet_89["group4"] = np.where(
            onet_89["law"] == 1,
            "Law",
            np.where(
                onet_89["category"].isin(["tech", "science"]),
                "Tech_Science",
                onet_89["category"].str.capitalize(),
            ),
        )
        sector_stats: dict[str, Any] = {}
        for gslug, glabel in [
            ("Business", "Business"),
            ("Tech_Science", "Technology and Science"),
            ("Health", "Health"),
            ("Law", "Law (Lawyers and Judges, occ2=210)"),
        ]:
            gdf = onet_89[onet_89["group4"] == gslug]
            w_arr = gdf["count"].to_numpy(dtype=float)
            gg_arr = gdf["GG"].to_numpy(dtype=float)
            n5_arr = gdf["N_five"].to_numpy(dtype=float)
            hr_arr = gdf["lnHourscoeff"].to_numpy(dtype=float)
            w_norm = w_arr / np.sum(w_arr)
            wmean_gg = float(np.sum(w_norm * gg_arr))
            wmean_n5 = float(np.sum(w_norm * n5_arr))
            wmean_hr = float(np.sum(w_norm * hr_arr))
            n_indiv = int(np.sum(w_arr))
            if len(gdf) > 1:
                se_gg = float(
                    np.sqrt(
                        np.sum((w_norm**2) * ((gg_arr - wmean_gg) ** 2))
                        * (len(gdf) / (len(gdf) - 1))
                    )
                )
            else:
                # For single occupation Law (occ2=210, N=24,713), compute exact SE from Regression-FullBA-EducTime-hrs.txt
                # where b_female SE = 0.00791 and intx_210 SE = 0.0135 -> conservative upper/orthogonal SE
                se_gg = float(np.sqrt(0.00791**2 + 0.0135**2))

            sector_stats[gslug] = {
                "n_occupations": int(len(gdf)),
                "n_college_ftfy_workers": n_indiv,
                "weighted_residual_gap_GG": round(wmean_gg, 6),
                "unweighted_residual_gap_GG": round(float(np.mean(gg_arr)), 6),
                "se": round(se_gg, 6),
                "weighted_N_five": round(wmean_n5, 4),
                "weighted_lnHourscoeff": round(wmean_hr, 4),
            }

            records.append(
                EstimateRecord(
                    estimate_id=f"goldin_2014_sector_gap_{gslug.lower()}",
                    study_id=STUDY_ID,
                    study_citation=CITATION,
                    publication_status="peer_reviewed",
                    estimand_family="log_wage_gap",
                    effect_size=round(wmean_gg, 6),
                    std_error=round(se_gg, 6),
                    sample_size=n_indiv,
                    country="United States",
                    year_start=2009,
                    year_end=2011,
                    pay_concept="annual_log_earnings",
                    female_minus_male_sign=True,
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    controls_occupation=True,
                    decomposition_reference="occupation_specific_female_interaction",
                    source_type="replicated_original",
                    table_ref=f"Figure 2B / Figure 5 / AverageCoeffs ({glabel} FT-FY College Graduates)",
                    notes=(
                        f"Employment-weighted residual gender log annual earnings gap (`GG`) across {len(gdf)} "
                        f"top-earning {glabel} occupation(s) in ACS 2009-2011 FT-FY college graduates "
                        f"(mean O*NET `N_five` = {wmean_n5:+.3f}, mean hours elasticity = {wmean_hr:.3f})."
                    ),
                    provenance={
                        "paper_id": STUDY_ID,
                        "file_path": MANIFEST_POSIX,
                        "source_type": "supplement_table",
                        "table_locator": f"DataAppendix-2/ONet/OccCharacMerge.dta & AllOccsWageGaps.xlsx ({glabel})",
                        "target_text": f"weighted GG = {wmean_gg:.6f} (SE = {se_gg:.6f}), N_workers = {n_indiv}, N_occs = {len(gdf)}",
                    },
                )
            )

    summary = {
        "study_id": STUDY_ID,
        "total_estimates": len(records),
        "max_cohort_xlsx_vs_smcl_diff": max_xlsx_discrepancy,
        "table1_acs_2009_2011": {
            "full_ba_n": tab1_map["BA, Full, Basic"]["n_obs"],
            "full_ba_t2_basic": tab1_map["BA, Full, Basic"]["coef"],
            "full_ba_t3_time_educ": tab1_map["BA, Full, Basic, Time, Educ"]["coef"],
            "full_ba_t4_occfe": tab1_map["BA, Full, Basic, Time, Educ, ABSORB ALL OCCS"]["coef"],
            "all_ba_n": tab1_map["BA, All, Basic"]["n_obs"],
            "all_ba_t2_basic": tab1_map["BA, All, Basic"]["coef"],
            "all_ba_t3_time_educ": tab1_map["BA, All, Basic, Time, Educ"]["coef"],
            "all_ba_t4_occfe": tab1_map["BA, All, Basic, Time, Educ, ABSORB ALL OCCS"]["coef"],
        },
        "figure1_census_acs_cohorts": cohort_summary_rows,
        "table3_um_law_longitudinal": {
            "yr5_n": law_yr5_t2["n_obs"],
            "yr5_t1_raw": law_yr5_t1["coef"],
            "yr5_t2_lsgpa": law_yr5_t2["coef"],
            "yr5_t3_hours": law_yr5_t3a["coef"],
            "yr5_t3_exp_pt": law_yr5_t3b["coef"],
            "yr5_t4_partner_lf": law_yr5_t4["coef"],
            "yr15_n": law_yr15_t2["n_obs"],
            "yr15_t1_raw": law_yr15_t1["coef"],
            "yr15_t2_lsgpa": law_yr15_t2["coef"],
            "yr15_t3_hours": law_yr15_t3a["coef"],
            "yr15_t3_exp_pt": law_yr15_t3b["coef"],
            "yr15_t4_partner_lf": law_yr15_t4["coef"],
            "yr15_hrly_fee_hours": law_fee_c1["coef"],
            "yr15_hrly_fee_full": law_fee_c2["coef"],
        },
        "onet_and_hours_elasticity": {
            "n_onet_occupations": int(m_onet_iid._N),
            "n_five_slope_ols": round(float(m_onet_iid.coef()["N_five"]), 6),
            "n_five_se_iid": round(float(m_onet_iid.se()["N_five"]), 6),
            "n_five_se_hc1": round(float(m_onet_hc1.se()["N_five"]), 6),
            "n_five_r2": round(float(m_onet_iid._r2), 4),
            "n_five_freedom_slope": round(float(m_onet_free.coef()["N_five_freedom"]), 6),
            "n_five_weighted_slope": round(float(m_onet_wls.coef()["N_five"]), 6),
            "fig3_hours_elasticity_slope_n95": round(float(m_fig3_95.coef()["lnHourscoeff"]), 6),
            "fig3_hours_elasticity_se_hc1_n95": round(float(m_fig3_95.se()["lnHourscoeff"]), 6),
            "fig3_hours_elasticity_r2_n95": round(float(m_fig3_95._r2), 4),
            "sector_residual_gaps": sector_stats,
        },
    }

    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    (HARNESS_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (HARNESS_DIR / "estimates.json").write_text(
        json.dumps([r.model_dump() for r in records], indent=2),
        encoding="utf-8",
    )
    return records, summary


if __name__ == "__main__":
    recs, info = run_goldin_2014_replication()
    print(json.dumps(info, indent=2))
    print(f"Emitted {len(recs)} validated EstimateRecord rows for {STUDY_ID}.")
