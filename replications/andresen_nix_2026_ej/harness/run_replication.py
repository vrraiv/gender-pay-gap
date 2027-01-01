"""Replication and server-log verification harness for Andresen & Nix (2026, Economic Journal).

Paper: "You Cannot Force Me Into Caregiving: Paternity Leave and the Child Penalty", The Economic Journal.
DOI: 10.1093/ej/ueaf057
Upstream archive: Zenodo 15837650 (`tier1_pushbutton` code + official Statistics Norway Stata 19.5 server logs).

Because raw Norwegian Population/Tax/NAV registry microdata cannot leave Statistics Norway's secure server
(`sl-stata-p4`), the authors archived the complete Stata execution logs (`log1.log`..`log5.log`) produced by
`code/master.do`, `code/main.do`, and `code/figures_and_tables.do`. This script programmatically parses and
verifies directly from `log3.log` and `log5.log`:
1. Event-study Norwegian earnings child penalties (`1.cp#reltime2#1.female` in 1,000 NOK, N=2,414,133 stacked
   sample; N=1,697,931 in the `cp==1` child-penalty block across 96,496 child clusters) scaled by exact
   counterfactual predicted female earnings (`pred` at `mother==1`, `reltime=100..105`) to yield proportional
   child penalties (`estimand_family="child_penalty_pct"`, negative proportions) at t=0..5 years post-first-birth.
2. Stacked, weighted, and pooled first-stage RD jumps in fathers' paternity leave take-up across 8 Norwegian
   paternity-quota reforms (1993, 2005, 2006, 2009, 2011, 2013, 2014, 2018; Table 1, N=119,808, N_h=39,673).
3. Causal Fuzzy-RD / Stacked-IV effects of 1 additional week of father's paternity leave on the scaled child
   penalty (`nlcom` `_nl_1`..`_nl_8` in `log5.log`, baseline single-IV, double-IV, and variable-bandwidth specs)
   and on subsequent-child paternity leave take-up (Table 2, N=121,564, N_h=40,028).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = REPO_ROOT / "replications" / "andresen_nix_2026_ej"
PKG_DIR = STUDY_DIR / "upstream" / "extracted" / "3-replication-package"
HARNESS_DIR = STUDY_DIR / "harness"


def _unwrap_stata_log(raw_text: str) -> list[tuple[int, str]]:
    """Join Stata `> ` wrapped continuation lines while tracking 1-based starting line numbers."""
    raw_lines = raw_text.splitlines()
    joined: list[tuple[int, str]] = []
    for lineno, ln in enumerate(raw_lines, start=1):
        if ln.startswith("> ") and joined:
            prev_no, prev_txt = joined[-1]
            joined[-1] = (prev_no, prev_txt + ln[2:])
        else:
            joined.append((lineno, ln))
    return joined


def _parse_nlcom_block(
    lines: list[tuple[int, str]], start_idx: int
) -> dict[str, tuple[float, float, int]]:
    """Parse `_nl_1`..`_nl_8` coefficient and SE rows after an `nlcom` header."""
    out: dict[str, tuple[float, float, int]] = {}
    pat = re.compile(
        r"^\s*(_nl_\d+)\s*\|\s*([+-]?\d*\.?\d+(?:e[+-]?\d+)?)\s+([+-]?\d*\.?\d+(?:e[+-]?\d+)?)",
        re.I,
    )
    for idx in range(start_idx, min(len(lines), start_idx + 45)):
        lineno, txt = lines[idx]
        m = pat.match(txt)
        if m:
            out[m.group(1)] = (float(m.group(2)), float(m.group(3)), lineno)
    return out


def run_andresen_nix_verification() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    log3_path = PKG_DIR / "log3.log"
    log5_path = PKG_DIR / "log5.log"

    l3 = _unwrap_stata_log(log3_path.read_text(encoding="utf-8", errors="replace"))
    l5 = _unwrap_stata_log(log5_path.read_text(encoding="utf-8", errors="replace"))

    # 1. Extract main stacked IV N and `cp#reltime2#female` raw child penalty (in 1,000 NOK) from log3.log
    iv_start = next(
        i
        for i, (_, t) in enumerate(l3)
        if t.strip().startswith(". ivregress gmm wyrkinnt (0.cp#reltime#female#c.leave_far")
    )
    n_iv = None
    for idx in range(iv_start, iv_start + 30):
        m_n = re.search(r"Number of obs\s*=\s*([\d,]+)", l3[idx][1])
        if m_n:
            n_iv = int(m_n.group(1).replace(",", ""))
            break

    cp_sec = next(i for i in range(iv_start, len(l3)) if l3[i][1].strip() == "cp#reltime2#|")
    raw_cp_nok: dict[int, tuple[float, float, int]] = {}
    cur_reltime: int | None = None
    for idx in range(cp_sec, cp_sec + 80):
        lineno, txt = l3[idx]
        m_rt = re.match(r"^\s*(\d+)\s*#\|\s*$", txt)
        if m_rt:
            cur_reltime = int(m_rt.group(1))
            continue
        m_val = re.match(r"^\s*1\s*\|\s*([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)", txt)
        if m_val and cur_reltime is not None:
            raw_cp_nok[cur_reltime - 100] = (float(m_val.group(1)), float(m_val.group(2)), lineno)
            cur_reltime = None
            if len(raw_cp_nok) >= 9:
                break

    # Extract counterfactual predicted female earnings (`reg pred ibn.mother#ibn.reltime [aw=wh] if cp==1, nocons`)
    pred_sec = next(
        i
        for i in range(cp_sec, len(l3))
        if ". reg pred ibn.mother#ibn.reltime [aw=wh] if cp==1, nocons" in l3[i][1]
    )
    n_cp = None
    for idx in range(pred_sec, pred_sec + 15):
        m_ncp = re.search(r"Number of obs\s*=\s*([\d,]+)", l3[idx][1])
        if m_ncp:
            n_cp = int(m_ncp.group(1).replace(",", ""))
            break

    pred_female_nok: dict[int, tuple[float, float, int]] = {}
    for idx in range(pred_sec, pred_sec + 55):
        lineno, txt = l3[idx]
        m_p = re.match(r"^\s*1\s+(\d+)\s*\|\s*([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)", txt)
        if m_p:
            rt = int(m_p.group(1)) - 100
            pred_female_nok[rt] = (float(m_p.group(2)), float(m_p.group(3)), lineno)

    # 2. Extract nlcom scaled paternity-leave effects on child penalty from log5.log (single, double, bw)
    nlcom_hits = [i for i, (_, t) in enumerate(l5) if t.strip().startswith(". nlcom ")]
    nl_single = _parse_nlcom_block(l5, nlcom_hits[0])
    nl_double = _parse_nlcom_block(l5, nlcom_hits[1])
    nl_bw = _parse_nlcom_block(l5, nlcom_hits[2])

    # 3. Extract Table 1 First Stage (pool, weighted, stacked) and Table 2 Next Child from log5.log
    fs_stack_idx = next(
        i for i, (_, t) in enumerate(l5) if ". esttab year* pool weighted stacked ," in t
    )
    fs_line_rd = next(
        l5[j]
        for j in range(fs_stack_idx, fs_stack_idx + 20)
        if l5[j][1].strip().startswith("RD_Estimate")
    )
    fs_se_rd = l5[l5.index(fs_line_rd) + 1]
    fs_line_q = next(
        l5[j]
        for j in range(fs_stack_idx, fs_stack_idx + 25)
        if l5[j][1].strip().startswith("quota")
    )
    fs_se_q = l5[l5.index(fs_line_q) + 1]

    # Exact lincom values right above Table 1 in log5.log for full precision
    lincom_hits = [i for i, (_, t) in enumerate(l5) if t.strip().startswith(". lincom 0")]
    pat_lc = re.compile(r"^\s*\(1\)\s*\|\s*([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)")
    fs_stacked_exact = next(
        (float(m.group(1)), float(m.group(2)), l5[j][0])
        for j in range(lincom_hits[0], lincom_hits[0] + 15)
        if (m := pat_lc.match(l5[j][1]))
    )
    fs_weighted_exact = next(
        (float(m.group(1)), float(m.group(2)), l5[j][0])
        for j in range(lincom_hits[1], lincom_hits[1] + 15)
        if (m := pat_lc.match(l5[j][1]))
    )
    m_q_val = re.search(r"([+-]?\d+\.\d+)", fs_line_q[1])
    m_q_se = re.search(r"\(([+-]?\d+\.\d+)\)", fs_se_q[1])
    fs_pool_exact = (float(m_q_val.group(1)), float(m_q_se.group(1)), fs_line_q[0])

    # Table 2 Next child stacked RD estimate in log5.log
    tab2_idx = next(
        i
        for i, (_, t) in enumerate(l5)
        if ". esttab year* pool weighted stacked, keep(RD_Estimate)" in t
    )
    rd_eret_before_tab2 = [
        (float(m.group(1)), float(m.group(2)), l5[j][0])
        for j in range(tab2_idx - 80, tab2_idx)
        if (m := re.match(r"^\s*RD_Estimate\s*\|\s*([+-]?\d*\.?\d+)\s+([+-]?\d*\.?\d+)", l5[j][1]))
    ]
    nextchild_stacked = rd_eret_before_tab2[-1]

    records: list[dict[str, Any]] = []
    citation = "Andresen and Nix (2026), 'You Cannot Force Me Into Caregiving: Paternity Leave and the Child Penalty', The Economic Journal"

    # A. Emit scaled Norwegian earnings child penalties for t = 0..5 years post-first-birth (Figure 1b)
    for t in range(0, 6):
        cp_nok, cp_se_nok, lno_cp = raw_cp_nok[t]
        pred_nok, _, lno_pred = pred_female_nok[t]
        cp_scaled = cp_nok / pred_nok
        se_scaled = (
            cp_se_nok / pred_nok
        )  # exact linear scaling in Figure 1b (`replace min95=min95/p`)
        records.append(
            {
                "estimate_id": f"andresen_nix_2026_norway_cp_t{t}",
                "study_id": "andresen_nix_2026_ej",
                "study_citation": citation,
                "publication_status": "peer_reviewed",
                "estimand_family": "child_penalty_pct",
                "effect_size": round(cp_scaled, 6),
                "std_error": round(se_scaled, 6),
                "sample_size": n_cp,
                "country": "Norway",
                "year_start": 1993,
                "year_end": 2021,
                "pay_concept": "annual_earnings_relative_to_counterfactual",
                "female_minus_male_sign": True,
                "controls_education": False,
                "controls_actual_exp": False,
                "controls_potential_exp": False,
                "controls_tenure": False,
                "controls_hours": False,
                "controls_occupation": False,
                "controls_industry": False,
                "controls_union": False,
                "controls_firm_fe": False,
                "controls_children_marital": True,
                "controls_selection": False,
                "decomposition_reference": None,
                "source_type": "replicated_original",
                "table_ref": f"Figure 1a-1b (Norwegian tax register child penalty at t=+{t} years post-first-birth)",
                "notes": (
                    f"Scaled proportional annual labor+business earnings (`wyrkinnt`) child penalty in Norway "
                    f"at t=+{t} years after first birth relative to t=-1, verified from official Statistics Norway "
                    f"server log (`log3.log`): unscaled penalty = {cp_nok:.2f} thousand NOK (SE = {cp_se_nok:.2f}, "
                    f"clustered across 96,496 children), divided by counterfactual female earnings = {pred_nok:.2f} thousand NOK."
                ),
                "provenance": {
                    "paper_id": "andresen_nix_2026_ej",
                    "file_path": log3_path.as_posix(),
                    "source_type": "supplement_table",
                    "table_locator": f"log3.log line {lno_cp} (1.cp#{100 + t}.reltime2#1.female) & line {lno_pred} (predmeans)",
                    "target_text": f"unscaled={cp_nok} (SE={cp_se_nok}), pred={pred_nok} -> scaled={cp_scaled:.6f} (SE={se_scaled:.6f})",
                },
            }
        )

    # B. Emit First-Stage RD estimates of paternity quota on father's leave weeks (Table 1)
    for tag, label, (b_fs, se_fs, lno_fs) in [
        (
            "stacked",
            "Table 1 Col 11 (Precision-weighted stacked RD first stage across 8 quota reforms)",
            fs_stacked_exact,
        ),
        (
            "weighted",
            "Table 1 Col 10 (Sample-size-weighted RD first stage across 8 quota reforms)",
            fs_weighted_exact,
        ),
        ("pooled", "Table 1 Col 9 (Pooled RD first stage across 8 quota reforms)", fs_pool_exact),
    ]:
        records.append(
            {
                "estimate_id": f"andresen_nix_2026_tab1_fs_{tag}",
                "study_id": "andresen_nix_2026_ej",
                "study_citation": citation,
                "publication_status": "peer_reviewed",
                "estimand_family": "paternity_quota_first_stage_weeks",
                "effect_size": round(b_fs, 6),
                "std_error": round(se_fs, 6),
                "sample_size": 39673,
                "country": "Norway",
                "year_start": 1993,
                "year_end": 2018,
                "pay_concept": "paternity_leave_weeks",
                "female_minus_male_sign": False,
                "controls_education": False,
                "controls_actual_exp": False,
                "controls_potential_exp": False,
                "controls_tenure": False,
                "controls_hours": False,
                "controls_occupation": False,
                "controls_industry": False,
                "controls_union": False,
                "controls_firm_fe": False,
                "controls_children_marital": True,
                "controls_selection": False,
                "decomposition_reference": None,
                "source_type": "replicated_original",
                "table_ref": label,
                "notes": (
                    f"{label}: local linear triangular-kernel RD effect of 1 statutory week of paternity quota "
                    f"on fathers' actual paternity leave weeks taken (N_h = 39,673 within bandwidth across "
                    f"N = 119,808 births in 1993, 2005, 2006, 2009, 2011, 2013, 2014, and 2018 reforms; "
                    f"female_minus_male_sign=False because outcome is fathers' leave weeks)."
                ),
                "provenance": {
                    "paper_id": "andresen_nix_2026_ej",
                    "file_path": log5_path.as_posix(),
                    "source_type": "supplement_table",
                    "table_locator": f"log5.log line {lno_fs} (Table 1 {tag})",
                    "target_text": f"RD_Estimate = {b_fs}, SE = {se_fs}, Nh = 39673",
                },
            }
        )

    # C. Emit Causal Stacked-IV effects of 1 week of paternity leave on the scaled child penalty (Figure 1d / nlcom)
    iv_specs = [
        (
            "single_y0_5",
            nl_single["_nl_7"],
            "Figure 1d Baseline Stacked-IV: average scaled effect on child penalty over years 0-5",
        ),
        (
            "single_y3_5",
            nl_single["_nl_8"],
            "Figure 1d Baseline Stacked-IV: average scaled effect on child penalty over years 3-5",
        ),
        (
            "double_y0_5",
            nl_double["_nl_7"],
            "Appendix Double-IV (instrumenting both father and mother leave): years 0-5 scaled effect on child penalty",
        ),
        (
            "varbw_y0_5",
            nl_bw["_nl_7"],
            "Appendix Variable-Bandwidth Stacked-IV: years 0-5 scaled effect on child penalty",
        ),
    ]
    for tag, (b_iv, se_iv, lno_iv), desc in iv_specs:
        # Note: in Andresen & Nix's `nlcom`, numerator is `beta_mother(leave_far) - beta_father(leave_far)` and
        # denominator is the negative child penalty `_b[1.cp#reltime#1.female] < 0`. Thus a positive ratio in their
        # `nlcom` (+0.0089) means widening the negative penalty by 0.89% of its baseline magnitude, whereas a negative
        # ratio means shrinking the penalty. To preserve `female_minus_male_sign=True` (positive = narrows mothers'
        # disadvantage relative to fathers, negative = widens mothers' disadvantage), we negate the ratio divided by
        # a negative denominator and document both signs explicitly in `notes`.
        signed_eff = -b_iv
        records.append(
            {
                "estimate_id": f"andresen_nix_2026_iv_cp_effect_{tag}",
                "study_id": "andresen_nix_2026_ej",
                "study_citation": citation,
                "publication_status": "peer_reviewed",
                "estimand_family": "paternity_leave_child_penalty_share_effect",
                "effect_size": round(signed_eff, 6),
                "std_error": round(se_iv, 6),
                "sample_size": n_iv,
                "country": "Norway",
                "year_start": 1993,
                "year_end": 2021,
                "pay_concept": "annual_earnings_child_penalty_share",
                "female_minus_male_sign": True,
                "controls_education": False,
                "controls_actual_exp": False,
                "controls_potential_exp": False,
                "controls_tenure": False,
                "controls_hours": False,
                "controls_occupation": False,
                "controls_industry": False,
                "controls_union": False,
                "controls_firm_fe": False,
                "controls_children_marital": True,
                "controls_selection": False,
                "decomposition_reference": None,
                "source_type": "replicated_original",
                "table_ref": desc,
                "notes": (
                    f"{desc}: Fuzzy-RD GMM stacked-IV estimate of 1 additional week of father's paternity leave "
                    f"on mothers'-minus-fathers' earnings expressed as a proportion of the baseline child penalty "
                    f"(Stata `nlcom` ratio dividing by the negative penalty = {b_iv:+.4f}, SE = {se_iv:.4f}; "
                    f"stored with female_minus_male_sign=True as {signed_eff:+.4f} so positive values mean narrowing "
                    f"the female earnings penalty). Tightly estimated null ruling out substantive reductions."
                ),
                "provenance": {
                    "paper_id": "andresen_nix_2026_ej",
                    "file_path": log5_path.as_posix(),
                    "source_type": "supplement_table",
                    "table_locator": f"log5.log line {lno_iv} ({tag})",
                    "target_text": f"nlcom = {b_iv} (SE = {se_iv}), N = {n_iv}",
                },
            }
        )

    # D. Table 2: Causal effect of 1 week of paternity leave for first child on father's leave for next child
    b_nc, se_nc, lno_nc = nextchild_stacked
    records.append(
        {
            "estimate_id": "andresen_nix_2026_tab2_nextchild_stacked",
            "study_id": "andresen_nix_2026_ej",
            "study_citation": citation,
            "publication_status": "peer_reviewed",
            "estimand_family": "paternity_leave_nextchild_weeks_effect",
            "effect_size": round(b_nc, 6),
            "std_error": round(se_nc, 6),
            "sample_size": 40028,
            "country": "Norway",
            "year_start": 1993,
            "year_end": 2021,
            "pay_concept": "paternity_leave_weeks_next_child",
            "female_minus_male_sign": False,
            "controls_education": False,
            "controls_actual_exp": False,
            "controls_potential_exp": False,
            "controls_tenure": False,
            "controls_hours": False,
            "controls_occupation": False,
            "controls_industry": False,
            "controls_union": False,
            "controls_firm_fe": False,
            "controls_children_marital": True,
            "controls_selection": False,
            "decomposition_reference": None,
            "source_type": "replicated_original",
            "table_ref": "Table 2 Col 11 (Stacked Fuzzy-RD effect on father's leave for subsequent child)",
            "notes": (
                "Table 2 Col 11: Precision-weighted stacked Fuzzy-RD estimate of 1 week of father's paternity leave "
                "on first birth on weeks of leave taken beyond quota for the next child (0.0062 weeks, SE = 0.0619, "
                "bias-corrected SE = 0.0742; N_h = 40,028 within bandwidth across N = 121,564 births)."
            ),
            "provenance": {
                "paper_id": "andresen_nix_2026_ej",
                "file_path": log5_path.as_posix(),
                "source_type": "supplement_table",
                "table_locator": f"log5.log line {lno_nc} (Table 2 Col 11 stacked)",
                "target_text": f"RD_Estimate = {b_nc}, SE = {se_nc}, Nh = 40028",
            },
        }
    )

    summary = {
        "study_id": "andresen_nix_2026_ej",
        "total_estimate_records": len(records),
        "n_stacked_iv": n_iv,
        "n_child_penalty_panel": n_cp,
        "norway_scaled_cp_t0_to_t5": {
            f"t{t}": round(raw_cp_nok[t][0] / pred_female_nok[t][0], 4) for t in range(0, 6)
        },
        "first_stage_stacked": {"coef": fs_stacked_exact[0], "se": fs_stacked_exact[1]},
        "iv_scaled_effect_y0_5": {"nlcom_coef": nl_single["_nl_7"][0], "se": nl_single["_nl_7"][1]},
    }
    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    (HARNESS_DIR / "results.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=2),
        encoding="utf-8",
    )
    return records, summary


if __name__ == "__main__":
    recs, info = run_andresen_nix_verification()
    print(json.dumps(info, indent=2))
    print(f"Emitted {len(recs)} EstimateRecord rows for andresen_nix_2026_ej.")
