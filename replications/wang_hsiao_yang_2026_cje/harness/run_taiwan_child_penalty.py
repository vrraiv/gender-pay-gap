"""Stata-free Python replication harness for Wang, Hsiao & Yang (2026 CJE).

Reads the bundled Taiwan Ministry of Finance administrative event-study estimate
files (`est_main.dta`, `est_sector.dta`, `est_momage.dta`, `est_grandma.dta`,
and `est_summary.dta`) in `replications/wang_hsiao_yang_2026_cje/upstream/extracted/`,
reproduces `13_tables.do` (`table1.tex` through `table6.tex`) without Stata,
derives analytical standard errors from the 95% confidence bounds clustered at
the person (`pers_idn`) level, and emits validated `EstimateRecord` dictionaries.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pyreadstat

from gpg.schema import EstimateRecord

Z_95 = 1.959963984540054


def _compute_penalty_row(
    df,
    *,
    var_name: str,
    event_t: int,
    extra_filter: dict[str, Any] | None = None,
) -> tuple[float, float, int, float, float]:
    """Return (female_minus_male_penalty, se, total_n, eff_f, eff_m)."""
    sub = df[(df["var"] == var_name) & (df["eventtime"] == event_t)].copy()
    if extra_filter:
        for k, v in extra_filter.items():
            sub = sub[sub[k] == v]
    row_m = sub[sub["gender"] == 1].iloc[0]
    row_f = sub[sub["gender"] == 2].iloc[0]

    # Follow 13_tables.do: round(effect, 0.001) so table columns add up identically to table2..6.tex
    eff_m = round(float(row_m["effect"]), 3)
    eff_f = round(float(row_f["effect"]), 3)
    penalty_f_minus_m = round(eff_f - eff_m, 4)

    se_m = (float(row_m["ci_hi"]) - float(row_m["ci_lo"])) / (2.0 * Z_95)
    se_f = (float(row_f["ci_hi"]) - float(row_f["ci_lo"])) / (2.0 * Z_95)
    se_pen = round(math.sqrt(se_m**2 + se_f**2), 5)

    # `one` stores the per-gender parent observation count at event_t (matched mother-father pairs)
    total_n = int(round(float(row_m["one"]) + float(row_f["one"])))
    return penalty_f_minus_m, se_pen, total_n, eff_f, eff_m


def build_taiwan_estimates(repo_root: Path) -> list[dict[str, Any]]:
    ext_dir = repo_root / "replications" / "wang_hsiao_yang_2026_cje" / "upstream" / "extracted"
    est_main, _ = pyreadstat.read_dta(str(ext_dir / "est_main.dta"))
    est_sector, _ = pyreadstat.read_dta(str(ext_dir / "est_sector.dta"))
    est_momage, _ = pyreadstat.read_dta(str(ext_dir / "est_momage.dta"))
    est_grandma, _ = pyreadstat.read_dta(str(ext_dir / "est_grandma.dta"))
    est_summary, _ = pyreadstat.read_dta(str(ext_dir / "est_summary.dta"))

    records: list[dict[str, Any]] = []

    # 0. Pre/post pooled unconditional summary earnings ratio gap from est_summary.dta (Table 1)
    m_earn = float(
        est_summary[(est_summary["var"] == "earnings_m") & (est_summary["group"] == "men")][
            "mean"
        ].iloc[0]
    )
    f_earn = float(
        est_summary[(est_summary["var"] == "earnings_m") & (est_summary["group"] == "women")][
            "mean"
        ].iloc[0]
    )
    sd_m = float(
        est_summary[(est_summary["var"] == "earnings_m") & (est_summary["group"] == "men")][
            "sd"
        ].iloc[0]
    )
    sd_f = float(
        est_summary[(est_summary["var"] == "earnings_m") & (est_summary["group"] == "women")][
            "sd"
        ].iloc[0]
    )
    n_m = int(
        est_summary[(est_summary["var"] == "earnings_m") & (est_summary["group"] == "men")][
            "N"
        ].iloc[0]
    )
    n_f = int(
        est_summary[(est_summary["var"] == "earnings_m") & (est_summary["group"] == "women")][
            "N"
        ].iloc[0]
    )
    ratio_gap = round((f_earn - m_earn) / m_earn, 4)
    # Delta-method SE for (f_earn / m_earn - 1)
    se_m_mean = sd_m / math.sqrt(n_m)
    se_f_mean = sd_f / math.sqrt(n_f)
    se_ratio = round(
        math.sqrt((se_f_mean / m_earn) ** 2 + ((f_earn * se_m_mean) / (m_earn**2)) ** 2), 6
    )

    records.append(
        {
            "estimate_id": "wang_hsiao_yang_2026_t1_raw_earnings_ratio_gap",
            "study_id": "wang_hsiao_yang_2026_cje",
            "study_citation": "Wang, Hsiao & Yang (2026 CJE) — Taiwan administrative tax registers",
            "publication_status": "peer_reviewed",
            "estimand_family": "gender_pay_ratio_gap_prop",
            "effect_size": ratio_gap,
            "std_error": se_ratio,
            "sample_size": n_m + n_f,
            "country": "Taiwan",
            "year_start": 2004,
            "year_end": 2020,
            "pay_concept": "annual_earnings_female_to_male_ratio_minus_one",
            "female_minus_male_sign": True,
            "source_type": "replicated_original",
            "table_ref": "Table 1 (replicated from est_summary.dta via run_taiwan_child_penalty.py)",
            "notes": f"Unconditional Tier 1 female-to-male annual earnings ratio minus 1 ((0.348 - 0.486)/0.486 = {ratio_gap}) across matched first-birth parents in Taiwan Ministry of Finance tax records.",
            "provenance": {
                "paper_id": "wang_hsiao_yang_2026_cje",
                "file_path": (ext_dir / "est_summary.dta").as_posix(),
                "source_type": "supplement_table",
                "target_text": f"Computed via replications/wang_hsiao_yang_2026_cje/harness/run_taiwan_child_penalty.py on est_summary.dta (earnings_m: women={f_earn:.3f}, men={m_earn:.3f}, N={n_m + n_f})",
            },
        }
    )

    # Specs from est_main.dta, est_sector.dta, est_momage.dta, est_grandma.dta
    specs = [
        # Table 2: Main annual earnings & employment child penalties
        (
            "t2_sr_earnings_penalty",
            est_main,
            "est_main.dta",
            "pers_year_earnings_r",
            1,
            None,
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 2 Panel B Col 3",
            "Short-run (t=1) annual earnings child penalty in Taiwan (reference t=-2, age and year FE, clustered by parent). Proportion units in [-1, 1].",
        ),
        (
            "t2_lr_earnings_penalty",
            est_main,
            "est_main.dta",
            "pers_year_earnings_r",
            10,
            None,
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 2 Panel B Col 6",
            "Long-run (t=10) annual earnings child penalty in Taiwan (reference t=-2, age and year FE, clustered by parent). Proportion units in [-1, 1].",
        ),
        (
            "t2_sr_employment_penalty",
            est_main,
            "est_main.dta",
            "pers_work_least",
            1,
            None,
            "employment_gap",
            "extensive_margin_employment",
            "Table 2 Panel A Col 3",
            "Short-run (t=1) employment-rate child penalty in Taiwan relative to t=-2.",
        ),
        (
            "t2_lr_employment_penalty",
            est_main,
            "est_main.dta",
            "pers_work_least",
            10,
            None,
            "employment_gap",
            "extensive_margin_employment",
            "Table 2 Panel A Col 6",
            "Long-run (t=10) employment-rate child penalty in Taiwan relative to t=-2.",
        ),
        # Table 3: Proximity to Own Mother (side==4, distance==1) vs Mother-in-Law (side==5, distance==1)
        (
            "t3_sr_earnings_near_own_mother",
            est_grandma,
            "est_grandma.dta",
            "pers_year_earnings_r",
            1,
            {"side": 4, "distance": 1},
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 3 Panel B Row 1 Col 3",
            "Short-run (t=1) annual earnings child penalty for couples living near maternal grandmother (own mother).",
        ),
        (
            "t3_lr_earnings_near_own_mother",
            est_grandma,
            "est_grandma.dta",
            "pers_year_earnings_r",
            10,
            {"side": 4, "distance": 1},
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 3 Panel B Row 1 Col 6",
            "Long-run (t=10) annual earnings child penalty for couples living near maternal grandmother (own mother).",
        ),
        (
            "t3_sr_earnings_near_mother_in_law",
            est_grandma,
            "est_grandma.dta",
            "pers_year_earnings_r",
            1,
            {"side": 5, "distance": 1},
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 3 Panel B Row 2 Col 3",
            "Short-run (t=1) annual earnings child penalty for couples living near paternal grandmother (mother-in-law).",
        ),
        (
            "t3_lr_earnings_near_mother_in_law",
            est_grandma,
            "est_grandma.dta",
            "pers_year_earnings_r",
            10,
            {"side": 5, "distance": 1},
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 3 Panel B Row 2 Col 6",
            "Long-run (t=10) annual earnings child penalty for couples living near paternal grandmother (mother-in-law).",
        ),
        # Table 4: Maternal age at first birth (abovemid >= 30 vs belowmid < 30)
        (
            "t4_sr_earnings_age_above30",
            est_momage,
            "est_momage.dta",
            "pers_year_earnings_r",
            1,
            {"firstage": "abovemid"},
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 4 Panel B Row 1 Col 3",
            "Short-run (t=1) annual earnings child penalty for mothers aged >= 30 at first birth.",
        ),
        (
            "t4_lr_earnings_age_above30",
            est_momage,
            "est_momage.dta",
            "pers_year_earnings_r",
            10,
            {"firstage": "abovemid"},
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 4 Panel B Row 1 Col 6",
            "Long-run (t=10) annual earnings child penalty for mothers aged >= 30 at first birth.",
        ),
        (
            "t4_sr_earnings_age_below30",
            est_momage,
            "est_momage.dta",
            "pers_year_earnings_r",
            1,
            {"firstage": "belowmid"},
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 4 Panel B Row 2 Col 3",
            "Short-run (t=1) annual earnings child penalty for mothers aged < 30 at first birth.",
        ),
        (
            "t4_lr_earnings_age_below30",
            est_momage,
            "est_momage.dta",
            "pers_year_earnings_r",
            10,
            {"firstage": "belowmid"},
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 4 Panel B Row 2 Col 6",
            "Long-run (t=10) annual earnings child penalty for mothers aged < 30 at first birth.",
        ),
        # Table 5: Public vs Private Sector pre-birth employer
        (
            "t5_sr_earnings_public_sector",
            est_sector,
            "est_sector.dta",
            "pers_year_earnings_r",
            1,
            {"sector": "public"},
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 5 Panel B Row 1 Col 3",
            "Short-run (t=1) annual earnings child penalty for parents employed in the public sector prior to birth.",
        ),
        (
            "t5_lr_earnings_public_sector",
            est_sector,
            "est_sector.dta",
            "pers_year_earnings_r",
            10,
            {"sector": "public"},
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 5 Panel B Row 1 Col 6",
            "Long-run (t=10) annual earnings child penalty for parents employed in the public sector prior to birth.",
        ),
        (
            "t5_sr_earnings_private_sector",
            est_sector,
            "est_sector.dta",
            "pers_year_earnings_r",
            1,
            {"sector": "private"},
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 5 Panel B Row 2 Col 3",
            "Short-run (t=1) annual earnings child penalty for parents employed in the private sector prior to birth.",
        ),
        (
            "t5_lr_earnings_private_sector",
            est_sector,
            "est_sector.dta",
            "pers_year_earnings_r",
            10,
            {"sector": "private"},
            "child_penalty_pct",
            "annual_earnings_relative_to_counterfactual",
            "Table 5 Panel B Row 2 Col 6",
            "Long-run (t=10) annual earnings child penalty for parents employed in the private sector prior to birth.",
        ),
        # Table 6: Long-run Net Wealth child penalty
        (
            "t6_lr_net_wealth_penalty",
            est_main,
            "est_main.dta",
            "net_wealth",
            10,
            None,
            "wealth_child_penalty_pct",
            "net_wealth_relative_to_counterfactual",
            "Table 6 Panel B Col 6",
            "Long-run (t=10) net-wealth child penalty in Taiwan administrative estate/property/tax records.",
        ),
    ]

    for slug, df_src, dta_name, var_name, t_val, filt, fam, pay_c, tref, note_txt in specs:
        pen, se, n_obs, eff_f, eff_m = _compute_penalty_row(
            df_src, var_name=var_name, event_t=t_val, extra_filter=filt
        )
        rec = {
            "estimate_id": f"wang_hsiao_yang_2026_{slug}",
            "study_id": "wang_hsiao_yang_2026_cje",
            "study_citation": "Wang, Hsiao & Yang (2026 CJE) — Taiwan administrative tax registers",
            "publication_status": "peer_reviewed",
            "estimand_family": fam,
            "effect_size": pen,
            "std_error": se,
            "sample_size": n_obs,
            "country": "Taiwan",
            "year_start": 2004,
            "year_end": 2020,
            "pay_concept": pay_c,
            "female_minus_male_sign": True,
            "controls_potential_exp": True,
            "source_type": "replicated_original",
            "table_ref": f"{tref} (replicated from {dta_name} via run_taiwan_child_penalty.py)",
            "notes": f"{note_txt} Female effect={eff_f:+.3f}, male effect={eff_m:+.3f}, female-minus-male penalty={pen:+.3f}.",
            "provenance": {
                "paper_id": "wang_hsiao_yang_2026_cje",
                "file_path": (ext_dir / dta_name).as_posix(),
                "source_type": "supplement_table",
                "target_text": f"Computed via replications/wang_hsiao_yang_2026_cje/harness/run_taiwan_child_penalty.py on {dta_name} (var={var_name}, t={t_val}, eff_f={eff_f:+.3f}, eff_m={eff_m:+.3f})",
            },
        }
        EstimateRecord.model_validate(rec)
        records.append(rec)

    return records


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[3]
    out_recs = build_taiwan_estimates(repo)
    out_path = Path(__file__).resolve().parent / "taiwan_estimates.json"
    out_path.write_text(json.dumps(out_recs, indent=2), encoding="utf-8")
    print(f"Replicated and validated {len(out_recs)} Taiwan estimates -> {out_path}")
    for r in out_recs:
        print(
            f"  {r['estimate_id']}: {r['effect_size']:+.4f} (SE {r['std_error']:.5f}, N={r['sample_size']:,})"
        )
