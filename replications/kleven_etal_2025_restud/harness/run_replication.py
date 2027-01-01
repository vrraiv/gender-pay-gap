"""Replication and verification harness for Kleven, Landais & Leite-Mariante (2025, ReStud).

Paper: "The Child Penalty Atlas", Review of Economic Studies, 92(5), 3174-3207.
DOI: 10.1093/restud/rdae104
Upstream archive: Zenodo 13742225 + Child Penalty Atlas 134-country export (estimates_.csv, penalty_.csv, metadata_.csv).

This script:
1. Replicates the exact event-study aggregation formulas from `Code/Loop/panel_loop.R` and
   `Code/Combine/Combine_Penalty_all.R` on `estimates_.csv` (4,480 gender x event-time rows across
   134 countries and 6 continents), cross-verifying the difference-in-differences summary child
   penalty against `penalty_.csv` (`round(P_did * 100)`).
2. Recovers exact event-time standard errors from the `glht` 95% confidence bounds in `estimates_.csv`:
   `se_{g,t} = (confHigh_{g,t} - confLow_{g,t}) / (2 * z_{0.975})`, and because male and female
   event-study equations are fully saturated by gender (`feols(depvar ~ t_es*female | age_female + year_female)`),
   computes exact standard errors for the female-minus-male child penalty at horizon t:
   `P_t = r_female(t) - r_male(t)`, `SE(P_t) = sqrt(se_female(t)^2 + se_male(t)^2)`.
3. Emits standardized `EstimateRecord` dicts (`estimand_family="child_penalty_pct"`, negative proportions
   when motherhood reduces female employment relative to fathers) across 52 representative economies
   spanning all 6 world regions plus the 6 continental aggregates and long-run (t=10) / DiD benchmarks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
STUDY_DIR = REPO_ROOT / "replications" / "kleven_etal_2025_restud"
EXTRACTED_DIR = STUDY_DIR / "upstream" / "extracted"
HARNESS_DIR = STUDY_DIR / "harness"

Z_975 = 1.959963984540054

# 52 representative economies across all major regions in the Child Penalty Atlas
REPRESENTATIVE_COUNTRIES: list[str] = [
    # Nordic & Western/Central/Southern/Eastern Europe (20)
    "Denmark",
    "Sweden",
    "Norway",
    "Finland",
    "Iceland",
    "United Kingdom",
    "Ireland",
    "Germany",
    "Austria",
    "Switzerland",
    "France",
    "Belgium",
    "Netherlands",
    "Luxembourg",
    "Italy",
    "Spain",
    "Portugal",
    "Greece",
    "Poland",
    "Czech Republic",
    "Hungary",
    "Romania",
    "Russian Federation",
    # North America & Oceania (3)
    "United States",
    "Canada",
    "Australia",
    # East, South, Southeast & West Asia (13)
    "Japan",
    "Korea, Rep.",
    "Taiwan",
    "China",
    "India",
    "Bangladesh",
    "Pakistan",
    "Indonesia",
    "Philippines",
    "Thailand",
    "Vietnam",
    "Turkey",
    "Israel",
    # Latin America & Caribbean (7)
    "Brazil",
    "Chile",
    "Mexico",
    "Argentina",
    "Colombia",
    "Peru",
    "Costa Rica",
    # Middle East, North Africa & Sub-Saharan Africa (7)
    "Egypt",
    "Morocco",
    "Nigeria",
    "Kenya",
    "South Africa",
    "Ghana",
    "Ethiopia",
]

CONTINENTS: list[str] = [
    "Africa",
    "Asia",
    "Europe",
    "Latin America",
    "North America",
    "Oceania",
]

# Core benchmark economies for which we also emit t=0 (impact), t=10 (long-run), and overall DiD rows
HEADLINE_BENCHMARK_COUNTRIES: list[str] = [
    "Denmark",
    "Sweden",
    "Norway",
    "United States",
    "Canada",
    "United Kingdom",
    "Germany",
    "Austria",
    "France",
    "Italy",
    "Spain",
    "Japan",
    "Korea, Rep.",
    "Brazil",
    "Chile",
    "Mexico",
    "China",
    "India",
    "Nigeria",
]

DISPLAY_COUNTRY_NAMES: dict[str, str] = {
    "Korea, Rep.": "South Korea",
    "Russian Federation": "Russia",
}


def _slug(text: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def run_child_penalty_atlas() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    est_path = EXTRACTED_DIR / "estimates_.csv"
    pen_path = EXTRACTED_DIR / "penalty_.csv"
    meta_path = EXTRACTED_DIR / "metadata_.csv"

    est = pd.read_csv(est_path)
    pen = pd.read_csv(pen_path)
    meta = pd.read_csv(meta_path)

    est["se"] = (est["confHigh"] - est["confLow"]) / (2.0 * Z_975)

    # Pre-aggregate metadata per entity (total observations, min/max survey year, sources)
    meta_summary: dict[str, dict[str, Any]] = {}
    for name, grp in meta.groupby("name"):
        obs_total = (
            int(grp["observations"].dropna().sum()) if grp["observations"].notna().any() else None
        )
        yr_min = int(grp["year"].dropna().min()) if grp["year"].notna().any() else None
        yr_max = int(grp["year"].dropna().max()) if grp["year"].notna().any() else None
        sources = sorted(set(grp["source"].dropna().astype(str)))
        meta_summary[str(name)] = {
            "sample_size": obs_total if (obs_total and obs_total > 0) else None,
            "year_start": yr_min,
            "year_end": yr_max,
            "sources": ", ".join(sources),
        }

    pen_lookup = pen.set_index("name").to_dict(orient="index")

    records: list[dict[str, Any]] = []
    verification_rows: list[dict[str, Any]] = []

    def _compute_entity_metrics(entity: str) -> dict[str, Any]:
        sub = est[est["name"] == entity].copy()
        if sub.empty:
            raise ValueError(f"Entity {entity!r} not found in estimates_.csv")

        piv_est = sub.pivot(index="t_es", columns="gender", values="estimate")
        piv_se = sub.pivot(index="t_es", columns="gender", values="se")

        post_idx = [t for t in range(0, 11) if t in piv_est.index]
        pre_idx = [t for t in range(-5, 0) if t in piv_est.index]
        lr_idx = [t for t in range(5, 11) if t in piv_est.index]

        f_post = float(piv_est.loc[post_idx, "female"].mean())
        f_pre = float(piv_est.loc[pre_idx, "female"].mean())
        m_post = float(piv_est.loc[post_idx, "male"].mean())
        m_pre = float(piv_est.loc[pre_idx, "male"].mean())

        # Female-minus-male sign convention: negative means motherhood reduces female employment vs fathers
        p_did = (f_post - f_pre) - (m_post - m_pre)
        p_post_nopre = f_post - m_post
        p_lr_mean = float(piv_est.loc[lr_idx, "female"].mean() - piv_est.loc[lr_idx, "male"].mean())

        horizons: dict[int, tuple[float, float | None, int, int]] = {}
        for t in (0, 5, 10):
            rf = float(piv_est.loc[t, "female"])
            rm = float(piv_est.loc[t, "male"])
            sef = float(piv_se.loc[t, "female"])
            sem = float(piv_se.loc[t, "male"])
            pt = rf - rm
            # If either confHigh == confLow (degenerate CI in pre-exported administrative series), omit SE
            if sef <= 1e-12 and sem <= 1e-12:
                se_pt = None
            elif (sef <= 1e-12 or sem <= 1e-12) and (abs(rf) > 1e-9 and abs(rm) > 1e-9):
                # Check if both genders have non-zero CIs; if one gender lacks CI bounds, set None
                se_pt = None if (sef <= 1e-12 or sem <= 1e-12) else float(np.sqrt(sef**2 + sem**2))
            else:
                se_pt = float(np.sqrt(sef**2 + sem**2))

            row_f_idx = int(sub[(sub["gender"] == "female") & (sub["t_es"] == t)].index[0]) + 2
            row_m_idx = int(sub[(sub["gender"] == "male") & (sub["t_es"] == t)].index[0]) + 2
            horizons[t] = (pt, se_pt, row_f_idx, row_m_idx)

        p_info = pen_lookup.get(entity) or pen_lookup.get(DISPLAY_COUNTRY_NAMES.get(entity, ""), {})
        pen_published_int = p_info.get("penalty")
        pen_published_prop = (
            -float(pen_published_int) / 100.0 if pd.notna(pen_published_int) else None
        )

        return {
            "entity": entity,
            "p_did": p_did,
            "p_post_nopre": p_post_nopre,
            "p_lr_mean": p_lr_mean,
            "pen_published_prop": pen_published_prop,
            "fraction_gender_gap": float(p_info["fraction"])
            if pd.notna(p_info.get("fraction"))
            else None,
            "horizons": horizons,
        }

    # 1. Verify all 134 countries + 6 continents in estimates_.csv vs penalty_.csv
    all_entities = sorted(est["name"].unique())
    diffs: list[float] = []
    for ent in all_entities:
        m = _compute_entity_metrics(ent)
        if m["pen_published_prop"] is not None:
            diffs.append(abs(round(-m["p_did"] * 100) - round(-m["pen_published_prop"] * 100)))
        verification_rows.append(
            {
                "entity": ent,
                "p_did": round(m["p_did"], 5),
                "pen_csv_prop": m["pen_published_prop"],
                "p_t0": round(m["horizons"][0][0], 5),
                "se_t0": round(m["horizons"][0][1], 5) if m["horizons"][0][1] is not None else None,
                "p_t5": round(m["horizons"][5][0], 5),
                "se_t5": round(m["horizons"][5][1], 5) if m["horizons"][5][1] is not None else None,
                "p_t10": round(m["horizons"][10][0], 5),
                "se_t10": round(m["horizons"][10][1], 5)
                if m["horizons"][10][1] is not None
                else None,
            }
        )

    # 2. Emit medium-run t=5 event-study child penalties (with exact glht SEs) for 52 representative countries
    for entity in REPRESENTATIVE_COUNTRIES:
        m = _compute_entity_metrics(entity)
        meta_ent = meta_summary.get(entity, {})
        country_label = DISPLAY_COUNTRY_NAMES.get(entity, entity)
        pt5, se5, rf_line, rm_line = m["horizons"][5]
        slug = _slug(country_label)
        src_desc = meta_ent.get("sources") or "Child Penalty Atlas harmonized microdata"

        pen_str = f"{m['pen_published_prop']:.2f}" if m["pen_published_prop"] is not None else "NA"

        records.append(
            {
                "estimate_id": f"kleven_etal_2025_{slug}_t5_emp",
                "study_id": "kleven_etal_2025_restud",
                "study_citation": "Kleven, Landais, and Leite-Mariante (2025), 'The Child Penalty Atlas', Review of Economic Studies",
                "publication_status": "peer_reviewed",
                "estimand_family": "child_penalty_pct",
                "effect_size": round(pt5, 6),
                "std_error": round(se5, 6) if se5 is not None else None,
                "sample_size": meta_ent.get("sample_size"),
                "country": country_label,
                "year_start": meta_ent.get("year_start"),
                "year_end": meta_ent.get("year_end"),
                "pay_concept": "extensive_margin_employment",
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
                "table_ref": f"Child Penalty Atlas estimates_.csv (t=+5 years post-first-birth, {country_label})",
                "notes": (
                    f"Event-study extensive-margin employment child penalty at t=+5 years relative to t=-2 "
                    f"in {country_label} ({src_desc}), stored as female-minus-male proportion "
                    f"(P_5 = r_female(5) - r_male(5) = {pt5:.4f}; overall t=0..10 DiD penalty = {m['p_did']:.4f}, "
                    f"published rounded Atlas summary = {pen_str})."
                ),
                "provenance": {
                    "paper_id": "kleven_etal_2025_restud",
                    "file_path": (EXTRACTED_DIR / "estimates_.csv").as_posix(),
                    "source_type": "supplement_table",
                    "table_locator": f"estimates_.csv lines {rm_line} (male, t_es=5) and {rf_line} (female, t_es=5)",
                    "target_text": f"{entity}, t_es=5: female-male = {pt5:.6f}, SE = {se5 if se5 is not None else 'NA'}",
                },
            }
        )

    # 3. Emit t=5 event-study child penalties (with exact SEs) for the 6 continental aggregates
    for cont in CONTINENTS:
        m = _compute_entity_metrics(cont)
        pt5, se5, rf_line, rm_line = m["horizons"][5]
        slug = _slug(cont)
        records.append(
            {
                "estimate_id": f"kleven_etal_2025_region_{slug}_t5_emp",
                "study_id": "kleven_etal_2025_restud",
                "study_citation": "Kleven, Landais, and Leite-Mariante (2025), 'The Child Penalty Atlas', Review of Economic Studies",
                "publication_status": "peer_reviewed",
                "estimand_family": "child_penalty_pct",
                "effect_size": round(pt5, 6),
                "std_error": round(se5, 6) if se5 is not None else None,
                "sample_size": None,
                "country": f"{cont} (regional aggregate)",
                "year_start": None,
                "year_end": None,
                "pay_concept": "extensive_margin_employment",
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
                "table_ref": f"Child Penalty Atlas estimates_.csv (Continent aggregate: {cont}, t=+5)",
                "notes": (
                    f"Population-weighted continental event-study employment child penalty at t=+5 years relative to t=-2 "
                    f"for {cont}, stored as female-minus-male proportion ({pt5:.4f}; overall t=0..10 DiD = {m['p_did']:.4f}, "
                    f"penalty_.csv summary = {m['pen_published_prop']:.2f})."
                ),
                "provenance": {
                    "paper_id": "kleven_etal_2025_restud",
                    "file_path": (EXTRACTED_DIR / "estimates_.csv").as_posix(),
                    "source_type": "supplement_table",
                    "table_locator": f"estimates_.csv lines {rm_line} (male, t_es=5) and {rf_line} (female, t_es=5)",
                    "target_text": f"{cont}, t_es=5: female-male = {pt5:.6f}, SE = {se5 if se5 is not None else 'NA'}",
                },
            }
        )

    # 4. Emit long-run t=10 event-study child penalties (with exact glht SEs) for the 19 headline benchmark economies
    for entity in HEADLINE_BENCHMARK_COUNTRIES:
        m = _compute_entity_metrics(entity)
        meta_ent = meta_summary.get(entity, {})
        country_label = DISPLAY_COUNTRY_NAMES.get(entity, entity)
        pt10, se10, rf_line, rm_line = m["horizons"][10]
        slug = _slug(country_label)
        src_desc = meta_ent.get("sources") or "Child Penalty Atlas harmonized microdata"

        records.append(
            {
                "estimate_id": f"kleven_etal_2025_{slug}_t10_lr_emp",
                "study_id": "kleven_etal_2025_restud",
                "study_citation": "Kleven, Landais, and Leite-Mariante (2025), 'The Child Penalty Atlas', Review of Economic Studies",
                "publication_status": "peer_reviewed",
                "estimand_family": "child_penalty_pct",
                "effect_size": round(pt10, 6),
                "std_error": round(se10, 6) if se10 is not None else None,
                "sample_size": meta_ent.get("sample_size"),
                "country": country_label,
                "year_start": meta_ent.get("year_start"),
                "year_end": meta_ent.get("year_end"),
                "pay_concept": "extensive_margin_employment",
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
                "table_ref": f"Child Penalty Atlas estimates_.csv (t=+10 years long-run post-first-birth, {country_label})",
                "notes": (
                    f"Long-run event-study extensive-margin employment child penalty at t=+10 years relative to t=-2 "
                    f"in {country_label} ({src_desc}), stored as female-minus-male proportion "
                    f"(P_10 = r_female(10) - r_male(10) = {pt10:.4f}; t=5..10 average LR penalty = {m['p_lr_mean']:.4f})."
                ),
                "provenance": {
                    "paper_id": "kleven_etal_2025_restud",
                    "file_path": (EXTRACTED_DIR / "estimates_.csv").as_posix(),
                    "source_type": "supplement_table",
                    "table_locator": f"estimates_.csv lines {rm_line} (male, t_es=10) and {rf_line} (female, t_es=10)",
                    "target_text": f"{entity}, t_es=10: female-male = {pt10:.6f}, SE = {se10 if se10 is not None else 'NA'}",
                },
            }
        )

    summary = {
        "study_id": "kleven_etal_2025_restud",
        "entities_in_atlas": len(all_entities),
        "countries_in_atlas": len(all_entities) - len(CONTINENTS),
        "representative_countries_extracted": len(REPRESENTATIVE_COUNTRIES),
        "continents_extracted": len(CONTINENTS),
        "long_run_benchmarks_extracted": len(HEADLINE_BENCHMARK_COUNTRIES),
        "total_estimate_records": len(records),
        "median_abs_pct_pt_diff_did_vs_penalty_csv": float(np.median(diffs)) if diffs else 0.0,
        "exact_or_1pp_rounding_match_count": int(sum(d <= 1.0 for d in diffs)),
        "verification_sample": verification_rows[:25],
    }

    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    (HARNESS_DIR / "results.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=2),
        encoding="utf-8",
    )
    return records, summary


if __name__ == "__main__":
    recs, info = run_child_penalty_atlas()
    print(json.dumps(info, indent=2))
    print(f"Emitted {len(recs)} EstimateRecord rows for kleven_etal_2025_restud.")
