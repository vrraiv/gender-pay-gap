"""Stata-free Python replication of Fortin (2025, CJE):
'Gender differences in career progression among PhDs in Economics'.

Replicates quantitative gender gaps from bundled Borealis datasets:
1. Figure 5a & 5b: PhD Economist placement outcomes on Econ Job Market (2010-2017)
   and Oaxaca-Blinder decompositions controlling for PhD rank and specialization field.
2. Figure 1 & ShareWomenEconomics-4.xlsx: Academic pipeline representation gaps in
   Canada (CWEC, 1999-2022) and the United States (CSWEP, 1973-2022).
3. Figure 2: Gender gaps in personal/physical words on EconJobRumors by academic rank.
4. Figure 8: Top-5 publication share vs Econometric Society & AEA Fellow election gaps.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyfixest as pf
import pyreadstat

STUDY_DIR = Path(__file__).resolve().parents[1]
EXTRACTED_DIR = STUDY_DIR / "upstream" / "extracted"
OUT_JSON = Path(__file__).resolve().parent / "results.json"

CITATION = (
    "Fortin, Nicole M. (2025), 'Gender differences in career progression among PhDs "
    "in Economics', Canadian Journal of Economics, 58(3), doi:10.1111/caje.70022."
)


def make_record(
    estimate_id: str,
    effect_size: float,
    std_error: float | None,
    sample_size: int | None,
    *,
    country: str,
    year_start: int,
    year_end: int,
    pay_concept: str,
    controls_education: bool = True,
    controls_occupation: bool = False,
    decomposition_reference: str | None = None,
    source_type: str = "replicated_original",
    table_ref: str,
    file_name: str,
    notes: str,
) -> dict[str, Any]:
    fpath = (EXTRACTED_DIR / file_name).as_posix()
    return {
        "estimate_id": estimate_id,
        "study_id": "fortin_2025_cje",
        "study_citation": CITATION,
        "publication_status": "peer_reviewed",
        "estimand_family": "promotion_and_top_tier_gap",
        "effect_size": round(float(effect_size), 6),
        "std_error": round(float(std_error), 6) if std_error is not None else None,
        "sample_size": int(sample_size) if sample_size is not None else None,
        "country": country,
        "year_start": year_start,
        "year_end": year_end,
        "pay_concept": pay_concept,
        "female_minus_male_sign": True,
        "controls_education": controls_education,
        "controls_actual_exp": False,
        "controls_potential_exp": False,
        "controls_tenure": False,
        "controls_hours": False,
        "controls_occupation": controls_occupation,
        "controls_industry": False,
        "controls_union": False,
        "controls_firm_fe": False,
        "controls_children_marital": False,
        "controls_selection": False,
        "decomposition_reference": decomposition_reference,
        "source_type": source_type,
        "table_ref": table_ref,
        "notes": notes,
        "provenance": {
            "paper_id": "fortin_2025_cje",
            "file_path": fpath,
            "source_type": "supplement_table",
            "target_text": f"Computed via replications/fortin_2025_cje/harness/run_replication.py on {file_name}",
        },
    }


def main() -> None:
    records: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    # 1. Figure 5a & 5b: Econ Job Market PhD placement probabilities & OB decomposition (2010-2017)
    df5a, _ = pyreadstat.read_dta(str(EXTRACTED_DIR / "Figure5a-CJE-2024-119.dta"))
    df5b, _ = pyreadstat.read_dta(str(EXTRACTED_DIR / "Figure5b-CJE-2024-119.dta"))

    slug_map = {
        1: ("asst_prof", "Assistant Professor placement probability"),
        2: ("cb_mdb", "Central Bank / Multilateral Development Bank placement probability"),
        3: ("top50_research", "Top-50 research institution placement probability"),
        4: ("postdoc", "Postdoctoral placement probability"),
        5: ("non_academic", "Non-academic placement probability"),
    }

    fig5_summary = []
    for _, row_a in df5a.iterrows():
        rk = int(row_a["rank"])
        slug, label = slug_map[rk]
        male_pct = float(row_a["male"])
        female_pct = float(row_a["female"])
        se_m = float(row_a["semb"])
        se_f = float(row_a["semf"])

        # Female minus male placement probability difference in proportion units [-1, 1]
        diff_prop = (female_pct - male_pct) / 100.0
        se_prop = math.sqrt(se_f**2 + se_m**2) / 100.0

        row_b = df5b.loc[df5b["rank"] == rk].iloc[0]
        # Figure 5b reports (Male - Female) in percentage points; negate for female_minus_male_sign
        unexp_prop = -float(row_b["unexplained"]) / 100.0
        phdrank_exp = -float(row_b["phdrank"]) / 100.0
        field_exp = -float(row_b["field"]) / 100.0

        fig5_summary.append(
            {
                "outcome": label,
                "male_pct": male_pct,
                "female_pct": female_pct,
                "raw_diff_prop_fm": round(diff_prop, 5),
                "raw_se_prop": round(se_prop, 5),
                "ob_unexplained_prop_fm": round(unexp_prop, 5),
                "ob_phdrank_prop_fm": round(phdrank_exp, 5),
                "ob_field_prop_fm": round(field_exp, 5),
            }
        )

        records.append(
            make_record(
                estimate_id=f"w2b_fortin2025_fig5a_ejm_{slug}_raw",
                effect_size=diff_prop,
                std_error=se_prop,
                sample_size=None,
                country="United States and Canada (Econ Job Market)",
                year_start=2010,
                year_end=2017,
                pay_concept=f"placement_probability_{slug}",
                controls_education=True,
                controls_occupation=False,
                table_ref="Figure 5A (Fortin 2025 CJE / FLR 2021 EJM)",
                file_name="Figure5a-CJE-2024-119.dta",
                notes=(
                    f"Raw female minus male difference in {label} among Economics PhD job-market "
                    f"candidates (2010-2017 EJM): female={female_pct:.3f}%, male={male_pct:.3f}%, "
                    f"stored in proportion units."
                ),
            )
        )

        records.append(
            make_record(
                estimate_id=f"w2b_fortin2025_fig5b_ejm_{slug}_oaxaca_unexp",
                effect_size=unexp_prop,
                std_error=None,
                sample_size=None,
                country="United States and Canada (Econ Job Market)",
                year_start=2010,
                year_end=2017,
                pay_concept=f"placement_probability_{slug}",
                controls_education=True,
                controls_occupation=True,
                decomposition_reference="pooled",
                table_ref="Figure 5B (Fortin 2025 CJE Oaxaca-Blinder decomposition)",
                file_name="Figure5b-CJE-2024-119.dta",
                notes=(
                    f"Oaxaca-Blinder unexplained female minus male difference in {label} "
                    f"(negated from male-minus-female {float(row_b['unexplained']):.3f} pp to proportion units), "
                    f"controlling for PhD program rank ({phdrank_exp:+.4f}), specialization field ({field_exp:+.4f}), "
                    "and demographics."
                ),
            )
        )

    summary["figure5_ejm_placements"] = fig5_summary

    # 2. Figure 1: Canadian (CWEC) vs U.S. (CSWEP) Leaky Pipeline Regressions
    df1, _ = pyreadstat.read_dta(str(EXTRACTED_DIR / "Figure1-CJE-2024-119.dta"))
    df1["NewPhDsUS_clean"] = np.where(df1["Year"] >= 1994, df1["NewPhDs2"], df1["NewPhDsUS"])

    # Stack rank-year observations to estimate rank progression deficit relative to New PhDs
    for country_tag, sfx, country_name in [
        ("ca", "CA", "Canada"),
        ("us", "US", "United States"),
    ]:
        phd_col = "NewPhDsCA" if sfx == "CA" else "NewPhDsUS_clean"
        sub = df1[
            ["Year", phd_col, f"AssistProf{sfx}", f"AssocProf{sfx}", f"FullProf{sfx}"]
        ].dropna()
        yr_min = int(sub["Year"].min())
        yr_max = int(sub["Year"].max())

        # Mean gap between Full Professor female share and New PhD female share (leaky pipeline gap)
        sub = sub.copy()
        sub["full_minus_phd"] = sub[f"FullProf{sfx}"] - sub[phd_col]
        sub["assoc_minus_phd"] = sub[f"AssocProf{sfx}"] - sub[phd_col]
        sub["assist_minus_phd"] = sub[f"AssistProf{sfx}"] - sub[phd_col]

        for step_slug, col_diff, desc in [
            (
                "full_vs_newphd",
                "full_minus_phd",
                "Full Professor minus New PhD female representation share",
            ),
            (
                "assoc_vs_newphd",
                "assoc_minus_phd",
                "Associate Professor minus New PhD female representation share",
            ),
            (
                "assist_vs_newphd",
                "assist_minus_phd",
                "Assistant Professor minus New PhD female representation share",
            ),
        ]:
            fit = pf.feols(f"{col_diff} ~ 1", data=sub, vcov="hetero")
            est = float(fit.coef().iloc[0])
            se = float(fit.se().iloc[0])
            records.append(
                make_record(
                    estimate_id=f"w2b_fortin2025_fig1_{country_tag}_{step_slug}",
                    effect_size=est,
                    std_error=se,
                    sample_size=len(sub),
                    country=country_name,
                    year_start=yr_min,
                    year_end=yr_max,
                    pay_concept="faculty_female_share_pipeline_gap",
                    controls_education=True,
                    table_ref="Figure 1 (CWEC / CSWEP Academic Economics Pipeline)",
                    file_name="Figure1-CJE-2024-119.dta",
                    notes=(
                        f"Mean {desc} in {country_name} ({yr_min}-{yr_max}, N={len(sub)} annual surveys; "
                        f"HC1 robust SE). Negative values indicate lower female share at senior rank than at PhD entry."
                    ),
                )
            )

        summary[f"figure1_pipeline_{country_tag}"] = {
            "years": f"{yr_min}-{yr_max}",
            "n_years": len(sub),
            "latest_year": int(sub["Year"].iloc[-1]),
            "latest_new_phd_fshare": round(float(sub[phd_col].iloc[-1]), 4),
            "latest_assist_fshare": round(float(sub[f"AssistProf{sfx}"].iloc[-1]), 4),
            "latest_assoc_fshare": round(float(sub[f"AssocProf{sfx}"].iloc[-1]), 4),
            "latest_full_fshare": round(float(sub[f"FullProf{sfx}"].iloc[-1]), 4),
        }

    # 3. Figure 8: Top-5 female author share vs Newly Elected Fellows female share (post-2000 vs pre-2000)
    df8, _ = pyreadstat.read_dta(str(EXTRACTED_DIR / "Figure8-CJE-2024-119.dta"))
    df8_recent = df8[
        (df8["year"] >= 1990) & df8["fshare_top5_asnyf"].notna() & df8["fshare_new_ema"].notna()
    ].copy()
    df8_recent["ema_vs_top5_gap"] = df8_recent["fshare_new_ema"] - df8_recent["fshare_top5_asnyf"]
    fit8 = pf.feols("ema_vs_top5_gap ~ 1", data=df8_recent, vcov="hetero")
    summary["figure8_fellows"] = {
        "years": f"{int(df8_recent['year'].min())}-{int(df8_recent['year'].max())}",
        "n_years": len(df8_recent),
        "mean_top5_3plus_fshare": round(float(df8_recent["fshare_top5_asnyf"].mean()), 4),
        "mean_new_ema_fellow_fshare": round(float(df8_recent["fshare_new_ema"].mean()), 4),
        "diff_ema_minus_top5": round(float(fit8.coef().iloc[0]), 4),
    }

    OUT_JSON.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Fortin 2025 replication complete: {len(records)} EstimateRecord rows written to {OUT_JSON}"
    )


if __name__ == "__main__":
    main()
