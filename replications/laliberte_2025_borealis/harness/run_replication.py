"""Extraction & aggregation harness for Laliberté (2025, Borealis) /
Karademir, Laliberté & Staubli (Journal of Labor Economics):
'Canadian Atlas of Child Penalties' (`penalties_atlas.xls`, Statistics Canada IID 1976-2016).

Reads all 4,496 Census Division x Gender x Generation x Outcome x Event-time estimates via R 4.5.1,
computes female-minus-male child and grandparent penalties (stored in proportion units in [-1, 1],
where negative indicates a larger drop for women relative to men), aggregates to National Canada
and all 13 Provinces/Territories using IID family `Cellsize` weights, and extracts the 10 largest
Canadian metropolitan Census Divisions.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

STUDY_DIR = Path(__file__).resolve().parents[1]
ATLAS_XLS = STUDY_DIR / "upstream" / "extracted" / "penalties_atlas.xls"
OUT_JSON = Path(__file__).resolve().parent / "results.json"
RSCRIPT = r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe"

CITATION = (
    "Karademir, Sencer, Jean-William Laliberté, and Stefan Staubli (2025), "
    "'The Multigenerational Impact of Children and Childcare Policies / Canadian Atlas of Child Penalties', "
    "Journal of Labor Economics & Borealis Data Deposit, doi:10.5683/SP3/GLB5TI."
)

PROV_NAMES = {
    "NL": "Newfoundland and Labrador",
    "PE": "Prince Edward Island",
    "NS": "Nova Scotia",
    "NB": "New Brunswick",
    "QC": "Quebec",
    "ON": "Ontario",
    "MB": "Manitoba",
    "SK": "Saskatchewan",
    "AB": "Alberta",
    "BC": "British Columbia",
    "YT": "Yukon",
    "NT": "Northwest Territories",
    "NU": "Nunavut",
}

MAJOR_METRO_CDS = {
    1001: ("nl_st_johns_cd1001", "Avalon Peninsula / St. John's, NL (CD 1001)"),
    2423: ("qc_quebec_city_cd2423", "Quebec City, QC (CD 2423)"),
    2466: ("qc_montreal_cd2466", "Montreal, QC (CD 2466)"),
    3506: ("on_ottawa_cd3506", "Ottawa, ON (CD 3506)"),
    3520: ("on_toronto_cd3520", "Toronto, ON (CD 3520)"),
    4611: ("mb_winnipeg_cd4611", "Winnipeg, MB (CD 4611)"),
    4711: ("sk_saskatoon_cd4711", "Saskatoon, SK (CD 4711)"),
    4806: ("ab_calgary_cd4806", "Calgary, AB (CD 4806)"),
    4811: ("ab_edmonton_cd4811", "Edmonton, AB (CD 4811)"),
    5915: ("bc_vancouver_cd5915", "Greater Vancouver, BC (CD 5915)"),
}


def load_atlas_df(xls_path: Path) -> pd.DataFrame:
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        r_file = Path(tmpdir) / "read_atlas.R"
        j_file = Path(tmpdir) / "atlas.json"
        r_code = (
            "library(readxl)\n"
            "library(jsonlite)\n"
            f"p <- {json.dumps(xls_path.as_posix())}\n"
            "sh <- excel_sheets(p)[1]\n"
            "df <- suppressMessages(read_excel(p, sheet=sh))\n"
            f"write_json(df, {json.dumps(j_file.as_posix())}, digits=12, auto_unbox=TRUE)\n"
        )
        r_file.write_text(r_code, encoding="utf-8")
        subprocess.run(
            [RSCRIPT, "--vanilla", str(r_file)], capture_output=True, text=True, check=True
        )
        return pd.DataFrame(json.loads(j_file.read_text(encoding="utf-8")))


def make_record(
    estimate_id: str,
    effect_size: float,
    std_error: float,
    sample_size: int,
    *,
    pay_concept: str,
    table_ref: str,
    notes: str,
) -> dict[str, Any]:
    return {
        "estimate_id": estimate_id,
        "study_id": "laliberte_2025_borealis",
        "study_citation": CITATION,
        "publication_status": "peer_reviewed",
        "estimand_family": "child_penalty_pct",
        "effect_size": round(float(effect_size), 6),
        "std_error": round(float(std_error), 6),
        "sample_size": int(sample_size),
        "country": "Canada",
        "year_start": 1976,
        "year_end": 2016,
        "pay_concept": pay_concept,
        "female_minus_male_sign": True,
        "controls_education": False,
        "controls_actual_exp": False,
        "controls_potential_exp": True,
        "controls_tenure": False,
        "controls_hours": False,
        "controls_occupation": False,
        "controls_industry": False,
        "controls_union": False,
        "controls_firm_fe": False,
        "controls_children_marital": False,
        "controls_selection": False,
        "decomposition_reference": "event_time_minus_1",
        "source_type": "published",
        "table_ref": table_ref,
        "notes": notes,
        "provenance": {
            "paper_id": "laliberte_2025_borealis",
            "file_path": ATLAS_XLS.as_posix(),
            "source_type": "supplement_table",
            "target_text": f"Extracted & verified via replications/laliberte_2025_borealis/harness/run_replication.py ({table_ref})",
        },
    }


def aggregate_cd_penalties(sub: pd.DataFrame) -> dict[str, float]:
    w = sub["Cellsize"].to_numpy(dtype=float)
    w_norm = w / np.sum(w)
    pen = sub["penalty_fm"].to_numpy(dtype=float)
    se = sub["se_fm"].to_numpy(dtype=float)
    ef = sub["est_female"].to_numpy(dtype=float)
    em = sub["est_male"].to_numpy(dtype=float)
    takeup = sub["Childcare takeup"].to_numpy(dtype=float)

    mean_pen = float(np.sum(w_norm * pen))
    se_agg = float(np.sqrt(np.sum((w_norm**2) * (se**2))))
    between_sd = float(np.sqrt(np.sum(w_norm * ((pen - mean_pen) ** 2))))
    return {
        "penalty_fm": mean_pen,
        "se_fm": se_agg,
        "between_cd_sd": between_sd,
        "est_female": float(np.sum(w_norm * ef)),
        "est_male": float(np.sum(w_norm * em)),
        "childcare_takeup": float(np.sum(w_norm * takeup)),
        "n_families": int(round(float(np.sum(w)))),
        "n_cds": int(len(sub)),
    }


def main() -> None:
    df = load_atlas_df(ATLAS_XLS)
    df["Census Division"] = df["Census Division"].astype(int)
    df["se"] = (df["95% CI - upper bound"] - df["95% CI - lower bound"]) / (2.0 * 1.96)

    # Pair female and male estimates within (Province, Census Division, Generation, Outcome, Event-time)
    keys = ["Province", "Census Division", "Generation", "Outcome", "Event-time"]
    fem = df[df["Gender"] == "female"][
        [*keys, "Effect estimate", "se", "Childcare takeup", "Cellsize"]
    ].rename(columns={"Effect estimate": "est_female", "se": "se_female"})
    mal = df[df["Gender"] == "male"][[*keys, "Effect estimate", "se"]].rename(
        columns={"Effect estimate": "est_male", "se": "se_male"}
    )
    paired = fem.merge(mal, on=keys, how="inner")
    paired["penalty_fm"] = paired["est_female"] - paired["est_male"]
    paired["se_fm"] = np.sqrt(paired["se_female"] ** 2 + paired["se_male"] ** 2)

    records: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "total_atlas_rows": int(len(df)),
        "unique_census_divisions": int(paired["Census Division"].nunique()),
        "national": {},
        "provincial_parent_earnings_6to10": {},
        "major_metros_parent_earnings_6to10": {},
    }

    # 1. National Canada cellsize-weighted benchmarks (Parent & Grandparent x Earnings & Employment x 0-5 & 6-10)
    for gen in ["Parent", "Grandparent"]:
        for outc, concept_base in [
            ("Earnings", "annual_earnings"),
            ("Employment", "employment_probability"),
        ]:
            pay_concept = concept_base if gen == "Parent" else f"grandparent_{concept_base}"
            for ev, ev_slug in [("0 to 5", "0to5yr"), ("6 to 10", "6to10yr")]:
                sub = paired[
                    (paired["Generation"] == gen)
                    & (paired["Outcome"] == outc)
                    & (paired["Event-time"] == ev)
                ]
                agg = aggregate_cd_penalties(sub)
                key_id = f"{gen.lower()}_{outc.lower()}_{ev_slug}"
                summary["national"][key_id] = {
                    k: round(v, 5) if isinstance(v, float) else v for k, v in agg.items()
                }
                records.append(
                    make_record(
                        estimate_id=f"w2b_laliberte2025_canada_{key_id}",
                        effect_size=agg["penalty_fm"],
                        std_error=agg["se_fm"],
                        sample_size=agg["n_families"],
                        pay_concept=pay_concept,
                        table_ref=f"penalties_atlas.xls (National cellsize-weighted across {agg['n_cds']} CDs, {gen}, {outc}, t={ev})",
                        notes=(
                            f"National Canada cellsize-weighted {gen.lower()} {outc.lower()} child penalty at event-time "
                            f"{ev} years post-birth relative to t=-1 (StatCan IID 1976-2016, {agg['n_cds']} Census Divisions): "
                            f"women={agg['est_female']:+.4f}, men={agg['est_male']:+.4f}, female-minus-male={agg['penalty_fm']:+.4f} "
                            f"(proportion units; between-CD SD={agg['between_cd_sd']:.4f}, childcare take-up={agg['childcare_takeup']:.3f})."
                        ),
                    )
                )

    # 2. All 13 Provinces & Territories: Parent Earnings (0-5 & 6-10) + Parent Employment (6-10) + Grandparent Earnings (0-5)
    for prov_code, prov_full in PROV_NAMES.items():
        # Parent Earnings 0-5 & 6-10
        for ev, ev_slug in [("0 to 5", "0to5yr"), ("6 to 10", "6to10yr")]:
            sub = paired[
                (paired["Province"] == prov_code)
                & (paired["Generation"] == "Parent")
                & (paired["Outcome"] == "Earnings")
                & (paired["Event-time"] == ev)
            ]
            agg = aggregate_cd_penalties(sub)
            if ev == "6 to 10":
                summary["provincial_parent_earnings_6to10"][prov_code] = {
                    "province": prov_full,
                    "penalty_fm": round(agg["penalty_fm"], 4),
                    "se_fm": round(agg["se_fm"], 4),
                    "est_female": round(agg["est_female"], 4),
                    "est_male": round(agg["est_male"], 4),
                    "childcare_takeup": round(agg["childcare_takeup"], 4),
                    "n_families": agg["n_families"],
                }
            records.append(
                make_record(
                    estimate_id=f"w2b_laliberte2025_prov_{prov_code.lower()}_parent_earnings_{ev_slug}",
                    effect_size=agg["penalty_fm"],
                    std_error=agg["se_fm"],
                    sample_size=agg["n_families"],
                    pay_concept="annual_earnings",
                    table_ref=f"penalties_atlas.xls ({prov_full}, {agg['n_cds']} CDs, Parent Earnings, t={ev})",
                    notes=(
                        f"{prov_full} ({prov_code}) cellsize-weighted parental annual earnings child penalty at "
                        f"t={ev} years post-birth relative to t=-1 ({agg['n_cds']} CDs, StatCan IID 1976-2016): "
                        f"mothers={agg['est_female']:+.4f}, fathers={agg['est_male']:+.4f}, female-minus-male={agg['penalty_fm']:+.4f} "
                        f"(proportion units; tax childcare take-up={agg['childcare_takeup']:.3f})."
                    ),
                )
            )

        # Parent Employment 6-10 for the 10 provinces
        if prov_code in ("NL", "PE", "NS", "NB", "QC", "ON", "MB", "SK", "AB", "BC"):
            sub_emp = paired[
                (paired["Province"] == prov_code)
                & (paired["Generation"] == "Parent")
                & (paired["Outcome"] == "Employment")
                & (paired["Event-time"] == "6 to 10")
            ]
            agg_e = aggregate_cd_penalties(sub_emp)
            records.append(
                make_record(
                    estimate_id=f"w2b_laliberte2025_prov_{prov_code.lower()}_parent_employment_6to10yr",
                    effect_size=agg_e["penalty_fm"],
                    std_error=agg_e["se_fm"],
                    sample_size=agg_e["n_families"],
                    pay_concept="employment_probability",
                    table_ref=f"penalties_atlas.xls ({prov_full}, {agg_e['n_cds']} CDs, Parent Employment, t=6 to 10)",
                    notes=(
                        f"{prov_full} ({prov_code}) cellsize-weighted parental employment child penalty at "
                        f"t=6 to 10 years post-birth: mothers={agg_e['est_female']:+.4f}, fathers={agg_e['est_male']:+.4f}, "
                        f"female-minus-male={agg_e['penalty_fm']:+.4f} (proportion units)."
                    ),
                )
            )

    # 3. Ten Major Canadian Metropolitan Census Divisions (Parent Earnings, 0-5 & 6-10)
    for cd_num, (cd_slug, cd_label) in MAJOR_METRO_CDS.items():
        for ev, ev_slug in [("0 to 5", "0to5yr"), ("6 to 10", "6to10yr")]:
            row = paired[
                (paired["Census Division"] == cd_num)
                & (paired["Generation"] == "Parent")
                & (paired["Outcome"] == "Earnings")
                & (paired["Event-time"] == ev)
            ].iloc[0]
            pen_fm = float(row["penalty_fm"])
            se_fm = float(row["se_fm"])
            n_fam = int(round(float(row["Cellsize"])))
            if ev == "6 to 10":
                summary["major_metros_parent_earnings_6to10"][cd_slug] = {
                    "label": cd_label,
                    "penalty_fm": round(pen_fm, 4),
                    "se_fm": round(se_fm, 4),
                    "childcare_takeup": round(float(row["Childcare takeup"]), 4),
                    "n_families": n_fam,
                }
            records.append(
                make_record(
                    estimate_id=f"w2b_laliberte2025_cd_{cd_slug}_earnings_{ev_slug}",
                    effect_size=pen_fm,
                    std_error=se_fm,
                    sample_size=n_fam,
                    pay_concept="annual_earnings",
                    table_ref=f"penalties_atlas.xls (CD {cd_num}, Parent Earnings, t={ev})",
                    notes=(
                        f"{cd_label} parental annual earnings child penalty at t={ev} years post-birth "
                        f"relative to t=-1 (StatCan IID 1976-2016): mothers={float(row['est_female']):+.4f}, "
                        f"fathers={float(row['est_male']):+.4f}, female-minus-male={pen_fm:+.4f} "
                        f"(proportion units; childcare take-up={float(row['Childcare takeup']):.3f})."
                    ),
                )
            )

    OUT_JSON.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Laliberte 2025 Atlas extraction complete: {len(records)} EstimateRecord rows written to {OUT_JSON}"
    )


if __name__ == "__main__":
    main()
