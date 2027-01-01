# SPDX-License-Identifier: MIT
"""Python orchestrator for Chernozhukov, Fernandez-Val & Melly (2013, Econometrica).

Invokes R 4.5.1 (`run_cfvm_r.R` using `haven` and `quantreg`) on the bundled CPS 1979
(`un79rw.dta`, N=38,394) and CPS 1988 (`cps88.dta`, N=144,750) wage extracts, pairs them
with mean WLS/Oaxaca benchmarks across causal Tiers 1, 2, and 4, and writes validated
`EstimateRecord` entries to `estimates.json`.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gpg.schema import EstimateRecord
from gpg.stata_tools import oaxaca_blinder, read_stata_file

STUDY_ID = "chernozhukov_fernandez_val_melly_2013"
STUDY_CITATION = (
    "Chernozhukov, Victor, Ivan Fernandez-Val, and Blaise Melly (2013), "
    "'Inference on Counterfactual Distributions', Econometrica 81(6): 2205-2268 "
    "(bundled CPS 1979 & 1988 counterfactual QR and DR replication)"
)
RSCRIPT_EXE = Path(r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe")


def _prep_mean_df(dta_path: Path, year: int) -> pd.DataFrame:
    df, _ = read_stata_file(dta_path)
    wage = df["wage"].astype(float) * (0.631 if year == 1988 else 1.0)
    out = pd.DataFrame(
        {
            "logw": np.log(wage),
            "female": df["female"].astype(int),
            "eweight": df["eweight"].astype(float),
            "smsa": df["smsa"].astype(float),
            "nonwhite": df["nonwhite"].astype(float),
            "partt": df["partt"].astype(float),
            "union": df["union"].astype(float),
            "exper": df["exper"].astype(float),
            "exper2": (df["exper"].astype(float) ** 2) / 100.0,
            "exper3": (df["exper"].astype(float) ** 3) / 1000.0,
            "exper4": (df["exper"].astype(float) ** 4) / 10000.0,
            "educ": df["educ"].astype(float),
        }
    )
    for k, thr in (
        ("g1_4", 4),
        ("g5_6", 6),
        ("g7_8", 8),
        ("g9", 9),
        ("g10", 10),
        ("g11", 11),
        ("hs", 12),
        ("sc", 15),
        ("col", 16),
    ):
        out[k] = (out["educ"] <= thr).astype(float)
    for col, pref in (("nocc", "oc"), ("nind", "ind")):
        dmat = pd.get_dummies(df[col].astype(int), prefix=pref, drop_first=True, dtype=float)
        for c in dmat.columns:
            out[c] = dmat[c]
    return out


def run_cfvm_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    base_dir = Path(__file__).resolve().parents[1]
    harness_dir = base_dir / "harness"
    r_script = harness_dir / "run_cfvm_r.R"
    r_json = harness_dir / "r_cfvm_results.json"

    subprocess.run(
        [str(RSCRIPT_EXE), str(r_script), str(base_dir)],
        check=True,
    )
    r_res = json.loads(r_json.read_text(encoding="utf-8"))

    records: list[EstimateRecord] = []
    q_tags = [(0.10, "p10"), (0.25, "p25"), (0.50, "p50"), (0.75, "p75"), (0.90, "p90")]

    for year, fname, wkey in (
        (1979, "un79rw.dta", "wave_1979"),
        (1988, "cps88.dta", "wave_1988"),
    ):
        dta_p = base_dir / "upstream" / "extracted" / "Data" / fname
        fpath_posix = dta_p.resolve().as_posix()
        wdata = r_res[wkey]
        n_obs = int(wdata["qr_tier2"]["n_total"])

        # Mean benchmarks across Tier 1, Tier 2, and Tier 4 on identical CFVM microdata
        mdf = _prep_mean_df(dta_p, year)
        t2_covs = [
            "smsa",
            "nonwhite",
            "g1_4",
            "g5_6",
            "g7_8",
            "g9",
            "g10",
            "g11",
            "hs",
            "sc",
            "col",
            "exper",
            "exper2",
            "exper3",
            "exper4",
        ]
        t2_covs = [
            c
            for c in t2_covs
            if mdf.loc[mdf["female"] == 0, c].std() > 1e-6
            and mdf.loc[mdf["female"] == 1, c].std() > 1e-6
        ]
        oc_ind_covs = [
            c
            for c in mdf.columns
            if (c.startswith("oc_") or c.startswith("ind_"))
            and mdf.loc[mdf["female"] == 0, c].sum() >= 5
            and mdf.loc[mdf["female"] == 1, c].sum() >= 5
        ]
        t4_covs = [*t2_covs, "partt", "union", *oc_ind_covs]

        ob_t2 = oaxaca_blinder(
            mdf,
            outcome="logw",
            group_col="female",
            covariates=t2_covs,
            group_a_val=1,
            group_b_val=0,
            reference="group_b",
            weight_col="eweight",
        )
        ob_t4 = oaxaca_blinder(
            mdf,
            outcome="logw",
            group_col="female",
            covariates=t4_covs,
            group_a_val=1,
            group_b_val=0,
            reference="group_b",
            weight_col="eweight",
        )

        records.append(
            EstimateRecord(
                estimate_id=f"cfvm_2013_cps{year}_mean_t1_raw",
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="peer_reviewed",
                estimand_family="log_wage_gap",
                effect_size=round(ob_t2.raw_diff, 6),
                std_error=round(ob_t2.raw_diff_se, 6),
                sample_size=n_obs,
                country="United States",
                year_start=year,
                year_end=year,
                pay_concept="hourly_log_wage",
                female_minus_male_sign=True,
                decomposition_reference="raw_difference",
                source_type="replicated_original",
                table_ref="replications/chernozhukov_fernandez_val_melly_2013/harness/run_replication.py",
                notes=f"Tier 1 unconditional weighted mean log hourly wage gap on CFVM (2013) bundled {fname} ({year} CPS, 1979 USD).",
                provenance={
                    "paper_id": STUDY_ID,
                    "file_path": fpath_posix,
                    "source_type": "supplement_table",
                    "target_text": f"Computed cfvm_2013_cps{year}_mean_t1_raw on {fname}",
                },
            )
        )
        records.append(
            EstimateRecord(
                estimate_id=f"cfvm_2013_cps{year}_mean_t2_humcap",
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="peer_reviewed",
                estimand_family="log_wage_gap",
                effect_size=round(ob_t2.unexplained, 6),
                std_error=round(ob_t2.unexplained_se, 6),
                sample_size=n_obs,
                country="United States",
                year_start=year,
                year_end=year,
                pay_concept="hourly_log_wage",
                female_minus_male_sign=True,
                controls_education=True,
                controls_potential_exp=True,
                decomposition_reference="male_coefficients",
                source_type="replicated_original",
                table_ref="replications/chernozhukov_fernandez_val_melly_2013/harness/run_replication.py",
                notes=f"Tier 2 pre-career schooling spline and quartic potential experience Oaxaca wage-structure mean log hourly gap on CFVM {fname} ({year} CPS).",
                provenance={
                    "paper_id": STUDY_ID,
                    "file_path": fpath_posix,
                    "source_type": "supplement_table",
                    "target_text": f"Computed cfvm_2013_cps{year}_mean_t2_humcap on {fname}",
                },
            )
        )
        records.append(
            EstimateRecord(
                estimate_id=f"cfvm_2013_cps{year}_mean_t4_full",
                study_id=STUDY_ID,
                study_citation=STUDY_CITATION,
                publication_status="peer_reviewed",
                estimand_family="log_wage_gap",
                effect_size=round(ob_t4.unexplained, 6),
                std_error=round(ob_t4.unexplained_se, 6),
                sample_size=n_obs,
                country="United States",
                year_start=year,
                year_end=year,
                pay_concept="hourly_log_wage",
                female_minus_male_sign=True,
                controls_education=True,
                controls_potential_exp=True,
                controls_hours=True,
                controls_occupation=True,
                controls_industry=True,
                controls_union=True,
                decomposition_reference="male_coefficients",
                source_type="replicated_original",
                table_ref="replications/chernozhukov_fernandez_val_melly_2013/harness/run_replication.py",
                notes=f"Tier 4 full CFVM covariate set (adding part-time, union, occupation, and 19 industry indicators) Oaxaca wage-structure mean log hourly gap on {fname} ({year} CPS).",
                provenance={
                    "paper_id": STUDY_ID,
                    "file_path": fpath_posix,
                    "source_type": "supplement_table",
                    "target_text": f"Computed cfvm_2013_cps{year}_mean_t4_full on {fname}",
                },
            )
        )

        # Quantile counterfactual decompositions across p10, p25, p50, p75, p90
        for idx, (tau, qtag) in enumerate(q_tags):
            efam = (
                f"quantile_log_wage_gap_{qtag}"
                if qtag in ("p10", "p50", "p90")
                else "quantile_log_wage_gap"
            )

            # Tier 1 observed quantile gap
            records.append(
                EstimateRecord(
                    estimate_id=f"cfvm_2013_cps{year}_{qtag}_t1_raw",
                    study_id=STUDY_ID,
                    study_citation=STUDY_CITATION,
                    publication_status="peer_reviewed",
                    estimand_family=efam,
                    effect_size=round(float(wdata["qr_tier2"]["raw_gap"][idx]), 6),
                    std_error=round(float(wdata["qr_tier2"]["raw_gap_se"][idx]), 6),
                    sample_size=n_obs,
                    country="United States",
                    year_start=year,
                    year_end=year,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    decomposition_reference=f"cfvm_observed_{qtag}",
                    source_type="replicated_original",
                    table_ref="replications/chernozhukov_fernandez_val_melly_2013/harness/run_cfvm_r.R",
                    notes=f"Tier 1 unconditional observed {qtag} (tau={tau:.2f}) female-minus-male log hourly wage gap on CFVM bundled {fname} ({year} CPS; R 4.5.1 exchangeable multiplier bootstrap SE).",
                    provenance={
                        "paper_id": STUDY_ID,
                        "file_path": fpath_posix,
                        "source_type": "supplement_table",
                        "target_text": f"Computed cfvm_2013_cps{year}_{qtag}_t1_raw via R 4.5.1 quantreg on {fname}",
                    },
                )
            )

            # Tier 2 counterfactual QR wage-structure gap (education + potential experience)
            records.append(
                EstimateRecord(
                    estimate_id=f"cfvm_2013_cps{year}_{qtag}_t2_qr_struct",
                    study_id=STUDY_ID,
                    study_citation=STUDY_CITATION,
                    publication_status="peer_reviewed",
                    estimand_family=efam,
                    effect_size=round(float(wdata["qr_tier2"]["struct_male_x"][idx]), 6),
                    std_error=round(float(wdata["qr_tier2"]["struct_male_x_se"][idx]), 6),
                    sample_size=n_obs,
                    country="United States",
                    year_start=year,
                    year_end=year,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    controls_education=True,
                    controls_potential_exp=True,
                    decomposition_reference=f"cfvm_qr_male_x_{qtag}",
                    source_type="replicated_original",
                    table_ref="replications/chernozhukov_fernandez_val_melly_2013/harness/run_cfvm_r.R",
                    notes=(
                        f"Tier 2 CFVM (2013) counterfactual quantile-regression wage-structure effect Q_{tau:.2f}(Y<F|M>) - Q_{tau:.2f}(Y<M|M>) "
                        f"conditioning on schooling spline, quartic potential experience, race, and SMSA ({fname}, {year} CPS; uniform 95% band crit={wdata['qr_tier2']['uniform_band_crit95']:.2f})."
                    ),
                    provenance={
                        "paper_id": STUDY_ID,
                        "file_path": fpath_posix,
                        "source_type": "supplement_table",
                        "target_text": f"Computed cfvm_2013_cps{year}_{qtag}_t2_qr_struct via R 4.5.1 quantreg on {fname}",
                    },
                )
            )

            # Tier 4 counterfactual QR wage-structure gap (full CFVM covariates: + partt, union, occ, ind)
            records.append(
                EstimateRecord(
                    estimate_id=f"cfvm_2013_cps{year}_{qtag}_t4_qr_struct",
                    study_id=STUDY_ID,
                    study_citation=STUDY_CITATION,
                    publication_status="peer_reviewed",
                    estimand_family=efam,
                    effect_size=round(float(wdata["qr_tier4"]["struct_male_x"][idx]), 6),
                    std_error=round(float(wdata["qr_tier4"]["struct_male_x_se"][idx]), 6),
                    sample_size=n_obs,
                    country="United States",
                    year_start=year,
                    year_end=year,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    controls_occupation=True,
                    controls_industry=True,
                    controls_union=True,
                    decomposition_reference=f"cfvm_qr_male_x_{qtag}",
                    source_type="replicated_original",
                    table_ref="replications/chernozhukov_fernandez_val_melly_2013/harness/run_cfvm_r.R",
                    notes=(
                        f"Tier 4 CFVM (2013) counterfactual quantile-regression wage-structure effect Q_{tau:.2f}(Y<F|M>) - Q_{tau:.2f}(Y<M|M>) "
                        f"conditioning on full 46-regressor specification including part-time, union, occupation, and industry ({fname}, {year} CPS)."
                    ),
                    provenance={
                        "paper_id": STUDY_ID,
                        "file_path": fpath_posix,
                        "source_type": "supplement_table",
                        "target_text": f"Computed cfvm_2013_cps{year}_{qtag}_t4_qr_struct via R 4.5.1 quantreg on {fname}",
                    },
                )
            )

            # Tier 4 counterfactual Logit Distribution Regression (DR) wage-structure gap
            records.append(
                EstimateRecord(
                    estimate_id=f"cfvm_2013_cps{year}_{qtag}_t4_dr_struct",
                    study_id=STUDY_ID,
                    study_citation=STUDY_CITATION,
                    publication_status="peer_reviewed",
                    estimand_family=efam,
                    effect_size=round(float(wdata["dr_tier4"]["struct_male_x"][idx]), 6),
                    std_error=round(float(wdata["dr_tier4"]["struct_male_x_se"][idx]), 6),
                    sample_size=n_obs,
                    country="United States",
                    year_start=year,
                    year_end=year,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    controls_education=True,
                    controls_potential_exp=True,
                    controls_hours=True,
                    controls_occupation=True,
                    controls_industry=True,
                    controls_union=True,
                    decomposition_reference=f"cfvm_logit_dr_male_x_{qtag}",
                    source_type="replicated_original",
                    table_ref="replications/chernozhukov_fernandez_val_melly_2013/harness/run_cfvm_r.R",
                    notes=(
                        f"Tier 4 CFVM (2013) counterfactual logit distribution-regression (DR) wage-structure effect at {qtag} (tau={tau:.2f}) "
                        f"conditioning on full 46-regressor specification ({fname}, {year} CPS)."
                    ),
                    provenance={
                        "paper_id": STUDY_ID,
                        "file_path": fpath_posix,
                        "source_type": "supplement_table",
                        "target_text": f"Computed cfvm_2013_cps{year}_{qtag}_t4_dr_struct via R 4.5.1 logit DR on {fname}",
                    },
                )
            )

    (harness_dir / "results.json").write_text(json.dumps(r_res, indent=2), encoding="utf-8")
    (harness_dir / "estimates.json").write_text(
        json.dumps([r.model_dump() for r in records], indent=2), encoding="utf-8"
    )
    return records, r_res


if __name__ == "__main__":
    recs, _ = run_cfvm_replication()
    print(f"CFVM (2013): generated {len(recs)} EstimateRecord rows.")
