# SPDX-License-Identifier: MIT
"""Stata-free Python replication of Baltagi & Ghosh (2017, JAE), doi:10.1002/jae.2477,
replicating Firpo, Fortin & Lemieux (2009, Econometrica) Unconditional Quantile Regressions.

Executes:
1. FFL (2009) / Baltagi & Ghosh (2017) Table 1 validation on `men8385.dta` (N = 266,956 CPS MORG 1983-1985 men)
   for OLS and Unconditional Quantile Regressions (`gpg.stata_tools.rif_quantile` at p10, p50, p90).
2. Baltagi & Ghosh (2017) Table 2 separate Male & Female UQR wage equations on the bundled Autor, Katz & Kearney
   (2008) March CPS full-time extracts (`Year1973_{Female,Male}.dta`, `Year1989_{Female,Male}.dta`,
   `Year2005_{Female,Male}.dta`), PLUS pooled Male-vs-Female OLS, Blinder-Oaxaca (`oaxaca_blinder`),
   and FFL RIF Unconditional Quantile (`p10, p50, p90`) gender wage gap decompositions across 1973, 1989, and 2005.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pyfixest as pf

from gpg.paths import REPLICATIONS_DIR
from gpg.schema import EstimateRecord
from gpg.stata_tools import oaxaca_blinder, read_stata_file, rif_quantile


def run_baltagi_ghosh_2017_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    """Run FFL (2009) and Baltagi & Ghosh (2017) replications and gender RIF decompositions."""
    study_dir = REPLICATIONS_DIR / "baltagi_ghosh_2017"
    ext_dir = study_dir / "upstream" / "extracted"

    records: list[EstimateRecord] = []
    summary: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Table 1 Econometric Validation: FFL (2009) `men8385.dta` (N = 266,956)
    # ------------------------------------------------------------------
    ffl_path = ext_dir / "men8385.dta"
    ffl_df, _ = read_stata_file(ffl_path)
    ffl_rhs = "covered + marr + nonwhite + ed0 + ed1 + ed3 + ed4 + ed5 + ex1 + ex2 + ex3 + ex4 + ex6 + ex7 + ex8 + ex9"

    m_ols = pf.feols(f"lwage ~ {ffl_rhs}", data=ffl_df, weights="eweight", vcov="hetero")
    ffl_table1: dict[str, Any] = {
        "n_obs": int(m_ols._N),
        "ols_covered": round(float(m_ols.coef()["covered"]), 4),
        "ols_covered_se": round(float(m_ols.se()["covered"]), 4),
        "ols_ed4_college": round(float(m_ols.coef()["ed4"]), 4),
    }
    for q_tau, q_tag in ((0.10, "p10"), (0.50, "p50"), (0.90, "p90")):
        ffl_df[f"rif_{q_tag}"] = rif_quantile(ffl_df["lwage"], q_tau, weights=ffl_df["eweight"])
        mq = pf.feols(f"rif_{q_tag} ~ {ffl_rhs}", data=ffl_df, weights="eweight", vcov="hetero")
        ffl_table1[f"uqr_{q_tag}_covered"] = round(float(mq.coef()["covered"]), 4)
        ffl_table1[f"uqr_{q_tag}_covered_se"] = round(float(mq.se()["covered"]), 4)
        ffl_table1[f"uqr_{q_tag}_ed4_college"] = round(float(mq.coef()["ed4"]), 4)
    summary["table1_ffl_men8385_validation"] = ffl_table1

    # ------------------------------------------------------------------
    # 2. Table 2 & Gender Wage Gap Decompositions (1973, 1989, 2005 March CPS Full-Time)
    # ------------------------------------------------------------------
    # Omit reference category `HS_grad` (and `HS_grad_exp1`) for full-rank design
    akk_covs = [
        "HS_drop",
        "col_dop",
        "col_grad",
        "post_col",
        "exp1",
        "exp2",
        "exp3",
        "exp4",
        "black",
        "other",
        "HS_drop_exp1",
        "col_dop_exp1",
        "col_grad_exp1",
        "post_col_exp1",
    ]
    akk_rhs = " + ".join(akk_covs)

    years_summary: list[dict[str, Any]] = []
    for year in (1973, 1989, 2005):
        f_path = ext_dir / f"Year{year}_Female.dta"
        m_path = ext_dir / f"Year{year}_Male.dta"
        df_f, _ = read_stata_file(f_path)
        df_m, _ = read_stata_file(m_path)
        df_f["female"] = 1
        df_m["female"] = 0

        # Within-gender Table 2 UQR college returns (`col_grad` vs `HS_grad`)
        within_gender: dict[str, Any] = {}
        for g_label, g_df in (("female", df_f), ("male", df_m)):
            g_work = g_df.loc[g_df["regweight"] > 0].copy()
            g_ols = pf.feols(
                f"rlnhrwage ~ {akk_rhs}", data=g_work, weights="regweight", vcov="hetero"
            )
            g_res: dict[str, float] = {"ols_col_grad": round(float(g_ols.coef()["col_grad"]), 4)}
            for q_tau, q_tag in ((0.10, "p10"), (0.50, "p50"), (0.90, "p90")):
                g_work[f"rif_{q_tag}"] = rif_quantile(
                    g_work["rlnhrwage"], q_tau, weights=g_work["regweight"]
                )
                g_q = pf.feols(
                    f"rif_{q_tag} ~ {akk_rhs}", data=g_work, weights="regweight", vcov="hetero"
                )
                g_res[f"uqr_{q_tag}_col_grad"] = round(float(g_q.coef()["col_grad"]), 4)
                g_res[f"uqr_{q_tag}_post_col"] = round(float(g_q.coef()["post_col"]), 4)
            within_gender[g_label] = g_res

        # Pooled Female + Male analysis for gender wage gap across mean & distribution
        pooled = pd.concat([df_f, df_m], ignore_index=True)
        pooled = pooled.loc[pooled["regweight"] > 0].copy()
        n_tot = len(pooled)
        pair_prov_path = f_path.resolve().as_posix()

        # (a) Raw WLS gender gap
        m_raw = pf.feols("rlnhrwage ~ female", data=pooled, weights="regweight", vcov="hetero")
        b_raw, se_raw = float(m_raw.coef()["female"]), float(m_raw.se()["female"])

        # (b) Human-capital adjusted WLS gender gap
        m_adj = pf.feols(
            f"rlnhrwage ~ female + {akk_rhs}", data=pooled, weights="regweight", vcov="hetero"
        )
        b_adj, se_adj = float(m_adj.coef()["female"]), float(m_adj.se()["female"])

        # (c) Blinder-Oaxaca (`reference="pooled"` and `reference="group_a"` male reference)
        ob_pool = oaxaca_blinder(
            pooled,
            outcome="rlnhrwage",
            group_col="female",
            covariates=akk_covs,
            group_a_val=1,
            group_b_val=0,
            reference="pooled",
            weight_col="regweight",
        )
        ob_male = oaxaca_blinder(
            pooled,
            outcome="rlnhrwage",
            group_col="female",
            covariates=akk_covs,
            group_a_val=0,
            group_b_val=1,
            reference="group_a",
            weight_col="regweight",
        )
        unexp_male_ref = -ob_male.unexplained

        base_meta = dict(
            study_id="baltagi_ghosh_2017",
            study_citation="Baltagi & Ghosh (2017, JAE) replication of Firpo, Fortin & Lemieux (2009) on March CPS full-time files",
            publication_status="peer_reviewed",
            country="United States",
            year_start=year,
            year_end=year,
            pay_concept="hourly_log_wage",
            female_minus_male_sign=True,
            controls_hours=True,
            source_type="replicated_original",
            table_ref="Table 2 microdata (replications/baltagi_ghosh_2017/harness/run_replication.py)",
        )

        for eid, eff, se, hc_flag, ref_name, note_txt in (
            (
                f"baltagi_ghosh_2017_cps_{year}_raw",
                b_raw,
                se_raw,
                False,
                "ols_raw",
                f"Raw WLS gender real log hourly wage gap on March CPS full-time workers aged 16-64 (Year{year}_Female/Male.dta, N={n_tot:,}).",
            ),
            (
                f"baltagi_ghosh_2017_cps_{year}_humcap_ols",
                b_adj,
                se_adj,
                True,
                "ols_pooled",
                f"Human-capital adjusted WLS gender real log hourly wage gap controlling for 5 schooling categories, quartic experience, education x experience, and race ({year}).",
            ),
            (
                f"baltagi_ghosh_2017_cps_{year}_oaxaca_pooled",
                ob_pool.unexplained,
                ob_pool.unexplained_se,
                True,
                "pooled",
                f"Twofold Blinder-Oaxaca pooled unexplained gender log wage gap (raw={ob_pool.raw_diff:.4f}, explained={ob_pool.explained:.4f}, unexplained={ob_pool.unexplained:.4f}; {year}).",
            ),
            (
                f"baltagi_ghosh_2017_cps_{year}_oaxaca_male_ref",
                unexp_male_ref,
                ob_male.unexplained_se,
                True,
                "male_coefficients",
                f"Twofold Blinder-Oaxaca male-coefficients unexplained gender log wage gap, negated from male-minus-female ({ob_male.unexplained:.4f}) to female-minus-male ({unexp_male_ref:.4f}; {year}).",
            ),
        ):
            records.append(
                EstimateRecord(
                    estimate_id=eid,
                    estimand_family="log_wage_gap",
                    effect_size=round(eff, 6),
                    std_error=round(se, 6),
                    sample_size=n_tot,
                    controls_education=hc_flag,
                    controls_potential_exp=hc_flag,
                    decomposition_reference=ref_name,
                    notes=note_txt,
                    provenance={
                        "paper_id": "baltagi_ghosh_2017",
                        "file_path": pair_prov_path,
                        "source_type": "supplement_table",
                        "target_text": f"Computed {eid} pooling Year{year}_Female.dta and Year{year}_Male.dta",
                    },
                    **base_meta,
                )
            )

        # (d) FFL Unconditional Quantile RIF regressions & RIF-Oaxaca decompositions at p10, p50, p90
        q_res: dict[str, Any] = {}
        for q_tau, q_tag in ((0.10, "p10"), (0.50, "p50"), (0.90, "p90")):
            rif_col = f"rif_pool_{q_tag}"
            pooled[rif_col] = rif_quantile(pooled["rlnhrwage"], q_tau, weights=pooled["regweight"])

            mq_raw = pf.feols(
                f"{rif_col} ~ female", data=pooled, weights="regweight", vcov="hetero"
            )
            bq_r, seq_r = float(mq_raw.coef()["female"]), float(mq_raw.se()["female"])

            mq_adj = pf.feols(
                f"{rif_col} ~ female + {akk_rhs}", data=pooled, weights="regweight", vcov="hetero"
            )
            bq_a, seq_a = float(mq_adj.coef()["female"]), float(mq_adj.se()["female"])

            # Separate group-specific RIFs for exact FFL (2009, 2018) RIF-Oaxaca unconditional quantile decomposition
            pooled[f"rif_grp_{q_tag}"] = 0.0
            mask_f = pooled["female"] == 1
            pooled.loc[mask_f, f"rif_grp_{q_tag}"] = rif_quantile(
                pooled.loc[mask_f, "rlnhrwage"], q_tau, weights=pooled.loc[mask_f, "regweight"]
            )
            pooled.loc[~mask_f, f"rif_grp_{q_tag}"] = rif_quantile(
                pooled.loc[~mask_f, "rlnhrwage"], q_tau, weights=pooled.loc[~mask_f, "regweight"]
            )
            ob_rif = oaxaca_blinder(
                pooled,
                outcome=f"rif_grp_{q_tag}",
                group_col="female",
                covariates=akk_covs,
                group_a_val=1,
                group_b_val=0,
                reference="pooled",
                weight_col="regweight",
            )

            q_res[q_tag] = {
                "pooled_rif_raw": round(bq_r, 4),
                "pooled_rif_adj": round(bq_a, 4),
                "ffl_oaxaca_raw_quantile_diff": round(ob_rif.raw_diff, 4),
                "ffl_oaxaca_unexplained": round(ob_rif.unexplained, 4),
                "ffl_oaxaca_unexplained_se": round(ob_rif.unexplained_se, 4),
            }

            records.append(
                EstimateRecord(
                    estimate_id=f"baltagi_ghosh_2017_cps_{year}_uqr_{q_tag}_adj",
                    estimand_family=f"quantile_log_wage_gap_{q_tag}",
                    effect_size=round(bq_a, 6),
                    std_error=round(seq_a, 6),
                    sample_size=n_tot,
                    controls_education=True,
                    controls_potential_exp=True,
                    decomposition_reference=f"uqr_{q_tag}_pooled",
                    notes=f"FFL (2009) covariate-adjusted unconditional {q_tag} quantile regression gender log wage effect on March CPS full-time sample ({year}).",
                    provenance={
                        "paper_id": "baltagi_ghosh_2017",
                        "file_path": pair_prov_path,
                        "source_type": "supplement_table",
                        "target_text": f"Computed FFL UQR {q_tag} pooling Year{year}_Female.dta and Year{year}_Male.dta",
                    },
                    **base_meta,
                )
            )
            records.append(
                EstimateRecord(
                    estimate_id=f"baltagi_ghosh_2017_cps_{year}_rif_oaxaca_{q_tag}_unexplained",
                    estimand_family=f"quantile_log_wage_gap_{q_tag}",
                    effect_size=round(ob_rif.unexplained, 6),
                    std_error=round(ob_rif.unexplained_se, 6),
                    sample_size=n_tot,
                    controls_education=True,
                    controls_potential_exp=True,
                    decomposition_reference=f"rif_oaxaca_pooled_{q_tag}",
                    notes=(
                        f"FFL RIF-Oaxaca {q_tag} quantile wage structure (unexplained) gap "
                        f"(raw quantile diff={ob_rif.raw_diff:.4f}, explained={ob_rif.explained:.4f}, unexplained={ob_rif.unexplained:.4f}; {year})."
                    ),
                    provenance={
                        "paper_id": "baltagi_ghosh_2017",
                        "file_path": pair_prov_path,
                        "source_type": "supplement_table",
                        "target_text": f"Computed FFL RIF-Oaxaca {q_tag} pooling Year{year}_Female.dta and Year{year}_Male.dta",
                    },
                    **base_meta,
                )
            )

        years_summary.append(
            {
                "year": year,
                "n_female": len(df_f),
                "n_male": len(df_m),
                "n_total": n_tot,
                "raw_gap": round(b_raw, 4),
                "humcap_ols_gap": round(b_adj, 4),
                "oaxaca_pooled_unexplained": round(ob_pool.unexplained, 4),
                "oaxaca_male_ref_unexplained": round(unexp_male_ref, 4),
                "quantiles": q_res,
                "within_gender_table2": within_gender,
            }
        )

    summary["table2_and_gender_decompositions"] = years_summary
    out_path = study_dir / "harness" / "replication_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[Baltagi & Ghosh 2017] Replicated {len(records)} gender gap records "
        f"(FFL men8385 union OLS={ffl_table1['ols_covered']:.4f}, p10={ffl_table1['uqr_p10_covered']:.4f}, p50={ffl_table1['uqr_p50_covered']:.4f}, p90={ffl_table1['uqr_p90_covered']:.4f})."
    )
    return records, summary


if __name__ == "__main__":
    run_baltagi_ghosh_2017_replication()
