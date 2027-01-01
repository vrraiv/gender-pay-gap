# SPDX-License-Identifier: MIT
"""Stata-free Python replication of Firpo, Fortin & Lemieux (2009, Econometrica).

1. Certifies FFL (2009) Table 1 / Figure 1A unconditional quantile regression (RIF-OLS
   with Gaussian kernel bandwidth 0.06 and RIF-Logit marginal effects) on bundled
   `men8385.dta` (N = 266,956 U.S. male workers, CPS MORG 1983-1985), recording exact
   certification diagnostics in `results.json`.
2. Applies FFL (2009) RIF-Oaxaca-Blinder unconditional quantile decompositions across
   p10, p25, p50, p75, and p90 and across all four causal conditioning tiers (Tier 1
   unconditional, Tier 2 schooling & potential experience, Tier 3 adding hours mediators,
   and Tier 4 adding union, public sector, occupation, and industry colliders) on
   untouched NBER CPS MORG 1985 (`morg1985.dta`, matching FFL's 1983-1985 CPS ORG era)
   and pre-pandemic CPS MORG 2019 (`morg2019.dta`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from gpg.paths import DATA_DIR
from gpg.schema import EstimateRecord
from gpg.stata_tools import oaxaca_blinder, read_stata_file, rif_quantile

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))
from w2a_us_cps_ladder import load_harmonized_cps_wave  # noqa: E402

STUDY_ID = "firpo_fortin_lemieux_2009"
STUDY_CITATION = (
    "Firpo, Sergio, Nicole M. Fortin, and Thomas Lemieux (2009), "
    "'Unconditional Quantile Regressions', Econometrica 77(3): 953-973 "
    "(RIF-OLS/RIF-Logit certification on men8385.dta + CPS MORG 1985 & 2019 RIF-Oaxaca gender decompositions)"
)


def _gaussian_kdensity_at_q(
    y: np.ndarray, q_val: float, h: float = 0.06, weights: np.ndarray | None = None
) -> float:
    """Exact Stata `kdensity xvar, gaussian width(0.06)` evaluation at point `q_val`."""
    u = (y - q_val) / h
    kern = np.exp(-0.5 * (u**2)) / (np.sqrt(2.0 * np.pi) * h)
    if weights is None:
        return float(np.mean(kern))
    w = weights / np.sum(weights)
    return float(np.sum(w * kern))


def _ffl_rif_fixed_bw(
    y: np.ndarray, tau: float, h: float = 0.06, weights: np.ndarray | None = None
) -> tuple[np.ndarray, float, float]:
    """Compute FFL (2009) RIF using exact Gaussian bandwidth `h = 0.06` (`autounion_uqr_boot.do`)."""
    if weights is None:
        q_tau = float(np.quantile(y, tau))
    else:
        sorter = np.argsort(y)
        ys = y[sorter]
        ws = weights[sorter]
        cdf = np.cumsum(ws) / np.sum(ws)
        q_tau = float(np.interp(tau, cdf, ys))
    f_q = _gaussian_kdensity_at_q(y, q_tau, h=h, weights=weights)
    rif = np.where(y >= q_tau, q_tau + tau / f_q, q_tau - (1.0 - tau) / f_q)
    return rif, q_tau, f_q


def certify_ffl_men8385(dta_path: Path) -> dict[str, Any]:
    """Replicate `autounion_uqr_boot.do` and `autounion_riflogit.do` on `men8385.dta` (N=266,956)."""
    df, _ = read_stata_file(dta_path)
    reg_cols = [
        "covered",
        "nonwhite",
        "marr",
        "ed0",
        "ed1",
        "ed3",
        "ed4",
        "ed5",
        "ex1",
        "ex2",
        "ex3",
        "ex4",
        "ex6",
        "ex7",
        "ex8",
        "ex9",
    ]
    y = df["lwage"].to_numpy(float)
    X = sm.add_constant(df[reg_cols].to_numpy(float))

    ols = sm.OLS(y, X).fit(cov_type="HC1")
    out: dict[str, Any] = {
        "n_obs": int(len(df)),
        "ols_covered_coef": round(float(ols.params[1]), 6),
        "ols_covered_se": round(float(ols.bse[1]), 6),
        "quantiles": {},
    }

    for tau in (0.10, 0.25, 0.50, 0.75, 0.90):
        rif_y, q_val, f_q = _ffl_rif_fixed_bw(y, tau, h=0.06)
        uqr = sm.OLS(rif_y, X).fit(cov_type="HC1")

        # RIF-Logit (`autounion_riflogit.do` discrete change (pr1 - pr0) / f_q)
        depv = (y >= q_val).astype(float)
        lgt = sm.Logit(depv, X).fit(disp=False)
        X1 = X.copy()
        X0 = X.copy()
        X1[:, 1] = 1.0
        X0[:, 1] = 0.0
        pr1 = lgt.predict(X1)
        pr0 = lgt.predict(X0)
        rif_logit_me = float(np.mean((pr1 - pr0) / f_q))

        out["quantiles"][f"p{int(tau * 100)}"] = {
            "q_lwage": round(q_val, 5),
            "density_h06": round(f_q, 5),
            "rif_ols_covered": round(float(uqr.params[1]), 6),
            "rif_ols_hc1_se": round(float(uqr.bse[1]), 6),
            "rif_logit_covered": round(rif_logit_me, 6),
        }
    return out


def _build_tier_dummies(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Prepare dummy matrices for Tiers 2, 3, and 4 RIF-Oaxaca decompositions."""
    work = df[
        [
            "ln_hrwage",
            "female",
            "earnwt",
            "educ_years",
            "pot_exp",
            "pot_exp_sq",
            "fulltime",
            "ln_hours",
            "public_sector",
            "union_cov",
        ]
    ].copy()
    is_f = df["female"].to_numpy() == 1

    def _safe_dummies(col: str, pref: str) -> list[str]:
        dmat = pd.get_dummies(df[col], prefix=pref, drop_first=True, dtype=float)
        kept = [
            c
            for c in dmat.columns
            if (dmat[c].to_numpy()[is_f].sum() >= 10) and (dmat[c].to_numpy()[~is_f].sum() >= 10)
        ]
        for c in kept:
            work[c] = dmat[c].to_numpy(float)
        return kept

    ed_c = _safe_dummies("educ_cat", "ed")
    rc_c = _safe_dummies("wbho", "rc")
    st_c = _safe_dummies("state_id", "st")
    mar_c = _safe_dummies("marital_cat", "mar")
    occ_c = _safe_dummies("docc_id", "docc")
    ind_c = _safe_dummies("dind_id", "dind")

    t2 = ["educ_years", "pot_exp", "pot_exp_sq", *ed_c, *rc_c, *st_c]
    t3 = [*t2, "fulltime", "ln_hours"]
    t4 = [*t3, "public_sector", "union_cov", *mar_c, *occ_c, *ind_c]
    return work, {"t2": t2, "t3": t3, "t4": t4}


def run_ffl_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    base_dir = Path(__file__).resolve().parents[1]
    men_dta = base_dir / "upstream" / "extracted" / "men8385.dta"
    cert = certify_ffl_men8385(men_dta)

    records: list[EstimateRecord] = []
    wave_diagnostics: dict[str, Any] = {}

    for year in (1985, 2019):
        cps_dta = DATA_DIR / "raw" / "cps_morg" / f"morg{year}.dta"
        fpath_posix = cps_dta.resolve().as_posix()
        df = load_harmonized_cps_wave(cps_dta, year)
        work, tier_covs = _build_tier_dummies(df)
        y = work["ln_hrwage"].to_numpy(float)
        w = work["earnwt"].to_numpy(float)

        wave_diagnostics[str(year)] = {"n_obs": int(len(work)), "quantiles": {}}

        for tau, qtag in (
            (0.10, "p10"),
            (0.25, "p25"),
            (0.50, "p50"),
            (0.75, "p75"),
            (0.90, "p90"),
        ):
            efam = (
                f"quantile_log_wage_gap_{qtag}"
                if qtag in ("p10", "p50", "p90")
                else "quantile_log_wage_gap"
            )

            # Group-specific RIF for exact RIF-Oaxaca-Blinder decomposition (Firpo, Fortin & Lemieux 2018; FFL 2009)
            # When decomposing Q_tau(Y_F) - Q_tau(Y_M), each group's RIF is evaluated around its own marginal quantile
            # so E[RIF_g(Y_g; q_tau)] = Q_tau(Y_g) and mean difference equals exact unconditional quantile difference!
            is_f = work["female"].to_numpy() == 1
            rif_grp = np.empty(len(work), dtype=float)
            rif_f, q_f, _ = _ffl_rif_fixed_bw(y[is_f], tau, h=0.06, weights=w[is_f])
            rif_m, q_m, _ = _ffl_rif_fixed_bw(y[~is_f], tau, h=0.06, weights=w[~is_f])
            rif_grp[is_f] = rif_f
            rif_grp[~is_f] = rif_m
            work[f"rif_grp_{qtag}"] = rif_grp

            # Pooled RIF (`gpg.stata_tools.rif_quantile`) for single-equation FFL UQR partial effect comparison
            work[f"rif_pool_{qtag}"] = rif_quantile(y, tau, weights=w)

            ob_t2 = oaxaca_blinder(
                work,
                outcome=f"rif_grp_{qtag}",
                group_col="female",
                covariates=tier_covs["t2"],
                group_a_val=1,
                group_b_val=0,
                reference="pooled",
                weight_col="earnwt",
            )
            ob_t3 = oaxaca_blinder(
                work,
                outcome=f"rif_grp_{qtag}",
                group_col="female",
                covariates=tier_covs["t3"],
                group_a_val=1,
                group_b_val=0,
                reference="pooled",
                weight_col="earnwt",
            )
            ob_t4 = oaxaca_blinder(
                work,
                outcome=f"rif_grp_{qtag}",
                group_col="female",
                covariates=tier_covs["t4"],
                group_a_val=1,
                group_b_val=0,
                reference="pooled",
                weight_col="earnwt",
            )

            wave_diagnostics[str(year)]["quantiles"][qtag] = {
                "q_female": round(q_f, 5),
                "q_male": round(q_m, 5),
                "t1_raw_diff": round(ob_t2.raw_diff, 5),
                "t2_unexplained": round(ob_t2.unexplained, 5),
                "t3_unexplained": round(ob_t3.unexplained, 5),
                "t4_unexplained": round(ob_t4.unexplained, 5),
            }

            tier_specs = [
                (
                    f"ffl_2009_cps{year}_{qtag}_t1_raw",
                    ob_t2.raw_diff,
                    ob_t2.raw_diff_se,
                    dict(),
                    f"rif_oaxaca_raw_{qtag}",
                    f"Tier 1 unconditional {qtag} (tau={tau:.2f}) female-minus-male log hourly wage gap via FFL (2009) group-RIF (h=0.06) on CPS MORG {year}.",
                ),
                (
                    f"ffl_2009_cps{year}_{qtag}_t2_humcap",
                    ob_t2.unexplained,
                    ob_t2.unexplained_se,
                    dict(controls_education=True, controls_potential_exp=True),
                    f"rif_oaxaca_pooled_{qtag}",
                    f"Tier 2 FFL (2009) RIF-Oaxaca pooled unexplained {qtag} log hourly wage gap conditioning on schooling, quadratic potential experience, race, and state FE (CPS MORG {year}; explained={ob_t2.explained:.4f}).",
                ),
                (
                    f"ffl_2009_cps{year}_{qtag}_t3_hours",
                    ob_t3.unexplained,
                    ob_t3.unexplained_se,
                    dict(controls_education=True, controls_potential_exp=True, controls_hours=True),
                    f"rif_oaxaca_pooled_{qtag}",
                    f"Tier 3 FFL (2009) RIF-Oaxaca pooled unexplained {qtag} log hourly wage gap adding full-time and log weekly hours mediators without occupation/industry controls (CPS MORG {year}; explained={ob_t3.explained:.4f}).",
                ),
                (
                    f"ffl_2009_cps{year}_{qtag}_t4_full",
                    ob_t4.unexplained,
                    ob_t4.unexplained_se,
                    dict(
                        controls_education=True,
                        controls_potential_exp=True,
                        controls_hours=True,
                        controls_occupation=True,
                        controls_industry=True,
                        controls_union=True,
                        controls_children_marital=True,
                    ),
                    f"rif_oaxaca_pooled_{qtag}",
                    f"Tier 4 FFL (2009) RIF-Oaxaca pooled unexplained {qtag} log hourly wage gap adding union coverage, public sector, marital status, and major occupation & industry controls (CPS MORG {year}; explained={ob_t4.explained:.4f}).",
                ),
            ]

            for eid, eff, se, flags, ref, note_txt in tier_specs:
                records.append(
                    EstimateRecord(
                        estimate_id=eid,
                        study_id=STUDY_ID,
                        study_citation=STUDY_CITATION,
                        publication_status="harmonized_replication",
                        estimand_family=efam,
                        effect_size=round(float(eff), 6),
                        std_error=round(float(se), 6),
                        sample_size=ob_t2.n_total,
                        country="United States",
                        year_start=year,
                        year_end=year,
                        pay_concept="hourly_log_wage",
                        female_minus_male_sign=True,
                        decomposition_reference=ref,
                        source_type="replicated_harmonized",
                        table_ref="replications/firpo_fortin_lemieux_2009/harness/run_replication.py",
                        notes=note_txt,
                        provenance={
                            "paper_id": STUDY_ID,
                            "file_path": fpath_posix,
                            "source_type": "supplement_table",
                            "target_text": f"Computed {eid} on {cps_dta.name} using FFL (2009) Gaussian h=0.06 RIF-Oaxaca",
                        },
                        **flags,
                    )
                )

    full_results = {"men8385_table1_certification": cert, "cps_morg_rif_oaxaca": wave_diagnostics}
    out_dir = Path(__file__).resolve().parent
    (out_dir / "results.json").write_text(json.dumps(full_results, indent=2), encoding="utf-8")
    (out_dir / "estimates.json").write_text(
        json.dumps([r.model_dump() for r in records], indent=2), encoding="utf-8"
    )
    return records, full_results


if __name__ == "__main__":
    recs, res = run_ffl_replication()
    print(f"FFL (2009): generated {len(recs)} EstimateRecord rows.")
    print("men8385 certification:", json.dumps(res["men8385_table1_certification"], indent=2))
