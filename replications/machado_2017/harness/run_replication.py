# SPDX-License-Identifier: MIT
"""Stata-free Python replication of Cecilia Machado (2017, JAE), doi:10.1002/jae.2561.

Replicates:
- Table 2 (NLSY79 selection subgroups: AFQT, occupation, cumulative hours to age 44)
- Table 4A & 4B (CPS ASEC 1976-1980 vs 2001-2005 local selection-corrected vs measured gender wage gaps by education)
- Table 5 Panels A-D (Aggregate CPS ASEC local vs measured gender wage gaps under education and education x marital weights)
- Figure 2 (Five-year CPS ASEC 1976-2005 trajectory: Local IV selection-corrected, Observed OLS, and Two-Step Heckman Probit)
- Table A3 (CPS 2-year matched panel 1979-2005 gender wage gaps for two-period stayers)
- Figure A5 (CPS June Fertility supplement 1979-2002 local FT gender wage gaps)
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from gpg.paths import REPLICATIONS_DIR
from gpg.schema import EstimateRecord


def _wls_hc1_or_stata_pw(
    y: np.ndarray, x: np.ndarray, w: np.ndarray, *, add_const: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Replicate Stata `reg y x [pw=w]` (or `, noc` when add_const=False) with HC1 robust covariance."""
    if add_const:
        x_mat = np.column_stack([np.ones(len(y)), x])
    else:
        x_mat = np.asarray(x, dtype=float)
    n, k = x_mat.shape
    sw = np.sqrt(w)[:, None]
    xw = x_mat * sw
    yw = y * np.sqrt(w)
    xtwx_inv = np.linalg.pinv(xw.T @ xw)
    beta = xtwx_inv @ (xw.T @ yw)
    resid = y - x_mat @ beta
    u = (w * resid)[:, None] * x_mat
    vcov = (n / max(n - k, 1)) * (xtwx_inv @ (u.T @ u) @ xtwx_inv)
    return beta, vcov


def _lincom(beta: np.ndarray, vcov: np.ndarray, weights_vec: np.ndarray) -> tuple[float, float]:
    """Compute linear combination `c' beta` and delta-method standard error `sqrt(c' V c)`."""
    est = float(weights_vec @ beta)
    var = float(weights_vec @ vcov @ weights_vec)
    return est, float(np.sqrt(max(var, 0.0)))


def _wmean(series: pd.Series, weights: pd.Series) -> float:
    w = weights.to_numpy(dtype=float)
    v = series.to_numpy(dtype=float)
    return float(np.sum(w * v) / np.sum(w))


def run_machado_2017_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    """Execute full Python replication of Machado (2017) on upstream JAE CSV extracts."""
    study_dir = REPLICATIONS_DIR / "machado_2017"
    ext_dir = study_dir / "upstream" / "extracted"
    cps_path = ext_dir / "cps.csv"
    nlsy_path = ext_dir / "nlsy79.csv"
    june_path = ext_dir / "june.csv"
    match_path = ext_dir / "mar_match.csv"

    records: list[EstimateRecord] = []
    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. CPS ASEC 1976-2005: Table 4A, Table 5, and Figure 2
    # ------------------------------------------------------------------
    cps_cols = [
        "year",
        "female",
        "wgt",
        "employed",
        "w_employed",
        "ft",
        "w_ft",
        "eduhsless",
        "edu12",
        "edu1315",
        "educollegeplus",
        "anychild6",
        "fiv",
        "group_edu",
        "group_edumar",
    ]
    cps = pd.read_csv(cps_path, sep="\t", usecols=cps_cols)

    # Table 4A: By education group x period (1976-1980 vs 2001-2005) x participation (employed, ft)
    edu_specs = [
        ("eduhsless", "lt_hs", "Less than high school"),
        ("edu12", "hs_grad", "High school graduate"),
        ("edu1315", "some_col", "Some college"),
        ("educollegeplus", "col_plus", "College graduate or more"),
    ]
    period_specs = [
        (1976, 1980, "1976_1980"),
        (2001, 2005, "2001_2005"),
    ]
    t4_summary: list[dict[str, Any]] = []
    for edu_col, edu_slug, edu_label in edu_specs:
        for y0, y1, p_slug in period_specs:
            for part, pay_c, hrs_flag, part_label in (
                ("employed", "hourly_log_wage", False, "All employed"),
                ("ft", "hourly_log_wage", True, "Full-time full-year"),
            ):
                sub = cps.loc[
                    (cps["year"] >= y0)
                    & (cps["year"] <= y1)
                    & (cps[edu_col] == 1)
                    & (cps[part] == 1)
                    & cps[f"w_{part}"].notna()
                    & (cps["wgt"] > 0)
                ]
                y = sub[f"w_{part}"].to_numpy(dtype=float)
                w = sub["wgt"].to_numpy(dtype=float)
                fem = sub["female"].to_numpy(dtype=float)
                fiv = sub["fiv"].to_numpy(dtype=float)
                n_obs = len(sub)

                # Measured OLS gap: reg w_part female [pw=wgt]
                b_m, v_m = _wls_hc1_or_stata_pw(y, fem[:, None], w, add_const=True)
                mgap, mgap_se = float(b_m[1]), float(np.sqrt(v_m[1, 1]))

                # Machado Local gap (always-employed / child<=6 instrument): reg w_part female fiv [pw=wgt]; lincom female+fiv
                b_l, v_l = _wls_hc1_or_stata_pw(y, np.column_stack([fem, fiv]), w, add_const=True)
                lgap, lgap_se = _lincom(b_l, v_l, np.array([0.0, 1.0, 1.0]))

                t4_summary.append(
                    {
                        "education": edu_slug,
                        "period": p_slug,
                        "sample": part,
                        "n_obs": n_obs,
                        "measured_gap": round(mgap, 4),
                        "measured_se": round(mgap_se, 4),
                        "local_gap": round(lgap, 4),
                        "local_se": round(lgap_se, 4),
                    }
                )

                for kind, est_v, se_v, sel_flag, desc in (
                    ("measured", mgap, mgap_se, False, "Measured OLS"),
                    (
                        "local_iv",
                        lgap,
                        lgap_se,
                        True,
                        "Machado local selection-corrected (anychild6 IV, female + fiv)",
                    ),
                ):
                    records.append(
                        EstimateRecord(
                            estimate_id=f"machado_2017_t4a_{part}_{edu_slug}_{p_slug}_{kind}",
                            study_id="machado_2017",
                            study_citation="Machado (2017, JAE) 'Unobserved selection heterogeneity and the gender wage gap'",
                            publication_status="peer_reviewed",
                            estimand_family="log_wage_gap",
                            effect_size=round(est_v, 6),
                            std_error=round(se_v, 6),
                            sample_size=n_obs,
                            country="United States",
                            year_start=y0,
                            year_end=y1,
                            pay_concept=pay_c,
                            female_minus_male_sign=True,
                            controls_education=True,
                            controls_hours=hrs_flag,
                            controls_selection=sel_flag,
                            decomposition_reference=kind,
                            source_type="replicated_original",
                            table_ref="Table 4A (replications/machado_2017/harness/run_replication.py)",
                            notes=f"{desc} log hourly wage gap for {edu_label}, {part_label} sample, CPS ASEC {y0}-{y1}.",
                            provenance={
                                "paper_id": "machado_2017",
                                "file_path": cps_path.resolve().as_posix(),
                                "source_type": "supplement_table",
                                "target_text": f"Replicated Table 4A ({edu_col}, {part}, {y0}-{y1}, {kind}) from main.do on cps.csv",
                            },
                        )
                    )
    results["table4a"] = t4_summary

    # Table 5: Aggregate Local & Measured gaps (Panels A/B: group_edu; Panels C/D: group_edumar)
    t5_summary: list[dict[str, Any]] = []
    for grp_col, panel_tag, mar_flag in (
        ("group_edu", "panel_ab_edu", False),
        ("group_edumar", "panel_cd_edumar", True),
    ):
        cats = sorted(cps[grp_col].dropna().unique().tolist())
        k_cells = len(cats)
        # Female population cell shares in 1976-1980 and 2001-2005
        f70 = cps.loc[(cps["year"].between(1976, 1980)) & (cps["female"] == 1)]
        f00 = cps.loc[(cps["year"].between(2001, 2005)) & (cps["female"] == 1)]
        w_f70 = np.array([_wmean((f70[grp_col] == c).astype(float), f70["wgt"]) for c in cats])
        w_f00 = np.array([_wmean((f00[grp_col] == c).astype(float), f00["wgt"]) for c in cats])

        for part, hrs_flag, part_label in (
            ("employed", False, "All employed"),
            ("ft", True, "Full-time full-year"),
        ):
            for y0, y1, p_slug, cell_weights in (
                (1976, 1980, "1976_1980", w_f70),
                (2001, 2005, "2001_2005", w_f00),
            ):
                sub = cps.loc[
                    cps["year"].between(y0, y1)
                    & (cps[part] == 1)
                    & cps[f"w_{part}"].notna()
                    & cps[grp_col].notna()
                    & (cps["wgt"] > 0)
                ]
                y = sub[f"w_{part}"].to_numpy(dtype=float)
                w = sub["wgt"].to_numpy(dtype=float)
                fem = sub["female"].to_numpy(dtype=float)
                iv = sub["anychild6"].to_numpy(dtype=float)
                d_mat = np.column_stack(
                    [(sub[grp_col].to_numpy() == c).astype(float) for c in cats]
                )

                # Local regression: d_*, fem*d_*, fem*iv*d_*, noc
                x_loc = np.column_stack([d_mat, d_mat * fem[:, None], d_mat * (fem * iv)[:, None]])
                b_loc, v_loc = _wls_hc1_or_stata_pw(y, x_loc, w, add_const=False)
                c_loc = np.concatenate([np.zeros(k_cells), cell_weights, cell_weights])
                lgap, lgap_se = _lincom(b_loc, v_loc, c_loc)

                # Measured regression: d_*, fem*d_*, noc
                x_meas = np.column_stack([d_mat, d_mat * fem[:, None]])
                b_meas, v_meas = _wls_hc1_or_stata_pw(y, x_meas, w, add_const=False)
                c_meas = np.concatenate([np.zeros(k_cells), cell_weights])
                mgap, mgap_se = _lincom(b_meas, v_meas, c_meas)

                t5_summary.append(
                    {
                        "panel": panel_tag,
                        "sample": part,
                        "period": p_slug,
                        "n_obs": len(sub),
                        "local_gap": round(lgap, 4),
                        "local_se": round(lgap_se, 4),
                        "measured_gap": round(mgap, 4),
                        "measured_se": round(mgap_se, 4),
                    }
                )

                for kind, est_v, se_v, sel_flag in (
                    ("local_iv", lgap, lgap_se, True),
                    ("measured", mgap, mgap_se, False),
                ):
                    records.append(
                        EstimateRecord(
                            estimate_id=f"machado_2017_t5_{panel_tag}_{part}_{p_slug}_{kind}",
                            study_id="machado_2017",
                            study_citation="Machado (2017, JAE) 'Unobserved selection heterogeneity and the gender wage gap'",
                            publication_status="peer_reviewed",
                            estimand_family="log_wage_gap",
                            effect_size=round(est_v, 6),
                            std_error=round(se_v, 6),
                            sample_size=len(sub),
                            country="United States",
                            year_start=y0,
                            year_end=y1,
                            pay_concept="hourly_log_wage",
                            female_minus_male_sign=True,
                            controls_education=True,
                            controls_hours=hrs_flag,
                            controls_children_marital=mar_flag,
                            controls_selection=sel_flag,
                            decomposition_reference=f"female_variable_weights_{kind}",
                            source_type="replicated_original",
                            table_ref="Table 5 (replications/machado_2017/harness/run_replication.py)",
                            notes=(
                                f"Table 5 ({panel_tag}, {part_label}, {y0}-{y1}) aggregate {'Machado local IV selection-corrected' if sel_flag else 'measured'} "
                                f"log hourly wage gap weighted by female cell shares."
                            ),
                            provenance={
                                "paper_id": "machado_2017",
                                "file_path": cps_path.resolve().as_posix(),
                                "source_type": "supplement_table",
                                "target_text": f"Replicated Table 5 ({panel_tag}, {part}, {y0}-{y1}, {kind}) from main.do on cps.csv",
                            },
                        )
                    )
    results["table5"] = t5_summary

    # Figure 2: All 6 five-year windows (1976-1980 ... 2001-2005) on FT sample (Local IV, Observed, Heckman Parametric)
    fig2_windows = [
        (1976, 1980),
        (1981, 1985),
        (1986, 1990),
        (1991, 1995),
        (1996, 2000),
        (2001, 2005),
    ]
    edu_cols = ["eduhsless", "edu12", "edu1315", "educollegeplus"]
    fig2_rows: list[dict[str, Any]] = []
    for y0, y1 in fig2_windows:
        win = cps.loc[cps["year"].between(y0, y1) & (cps["wgt"] > 0)].copy()
        win_f = win.loc[win["female"] == 1].copy()
        sca = np.array([_wmean(win_f[c], win_f["wgt"]) for c in edu_cols])

        # First-stage weighted Probit on female sample (matching `probit ft eduhsless.. anychild6 [pw=wgt] if female==1`)
        exog_f = win_f[[*edu_cols, "anychild6"]].to_numpy(dtype=float)
        endog_f = win_f["ft"].to_numpy(dtype=float)
        w_f_norm = win_f["wgt"].to_numpy(dtype=float)
        w_f_norm = w_f_norm / np.mean(w_f_norm)
        probit_fit = sm.GLM(
            endog_f,
            exog_f,
            family=sm.families.Binomial(link=sm.families.links.Probit()),
            freq_weights=w_f_norm,
        ).fit()
        xb_f = exog_f @ probit_fit.params
        imr_f = norm.pdf(xb_f) / np.clip(norm.cdf(xb_f), 1e-12, None)
        win["imr"] = 0.0
        win.loc[win["female"] == 1, "imr"] = imr_f

        ft_sub = win.loc[(win["ft"] == 1) & win["w_ft"].notna()]
        y = ft_sub["w_ft"].to_numpy(dtype=float)
        w = ft_sub["wgt"].to_numpy(dtype=float)
        fem = ft_sub["female"].to_numpy(dtype=float)
        iv = ft_sub["anychild6"].to_numpy(dtype=float)
        e_mat = ft_sub[edu_cols].to_numpy(dtype=float)
        imr_vec = ft_sub["imr"].to_numpy(dtype=float)

        # Local
        b_l, v_l = _wls_hc1_or_stata_pw(
            y,
            np.column_stack([e_mat, e_mat * fem[:, None], e_mat * (fem * iv)[:, None]]),
            w,
            add_const=False,
        )
        est_l, se_l = _lincom(b_l, v_l, np.concatenate([np.zeros(4), sca, sca]))

        # Observed
        b_o, v_o = _wls_hc1_or_stata_pw(
            y, np.column_stack([e_mat, e_mat * fem[:, None]]), w, add_const=False
        )
        est_o, se_o = _lincom(b_o, v_o, np.concatenate([np.zeros(4), sca]))

        # Parametric Heckman two-step
        b_p, v_p = _wls_hc1_or_stata_pw(
            y, np.column_stack([e_mat, e_mat * fem[:, None], imr_vec]), w, add_const=False
        )
        est_p, se_p = _lincom(b_p, v_p, np.concatenate([np.zeros(4), sca, [0.0]]))

        fig2_rows.append(
            {
                "period": f"{y0}-{y1}",
                "n_ft": len(ft_sub),
                "local": round(est_l, 4),
                "local_se": round(se_l, 4),
                "observed": round(est_o, 4),
                "observed_se": round(se_o, 4),
                "heckman_parametric": round(est_p, 4),
                "heckman_se": round(se_p, 4),
            }
        )

        # Store Heckman two-step & middle-window Local/Observed series (1976-80 and 2001-05 Local/Observed already in Table 5,
        # so emit Heckman for all 6 windows and Local/Observed for the 4 intermediate windows 1981-2000!)
        records.append(
            EstimateRecord(
                estimate_id=f"machado_2017_fig2_ft_{y0}_{y1}_heckman",
                study_id="machado_2017",
                study_citation="Machado (2017, JAE) 'Unobserved selection heterogeneity and the gender wage gap'",
                publication_status="peer_reviewed",
                estimand_family="log_wage_gap",
                effect_size=round(est_p, 6),
                std_error=round(se_p, 6),
                sample_size=len(ft_sub),
                country="United States",
                year_start=y0,
                year_end=y1,
                pay_concept="hourly_log_wage",
                female_minus_male_sign=True,
                controls_education=True,
                controls_hours=True,
                controls_selection=True,
                decomposition_reference="heckman_probit_imr",
                source_type="replicated_original",
                table_ref="Figure 2 (replications/machado_2017/harness/run_replication.py)",
                notes=f"Figure 2 parametric Heckman two-step selection-corrected FT gender log hourly wage gap (anychild6 Probit IMR, CPS ASEC {y0}-{y1}).",
                provenance={
                    "paper_id": "machado_2017",
                    "file_path": cps_path.resolve().as_posix(),
                    "source_type": "supplement_table",
                    "target_text": f"Replicated Figure 2 parametric Heckman series ({y0}-{y1}) from main.do on cps.csv",
                },
            )
        )
        if 1981 <= y0 <= 1996:
            for kind, ev, sv, sel_f in (
                ("local_iv", est_l, se_l, True),
                ("observed", est_o, se_o, False),
            ):
                records.append(
                    EstimateRecord(
                        estimate_id=f"machado_2017_fig2_ft_{y0}_{y1}_{kind}",
                        study_id="machado_2017",
                        study_citation="Machado (2017, JAE) 'Unobserved selection heterogeneity and the gender wage gap'",
                        publication_status="peer_reviewed",
                        estimand_family="log_wage_gap",
                        effect_size=round(ev, 6),
                        std_error=round(sv, 6),
                        sample_size=len(ft_sub),
                        country="United States",
                        year_start=y0,
                        year_end=y1,
                        pay_concept="hourly_log_wage",
                        female_minus_male_sign=True,
                        controls_education=True,
                        controls_hours=True,
                        controls_selection=sel_f,
                        decomposition_reference=f"fig2_{kind}",
                        source_type="replicated_original",
                        table_ref="Figure 2 (replications/machado_2017/harness/run_replication.py)",
                        notes=f"Figure 2 {'Machado local IV selection-corrected' if sel_f else 'observed'} FT gender log hourly wage gap (CPS ASEC {y0}-{y1}).",
                        provenance={
                            "paper_id": "machado_2017",
                            "file_path": cps_path.resolve().as_posix(),
                            "source_type": "supplement_table",
                            "target_text": f"Replicated Figure 2 {kind} series ({y0}-{y1}) from main.do on cps.csv",
                        },
                    )
                )
    results["figure2"] = fig2_rows

    # ------------------------------------------------------------------
    # 2. NLSY79 Table 2 (Selection Heterogeneity in AFQT, Occupation & Hours)
    # ------------------------------------------------------------------
    nlsy = pd.read_csv(nlsy_path, sep="\t")
    nlsy.columns = [c.lower() for c in nlsy.columns]
    nlsy79_base = nlsy.loc[(nlsy["year"] == 1979) & (nlsy["weight_panel_2012"] > 0)].copy()
    t2_rows: list[dict[str, Any]] = []
    for sub_col, sub_label in (
        ("count", "All NLSY79 respondents"),
        ("c_childunder6", "Ever had child under 6"),
        ("e11v3_ftfy", "Worked FTFY all years with child under 6 (always-employed)"),
    ):
        cond = np.ones(len(nlsy79_base), dtype=bool)
        is_fem = nlsy79_base["female"].to_numpy() == 1
        if sub_col != "count":
            cond[is_fem] = nlsy79_base.loc[is_fem, sub_col].to_numpy() == 1
        sub = nlsy79_base.loc[cond]
        row_d: dict[str, Any] = {"subgroup": sub_col, "description": sub_label, "n_obs": len(sub)}
        for v in ("iq_afqtrank", "managers", "hiprof", "cumul_numhours44", "pct_ftfy"):
            valid = sub.loc[sub[v].notna()]
            w = valid["weight_panel_2012"].to_numpy(dtype=float)
            # Stata `regress v female [aw=weight]` rescales aweights to mean 1 with OLS classical SE
            w_aw = w / np.mean(w)
            x_m = np.column_stack([np.ones(len(valid)), valid["female"].to_numpy(dtype=float)])
            y_v = valid[v].to_numpy(dtype=float)
            sw = np.sqrt(w_aw)[:, None]
            xw = x_m * sw
            xtwx_inv = np.linalg.pinv(xw.T @ xw)
            beta = xtwx_inv @ (xw.T @ (y_v * np.sqrt(w_aw)))
            resid = y_v - x_m @ beta
            s2 = float(np.sum(w_aw * (resid**2)) / max(len(valid) - 2, 1))
            se_b = float(np.sqrt(s2 * xtwx_inv[1, 1]))
            row_d[v] = {"diff_f_minus_m": round(float(beta[1]), 4), "se": round(se_b, 4)}
        t2_rows.append(row_d)
    results["table2_nlsy79"] = t2_rows

    # ------------------------------------------------------------------
    # 3. CPS June Fertility Supplement (Figure A5, anychild6 local FT wage gap)
    # ------------------------------------------------------------------
    june = pd.read_csv(june_path, sep="\t")
    june.columns = [c.lower() for c in june.columns]
    june_windows = [
        (1979, 1982),
        (1983, 1987),
        (1988, 1992),
        (1994, 2002),
    ]
    june_rows: list[dict[str, Any]] = []
    for y0, y1 in june_windows:
        win = june.loc[june["year"].between(y0, y1) & (june["ernwgt"] > 0)].copy()
        win_f = win.loc[win["female"] == 1]
        sca = np.array([_wmean(win_f[c], win_f["ernwgt"]) for c in edu_cols])
        ft_sub = win.loc[(win["ft"] == 1) & win["w_ft"].notna()]
        y = ft_sub["w_ft"].to_numpy(dtype=float)
        w = ft_sub["ernwgt"].to_numpy(dtype=float)
        fem = ft_sub["female"].to_numpy(dtype=float)
        iv6 = ft_sub["anychild6"].to_numpy(dtype=float)
        e_mat = ft_sub[edu_cols].to_numpy(dtype=float)

        b_l, v_l = _wls_hc1_or_stata_pw(
            y,
            np.column_stack([e_mat, e_mat * fem[:, None], e_mat * (fem * iv6)[:, None]]),
            w,
            add_const=False,
        )
        est_l, se_l = _lincom(b_l, v_l, np.concatenate([np.zeros(4), sca, sca]))
        june_rows.append(
            {
                "period": f"{y0}-{y1}",
                "n_ft": len(ft_sub),
                "local_gap": round(est_l, 4),
                "se": round(se_l, 4),
            }
        )

        records.append(
            EstimateRecord(
                estimate_id=f"machado_2017_figa5_june_ft_{y0}_{y1}_local",
                study_id="machado_2017",
                study_citation="Machado (2017, JAE) 'Unobserved selection heterogeneity and the gender wage gap'",
                publication_status="peer_reviewed",
                estimand_family="log_wage_gap",
                effect_size=round(est_l, 6),
                std_error=round(se_l, 6),
                sample_size=len(ft_sub),
                country="United States",
                year_start=y0,
                year_end=y1,
                pay_concept="hourly_log_wage",
                female_minus_male_sign=True,
                controls_education=True,
                controls_hours=True,
                controls_selection=True,
                decomposition_reference="june_cps_local_iv_anychild6",
                source_type="replicated_original",
                table_ref="Figure A5 (replications/machado_2017/harness/run_replication.py)",
                notes=f"CPS June Fertility Supplement ({y0}-{y1}) Machado local IV selection-corrected FT gender log hourly wage gap.",
                provenance={
                    "paper_id": "machado_2017",
                    "file_path": june_path.resolve().as_posix(),
                    "source_type": "supplement_table",
                    "target_text": f"Replicated Figure A5 ({y0}-{y1}, anychild6 IV) from appendix.do on june.csv",
                },
            )
        )
    results["figureA5_june_cps"] = june_rows

    # ------------------------------------------------------------------
    # 4. CPS Matched Two-Year Panel (Table A3, `mar_match.csv`)
    # ------------------------------------------------------------------
    mm = pd.read_csv(match_path, sep="\t")
    mm.columns = [c.lower() for c in mm.columns]
    x_prefixes = ("eduhslesst", "edu12t", "edu1315t", "educollegeplust", "femalet", "aftert", "fat")
    x_cols = [c for c in mm.columns if c.startswith(x_prefixes)]
    ta3_summary: dict[str, Any] = {}
    for part, hrs_flag in (("ft", True), ("employed", False)):
        sub = mm.loc[(mm[f"e1e1_{part}"] == 1) & mm[f"w_{part}"].notna() & (mm["wgt"] > 0)]
        y = sub[f"w_{part}"].to_numpy(dtype=float)
        w = sub["wgt"].to_numpy(dtype=float)
        x_mat = sub[x_cols].to_numpy(dtype=float)
        b_mm, v_mm = _wls_hc1_or_stata_pw(y, x_mat, w, add_const=False)
        col_idx = {c: i for i, c in enumerate(x_cols)}

        # 1979 stayers gap (`femalet1979`) and 2005 stayers gap (`femalet2004 + fat2004`)
        c_79 = np.zeros(len(x_cols))
        c_79[col_idx["femalet1979"]] = 1.0
        g79, se79 = _lincom(b_mm, v_mm, c_79)

        c_05 = np.zeros(len(x_cols))
        c_05[col_idx["femalet2004"]] = 1.0
        c_05[col_idx["fat2004"]] = 1.0
        g05, se05 = _lincom(b_mm, v_mm, c_05)

        ta3_summary[part] = {
            "n_obs": len(sub),
            "gap_1979": round(g79, 4),
            "se_1979": round(se79, 4),
            "gap_2005": round(g05, 4),
            "se_2005": round(se05, 4),
        }
        for yr, gv, sv in ((1979, g79, se79), (2005, g05, se05)):
            records.append(
                EstimateRecord(
                    estimate_id=f"machado_2017_ta3_matched_{part}_{yr}",
                    study_id="machado_2017",
                    study_citation="Machado (2017, JAE) 'Unobserved selection heterogeneity and the gender wage gap'",
                    publication_status="peer_reviewed",
                    estimand_family="log_wage_gap",
                    effect_size=round(gv, 6),
                    std_error=round(sv, 6),
                    sample_size=len(sub),
                    country="United States",
                    year_start=yr,
                    year_end=yr,
                    pay_concept="hourly_log_wage",
                    female_minus_male_sign=True,
                    controls_education=True,
                    controls_hours=hrs_flag,
                    controls_selection=True,
                    decomposition_reference="matched_cps_2yr_stayers",
                    source_type="replicated_original",
                    table_ref="Table A3 (replications/machado_2017/harness/run_replication.py)",
                    notes=f"Table A3 longitudinally matched March CPS 2-year panel stayers ({part}, {yr}) gender log wage gap.",
                    provenance={
                        "paper_id": "machado_2017",
                        "file_path": match_path.resolve().as_posix(),
                        "source_type": "supplement_table",
                        "target_text": f"Replicated Table A3 ({part}, {yr}) from appendix.do on mar_match.csv",
                    },
                )
            )
    results["tableA3_matched_cps"] = ta3_summary

    out_path = study_dir / "harness" / "replication_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        f"[Machado 2017] Replicated {len(records)} gender wage gap estimates "
        f"(Table 5 FT 2001-05 Local={results['table5'][3]['local_gap']:.3f} SE={results['table5'][3]['local_se']:.3f})."
    )
    return records, results


if __name__ == "__main__":
    run_machado_2017_replication()
