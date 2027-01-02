# SPDX-License-Identifier: MIT
"""Stata-free Python replication of Mas & Pallais (2017, AER), doi:10.1257/aer.20161500
(openICPSR E113162), 'Valuing Alternative Work Arrangements'.

Translates `VAWA_replication/1_main_tables.do` and `mle_programs.do` into pure Python
(`pyreadstat`, `scipy.optimize`, `pyfixest`, `numpy`), replicating:
  1. Inattention-corrected maximum-likelihood logit estimates of gender differences in
     willingness-to-pay (`wtp_flexibility_pct` and `workplace_amenity_wtp_usd_hr`) for flexible
     schedules, flexible hours, working from home, combined flexibility, and avoiding employer
     schedule discretion in the call-center recruitment experiment (`experimentdata.dta`, Table 10)
     with 500 stratified bootstrap replications;
  2. Gender and motherhood (`haskidsunder4`) WTP differentials in the national Understanding
     America Study surveys (`survey_wave1.dta` and `survey_wave2.dta`, Table 11);
  3. Observational compensating-differential and gender wage regressions on the 2001/2004 CPS
     Work Schedules Supplement (`cps_wss.dta`, Table 1) across all four causal conditioning tiers
     (`Tier 1` raw -> `Tier 2` education + age/race -> `Tier 3` hours + flexible/WFH/irregular
     schedule arrangements -> `Tier 4` detailed 4-digit occupation + 3-digit industry), plus
     Table 3 employment and full-time gender gaps on `cps_march2016.dta`.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pyfixest as pf
import pyreadstat
from scipy.optimize import minimize
from scipy.special import expit

from gpg.paths import REPLICATIONS_DIR
from gpg.schema import EstimateRecord
from gpg.storage import study_workspace

STUDY_ID = "mas_pallais_2017_aer"
CITATION = "Mas & Pallais (2017, AER) 'Valuing Alternative Work Arrangements'"
BASELINE_EXP_WAGE_USD = 16.0


def _prov(spec_label: str, data_file: str) -> dict[str, Any]:
    return {
        "paper_id": STUDY_ID,
        "file_path": f"C:/projects/gender-pay-gap/replications/{STUDY_ID}/manifest.json",
        "source_type": "supplement_table",
        "target_text": (
            f"Replicated from VAWA_replication/1_main_tables.do on {data_file} via "
            f"replications/{STUDY_ID}/harness/run_replication.py ({spec_label})"
        ),
    }


def me_correction_rate(df_sub: pd.DataFrame) -> float:
    """Exact translation of `me_correction` in `VAWA_replication/mle_programs.do`."""
    g = (
        df_sub.groupby("wagegap", as_index=False)["chose_position1"]
        .mean()
        .rename(columns={"chose_position1": "mm1"})
    )
    le_m2 = g[g["wagegap"] <= -2.0]
    if len(le_m2) > 1 and float(le_m2["mm1"].std(ddof=1)) > 0.0:
        X = np.column_stack([np.ones(len(le_m2)), le_m2["wagegap"].to_numpy(dtype=float)])
        b = np.linalg.lstsq(X, le_m2["mm1"].to_numpy(dtype=float), rcond=None)[0]
        p_m5 = float(b[0] + b[1] * (-5.0)) if b[1] <= 0.0 else float(le_m2["mm1"].mean())
        err = 1.0 - p_m5
    else:
        lt0 = g[g["wagegap"] < 0.0]
        if len(lt0) == 0:
            return 0.0

        def nll(b: np.ndarray) -> float:
            p = np.clip(expit(b[0] + b[1] * lt0["wagegap"].to_numpy(dtype=float)), 1e-12, 1.0 - 1e-12)
            y = lt0["mm1"].to_numpy(dtype=float)
            return -float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

        res = minimize(nll, np.array([0.0, -1.0]), method="BFGS")
        b = res.x
        if res.success and b[1] <= 0.0:
            p_m5 = float(expit(b[0] + b[1] * (-5.0)))
        else:
            p_m5 = float(le_m2["mm1"].mean()) if len(le_m2) > 0 else 1.0
        err = 1.0 - p_m5
    return max(0.0, min(0.49, float(err)))


def fit_error_logit(
    y: np.ndarray | pd.Series,
    X: np.ndarray,
    err_vec: np.ndarray | float,
    weights: np.ndarray | pd.Series | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Exact translation of `mylogit_mle2` in `mle_programs.do` with Huber-White `vce(robust)`."""
    yv = np.asarray(y, dtype=float)
    Xm = np.asarray(X, dtype=float)
    n, k = Xm.shape
    ev = np.full(n, float(err_vec)) if np.ndim(err_vec) == 0 else np.asarray(err_vec, dtype=float)
    wv = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)

    def nll_and_grad(b: np.ndarray) -> tuple[float, np.ndarray]:
        xb = np.clip(Xm @ b, -30.0, 30.0)
        p = expit(xb)
        q1 = np.clip(p * (1.0 - ev) + (1.0 - p) * ev, 1e-14, 1.0 - 1e-14)
        q0 = 1.0 - q1
        ll_i = yv * np.log(q1) + (1.0 - yv) * np.log(q0)
        dq = p * (1.0 - p) * (1.0 - 2.0 * ev)
        sf = dq * (yv / q1 - (1.0 - yv) / q0)
        grad = -(Xm.T @ (wv * sf))
        return -float(np.sum(wv * ll_i)), grad

    if k == 2:
        best_res = None
        for b0_init, b1_init in [(0.0, -0.2), (2.5, -0.08), (1.0, -0.05), (0.5, -0.5)]:
            cand = minimize(
                nll_and_grad,
                np.array([b0_init, b1_init], dtype=float),
                jac=True,
                method="BFGS",
                options={"gtol": 1e-10, "maxiter": 300},
            )
            if best_res is None or (
                (cand.x[1] < -1e-5 and best_res.x[1] >= -1e-5)
                or ((cand.x[1] < -1e-5) == (best_res.x[1] < -1e-5) and cand.fun < best_res.fun)
            ):
                best_res = cand
        res = best_res
    else:
        init = np.zeros(k, dtype=float)
        init[0] = 0.5
        init[1] = -0.1
        if k == 4:
            g1_mask = Xm[:, 2] > 0.5
            g0_mask = ~g1_mask
            if np.sum(g0_mask) >= 10 and np.sum(g1_mask) >= 10:
                b_g0, _, _ = fit_error_logit(yv[g0_mask], Xm[g0_mask, :2], ev[g0_mask], wv[g0_mask])
                b_g1, _, _ = fit_error_logit(yv[g1_mask], Xm[g1_mask, :2], ev[g1_mask], wv[g1_mask])
                init = np.array([b_g0[0], b_g0[1], b_g1[0] - b_g0[0], b_g1[1] - b_g0[1]], dtype=float)
        res = minimize(nll_and_grad, init, jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 300})
    b = res.x

    xb = np.clip(Xm @ b, -30.0, 30.0)
    p = expit(xb)
    q1 = np.clip(p * (1.0 - ev) + (1.0 - p) * ev, 1e-14, 1.0 - 1e-14)
    q0 = 1.0 - q1
    dq = p * (1.0 - p) * (1.0 - 2.0 * ev)
    sf = dq * (yv / q1 - (1.0 - yv) / q0)
    scores = (wv * sf)[:, None] * Xm

    eps = 1e-6
    H = np.zeros((k, k), dtype=float)
    for j in range(k):
        ej = np.zeros(k, dtype=float)
        ej[j] = eps
        _, gp = nll_and_grad(b + ej)
        _, gm = nll_and_grad(b - ej)
        H[:, j] = (gp - gm) / (2.0 * eps)

    try:
        H_inv = np.linalg.inv(H)
        scale = n / max(n - 1, 1)
        V = scale * (H_inv @ (scores.T @ scores) @ H_inv)
        ok = bool(res.success or np.linalg.norm(res.jac) < 1e-4)
    except np.linalg.LinAlgError:
        V = np.full((k, k), np.nan)
        ok = False
    return b, V, ok


def _wtp_interaction_delta(b: np.ndarray, V: np.ndarray, scale_div: float = 1.0) -> dict[str, float]:
    """Compute WTP_0 = -b0/b1, WTP_1 = -(b0+b2)/(b1+b3), and Diff = WTP_1 - WTP_0 with delta SEs."""
    b0, b1, b2, b3 = b[0], b[1], b[2], b[3]
    s1 = b0 + b2
    d1 = b1 + b3
    wtp0 = (-b0 / b1) / scale_div
    wtp1 = (-s1 / d1) / scale_div
    diff = wtp1 - wtp0

    g0 = np.array([-1.0 / b1, b0 / (b1**2), 0.0, 0.0]) / scale_div
    g1 = np.array([-1.0 / d1, s1 / (d1**2), -1.0 / d1, s1 / (d1**2)]) / scale_div
    gd = g1 - g0

    se0 = float(np.sqrt(max(g0 @ V @ g0, 0.0)))
    se1 = float(np.sqrt(max(g1 @ V @ g1, 0.0)))
    sed = float(np.sqrt(max(gd @ V @ gd, 0.0)))
    return {
        "wtp_group0": float(wtp0),
        "se_group0": se0,
        "wtp_group1": float(wtp1),
        "se_group1": se1,
        "diff_1_minus_0": float(diff),
        "se_diff": sed,
    }


def run_mas_pallais_replication() -> tuple[list[EstimateRecord], dict[str, Any]]:
    harness_dir = REPLICATIONS_DIR / STUDY_ID / "harness"
    results_path = harness_dir / "results.json"
    estimates_path = harness_dir / "estimates.json"

    with study_workspace(STUDY_ID, evict_extracted=True, evict_archive_under_mb=500) as extracted_dir:
        vdir = extracted_dir / "VAWA_replication"
        exp_df, _ = pyreadstat.read_dta(str(vdir / "experimentdata.dta"))
        sw1, _ = pyreadstat.read_dta(str(vdir / "survey_wave1.dta"))
        sw2, _ = pyreadstat.read_dta(str(vdir / "survey_wave2.dta"))
        wss, _ = pyreadstat.read_dta(str(vdir / "cps_wss.dta"))
        m16, _ = pyreadstat.read_dta(str(vdir / "cps_march2016.dta"))

    raw: dict[str, Any] = {"experiment_table10": {}, "uas_wtp": {}, "cps_wss": {}, "cps_march2016": {}}

    # --- PART A1: Call-Center Experiment Gender WTP Differentials (Table 10) ---
    treat_meta = {
        1: ("flex_sched", "Flexible Schedule vs Fixed M-F 9-5", "Table 10, Col (1)"),
        4: ("flex_hours", "Flexible Number of Hours vs Fixed M-F 9-5", "Table 10, Col (2)"),
        3: ("wfh", "Work from Home vs Fixed M-F 9-5", "Table 10, Col (3)"),
        5: ("combined_flex", "Combined Flexible Schedule + WFH vs Fixed M-F 9-5", "Table 10, Col (4)"),
        2: ("avoid_discretion", "Fixed M-F 9-5 vs Employer Schedule Discretion", "Table 10, Col (5)"),
    }
    rng = np.random.default_rng(91857785)
    for t_num, (slug, label, tref) in treat_meta.items():
        sub = exp_df[
            (exp_df["treatment_number"] == t_num)
            & exp_df["female"].notna()
            & exp_df["chose_position1"].notna()
            & exp_df["wagegap"].notna()
        ].copy()
        f0 = sub[sub["female"] == 0].reset_index(drop=True)
        f1 = sub[sub["female"] == 1].reset_index(drop=True)
        e0 = me_correction_rate(f0)
        e1 = me_correction_rate(f1)
        e_vec = np.where(sub["female"] == 1, e1, e0)
        X = np.column_stack(
            [np.ones(len(sub)), sub["wagegap"], sub["female"], sub["wagegap"] * sub["female"]]
        )
        b, V, _ = fit_error_logit(sub["chose_position1"], X, e_vec)
        pt = _wtp_interaction_delta(b, V, scale_div=1.0)

        # Stratified 500-rep bootstrap matching 1_main_tables.do lines 486-548
        bs_m, bs_w, bs_d = [], [], []
        attempts = 0
        while len(bs_d) < 500 and attempts < 700:
            attempts += 1
            b0_df = f0.iloc[rng.integers(0, len(f0), len(f0))]
            b1_df = f1.iloc[rng.integers(0, len(f1), len(f1))]
            be0 = me_correction_rate(b0_df)
            be1 = me_correction_rate(b1_df)
            bdf = pd.concat([b0_df, b1_df], ignore_index=True)
            be_vec = np.where(bdf["female"] == 1, be1, be0)
            bX = np.column_stack(
                [np.ones(len(bdf)), bdf["wagegap"], bdf["female"], bdf["wagegap"] * bdf["female"]]
            )
            bb, _, ok = fit_error_logit(bdf["chose_position1"], bX, be_vec)
            if ok and abs(bb[1]) > 1e-4 and abs(bb[1] + bb[3]) > 1e-4:
                wm = float(-bb[0] / bb[1])
                ww = float(-(bb[0] + bb[2]) / (bb[1] + bb[3]))
                if abs(wm) < 50.0 and abs(ww) < 50.0:
                    bs_m.append(wm)
                    bs_w.append(ww)
                    bs_d.append(ww - wm)

        se_bs_d = float(np.std(bs_d, ddof=1))
        raw["experiment_table10"][slug] = {
            "treatment_number": t_num,
            "label": label,
            "table_ref": tref,
            "n": int(len(sub)),
            "error_male": round(e0, 4),
            "error_female": round(e1, 4),
            "wtp_male_usd": round(pt["wtp_group0"], 4),
            "wtp_female_usd": round(pt["wtp_group1"], 4),
            "diff_female_minus_male_usd": round(pt["diff_1_minus_0"], 6),
            "se_diff_bootstrap_usd": round(se_bs_d, 6),
            "diff_female_minus_male_pct": round(pt["diff_1_minus_0"] / BASELINE_EXP_WAGE_USD, 6),
            "se_diff_bootstrap_pct": round(se_bs_d / BASELINE_EXP_WAGE_USD, 6),
        }

    # --- PART A2: National UAS Survey Gender & Motherhood WTP Differentials (Table 11) ---
    inatt1 = sw1[sw1["inattention"].notna() & sw1["rel_weight"].notna()]
    err_sw1 = float(np.average(inatt1["inattention"], weights=inatt1["rel_weight"]))
    inatt2 = sw2[sw2["inattention"].notna() & sw2["rel_weight"].notna()]
    err_sw2 = float(np.average(inatt2["inattention"], weights=inatt2["rel_weight"]))

    uas_specs = [
        ("irreg", sw1, "chose_fixed", "wagegap_irreg", "wgt_irreg", err_sw1, "survey_wave1.dta"),
        ("flex", sw1, "chose_flex", "wagegap_flex", "wgt_flex", err_sw1, "survey_wave1.dta"),
        ("wfh", sw2, "chose_wfh", "wagegap_wfh", "wgt_wfh", err_sw2, "survey_wave2.dta"),
    ]
    for slug, sdf, ycol, wgcol, wcol, err_rate, fname in uas_specs:
        # 1. Overall Female minus Male WTP fraction (scale_div=100 converts percentage points to fraction)
        s_g = sdf[sdf[ycol].notna() & sdf[wgcol].notna() & sdf["female"].notna() & sdf[wcol].notna()].copy()
        Xg = np.column_stack(
            [np.ones(len(s_g)), s_g[wgcol], s_g["female"], s_g[wgcol] * s_g["female"]]
        )
        bg, Vg, _ = fit_error_logit(s_g[ycol], Xg, err_rate, weights=s_g[wcol])
        res_g = _wtp_interaction_delta(bg, Vg, scale_div=100.0)
        res_g["n"] = int(len(s_g))
        res_g["data_file"] = fname
        raw["uas_wtp"][f"{slug}_female_minus_male"] = res_g

        # 2. Mothers of children under 4 vs women without young children (1_main_tables.do lines 581-590)
        s_f = s_g[(s_g["female"] == 1) & s_g["haskidsunder4"].notna()].copy()
        Xf = np.column_stack(
            [np.ones(len(s_f)), s_f[wgcol], s_f["haskidsunder4"], s_f[wgcol] * s_f["haskidsunder4"]]
        )
        bf, Vf, _ = fit_error_logit(s_f[ycol], Xf, err_rate, weights=s_f[wcol])
        res_f = _wtp_interaction_delta(bf, Vf, scale_div=100.0)
        res_f["n"] = int(len(s_f))
        res_f["data_file"] = fname
        raw["uas_wtp"][f"{slug}_mothers_u4_minus_other_women"] = res_f

        # 3. Mothers of children under 4 vs all other workers (female_haskids in 1_main_tables.do lines 600-604)
        s_fk = s_g[s_g["haskidsunder4"].notna()].copy()
        fk = s_fk["female"] * s_fk["haskidsunder4"]
        Xfk = np.column_stack([np.ones(len(s_fk)), s_fk[wgcol], fk, s_fk[wgcol] * fk])
        bfk, Vfk, _ = fit_error_logit(s_fk[ycol], Xfk, err_rate, weights=s_fk[wcol])
        res_fk = _wtp_interaction_delta(bfk, Vfk, scale_div=100.0)
        res_fk["n"] = int(len(s_fk))
        res_fk["data_file"] = fname
        raw["uas_wtp"][f"{slug}_mothers_u4_minus_all_others"] = res_fk

    # --- PART B1: CPS Work Schedules Supplement (2001 & 2004, cps_wss.dta) ---
    w = wss.copy()
    w["female"] = (w["sex"] == 2).astype(float)
    w["emp_pt"] = w["wkstat"].isin([12, 21, 22, 41]).astype(float)
    w["selfemp"] = w["classwkr"].isin([13, 14]).astype(float)
    w["foreignborn"] = (w["nativity"] == 5).astype(float)
    w["race_hisp"] = np.where(w["hispan"] < 900, (w["hispan"] > 0).astype(float), np.nan)
    w["race_black"] = (w["race"] == 200).astype(float)
    w["race_white"] = (w["race"] == 100).astype(float)
    w["race_natamer"] = (w["race"] == 300).astype(float)
    w["race_asian"] = w["race"].isin([650, 651]).astype(float)
    w["race_pacisl"] = (w["race"] == 652).astype(float)
    w["race_multirace"] = (w["race"] > 700).astype(float)
    for mcode, mname in [
        (1, "mar_spouse"),
        (2, "mar_nospouse"),
        (3, "mar_separated"),
        (4, "mar_divorced"),
        (5, "mar_widowed"),
        (6, "mar_nevermar"),
    ]:
        w[mname] = (w["marst"] == mcode).astype(float)
    w["ed_lessthanhs"] = (w["educ"] <= 71).astype(float)
    w["ed_highschool"] = (w["educ"] == 73).astype(float)
    w["ed_somecollege"] = (w["educ"] == 81).astype(float)
    w["ed_assocdeg"] = w["educ"].isin([91, 92]).astype(float)
    w["ed_bachdeg"] = (w["educ"] == 111).astype(float)
    w["ed_advanceddeg"] = (w["educ"] > 111).astype(float)
    w["inornearmetro"] = np.where(w["metro"] != 0, w["metro"].isin([2, 3]).astype(float), np.nan)
    w.loc[w["uhrswork1"] > 990, "uhrswork1"] = np.nan
    w.loc[w["earnweek"] > 2884, "earnweek"] = np.nan
    w.loc[w["earnweek"] <= 0, "earnweek"] = np.nan
    w.loc[w["uhrswork1"] <= 0, "uhrswork1"] = np.nan
    w["lnearn"] = np.log(w["earnweek"])
    w["lnhrwage"] = np.log(w["earnweek"] / w["uhrswork1"])
    w["age_sq"] = w["age"].astype(float) ** 2

    w["flexhrs"] = np.where(w["wsflexhrs"] < 3, (w["wsflexhrs"] == 2).astype(float), np.nan)
    w["workhome_dum"] = np.where(w["wswkhm"] < 3, (w["wswkhm"] == 2).astype(float), np.nan)
    w["workhome_paid"] = np.where(
        (w["wswkhm"] < 3) & ((w["wswkhmpaid"] < 3) | ((w["wswkhmpaid"] == 99) & (w["wswkhm"] == 1))),
        (w["wswkhmpaid"] == 2).astype(float),
        np.nan,
    )
    insched = (w["wssttime"] < 9995) & (~w["wsothshft"].isin([96, 97, 98]))
    w["irreg_const"] = np.where(insched, w["wsothshft"].isin([1, 2, 4]).astype(float), np.nan)
    w["irreg_inconst"] = np.where(insched, w["wsothshft"].isin([3, 5, 6]).astype(float), np.nan)
    w["irreg"] = np.where(
        w["irreg_const"].notna() & w["irreg_inconst"].notna(),
        ((w["irreg_const"] == 1) | (w["irreg_inconst"] == 1)).astype(float),
        np.nan,
    )

    race_cols = ["race_hisp", "race_black", "race_natamer", "race_asian", "race_pacisl", "race_multirace"]
    ed_cols = ["ed_highschool", "ed_somecollege", "ed_assocdeg", "ed_bachdeg", "ed_advanceddeg"]
    mar_cols = ["mar_spouse", "mar_nospouse", "mar_separated", "mar_divorced", "mar_widowed"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # 1. Exact Table 1 specification (1_main_tables.do lines 117-136) for flexhrs & irreg
        tab1_base_cols = [
            "uhrswork1",
            "emp_pt",
            *race_cols,
            "female",
            *ed_cols,
            *mar_cols,
            "age",
            "selfemp",
            "foreignborn",
            "inornearmetro",
        ]
        raw["cps_wss"]["table1_compensating_differentials"] = {}
        for xvar in ["flexhrs", "workhome_dum", "workhome_paid", "irreg", "irreg_const", "irreg_inconst"]:
            sub_t1 = w.dropna(subset=["lnearn", "earnwt", xvar, *tab1_base_cols, "region", "year", "ind1990"]).copy()
            sub_t1 = sub_t1[sub_t1["earnwt"] > 0]
            m_no_ind = pf.feols(
                f"lnearn ~ {xvar} + {' + '.join(tab1_base_cols)} | region + year",
                data=sub_t1,
                weights="earnwt",
                vcov="hetero",
            )
            m_ind = pf.feols(
                f"lnearn ~ {xvar} + {' + '.join(tab1_base_cols)} | region + year + ind1990",
                data=sub_t1,
                weights="earnwt",
                vcov="hetero",
            )
            raw["cps_wss"]["table1_compensating_differentials"][xvar] = {
                "no_ind_est": float(m_no_ind.coef()[xvar]),
                "no_ind_se": float(m_no_ind.se()[xvar]),
                "no_ind_female_coef": float(m_no_ind.coef()["female"]),
                "no_ind_female_se": float(m_no_ind.se()["female"]),
                "with_ind_est": float(m_ind.coef()[xvar]),
                "with_ind_se": float(m_ind.se()[xvar]),
                "with_ind_female_coef": float(m_ind.coef()["female"]),
                "with_ind_female_se": float(m_ind.se()["female"]),
                "n": int(m_ind._N),
            }

        # 2. Exact Nested 4-Tier Causal Conditioning Ladder on identical CPS WSS complete-case sample
        sched_cols = ["flexhrs", "workhome_dum", "workhome_paid", "irreg_const", "irreg_inconst"]
        ladder_req = [
            "lnearn",
            "lnhrwage",
            "earnwt",
            "female",
            "year",
            "region",
            "inornearmetro",
            "age",
            "age_sq",
            "foreignborn",
            *race_cols,
            *ed_cols,
            "uhrswork1",
            "emp_pt",
            *sched_cols,
            *mar_cols,
            "selfemp",
            "occ2010",
            "ind1990",
        ]
        s_lad = w.dropna(subset=ladder_req).copy()
        s_lad = s_lad[s_lad["earnwt"] > 0]

        t2_rhs = " + ".join(["female", "age", "age_sq", "foreignborn", "inornearmetro", *race_cols, *ed_cols])
        t3_hrs_rhs = t2_rhs + " + uhrswork1 + emp_pt"
        t3_sched_rhs = t3_hrs_rhs + " + " + " + ".join(sched_cols)
        t4_rhs = t3_sched_rhs + " + selfemp + " + " + ".join(mar_cols)

        for yvar, label_key in [("lnhrwage", "hourly_ladder"), ("lnearn", "weekly_ladder")]:
            m1 = pf.feols(f"{yvar} ~ female | year", data=s_lad, weights="earnwt", vcov="hetero")
            m2 = pf.feols(f"{yvar} ~ {t2_rhs} | year + region", data=s_lad, weights="earnwt", vcov="hetero")
            m3a = pf.feols(f"{yvar} ~ {t3_hrs_rhs} | year + region", data=s_lad, weights="earnwt", vcov="hetero")
            m3b = pf.feols(f"{yvar} ~ {t3_sched_rhs} | year + region", data=s_lad, weights="earnwt", vcov="hetero")
            m4 = pf.feols(
                f"{yvar} ~ {t4_rhs} | year + region + occ2010 + ind1990",
                data=s_lad,
                weights="earnwt",
                vcov="hetero",
            )
            raw["cps_wss"][label_key] = {
                "tier1_raw": {"est": float(m1.coef()["female"]), "se": float(m1.se()["female"]), "n": int(m1._N)},
                "tier2_human_capital": {"est": float(m2.coef()["female"]), "se": float(m2.se()["female"]), "n": int(m2._N)},
                "tier3a_hours_only": {"est": float(m3a.coef()["female"]), "se": float(m3a.se()["female"]), "n": int(m3a._N)},
                "tier3b_hours_plus_schedules": {"est": float(m3b.coef()["female"]), "se": float(m3b.se()["female"]), "n": int(m3b._N)},
                "tier4_occ_ind": {"est": float(m4.coef()["female"]), "se": float(m4.se()["female"]), "n": int(m4._N)},
            }

        # --- PART B2: CPS March 2016 Basic Monthly (cps_march2016.dta, Table 3) ---
        # Note: peernhry is CPS hourly-paid status (1=hourly, 2=nonhourly, -1=NIU), not a wage rate.
        c16 = m16[(m16["prwksch"] > 0) & (m16["ptdtrace"] > 0) & (m16["prtage"] >= 18) & (m16["prtage"] < 65) & (m16["pwcmpwgt"] > 0)].copy()
        c16["female"] = (c16["pesex"] == 2).astype(float)
        c16["emp_emp"] = c16["prwksch"].isin([1, 2]).astype(float)
        c16["emp_ft_cond"] = np.where(c16["emp_emp"] == 1, (c16["prftlf"] == 1).astype(float), np.nan)
        c16["age_sq"] = c16["prtage"].astype(float) ** 2
        c16["race_hisp"] = (c16["pehspnon"] == 1).astype(float)
        c16["race_black"] = ((c16["ptdtrace"] == 2) & (c16["pehspnon"] != 1)).astype(float)
        c16["ed_hs"] = (c16["peeduca"] == 39).astype(float)
        c16["ed_sc"] = (c16["peeduca"] == 40).astype(float)
        c16["ed_col"] = c16["peeduca"].isin([41, 42, 43]).astype(float)
        c16["ed_grad"] = (c16["peeduca"] >= 44).astype(float)

        c16_emp = c16[c16["emp_emp"] == 1].dropna(subset=["emp_ft_cond", "peio1ocd"]).copy()
        m16_ft_t1 = pf.feols("emp_ft_cond ~ female", data=c16_emp, weights="pwcmpwgt", vcov="hetero")
        m16_ft_t2 = pf.feols(
            "emp_ft_cond ~ female + prtage + age_sq + race_hisp + race_black + ed_hs + ed_sc + ed_col + ed_grad",
            data=c16_emp,
            weights="pwcmpwgt",
            vcov="hetero",
        )
        m16_ft_t4 = pf.feols(
            "emp_ft_cond ~ female + prtage + age_sq + race_hisp + race_black + ed_hs + ed_sc + ed_col + ed_grad | peio1ocd",
            data=c16_emp,
            weights="pwcmpwgt",
            vcov="hetero",
        )
        raw["cps_march2016"] = {
            "note": "cps_march2016.dta contains no dollar wage variable (peernhry is binary 1=hourly/2=nonhourly status); replicated full-time employment conditional on working across Tiers 1, 2, and 4 (4-digit peio1ocd).",
            "ft_cond_emp_tier1": {"est": float(m16_ft_t1.coef()["female"]), "se": float(m16_ft_t1.se()["female"]), "n": int(m16_ft_t1._N)},
            "ft_cond_emp_tier2": {"est": float(m16_ft_t2.coef()["female"]), "se": float(m16_ft_t2.se()["female"]), "n": int(m16_ft_t2._N)},
            "ft_cond_emp_tier4": {"est": float(m16_ft_t4.coef()["female"]), "se": float(m16_ft_t4.se()["female"]), "n": int(m16_ft_t4._N)},
        }

    results_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    records: list[EstimateRecord] = []

    # 1. Call-center experiment WTP differentials (both $/hr original and wtp_flexibility_pct fraction of $16/hr)
    for slug, blk in raw["experiment_table10"].items():
        records.append(
            EstimateRecord(
                estimate_id=f"mp2017_rep_exp_wtp_{slug}_pct",
                study_id=STUDY_ID,
                study_citation=CITATION,
                publication_status="peer_reviewed",
                estimand_family="wtp_flexibility_pct",
                effect_size=blk["diff_female_minus_male_pct"],
                std_error=blk["se_diff_bootstrap_pct"],
                sample_size=blk["n"],
                country="United States",
                year_start=2015,
                year_end=2016,
                pay_concept="wage_fraction_wtp_to_avoid_irregular_schedule"
                if slug == "avoid_discretion"
                else "hourly_wage_proportional_change",
                female_minus_male_sign=True,
                controls_occupation=True,
                source_type="replicated_original",
                table_ref=f"{blk['table_ref']} ({blk['label']}, Expressed as Fraction of $16/hr Baseline Offer)",
                notes=(
                    f"Inattention-corrected MLE logit Female - Male WTP = ${blk['diff_female_minus_male_usd']:.2f}/hr "
                    f"(500-rep bootstrap SE = ${blk['se_diff_bootstrap_usd']:.2f}/hr; female=${blk['wtp_female_usd']:.2f}, "
                    f"male=${blk['wtp_male_usd']:.2f}) divided by $16/hr baseline offer."
                ),
                provenance=_prov(f"mp2017_rep_exp_wtp_{slug}_pct", "experimentdata.dta"),
            )
        )

    # 2. UAS National Survey Gender & Motherhood WTP Differentials (wtp_flexibility_pct)
    uas_labels = {
        "irreg": ("Avoiding Employer Schedule Discretion", "Table 11, Panel A"),
        "flex": ("Flexible Schedule", "Table 11, Panel B"),
        "wfh": ("Working from Home", "Table 11, Panel C"),
    }
    for slug, (amen_lbl, tab_lbl) in uas_labels.items():
        g_blk = raw["uas_wtp"][f"{slug}_female_minus_male"]
        records.append(
            EstimateRecord(
                estimate_id=f"mp2017_harm_uas_wtp_{slug}_female_minus_male",
                study_id=STUDY_ID,
                study_citation=CITATION,
                publication_status="peer_reviewed",
                estimand_family="wtp_flexibility_pct",
                effect_size=round(g_blk["diff_1_minus_0"], 6),
                std_error=round(g_blk["se_diff"], 6),
                sample_size=g_blk["n"],
                country="United States",
                year_start=2015,
                year_end=2016,
                pay_concept="wage_fraction_wtp_to_avoid_irregular_schedule"
                if slug == "irreg"
                else "hourly_wage_proportional_change",
                female_minus_male_sign=True,
                source_type="replicated_harmonized",
                table_ref=f"UAS Survey ({g_blk['data_file']}): Female Minus Male WTP Fraction for {amen_lbl}",
                notes=(
                    f"Inattention-corrected weighted MLE logit on UAS national survey: female WTP = "
                    f"{g_blk['wtp_group1']:.3f} vs male WTP = {g_blk['wtp_group0']:.3f} of baseline wage."
                ),
                provenance=_prov(f"mp2017_harm_uas_wtp_{slug}_female_minus_male", g_blk["data_file"]),
            )
        )

        fk_blk = raw["uas_wtp"][f"{slug}_mothers_u4_minus_all_others"]
        records.append(
            EstimateRecord(
                estimate_id=f"mp2017_rep_uas_wtp_{slug}_mothers_u4_diff",
                study_id=STUDY_ID,
                study_citation=CITATION,
                publication_status="peer_reviewed",
                estimand_family="wtp_flexibility_pct",
                effect_size=round(fk_blk["diff_1_minus_0"], 6),
                std_error=round(fk_blk["se_diff"], 6),
                sample_size=fk_blk["n"],
                country="United States",
                year_start=2015,
                year_end=2016,
                pay_concept="wage_fraction_wtp_to_avoid_irregular_schedule"
                if slug == "irreg"
                else "hourly_wage_proportional_change",
                female_minus_male_sign=True,
                controls_children_marital=True,
                source_type="replicated_original",
                table_ref=f"{tab_lbl} (1_main_tables.do female_haskids): Mothers of Children <4 Minus All Other Workers WTP for {amen_lbl}",
                notes=(
                    f"Exact 1_main_tables.do Table 11 MLE contrast (`female * haskidsunder4`): mothers of children <4 "
                    f"WTP = {fk_blk['wtp_group1']:.3f} (SE={fk_blk['se_group1']:.3f}) vs all other workers = {fk_blk['wtp_group0']:.3f}."
                ),
                provenance=_prov(f"mp2017_rep_uas_wtp_{slug}_mothers_u4_diff", fk_blk["data_file"]),
            )
        )

    # 3. Authors' Table 1 CPS WSS regression gender coefficient (with industry FE)
    t1_irreg = raw["cps_wss"]["table1_compensating_differentials"]["irreg"]
    records.append(
        EstimateRecord(
            estimate_id="mp2017_rep_tab1_cps_wss_weekly_gap_with_ind",
            study_id=STUDY_ID,
            study_citation=CITATION,
            publication_status="peer_reviewed",
            estimand_family="log_wage_gap",
            effect_size=round(t1_irreg["with_ind_female_coef"], 6),
            std_error=round(t1_irreg["with_ind_female_se"], 6),
            sample_size=t1_irreg["n"],
            country="United States",
            year_start=2001,
            year_end=2004,
            pay_concept="weekly_log_earnings",
            female_minus_male_sign=True,
            controls_education=True,
            controls_potential_exp=True,
            controls_hours=True,
            controls_industry=True,
            controls_children_marital=True,
            source_type="replicated_original",
            table_ref="Table 1 (1_main_tables.do CPS WSS 2001/2004 Log Weekly Earnings Regression with Irregular Schedule + Industry FE)",
            notes=(
                f"Female coefficient inside Mas & Pallais Table 1 CPS WSS weekly earnings regression "
                f"(irregular schedule slope = {t1_irreg['with_ind_est']:.4f}, SE = {t1_irreg['with_ind_se']:.4f})."
            ),
            provenance=_prov("mp2017_rep_tab1_cps_wss_weekly_gap_with_ind", "cps_wss.dta"),
        )
    )

    # 4. CPS WSS 4-Tier Causal Conditioning Ladders (Hourly Log Wage & Weekly Log Earnings)
    for ladder_key, pay_c, prefix in [
        ("hourly_ladder", "hourly_log_wage", "hrly"),
        ("weekly_ladder", "weekly_log_earnings", "wkly"),
    ]:
        lad = raw["cps_wss"][ladder_key]
        tier_defs = [
            ("tier1_raw", "Tier 1 Raw (Year FE Only)", False, False, False, False, False, False),
            ("tier2_human_capital", "Tier 2 Pre-Market Human Capital (Education + Age^2 + Race + Nativity + Region/Metro)", True, True, False, False, False, False),
            ("tier3a_hours_only", "Tier 3a Adding Weekly Hours + Part-Time Status (Before Schedule Amenities)", True, True, True, False, False, False),
            ("tier3b_hours_plus_schedules", "Tier 3b Adding Flexible Hours, WFH, and Irregular Schedule Arrangements", True, True, True, False, False, False),
            ("tier4_occ_ind", "Tier 4 Adding Detailed 4-Digit Occupation (occ2010), 3-Digit Industry (ind1990), and Marital Status", True, True, True, True, True, True),
        ]
        for tkey, tdesc, c_ed, c_pe, c_hr, c_oc, c_in, c_cm in tier_defs:
            b_info = lad[tkey]
            records.append(
                EstimateRecord(
                    estimate_id=f"mp2017_harm_cps_wss_{prefix}_{tkey}",
                    study_id=STUDY_ID,
                    study_citation=CITATION,
                    publication_status="peer_reviewed",
                    estimand_family="log_wage_gap",
                    effect_size=round(b_info["est"], 6),
                    std_error=round(b_info["se"], 6),
                    sample_size=b_info["n"],
                    country="United States",
                    year_start=2001,
                    year_end=2004,
                    pay_concept=pay_c,
                    female_minus_male_sign=True,
                    controls_education=c_ed,
                    controls_potential_exp=c_pe,
                    controls_hours=c_hr,
                    controls_occupation=c_oc,
                    controls_industry=c_in,
                    controls_children_marital=c_cm,
                    source_type="replicated_harmonized",
                    table_ref=f"CPS Work Schedules Supplement (2001 & 2004, cps_wss.dta): {tdesc}",
                    notes=f"Nested causal-tier {pay_c} regression on identical complete-case CPS WSS sample (N={b_info['n']:,}).",
                    provenance=_prov(f"mp2017_harm_cps_wss_{prefix}_{tkey}", "cps_wss.dta"),
                )
            )

    # 5. CPS March 2016 Full-Time Conditional on Employment Ladder (Tiers 1, 2, 4)
    for tkey, tdesc, c_ed, c_pe, c_oc in [
        ("ft_cond_emp_tier1", "Tier 1 Raw Gender Gap in Full-Time Status Conditional on Employment", False, False, False),
        ("ft_cond_emp_tier2", "Tier 2 Education/Age/Race-Adjusted Gender Gap in Full-Time Status", True, True, False),
        ("ft_cond_emp_tier4", "Tier 4 Detailed 4-Digit Occupation (peio1ocd) Gender Gap in Full-Time Status", True, True, True),
    ]:
        b_info = raw["cps_march2016"][tkey]
        records.append(
            EstimateRecord(
                estimate_id=f"mp2017_harm_cps_march2016_{tkey}",
                study_id=STUDY_ID,
                study_citation=CITATION,
                publication_status="peer_reviewed",
                estimand_family="employment_gap",
                effect_size=round(b_info["est"], 6),
                std_error=round(b_info["se"], 6),
                sample_size=b_info["n"],
                country="United States",
                year_start=2016,
                year_end=2016,
                pay_concept="employment_probability",
                female_minus_male_sign=True,
                controls_education=c_ed,
                controls_potential_exp=c_pe,
                controls_occupation=c_oc,
                source_type="replicated_harmonized",
                table_ref=f"CPS March 2016 Basic Monthly (cps_march2016.dta, Table 3 Sample): {tdesc}",
                notes=(
                    "Full-time status (prftlf==1) conditional on working (ages 18-64); cps_march2016.dta "
                    "omits dollar wage variables (peernhry is binary hourly-paid indicator)."
                ),
                provenance=_prov(f"mp2017_harm_cps_march2016_{tkey}", "cps_march2016.dta"),
            )
        )

    estimates_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in records], indent=2),
        encoding="utf-8",
    )
    print(f"[Mas & Pallais 2017] Validated and wrote {len(records)} EstimateRecord rows to {estimates_path}")
    return records, raw


if __name__ == "__main__":
    run_mas_pallais_replication()
