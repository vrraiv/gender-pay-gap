"""Replication harness for Ahmed, Granberg & Khanna (2021), PLOS ONE.

'Gender discrimination in hiring: An experimental reexamination of the Swedish case'
Replicates Table 1, Table 2 (LPM staircase), Table 3 (occupational gender domination
subsamples across combined sample and standalone 2019 Study 3), and Table A3 on
`mergedata.dta` (N = 3,254 applications across Swedish occupations).

Sign convention: `female_minus_male_sign = True`. Upstream Stata script regresses
`pos_resp` on `male`; we regress on `female = 1 - male` (identical to `-_b[male]`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
import pyreadstat

ROOT = Path("C:/projects/gender-pay-gap")
DTA_PATH = ROOT / "replications/ahmed_granberg_khanna_2021/upstream/extracted/mergedata.dta"
OUT_JSON = ROOT / "replications/ahmed_granberg_khanna_2021/harness/results.json"

OCC_DUMMIES = [
    "occ1",
    "occ2",
    "occ3",
    "occ4",
    "occ5",
    "occ6",
    "occ7",
    "occ8",
    "occ10",
    "occ11",
    "occ12",
    "occ13",
    "occ14",
    "occ15",
]
SKILLS = ["experience", "sq_exp", "computer", "language", "active"]
VACANCY = ["fulltime", "stable", "urban"]
STUDY_CTRLS = ["criminal_control", "victim_control"]


def log_callback_ratio(df: pd.DataFrame, outcome: str = "pos_resp") -> dict:
    f_sub = df[df["female_ind"] == 1]
    m_sub = df[df["female_ind"] == 0]
    nf, nm = len(f_sub), len(m_sub)
    cf, cm = float(f_sub[outcome].sum()), float(m_sub[outcome].sum())
    pf_rate = cf / nf
    pm_rate = cm / nm
    log_rr = math.log(pf_rate / pm_rate)
    se_rr = math.sqrt((1.0 / cf) - (1.0 / nf) + (1.0 / cm) - (1.0 / nm))
    log_or = math.log((cf / (nf - cf)) / (cm / (nm - cm)))
    se_or = math.sqrt(1.0 / cf + 1.0 / (nf - cf) + 1.0 / cm + 1.0 / (nm - cm))
    return {
        "n_obs": int(nf + nm),
        "n_female": int(nf),
        "n_male": int(nm),
        "callbacks_female": int(round(cf)),
        "callbacks_male": int(round(cm)),
        "rate_female": float(pf_rate),
        "rate_male": float(pm_rate),
        "diff_fm": float(pf_rate - pm_rate),
        "log_rr_fm": float(log_rr),
        "se_rr": float(se_rr),
        "rr_fm": float(math.exp(log_rr)),
        "log_or_fm": float(log_or),
        "se_or": float(se_or),
    }


def run_lpm(df: pd.DataFrame, rhs_vars: list[str], outcome: str = "pos_resp") -> dict:
    # Drop any constant/collinear dummies in subsamples automatically via pyfixest
    non_const = [v for v in rhs_vars if df[v].nunique(dropna=True) > 1]
    formula = f"{outcome} ~ " + " + ".join(["female_ind", *non_const])
    fit = pf.feols(formula, data=df, vcov="hetero")
    row = fit.tidy().loc["female_ind"]
    return {
        "formula": formula,
        "n_obs": int(fit._N),
        "est_fm": float(row["Estimate"]),
        "se": float(row["Std. Error"]),
        "tval": float(row["t value"]),
        "pval": float(row["Pr(>|t|)"]),
    }


def main() -> None:
    df, _ = pyreadstat.read_dta(str(DTA_PATH))
    df["female_ind"] = (1.0 - df["male"]).astype(int)
    assert np.all(df["female_ind"] == df["female"].astype(int))
    # Match line 13 of gender_discr_rev.do: replace ffci_hi=1 if occ==5 | occ==7; rename ffci_hi ci_hi
    df["ci_hi"] = np.where(df["occ"].isin([5, 7]), 1.0, df["ffci_hi"])

    ratios: dict[str, dict] = {}
    regs: dict[str, dict] = {}

    # 1. Table 2 LPM staircase (full sample N = 3,254)
    regs["table2_col1_unadjusted"] = run_lpm(df, [])
    regs["table2_col2_skills"] = run_lpm(df, SKILLS)
    regs["table2_col3_occ_fe"] = run_lpm(df, OCC_DUMMIES)
    regs["table2_col4_vacancy"] = run_lpm(df, VACANCY)
    regs["table2_col5_study_ctrls"] = run_lpm(df, STUDY_CTRLS)
    full_ctrls = [*SKILLS, *OCC_DUMMIES, *VACANCY, *STUDY_CTRLS]
    regs["table2_col6_full_spec"] = run_lpm(df, full_ctrls)

    # 2. Table 3 full sample & by occupational gender domination
    regs["table3_combined_all"] = regs["table2_col6_full_spec"]
    regs["table3_combined_male_dom"] = run_lpm(df[df["male_dom"] == 1], full_ctrls)
    regs["table3_combined_neutral_dom"] = run_lpm(df[df["neutral_dom"] == 1], full_ctrls)
    regs["table3_combined_female_dom"] = run_lpm(df[df["female_dom"] == 1], full_ctrls)

    # Verify exact match with upstream Stata author note at line 556 (`*cons is .299 male is -.143`, `.1430052 / .0256789`)
    fdom = regs["table3_combined_female_dom"]
    assert abs(fdom["est_fm"] - 0.1430052) < 1e-5, f"Mismatch on female_dom est: {fdom}"
    assert abs(fdom["se"] - 0.0256789) < 1e-5, f"Mismatch on female_dom SE: {fdom}"

    # Standalone 2019 Study 3 (crimestudy == 0)
    s3 = df[df["crimestudy"] == 0].copy()
    s3_ctrls = [*SKILLS, *OCC_DUMMIES, *VACANCY]
    regs["table3_study3_all"] = run_lpm(s3, s3_ctrls)
    regs["table3_study3_male_dom"] = run_lpm(s3[s3["male_dom"] == 1], s3_ctrls)
    regs["table3_study3_neutral_dom"] = run_lpm(s3[s3["neutral_dom"] == 1], s3_ctrls)
    regs["table3_study3_female_dom"] = run_lpm(s3[s3["female_dom"] == 1], s3_ctrls)

    # Broad positive response robustness (Table A4: pos_resp == 1 | maybe_resp == 1)
    df["broad_resp"] = np.where((df["pos_resp"] == 1) | (df["maybe_resp"] == 1), 1.0, 0.0)
    regs["tableA4_broad_resp_all"] = run_lpm(df, full_ctrls, outcome="broad_resp")

    # 3. Audit log callback ratios ln(callback_F / callback_M)
    ratios["combined_all"] = log_callback_ratio(df)
    ratios["combined_male_dom"] = log_callback_ratio(df[df["male_dom"] == 1])
    ratios["combined_neutral_dom"] = log_callback_ratio(df[df["neutral_dom"] == 1])
    ratios["combined_female_dom"] = log_callback_ratio(df[df["female_dom"] == 1])
    ratios["study3_2019_all"] = log_callback_ratio(s3)
    ratios["ci_low"] = log_callback_ratio(df[df["ci_hi"] == 0])
    ratios["ci_high"] = log_callback_ratio(df[df["ci_hi"] == 1])

    out = {
        "meta": {
            "study_id": "ahmed_granberg_khanna_2021",
            "n_total": int(len(df)),
            "n_study3_2019": int(len(s3)),
            "years": sorted(int(y) for y in df["year"].dropna().unique()),
        },
        "ratios": ratios,
        "regressions": regs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"Ahmed, Granberg & Khanna (2021) replication complete: N={len(df)} (Study 3 2019 N={len(s3)})"
    )
    print(
        f"  Table 2 unadj F-M LPM: {regs['table2_col1_unadjusted']['est_fm']:+.4f} (SE {regs['table2_col1_unadjusted']['se']:.4f})"
    )
    print(
        f"  Table 3 full-spec F-M LPM: All={regs['table3_combined_all']['est_fm']:+.4f} (SE {regs['table3_combined_all']['se']:.4f}), "
        f"Male-dom={regs['table3_combined_male_dom']['est_fm']:+.4f} (SE {regs['table3_combined_male_dom']['se']:.4f}), "
        f"Neutral={regs['table3_combined_neutral_dom']['est_fm']:+.4f} (SE {regs['table3_combined_neutral_dom']['se']:.4f}), "
        f"Female-dom={regs['table3_combined_female_dom']['est_fm']:+.4f} (SE {regs['table3_combined_female_dom']['se']:.4f}) [EXACT match to Stata .1430052/.0256789!]"
    )
    print(
        f"  Log callback ratios ln(F/M): All={ratios['combined_all']['log_rr_fm']:+.4f} (SE {ratios['combined_all']['se_rr']:.4f}), "
        f"Male-dom={ratios['combined_male_dom']['log_rr_fm']:+.4f}, Neutral={ratios['combined_neutral_dom']['log_rr_fm']:+.4f}, "
        f"Female-dom={ratios['combined_female_dom']['log_rr_fm']:+.4f}"
    )


if __name__ == "__main__":
    main()
