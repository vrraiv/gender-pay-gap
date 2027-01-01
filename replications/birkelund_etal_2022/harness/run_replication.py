"""Replication harness for Birkelund et al. (2022), European Sociological Review.

'Gender Discrimination in Hiring: Evidence from a Cross-National Harmonized Field Experiment'
(GEMM v3.5 cross-national correspondence microdata, DANS doi:10.17026/dans-zrz-m9cm).

Note on archive coverage:
The public DANS Horizon 2020 deposit (`GEMM_v3_5.csv`, 19,181 rows) contains the five European
GEMM countries (Germany, Netherlands, Norway, Spain, United Kingdom), with standardized young
adult single/childless applicant templates (Technical Report v1.2, pp. 35, 38). The sixth country
analysed in Birkelund et al. (2022) (United States, N=2,140, Yemane 2021) is archived at the
study level in `replications/park_oh_2025/upstream/extracted/studylevel.xlsx` (sid=24).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

ROOT = Path("C:/projects/gender-pay-gap")
CSV_PATH = ROOT / "replications/birkelund_etal_2022/upstream/extracted/GEMM_v3_5.csv"
OUT_JSON = ROOT / "replications/birkelund_etal_2022/harness/results.json"

FEMALE_DOM_OCCS = {"Receptionist", "Payroll Clerk", "Hairdresser", "Store Assistant"}
MIXED_OCCS = {"Sales Representative", "Cook"}
MALE_DOM_OCCS = {"Software Developer", "Electrician", "Plumber", "Carpenter"}


def log_callback_ratio(df: pd.DataFrame, outcome_col: str) -> dict:
    sub = df.dropna(subset=[outcome_col, "female"])
    f_sub = sub[sub["female"] == 1]
    m_sub = sub[sub["female"] == 0]
    nf, nm = len(f_sub), len(m_sub)
    cf, cm = float(f_sub[outcome_col].sum()), float(m_sub[outcome_col].sum())
    # Apply 0.5 continuity correction only if a cell is zero
    if cf == 0 or cm == 0 or cf == nf or cm == nm:
        cf_c, nf_c = cf + 0.5, nf + 1.0
        cm_c, nm_c = cm + 0.5, nm + 1.0
    else:
        cf_c, nf_c = cf, float(nf)
        cm_c, nm_c = cm, float(nm)
    pf_rate = cf_c / nf_c
    pm_rate = cm_c / nm_c
    log_rr = math.log(pf_rate / pm_rate)
    se_rr = math.sqrt((1.0 / cf_c) - (1.0 / nf_c) + (1.0 / cm_c) - (1.0 / nm_c))

    # Log odds ratio as secondary diagnostic
    log_or = math.log((cf_c / (nf_c - cf_c)) / (cm_c / (nm_c - cm_c)))
    se_or = math.sqrt(1.0 / cf_c + 1.0 / (nf_c - cf_c) + 1.0 / cm_c + 1.0 / (nm_c - cm_c))
    return {
        "n_obs": int(nf + nm),
        "n_female": int(nf),
        "n_male": int(nm),
        "callbacks_female": int(round(cf)),
        "callbacks_male": int(round(cm)),
        "rate_female": float(cf / nf) if nf > 0 else None,
        "rate_male": float(cm / nm) if nm > 0 else None,
        "diff_fm": float((cf / nf) - (cm / nm)) if (nf > 0 and nm > 0) else None,
        "log_rr_fm": float(log_rr),
        "se_rr": float(se_rr),
        "rr_fm": float(math.exp(log_rr)),
        "log_or_fm": float(log_or),
        "se_or": float(se_or),
    }


def feols_extract(formula: str, df: pd.DataFrame, term: str = "female") -> dict:
    fit = pf.feols(formula, data=df, vcov="hetero")
    tidy = fit.tidy()
    row = tidy.loc[term]
    return {
        "formula": formula,
        "term": term,
        "n_obs": int(fit._N),
        "est_fm": float(row["Estimate"]),
        "se": float(row["Std. Error"]),
        "tval": float(row["t value"]),
        "pval": float(row["Pr(>|t|)"]),
    }


def main() -> None:
    raw = pd.read_csv(CSV_PATH, low_memory=False)
    df = raw.dropna(subset=["gender", "country", "occupation"]).copy()
    df["female"] = (df["gender"] == "Female").astype(int)
    df["cb_broad"] = np.where(
        df["anyinterest"] == "Employer interested",
        1.0,
        np.where(df["anyinterest"] == "Employer not interested", 0.0, np.nan),
    )
    df["cb_inv"] = np.where(
        df["invitation"] == "Invitation",
        1.0,
        np.where(df["invitation"] == "No invitation", 0.0, np.nan),
    )
    df["is_native"] = (df["native"] == "Native").astype(int)
    df["is_muslim"] = (df["religion"] == "Muslim").astype(int)

    def classify_occ(occ: str) -> str:
        if occ in FEMALE_DOM_OCCS:
            return "female_dominated"
        if occ in MIXED_OCCS:
            return "mixed_balanced"
        if occ in MALE_DOM_OCCS:
            return "male_dominated"
        return "other"

    df["occ_gender_type"] = df["occupation"].map(classify_occ)

    # Primary experimental design sample (exclude pilot==Yes and Spanish non-design headscarf extra obs)
    design = df[
        (df["pilot"] == "No")
        & (df["extrahsrel"] == "Cases follow GEMM design")
        & df["cb_broad"].notna()
    ].copy()
    native_design = design[design["is_native"] == 1].copy()
    minority_design = design[design["is_native"] == 0].copy()

    ratios: dict[str, dict] = {}
    regs: dict[str, dict] = {}

    # 1. Pooled 5-country callback ratios & LPM regressions
    ratios["pooled_all_broad"] = log_callback_ratio(design, "cb_broad")
    ratios["pooled_all_invitation"] = log_callback_ratio(design.dropna(subset=["cb_inv"]), "cb_inv")
    ratios["pooled_native_broad"] = log_callback_ratio(native_design, "cb_broad")
    ratios["pooled_native_invitation"] = log_callback_ratio(native_design, "cb_inv")
    ratios["pooled_minority_broad"] = log_callback_ratio(minority_design, "cb_broad")

    # Full non-missing sample (including pilot/extrahsrel) sensitivity check
    full_valid = df[df["cb_broad"].notna()].copy()
    ratios["pooled_unfiltered_broad"] = log_callback_ratio(full_valid, "cb_broad")

    regs["pooled_all_unadj_lpm"] = feols_extract("cb_broad ~ female", design)
    regs["pooled_all_fe_ctrl_lpm"] = feols_extract(
        "cb_broad ~ female + C(grade) + C(treat_perf) + C(treat_warmth) | country + occupation",
        design,
    )
    regs["pooled_native_fe_ctrl_lpm"] = feols_extract(
        "cb_broad ~ female + C(grade) + C(treat_perf) + C(treat_warmth) | country + occupation",
        native_design,
    )
    regs["pooled_invitation_fe_ctrl_lpm"] = feols_extract(
        "cb_inv ~ female + C(grade) + C(treat_perf) + C(treat_warmth) | country + occupation",
        design.dropna(subset=["cb_inv"]),
    )

    # Intersectional interactions (female x native, female x Muslim)
    design["female_x_minority"] = design["female"] * (1 - design["is_native"])
    design["female_x_muslim"] = design["female"] * design["is_muslim"]
    regs["interaction_female_x_minority"] = feols_extract(
        "cb_broad ~ female + is_native + female_x_minority + C(grade) + C(treat_perf) + C(treat_warmth) | country + occupation",
        design,
        term="female_x_minority",
    )
    regs["interaction_female_x_muslim"] = feols_extract(
        "cb_broad ~ female + is_muslim + female_x_muslim + C(grade) + C(treat_perf) + C(treat_warmth) | country + occupation",
        design,
        term="female_x_muslim",
    )

    # 2. Country-by-country callback ratios & FE LPMs (Germany, Netherlands, Norway, Spain, UK)
    countries = ["Germany", "Netherlands", "Norway", "Spain", "United Kingdom"]
    for c in countries:
        slug = c.lower().replace(" ", "_")
        sub_c = design[design["country"] == c]
        sub_c_nat = native_design[native_design["country"] == c]
        ratios[f"country_{slug}_all_broad"] = log_callback_ratio(sub_c, "cb_broad")
        ratios[f"country_{slug}_all_invitation"] = log_callback_ratio(sub_c, "cb_inv")
        ratios[f"country_{slug}_native_broad"] = log_callback_ratio(sub_c_nat, "cb_broad")
        regs[f"country_{slug}_all_fe_lpm"] = feols_extract(
            "cb_broad ~ female + C(grade) + C(treat_perf) + C(treat_warmth) | occupation",
            sub_c,
        )
        regs[f"country_{slug}_native_fe_lpm"] = feols_extract(
            "cb_broad ~ female + C(grade) + C(treat_perf) + C(treat_warmth) | occupation",
            sub_c_nat,
        )

    # 3. By occupational gender-typing (female-dominated, mixed, male-dominated)
    for otype in ["female_dominated", "mixed_balanced", "male_dominated"]:
        sub_o = design[design["occ_gender_type"] == otype]
        sub_o_nat = native_design[native_design["occ_gender_type"] == otype]
        ratios[f"occtype_{otype}_all_broad"] = log_callback_ratio(sub_o, "cb_broad")
        ratios[f"occtype_{otype}_native_broad"] = log_callback_ratio(sub_o_nat, "cb_broad")
        regs[f"occtype_{otype}_all_fe_lpm"] = feols_extract(
            "cb_broad ~ female + C(grade) + C(treat_perf) + C(treat_warmth) | country + occupation",
            sub_o,
        )

    # 4. Individual occupation callback ratios across all 10 occupations
    for occ in sorted(design["occupation"].unique()):
        oslug = occ.lower().replace(" ", "_")
        ratios[f"occ_{oslug}_broad"] = log_callback_ratio(
            design[design["occupation"] == occ], "cb_broad"
        )

    out = {
        "meta": {
            "study_id": "birkelund_etal_2022",
            "raw_rows": int(len(raw)),
            "non_empty_rows": int(len(df)),
            "design_sample_rows": int(len(design)),
            "native_design_rows": int(len(native_design)),
            "countries_in_gemm_csv": countries,
            "parenthood_note": (
                "GEMM_v3_5.csv (EU Horizon 2020 DANS deposit) includes 5 European countries "
                "(DE, NL, NO, ES, UK) with standardized young single/childless CVs (aged 21-25). "
                "Neither the U.S. arm (archived separately in Yemane 2021 / Park & Oh 2025 sid=24) "
                "nor a parental-status treatment column is present in GEMM_v3_5.csv."
            ),
        },
        "ratios": ratios,
        "regressions": regs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"Birkelund et al. (2022) GEMM replication complete: N={len(design)} design apps (native N={len(native_design)})"
    )
    p_all = ratios["pooled_all_broad"]
    print(
        f"  Pooled 5-country broad callback: F={p_all['rate_female']:.4f} vs M={p_all['rate_male']:.4f}, "
        f"log-RR(F/M)={p_all['log_rr_fm']:+.4f} (SE {p_all['se_rr']:.4f}), FE LPM={regs['pooled_all_fe_ctrl_lpm']['est_fm']:+.4f} (SE {regs['pooled_all_fe_ctrl_lpm']['se']:.4f})"
    )
    for c in countries:
        slug = c.lower().replace(" ", "_")
        rc = ratios[f"country_{slug}_all_broad"]
        lc = regs[f"country_{slug}_all_fe_lpm"]
        rn = ratios[f"country_{slug}_native_broad"]
        print(
            f"  {c:15s}: log-RR={rc['log_rr_fm']:+.4f} (SE {rc['se_rr']:.4f}, N={rc['n_obs']}), "
            f"FE LPM={lc['est_fm']:+.4f} (SE {lc['se']:.4f}) | Native log-RR={rn['log_rr_fm']:+.4f} (SE {rn['se_rr']:.4f}, N={rn['n_obs']})"
        )
    for otype in ["female_dominated", "mixed_balanced", "male_dominated"]:
        ro = ratios[f"occtype_{otype}_all_broad"]
        lo = regs[f"occtype_{otype}_all_fe_lpm"]
        print(
            f"  {otype:16s}: log-RR={ro['log_rr_fm']:+.4f} (SE {ro['se_rr']:.4f}, N={ro['n_obs']}), "
            f"FE LPM={lo['est_fm']:+.4f} (SE {lo['se']:.4f})"
        )


if __name__ == "__main__":
    main()
