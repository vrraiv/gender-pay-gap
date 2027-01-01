"""Replication harness for Gallen & Wasserman (2026), Review of Economic Studies.

'Informed Choices: Gender Gaps in Career Advice'
Replicates:
1. Main Career-Advice Field Experiment (Table 3 / `experiment-analyze.do`, N = 9,803 messages
   sent to professionals across Data Science, Finance, Law, and Management Consulting):
   - Panels A-D: Professional response rates by student gender (`student_female`, clustered by `student_id`)
     and log response ratios ln(response_F / response_M) across Broad, Work/Life Balance,
     Competitive Culture, and Factual questions.
   - Panels E-F: Unsolicited mentions of Work/Life Balance (`wl`) and Workplace Culture (`culture`)
     in responses to the Broad career-advice question across specifications (1)-(4) and by
     industry and professional gender.
2. Professional Mechanism Experiment (Table 4 / `prof-survey-final.do`, N = 2,572):
   - Baseline Emily vs. Ethan difference in minutes allocated to work/life balance (`time_wl`),
     beliefs (`e_time_wl`), and paternalism wedge (`time_wl - e_time_wl`), plus treatments
     explicitly fixing Preferences (`priors`), No Children plans (`nokids`), and Social motive.
3. UCLA Undergrad Information Intervention (`outcomes-survey-round2.do`):
   - Gender-specific effects of revealing mentorship gender disparities on student intentions.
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
PKG_DIR = (
    ROOT
    / "replications/gallen_wasserman_2026_restud/upstream/extracted/informed_choices_replication_package"
)
REFINED = PKG_DIR / "refined"
OUT_JSON = ROOT / "replications/gallen_wasserman_2026_restud/harness/results.json"


def log_ratio_stats(df: pd.DataFrame, outcome: str, group_col: str = "student_female") -> dict:
    sub = df[[outcome, group_col]].copy()
    sub[outcome] = pd.to_numeric(sub[outcome], errors="coerce").astype(float)
    sub[group_col] = pd.to_numeric(sub[group_col], errors="coerce").astype(float)
    sub = sub.dropna(subset=[outcome, group_col])
    f_sub = sub[sub[group_col] == 1]
    m_sub = sub[sub[group_col] == 0]
    nf, nm = len(f_sub), len(m_sub)
    cf, cm = float(f_sub[outcome].sum()), float(m_sub[outcome].sum())
    if cf == 0 or cm == 0:
        cf_c, nf_c = cf + 0.5, nf + 1.0
        cm_c, nm_c = cm + 0.5, nm + 1.0
    else:
        cf_c, nf_c = cf, float(nf)
        cm_c, nm_c = cm, float(nm)
    pf_r, pm_r = cf_c / nf_c, cm_c / nm_c
    log_rr = math.log(pf_r / pm_r)
    se_rr = math.sqrt((1.0 / cf_c) - (1.0 / nf_c) + (1.0 / cm_c) - (1.0 / nm_c))
    return {
        "n_obs": int(nf + nm),
        "n_female": int(nf),
        "n_male": int(nm),
        "rate_female": float(cf / nf),
        "rate_male": float(cm / nm),
        "diff_fm": float((cf / nf) - (cm / nm)),
        "log_rr_fm": float(log_rr),
        "se_rr": float(se_rr),
    }


def run_feols(
    df: pd.DataFrame, outcome: str, rhs: list[str], cluster_col: str | None = "student_id"
) -> dict:
    # Keep only variables with >1 unique non-null value in the estimation sample
    cols_needed = [outcome, *[c.replace("C(", "").replace(")", "") for c in rhs]]
    if cluster_col:
        cols_needed.append(cluster_col)
    cols_needed = list(dict.fromkeys(cols_needed))
    sub = df[cols_needed].copy()
    sub[outcome] = pd.to_numeric(sub[outcome], errors="coerce").astype(float)

    active_rhs = []
    for term in rhs:
        raw_col = term.replace("C(", "").replace(")", "")
        if not term.startswith("C("):
            sub[raw_col] = pd.to_numeric(sub[raw_col], errors="coerce").astype(float)
        if sub[raw_col].nunique(dropna=True) > 1:
            active_rhs.append(term)
    sub = sub.dropna().copy()
    formula = f"{outcome} ~ " + " + ".join(active_rhs)
    vcov = {"CRV1": cluster_col} if cluster_col else "hetero"
    fit = pf.feols(formula, data=sub, vcov=vcov)
    main_term = active_rhs[0]
    row = fit.tidy().loc[main_term]
    male_mean = (
        float(sub.loc[sub[main_term] == 0, outcome].mean())
        if set(sub[main_term].unique()) <= {0, 1}
        else None
    )
    return {
        "n_obs": int(fit._N),
        "est": float(row["Estimate"]),
        "se": float(row["Std. Error"]),
        "tval": float(row["t value"]),
        "pval": float(row["Pr(>|t|)"]),
        "control_mean": male_mean,
    }


def replicate_main_experiment() -> dict:
    df, _ = pyreadstat.read_dta(str(REFINED / "messages-classified-redacted.dta"))

    # Exact sample restrictions & variable definitions from experiment-analyze.do lines 24-76 & 899-904
    df = df[df["student_dropped"] != 1].copy()
    # Convert Stata %td date_sent_formatted (decoded by pyreadstat as datetime.date) back to numeric Stata days
    df["date_sent_formatted"] = (
        pd.to_datetime(df["date_sent_formatted"]) - pd.Timestamp("1960-01-01")
    ).dt.days.astype(float)
    df["student_female"] = pd.to_numeric(df["student_female"], errors="coerce").astype(float)
    df.loc[(df["message_received"] == 1) & (df["days_respond"] > 21), "message_received"] = 0.0

    df["race_white"] = (df["student_race"] == "White/Caucasian").astype(int)
    df["race_asian"] = (df["student_race"] == "Asian/Pacific Islander").astype(int)
    df["race_other"] = ((df["race_white"] != 1) & (df["race_asian"] != 1)).astype(int)

    df["industry_num"] = np.select(
        [
            df["industry_cat1"] == 1,
            df["industry_cat2"] == 1,
            df["industry_cat3"] == 1,
            df["industry_cat4"] == 1,
        ],
        [1, 2, 3, 4],
        default=np.nan,
    )
    df["linkedin_profile_issue"] = (
        (df["modified_twoweeks"] == 1) | (df["profile_pic_issue"] == 1)
    ).astype(int)

    pref_map = {
        "Consulting": "management consulting",
        "Law": "law",
        "Data Science": "data science",
        "Finance": "finance",
    }
    df["student_pref_ind"] = df["student_pref_ind"].replace(pref_map)
    df["same_bckground_industry"] = (df["industry"] == df["student_pref_ind"]).astype(int)

    # Lines 899-904: treat post-21 days as non-response and fill non-substantive messages with 0
    for col in ["wl", "culture"]:
        df.loc[(df["days_respond"] > 21) & df["days_respond"].notna(), col] = np.nan
        df.loc[(df["substance_master"] == 0) & df[col].isna(), col] = 0.0

    day_cols = sorted(c for c in df.columns if c.startswith("day_sent_cat"))
    time_cols = sorted(c for c in df.columns if c.startswith("time_sent_cat"))

    # Within each single question type, i.industry_num##i.question_num reduces to C(industry_num)
    controls_basic = ["C(industry_num)", *day_cols, *time_cols, "date_sent_formatted"]
    controls_student = [
        "linkedin_connections",
        "linkedin_info",
        "econ",
        "stem",
        "linkedin_gradyear",
        "linkedin_profile_issue",
    ]
    controls_race = ["race_asian", "race_other"]
    controls_more = [
        "race_asian",
        "race_other",
        "student_gpa",
        "student_online_presence",
        "C(student_firstgen)",
    ]
    controls_prof = [
        "prof_female",
        "undergrad_1980l",
        "undergrad_1990",
        "undergrad_2000",
        "undergrad_2010",
        "same_bckground_industry",
        "connections_low",
        "connections_med",
        "connections_high",
        "alum",
        "selectivity_very",
        "selectivity_high",
        "selectivity_med",
        "selectivity_low",
        "any_grad",
        "ivy",
    ]
    controls_prof_missing = [
        *controls_prof,
        "alum_missing",
        "any_grad_missing",
        "ivy_missing",
    ]

    non_amb = df[df["ambiguous"] == 0].copy()
    res: dict[str, dict] = {}

    # Table 3 Panels A-D: Response rates across the 4 question arms
    q_map = {
        "broad": "broad",
        "narrow wl balance": "specific_wl",
        "narrow cutthroat": "specific_culture",
        "factual": "factual_law",
    }
    for q_val, q_slug in q_map.items():
        sub_q = non_amb[non_amb["question"] == q_val]
        res[f"resp_{q_slug}_log_ratio"] = log_ratio_stats(sub_q, "message_received")
        res[f"table3_resp_{q_slug}_col1_profile"] = run_feols(
            sub_q, "message_received", ["student_female", *controls_basic, *controls_student]
        )
        res[f"table3_resp_{q_slug}_col2_race"] = run_feols(
            sub_q,
            "message_received",
            ["student_female", *controls_basic, *controls_student, *controls_race],
        )
        res[f"table3_resp_{q_slug}_col3_more"] = run_feols(
            sub_q,
            "message_received",
            ["student_female", *controls_basic, *controls_student, *controls_more],
        )
        res[f"table3_resp_{q_slug}_col4_prof"] = run_feols(
            sub_q,
            "message_received",
            ["student_female", *controls_basic, *controls_student, *controls_race, *controls_prof],
        )

    # Pooled response rate across all non-ambiguous messages
    res["resp_all_questions_log_ratio"] = log_ratio_stats(non_amb, "message_received")

    # Table 3 Panels E-F: Unsolicited mentions of Work/Life Balance (`wl`) & Culture (`culture`) in Broad responses
    broad_resp = non_amb[(non_amb["question"] == "broad") & (non_amb["days_respond"] <= 21)].copy()
    for out_col, label in [("wl", "wl_mention"), ("culture", "culture_mention")]:
        res[f"broad_{label}_log_ratio"] = log_ratio_stats(broad_resp, out_col)
        res[f"table3_{label}_unadjusted"] = run_feols(broad_resp, out_col, ["student_female"])
        res[f"table3_{label}_col1_profile"] = run_feols(
            broad_resp, out_col, ["student_female", *controls_basic, *controls_student]
        )
        res[f"table3_{label}_col2_race"] = run_feols(
            broad_resp,
            out_col,
            ["student_female", *controls_basic, *controls_student, *controls_race],
        )
        res[f"table3_{label}_col3_more"] = run_feols(
            broad_resp,
            out_col,
            ["student_female", *controls_basic, *controls_student, *controls_more],
        )
        res[f"table3_{label}_col4_prof"] = run_feols(
            broad_resp,
            out_col,
            [
                "student_female",
                *controls_basic,
                *controls_student,
                *controls_race,
                *controls_prof_missing,
            ],
        )

    # Heterogeneity in Work/Life Balance mentions by industry & professional gender (Table A.16 / Figure 2)
    ind_names = {1: "data_science", 2: "finance", 3: "law", 4: "mgmt_consulting"}
    for ind_code, ind_slug in ind_names.items():
        sub_ind = broad_resp[broad_resp["industry_num"] == ind_code]
        res[f"het_wl_mention_{ind_slug}"] = run_feols(
            sub_ind,
            "wl",
            [
                "student_female",
                *day_cols,
                *time_cols,
                "date_sent_formatted",
                *controls_student,
                *controls_race,
            ],
        )
    for pg, pg_slug in [(0, "male_prof"), (1, "female_prof")]:
        sub_pg = broad_resp[broad_resp["prof_female"] == pg]
        res[f"het_wl_mention_{pg_slug}"] = run_feols(
            sub_pg, "wl", ["student_female", *controls_basic, *controls_student, *controls_race]
        )

    return res


def replicate_prof_survey() -> dict:
    df, _ = pyreadstat.read_dta(str(REFINED / "prof-survey-final.dta"))
    df["time_wl"] = pd.to_numeric(df["time_wl"], errors="coerce").astype(float)
    df["e_time_wl"] = pd.to_numeric(df["e_time_wl"], errors="coerce").astype(float)
    df["female_control"] = (df["t_full"] == "Emily_control").astype(int)
    df["male_control"] = (df["t_full"] == "Ethan_control").astype(int)
    df["female_nokids"] = (df["t_full"] == "Emily_nochild_new").astype(int)
    df["male_nokids"] = (df["t_full"] == "Ethan_nochild_new").astype(int)
    df["female_social"] = (df["t_full"] == "Emily_social_new").astype(int)
    df["female_priors"] = (df["t_full"] == "Emily_priors_new").astype(int)
    df["male_priors"] = (df["t_full"] == "Ethan_priors_new").astype(int)
    df["female_advisee"] = (
        df["t_full"]
        .isin(["Emily_control", "Emily_nochild_new", "Emily_social_new", "Emily_priors_new"])
        .astype(int)
    )
    df["nokids"] = ((df["male_nokids"] == 1) | (df["female_nokids"] == 1)).astype(int)
    df["priors"] = ((df["male_priors"] == 1) | (df["female_priors"] == 1)).astype(int)
    df["wedge_wl"] = df["time_wl"] - df["e_time_wl"]

    ctrl_pair = df[(df["female_control"] == 1) | (df["male_control"] == 1)].copy()
    res = {
        "control_emily_minus_ethan_time_wl": run_feols(
            ctrl_pair, "time_wl", ["female_control"], cluster_col=None
        ),
        "control_emily_minus_ethan_belief_wl": run_feols(
            ctrl_pair, "e_time_wl", ["female_control"], cluster_col=None
        ),
        "control_emily_minus_ethan_wedge_wl": run_feols(
            ctrl_pair, "wedge_wl", ["female_control"], cluster_col=None
        ),
    }

    # Table 4 treatment effects on Emily (female_advisee == 1)
    emily = df[df["female_advisee"] == 1].dropna(subset=["time_wl"]).copy()
    fit_emily = pf.feols("time_wl ~ nokids + priors + female_social", data=emily, vcov="hetero")
    for term in ["nokids", "priors", "female_social"]:
        r = fit_emily.tidy().loc[term]
        res[f"table4_emily_time_wl_{term}"] = {
            "n_obs": int(fit_emily._N),
            "est": float(r["Estimate"]),
            "se": float(r["Std. Error"]),
            "pval": float(r["Pr(>|t|)"]),
        }
    return res


def replicate_student_intervention() -> dict:
    df, _ = pyreadstat.read_dta(str(REFINED / "outcomes_sample.dta"))
    df = df[~df["gradyr_other"].isin(["For summer session", "Summer session"])].copy()
    df["female"] = (df["gender"] == "Female").astype(int)
    df["nonbinary"] = (df["gender"] == "Non-binary").astype(int)
    df["treat"] = (df["group"] == "Treatment").astype(int)
    for col in ["belief_hrs", "belief_pt", "big4_pct", "info_pct", "pilot"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["info_binary"] = 100.0 * (
        df["info_yesno"] == "Yes, please take me to the application for the live online workshop"
    ).astype(float)
    df["apply"] = 100.0 * ((df["info_binary"] == 100.0) & (df["essay"].fillna("") != "")).astype(
        float
    )

    sub = df[(df["belief_hrs"] >= 10) & (df["pilot"] == 0)].copy()
    sub_f = sub[sub["female"] == 1]
    sub_m = sub[(sub["female"] == 0) & (sub["nonbinary"] == 0)]

    res = {}
    for col in ["big4_pct", "info_pct", "apply"]:
        res[f"interv_{col}_female"] = run_feols(sub_f, col, ["treat"], cluster_col=None)
        res[f"interv_{col}_male"] = run_feols(sub_m, col, ["treat"], cluster_col=None)
    return res


def main() -> None:
    exp_res = replicate_main_experiment()
    prof_res = replicate_prof_survey()
    stu_res = replicate_student_intervention()

    out = {
        "meta": {"study_id": "gallen_wasserman_2026_restud"},
        "field_experiment": exp_res,
        "prof_survey": prof_res,
        "student_intervention": stu_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("Gallen & Wasserman (2026, REStud) replication complete:")
    for k in [
        "table3_resp_broad_col2_race",
        "table3_resp_specific_wl_col2_race",
        "table3_resp_specific_culture_col2_race",
        "table3_resp_factual_law_col2_race",
        "table3_wl_mention_col2_race",
        "table3_culture_mention_col2_race",
    ]:
        r = exp_res[k]
        print(
            f"  {k:40s}: est={r['est']:+.4f} (SE {r['se']:.4f}, N={r['n_obs']}, male_mean={r['control_mean']:.3f})"
        )
    c_wl = prof_res["control_emily_minus_ethan_time_wl"]
    nk = prof_res["table4_emily_time_wl_nokids"]
    pr = prof_res["table4_emily_time_wl_priors"]
    print(
        f"  Prof survey Emily-Ethan control time_wl:  {c_wl['est']:+.4f} min (SE {c_wl['se']:.4f}, N={c_wl['n_obs']})"
    )
    print(
        f"  Prof survey Emily No-Kids treatment:      {nk['est']:+.4f} min (SE {nk['se']:.4f}) | Priors: {pr['est']:+.4f} min (SE {pr['se']:.4f})"
    )


if __name__ == "__main__":
    main()
