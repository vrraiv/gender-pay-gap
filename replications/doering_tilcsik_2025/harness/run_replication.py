"""Replication harness for Doering & Tilcsik (2025), Organization Science.

'Location Matters: Everyday Gender Discrimination in Remote and On-site Work'
Replicates Table 2, Table 3 (Model 1 within-woman FE LPM and Model 2 clustered Logit),
and Table 4 (within-woman FE interaction models by age under 30, coworker gender
composition, and parenthood) on `Doering & Tilcsik (2024)_Data for Distribution.dta`
(N = 2,182 person-location observations across 1,091 women).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pyfixest as pf
import pyreadstat
import statsmodels.formula.api as smf

ROOT = Path("C:/projects/gender-pay-gap")
DTA_PATH = (
    ROOT
    / "replications/doering_tilcsik_2025/upstream/extracted/Doering & Tilcsik (2024)_Data for Distribution.dta"
)
OUT_JSON = ROOT / "replications/doering_tilcsik_2025/harness/results.json"


def main() -> None:
    df, meta = pyreadstat.read_dta(str(DTA_PATH))
    val_labels = meta.variable_value_labels

    # Inspect location value labels (`0` vs `1`)
    loc_labels = val_labels.get("location", {})
    gc_labels = val_labels.get("gender_comp", {})

    mean_loc0 = float(df.loc[df["location"] == 0, "disc"].mean())
    mean_loc1 = float(df.loc[df["location"] == 1, "disc"].mean())

    # Table 3 Model 1: xtreg disc i.location i.gender_comp ... , fe
    # Note: time-invariant person-level variables drop out under id FE;
    # Stata `xtreg ..., fe` without `, robust` reports conventional homoskedastic panel FE SEs,
    # whereas `vcov={'CRV1': 'id'}` gives participant-clustered SEs. We compute both!
    fe_formula = (
        "disc ~ C(location) + C(gender_comp) + C(monitoring2) + C(informal2) + C(formal2) | id"
    )
    m_fe_iid = pf.feols(fe_formula, data=df, vcov="iid")
    m_fe_cl = pf.feols(fe_formula, data=df, vcov={"CRV1": "id"})

    # Raw within-person paired difference: disc ~ C(location) | id
    m_fe_raw = pf.feols("disc ~ C(location) | id", data=df, vcov={"CRV1": "id"})

    # Table 3 Model 2: logit disc i.location i.gender_comp i.under30 i.parent ..., cluster(id)
    logit_formula = (
        "disc ~ C(location) + C(gender_comp) + C(under30) + C(parent) + "
        "C(monitoring2) + C(manager) + C(informal2) + C(formal2) + perc_onsite + "
        "C(white) + C(marr_cl) + C(univ) + C(over1000) + C(part_time)"
    )
    m_logit = smf.logit(logit_formula, data=df).fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": df["id"]}
    )

    # Table 4 Model 1: xtreg disc i.location##i.under30 i.location##i.gender_comp i.monitoring2 i.informal2 i.formal2, fe
    df["loc1"] = (df["location"] == 1).astype(int)
    df["loc1_x_under30"] = df["loc1"] * df["under30"]
    df["loc1_x_parent"] = df["loc1"] * df["parent"]

    t4_formula = (
        "disc ~ loc1 + loc1_x_under30 + C(gender_comp) + loc1:C(gender_comp) + "
        "C(monitoring2) + C(informal2) + C(formal2) | id"
    )
    m_t4_iid = pf.feols(t4_formula, data=df, vcov="iid")
    m_t4_cl = pf.feols(t4_formula, data=df, vcov={"CRV1": "id"})

    # Parenthood heterogeneity check (within-woman remote vs onsite difference for mothers vs non-mothers)
    m_mothers = pf.feols(fe_formula, data=df[df["parent"] == 1], vcov={"CRV1": "id"})
    m_nonmothers = pf.feols(fe_formula, data=df[df["parent"] == 0], vcov={"CRV1": "id"})

    # Subsamples by coworker gender composition & age
    m_under30 = pf.feols(fe_formula, data=df[df["under30"] == 1], vcov={"CRV1": "id"})
    m_30plus = pf.feols(fe_formula, data=df[df["under30"] == 0], vcov={"CRV1": "id"})

    def grab_pf(fit, term: str) -> dict:
        row = fit.tidy().loc[term]
        return {
            "term": term,
            "n_obs": int(fit._N),
            "est": float(row["Estimate"]),
            "se": float(row["Std. Error"]),
            "tval": float(row["t value"]),
            "pval": float(row["Pr(>|t|)"]),
        }

    loc_term = [t for t in m_fe_cl.tidy().index if "location" in t][0]

    # Log risk ratio of experiencing everyday gender discrimination (remote vs onsite)
    n0 = int((df["location"] == 0).sum())
    n1 = int((df["location"] == 1).sum())
    c0 = float(df.loc[df["location"] == 0, "disc"].sum())
    c1 = float(df.loc[df["location"] == 1, "disc"].sum())
    log_rr_loc1_vs_0 = math.log((c1 / n1) / (c0 / n0))
    se_log_rr = math.sqrt((1.0 / c1) - (1.0 / n1) + (1.0 / c0) - (1.0 / n0))

    models = {
        "within_woman_raw_diff_cl": grab_pf(m_fe_raw, loc_term),
        "table3_model1_fe_iid": grab_pf(m_fe_iid, loc_term),
        "table3_model1_fe_clustered": grab_pf(m_fe_cl, loc_term),
        "table3_model2_logit_clustered": {
            "term": loc_term,
            "n_obs": int(m_logit.nobs),
            "est_log_odds": float(m_logit.params[loc_term]),
            "se": float(m_logit.bse[loc_term]),
            "zval": float(m_logit.tvalues[loc_term]),
            "pval": float(m_logit.pvalues[loc_term]),
            "odds_ratio": float(math.exp(m_logit.params[loc_term])),
        },
        "table4_model1_loc_x_under30_iid": grab_pf(m_t4_iid, "loc1_x_under30"),
        "table4_model1_loc_x_under30_cl": grab_pf(m_t4_cl, "loc1_x_under30"),
        "subsample_under30_fe_cl": grab_pf(m_under30, loc_term),
        "subsample_30plus_fe_cl": grab_pf(m_30plus, loc_term),
        "subsample_mothers_fe_cl": grab_pf(m_mothers, loc_term),
        "subsample_nonmothers_fe_cl": grab_pf(m_nonmothers, loc_term),
        "raw_log_risk_ratio_loc1_vs_0": {
            "n_obs": n0 + n1,
            "est": float(log_rr_loc1_vs_0),
            "se": float(se_log_rr),
            "rate_loc0": mean_loc0,
            "rate_loc1": mean_loc1,
        },
        "table4_all_terms_cl": {
            idx: {
                "est": float(r["Estimate"]),
                "se": float(r["Std. Error"]),
                "pval": float(r["Pr(>|t|)"]),
            }
            for idx, r in m_t4_cl.tidy().iterrows()
        },
    }

    out = {
        "meta": {
            "study_id": "doering_tilcsik_2025",
            "n_obs": int(len(df)),
            "n_participants": int(df["id"].nunique()),
            "location_value_labels": {str(k): v for k, v in loc_labels.items()},
            "gender_comp_value_labels": {str(k): v for k, v in gc_labels.items()},
            "disc_mean_loc0": mean_loc0,
            "disc_mean_loc1": mean_loc1,
        },
        "models": models,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(
        f"Doering & Tilcsik (2025) replication complete: N={len(df)} obs ({df['id'].nunique()} women)"
    )
    print(f"  location labels: {loc_labels} | gender_comp labels: {gc_labels}")
    print(
        f"  Mean EGD incidence: loc=0 ({loc_labels.get(0, '0')}) = {mean_loc0:.4f}, loc=1 ({loc_labels.get(1, '1')}) = {mean_loc1:.4f}"
    )
    print(
        f"  Table 3 Model 1 FE LPM ({loc_term}): est={models['table3_model1_fe_iid']['est']:+.4f} "
        f"(conv SE {models['table3_model1_fe_iid']['se']:.4f}, cl SE {models['table3_model1_fe_clustered']['se']:.4f})"
    )
    print(
        f"  Table 3 Model 2 Logit ({loc_term}): log-OR={models['table3_model2_logit_clustered']['est_log_odds']:+.4f} "
        f"(SE {models['table3_model2_logit_clustered']['se']:.4f}, OR={models['table3_model2_logit_clustered']['odds_ratio']:.3f})"
    )
    print(
        f"  Table 4 loc1 x under30: {models['table4_model1_loc_x_under30_iid']['est']:+.4f} (SE {models['table4_model1_loc_x_under30_iid']['se']:.4f})"
    )


if __name__ == "__main__":
    main()
