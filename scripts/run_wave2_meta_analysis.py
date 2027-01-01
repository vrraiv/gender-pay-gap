"""Wave 2 Meta-Analysis Pipeline: Random-Effects Pooling, FAT-PET-PEESE, and Specification Meta-Regressions."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from gpg.catalog import read_jsonl
from gpg.meta import (
    fat_pet_peese,
    fixed_effects_meta,
    meta_regression_clustered,
    random_effects_dl,
)
from gpg.paths import CATALOG_DIR, DATA_DIR
from gpg.schema import EstimateRecord


def _clean_valid_se(df: pd.DataFrame, max_abs_effect: float = 2.5) -> pd.DataFrame:
    """Keep rows with finite effect_size and strictly positive finite std_error within plausible scale."""
    sub = df.copy()
    sub = sub[np.isfinite(sub["effect_size"]) & sub["std_error"].notna()].copy()
    sub["std_error"] = sub["std_error"].astype(float)
    sub = sub[np.isfinite(sub["std_error"]) & (sub["std_error"] > 1e-6)].copy()
    sub = sub[sub["effect_size"].abs() <= max_abs_effect].copy()
    return sub


def run_all_meta_models() -> dict[str, Any]:
    records = read_jsonl(CATALOG_DIR / "estimates.jsonl", EstimateRecord)
    rows = [r.model_dump(exclude={"provenance"}) for r in records]
    df = pd.DataFrame(rows)

    fam_counts = dict(Counter(df["estimand_family"]).most_common())
    src_counts = dict(Counter(df["source_type"]).most_common())

    results: dict[str, Any] = {
        "total_estimates": len(df),
        "unique_studies": int(df["study_id"].nunique()),
        "by_estimand_family": fam_counts,
        "by_source_type": src_counts,
        "arms": {},
    }

    # --- Arm 1: Observational & Replicated Log Wage / Earnings Gaps ---
    wage_df = _clean_valid_se(df[df["estimand_family"] == "log_wage_gap"], max_abs_effect=1.5)
    # Exclude DiD interaction rows or slope-only interaction rows where pay_concept indicates DiD/interaction
    is_level_gap = ~wage_df["pay_concept"].str.lower().str.contains(
        "did|interaction|treatment|change|slope|ratio", na=False
    )
    wage_lvl = wage_df[is_level_gap].copy()

    fe_w = fixed_effects_meta(wage_lvl["effect_size"], wage_lvl["std_error"])
    re_w = random_effects_dl(wage_lvl["effect_size"], wage_lvl["std_error"])
    fp_w = fat_pet_peese(
        wage_lvl["effect_size"], wage_lvl["std_error"], cluster_ids=wage_lvl["study_id"]
    )

    # Published-only vs Replicated-only FAT-PET-PEESE comparison
    pub_w = wage_lvl[wage_lvl["source_type"] == "published"]
    rep_w = wage_lvl[wage_lvl["source_type"].isin(["replicated_original", "replicated_harmonized"])]

    fp_pub_w = (
        asdict(fat_pet_peese(pub_w["effect_size"], pub_w["std_error"], pub_w["study_id"]))
        if len(pub_w) >= 5
        else None
    )
    re_pub_w = (
        asdict(random_effects_dl(pub_w["effect_size"], pub_w["std_error"]))
        if len(pub_w) >= 2
        else None
    )
    re_rep_w = (
        asdict(random_effects_dl(rep_w["effect_size"], rep_w["std_error"]))
        if len(rep_w) >= 2
        else None
    )

    # Construct numeric moderators for multivariate wage-gap meta-regression
    mid_yr = 0.5 * (
        wage_lvl["year_start"].fillna(2010).astype(float)
        + wage_lvl["year_end"].fillna(wage_lvl["year_start"].fillna(2010)).astype(float)
    )
    wage_lvl["decade_post_2000"] = (mid_yr - 2000.0) / 10.0
    wage_lvl["is_hourly_pay"] = (
        wage_lvl["pay_concept"].str.lower().str.contains("hour", na=False)
    ).astype(float)
    wage_lvl["is_replicated"] = (
        wage_lvl["source_type"].isin(["replicated_original", "replicated_harmonized"])
    ).astype(float)
    wage_lvl["is_canada"] = (wage_lvl["country"].str.lower() == "canada").astype(float)
    wage_lvl["is_usa"] = (
        wage_lvl["country"].str.lower().isin(["united states", "usa", "us"])
    ).astype(float)

    bool_mods = [
        "controls_education",
        "controls_actual_exp",
        "controls_potential_exp",
        "controls_tenure",
        "controls_hours",
        "controls_occupation",
        "controls_industry",
        "controls_union",
        "controls_firm_fe",
        "controls_children_marital",
        "controls_selection",
    ]
    for bm in bool_mods:
        wage_lvl[bm] = wage_lvl[bm].astype(float)

    mod_list = [
        "is_hourly_pay",
        "controls_education",
        "controls_actual_exp",
        "controls_potential_exp",
        "controls_hours",
        "controls_occupation",
        "controls_industry",
        "controls_union",
        "controls_firm_fe",
        "controls_children_marital",
        "controls_selection",
        "decade_post_2000",
        "is_canada",
        "is_replicated",
    ]
    mr_wage = meta_regression_clustered(wage_lvl, moderators=mod_list, cluster_col="study_id")

    # Stratify log_wage_gap by causal conditioning tier (avoiding bad-control / collider pooling)
    def _assign_conditioning_tier(row: pd.Series) -> str:
        has_job_firm = any(
            bool(row[c])
            for c in (
                "controls_occupation",
                "controls_industry",
                "controls_union",
                "controls_firm_fe",
            )
        )
        has_exp_hours = any(
            bool(row[c]) for c in ("controls_actual_exp", "controls_tenure", "controls_hours")
        )
        has_edu_pot = any(
            bool(row[c])
            for c in ("controls_education", "controls_potential_exp", "controls_children_marital")
        )
        if has_job_firm:
            return "tier4_job_and_firm_colliders"
        if has_exp_hours:
            return "tier3_experience_and_hours_mediators"
        if has_edu_pot:
            return "tier2_schooling_and_age_cohort"
        return "tier1_unconditional_total_gap"

    wage_lvl["conditioning_tier"] = wage_lvl.apply(_assign_conditioning_tier, axis=1)
    wage_lvl["mid_year"] = mid_yr

    by_cond_tier: dict[str, Any] = {}
    by_cond_tier_post2010: dict[str, Any] = {}
    for tname in (
        "tier1_unconditional_total_gap",
        "tier2_schooling_and_age_cohort",
        "tier3_experience_and_hours_mediators",
        "tier4_job_and_firm_colliders",
    ):
        sub_t = wage_lvl[wage_lvl["conditioning_tier"] == tname]
        if len(sub_t) >= 2:
            by_cond_tier[tname] = asdict(
                random_effects_dl(sub_t["effect_size"], sub_t["std_error"])
            )
        sub_t_mod = sub_t[sub_t["mid_year"] >= 2010.0]
        if len(sub_t_mod) >= 2:
            by_cond_tier_post2010[tname] = asdict(
                random_effects_dl(sub_t_mod["effect_size"], sub_t_mod["std_error"])
            )

    results["arms"]["log_wage_gap"] = {
        "k": len(wage_lvl),
        "n_studies": int(wage_lvl["study_id"].nunique()),
        "by_conditioning_tier_all_years": by_cond_tier,
        "by_conditioning_tier_post2010": by_cond_tier_post2010,
        "fixed_effects": asdict(fe_w),
        "random_effects_dl": asdict(re_w),
        "fat_pet_peese_all": asdict(fp_w),
        "published_subset_re": re_pub_w,
        "published_subset_fat_pet_peese": fp_pub_w,
        "replicated_subset_re": re_rep_w,
        "meta_regression": asdict(mr_wage),
    }

    # --- Arm 2: Event-Study Child Penalties (`child_penalty_pct`) ---
    cp_df = _clean_valid_se(df[df["estimand_family"] == "child_penalty_pct"], max_abs_effect=1.2)
    # Keep level child penalties (negative proportions, excluding RD policy treatment effects on penalty)
    cp_lvl = cp_df[
        ~cp_df["pay_concept"].str.lower().str.contains("rd_|iv_|policy|slope|norm", na=False)
        & (cp_df["effect_size"] <= 0.10)
    ].copy()
    re_cp = random_effects_dl(cp_lvl["effect_size"], cp_lvl["std_error"])
    fp_cp = fat_pet_peese(cp_lvl["effect_size"], cp_lvl["std_error"], cp_lvl["study_id"])

    # Regional / country-group breakdowns for child penalties
    nordic = {"denmark", "sweden", "norway", "finland", "iceland"}
    anglo = {"united states", "canada", "united kingdom", "australia", "new zealand", "ireland"}
    germanic = {"germany", "austria", "switzerland", "netherlands"}

    def _cp_group(c: str) -> str:
        cl = c.strip().lower()
        if cl in nordic:
            return "Nordic"
        if cl in anglo:
            return "Anglo-Saxon"
        if cl in germanic:
            return "German-speaking & NL"
        return "Other Global"

    cp_lvl["regime"] = cp_lvl["country"].map(_cp_group)
    cp_by_regime: dict[str, Any] = {}
    for reg_name, grp in cp_lvl.groupby("regime"):
        if len(grp) >= 2:
            cp_by_regime[str(reg_name)] = asdict(
                random_effects_dl(grp["effect_size"], grp["std_error"])
            )

    results["arms"]["child_penalty_pct"] = {
        "k": len(cp_lvl),
        "n_studies": int(cp_lvl["study_id"].nunique()),
        "random_effects_dl": asdict(re_cp),
        "fat_pet_peese": asdict(fp_cp),
        "by_welfare_regime": cp_by_regime,
    }

    # --- Arm 3: Hiring Correspondence & Audit Callback Ratios (`audit_callback_ratio`) ---
    aud_df = _clean_valid_se(
        df[df["estimand_family"] == "audit_callback_ratio"], max_abs_effect=2.0
    )
    re_aud = random_effects_dl(aud_df["effect_size"], aud_df["std_error"])
    fp_aud = fat_pet_peese(aud_df["effect_size"], aud_df["std_error"], aud_df["study_id"])

    aud_mid_yr = 0.5 * (
        aud_df["year_start"].fillna(2010).astype(float)
        + aud_df["year_end"].fillna(aud_df["year_start"].fillna(2010)).astype(float)
    )
    aud_df["decade_post_2000"] = (aud_mid_yr - 2000.0) / 10.0
    aud_df["is_male_typed"] = (
        aud_df["notes"].str.lower().str.contains("male-typed|male-dominated", na=False)
    ).astype(float)
    aud_df["is_female_typed"] = (
        aud_df["notes"].str.lower().str.contains("female-typed|female-dominated", na=False)
    ).astype(float)
    mr_aud = meta_regression_clustered(
        aud_df,
        moderators=["decade_post_2000", "is_male_typed", "is_female_typed"],
        cluster_col="study_id",
    )

    results["arms"]["audit_callback_ratio"] = {
        "k": len(aud_df),
        "n_studies": int(aud_df["study_id"].nunique()),
        "random_effects_dl": asdict(re_aud),
        "fat_pet_peese": asdict(fp_aud),
        "meta_regression": asdict(mr_aud),
    }

    # --- Arm 4: Unconditional Quantile Log Wage Gaps (`quantile_log_wage_gap*`) ---
    q_df = _clean_valid_se(
        df[
            df["estimand_family"].str.startswith("quantile_log_wage_gap", na=False)
            | (
                (df["estimand_family"] == "log_wage_gap")
                & df["pay_concept"].str.lower().str.contains("rif|p10|p50|p90|p99", na=False)
            )
        ],
        max_abs_effect=1.5,
    )
    q_bins: dict[str, Any] = {}
    for label, pat in [
        ("p10_bottom", "p10|10th"),
        ("p50_median", "p50|50th|median"),
        ("p90_top", "p90|90th"),
        ("p99_top1pct", "p99|99th"),
    ]:
        mask = (
            q_df["estimand_family"].str.lower().str.contains(pat, na=False)
            | q_df["estimate_id"].str.lower().str.contains(pat, na=False)
            | q_df["notes"].str.lower().str.contains(pat, na=False)
            | q_df["pay_concept"].str.lower().str.contains(pat, na=False)
        )
        sub_q = q_df[mask]
        if len(sub_q) >= 2:
            q_bins[label] = asdict(random_effects_dl(sub_q["effect_size"], sub_q["std_error"]))
    results["arms"]["quantile_glass_ceiling"] = {
        "k_total_quantile_rows": len(q_df),
        "by_quantile": q_bins,
    }

    # --- Arm 5: Pay-Transparency Mandate Difference-in-Differences (`pay_transparency_did_log_gap`) ---
    pt_df = _clean_valid_se(
        df[df["estimand_family"] == "pay_transparency_did_log_gap"], max_abs_effect=0.5
    )
    if len(pt_df) >= 3:
        results["arms"]["pay_transparency_did"] = {
            "k": len(pt_df),
            "n_studies": int(pt_df["study_id"].nunique()),
            "random_effects_dl": asdict(
                random_effects_dl(pt_df["effect_size"], pt_df["std_error"])
            ),
            "fat_pet_peese": asdict(
                fat_pet_peese(pt_df["effect_size"], pt_df["std_error"], pt_df["study_id"])
            ),
        }

    # --- Arm 6: Salary-History Ban Difference-in-Differences (`salary_history_ban_did_log_gap`) ---
    shb_df = _clean_valid_se(
        df[df["estimand_family"] == "salary_history_ban_did_log_gap"], max_abs_effect=0.5
    )
    if len(shb_df) >= 3:
        results["arms"]["salary_history_ban_did"] = {
            "k": len(shb_df),
            "n_studies": int(shb_df["study_id"].nunique()),
            "random_effects_dl": asdict(
                random_effects_dl(shb_df["effect_size"], shb_df["std_error"])
            ),
            "fat_pet_peese": asdict(
                fat_pet_peese(shb_df["effect_size"], shb_df["std_error"], shb_df["study_id"])
            ),
        }

    # --- Arm 7: Matched Employer-Employee AKM Sorting & Bargaining (`firm_sorting_log_pts`, `firm_bargaining_log_pts`) ---
    akm_sort = df[df["estimand_family"] == "firm_sorting_log_pts"].copy()
    akm_barg = df[df["estimand_family"] == "firm_bargaining_log_pts"].copy()
    if len(akm_sort) >= 2:
        results["arms"]["akm_firm_decomposition"] = {
            "sorting_k": len(akm_sort),
            "sorting_n_studies": int(akm_sort["study_id"].nunique()),
            "sorting_mean_log_pts": float(akm_sort["effect_size"].mean()),
            "sorting_median_log_pts": float(akm_sort["effect_size"].median()),
            "sorting_min_log_pts": float(akm_sort["effect_size"].min()),
            "sorting_max_log_pts": float(akm_sort["effect_size"].max()),
            "bargaining_k": len(akm_barg),
            "bargaining_n_studies": int(akm_barg["study_id"].nunique()),
            "bargaining_mean_log_pts": float(akm_barg["effect_size"].mean())
            if len(akm_barg)
            else None,
            "bargaining_median_log_pts": float(akm_barg["effect_size"].median())
            if len(akm_barg)
            else None,
        }

    out_path = DATA_DIR / "processed" / "wave2_meta_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(results, indent=2)
    out_path.write_text(payload, encoding="utf-8")
    (DATA_DIR / "processed" / "wave3_meta_results.json").write_text(payload, encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = run_all_meta_models()
    print(json.dumps(summary, indent=2))
