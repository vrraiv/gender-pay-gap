# SPDX-License-Identifier: MIT
"""Phase B Complete Meta-Analysis Pipeline:
- 3-Level REML Hierarchical Pooling (`metafor::rma.mv` + cluster-robust sandwich inference)
- Within-Study Paired Counterfactual Fixed-Effects (`fixest::feols` absorbing study × country × period)
- Year-Cutoff & Decade-Trajectory Specification Curves (`1960+` through `2020+`)
- WAAP (Weighted Average of Adequately Powered studies), FAT-PET-PEESE, and z-Caliper Bunching Diagnostics
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path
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
from gpg.paths import CATALOG_DIR, DATA_DIR, REPO_ROOT
from gpg.schema import EstimateRecord

RSCRIPT_DEFAULT = Path(r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe")


def _clean_valid_se(df: pd.DataFrame, max_abs_effect: float = 2.5) -> pd.DataFrame:
    """Keep rows with finite effect_size and strictly positive finite std_error within plausible scale."""
    sub = df.copy()
    if sub.empty:
        return sub
    sub = sub[np.isfinite(sub["effect_size"]) & sub["std_error"].notna()].copy()
    sub["std_error"] = sub["std_error"].astype(float)
    sub = sub[np.isfinite(sub["std_error"]) & (sub["std_error"] > 1e-6)].copy()
    sub = sub[sub["effect_size"].abs() <= max_abs_effect].copy()
    sub["vi"] = sub["std_error"] ** 2
    return sub


def assign_conditioning_tier(row: pd.Series) -> str:
    """Assign each wage specification to one of our 4 causal conditioning tiers."""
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


def compute_waap_and_caliper(df: pd.DataFrame, ref_effect: float | None = None) -> dict[str, Any]:
    """Compute Stanley-Doucouliagos-Ioannidis (2017) WAAP (80% power threshold |ref|/2.8)
    and z-statistic caliper diagnostics around |z| = 1.96."""
    if len(df) < 3:
        return {}
    y = df["effect_size"].to_numpy(dtype=float)
    se = df["std_error"].to_numpy(dtype=float)
    fe = fixed_effects_meta(y, se)
    benchmark = float(ref_effect) if ref_effect is not None else float(fe.estimate)
    se_cutoff = abs(benchmark) / 2.8
    powered_mask = se <= se_cutoff
    k_powered = int(np.sum(powered_mask))

    waap_est = None
    waap_se = None
    if k_powered >= 2 and se_cutoff > 1e-6:
        w_p = 1.0 / (se[powered_mask] ** 2)
        y_p = y[powered_mask]
        waap_est = float(np.sum(w_p * y_p) / np.sum(w_p))
        resid_p = y_p - waap_est
        s2_uwls = max(
            1.0,
            float(np.sum(w_p * (resid_p**2)) / max(k_powered - 1, 1)),
        )
        waap_se = float(np.sqrt(s2_uwls / np.sum(w_p)))

    z_abs = np.abs(y / se)
    just_below = int(np.sum((z_abs >= 1.40) & (z_abs < 1.96)))
    just_above = int(np.sum((z_abs >= 1.96) & (z_abs < 2.58)))
    caliper_share_above = (
        round(just_above / (just_below + just_above), 4)
        if (just_below + just_above) > 0
        else None
    )

    return {
        "k_total": int(len(df)),
        "benchmark_effect_for_power": round(benchmark, 6),
        "se_80pct_power_threshold": round(se_cutoff, 6),
        "k_adequately_powered": k_powered,
        "share_adequately_powered": round(k_powered / len(df), 4),
        "waap_estimate": round(waap_est, 6) if waap_est is not None else None,
        "waap_se": round(waap_se, 6) if waap_se is not None else None,
        "z_caliper_140_to_196": just_below,
        "z_caliper_196_to_258": just_above,
        "z_caliper_share_just_significant": caliper_share_above,
    }


def run_phase_b_meta(
    estimates_path: Path | None = None,
    output_path: Path | None = None,
    also_update_wave3_json: bool = False,
) -> dict[str, Any]:
    est_file = estimates_path or (CATALOG_DIR / "estimates.jsonl")
    records = read_jsonl(est_file, EstimateRecord)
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

    # --- Prepare CSV Staging Directory for R 4.5.1 Multilevel `metafor::rma.mv` & `fixest::feols` ---
    with tempfile.TemporaryDirectory(prefix="gpg_phase_b_meta_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # 1. Observational & Replicated Log Wage Gaps
        wage_fams = {"log_wage_gap", "within_occupation_log_wage_gap"}
        wage_df = _clean_valid_se(df[df["estimand_family"].isin(wage_fams)], max_abs_effect=1.5)
        is_level_gap = ~wage_df["pay_concept"].str.lower().str.contains(
            "did|interaction|treatment|change|slope|ratio|lifecourse_change", na=False
        )
        wage_lvl = wage_df[is_level_gap].copy()

        mid_yr = 0.5 * (
            wage_lvl["year_start"].fillna(2010).astype(float)
            + wage_lvl["year_end"].fillna(wage_lvl["year_start"].fillna(2010)).astype(float)
        )
        wage_lvl["mid_year"] = mid_yr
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

        wage_lvl["conditioning_tier"] = wage_lvl.apply(assign_conditioning_tier, axis=1)
        wage_lvl.to_csv(tmp_dir / "wage_lvl.csv", index=False)

        fe_w = fixed_effects_meta(wage_lvl["effect_size"], wage_lvl["std_error"])
        re_w = random_effects_dl(wage_lvl["effect_size"], wage_lvl["std_error"])
        fp_w = fat_pet_peese(
            wage_lvl["effect_size"], wage_lvl["std_error"], cluster_ids=wage_lvl["study_id"]
        )

        pub_w = wage_lvl[wage_lvl["source_type"] == "published"]
        rep_w = wage_lvl[
            wage_lvl["source_type"].isin(["replicated_original", "replicated_harmonized"])
        ]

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
            "waap_and_caliper_all": compute_waap_and_caliper(wage_lvl, fp_w.peese_intercept),
            "published_subset_re": asdict(
                random_effects_dl(pub_w["effect_size"], pub_w["std_error"])
            )
            if len(pub_w) >= 2
            else None,
            "published_subset_fat_pet_peese": asdict(
                fat_pet_peese(pub_w["effect_size"], pub_w["std_error"], pub_w["study_id"])
            )
            if len(pub_w) >= 5
            else None,
            "published_waap_and_caliper": compute_waap_and_caliper(pub_w, fp_w.peese_intercept)
            if len(pub_w) >= 5
            else None,
            "replicated_subset_re": asdict(
                random_effects_dl(rep_w["effect_size"], rep_w["std_error"])
            )
            if len(rep_w) >= 2
            else None,
            "replicated_waap_and_caliper": compute_waap_and_caliper(rep_w, fp_w.peese_intercept)
            if len(rep_w) >= 5
            else None,
            "meta_regression": asdict(mr_wage),
        }

        # 2. Event-Study Child Penalties
        cp_df = _clean_valid_se(df[df["estimand_family"] == "child_penalty_pct"], max_abs_effect=1.2)
        cp_lvl = cp_df[
            ~cp_df["pay_concept"].str.lower().str.contains("rd_|iv_|policy|slope|norm", na=False)
            & (cp_df["effect_size"] <= 0.10)
        ].copy()
        nordic = {"denmark", "sweden", "norway", "finland", "iceland"}
        anglo = {
            "united states",
            "canada",
            "united kingdom",
            "australia",
            "new zealand",
            "ireland",
        }
        germanic = {"germany", "austria", "switzerland", "netherlands"}

        def _cp_group(c: str) -> str:
            cl = str(c).strip().lower()
            if cl in nordic:
                return "Nordic"
            if cl in anglo:
                return "Anglo-Saxon"
            if cl in germanic:
                return "German-speaking & NL"
            return "Other Global"

        cp_lvl["regime"] = cp_lvl["country"].map(_cp_group)
        cp_lvl.to_csv(tmp_dir / "cp_lvl.csv", index=False)

        re_cp = random_effects_dl(cp_lvl["effect_size"], cp_lvl["std_error"])
        fp_cp = fat_pet_peese(cp_lvl["effect_size"], cp_lvl["std_error"], cp_lvl["study_id"])
        cp_by_regime = {
            str(rn): asdict(random_effects_dl(g["effect_size"], g["std_error"]))
            for rn, g in cp_lvl.groupby("regime")
            if len(g) >= 2
        }
        results["arms"]["child_penalty_pct"] = {
            "k": len(cp_lvl),
            "n_studies": int(cp_lvl["study_id"].nunique()),
            "random_effects_dl": asdict(re_cp),
            "fat_pet_peese": asdict(fp_cp),
            "waap_and_caliper": compute_waap_and_caliper(cp_lvl, fp_cp.peese_intercept),
            "by_welfare_regime": cp_by_regime,
        }

        # 3. Hiring Correspondence & Audit Callback Ratios
        aud_df = _clean_valid_se(
            df[df["estimand_family"] == "audit_callback_ratio"], max_abs_effect=2.0
        )
        aud_df.to_csv(tmp_dir / "aud_df.csv", index=False)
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
            "waap_and_caliper": compute_waap_and_caliper(aud_df, 0.05),
            "meta_regression": asdict(mr_aud),
        }

        # 4. Unconditional Quantile Log Wage Gaps (`p10`, `p50`, `p90`)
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
        q_export_rows: list[pd.DataFrame] = []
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
            sub_q = q_df[mask].copy()
            if len(sub_q) >= 2:
                q_bins[label] = asdict(random_effects_dl(sub_q["effect_size"], sub_q["std_error"]))
                sub_q["q_bin"] = label
                q_export_rows.append(sub_q)
        if q_export_rows:
            pd.concat(q_export_rows, ignore_index=True).to_csv(
                tmp_dir / "quantiles.csv", index=False
            )
        results["arms"]["quantile_glass_ceiling"] = {
            "k_total_quantile_rows": len(q_df),
            "n_studies": int(q_df["study_id"].nunique()) if len(q_df) else 0,
            "by_quantile": q_bins,
        }

        # 5. Pay-Transparency Mandate Difference-in-Differences
        pt_fams = {"pay_transparency_did_log_gap", "transparency_did_log_gap_change"}
        pt_df = _clean_valid_se(df[df["estimand_family"].isin(pt_fams)], max_abs_effect=0.5)
        if len(pt_df) >= 3:
            pt_df.to_csv(tmp_dir / "pt_df.csv", index=False)
            fp_pt = fat_pet_peese(pt_df["effect_size"], pt_df["std_error"], pt_df["study_id"])
            results["arms"]["pay_transparency_did"] = {
                "k": len(pt_df),
                "n_studies": int(pt_df["study_id"].nunique()),
                "random_effects_dl": asdict(
                    random_effects_dl(pt_df["effect_size"], pt_df["std_error"])
                ),
                "fat_pet_peese": asdict(fp_pt),
                "waap_and_caliper": compute_waap_and_caliper(pt_df, fp_pt.peese_intercept),
            }

        # 6. Salary-History Ban Difference-in-Differences
        shb_fams = {"salary_history_ban_did_log_gap"}
        shb_df = _clean_valid_se(df[df["estimand_family"].isin(shb_fams)], max_abs_effect=0.5)
        if len(shb_df) >= 3:
            shb_df.to_csv(tmp_dir / "shb_df.csv", index=False)
            fp_shb = fat_pet_peese(shb_df["effect_size"], shb_df["std_error"], shb_df["study_id"])
            results["arms"]["salary_history_ban_did"] = {
                "k": len(shb_df),
                "n_studies": int(shb_df["study_id"].nunique()),
                "random_effects_dl": asdict(
                    random_effects_dl(shb_df["effect_size"], shb_df["std_error"])
                ),
                "fat_pet_peese": asdict(fp_shb),
                "waap_and_caliper": compute_waap_and_caliper(shb_df, fp_shb.peese_intercept),
            }

        # 7. Equal Pay Act & Statutory Wage-Floor Difference-in-Differences
        epa_fams = {
            "equal_pay_act_did_log_gap",
            "minimum_wage_did_log_gap",
            "policy_did_log_gap_change",
        }
        epa_df = _clean_valid_se(df[df["estimand_family"].isin(epa_fams)], max_abs_effect=0.8)
        if len(epa_df) >= 3:
            epa_df.to_csv(tmp_dir / "epa_mw_df.csv", index=False)
            results["arms"]["equal_pay_and_wage_floor_did"] = {
                "k": len(epa_df),
                "n_studies": int(epa_df["study_id"].nunique()),
                "random_effects_dl": asdict(
                    random_effects_dl(epa_df["effect_size"], epa_df["std_error"])
                ),
            }

        # 8. Schedule Flexibility & Workplace Amenity Willingness-to-Pay (`% of wage`)
        wtp_fams = {"workplace_amenity_wtp_pct", "wtp_flexibility_pct"}
        wtp_df = _clean_valid_se(df[df["estimand_family"].isin(wtp_fams)], max_abs_effect=1.0)
        if len(wtp_df) >= 3:
            wtp_df.to_csv(tmp_dir / "wtp_df.csv", index=False)
            results["arms"]["flexibility_wtp_pct"] = {
                "k": len(wtp_df),
                "n_studies": int(wtp_df["study_id"].nunique()),
                "random_effects_dl": asdict(
                    random_effects_dl(wtp_df["effect_size"], wtp_df["std_error"])
                ),
            }

        # 9. Matched Employer-Employee AKM Sorting & Bargaining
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

        # --- Execute R 4.5.1 `metafor::rma.mv` & `fixest::feols` Engine ---
        r_script = REPO_ROOT / "scripts" / "phase_b_multilevel_metafor.R"
        r_json_out = tmp_dir / "r_multilevel_out.json"
        if RSCRIPT_DEFAULT.exists() and r_script.exists():
            proc = subprocess.run(
                [str(RSCRIPT_DEFAULT), str(r_script), str(tmp_dir), str(r_json_out)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"phase_b_multilevel_metafor.R failed (exit {proc.returncode}):\n{proc.stderr}"
                )
            results["multilevel_and_within_study_r"] = json.loads(
                r_json_out.read_text(encoding="utf-8")
            )

    target_out = output_path or (DATA_DIR / "processed" / "phase_b_meta_results.json")
    target_out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(results, indent=2)
    target_out.write_text(payload, encoding="utf-8")
    if also_update_wave3_json:
        (DATA_DIR / "processed" / "wave2_meta_results.json").write_text(payload, encoding="utf-8")
        (DATA_DIR / "processed" / "wave3_meta_results.json").write_text(payload, encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase B multilevel meta-analysis.")
    parser.add_argument("--estimates", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--sync-legacy-json", action="store_true")
    args = parser.parse_args()
    res = run_phase_b_meta(
        estimates_path=args.estimates,
        output_path=args.output,
        also_update_wave3_json=args.sync_legacy_json,
    )
    ml = res.get("multilevel_and_within_study_r", {}).get("log_wage_gap", {})
    print(
        json.dumps(
            {
                "total_estimates": res["total_estimates"],
                "unique_studies": res["unique_studies"],
                "log_wage_k": res["arms"]["log_wage_gap"]["k"],
                "overall_3level": ml.get("overall_3level"),
                "by_tier_post2010_3level": ml.get("by_tier_post2010_3level"),
                "within_study_paired_fe_all": ml.get("within_study_paired_fe", {}).get("all_years"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
