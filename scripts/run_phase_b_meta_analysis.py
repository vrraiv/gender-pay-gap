# SPDX-License-Identifier: MIT
"""Phase B meta-analysis pipeline (Stage 0 revision).

- Three-level REML pooling (`metafor::rma.mv`) with CR1 and CR2 clustered inference
- Within-study paired counterfactual fixed effects (`fixest::feols`) on identical samples
- Year-cutoff and decade specification curves
- WAAP power diagnostics, FAT-PET-PEESE, and z-caliper diagnostics
- Explicit sensitivity variants: published only, replicated only, project benchmarks included,
  family-mediator specs dropped, legacy tier assignment, and dataset-frame clustering

Headline pools exclude project benchmark rows (study IDs that start with `phase_b_benchmark_`)
because those rows are our own specification grids on public survey frames, not literature.
"""

from __future__ import annotations

import argparse
import json
import re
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
from gpg.schema import EstimateRecord, StudyRecord

RSCRIPT_DEFAULT = Path(r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe")
BENCHMARK_PREFIX = "phase_b_benchmark_"
AUDIT_BENCHMARK_LOG_RATIO = 0.05  # assumed callback log-ratio used only for audit power shares

WAGE_FAMILIES = {"log_wage_gap", "within_occupation_log_wage_gap"}
# Token match (not substring): 'remuneration' must not match 'ratio'.
NON_LEVEL_PAY_PATTERN = r"(?:^|_)(?:did|interaction|treatment|change|slope|ratio|lifecourse_change)(?:_|$)"
EXCLUSIONS_PATH = CATALOG_DIR / "meta_exclusions.json"
FIELD_OF_STUDY_ID = re.compile(r"plus_major|major_idx|major_only|major_fe|_t2b_")
FIELD_OF_STUDY_ANY = re.compile(r"major|field_of_study")
ALL_TIERS = (
    "tier1_unconditional_total_gap",
    "tier2_schooling_and_age_cohort",
    "tier2b_field_of_study",
    "tier3_experience_and_hours_mediators",
    "tier3b_family_mediators_only",
    "tier4_job_and_firm_colliders",
)
STUDY_FRAME_OVERRIDE = {"cook_etal_2021_restud": "uber_drivers"}

DS_FRAME_MAP = {
    "psid": "psid",
    "nlsy79": "nlsy",
    "nlsy97": "nlsy",
    "nls_young_women_men": "nlsy",
    "ipums_cps_asec": "us_cps",
    "cps_morg": "us_cps",
    "ipums_usa_acs_census": "us_census_acs",
    "statscan_lfs_pumf": "canada_lfs",
    "statscan_cis_slid": "canada_slid",
    "eu_silc": "eu_silc",
    "uk_lfs": "uk_lfs",
    "uk_ashe": "uk_ashe",
    "uk_bhps_ukhls": "uk_bhps_ukhls",
    "danish_ida": "danish_registers",
    "denmark_ida": "danish_registers",
    "german_iab_siab_liab": "german_iab",
}


def _clean_valid_se(
    df: pd.DataFrame,
    max_abs_effect: float = 2.5,
    *,
    label: str = "",
    audit: dict[str, Any] | None = None,
    require_sign: bool = True,
) -> pd.DataFrame:
    """Keep rows with a female-minus-male sign, finite effect, and a positive finite std error."""
    sub = df.copy()
    rec: dict[str, int] = {"input_rows": int(len(sub))}
    if sub.empty:
        if audit is not None and label:
            audit[label] = rec
        sub["vi"] = pd.Series(dtype=float)
        return sub
    if require_sign:
        rec["dropped_not_female_minus_male_sign"] = int((~sub["female_minus_male_sign"]).sum())
        sub = sub[sub["female_minus_male_sign"]].copy()
    rec["dropped_missing_std_error"] = int(sub["std_error"].isna().sum())
    sub = sub[np.isfinite(sub["effect_size"]) & sub["std_error"].notna()].copy()
    sub["std_error"] = sub["std_error"].astype(float)
    n_before = len(sub)
    sub = sub[np.isfinite(sub["std_error"]) & (sub["std_error"] > 1e-6)].copy()
    rec["dropped_nonpositive_std_error"] = int(n_before - len(sub))
    n_before = len(sub)
    sub = sub[sub["effect_size"].abs() <= max_abs_effect].copy()
    rec["dropped_out_of_scale"] = int(n_before - len(sub))
    rec["kept_rows"] = int(len(sub))
    sub["vi"] = sub["std_error"] ** 2
    if audit is not None and label:
        audit[label] = rec
    return sub


def assign_conditioning_tier(row: pd.Series, *, family_as_mediator: bool = True) -> str:
    """Assign a wage specification to one of six causal conditioning categories.

    Tiers 1 to 4 follow METHODS.md. Two side categories keep contested controls out of the
    pre-career benchmark: tier2b (undergraduate major conditioning) and tier3b (marital status
    or children without hours or experience). The legacy rule (family and major counted as
    pre-career Tier 2) is retained as a sensitivity column.
    """
    has_job_firm = any(
        bool(row[c])
        for c in ("controls_occupation", "controls_industry", "controls_union", "controls_firm_fe")
    )
    has_exp_hours = any(
        bool(row[c]) for c in ("controls_actual_exp", "controls_tenure", "controls_hours")
    )
    has_family = bool(row["controls_children_marital"])
    has_edu_pot = any(bool(row[c]) for c in ("controls_education", "controls_potential_exp"))
    if has_job_firm:
        return "tier4_job_and_firm_colliders"
    has_field = family_as_mediator and bool(FIELD_OF_STUDY_ID.search(str(row["estimate_id"])))
    if has_exp_hours:
        return "tier3_experience_and_hours_mediators"
    if family_as_mediator and has_family:
        return "tier3b_family_mediators_only"
    if has_field:
        return "tier2b_field_of_study"
    if has_edu_pot or (not family_as_mediator and has_family):
        return "tier2_schooling_and_age_cohort"
    return "tier1_unconditional_total_gap"


def pay_group(pay_concept: str) -> str:
    pc = str(pay_concept).lower()
    if "hour" in pc:
        return "hourly"
    if "week" in pc:
        return "weekly"
    if "annual" in pc or "year" in pc or "cumulative" in pc:
        return "annual"
    if "month" in pc or "daily" in pc or "day" in pc:
        return "monthly_daily"
    return "other"


def assign_dataset_frame(row: pd.Series, study_ds: dict[str, list[str]]) -> str:
    """Heuristic survey-frame label used only for the dataset-clustered sensitivity variants."""
    text = " ".join(
        str(row.get(c, "")) for c in ("estimate_id", "table_ref", "notes", "study_citation")
    ).lower()
    country = str(row.get("country", "")).lower()
    if re.search(r"\bpsid\b", text):
        return "psid"
    if re.search(r"nlsy|nls79|nls97", text):
        return "nlsy"
    if country in {"united states", "usa", "us"}:
        if re.search(r"\b(cps|morg|asec)\b", text):
            return "us_cps"
        if re.search(r"\b(acs|census|ipums usa)\b", text):
            return "us_census_acs"
    if country == "canada" and re.search(r"\blfs\b|statscan|statistics canada", text):
        return "canada_lfs"
    for ds in study_ds.get(row["study_id"], []):
        frame = DS_FRAME_MAP.get(str(ds).lower())
        if frame:
            return frame
    return str(row["study_id"])


def compute_waap_and_caliper(df: pd.DataFrame, ref_effect: float | None = None) -> dict[str, Any]:
    """WAAP (80% power at |ref|/2.8) and z-caliper bunching around |z| = 1.96.

    `ref_effect=None` means the power benchmark is undefined (for example, PET does not reject
    zero), so only the caliper counts are reported. The WAAP standard error is suppressed when
    fewer than five rows are adequately powered.
    """
    if len(df) < 3:
        return {}
    y = df["effect_size"].to_numpy(dtype=float)
    se = df["std_error"].to_numpy(dtype=float)
    z_abs = np.abs(y / se)
    just_below = int(np.sum((z_abs >= 1.40) & (z_abs < 1.96)))
    just_above = int(np.sum((z_abs >= 1.96) & (z_abs < 2.58)))
    caliper = {
        "z_caliper_140_to_196": just_below,
        "z_caliper_196_to_258": just_above,
        "z_caliper_share_just_significant": (
            round(just_above / (just_below + just_above), 4)
            if (just_below + just_above) > 0
            else None
        ),
    }
    if ref_effect is None:
        return {
            "k_total": int(len(df)),
            "waap_estimate": None,
            "note": "Power benchmark undefined: PET does not reject zero at 10 per cent.",
            **caliper,
        }
    benchmark = float(ref_effect)
    se_cutoff = abs(benchmark) / 2.8
    powered_mask = se <= se_cutoff
    k_powered = int(np.sum(powered_mask))
    waap_est = None
    waap_se = None
    if k_powered >= 2 and se_cutoff > 1e-6:
        w_p = 1.0 / (se[powered_mask] ** 2)
        y_p = y[powered_mask]
        waap_est = float(np.sum(w_p * y_p) / np.sum(w_p))
        if k_powered >= 5:
            resid_p = y_p - waap_est
            s2_uwls = float(np.sum(w_p * (resid_p**2)) / (k_powered - 1))
            waap_se = float(np.sqrt(s2_uwls / np.sum(w_p)))
    return {
        "k_total": int(len(df)),
        "benchmark_effect_for_power": round(benchmark, 6),
        "se_80pct_power_threshold": round(se_cutoff, 6),
        "k_adequately_powered": k_powered,
        "share_adequately_powered": round(k_powered / len(df), 4),
        "waap_estimate": round(waap_est, 6) if waap_est is not None else None,
        "waap_se": round(waap_se, 6) if waap_se is not None else None,
        "waap_se_note": None if waap_se is not None else "suppressed: fewer than five powered rows",
        **caliper,
    }


def leave_one_study_out(df: pd.DataFrame) -> dict[str, Any]:
    """Range of the fixed-effect and PEESE estimates when each study is dropped in turn."""
    w_all = 1.0 / (df["std_error"] ** 2)
    total_w = float(w_all.sum())
    rows = []
    for sid, g in df.groupby("study_id"):
        rest = df[df["study_id"] != sid]
        if len(rest) < 5 or rest["study_id"].nunique() < 3:
            continue
        fe = fixed_effects_meta(rest["effect_size"], rest["std_error"]).estimate
        fp = fat_pet_peese(rest["effect_size"], rest["std_error"], rest["study_id"])
        rows.append(
            {
                "study_id": sid,
                "weight_share": round(float(w_all.loc[g.index].sum() / total_w), 4),
                "fe_without": round(float(fe), 4),
                "peese_without": round(float(fp.peese_intercept), 4),
            }
        )
    rows.sort(key=lambda r: -r["weight_share"])
    return {
        "fe_range": [min(r["fe_without"] for r in rows), max(r["fe_without"] for r in rows)],
        "peese_range": [min(r["peese_without"] for r in rows), max(r["peese_without"] for r in rows)],
        "top_weight_studies": rows[:6],
    }


def _bench(fp: Any) -> float | None:
    """Conditional PET-PEESE benchmark: PEESE if PET rejects at 10 per cent, else undefined."""
    return float(fp.peese_intercept) if fp.pet_pvalue < 0.10 else None


def _policy_clean(sub: pd.DataFrame, max_abs: float, label: str, audit: dict[str, Any]) -> pd.DataFrame:
    """Clean a policy arm: drop non-log scales, identical repeats, and published twins."""
    d = _clean_valid_se(sub, max_abs, label=label, audit=audit)
    if d.empty:
        return d
    n0 = len(d)
    d = d[~d["pay_concept"].str.lower().str.contains(r"(?:^|_)ratio(?:_|$)", na=False)].copy()
    audit[label]["dropped_non_log_scale_ratio"] = int(n0 - len(d))
    n1 = len(d)
    # Among identical repeats keep the larger standard error (the more conservative row).
    d = d.sort_values("std_error", ascending=False).drop_duplicates(
        subset=["study_id", "source_type", "sample_size", "effect_size"], keep="first"
    )
    audit[label]["dropped_identical_repeats"] = int(n1 - len(d))
    n2 = len(d)
    keep = []
    rep = d[d["source_type"] == "replicated_original"]
    for _, r in d.iterrows():
        if r["source_type"] == "published":
            twin = rep[
                (rep["study_id"] == r["study_id"])
                & (rep["pay_concept"] == r["pay_concept"])
                & ((rep["effect_size"] - r["effect_size"]).abs() <= 0.002)
            ]
            if len(twin):
                continue
        keep.append(r.name)
    d = d.loc[keep].copy()
    audit[label]["dropped_published_twins_of_replications"] = int(n2 - len(d))
    audit[label]["kept_rows"] = int(len(d))
    return d


def _unweighted_tier_table(d: pd.DataFrame) -> dict[str, Any]:
    """Unweighted tier summaries that do not need a standard error."""
    out: dict[str, Any] = {}
    for win, cut in ("all", -np.inf), ("post2010", 2010.0):
        sw = d[d["mid_year"] >= cut]
        res: dict[str, Any] = {}
        for tn in ALL_TIERS:
            st = sw[sw["conditioning_tier"] == tn]
            if len(st) == 0:
                continue
            study_means = st.groupby("study_id")["effect_size"].mean()
            res[tn] = {
                "k": int(len(st)),
                "n_studies": int(st["study_id"].nunique()),
                "row_mean": round(float(st["effect_size"].mean()), 4),
                "row_median": round(float(st["effect_size"].median()), 4),
                "mean_of_study_means": round(float(study_means.mean()), 4),
            }
        out[win] = res
    return out


def _safe_fat(sub: pd.DataFrame) -> dict[str, Any] | None:
    if len(sub) < 5:
        return None
    return asdict(fat_pet_peese(sub["effect_size"], sub["std_error"], sub["study_id"]))


def run_phase_b_meta(
    estimates_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    est_file = estimates_path or (CATALOG_DIR / "estimates.jsonl")
    records = read_jsonl(est_file, EstimateRecord)
    studies = {s.study_id: s for s in read_jsonl(CATALOG_DIR / "studies.jsonl", StudyRecord)}
    study_ds = {sid: list(s.primary_datasets) for sid, s in studies.items()}
    df_all = pd.DataFrame([r.model_dump(exclude={"provenance"}) for r in records])
    audit: dict[str, Any] = {}
    df_all["is_benchmark"] = df_all["study_id"].str.startswith(BENCHMARK_PREFIX)
    excl = json.loads(EXCLUSIONS_PATH.read_text(encoding="utf-8")) if EXCLUSIONS_PATH.exists() else []
    excl_ids = {e["estimate_id"] for e in excl if "estimate_id" in e}
    excl_regex = [re.compile(e["estimate_id_regex"]) for e in excl if "estimate_id_regex" in e]
    hit_regex = df_all["estimate_id"].map(lambda x: any(rx.search(x) for rx in excl_regex))
    n_catalogue_rows = len(df_all)
    by_source_catalogue = dict(Counter(df_all["source_type"]).most_common())
    excluded_now = df_all[df_all["estimate_id"].isin(excl_ids) | hit_regex]["estimate_id"]
    audit["explicit_exclusions"] = {
        "registry": "catalog/meta_exclusions.json",
        "estimate_ids_excluded": sorted(excluded_now.tolist()),
    }
    df_all = df_all[~(df_all["estimate_id"].isin(excl_ids) | hit_regex)].copy()
    implied_sd = df_all["std_error"] * np.sqrt(df_all["sample_size"].where(df_all["sample_size"] > 0))
    suspicious = df_all[(implied_sd < 0.05) & ~df_all["estimand_family"].isin({"audit_callback_ratio"})]
    audit["implausible_precision_audit_only"] = {
        "rule": "std_error * sqrt(sample_size) < 0.05; listed for review, not dropped",
        "count": int(len(suspicious)),
        "estimate_ids": sorted(suspicious["estimate_id"].tolist())[:60],
    }
    df = df_all[~df_all["is_benchmark"]].copy()  # literature rows only
    results: dict[str, Any] = {
        "catalogue_estimates": n_catalogue_rows,
        "catalogue_by_source_type": by_source_catalogue,
        "estimates_after_explicit_exclusions": len(df_all),
        "total_estimates": len(df_all),
        "literature_estimates": len(df),
        "project_benchmark_estimates": int(df_all["is_benchmark"].sum()),
        "unique_studies": int(df_all["study_id"].nunique()),
        "unique_literature_studies": int(df["study_id"].nunique()),
        "by_estimand_family": dict(Counter(df_all["estimand_family"]).most_common()),
        "by_source_type": dict(Counter(df_all["source_type"]).most_common()),
        "assumptions": {
            "audit_power_benchmark_log_ratio": AUDIT_BENCHMARK_LOG_RATIO,
            "benchmark_study_prefix": BENCHMARK_PREFIX,
            "family_controls_tier": "tier3b (family-only specifications); legacy tier2 retained as sensitivity",
            "field_of_study_tier": "tier2b (owner decision pending); any-tier drop variant in R",
            "min_clusters_for_robust_variance": 3,
        },
        "arms": {},
        "input_audit": audit,
    }

    with tempfile.TemporaryDirectory(prefix="gpg_phase_b_meta_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # --- 1. Observational and replicated log wage gaps (level gaps only) ---
        wage_in = df_all[df_all["estimand_family"].isin(WAGE_FAMILIES)]
        wage_df = _clean_valid_se(wage_in, 1.5, label="log_wage_gap_all_rows", audit=audit)
        is_level = ~wage_df["pay_concept"].str.lower().str.contains(NON_LEVEL_PAY_PATTERN, na=False)
        is_offer = wage_df["pay_concept"].str.lower().str.contains("offer", na=False)
        audit["log_wage_gap_all_rows"]["dropped_non_level_pay_concept"] = int((~is_level).sum())
        audit["log_wage_gap_all_rows"]["moved_to_offer_gap_arm"] = int(is_offer.sum())
        offer_df = wage_df[is_offer & is_level].copy()
        wage_all = wage_df[is_level & ~is_offer].copy()
        n_missing_year = int(wage_all["year_start"].isna().sum())
        audit["log_wage_gap_all_rows"]["dropped_missing_year"] = n_missing_year
        wage_all = wage_all.dropna(subset=["year_start"]).copy()

        ye = wage_all["year_end"].fillna(wage_all["year_start"]).astype(float)
        mid_yr = 0.5 * (wage_all["year_start"].astype(float) + ye)
        wage_all["mid_year"] = mid_yr
        wage_all["decade_post_2000"] = (mid_yr - 2000.0) / 10.0
        wage_all["is_hourly_pay"] = (
            wage_all["pay_concept"].str.lower().str.contains("hour", na=False)
        ).astype(float)
        wage_all["is_replicated"] = (wage_all["source_type"] != "published").astype(float)
        wage_all["is_canada"] = (wage_all["country"].str.lower() == "canada").astype(float)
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
            wage_all[bm] = wage_all[bm].astype(float)
        wage_all["conditioning_tier"] = wage_all.apply(assign_conditioning_tier, axis=1)
        wage_all["conditioning_tier_legacy"] = wage_all.apply(
            lambda r: assign_conditioning_tier(r, family_as_mediator=False), axis=1
        )
        wage_all["pay_group"] = wage_all["pay_concept"].map(pay_group)
        wage_all["period"] = (np.floor(wage_all["mid_year"] / 2.0) * 2).astype(int)
        base_cell = (
            wage_all["study_id"]
            + "|"
            + wage_all["country"].astype(str)
            + "|"
            + wage_all["period"].astype(str)
            + "|"
            + wage_all["pay_group"]
        )
        wage_all["cell_loose"] = base_cell
        has_n = wage_all["sample_size"].notna() & (wage_all["sample_size"] > 0)
        wage_all["cell_strict"] = np.where(
            has_n, base_cell + "|N" + wage_all["sample_size"].fillna(0).astype(int).astype(str), None
        )
        row_frame = wage_all.apply(lambda r: assign_dataset_frame(r, study_ds), axis=1)
        wage_all["dataset_frame_row"] = row_frame
        wage_all["has_field_of_study"] = wage_all["estimate_id"].map(
            lambda x: bool(FIELD_OF_STUDY_ANY.search(str(x)))
        )
        wage_all["dataset_frame"] = row_frame.groupby(wage_all["study_id"]).transform(
            lambda s: s.mode().sort_values().iloc[0]
        )
        for sid_o, frame_o in STUDY_FRAME_OVERRIDE.items():
            wage_all.loc[wage_all["study_id"] == sid_o, "dataset_frame"] = frame_o
        wage_all.to_csv(tmp_dir / "wage_lvl.csv", index=False)
        wage_lit = wage_all[~wage_all["is_benchmark"]].copy()

        fe_w = fixed_effects_meta(wage_lit["effect_size"], wage_lit["std_error"])
        re_w = random_effects_dl(wage_lit["effect_size"], wage_lit["std_error"])
        fp_w = fat_pet_peese(
            wage_lit["effect_size"], wage_lit["std_error"], cluster_ids=wage_lit["study_id"]
        )
        pub_w = wage_lit[wage_lit["source_type"] == "published"]
        rep_w = wage_lit[wage_lit["source_type"] != "published"]
        mod_list = [
            "is_hourly_pay",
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
            "decade_post_2000",
            "is_canada",
            "is_replicated",
        ]
        mr_wage = meta_regression_clustered(wage_lit, moderators=mod_list, cluster_col="study_id")
        by_tier_all: dict[str, Any] = {}
        by_tier_2010: dict[str, Any] = {}
        for tname in ALL_TIERS:
            sub_t = wage_lit[wage_lit["conditioning_tier"] == tname]
            if len(sub_t) >= 2:
                by_tier_all[tname] = asdict(
                    random_effects_dl(sub_t["effect_size"], sub_t["std_error"])
                )
            sub_m = sub_t[sub_t["mid_year"] >= 2010.0]
            if len(sub_m) >= 2:
                by_tier_2010[tname] = asdict(
                    random_effects_dl(sub_m["effect_size"], sub_m["std_error"])
                )
        nose = df[df["estimand_family"].isin(WAGE_FAMILIES) & df["female_minus_male_sign"]].copy()
        pcl = nose["pay_concept"].str.lower()
        nose = nose[
            ~pcl.str.contains(NON_LEVEL_PAY_PATTERN, na=False)
            & ~pcl.str.contains("offer", na=False)
            & nose["year_start"].notna()
            & (nose["effect_size"].abs() <= 1.5)
        ].copy()
        nose["mid_year"] = 0.5 * (
            nose["year_start"].astype(float)
            + nose["year_end"].fillna(nose["year_start"]).astype(float)
        )
        for bm in bool_mods:
            nose[bm] = nose[bm].astype(float)
        nose["conditioning_tier"] = nose.apply(assign_conditioning_tier, axis=1)
        has_se = nose["std_error"].notna() & (nose["std_error"] > 1e-6)
        missing_se_sensitivity = {
            "rows_all": int(len(nose)),
            "rows_with_std_error": int(has_se.sum()),
            "studies_all": int(nose["study_id"].nunique()),
            "studies_with_std_error": int(nose.loc[has_se, "study_id"].nunique()),
            "unweighted_all_rows": _unweighted_tier_table(nose),
            "unweighted_rows_with_std_error": _unweighted_tier_table(nose[has_se]),
            "unweighted_published_all_rows": _unweighted_tier_table(
                nose[nose["source_type"] == "published"]
            ),
            "unweighted_published_with_std_error": _unweighted_tier_table(
                nose[(nose["source_type"] == "published") & has_se]
            ),
        }
        results["arms"]["log_wage_gap"] = {
            "missing_std_error_sensitivity": missing_se_sensitivity,
            "leave_one_study_out": leave_one_study_out(wage_lit),
            "k": len(wage_lit),
            "n_studies": int(wage_lit["study_id"].nunique()),
            "k_with_project_benchmarks": len(wage_all),
            "tier_counts": dict(Counter(wage_lit["conditioning_tier"])),
            "tier_counts_legacy": dict(Counter(wage_lit["conditioning_tier_legacy"])),
            "by_conditioning_tier_all_years": by_tier_all,
            "by_conditioning_tier_post2010": by_tier_2010,
            "fixed_effects": asdict(fe_w),
            "random_effects_dl": asdict(re_w),
            "fat_pet_peese_all": asdict(fp_w),
            "waap_and_caliper_all": compute_waap_and_caliper(wage_lit, _bench(fp_w)),
            "published_subset_re": asdict(random_effects_dl(pub_w["effect_size"], pub_w["std_error"]))
            if len(pub_w) >= 2
            else None,
            "published_subset_fat_pet_peese": _safe_fat(pub_w),
            "published_waap_and_caliper": compute_waap_and_caliper(pub_w, _bench(fp_w))
            if len(pub_w) >= 5
            else None,
            "replicated_subset_re": asdict(random_effects_dl(rep_w["effect_size"], rep_w["std_error"]))
            if len(rep_w) >= 2
            else None,
            "replicated_waap_and_caliper": compute_waap_and_caliper(rep_w, _bench(fp_w))
            if len(rep_w) >= 5
            else None,
            "meta_regression": asdict(mr_wage),
        }

        # --- 2. Event-study child penalties ---
        cp_df = _clean_valid_se(
            df[df["estimand_family"] == "child_penalty_pct"],
            1.2,
            label="child_penalty_pct",
            audit=audit,
        )
        pc_l = cp_df["pay_concept"].str.lower()
        is_earn = pc_l.str.contains("earn|income|wage", na=False) & ~pc_l.str.contains(
            "grandparent|participation|extensive|employment_probability|maternal_drop", na=False
        )
        audit["child_penalty_pct"]["dropped_non_earnings_outcomes"] = int((~is_earn).sum())
        cp_lvl = cp_df[
            is_earn & ~pc_l.str.contains("rd_|iv_|policy|slope|norm", na=False)
        ].copy()
        audit["child_penalty_pct"]["kept_rows"] = int(len(cp_lvl))
        nordic = {"denmark", "sweden", "norway", "finland", "iceland"}
        anglo = {"united states", "canada", "united kingdom", "australia", "new zealand", "ireland"}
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
        results["arms"]["child_penalty_pct"] = {
            "k": len(cp_lvl),
            "n_studies": int(cp_lvl["study_id"].nunique()),
            "random_effects_dl": asdict(re_cp),
            "fat_pet_peese": asdict(fp_cp),
            "waap_and_caliper": compute_waap_and_caliper(cp_lvl, _bench(fp_cp)),
            "by_welfare_regime": {
                str(rn): asdict(random_effects_dl(g["effect_size"], g["std_error"]))
                for rn, g in cp_lvl.groupby("regime")
                if len(g) >= 2
            },
        }

        # --- 3. Hiring correspondence audits ---
        aud_df = _clean_valid_se(
            df[df["estimand_family"] == "audit_callback_ratio"],
            2.0,
            label="audit_callback_ratio",
            audit=audit,
        )
        aud_df.to_csv(tmp_dir / "aud_df.csv", index=False)
        fp_aud = fat_pet_peese(aud_df["effect_size"], aud_df["std_error"], aud_df["study_id"])
        aud_mid = 0.5 * (
            aud_df["year_start"].fillna(aud_df["year_end"]).astype(float)
            + aud_df["year_end"].fillna(aud_df["year_start"]).astype(float)
        )
        aud_df["decade_post_2000"] = (aud_mid - 2000.0) / 10.0
        aud_df["is_male_typed"] = (
            aud_df["notes"].str.lower().str.contains("male-typed|male-dominated", na=False)
        ).astype(float)
        aud_df["is_female_typed"] = (
            aud_df["notes"].str.lower().str.contains("female-typed|female-dominated", na=False)
        ).astype(float)
        aud_reg = aud_df.dropna(subset=["decade_post_2000"])
        results["arms"]["audit_callback_ratio"] = {
            "k": len(aud_df),
            "n_studies": int(aud_df["study_id"].nunique()),
            "random_effects_dl": asdict(random_effects_dl(aud_df["effect_size"], aud_df["std_error"])),
            "fat_pet_peese": asdict(fp_aud),
            "waap_and_caliper": compute_waap_and_caliper(aud_df, AUDIT_BENCHMARK_LOG_RATIO),
            "meta_regression": asdict(
                meta_regression_clustered(
                    aud_reg,
                    moderators=["decade_post_2000", "is_male_typed", "is_female_typed"],
                    cluster_col="study_id",
                )
            ),
        }

        # --- 4. Unconditional quantile log wage gaps ---
        q_in = df[
            df["estimand_family"].str.startswith("quantile_log_wage_gap", na=False)
            | (
                (df["estimand_family"] == "log_wage_gap")
                & df["pay_concept"].str.lower().str.contains("rif|p10|p50|p90|p99", na=False)
            )
        ]
        q_df = _clean_valid_se(q_in, 1.5, label="quantile_log_wage_gap", audit=audit)
        q_bins: dict[str, Any] = {}
        q_rows: list[pd.DataFrame] = []
        q_map = {"10": "p10_bottom", "50": "p50_median", "90": "p90_top", "99": "p99_top1pct"}
        tok = re.compile(r"(?:^|[_\s])p(10|50|90|99)(?:[_\s]|$)")

        def _q_bin(r: pd.Series) -> str | None:
            for field in ("estimand_family", "estimate_id", "pay_concept"):
                hits = {m for m in tok.findall(str(r[field]).lower())}
                if len(hits) == 1:
                    return q_map[hits.pop()]
                if len(hits) > 1:
                    return "ambiguous"
            low = str(r["notes"]).lower()
            hits = set(tok.findall(low))
            if "median" in low and not hits:
                hits = {"50"}
            if len(hits) == 1:
                return q_map[hits.pop()]
            return "ambiguous" if len(hits) > 1 else None

        q_df = q_df.copy()
        q_df["q_bin"] = q_df.apply(_q_bin, axis=1)
        audit["quantile_log_wage_gap"]["rows_matching_no_bin"] = int(q_df["q_bin"].isna().sum())
        audit["quantile_log_wage_gap"]["rows_matching_several_bins"] = int((q_df["q_bin"] == "ambiguous").sum())
        for lab in q_map.values():
            sub_q = q_df[q_df["q_bin"] == lab].copy()
            if len(sub_q) >= 2:
                q_bins[lab] = asdict(random_effects_dl(sub_q["effect_size"], sub_q["std_error"]))
                q_rows.append(sub_q)
        if q_rows:
            pd.concat(q_rows, ignore_index=True).to_csv(tmp_dir / "quantiles.csv", index=False)
        results["arms"]["quantile_glass_ceiling"] = {
            "k_total_quantile_rows": len(q_df),
            "n_studies": int(q_df["study_id"].nunique()) if len(q_df) else 0,
            "by_quantile": q_bins,
            "note": "Each row enters at most one bin; ambiguous or unmatched rows are counted in input_audit.",
        }

        # --- 5. Pay transparency DiD (gender-gap effects only) ---
        pt_fams = {"pay_transparency_did_log_gap", "transparency_did_log_gap_change"}
        pt_df = _policy_clean(
            df[df["estimand_family"].isin(pt_fams)], 0.5, "pay_transparency_did", audit
        )
        if len(pt_df) >= 3:
            pt_df.to_csv(tmp_dir / "pt_df.csv", index=False)
            fp_pt = fat_pet_peese(pt_df["effect_size"], pt_df["std_error"], pt_df["study_id"])
            results["arms"]["pay_transparency_did"] = {
                "k": len(pt_df),
                "n_studies": int(pt_df["study_id"].nunique()),
                "studies": sorted(pt_df["study_id"].unique().tolist()),
                "random_effects_dl": asdict(random_effects_dl(pt_df["effect_size"], pt_df["std_error"])),
                "fat_pet_peese": asdict(fp_pt),
                "waap_and_caliper": compute_waap_and_caliper(pt_df, _bench(fp_pt)),
            }

        # --- 6. Salary-history ban DiD ---
        shb_df = _policy_clean(
            df[df["estimand_family"] == "salary_history_ban_did_log_gap"],
            0.5,
            "salary_history_ban_did",
            audit,
        )
        if len(shb_df) >= 3:
            shb_df.to_csv(tmp_dir / "shb_df.csv", index=False)
            fp_shb = fat_pet_peese(shb_df["effect_size"], shb_df["std_error"], shb_df["study_id"])
            results["arms"]["salary_history_ban_did"] = {
                "k": len(shb_df),
                "n_studies": int(shb_df["study_id"].nunique()),
                "studies": sorted(shb_df["study_id"].unique().tolist()),
                "random_effects_dl": asdict(
                    random_effects_dl(shb_df["effect_size"], shb_df["std_error"])
                ),
                "fat_pet_peese": asdict(fp_shb),
                "waap_and_caliper": compute_waap_and_caliper(shb_df, _bench(fp_shb)),
            }

        # --- 7. Equal Pay Act DiD (single study) and minimum-wage rows (no SEs) ---
        epa_df = _policy_clean(
            df[df["estimand_family"].isin({"equal_pay_act_did_log_gap", "policy_did_log_gap_change"})],
            0.8,
            "equal_pay_act_did_single_study",
            audit,
        )
        if len(epa_df) >= 3:
            epa_df.to_csv(tmp_dir / "epa_df.csv", index=False)
        mw_rows = df[df["estimand_family"] == "minimum_wage_did_log_gap"]
        results["arms"]["equal_pay_act_did_single_study"] = {
            "k": len(epa_df),
            "n_studies": int(epa_df["study_id"].nunique()) if len(epa_df) else 0,
            "studies": sorted(epa_df["study_id"].unique().tolist()) if len(epa_df) else [],
            "note": (
                "One study cluster: pooled mean is descriptive and carries no cross-study "
                "inference. Published twins of replicated coefficients and identical repeats "
                "are dropped."
            ),
            "random_effects_dl": asdict(random_effects_dl(epa_df["effect_size"], epa_df["std_error"]))
            if len(epa_df) >= 2
            else None,
            "minimum_wage_rows_without_std_error": int(mw_rows["std_error"].isna().sum()),
            "minimum_wage_rows_total": int(len(mw_rows)),
        }

        # --- 8. Gender difference in willingness to pay (gender-difference rows only) ---
        wtp_in = df[df["estimand_family"].isin({"workplace_amenity_wtp_pct", "wtp_flexibility_pct"})]
        wtp_df = _clean_valid_se(wtp_in, 1.0, label="flexibility_wtp_pct", audit=audit)
        if len(wtp_df) >= 3:
            wtp_df.to_csv(tmp_dir / "wtp_df.csv", index=False)
            results["arms"]["flexibility_wtp_pct"] = {
                "k": len(wtp_df),
                "n_studies": int(wtp_df["study_id"].nunique()),
                "studies": sorted(wtp_df["study_id"].unique().tolist()),
                "random_effects_dl": asdict(
                    random_effects_dl(wtp_df["effect_size"], wtp_df["std_error"])
                ),
            }

        # --- 9. Salary offer and asking gaps (randomized and platform offers) ---
        offer_extra = _clean_valid_se(
            df[
                (df["estimand_family"] == "offer_wage_gap")
                & df["pay_concept"].str.lower().str.contains("log", na=False)
            ],
            1.0,
            label="offer_wage_gap_family",
            audit=audit,
        )
        offer_df = pd.concat([offer_df, offer_extra], ignore_index=True)
        offer_df = offer_df.drop_duplicates(subset=["estimate_id"])
        if len(offer_df) >= 3:
            offer_df.to_csv(tmp_dir / "offer_df.csv", index=False)
            results["arms"]["offer_salary_gap"] = {
                "k": len(offer_df),
                "n_studies": int(offer_df["study_id"].nunique()),
                "studies": sorted(offer_df["study_id"].unique().tolist()),
                "random_effects_dl": asdict(
                    random_effects_dl(offer_df["effect_size"], offer_df["std_error"])
                ),
            }

        # --- 10. AKM sorting and bargaining (descriptive) ---
        akm_sort = df[df["estimand_family"] == "firm_sorting_log_pts"]
        akm_barg = df[df["estimand_family"] == "firm_bargaining_log_pts"]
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

        # --- R 4.5.1 multilevel engine ---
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
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase B multilevel meta-analysis.")
    parser.add_argument("--estimates", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    res = run_phase_b_meta(
        estimates_path=args.estimates,
        output_path=args.output,
    )
    ml = res.get("multilevel_and_within_study_r", {}).get("log_wage_gap", {})
    print(
        json.dumps(
            {
                "total_estimates": res["total_estimates"],
                "literature_estimates": res["literature_estimates"],
                "unique_literature_studies": res["unique_literature_studies"],
                "log_wage_k": res["arms"]["log_wage_gap"]["k"],
                "overall_3level": ml.get("overall_3level"),
                "by_tier_post2010_3level": ml.get("by_tier_post2010_3level"),
                "strict_identical_sample_all_years": ml.get("within_study_paired_fe", {})
                .get("strict_identical_sample", {})
                .get("all_years"),
                "input_audit": res["input_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
