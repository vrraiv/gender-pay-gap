"""Unit tests for gpg schemas, ingestion inventory, Stata conversion tools, R2 config, and meta-analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gpg.config import R2Settings
from gpg.ingest import (
    build_inventory,
    classify_file,
    detect_entrypoints,
    match_inbox_file_to_queue,
    scan_dependencies,
)
from gpg.meta import (
    fat_pet_peese,
    fixed_effects_meta,
    meta_regression_clustered,
    random_effects_dl,
)
from gpg.schema import ManualRetrievalItem, StudyRecord, slugify_id
from gpg.stata_tools import oaxaca_blinder, parse_do_file, rif_quantile


def test_slugify_and_doi_normalization() -> None:
    assert slugify_id("Goldin (2014) - AER!") == "goldin_2014_aer"
    rec = StudyRecord(
        study_id="Blau & Kahn 2017 JEL",
        title="The Gender Wage Gap: Extent, Trends, and Explanations",
        authors=["Francine D. Blau", "Lawrence M. Kahn"],
        year=2017,
        venue="Journal of Economic Literature",
        doi="https://doi.org/10.1257/jel.20160995",
    )
    assert rec.study_id == "blau_kahn_2017_jel"
    assert rec.doi == "10.1257/jel.20160995"


def test_r2_endpoint_normalization() -> None:
    r2 = R2Settings(
        account_id="https://2e3653ecb355bf0867a103c975912300.r2.cloudflarestorage.com",
        access_key_id="ak",
        secret_access_key="sk",
        bucket="gender-pay-gap",
    )
    assert r2.account_id == "2e3653ecb355bf0867a103c975912300"
    assert r2.configured is True
    assert r2.endpoint_url == "https://2e3653ecb355bf0867a103c975912300.r2.cloudflarestorage.com"


def test_inventory_and_dependency_detection(tmp_path: Path) -> None:
    extracted = tmp_path / "extracted"
    (extracted / "code").mkdir(parents=True)
    (extracted / "data").mkdir(parents=True)
    (extracted / "README.md").write_text("Replication instructions", encoding="utf-8")
    do_file = extracted / "code" / "00_master.do"
    do_file.write_text(
        "global controls educ exp\n"
        "keep if age >= 25 & age <= 54\n"
        "ssc install oaxaca\n"
        "quietly: reghdfe lnwage female $controls, absorb(occ firm_id) vce(cluster state)\n"
        "oaxaca lnwage $controls, by(female) pooled\n",
        encoding="utf-8",
    )
    (extracted / "code" / "figures.R").write_text(
        "library(fixest)\nlibrary(ggplot2)\n", encoding="utf-8"
    )
    (extracted / "data" / "sample.dta").write_bytes(b"FAKE_DTA_BYTES")

    entries = build_inventory(extracted)
    assert len(entries) == 4
    roles = {e.relative_path: (e.role, e.language) for e in entries}
    assert roles["code/00_master.do"] == ("code_stata", "stata")
    assert roles["code/figures.R"] == ("code_r", "r")
    assert roles["data/sample.dta"] == ("data_stata", None)
    assert roles["README.md"] == ("documentation", None)

    entrypoints = detect_entrypoints(entries)
    assert "code/00_master.do" in entrypoints

    deps = scan_dependencies(extracted, entries)
    assert "oaxaca" in deps["stata"]
    assert "reghdfe" in deps["stata"]
    assert "fixest" in deps["r"]
    assert classify_file("Makefile") == ("code_build", "make")

    hits = parse_do_file(do_file)
    cmds = [h.command for h in hits]
    assert cmds == ["global", "keep", "reghdfe", "oaxaca"]
    reghdfe_hit = next(h for h in hits if h.command == "reghdfe")
    assert "occ + firm_id" in reghdfe_hit.pyfixest_hint
    assert "state" in reghdfe_hit.pyfixest_hint


def test_oaxaca_blinder_and_rif_quantile() -> None:
    rng = np.random.default_rng(123)
    n = 2000
    female = rng.integers(0, 2, size=n)
    # Men (female=0) have mean educ=14, exp=12; women (female=1) have mean educ=13, exp=10
    educ = 14.0 - 1.0 * female + rng.normal(0.0, 2.0, size=n)
    exp = 12.0 - 2.0 * female + rng.normal(0.0, 3.0, size=n)
    # True DGP: lnw = 2.0 + 0.08*educ + 0.03*exp - 0.15*female + eps
    # True explained (male - female) = 0.08*(1.0) + 0.03*(2.0) = 0.14; true unexplained = 0.15
    lnw = 2.0 + 0.08 * educ + 0.03 * exp - 0.15 * female + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame({"lnw": lnw, "female": female, "educ": educ, "exp": exp})

    for ref in ("pooled", "omega", "group_a", "group_b", "midpoint"):
        res = oaxaca_blinder(
            df,
            outcome="lnw",
            group_col="female",
            covariates=["educ", "exp"],
            group_a_val=0,
            group_b_val=1,
            reference=ref,
        )
        assert res.explained + res.unexplained == pytest.approx(res.raw_diff, abs=1e-10)
        assert sum(res.covariate_explained.values()) == pytest.approx(res.explained, abs=1e-10)
    pooled_res = oaxaca_blinder(
        df,
        outcome="lnw",
        group_col="female",
        covariates=["educ", "exp"],
        group_a_val=0,
        group_b_val=1,
        reference="pooled",
    )
    assert pooled_res.unexplained == pytest.approx(0.15, abs=0.025)
    assert pooled_res.explained == pytest.approx(0.14, abs=0.025)

    # Mean of RIF at any quantile tau equals the sample quantile q_tau
    rif_med = rif_quantile(df["lnw"], 0.5)
    assert float(np.mean(rif_med)) == pytest.approx(float(np.quantile(df["lnw"], 0.5)), abs=1e-3)


def test_meta_estimators_and_fat_pet_peese() -> None:
    y = np.array([-0.15, -0.15, -0.15, -0.15])
    se = np.array([0.02, 0.03, 0.025, 0.04])
    fe = fixed_effects_meta(y, se)
    re = random_effects_dl(y, se)
    assert fe.estimate == pytest.approx(-0.15, abs=1e-8)
    assert re.tau2 == pytest.approx(0.0, abs=1e-8)
    assert re.estimate == pytest.approx(fe.estimate, abs=1e-8)

    y_het = np.array([-0.05, -0.12, -0.22, -0.31, -0.08, -0.19])
    se_het = np.array([0.015, 0.02, 0.018, 0.025, 0.012, 0.022])
    fe_het = fixed_effects_meta(y_het, se_het)
    re_het = random_effects_dl(y_het, se_het)
    assert re_het.tau2 > 0.0
    assert re_het.std_error > fe_het.std_error
    assert re_het.i2_pct > 50.0

    rng = np.random.default_rng(42)
    se_sim = np.linspace(0.01, 0.08, 20)
    y_sim = -0.10 - 2.0 * se_sim + rng.normal(0.0, 0.002, size=20)
    clusters = np.repeat(np.arange(10), 2)
    res = fat_pet_peese(y_sim, se_sim, cluster_ids=clusters)
    assert res.pet_intercept == pytest.approx(-0.10, abs=0.015)
    assert res.fat_slope == pytest.approx(-2.0, abs=0.35)
    assert res.n_clusters == 10

    # Clustered random-effects meta-regression with a binary covariate moderator
    occ_ctrl = np.tile([0.0, 1.0], 10)
    y_mr = -0.20 + 0.08 * occ_ctrl + rng.normal(0.0, 0.005, size=20)
    df_mr = pd.DataFrame(
        {
            "effect_size": y_mr,
            "std_error": np.full(20, 0.01),
            "study_id": [f"s{i}" for i in clusters],
            "controls_occupation": occ_ctrl,
        }
    )
    mr = meta_regression_clustered(df_mr, moderators=["controls_occupation"])
    coef_map = {c.term: c.coef for c in mr.coefficients}
    assert coef_map["_intercept"] == pytest.approx(-0.20, abs=0.01)
    assert coef_map["controls_occupation"] == pytest.approx(0.08, abs=0.01)


def test_inbox_auto_matching(tmp_path: Path) -> None:
    queue = [
        ManualRetrievalItem(
            item_id="goldin_2014_openicpsr",
            kind="replication_package",
            priority="high",
            study_id="goldin_2014",
            title="Replication data for: A Grand Gender Convergence [E112751]",
            source_portal="openICPSR",
            url="https://www.openicpsr.org/openicpsr/project/112751/version/V1/view",
            blocker_reason="Login required",
            target_inbox_filename="goldin_2014_aer.zip",
        ),
        ManualRetrievalItem(
            item_id="kline_walters_2021_ecta",
            kind="journal_supplement",
            priority="medium",
            study_id="kline_walters_2021",
            title="Reasonable Doubt",
            source_portal="Econometric Society",
            url="https://www.econometricsociety.org/sites/default/files/17489_Data_and_Programs.zip",
            blocker_reason="Cloudflare challenge",
            target_inbox_filename="kline_walters_2021.zip",
        ),
        ManualRetrievalItem(
            item_id="ipums_usa_acs",
            kind="dataset",
            priority="high",
            dataset_id="ipums_usa_acs_census",
            title="IPUMS USA ACS",
            source_portal="IPUMS USA",
            url="https://usa.ipums.org/usa/",
            blocker_reason="Account login",
            target_inbox_filename="ipums_usa_acs_2009_2023.parquet",
        ),
    ]
    # Matches unrenamed openICPSR project zip 112751-V1.zip
    f_icpsr = tmp_path / "112751-V1.zip"
    f_icpsr.write_bytes(b"PK")
    m1 = match_inbox_file_to_queue(f_icpsr, queue)
    assert m1 is not None and m1.study_id == "goldin_2014"

    # Matches unrenamed publisher supplement filename 17489_Data_and_Programs.zip
    f_ecta = tmp_path / "17489_Data_and_Programs.zip"
    f_ecta.write_bytes(b"PK")
    m2 = match_inbox_file_to_queue(f_ecta, queue)
    assert m2 is not None and m2.study_id == "kline_walters_2021"

    # Matches IPUMS CSV.gz variant by dataset slug prefix
    f_ipums = tmp_path / "ipums_usa_acs_census_extract.csv.gz"
    f_ipums.write_bytes(b"GZ")
    m3 = match_inbox_file_to_queue(f_ipums, queue)
    assert m3 is not None and m3.dataset_id == "ipums_usa_acs_census"
