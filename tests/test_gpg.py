"""Unit tests for gpg schemas, ingestion inventory, and meta-analysis estimators."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gpg.ingest import build_inventory, classify_file, detect_entrypoints, scan_dependencies
from gpg.meta import fat_pet_peese, fixed_effects_meta, random_effects_dl
from gpg.schema import StudyRecord, slugify_id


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


def test_inventory_and_dependency_detection(tmp_path: Path) -> None:
    extracted = tmp_path / "extracted"
    (extracted / "code").mkdir(parents=True)
    (extracted / "data").mkdir(parents=True)
    (extracted / "README.md").write_text("Replication instructions", encoding="utf-8")
    (extracted / "code" / "00_master.do").write_text(
        "ssc install oaxaca\nreghdfe lnwage female educ, absorb(occ firm_id)\noaxaca lnwage educ, by(female)\n",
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

    # Also check zip classification
    assert classify_file("Makefile") == ("code_build", "make")


def test_meta_estimators_and_fat_pet_peese() -> None:
    # Homogeneous sample: tau2 should be 0 and FE == RE
    y = np.array([-0.15, -0.15, -0.15, -0.15])
    se = np.array([0.02, 0.03, 0.025, 0.04])
    fe = fixed_effects_meta(y, se)
    re = random_effects_dl(y, se)
    assert fe.estimate == pytest.approx(-0.15, abs=1e-8)
    assert re.tau2 == pytest.approx(0.0, abs=1e-8)
    assert re.estimate == pytest.approx(fe.estimate, abs=1e-8)

    # Heterogeneous sample: tau2 > 0 and RE SE > FE SE
    y_het = np.array([-0.05, -0.12, -0.22, -0.31, -0.08, -0.19])
    se_het = np.array([0.015, 0.02, 0.018, 0.025, 0.012, 0.022])
    fe_het = fixed_effects_meta(y_het, se_het)
    re_het = random_effects_dl(y_het, se_het)
    assert re_het.tau2 > 0.0
    assert re_het.std_error > fe_het.std_error
    assert re_het.i2_pct > 50.0

    # Synthetic publication selection: y_i = -0.10 - 2.0 * se_i
    rng = np.random.default_rng(42)
    se_sim = np.linspace(0.01, 0.08, 20)
    y_sim = -0.10 - 2.0 * se_sim + rng.normal(0.0, 0.002, size=20)
    clusters = np.repeat(np.arange(10), 2)
    res = fat_pet_peese(y_sim, se_sim, cluster_ids=clusters)
    assert res.pet_intercept == pytest.approx(-0.10, abs=0.015)
    assert res.fat_slope == pytest.approx(-2.0, abs=0.35)
    assert res.n_clusters == 10
