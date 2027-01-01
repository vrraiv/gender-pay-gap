"""Automated downloaders for openly accessible public microdata and benchmark panels."""

from __future__ import annotations

import contextlib
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from gpg.paths import DATA_DIR

HEADERS = {
    "User-Agent": "gender-pay-gap-meta-analysis/0.1 (academic research; https://github.com/vrraiv/gender-pay-gap)"
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _stream_get(client: httpx.Client, url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024:
        return dest.stat().st_size
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url, follow_redirects=True) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as out:
            for chunk in resp.iter_bytes(chunk_size=524_288):
                out.write(chunk)
    tmp.replace(dest)
    return dest.stat().st_size


def _write_raw_manifest(
    dataset_id: str, source_url: str, files: list[Path], notes: str = ""
) -> Path:
    ds_dir = DATA_DIR / "raw" / dataset_id
    ds_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset_id": dataset_id,
        "source_url": source_url,
        "retrieved_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(files),
        "total_bytes": sum(f.stat().st_size for f in files if f.exists()),
        "notes": notes,
        "files": [
            {
                "filename": f.name,
                "size_bytes": f.stat().st_size,
                "sha256": _sha256(f),
            }
            for f in files
            if f.exists()
        ],
    }
    mpath = ds_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mpath


def fetch_uk_gpg_employer_panel(
    years: list[int] | None = None,
) -> dict[str, Any]:
    """Download all annual UK Government Gender Pay Gap employer-level CSVs (2017-2025)."""
    target_years = years or list(range(2017, 2026))
    ds_dir = DATA_DIR / "raw" / "uk_gpg_reporting_service"
    downloaded: list[Path] = []
    with httpx.Client(headers=HEADERS, timeout=90.0) as client:
        for yr in target_years:
            url = f"https://gender-pay-gap.service.gov.uk/viewing/download-data/{yr}"
            dest = ds_dir / f"uk_gpg_{yr}_{yr + 1}.csv"
            try:
                size = _stream_get(client, url, dest)
                if size > 500:
                    downloaded.append(dest)
                else:
                    dest.unlink(missing_ok=True)
            except httpx.HTTPError:
                dest.unlink(missing_ok=True)
    _write_raw_manifest(
        "uk_gpg_reporting_service",
        "https://gender-pay-gap.service.gov.uk/viewing/download",
        downloaded,
        notes="Annual employer-level mandatory UK gender pay and bonus gap filings (250+ employees).",
    )
    return {
        "dataset_id": "uk_gpg_reporting_service",
        "files": len(downloaded),
        "bytes": sum(p.stat().st_size for p in downloaded),
    }


def fetch_nber_cps_morg(
    years: list[int] | None = None,
) -> dict[str, Any]:
    """Download NBER CPS Outgoing Rotation Group (MORG) annual Stata .dta microdata waves."""
    # Default benchmark + modern panel waves covering every 5th year 1979-2014 plus annual 2015-2023
    target_years = years or [
        1979,
        1980,
        1985,
        1990,
        1995,
        2000,
        2005,
        2010,
        2015,
        2016,
        2017,
        2018,
        2019,
        2020,
        2021,
        2022,
        2023,
    ]
    ds_dir = DATA_DIR / "raw" / "cps_morg"
    downloaded: list[Path] = []
    with httpx.Client(headers=HEADERS, timeout=180.0) as client:
        for yr in target_years:
            yy = f"{yr % 100:02d}"
            url = f"https://data.nber.org/morg/annual/morg{yy}.dta"
            dest = ds_dir / f"morg{yr}.dta"
            try:
                size = _stream_get(client, url, dest)
                if size > 10_000:
                    downloaded.append(dest)
            except httpx.HTTPError:
                dest.unlink(missing_ok=True)
    _write_raw_manifest(
        "cps_morg",
        "https://data.nber.org/morg/annual/",
        downloaded,
        notes="NBER Current Population Survey Merged Outgoing Rotation Groups individual wage microdata.",
    )
    return {
        "dataset_id": "cps_morg",
        "files": len(downloaded),
        "bytes": sum(p.stat().st_size for p in downloaded),
    }


def fetch_world_bank_and_oecd_benchmarks() -> dict[str, Any]:
    """Download cross-national OECD and World Bank gender employment/earnings benchmark series."""
    wb_dir = DATA_DIR / "raw" / "world_bank_gender_stats"
    wb_dir.mkdir(parents=True, exist_ok=True)
    indicators = [
        "SL.TLF.CACT.FE.ZS",  # Female labor force participation
        "SL.TLF.CACT.FM.ZS",  # Ratio of female to male LFPR
        "SG.GEN.PARL.ZS",
        "SE.TER.CUAT.BA.FE.ZS",
    ]
    wb_files: list[Path] = []
    with httpx.Client(headers=HEADERS, timeout=60.0) as client:
        for ind in indicators:
            url = f"https://api.worldbank.org/v2/country/all/indicator/{ind}?format=json&per_page=20000"
            dest = wb_dir / f"{ind}.json"
            try:
                _stream_get(client, url, dest)
                wb_files.append(dest)
            except httpx.HTTPError:
                pass
    _write_raw_manifest(
        "world_bank_gender_stats",
        "https://api.worldbank.org/v2/",
        wb_files,
        notes="World Bank Gender Statistics cross-country LFPR and educational attainment series.",
    )

    # Also ensure Child Penalty Atlas in data/raw/child_penalty_atlas has a manifest
    cpa_dir = DATA_DIR / "raw" / "child_penalty_atlas"
    cpa_zip = cpa_dir / "childpenaltyatlas_export.zip"
    if not cpa_zip.exists():
        with (
            httpx.Client(headers=HEADERS, timeout=90.0) as client,
            contextlib.suppress(httpx.HTTPError),
        ):
            _stream_get(client, "https://childpenaltyatlas.org/api/export/csv", cpa_zip)
    cpa_files = [p for p in cpa_dir.glob("*") if p.is_file() and p.name != "manifest.json"]
    if cpa_files:
        _write_raw_manifest(
            "child_penalty_atlas",
            "https://childpenaltyatlas.org/api/export/csv",
            cpa_files,
            notes="134-country harmonized event-study child penalty estimates (Kleven, Landais & Leite-Mariante 2025).",
        )

    return {
        "world_bank_files": len(wb_files),
        "child_penalty_atlas_files": len(cpa_files),
    }
