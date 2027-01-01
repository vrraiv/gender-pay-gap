"""Pydantic data models for studies, replication packages, datasets, and estimates."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def slugify_id(value: str) -> str:
    """Normalize an identifier into a clean lowercase ASCII slug."""
    cleaned = re.sub(r"[^a-z0-9_]+", "_", value.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        raise ValueError("Identifier cannot be empty after normalization")
    return cleaned


ReplicationTier = Literal[
    "tier1_pushbutton",
    "tier2_public_microdata_rebuild",
    "tier3_code_audit_restricted_data",
    "tier4_reproduction_from_text",
    "not_applicable",
]

AccessTier = Literal[
    "open_direct",
    "registration_free",
    "application_scientific_use",
    "restricted_rdc",
]


class StudyRecord(BaseModel):
    """Master bibliographic and methodological entry for one study."""

    study_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int
    venue: str = ""
    doi: str | None = None
    url: str | None = None
    open_access_url: str | None = None
    strand: str = "other"
    research_design: str = "other"
    countries: list[str] = Field(default_factory=list)
    sample_period: str | None = None
    primary_datasets: list[str] = Field(default_factory=list)
    estimand_family: str = "log_wage_gap"
    headline_finding: str = ""
    headline_estimate: float | None = None
    headline_se: float | None = None
    headline_unit: str | None = None
    replication_status: str = "not_yet_checked"
    replication_tier: ReplicationTier | None = None
    package_url: str | None = None
    notes: str = ""

    @field_validator("study_id")
    @classmethod
    def _clean_study_id(cls, value: str) -> str:
        return slugify_id(value)

    @field_validator("doi")
    @classmethod
    def _clean_doi(cls, value: str | None) -> str | None:
        if not value:
            return None
        v = value.strip()
        for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
            if v.lower().startswith(prefix):
                v = v[len(prefix) :]
        return v.strip() or None


class ReplicationPackageRecord(BaseModel):
    """Registry record for an upstream replication archive or code repository."""

    package_id: str
    study_id: str
    title: str
    archive_source: str
    archive_url: str
    download_url: str | None = None
    archive_doi: str | None = None
    license: str | None = None
    languages: list[str] = Field(default_factory=list)
    data_included: str = "unknown"
    retrieval_status: str = "catalogued"
    local_dir: str | None = None
    total_files: int | None = None
    total_bytes: int | None = None
    notes: str = ""

    @field_validator("package_id", "study_id")
    @classmethod
    def _clean_ids(cls, value: str) -> str:
        return slugify_id(value)


class DatasetRecord(BaseModel):
    """Canonical record for a survey, census, or administrative dataset."""

    dataset_id: str
    name: str
    country_coverage: list[str] = Field(default_factory=list)
    time_coverage: str = ""
    unit_of_observation: str = "individual"
    pay_measures: list[str] = Field(default_factory=list)
    access_tier: AccessTier = "registration_free"
    provider: str = ""
    url: str = ""
    automated_download: bool = False
    example_studies: list[str] = Field(default_factory=list)
    notes: str = ""

    @field_validator("dataset_id")
    @classmethod
    def _clean_dataset_id(cls, value: str) -> str:
        return slugify_id(value)


class ManualRetrievalItem(BaseModel):
    """Queue item requiring owner download, sign-in, or data-access approval."""

    item_id: str
    kind: Literal["replication_package", "dataset", "journal_supplement", "paper_pdf"] = (
        "replication_package"
    )
    priority: Literal["high", "medium", "low"] = "high"
    study_id: str | None = None
    dataset_id: str | None = None
    title: str
    source_portal: str
    url: str
    doi: str | None = None
    blocker_reason: str
    instructions: str = ""
    target_inbox_filename: str = ""

    @field_validator("item_id")
    @classmethod
    def _clean_item_id(cls, value: str) -> str:
        return slugify_id(value)


class FileInventoryEntry(BaseModel):
    """Single file inside an unpacked upstream replication bundle."""

    relative_path: str
    size_bytes: int
    sha256: str
    role: str
    language: str | None = None


class PackageManifest(BaseModel):
    """Provenance manifest saved at replications/<study_id>/manifest.json."""

    study_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    doi: str | None = None
    archive_source: str
    archive_url: str
    archive_doi: str | None = None
    license: str | None = None
    retrieval_status: str = "downloaded"
    replication_tier: ReplicationTier = "tier1_pushbutton"
    languages: list[str] = Field(default_factory=list)
    entrypoint_scripts: list[str] = Field(default_factory=list)
    detected_dependencies: dict[str, list[str]] = Field(default_factory=dict)
    required_datasets: list[str] = Field(default_factory=list)
    retrieved_at: str
    archive_filenames: list[str] = Field(default_factory=list)
    archive_sha256: dict[str, str] = Field(default_factory=dict)
    total_files: int = 0
    total_bytes: int = 0
    notes: str = ""

    @field_validator("study_id")
    @classmethod
    def _clean_study_id(cls, value: str) -> str:
        return slugify_id(value)


class EstimateRecord(BaseModel):
    """Standardized specification-level effect size for meta-analysis."""

    estimate_id: str
    study_id: str
    study_citation: str = ""
    publication_status: Literal["peer_reviewed", "working_paper", "harmonized_replication"] = (
        "peer_reviewed"
    )
    estimand_family: str = "log_wage_gap"
    effect_size: float
    std_error: float | None = None
    sample_size: int | None = None
    country: str = ""
    year_start: int | None = None
    year_end: int | None = None
    pay_concept: str = "hourly_log_wage"
    female_minus_male_sign: bool = True
    controls_education: bool = False
    controls_actual_exp: bool = False
    controls_potential_exp: bool = False
    controls_tenure: bool = False
    controls_hours: bool = False
    controls_occupation: bool = False
    controls_industry: bool = False
    controls_union: bool = False
    controls_firm_fe: bool = False
    controls_children_marital: bool = False
    controls_selection: bool = False
    decomposition_reference: str | None = None
    source_type: Literal["published", "replicated_original", "replicated_harmonized"] = "published"
    table_ref: str = ""
    notes: str = ""
    provenance: dict[str, Any] | None = None
