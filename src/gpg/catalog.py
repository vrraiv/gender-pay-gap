"""Catalog shard merging, deduplication, validation, and CSV/Markdown export."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from gpg.paths import CATALOG_DIR, REPLICATIONS_DIR, REPO_ROOT, SHARDS_DIR, ensure_dirs
from gpg.schema import (
    DatasetRecord,
    ManualRetrievalItem,
    PackageManifest,
    ReplicationPackageRecord,
    StudyRecord,
)


def read_jsonl[T: BaseModel](path: Path, model_cls: type[T]) -> list[T]:
    """Read and validate a JSONL file into Pydantic objects, skipping blank lines."""
    records: list[T] = []
    if not path.exists():
        return records
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            records.append(model_cls.model_validate(data))
        except Exception as exc:
            raise ValueError(f"Validation error in {path}:{lineno}: {exc}") from exc
    return records


def write_jsonl_and_csv[T: BaseModel](records: list[T], base_path: Path) -> None:
    """Write validated Pydantic models to both <base>.jsonl and <base>.csv."""
    jsonl_path = base_path.with_suffix(".jsonl")
    csv_path = base_path.with_suffix(".csv")

    lines = [json.dumps(r.model_dump(), ensure_ascii=False) for r in records]
    jsonl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    rows = []
    for r in records:
        d = r.model_dump()
        for k, v in list(d.items()):
            if isinstance(v, list):
                d[k] = "; ".join(str(x) for x in v)
            elif isinstance(v, dict):
                d[k] = json.dumps(v, ensure_ascii=False)
        rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False, encoding="utf-8")


def _merge_study(existing: StudyRecord, incoming: StudyRecord) -> StudyRecord:
    """Merge non-empty fields from incoming study record into existing record."""
    data = existing.model_dump()
    inc = incoming.model_dump()
    for field, val in inc.items():
        if field == "study_id":
            continue
        cur = data.get(field)
        if (cur in (None, "", [], "other", "not_yet_checked")) and val not in (
            None,
            "",
            [],
            "other",
            "not_yet_checked",
        ):
            data[field] = val
        elif isinstance(cur, list) and isinstance(val, list) and val:
            merged = list(dict.fromkeys([*cur, *val]))
            data[field] = merged
        elif field == "notes" and val and val not in (cur or ""):
            data[field] = f"{cur}; {val}".strip("; ")
    if incoming.replication_status == "downloaded":
        data["replication_status"] = "downloaded"
    return StudyRecord.model_validate(data)


def load_local_manifests() -> dict[str, PackageManifest]:
    """Load all replications/<study_id>/manifest.json files present on disk."""
    manifests: dict[str, PackageManifest] = {}
    if not REPLICATIONS_DIR.exists():
        return manifests
    for mpath in sorted(REPLICATIONS_DIR.glob("*/manifest.json")):
        if mpath.parent.name.startswith("_"):
            continue
        manifest = PackageManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
        manifests[manifest.study_id] = manifest
    return manifests


def build_master_catalog() -> dict[str, int]:
    """Merge all catalog/shards/*.jsonl and sync local replications/*/manifest.json."""
    ensure_dirs()
    manifests = load_local_manifests()

    # 1. Studies
    studies_by_id: dict[str, StudyRecord] = {}
    doi_to_sid: dict[str, str] = {}
    existing_master_studies = CATALOG_DIR / "studies.jsonl"
    shard_study_files = sorted(SHARDS_DIR.glob("*_studies.jsonl"))
    sources = (
        shard_study_files
        if shard_study_files
        else ([existing_master_studies] if existing_master_studies.exists() else [])
    )

    for spath in sources:
        for rec in read_jsonl(spath, StudyRecord):
            target_id = rec.study_id
            if rec.doi and rec.doi.lower() in doi_to_sid:
                target_id = doi_to_sid[rec.doi.lower()]
            if target_id in studies_by_id:
                studies_by_id[target_id] = _merge_study(studies_by_id[target_id], rec)
            else:
                studies_by_id[target_id] = rec
            if rec.doi:
                doi_to_sid[rec.doi.lower()] = target_id

    # Ensure every downloaded manifest has a corresponding study entry and synced status
    for sid, man in manifests.items():
        if sid in studies_by_id:
            st = studies_by_id[sid]
            st.replication_status = (
                "code_downloaded_restricted_data"
                if man.replication_tier == "tier3_code_audit_restricted_data"
                else "downloaded"
            )
            st.replication_tier = man.replication_tier
            st.package_url = st.package_url or man.archive_url
        else:
            studies_by_id[sid] = StudyRecord(
                study_id=sid,
                title=man.title,
                authors=man.authors,
                year=man.year or 0,
                venue=man.venue,
                doi=man.doi,
                replication_status=(
                    "code_downloaded_restricted_data"
                    if man.replication_tier == "tier3_code_audit_restricted_data"
                    else "downloaded"
                ),
                replication_tier=man.replication_tier,
                package_url=man.archive_url,
                notes=man.notes,
            )

    # 2. Replication packages
    packages_by_id: dict[str, ReplicationPackageRecord] = {}
    shard_pkg_files = sorted(SHARDS_DIR.glob("*_packages.jsonl"))
    pkg_sources = (
        shard_pkg_files
        if shard_pkg_files
        else (
            [CATALOG_DIR / "replication_packages.jsonl"]
            if (CATALOG_DIR / "replication_packages.jsonl").exists()
            else []
        )
    )
    for ppath in pkg_sources:
        for pkg in read_jsonl(ppath, ReplicationPackageRecord):
            packages_by_id[pkg.package_id] = pkg

    for sid, man in manifests.items():
        has_data = man.replication_tier == "tier1_pushbutton"
        packages_by_id[sid] = ReplicationPackageRecord(
            package_id=sid,
            study_id=sid,
            title=man.title,
            archive_source=man.archive_source,
            archive_url=man.archive_url,
            archive_doi=man.archive_doi,
            license=man.license,
            languages=man.languages,
            data_included="yes_full" if has_data else "no_external_or_restricted",
            retrieval_status="downloaded",
            local_dir=f"replications/{sid}",
            total_files=man.total_files,
            total_bytes=man.total_bytes,
            notes=man.notes,
        )

    # 3. Datasets
    datasets_by_id: dict[str, DatasetRecord] = {}
    shard_ds_files = sorted(SHARDS_DIR.glob("*_datasets.jsonl"))
    ds_sources = (
        shard_ds_files
        if shard_ds_files
        else ([CATALOG_DIR / "datasets.jsonl"] if (CATALOG_DIR / "datasets.jsonl").exists() else [])
    )
    for dpath in ds_sources:
        for drec in read_jsonl(dpath, DatasetRecord):
            if drec.dataset_id in datasets_by_id:
                cur = datasets_by_id[drec.dataset_id]
                cur.example_studies = list(
                    dict.fromkeys([*cur.example_studies, *drec.example_studies])
                )
                if not cur.notes and drec.notes:
                    cur.notes = drec.notes
            else:
                datasets_by_id[drec.dataset_id] = drec

    # 4. Manual retrieval queue (exclude items already downloaded locally!)
    manual_by_id: dict[str, ManualRetrievalItem] = {}
    shard_man_files = sorted(SHARDS_DIR.glob("*_manual.jsonl"))
    man_sources = (
        shard_man_files
        if shard_man_files
        else (
            [CATALOG_DIR / "manual_retrieval.jsonl"]
            if (CATALOG_DIR / "manual_retrieval.jsonl").exists()
            else []
        )
    )
    for mpath in man_sources:
        for item in read_jsonl(mpath, ManualRetrievalItem):
            if item.kind == "replication_package" and item.study_id and item.study_id in manifests:
                continue
            manual_by_id[item.item_id] = item

    studies_sorted = sorted(studies_by_id.values(), key=lambda s: (-s.year, s.study_id))
    packages_sorted = sorted(packages_by_id.values(), key=lambda p: p.package_id)
    datasets_sorted = sorted(datasets_by_id.values(), key=lambda d: d.dataset_id)
    prio_rank = {"high": 0, "medium": 1, "low": 2}
    manual_sorted = sorted(
        manual_by_id.values(), key=lambda m: (prio_rank.get(m.priority, 9), m.kind, m.item_id)
    )

    write_jsonl_and_csv(studies_sorted, CATALOG_DIR / "studies")
    write_jsonl_and_csv(packages_sorted, CATALOG_DIR / "replication_packages")
    write_jsonl_and_csv(datasets_sorted, CATALOG_DIR / "datasets")
    write_jsonl_and_csv(manual_sorted, CATALOG_DIR / "manual_retrieval")

    render_manual_retrieval_markdown(manual_sorted)

    return {
        "studies": len(studies_sorted),
        "replication_packages": len(packages_sorted),
        "downloaded_packages": len(manifests),
        "datasets": len(datasets_sorted),
        "manual_retrieval": len(manual_sorted),
    }


def render_manual_retrieval_markdown(items: list[ManualRetrievalItem]) -> None:
    """Write MANUAL_RETRIEVAL.md from validated ManualRetrievalItem entries."""
    out_path = REPO_ROOT / "MANUAL_RETRIEVAL.md"
    pkg_items = [i for i in items if i.kind in ("replication_package", "journal_supplement")]
    ds_items = [i for i in items if i.kind == "dataset"]
    pdf_items = [i for i in items if i.kind == "paper_pdf"]

    lines: list[str] = [
        "# Manual Retrieval Queue",
        "",
        "Several major archives in economics require an interactive researcher login, an anti-bot verification step, or a public-use data extract agreement before files can be downloaded. Rather than attempting to bypass access controls or verification gates, the pipeline records every gated package and dataset in `catalog/manual_retrieval.jsonl` and summarizes them below for owner retrieval.",
        "",
        "Once you download an archive from this list, place it in `inbox/` using the suggested file name and run `uv run gpg ingest --study <study_id> --archive inbox/<filename>` so that its scripts and checksums are added to `replications/<study_id>/`.",
        "",
    ]

    def _emit_table(title: str, intro: str, subset: list[ManualRetrievalItem]) -> None:
        lines.append(f"## {title}")
        lines.append("")
        if not subset:
            lines.append("No items are currently queued in this category.")
            lines.append("")
            return
        lines.append(intro)
        lines.append("")
        lines.append(
            "| Priority | ID / Study | Title | Portal | Blocker | URL | Target file in `inbox/` |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for it in subset:
            ref = f"`{it.study_id or it.dataset_id or it.item_id}`"
            safe_title = it.title.replace("|", "/")
            safe_blocker = it.blocker_reason.replace("|", "/")
            target = (
                f"`{it.target_inbox_filename}`"
                if it.target_inbox_filename
                else f"`{it.study_id or it.item_id}.zip`"
            )
            lines.append(
                f"| {it.priority} | {ref} | {safe_title} | {it.source_portal} | {safe_blocker} | {it.url} | {target} |"
            )
        lines.append("")

    _emit_table(
        "Gated replication packages and journal supplements",
        "The table below lists replication deposits – primarily on openICPSR (American Economic Association journals, Review of Economics and Statistics pre-Dataverse deposits, and Journal of Labor Economics) and publisher portals – that require a signed-in browser session to download.",
        pkg_items,
    )
    _emit_table(
        "Public-use and scientific-use microdata extracts",
        "The datasets below require accepting statistical agency terms of use or submitting an extract selection through a free researcher account before microdata files can be staged in `data/raw/`.",
        ds_items,
    )
    if pdf_items:
        _emit_table(
            "Paywalled manuscripts",
            "The papers below did not have an open-access preprint version located during automated search.",
            pdf_items,
        )

    out_path.write_text("\n".join(lines), encoding="utf-8")
