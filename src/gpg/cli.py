"""Command-line interface (`gpg`) for managing the gender-pay-gap archive."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import typer

from gpg.catalog import build_master_catalog, load_local_manifests, read_jsonl
from gpg.ingest import (
    GatedArchiveError,
    fetch_dataverse_package,
    fetch_github_package,
    fetch_url_package,
    fetch_zenodo_package,
    ingest_files_into_study,
)
from gpg.paths import CATALOG_DIR, REPLICATIONS_DIR, ensure_dirs
from gpg.schema import (
    DatasetRecord,
    FileInventoryEntry,
    ManualRetrievalItem,
    ReplicationPackageRecord,
    StudyRecord,
)

app = typer.Typer(
    name="gpg",
    help="Gender Pay Gap replication archive and meta-analysis CLI.",
    no_args_is_help=True,
)


@app.command("build-catalog")
def cmd_build_catalog() -> None:
    """Merge shard JSONLs, sync replications/*/manifest.json, and write master CSV/JSONL files."""
    counts = build_master_catalog()
    typer.echo(json.dumps(counts, indent=2))


@app.command("status")
def cmd_status() -> None:
    """Display summary statistics across the study catalogue and local replication folders."""
    ensure_dirs()
    studies = read_jsonl(CATALOG_DIR / "studies.jsonl", StudyRecord)
    packages = read_jsonl(CATALOG_DIR / "replication_packages.jsonl", ReplicationPackageRecord)
    datasets = read_jsonl(CATALOG_DIR / "datasets.jsonl", DatasetRecord)
    manual = read_jsonl(CATALOG_DIR / "manual_retrieval.jsonl", ManualRetrievalItem)
    manifests = load_local_manifests()

    lang_counts: Counter[str] = Counter()
    total_files = 0
    total_bytes = 0
    for man in manifests.values():
        total_files += man.total_files
        total_bytes += man.total_bytes
        for lang in man.languages:
            lang_counts[lang] += 1

    summary = {
        "studies_catalogued": len(studies),
        "replication_packages_catalogued": len(packages),
        "replication_packages_downloaded": len(manifests),
        "downloaded_files_inventoried": total_files,
        "downloaded_bytes": total_bytes,
        "packages_by_language": dict(lang_counts.most_common()),
        "datasets_catalogued": len(datasets),
        "manual_retrieval_queue": len(manual),
    }
    typer.echo(json.dumps(summary, indent=2))


@app.command("validate")
def cmd_validate() -> None:
    """Validate all master catalog files and local replication manifests/inventories."""
    studies = read_jsonl(CATALOG_DIR / "studies.jsonl", StudyRecord)
    packages = read_jsonl(CATALOG_DIR / "replication_packages.jsonl", ReplicationPackageRecord)
    datasets = read_jsonl(CATALOG_DIR / "datasets.jsonl", DatasetRecord)
    manual = read_jsonl(CATALOG_DIR / "manual_retrieval.jsonl", ManualRetrievalItem)
    manifests = load_local_manifests()

    inv_count = 0
    for sid in manifests:
        inv_path = REPLICATIONS_DIR / sid / "inventory.json"
        if not inv_path.exists():
            raise typer.BadParameter(f"Missing inventory.json for study {sid}")
        raw = json.loads(inv_path.read_text(encoding="utf-8"))
        for item in raw:
            FileInventoryEntry.model_validate(item)
        inv_count += 1

    typer.echo(
        f"Validated {len(studies)} studies, {len(packages)} packages, "
        f"{len(datasets)} datasets, {len(manual)} manual queue items, "
        f"and {inv_count} local replication inventories."
    )


@app.command("ingest")
def cmd_ingest(
    study: str = typer.Option(..., "--study", help="Canonical study_id slug."),
    archive: list[Path] = typer.Option(
        ..., "--archive", help="Path(s) to local zip/tar/code file."
    ),
    title: str = typer.Option("", "--title", help="Paper title."),
    source: str = typer.Option("Manual Inbox", "--source", help="Archive source name."),
    url: str = typer.Option("", "--url", help="Upstream URL."),
    year: int | None = typer.Option(None, "--year", help="Publication year."),
    venue: str = typer.Option("", "--venue", help="Journal or series."),
    doi: str | None = typer.Option(None, "--doi", help="Paper DOI."),
    license_name: str | None = typer.Option(None, "--license", help="Package licence."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace existing package."),
) -> None:
    """Ingest one or more locally downloaded files into replications/<study_id>/."""
    manifest = ingest_files_into_study(
        study_id=study,
        source_files=archive,
        title=title or study,
        archive_source=source,
        archive_url=url or "local://inbox",
        year=year,
        venue=venue,
        doi=doi,
        license_name=license_name,
        overwrite=overwrite,
    )
    typer.echo(
        f"Ingested {manifest.study_id}: {manifest.total_files} files "
        f"({manifest.total_bytes:,} bytes), languages={manifest.languages}"
    )


@app.command("fetch-dataverse")
def cmd_fetch_dataverse(
    study: str = typer.Option(..., "--study"),
    pid: str = typer.Option(..., "--pid", help="Dataverse persistentId, e.g. doi:10.7910/DVN/..."),
    server: str = typer.Option("https://dataverse.harvard.edu", "--server"),
    title: str | None = typer.Option(None, "--title"),
    year: int | None = typer.Option(None, "--year"),
    venue: str = typer.Option("", "--venue"),
    doi: str | None = typer.Option(None, "--doi"),
    max_mb: int = typer.Option(150, "--max-mb"),
    notes: str = typer.Option("", "--notes"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Download open files from a Dataverse dataset and inventory them."""
    try:
        man = fetch_dataverse_package(
            study_id=study,
            persistent_id=pid,
            server_url=server,
            title=title,
            year=year,
            venue=venue,
            doi=doi,
            max_mb=max_mb,
            notes=notes,
            overwrite=overwrite,
        )
        typer.echo(
            f"Fetched Dataverse {man.study_id}: {man.total_files} files, languages={man.languages}"
        )
    except GatedArchiveError as exc:
        typer.secho(f"GATED_OR_SKIPPED: {exc}", err=True)
        raise typer.Exit(code=2) from exc


@app.command("fetch-zenodo")
def cmd_fetch_zenodo(
    study: str = typer.Option(..., "--study"),
    record: str = typer.Option(..., "--record", help="Numeric Zenodo record ID."),
    title: str | None = typer.Option(None, "--title"),
    year: int | None = typer.Option(None, "--year"),
    venue: str = typer.Option("", "--venue"),
    doi: str | None = typer.Option(None, "--doi"),
    max_mb: int = typer.Option(150, "--max-mb"),
    notes: str = typer.Option("", "--notes"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Download open files from a Zenodo record and inventory them."""
    try:
        man = fetch_zenodo_package(
            study_id=study,
            record_id=record,
            title=title,
            year=year,
            venue=venue,
            doi=doi,
            max_mb=max_mb,
            notes=notes,
            overwrite=overwrite,
        )
        typer.echo(
            f"Fetched Zenodo {man.study_id}: {man.total_files} files, languages={man.languages}"
        )
    except GatedArchiveError as exc:
        typer.secho(f"GATED_OR_SKIPPED: {exc}", err=True)
        raise typer.Exit(code=2) from exc


@app.command("fetch-github")
def cmd_fetch_github(
    study: str = typer.Option(..., "--study"),
    repo: str = typer.Option(..., "--repo", help="GitHub owner/repo."),
    title: str | None = typer.Option(None, "--title"),
    year: int | None = typer.Option(None, "--year"),
    venue: str = typer.Option("", "--venue"),
    doi: str | None = typer.Option(None, "--doi"),
    max_mb: int = typer.Option(150, "--max-mb"),
    notes: str = typer.Option("", "--notes"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Download a public GitHub replication repository and inventory its files."""
    try:
        man = fetch_github_package(
            study_id=study,
            repo=repo,
            title=title,
            year=year,
            venue=venue,
            doi=doi,
            max_mb=max_mb,
            notes=notes,
            overwrite=overwrite,
        )
        typer.echo(
            f"Fetched GitHub {man.study_id}: {man.total_files} files, languages={man.languages}"
        )
    except GatedArchiveError as exc:
        typer.secho(f"GATED_OR_SKIPPED: {exc}", err=True)
        raise typer.Exit(code=2) from exc


@app.command("fetch-url")
def cmd_fetch_url(
    study: str = typer.Option(..., "--study"),
    url: str = typer.Option(..., "--url"),
    title: str = typer.Option(..., "--title"),
    source: str = typer.Option("Direct URL", "--source"),
    filename: str | None = typer.Option(None, "--filename"),
    year: int | None = typer.Option(None, "--year"),
    venue: str = typer.Option("", "--venue"),
    doi: str | None = typer.Option(None, "--doi"),
    max_mb: int = typer.Option(150, "--max-mb"),
    notes: str = typer.Option("", "--notes"),
    overwrite: bool = typer.Option(False, "--overwrite"),
) -> None:
    """Download a direct open archive or script URL and inventory it."""
    try:
        man = fetch_url_package(
            study_id=study,
            url=url,
            title=title,
            archive_source=source,
            filename=filename,
            year=year,
            venue=venue,
            doi=doi,
            max_mb=max_mb,
            notes=notes,
            overwrite=overwrite,
        )
        typer.echo(
            f"Fetched URL {man.study_id}: {man.total_files} files, languages={man.languages}"
        )
    except GatedArchiveError as exc:
        typer.secho(f"GATED_OR_SKIPPED: {exc}", err=True)
        raise typer.Exit(code=2) from exc


@app.command("fetch-queued-dataverse")
def cmd_fetch_queued_dataverse(
    delay_seconds: float = typer.Option(4.0, "--delay", help="Pause between Dataverse API calls."),
    max_mb: int = typer.Option(150, "--max-mb"),
) -> None:
    """Retry open Harvard Dataverse packages deferred by HTTP 429 rate limiting."""
    manual = read_jsonl(CATALOG_DIR / "manual_retrieval.jsonl", ManualRetrievalItem)
    dv_re = re.compile(r"(10\.7910/DVN/[A-Za-z0-9]+)", re.IGNORECASE)
    fetched = 0
    for item in manual:
        if "harvard dataverse" not in item.source_portal.lower():
            continue
        m = dv_re.search(f"{item.url} {item.doi or ''}")
        if not m or not item.study_id:
            continue
        pid = f"doi:{m.group(1).upper()}"
        try:
            man = fetch_dataverse_package(
                study_id=item.study_id,
                persistent_id=pid,
                title=item.title,
                max_mb=max_mb,
            )
            typer.echo(f"Fetched {man.study_id} ({pid}): {man.total_files} files")
            fetched += 1
        except Exception as exc:
            typer.secho(f"Skipped {item.study_id} ({pid}): {exc}", err=True)
        time.sleep(delay_seconds)
    if fetched:
        build_master_catalog()
    typer.echo(f"Completed queued Dataverse pass: {fetched} newly ingested.")


if __name__ == "__main__":
    app()
