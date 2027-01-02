"""Command-line interface (`gpg`) for managing the gender-pay-gap archive."""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

import typer

from gpg.catalog import (
    build_master_catalog,
    build_master_estimates,
    load_local_manifests,
    read_jsonl,
)
from gpg.config import get_settings
from gpg.ingest import (
    GatedArchiveError,
    fetch_dataverse_package,
    fetch_github_package,
    fetch_url_package,
    fetch_zenodo_package,
    ingest_files_into_study,
    ingest_inbox_files,
)
from gpg.paths import CATALOG_DIR, DATA_DIR, REPLICATIONS_DIR, REPO_ROOT, ensure_dirs, store_root
from gpg.public_data import (
    fetch_nber_cps_morg,
    fetch_uk_gpg_employer_panel,
    fetch_world_bank_and_oecd_benchmarks,
)
from gpg.schema import (
    DatasetRecord,
    FileInventoryEntry,
    ManualRetrievalItem,
    ReplicationPackageRecord,
    StudyRecord,
)
from gpg.stata_tools import audit_study_stata_scripts
from gpg.storage import (
    R2NotConfiguredError,
    evict_local_cache,
    iter_syncable_local_files,
    list_r2_objects,
    materialize_dataset,
    materialize_study,
    pull_from_r2,
    push_to_r2,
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


@app.command("build-estimates")
def cmd_build_estimates() -> None:
    """Merge catalog/estimate_shards/*.jsonl into catalog/estimates.{jsonl,csv} and meta_estimates.json."""
    counts = build_master_estimates()
    typer.echo(json.dumps(counts, indent=2))


@app.command("status")
def cmd_status() -> None:
    """Display summary statistics across the study catalogue, local replication folders, and raw data."""
    ensure_dirs()
    studies = read_jsonl(CATALOG_DIR / "studies.jsonl", StudyRecord)
    packages = read_jsonl(CATALOG_DIR / "replication_packages.jsonl", ReplicationPackageRecord)
    datasets = read_jsonl(CATALOG_DIR / "datasets.jsonl", DatasetRecord)
    manual = read_jsonl(CATALOG_DIR / "manual_retrieval.jsonl", ManualRetrievalItem)
    manifests = load_local_manifests()
    cfg = get_settings()

    lang_counts: Counter[str] = Counter()
    total_files = 0
    total_bytes = 0
    for man in manifests.values():
        total_files += man.total_files
        total_bytes += man.total_bytes
        for lang in man.languages:
            lang_counts[lang] += 1

    raw_manifests = (
        sorted((DATA_DIR / "raw").glob("*/manifest.json")) if (DATA_DIR / "raw").exists() else []
    )
    rscript = cfg.resolve_rscript()

    summary = {
        "studies_catalogued": len(studies),
        "replication_packages_catalogued": len(packages),
        "replication_packages_downloaded": len(manifests),
        "downloaded_files_inventoried": total_files,
        "downloaded_bytes": total_bytes,
        "packages_by_language": dict(lang_counts.most_common()),
        "datasets_catalogued": len(datasets),
        "local_public_microdata_series": len(raw_manifests),
        "manual_retrieval_queue": len(manual),
        "rscript_detected": str(rscript) if rscript else None,
        "r2_configured": cfg.r2.configured,
        "r2_bucket": cfg.r2.bucket,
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


@app.command("audit-stata")
def cmd_audit_stata(
    study: str = typer.Argument(..., help="Study ID under replications/<study_id>"),
) -> None:
    """Extract Stata regression specifications, sample filters, and Python pyfixest hints."""
    study_dir = REPLICATIONS_DIR / study
    if not study_dir.exists():
        raise typer.BadParameter(f"Study directory not found: {study_dir}")
    report = audit_study_stata_scripts(study_dir)
    typer.echo(json.dumps(report, indent=2))


@app.command("r-check")
def cmd_r_check() -> None:
    """Verify the local R installation and econometric packages for Stata-free replications."""
    rscript = get_settings().resolve_rscript()
    if not rscript:
        typer.secho("No local Rscript binary detected.", err=True)
        raise typer.Exit(code=1)
    code = (
        "pkgs <- c('haven','fixest','oaxaca','metafor','sandwich','lmtest','quantreg','data.table'); "
        "cat('R version:', R.version.string, '\\n'); "
        "print(sapply(pkgs, requireNamespace, quietly=TRUE))"
    )
    proc = subprocess.run([str(rscript), "-e", code], check=False, capture_output=True, text=True)
    typer.echo(proc.stdout)
    if proc.returncode != 0:
        typer.secho(proc.stderr, err=True)
        raise typer.Exit(code=proc.returncode)


@app.command("fetch-public-microdata")
def cmd_fetch_public_microdata(
    all_cps_years: bool = typer.Option(
        False,
        "--all-cps-years",
        help="Download every annual NBER CPS MORG wave 1979-2023 (~1.2 GB).",
    ),
) -> None:
    """Download openly accessible public microdata (NBER CPS MORG, UK GPG census, WB/Atlas)."""
    uk_res = fetch_uk_gpg_employer_panel()
    typer.echo(f"UK GPG employer panel: {json.dumps(uk_res)}")
    wb_res = fetch_world_bank_and_oecd_benchmarks()
    typer.echo(f"Cross-national benchmarks: {json.dumps(wb_res)}")
    years = list(range(1979, 2024)) if all_cps_years else None
    cps_res = fetch_nber_cps_morg(years=years)
    typer.echo(f"NBER CPS MORG microdata: {json.dumps(cps_res)}")


@app.command("r2-status")
def cmd_r2_status() -> None:
    """Inspect C:\\ repo footprint, F:\\ fallback store footprint, and Cloudflare R2 cloud status."""
    cfg = get_settings()
    local_items = list(iter_syncable_local_files("all"))
    local_bytes = sum(p.stat().st_size for p, _ in local_items)
    sroot = store_root()
    c_repo_bytes = sum(p.stat().st_size for p in REPO_ROOT.iterdir() if p.is_file()) + sum(
        f.stat().st_size
        for d in REPO_ROOT.iterdir()
        if d.is_dir()
        and not d.is_symlink()
        and d.name != ".venv"
        and d.resolve().drive.upper() == "C:"
        for f in d.rglob("*")
        if f.is_file() and f.resolve().drive.upper() == "C:"
    )
    f_store_bytes = (
        sum(f.stat().st_size for f in sroot.rglob("*") if f.is_file()) if sroot.exists() else 0
    )
    info: dict[str, object] = {
        "bucket": cfg.r2.bucket,
        "account_id": cfg.r2.account_id,
        "configured": cfg.r2.configured,
        "c_repo_non_venv_mb": round(c_repo_bytes / 1048576, 1),
        "f_store_root": str(sroot),
        "f_store_mb": round(f_store_bytes / 1048576, 1),
        "local_syncable_files": len(local_items),
        "local_syncable_bytes": local_bytes,
    }
    if cfg.r2.configured:
        remote = list_r2_objects(settings=cfg)
        info["remote_objects"] = len(remote)
        info["remote_bytes"] = sum(remote.values())
        info["remote_gb"] = round(sum(remote.values()) / (1024**3), 2)
    typer.echo(json.dumps(info, indent=2))


@app.command("r2-push")
def cmd_r2_push(
    scope: str = typer.Option("all", "--scope", help="all, replications, or data"),
    prefix: str = typer.Option("", "--prefix", help="Optional object key prefix filter"),
    overwrite: bool = typer.Option(False, "--overwrite"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Upload gitignored replication archives and public microdata to Cloudflare R2."""
    try:
        res = push_to_r2(scope=scope, prefix_filter=prefix, overwrite=overwrite, dry_run=dry_run)
        typer.echo(json.dumps(res, indent=2))
    except R2NotConfiguredError as exc:
        typer.secho(str(exc), err=True)
        raise typer.Exit(code=2) from exc


@app.command("r2-pull")
def cmd_r2_pull(
    prefix: str = typer.Option("", "--prefix", help="Optional object key prefix filter"),
    overwrite: bool = typer.Option(False, "--overwrite"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Download replication archives and public microdata from Cloudflare R2."""
    try:
        res = pull_from_r2(prefix=prefix, overwrite=overwrite, dry_run=dry_run)
        typer.echo(json.dumps(res, indent=2))
    except R2NotConfiguredError as exc:
        typer.secho(str(exc), err=True)
        raise typer.Exit(code=2) from exc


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


@app.command("ingest-inbox")
def cmd_ingest_inbox(
    overwrite: bool = typer.Option(False, "--overwrite", help="Overwrite existing study package."),
    push_and_evict: bool = typer.Option(
        True,
        "--push-and-evict/--no-push-and-evict",
        help="Push newly ingested archives to R2, clean inbox/, and evict unpacked cache.",
    ),
) -> None:
    """Auto-match and ingest all browser-downloaded zips and extracts placed in inbox/."""
    manual = read_jsonl(CATALOG_DIR / "manual_retrieval.jsonl", ManualRetrievalItem)
    summary = ingest_inbox_files(queue=manual, overwrite=overwrite)
    if summary["ingested_packages"] or summary["ingested_datasets"]:
        summary["catalog_rebuilt"] = build_master_catalog()
        if push_and_evict and get_settings().r2.configured:
            summary["r2_push"] = push_to_r2(scope="all")
            summary["cache_evict"] = evict_local_cache(
                evict_archives=True, keep_archives_over_mb=500
            )
    typer.echo(json.dumps(summary, indent=2))


@app.command("materialize")
def cmd_materialize(
    study: str | None = typer.Option(None, "--study", help="Study ID to fetch on-demand from R2."),
    dataset: str | None = typer.Option(
        None, "--dataset", help="Dataset ID to fetch on-demand from R2."
    ),
    no_unpack: bool = typer.Option(
        False, "--no-unpack", help="Fetch archive only without unpacking."
    ),
) -> None:
    """Fetch a study package or public microdata series on-demand from Cloudflare R2 to F:\\ store."""
    if not study and not dataset:
        raise typer.BadParameter("Provide --study <study_id> or --dataset <dataset_id>.")
    out: dict[str, str] = {}
    if study:
        out["study_path"] = str(materialize_study(study, unpack=not no_unpack))
    if dataset:
        out["dataset_path"] = str(materialize_dataset(dataset))
    typer.echo(json.dumps(out, indent=2))


@app.command("evict")
def cmd_evict(
    keep_archives_over_mb: int = typer.Option(
        500,
        "--keep-over-mb",
        help="Keep compressed fallback archives >= this size on F:\\ store; evict smaller ones to R2-only.",
    ),
    evict_datasets: bool = typer.Option(
        False,
        "--datasets/--keep-datasets",
        help="Also evict R2-verified raw public microdata series back to cloud-only.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Evict unpacked workspaces and R2-verified local archives to minimize disk footprint."""
    res = evict_local_cache(
        evict_archives=True,
        keep_archives_over_mb=keep_archives_over_mb,
        evict_raw_datasets=evict_datasets,
        dry_run=dry_run,
    )
    typer.echo(json.dumps(res, indent=2))


if __name__ == "__main__":
    app()
