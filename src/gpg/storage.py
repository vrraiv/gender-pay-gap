"""Cloud-first (Cloudflare R2) storage, on-demand materialization, and F:\\ local cache management."""

from __future__ import annotations

import shutil
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import boto3

from gpg.config import Settings, get_settings
from gpg.ingest import unpack_archive_file
from gpg.paths import (
    DATA_DIR,
    LITERATURE_DIR,
    REPLICATIONS_DIR,
    REPO_ROOT,
    store_root,
    study_upstream_dir,
)


class R2NotConfiguredError(RuntimeError):
    """Raised when R2 S3 credentials are absent from .env / environment."""


def get_s3_client(settings: Settings | None = None) -> Any:
    """Construct a boto3 S3 client targeting Cloudflare R2."""
    cfg = settings or get_settings()
    if not cfg.r2.configured:
        raise R2NotConfiguredError(
            "Cloudflare R2 is not configured. Set R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, "
            "R2_SECRET_ACCESS_KEY, and R2_BUCKET in C:\\projects\\gender-pay-gap\\.env"
        )
    return boto3.client(
        "s3",
        endpoint_url=cfg.r2.endpoint_url,
        aws_access_key_id=cfg.r2.access_key_id,
        aws_secret_access_key=cfg.r2.secret_access_key,
        region_name="auto",
    )


def iter_syncable_local_files(scope: str = "all") -> Iterable[tuple[Path, str]]:
    """Yield (local_path, r2_object_key) across both the off-C: store and repo paths."""
    seen_keys: set[str] = set()
    sroot = store_root()

    if scope in ("all", "replications"):
        rep_roots = [sroot / "replications", REPLICATIONS_DIR]
        for rroot in rep_roots:
            if not rroot.exists():
                continue
            for arc_dir in sorted(rroot.glob("*/upstream/archive")):
                study_id = arc_dir.parents[1].name
                if study_id.startswith("_"):
                    continue
                for fpath in sorted(arc_dir.rglob("*")):
                    if fpath.is_file():
                        rel = fpath.relative_to(arc_dir).as_posix()
                        key = f"replications/{study_id}/upstream/archive/{rel}"
                        if key not in seen_keys:
                            seen_keys.add(key)
                            yield (fpath, key)

    if scope in ("all", "data"):
        for subdir in ("raw", "interim", "processed"):
            data_roots = [sroot / "data" / subdir, DATA_DIR / subdir]
            for target in data_roots:
                if not target.exists():
                    continue
                for fpath in sorted(target.rglob("*")):
                    if fpath.is_file() and not fpath.name.startswith("."):
                        rel = fpath.relative_to(target).as_posix()
                        key = f"data/{subdir}/{rel}"
                        if key not in seen_keys:
                            seen_keys.add(key)
                            yield (fpath, key)

    if scope in ("all", "literature"):
        lit_roots = [
            sroot / "literature" / "pdfs" / "downloads",
            LITERATURE_DIR / "pdfs" / "downloads",
        ]
        for lroot in lit_roots:
            if not lroot.exists():
                continue
            for fpath in sorted(lroot.glob("*/main.pdf")):
                if fpath.is_file():
                    rel = fpath.relative_to(lroot).as_posix()
                    key = f"literature/pdfs/downloads/{rel}"
                    if key not in seen_keys:
                        seen_keys.add(key)
                        yield (fpath, key)


def list_r2_objects(prefix: str = "", settings: Settings | None = None) -> dict[str, int]:
    """Return {object_key: size_bytes} in the configured R2 bucket under prefix."""
    cfg = settings or get_settings()
    s3 = get_s3_client(cfg)
    out: dict[str, int] = {}
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=cfg.r2.bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            out[obj["Key"]] = int(obj.get("Size", 0))
    return out


def push_to_r2(
    *,
    scope: str = "all",
    prefix_filter: str = "",
    overwrite: bool = False,
    dry_run: bool = False,
    settings: Settings | None = None,
) -> dict[str, int]:
    """Upload local archives, microdata, and PDFs to Cloudflare R2, skipping matching byte sizes."""
    cfg = settings or get_settings()
    candidates = [
        (p, k)
        for p, k in iter_syncable_local_files(scope)
        if not prefix_filter or k.startswith(prefix_filter)
    ]
    if dry_run and not cfg.r2.configured:
        return {
            "candidates": len(candidates),
            "uploaded": 0,
            "skipped_same_size": 0,
            "bytes_to_upload": sum(p.stat().st_size for p, _ in candidates),
        }

    remote = list_r2_objects(prefix=prefix_filter, settings=cfg)
    to_upload: list[tuple[Path, str, int]] = []
    skipped = 0
    for local_path, key in candidates:
        fsize = local_path.stat().st_size
        if not overwrite and key in remote and remote[key] == fsize:
            skipped += 1
            continue
        to_upload.append((local_path, key, fsize))

    if dry_run:
        return {
            "candidates": len(candidates),
            "uploaded": len(to_upload),
            "skipped_same_size": skipped,
            "bytes_uploaded": sum(sz for _, _, sz in to_upload),
        }

    s3 = get_s3_client(cfg)
    uploaded = 0
    uploaded_bytes = 0

    def _upload_one(item: tuple[Path, str, int]) -> int:
        lpath, okey, sz = item
        s3.upload_file(str(lpath), cfg.r2.bucket, okey)
        return sz

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_upload_one, it) for it in to_upload]
        for fut in as_completed(futures):
            uploaded_bytes += fut.result()
            uploaded += 1

    return {
        "candidates": len(candidates),
        "uploaded": uploaded,
        "skipped_same_size": skipped,
        "bytes_uploaded": uploaded_bytes,
    }


def _resolve_pull_destination(key: str) -> Path:
    """Route heavy data/archives to F:\\ store_root() while keeping data/processed/ in REPO_ROOT."""
    if key.startswith("data/processed/"):
        return REPO_ROOT / key
    return store_root() / key


def pull_from_r2(
    *,
    prefix: str = "",
    overwrite: bool = False,
    dry_run: bool = False,
    settings: Settings | None = None,
) -> dict[str, int]:
    """Download objects from R2 into the off-C: store (or data/processed/ in REPO_ROOT)."""
    cfg = settings or get_settings()
    remote = list_r2_objects(prefix=prefix, settings=cfg)
    s3 = None if dry_run else get_s3_client(cfg)
    downloaded = 0
    skipped = 0
    downloaded_bytes = 0

    for key, rsize in sorted(remote.items()):
        if not key.startswith(("replications/", "data/", "literature/")):
            continue
        dest = _resolve_pull_destination(key)
        if dest.exists() and not overwrite and dest.stat().st_size == rsize:
            skipped += 1
            continue
        if not dry_run and s3 is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(cfg.r2.bucket, key, str(dest))
        downloaded += 1
        downloaded_bytes += rsize

    return {
        "remote_objects": len(remote),
        "downloaded": downloaded,
        "skipped_same_size": skipped,
        "bytes_downloaded": downloaded_bytes,
    }


def materialize_study(
    study_id: str,
    *,
    unpack: bool = True,
    settings: Settings | None = None,
) -> Path:
    """Fetch a study's upstream archive on-demand from R2 (if not cached on F:\\) and unpack it."""
    up_dir = study_upstream_dir(study_id)
    arc_dir = up_dir / "archive"
    ext_dir = up_dir / "extracted"

    if unpack and ext_dir.exists() and any(p.is_file() for p in ext_dir.rglob("*")):
        return ext_dir

    legacy_ext = REPLICATIONS_DIR / study_id / "upstream" / "extracted"
    if unpack and legacy_ext.exists() and any(p.is_file() for p in legacy_ext.rglob("*")):
        return legacy_ext

    # Ensure compressed archive is present on F:\ (pulling on-demand from R2 if absent)
    arc_files = [p for p in sorted(arc_dir.glob("*")) if p.is_file()] if arc_dir.exists() else []
    if not arc_files:
        legacy_arc = REPLICATIONS_DIR / study_id / "upstream" / "archive"
        if legacy_arc.exists():
            arc_files = [p for p in sorted(legacy_arc.glob("*")) if p.is_file()]
    if not arc_files:
        prefix = f"replications/{study_id}/upstream/archive/"
        pull_res = pull_from_r2(prefix=prefix, settings=settings)
        if pull_res["remote_objects"] == 0:
            raise FileNotFoundError(f"No archive found on F:\\ or in Cloudflare R2 under {prefix}")
        arc_files = [p for p in sorted(arc_dir.glob("*")) if p.is_file()]

    if not unpack:
        return arc_dir

    ext_dir.mkdir(parents=True, exist_ok=True)
    for af in arc_files:
        unpack_archive_file(af, ext_dir)
    return ext_dir


def materialize_dataset(
    dataset_id: str,
    *,
    settings: Settings | None = None,
) -> Path:
    """Fetch a public microdata series on-demand from R2 into F:\\ store_root()/data/raw/<dataset_id>."""
    ds_dir = store_root() / "data" / "raw" / dataset_id
    existing = (
        [p for p in ds_dir.rglob("*") if p.is_file() and p.name != "manifest.json"]
        if ds_dir.exists()
        else []
    )
    if existing:
        return ds_dir
    prefix = f"data/raw/{dataset_id}/"
    pull_res = pull_from_r2(prefix=prefix, settings=settings)
    if pull_res["remote_objects"] == 0:
        raise FileNotFoundError(f"Dataset {dataset_id} not found in R2 under {prefix}")
    return ds_dir


@contextmanager
def study_workspace(
    study_id: str,
    *,
    evict_extracted: bool = True,
    evict_archive_under_mb: int = 500,
    settings: Settings | None = None,
) -> Iterator[Path]:
    """On-demand study workspace that fetches from R2 to F:\\ and evicts unpacked data on exit."""
    cfg = settings or get_settings()
    ext_dir = materialize_study(study_id, unpack=True, settings=cfg)
    try:
        yield ext_dir
    finally:
        if evict_extracted and ext_dir.exists():
            shutil.rmtree(ext_dir, ignore_errors=True)
        arc_dir = study_upstream_dir(study_id) / "archive"
        if evict_archive_under_mb > 0 and arc_dir.exists() and cfg.r2.configured:
            arc_bytes = sum(p.stat().st_size for p in arc_dir.rglob("*") if p.is_file())
            if 0 < arc_bytes < evict_archive_under_mb * 1024 * 1024:
                prefix = f"replications/{study_id}/upstream/archive/"
                remote = list_r2_objects(prefix=prefix, settings=cfg)
                all_in_r2 = all(
                    f"{prefix}{p.relative_to(arc_dir).as_posix()}" in remote
                    and remote[f"{prefix}{p.relative_to(arc_dir).as_posix()}"] == p.stat().st_size
                    for p in arc_dir.rglob("*")
                    if p.is_file()
                )
                if all_in_r2:
                    shutil.rmtree(arc_dir.parent, ignore_errors=True)


def evict_local_cache(
    *,
    evict_archives: bool = True,
    keep_archives_over_mb: int = 500,
    evict_raw_datasets: bool = False,
    dry_run: bool = False,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Evict unpacked workspaces and R2-verified archives (< keep_archives_over_mb) to free disk.

    Safety invariant: NEVER deletes any archive or raw data file unless its exact object key and
    byte size are confirmed present in Cloudflare R2 (`r2://gender-pay-gap`). Any C:\\ copy of a
    large archive (>= keep_archives_over_mb) is migrated to F:\\ store_root() before deletion.
    """
    cfg = settings or get_settings()
    remote = list_r2_objects(settings=cfg)
    sroot = store_root()
    threshold_bytes = keep_archives_over_mb * 1024 * 1024

    bytes_freed_c = 0
    bytes_freed_store = 0
    bytes_migrated_to_store = 0
    studies_evicted = 0
    large_archives_kept_on_store: list[str] = []

    # 1. Process all study upstream folders across both C:\ REPLICATIONS_DIR and F:\ store_root()
    all_study_ids = sorted(
        {
            p.parents[0].name
            for r in (REPLICATIONS_DIR, sroot / "replications")
            if r.exists()
            for p in r.glob("*/upstream")
        }
    )

    for sid in all_study_ids:
        c_up = REPLICATIONS_DIR / sid / "upstream"
        f_up = sroot / "replications" / sid / "upstream"

        # Check all local archive files for this study across C:\ and F:\
        local_arcs: dict[str, Path] = {}
        for base in (f_up / "archive", c_up / "archive"):
            if base.exists():
                for p in sorted(base.rglob("*")):
                    if p.is_file():
                        rel = p.relative_to(base).as_posix()
                        local_arcs.setdefault(rel, p)

        prefix = f"replications/{sid}/upstream/archive/"
        r2_arcs = {k: sz for k, sz in remote.items() if k.startswith(prefix)}
        arcs_verified = bool(r2_arcs) and all(
            f"{prefix}{rel}" in remote and remote[f"{prefix}{rel}"] == lpath.stat().st_size
            for rel, lpath in local_arcs.items()
        )
        if not arcs_verified:
            continue

        studies_evicted += 1
        total_arc_bytes = sum(r2_arcs.values())

        # Always evict unpacked extracted/ trees once archives are verified in R2
        for ext_path, is_c in ((c_up / "extracted", True), (f_up / "extracted", False)):
            if ext_path.exists():
                sz = sum(f.stat().st_size for f in ext_path.rglob("*") if f.is_file())
                if not dry_run:
                    shutil.rmtree(ext_path, ignore_errors=True)
                if is_c:
                    bytes_freed_c += sz
                else:
                    bytes_freed_store += sz

        # Handle compressed archive/ copies: NEVER keep on C:\; keep on F:\ only if >= threshold
        keep_on_f = (not evict_archives) or (total_arc_bytes >= threshold_bytes)
        if keep_on_f:
            large_archives_kept_on_store.append(sid)
            if (c_up / "archive").exists():
                for p in sorted((c_up / "archive").rglob("*")):
                    if p.is_file():
                        rel = p.relative_to(c_up / "archive")
                        dest_f = f_up / "archive" / rel
                        sz = p.stat().st_size
                        if not dest_f.exists() or dest_f.stat().st_size != sz:
                            if not dry_run:
                                dest_f.parent.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(p), str(dest_f))
                            bytes_migrated_to_store += sz
                        else:
                            if not dry_run:
                                p.unlink(missing_ok=True)
                        bytes_freed_c += sz
                if not dry_run:
                    shutil.rmtree(c_up, ignore_errors=True)
        else:
            for arc_base, is_c in ((c_up, True), (f_up, False)):
                if arc_base.exists():
                    sz = sum(f.stat().st_size for f in arc_base.rglob("*") if f.is_file())
                    if not dry_run:
                        shutil.rmtree(arc_base, ignore_errors=True)
                    if is_c:
                        bytes_freed_c += sz
                    else:
                        bytes_freed_store += sz

    # 2. Optionally evict R2-verified raw public microdata back to cloud-only
    datasets_evicted: list[str] = []
    if evict_raw_datasets:
        for raw_root, is_c in ((DATA_DIR / "raw", True), (sroot / "data" / "raw", False)):
            if not raw_root.exists() or (
                is_c and raw_root.resolve() == (sroot / "data" / "raw").resolve()
            ):
                continue
            for ds_dir in sorted(raw_root.iterdir()):
                if not ds_dir.is_dir():
                    continue
                files = [f for f in ds_dir.rglob("*") if f.is_file()]
                all_ok = bool(files) and all(
                    f"data/raw/{ds_dir.name}/{f.relative_to(ds_dir).as_posix()}" in remote
                    and remote[f"data/raw/{ds_dir.name}/{f.relative_to(ds_dir).as_posix()}"]
                    == f.stat().st_size
                    for f in files
                )
                if all_ok:
                    sz = sum(f.stat().st_size for f in files)
                    if not dry_run:
                        shutil.rmtree(ds_dir, ignore_errors=True)
                    datasets_evicted.append(ds_dir.name)
                    if is_c:
                        bytes_freed_c += sz
                    else:
                        bytes_freed_store += sz

    return {
        "studies_verified_and_cleaned": studies_evicted,
        "bytes_freed_on_c": bytes_freed_c,
        "mb_freed_on_c": round(bytes_freed_c / 1048576, 1),
        "bytes_freed_on_store": bytes_freed_store,
        "mb_freed_on_store": round(bytes_freed_store / 1048576, 1),
        "mb_migrated_to_f_store": round(bytes_migrated_to_store / 1048576, 1),
        "large_archives_cached_on_f_store": large_archives_kept_on_store,
        "datasets_evicted_to_r2": sorted(set(datasets_evicted)),
    }
