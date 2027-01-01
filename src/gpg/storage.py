"""Push and pull gitignored replication archives and public microdata to Cloudflare R2."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import boto3

from gpg.config import Settings, get_settings
from gpg.paths import DATA_DIR, REPLICATIONS_DIR, REPO_ROOT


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
    """Yield (local_path, r2_object_key) for gitignored upstream archives and microdata.

    We sync unmodified archives (`replications/*/upstream/archive/*`) rather than unpacked
    `upstream/extracted/*` trees so object counts stay low and unpacking remains deterministic.
    """
    if scope in ("all", "replications") and REPLICATIONS_DIR.exists():
        for arc_dir in sorted(REPLICATIONS_DIR.glob("*/upstream/archive")):
            study_id = arc_dir.parents[1].name
            if study_id.startswith("_"):
                continue
            for fpath in sorted(arc_dir.rglob("*")):
                if fpath.is_file():
                    rel = fpath.relative_to(arc_dir).as_posix()
                    yield (fpath, f"replications/{study_id}/upstream/archive/{rel}")

    if scope in ("all", "data") and DATA_DIR.exists():
        for subdir in ("raw", "interim", "processed"):
            target = DATA_DIR / subdir
            if not target.exists():
                continue
            for fpath in sorted(target.rglob("*")):
                if fpath.is_file() and not fpath.name.startswith("."):
                    rel = fpath.relative_to(REPO_ROOT).as_posix()
                    yield (fpath, rel)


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
    """Upload local archives and microdata to Cloudflare R2, skipping matching byte sizes."""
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


def pull_from_r2(
    *,
    prefix: str = "",
    overwrite: bool = False,
    dry_run: bool = False,
    settings: Settings | None = None,
) -> dict[str, int]:
    """Download objects from R2 into their matching local paths (`replications/` and `data/`)."""
    cfg = settings or get_settings()
    remote = list_r2_objects(prefix=prefix, settings=cfg)
    s3 = None if dry_run else get_s3_client(cfg)
    downloaded = 0
    skipped = 0
    downloaded_bytes = 0

    for key, rsize in sorted(remote.items()):
        if not (key.startswith("replications/") or key.startswith("data/")):
            continue
        dest = REPO_ROOT / key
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
