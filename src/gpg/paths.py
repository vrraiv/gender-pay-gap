"""Canonical filesystem paths for the gender-pay-gap repository and off-C: fallback store."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = REPO_ROOT / "catalog"
SHARDS_DIR = CATALOG_DIR / "shards"
REPLICATIONS_DIR = REPO_ROOT / "replications"
DATA_DIR = REPO_ROOT / "data"
INBOX_DIR = REPO_ROOT / "inbox"
LITERATURE_DIR = REPO_ROOT / "literature"
DOCS_DIR = REPO_ROOT / "docs"
LIT_REVIEW_SHARDS_DIR = DOCS_DIR / "lit_review"


def store_root() -> Path:
    """Return the local fallback data/cache root (preferring F:\\devstorage\\gender-pay-gap over C:\\)."""
    env_val = os.environ.get("GPG_STORE_DIR", "").strip()
    if env_val:
        return Path(env_val)
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s.startswith("GPG_STORE_DIR="):
                val = s.split("=", 1)[1].strip().strip("'\"")
                if val:
                    return Path(val)
    f_dev = Path("F:/devstorage")
    if f_dev.exists():
        return f_dev / "gender-pay-gap"
    f_root = Path("F:/")
    if f_root.exists():
        return f_root / "gender-pay-gap-store"
    return REPO_ROOT / ".local_store"


def study_upstream_dir(study_id: str, *, prefer_existing_legacy: bool = False) -> Path:
    """Return the upstream archive/extracted workspace for study_id on the off-C: store."""
    legacy = REPLICATIONS_DIR / study_id / "upstream"
    off_c = store_root() / "replications" / study_id / "upstream"
    if prefer_existing_legacy and not off_c.exists() and legacy.exists():
        return legacy
    return off_c


def ensure_dirs() -> None:
    """Create standard directory trees if they do not exist."""
    sroot = store_root()
    for path in (
        CATALOG_DIR,
        SHARDS_DIR,
        REPLICATIONS_DIR,
        DATA_DIR / "processed",
        DOCS_DIR,
        LIT_REVIEW_SHARDS_DIR,
        sroot / "replications",
        sroot / "data" / "raw",
        sroot / "data" / "interim",
        sroot / "inbox",
        sroot / "literature" / "pdfs" / "downloads",
    ):
        path.mkdir(parents=True, exist_ok=True)
    for p in (DATA_DIR / "raw", DATA_DIR / "interim", INBOX_DIR):
        if not p.exists():
            p.mkdir(parents=True, exist_ok=True)
