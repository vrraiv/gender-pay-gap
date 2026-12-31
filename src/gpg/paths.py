"""Canonical filesystem paths for the gender-pay-gap repository."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = REPO_ROOT / "catalog"
SHARDS_DIR = CATALOG_DIR / "shards"
REPLICATIONS_DIR = REPO_ROOT / "replications"
DATA_DIR = REPO_ROOT / "data"
INBOX_DIR = REPO_ROOT / "inbox"
DOCS_DIR = REPO_ROOT / "docs"
LIT_REVIEW_SHARDS_DIR = DOCS_DIR / "lit_review"


def ensure_dirs() -> None:
    """Create standard directory trees if they do not exist."""
    for path in (
        CATALOG_DIR,
        SHARDS_DIR,
        REPLICATIONS_DIR,
        DATA_DIR / "raw",
        DATA_DIR / "interim",
        DATA_DIR / "processed",
        INBOX_DIR,
        DOCS_DIR,
        LIT_REVIEW_SHARDS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
