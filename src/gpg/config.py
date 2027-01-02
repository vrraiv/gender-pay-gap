"""Project settings, R2 storage configuration, and local R binary resolution."""

from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from gpg.paths import REPO_ROOT


class R2Settings(BaseSettings):
    """Cloudflare R2 S3-compatible credentials loaded from .env or environment."""

    model_config = SettingsConfigDict(
        env_prefix="R2_",
        env_file=str(REPO_ROOT / ".env"),
        extra="ignore",
    )

    account_id: str | None = None
    access_key_id: str | None = None
    secret_access_key: str | None = None
    bucket: str = "gender-pay-gap"

    @field_validator("account_id")
    @classmethod
    def _bare_account_id(cls, value: str | None) -> str | None:
        """Accept either a bare account ID or a full r2.cloudflarestorage.com endpoint URL."""
        if value is None:
            return None
        v = value.strip()
        v = v.removeprefix("https://").removeprefix("http://")
        v = v.split("/", 1)[0].split(".", 1)[0]
        return v or None

    @property
    def configured(self) -> bool:
        return all((self.account_id, self.access_key_id, self.secret_access_key, self.bucket))

    @property
    def endpoint_url(self) -> str:
        return f"https://{self.account_id}.r2.cloudflarestorage.com"


class Settings(BaseSettings):
    """Top-level settings for the gender-pay-gap pipeline."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        extra="ignore",
    )

    dataverse_api_token: str | None = Field(default=None, alias="DATAVERSE_API_TOKEN")
    openalex_mailto: str | None = Field(default=None, alias="OPENALEX_MAILTO")
    rscript_path: str | None = Field(default=None, alias="RSCRIPT_PATH")
    store_dir: str | None = Field(default=None, alias="GPG_STORE_DIR")
    r2: R2Settings = Field(default_factory=R2Settings)

    def resolve_store_dir(self) -> Path:
        """Resolve off-C: fallback data store and on-demand R2 scratch directory."""
        if self.store_dir:
            return Path(self.store_dir)
        f_dev = Path("F:/devstorage")
        if f_dev.exists():
            return f_dev / "gender-pay-gap"
        f_root = Path("F:/")
        if f_root.exists():
            return f_root / "gender-pay-gap-store"
        return REPO_ROOT / ".local_store"

    def resolve_rscript(self) -> Path | None:
        """Locate Rscript on PATH, RSCRIPT_PATH, or standard Windows R installations."""
        if self.rscript_path and Path(self.rscript_path).exists():
            return Path(self.rscript_path)
        on_path = shutil.which("Rscript")
        if on_path:
            return Path(on_path)
        prog_r = Path("C:/Program Files/R")
        if prog_r.exists():
            candidates = sorted(prog_r.glob("R-*/bin/Rscript.exe"), reverse=True)
            if candidates:
                return candidates[0]
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached project settings."""
    return Settings()
