"""Ingestion, archive fetching, and script auditing for replication packages."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import httpx

from gpg.config import get_settings
from gpg.paths import DATA_DIR, INBOX_DIR, REPLICATIONS_DIR, study_upstream_dir
from gpg.schema import (
    FileInventoryEntry,
    ManualRetrievalItem,
    PackageManifest,
    ReplicationTier,
    slugify_id,
)

CODE_EXTENSIONS: dict[str, tuple[str, str]] = {
    ".do": ("code_stata", "stata"),
    ".ado": ("code_stata", "stata"),
    ".sthlp": ("documentation", "stata"),
    ".r": ("code_r", "r"),
    ".rmd": ("code_r", "r"),
    ".qmd": ("code_r", "r"),
    ".py": ("code_python", "python"),
    ".ipynb": ("code_python", "python"),
    ".m": ("code_matlab", "matlab"),
    ".sas": ("code_sas", "sas"),
    ".jl": ("code_julia", "julia"),
    ".f": ("code_fortran", "fortran"),
    ".f90": ("code_fortran", "fortran"),
    ".sh": ("code_shell", "shell"),
    ".ps1": ("code_shell", "powershell"),
}

DATA_EXTENSIONS: dict[str, str] = {
    ".dta": "data_stata",
    ".csv": "data_tabular",
    ".tsv": "data_tabular",
    ".tab": "data_tabular",
    ".parquet": "data_tabular",
    ".xlsx": "data_tabular",
    ".xls": "data_tabular",
    ".rds": "data_r",
    ".rda": "data_r",
    ".rdata": "data_r",
    ".sav": "data_spss",
    ".sas7bdat": "data_sas",
    ".mat": "data_matlab",
}

DOC_EXTENSIONS = {".md", ".txt", ".pdf", ".doc", ".docx", ".tex", ".html", ".rtf"}

ENTRYPOINT_PATTERNS = re.compile(
    r"(^|/)(00[_-]|0[_-]master|master|main|run[_-]?all|run\.|replicate|makefile)",
    re.IGNORECASE,
)

STATA_CMD_LIST = (
    "reghdfe",
    "ivreghdfe",
    "oaxaca",
    "rifhdreg",
    "estout",
    "esttab",
    "outreg2",
    "qreg2",
    "sqreg",
    "heckman",
    "did_multiplegt",
    "csdid",
    "eventstudyinteract",
    "binscatter",
    "coefplot",
    "ftools",
    "gtools",
)


class GatedArchiveError(RuntimeError):
    """Raised when an archive requires authentication, Turnstile/CAPTCHA, or human action."""


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_file(rel_path: str) -> tuple[str, str | None]:
    """Classify a relative path into (role, language)."""
    lower = rel_path.lower()
    name = Path(lower).name
    suffix = Path(lower).suffix
    if name in ("makefile", "gnumakefile"):
        return ("code_build", "make")
    if name.startswith("readme") or name.startswith("license") or name.startswith("codebook"):
        return ("documentation", None)
    if suffix in CODE_EXTENSIONS:
        return CODE_EXTENSIONS[suffix]
    if suffix in DATA_EXTENSIONS:
        return (DATA_EXTENSIONS[suffix], None)
    if suffix in DOC_EXTENSIONS:
        return ("documentation", None)
    return ("other", None)


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    """Extract a zip file safely without path traversal, recursively unpacking nested zips once."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            if member.filename.startswith("__MACOSX/"):
                continue
            target = (dest_dir / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe zip path detected: {member.filename}")
            zf.extract(member, dest_dir)

    # Unpack immediate child zips (common in Dataverse/Zenodo bundles) one level deep
    for nested_zip in list(dest_dir.rglob("*.zip")):
        nested_target = nested_zip.with_suffix("")
        if not nested_target.exists():
            try:
                nested_target.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(nested_zip, "r") as nzf:
                    for member in nzf.infolist():
                        if member.filename.startswith("__MACOSX/"):
                            continue
                        t = (nested_target / member.filename).resolve()
                        if str(t).startswith(str(nested_target.resolve())):
                            nzf.extract(member, nested_target)
            except zipfile.BadZipFile:
                pass


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    """Extract a tar/tar.gz archive without path traversal."""
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_dir / member.name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe tar path detected: {member.name}")
            if member.issym() or member.islnk():
                continue
            tf.extract(member, dest_dir, filter="data")


def _safe_extract_7z(archive_path: Path, dest_dir: Path) -> None:
    """Extract a .7z archive using system libarchive tar."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["tar", "-xf", str(archive_path), "-C", str(dest_dir)],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to extract 7z archive {archive_path.name}: {proc.stderr}")
    for nested_zip in list(dest_dir.rglob("*.zip")):
        nested_target = nested_zip.with_suffix("")
        if not nested_target.exists():
            try:
                nested_target.mkdir(parents=True, exist_ok=True)
                _safe_extract_zip(nested_zip, nested_target)
            except Exception:
                pass


def unpack_archive_file(dest_arc: Path, extracted_dir: Path) -> None:
    """Unpack a single archive (.zip, .tar*, .7z) or copy a plain file into extracted_dir."""
    lower_name = dest_arc.name.lower()
    if lower_name.endswith(".zip") and zipfile.is_zipfile(dest_arc):
        _safe_extract_zip(dest_arc, extracted_dir)
    elif lower_name.endswith((".tar.gz", ".tgz", ".tar", ".tar.bz2", ".tar.xz")):
        _safe_extract_tar(dest_arc, extracted_dir)
    elif lower_name.endswith(".7z"):
        _safe_extract_7z(dest_arc, extracted_dir)
    else:
        extracted_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dest_arc, extracted_dir / dest_arc.name)


def build_inventory(extracted_dir: Path) -> list[FileInventoryEntry]:
    """Walk an extracted directory and compute SHA-256 + role classification for every file."""
    entries: list[FileInventoryEntry] = []
    if not extracted_dir.exists():
        return entries
    for file_path in sorted(extracted_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(extracted_dir).as_posix()
        role, lang = classify_file(rel)
        entries.append(
            FileInventoryEntry(
                relative_path=rel,
                size_bytes=file_path.stat().st_size,
                sha256=sha256_file(file_path),
                role=role,
                language=lang,
            )
        )
    return entries


def detect_entrypoints(entries: list[FileInventoryEntry]) -> list[str]:
    """Identify probable master execution scripts inside an inventory."""
    candidates: list[str] = []
    for entry in entries:
        if entry.role.startswith("code_") and ENTRYPOINT_PATTERNS.search(entry.relative_path):
            candidates.append(entry.relative_path)
    if not candidates:
        code_files = [e.relative_path for e in entries if e.role.startswith("code_")]
        if len(code_files) <= 5:
            candidates = code_files
    return sorted(candidates)


def scan_dependencies(
    extracted_dir: Path, entries: list[FileInventoryEntry]
) -> dict[str, list[str]]:
    """Scan code files for external packages in Stata, R, and Python."""
    stata_pkgs: set[str] = set()
    r_pkgs: set[str] = set()
    py_pkgs: set[str] = set()

    r_lib_re = re.compile(r"\b(?:library|require)\s*\(\s*['\"]?([A-Za-z0-9._]+)['\"]?\s*\)")
    stata_ssc_re = re.compile(r"\bssc\s+install\s+([A-Za-z0-9_]+)", re.IGNORECASE)
    py_imp_re = re.compile(r"^\s*(?:import|from)\s+([A-Za-z0-9_]+)", re.MULTILINE)

    for entry in entries:
        if not entry.role.startswith("code_") or entry.size_bytes > 2_000_000:
            continue
        path = extracted_dir / entry.relative_path
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if entry.language == "stata":
            for match in stata_ssc_re.finditer(text):
                stata_pkgs.add(match.group(1).lower())
            lower_text = text.lower()
            for cmd in STATA_CMD_LIST:
                if re.search(rf"\b{cmd}\b", lower_text):
                    stata_pkgs.add(cmd)
        elif entry.language == "r":
            for match in r_lib_re.finditer(text):
                r_pkgs.add(match.group(1))
        elif entry.language == "python":
            for match in py_imp_re.finditer(text):
                py_pkgs.add(match.group(1))

    result: dict[str, list[str]] = {}
    if stata_pkgs:
        result["stata"] = sorted(stata_pkgs)
    if r_pkgs:
        result["r"] = sorted(r_pkgs)
    if py_pkgs:
        result["python"] = sorted(py_pkgs)
    return result


def infer_tier(entries: list[FileInventoryEntry], default_tier: ReplicationTier) -> ReplicationTier:
    """Infer whether data files are bundled inside the replication package."""
    has_code = any(e.role.startswith("code_") for e in entries)
    has_data = any(e.role.startswith("data_") for e in entries)
    if has_code and has_data and default_tier == "tier1_pushbutton":
        return "tier1_pushbutton"
    if has_code and not has_data and default_tier == "tier1_pushbutton":
        return "tier3_code_audit_restricted_data"
    return default_tier


def write_notes_if_missing(study_dir: Path, manifest: PackageManifest) -> None:
    """Create replications/<study_id>/NOTES.md if one does not exist yet."""
    notes_path = study_dir / "NOTES.md"
    if notes_path.exists():
        return
    authors_str = ", ".join(manifest.authors) if manifest.authors else "Authors TBD"
    year_str = str(manifest.year) if manifest.year else "n.d."
    langs = ", ".join(manifest.languages) if manifest.languages else "none detected"
    entrypoints = (
        ", ".join(f"`{p}`" for p in manifest.entrypoint_scripts)
        if manifest.entrypoint_scripts
        else "none automatically detected"
    )
    dep_lines = []
    for lang, pkgs in manifest.detected_dependencies.items():
        dep_lines.append(f"{lang} ({', '.join(pkgs[:15])})")
    deps_str = "; ".join(dep_lines) if dep_lines else "none detected"

    content = f"""# Replication Notes: `{manifest.study_id}`

## Citation and source

- **Paper:** {authors_str} ({year_str}), "{manifest.title}"{f", {manifest.venue}" if manifest.venue else ""}
- **DOI:** {manifest.doi or "not recorded"}
- **Archive:** {manifest.archive_source} ({manifest.archive_url})
- **Licence:** {manifest.license or "see upstream archive"}
- **Replication tier:** `{manifest.replication_tier}`

## Program structure and dependencies

- **Total files inventoried:** {manifest.total_files} ({manifest.total_bytes:,} bytes)
- **Languages detected:** {langs}
- **Probable entry-point scripts:** {entrypoints}
- **Detected package dependencies:** {deps_str}

## Audit log

- **Status:** `downloaded_and_inventoried`
- **Notes:** {manifest.notes or "Upstream package retrieved and hashed into inventory.json."}
"""
    notes_path.write_text(content, encoding="utf-8")


def ingest_files_into_study(
    *,
    study_id: str,
    source_files: list[Path],
    title: str,
    archive_source: str,
    archive_url: str,
    authors: list[str] | None = None,
    year: int | None = None,
    venue: str = "",
    doi: str | None = None,
    archive_doi: str | None = None,
    license_name: str | None = None,
    replication_tier: ReplicationTier = "tier1_pushbutton",
    required_datasets: list[str] | None = None,
    notes: str = "",
    overwrite: bool = False,
) -> PackageManifest:
    """Stage downloaded archives or raw scripts into replications/<study_id>/ and write manifests."""
    sid = slugify_id(study_id)
    study_dir = REPLICATIONS_DIR / sid
    manifest_path = study_dir / "manifest.json"
    if manifest_path.exists() and not overwrite:
        return PackageManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    up_dir = study_upstream_dir(sid)
    archive_dir = up_dir / "archive"
    extracted_dir = up_dir / "extracted"
    harness_dir = study_dir / "harness"
    if overwrite and up_dir.exists():
        shutil.rmtree(up_dir)
    for d in (study_dir, archive_dir, extracted_dir, harness_dir):
        d.mkdir(parents=True, exist_ok=True)

    archive_names: list[str] = []
    archive_hashes: dict[str, str] = {}

    for src in source_files:
        dest_arc = archive_dir / src.name
        if src.resolve() != dest_arc.resolve():
            shutil.copy2(src, dest_arc)
        archive_names.append(dest_arc.name)
        archive_hashes[dest_arc.name] = sha256_file(dest_arc)
        unpack_archive_file(dest_arc, extracted_dir)

    entries = build_inventory(extracted_dir)
    languages = sorted({e.language for e in entries if e.language})
    entrypoints = detect_entrypoints(entries)
    deps = scan_dependencies(extracted_dir, entries)
    tier = infer_tier(entries, replication_tier)

    manifest = PackageManifest(
        study_id=sid,
        title=title,
        authors=authors or [],
        year=year,
        venue=venue,
        doi=doi,
        archive_source=archive_source,
        archive_url=archive_url,
        archive_doi=archive_doi,
        license=license_name,
        retrieval_status="downloaded",
        replication_tier=tier,
        languages=languages,
        entrypoint_scripts=entrypoints,
        detected_dependencies=deps,
        required_datasets=required_datasets or [],
        retrieved_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        archive_filenames=archive_names,
        archive_sha256=archive_hashes,
        total_files=len(entries),
        total_bytes=sum(e.size_bytes for e in entries),
        notes=notes,
    )

    manifest_path.write_text(json.dumps(manifest.model_dump(), indent=2), encoding="utf-8")
    inventory_path = study_dir / "inventory.json"
    inventory_path.write_text(
        json.dumps([e.model_dump() for e in entries], indent=2), encoding="utf-8"
    )
    write_notes_if_missing(study_dir, manifest)
    return manifest


def _check_response_not_gated(resp: httpx.Response, url: str) -> None:
    """Abort cleanly if an endpoint requires sign-in or serves an anti-bot challenge."""
    if resp.status_code in (401, 403):
        raise GatedArchiveError(
            f"HTTP {resp.status_code} at {url} (authentication or access restriction)."
        )
    resp.raise_for_status()
    ctype = resp.headers.get("content-type", "").lower()
    if "text/html" in ctype:
        snippet = resp.text[:4000].lower()
        if any(
            marker in snippet
            for marker in (
                "cf-turnstile",
                "challenge-platform",
                "just a moment...",
                "verify you are human",
                "g-recaptcha",
                "hcaptcha",
                "login required",
                "sign in to download",
            )
        ):
            raise GatedArchiveError(
                f"Interactive login or anti-bot gate detected at {url}; route to manual_retrieval."
            )


def _download_stream_to_file(client: httpx.Client, url: str, dest: Path, max_bytes: int) -> Path:
    """Stream an open HTTP resource to disk with size and anti-gate checks."""
    with client.stream("GET", url, follow_redirects=True) as resp:
        if resp.status_code in (401, 403):
            raise GatedArchiveError(f"HTTP {resp.status_code} at {url}")
        resp.raise_for_status()
        clen = resp.headers.get("content-length")
        if clen and int(clen) > max_bytes:
            raise GatedArchiveError(
                f"Remote file ({int(clen):,} bytes) exceeds Wave-1 auto-fetch cap ({max_bytes:,} bytes)."
            )
        ctype = resp.headers.get("content-type", "").lower()
        total = 0
        first_chunk = b""
        with dest.open("wb") as out:
            for chunk in resp.iter_bytes(chunk_size=262_144):
                if not first_chunk:
                    first_chunk = chunk[:4096]
                    if "text/html" in ctype:
                        low = first_chunk.decode("utf-8", errors="ignore").lower()
                        if any(
                            m in low
                            for m in (
                                "cf-turnstile",
                                "just a moment",
                                "verify you are human",
                                "sign in",
                                "<html",
                            )
                        ) and not dest.name.lower().endswith(".html"):
                            raise GatedArchiveError(
                                f"Expected archive/data at {url} but received HTML login/challenge page."
                            )
                total += len(chunk)
                if total > max_bytes:
                    raise GatedArchiveError(f"Stream from {url} exceeded {max_bytes:,} bytes cap.")
                out.write(chunk)
    return dest


def fetch_url_package(
    *,
    study_id: str,
    url: str,
    title: str,
    archive_source: str = "Direct URL",
    filename: str | None = None,
    authors: list[str] | None = None,
    year: int | None = None,
    venue: str = "",
    doi: str | None = None,
    license_name: str | None = None,
    replication_tier: ReplicationTier = "tier1_pushbutton",
    max_mb: int = 150,
    notes: str = "",
    overwrite: bool = False,
) -> PackageManifest:
    """Download a single open archive or script URL and ingest it into replications/<study_id>/."""
    sid = slugify_id(study_id)
    manifest_path = REPLICATIONS_DIR / sid / "manifest.json"
    if manifest_path.exists() and not overwrite:
        return PackageManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    tmp_dir = study_upstream_dir(sid) / "archive"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    inferred_name = filename or Path(url.split("?")[0]).name or f"{sid}.zip"
    dest = tmp_dir / inferred_name

    headers = {"User-Agent": "gender-pay-gap-meta-analysis/0.1 (academic research archive)"}
    with httpx.Client(headers=headers, timeout=90.0, follow_redirects=True) as client:
        try:
            _download_stream_to_file(client, url, dest, max_mb * 1024 * 1024)
        except Exception:
            if dest.exists():
                dest.unlink(missing_ok=True)
            raise

    return ingest_files_into_study(
        study_id=sid,
        source_files=[dest],
        title=title,
        archive_source=archive_source,
        archive_url=url,
        authors=authors,
        year=year,
        venue=venue,
        doi=doi,
        license_name=license_name,
        replication_tier=replication_tier,
        notes=notes,
        overwrite=overwrite,
    )


def fetch_dataverse_package(
    *,
    study_id: str,
    persistent_id: str,
    server_url: str = "https://dataverse.harvard.edu",
    title: str | None = None,
    authors: list[str] | None = None,
    year: int | None = None,
    venue: str = "",
    doi: str | None = None,
    max_mb: int = 150,
    notes: str = "",
    overwrite: bool = False,
) -> PackageManifest:
    """Download open files from a Dataverse v1 dataset (Harvard Dataverse, Borealis, etc.)."""
    sid = slugify_id(study_id)
    manifest_path = REPLICATIONS_DIR / sid / "manifest.json"
    if manifest_path.exists() and not overwrite:
        return PackageManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    pid = persistent_id.strip()
    if pid.startswith("https://doi.org/"):
        pid = "doi:" + pid.removeprefix("https://doi.org/")
    elif not pid.startswith(("doi:", "hdl:")):
        pid = "doi:" + pid

    base = server_url.rstrip("/")
    meta_url = f"{base}/api/datasets/:persistentId/?persistentId={quote(pid, safe=':/')}"
    headers = {"User-Agent": "gender-pay-gap-meta-analysis/0.1 (academic research)"}
    dv_token = (
        os.environ.get("DATAVERSE_API_TOKEN") or get_settings().dataverse_api_token or ""
    ).strip()
    if dv_token and "dataverse.harvard.edu" in base:
        headers["X-Dataverse-key"] = dv_token

    with httpx.Client(headers=headers, timeout=90.0, follow_redirects=True) as client:
        resp = client.get(meta_url)
        _check_response_not_gated(resp, meta_url)
        payload = resp.json().get("data", {})
        latest = payload.get("latestVersion", {})
        license_obj = latest.get("license", {})
        license_name = (
            license_obj.get("name")
            if isinstance(license_obj, dict)
            else (str(license_obj) if license_obj else latest.get("termsOfUse", "Dataverse Terms"))
        )

        # Extract title if not passed
        dv_title = title
        if not dv_title:
            for field in latest.get("metadataBlocks", {}).get("citation", {}).get("fields", []):
                if field.get("typeName") == "title":
                    dv_title = field.get("value")
                    break
        dv_title = dv_title or sid

        files_meta = latest.get("files", [])
        if not files_meta:
            raise GatedArchiveError(f"No downloadable files listed in Dataverse dataset {pid}")

        restricted = [f for f in files_meta if f.get("restricted")]
        open_files = [f for f in files_meta if not f.get("restricted")]
        if not open_files:
            raise GatedArchiveError(f"All {len(restricted)} files in {pid} are marked restricted.")

        tmp_dir = study_upstream_dir(sid) / "archive"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[Path] = []
        budget_bytes = max_mb * 1024 * 1024
        spent_bytes = 0

        for fmeta in open_files:
            df = fmeta.get("dataFile", {})
            fid = df.get("id")
            fname = df.get("originalFileName") or df.get("filename") or f"file_{fid}"
            fsize = int(df.get("filesize") or 0)
            if spent_bytes + fsize > budget_bytes:
                # Always try to grab code/docs even when large data files exceed cap
                role, _ = classify_file(fname)
                if not (role.startswith("code_") or role == "documentation"):
                    continue
            dl_url = f"{base}/api/access/datafile/{fid}?format=original"
            dest = tmp_dir / Path(fname).name
            try:
                _download_stream_to_file(client, dl_url, dest, budget_bytes - spent_bytes)
                spent_bytes += dest.stat().st_size
                downloaded.append(dest)
            except GatedArchiveError:
                # Retry without ?format=original for tabular files
                dl_url_tab = f"{base}/api/access/datafile/{fid}"
                _download_stream_to_file(client, dl_url_tab, dest, budget_bytes - spent_bytes)
                spent_bytes += dest.stat().st_size
                downloaded.append(dest)

        if not downloaded:
            raise GatedArchiveError(
                f"Files in {pid} exceeded size cap ({max_mb} MB) or could not be fetched."
            )

    extra_note = notes
    if restricted:
        extra_note = (
            f"{notes} ({len(restricted)} restricted file(s) skipped; {len(downloaded)} open file(s) retrieved)."
        ).strip()

    archive_source = "Borealis Dataverse" if "borealisdata.ca" in base else "Harvard Dataverse"
    return ingest_files_into_study(
        study_id=sid,
        source_files=downloaded,
        title=dv_title,
        archive_source=archive_source,
        archive_url=f"https://doi.org/{pid.removeprefix('doi:')}",
        authors=authors,
        year=year,
        venue=venue,
        doi=doi,
        archive_doi=pid.removeprefix("doi:"),
        license_name=license_name,
        notes=extra_note,
        overwrite=overwrite,
    )


def fetch_zenodo_package(
    *,
    study_id: str,
    record_id: str,
    title: str | None = None,
    authors: list[str] | None = None,
    year: int | None = None,
    venue: str = "",
    doi: str | None = None,
    max_mb: int = 150,
    notes: str = "",
    overwrite: bool = False,
) -> PackageManifest:
    """Download open files from a Zenodo record via the Zenodo REST API."""
    sid = slugify_id(study_id)
    manifest_path = REPLICATIONS_DIR / sid / "manifest.json"
    if manifest_path.exists() and not overwrite:
        return PackageManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    rid = re.sub(r"[^0-9]", "", record_id)
    api_url = f"https://zenodo.org/api/records/{rid}"
    headers = {"User-Agent": "gender-pay-gap-meta-analysis/0.1 (academic research)"}

    with httpx.Client(headers=headers, timeout=90.0, follow_redirects=True) as client:
        resp = client.get(api_url)
        _check_response_not_gated(resp, api_url)
        data = resp.json()
        meta = data.get("metadata", {})
        z_title = title or meta.get("title") or sid
        z_authors = authors or [
            c.get("name", "") for c in meta.get("creators", []) if c.get("name")
        ]
        lic = (
            (meta.get("license") or {}).get("id") if isinstance(meta.get("license"), dict) else None
        )
        z_doi = data.get("doi")
        files = data.get("files", [])
        if not files:
            raise GatedArchiveError(f"Zenodo record {rid} has no publicly accessible files.")

        tmp_dir = study_upstream_dir(sid) / "archive"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[Path] = []
        budget_bytes = max_mb * 1024 * 1024
        spent_bytes = 0

        for fobj in files:
            fname = fobj.get("key") or "archive.bin"
            fsize = int(fobj.get("size") or 0)
            dl_url = (fobj.get("links") or {}).get("self")
            if not dl_url:
                continue
            if spent_bytes + fsize > budget_bytes:
                role, _ = classify_file(fname)
                if not (role.startswith("code_") or role == "documentation"):
                    continue
            dest = tmp_dir / Path(fname).name
            _download_stream_to_file(client, dl_url, dest, budget_bytes - spent_bytes)
            spent_bytes += dest.stat().st_size
            downloaded.append(dest)

        if not downloaded:
            raise GatedArchiveError(f"Zenodo record {rid} files exceeded {max_mb} MB cap.")

    return ingest_files_into_study(
        study_id=sid,
        source_files=downloaded,
        title=z_title,
        archive_source="Zenodo",
        archive_url=f"https://zenodo.org/records/{rid}",
        authors=z_authors,
        year=year,
        venue=venue,
        doi=doi,
        archive_doi=z_doi,
        license_name=lic,
        notes=notes,
        overwrite=overwrite,
    )


def fetch_github_package(
    *,
    study_id: str,
    repo: str,
    title: str | None = None,
    authors: list[str] | None = None,
    year: int | None = None,
    venue: str = "",
    doi: str | None = None,
    max_mb: int = 150,
    notes: str = "",
    overwrite: bool = False,
) -> PackageManifest:
    """Download a public GitHub replication repository tarball/zipball via GitHub REST API."""
    sid = slugify_id(study_id)
    manifest_path = REPLICATIONS_DIR / sid / "manifest.json"
    if manifest_path.exists() and not overwrite:
        return PackageManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    clean_repo = repo.strip().removeprefix("https://github.com/").strip("/")
    meta_url = f"https://api.github.com/repos/{clean_repo}"
    headers = {"User-Agent": "gender-pay-gap-meta-analysis/0.1"}

    with httpx.Client(headers=headers, timeout=90.0, follow_redirects=True) as client:
        resp = client.get(meta_url)
        _check_response_not_gated(resp, meta_url)
        info = resp.json()
        default_branch = info.get("default_branch", "main")
        lic = (info.get("license") or {}).get("spdx_id")
        gh_title = title or info.get("description") or clean_repo
        zip_url = f"https://codeload.github.com/{clean_repo}/zip/refs/heads/{default_branch}"

        tmp_dir = study_upstream_dir(sid) / "archive"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        dest = tmp_dir / f"{clean_repo.replace('/', '_')}_{default_branch}.zip"
        _download_stream_to_file(client, zip_url, dest, max_mb * 1024 * 1024)

    return ingest_files_into_study(
        study_id=sid,
        source_files=[dest],
        title=gh_title,
        archive_source="GitHub",
        archive_url=f"https://github.com/{clean_repo}",
        authors=authors,
        year=year,
        venue=venue,
        doi=doi,
        license_name=lic,
        notes=notes,
        overwrite=overwrite,
    )


def match_inbox_file_to_queue(
    file_path: Path, queue: list[ManualRetrievalItem]
) -> ManualRetrievalItem | None:
    """Match a browser-downloaded file or study subfolder in inbox/ against ManualRetrievalItem entries."""
    fname = file_path.name.lower()
    stem = re.sub(r"\.(zip|7z|tar\.gz|tgz|tar|parquet|csv\.gz|csv|dta|dat\.gz)$", "", fname)
    stem_slug = slugify_id(stem) if re.search(r"[a-z0-9]", stem) else ""

    # 1. Exact target_inbox_filename match
    for item in queue:
        if item.target_inbox_filename and item.target_inbox_filename.lower() == fname:
            return item

    # 2. openICPSR numeric project ID (e.g., 112751-V1.zip, E112751V1.zip, openicpsr-198726.zip)
    icpsr_nums = re.findall(r"(?:e|project/|icpsr[-_]?)?(\d{6})", fname)
    for num in icpsr_nums:
        for item in queue:
            hay = f"{item.url} {item.doi or ''} {item.title}".lower()
            if f"/{num}/" in hay or f"e{num}" in hay or f"icpsr{num}" in hay:
                return item

    # 3. Direct publisher filename or Dataverse DVN code match
    for item in queue:
        url_tail = item.url.rstrip("/").split("/")[-1].lower()
        if url_tail and len(url_tail) >= 6 and url_tail == fname:
            return item
        dvn_m = re.search(r"dvn/([a-z0-9]{6})", f"{item.url} {item.doi or ''}".lower())
        if dvn_m and dvn_m.group(1) in fname:
            return item

    # 4. Study ID or Dataset ID slug prefix/containment match
    if stem_slug:
        for item in queue:
            if item.study_id and (
                stem_slug == item.study_id
                or stem_slug.startswith(item.study_id)
                or item.study_id.startswith(stem_slug)
            ):
                return item
            if item.dataset_id and (
                stem_slug == item.dataset_id or stem_slug.startswith(item.dataset_id)
            ):
                return item

        # 5. Author-initials + year (+ optional venue) folder/file match (e.g. BHS-2024-QJE, CPH-2023-econometrica)
        toks = stem_slug.split("_")
        yr_tok = next((t for t in toks if re.fullmatch(r"(19|20)\d{2}", t)), None)
        init_tok = toks[0] if toks and toks[0].isalpha() and 2 <= len(toks[0]) <= 5 else ""
        if init_tok and yr_tok:
            for item in queue:
                if not item.study_id or yr_tok not in item.study_id:
                    continue
                sid_words = [
                    w
                    for w in item.study_id.split("_")
                    if w.isalpha() and w not in {"et", "al", "etal"}
                ]
                initials = "".join(w[0] for w in sid_words[: len(init_tok)])
                if initials == init_tok:
                    return item
    return None


def ingest_inbox_files(
    *,
    queue: list[ManualRetrievalItem],
    inbox_dir: Path | None = None,
    raw_data_dir: Path | None = None,
    overwrite: bool = False,
    clean_inbox: bool = True,
) -> dict[str, object]:
    """Scan inbox/ for manually retrieved packages, study folders, and microdata extracts."""
    ibox = inbox_dir or INBOX_DIR
    rdir = raw_data_dir or (DATA_DIR / "raw")
    ibox.mkdir(parents=True, exist_ok=True)

    skip_names = {".gitkeep", "readme.md", ".ds_store", "thumbs.db"}
    file_candidates = [
        p
        for p in sorted(ibox.iterdir())
        if p.is_file()
        and p.name.lower() not in skip_names
        and not p.name.lower().endswith((".crdownload", ".part", ".tmp"))
    ]
    dir_candidates = [
        p for p in sorted(ibox.iterdir()) if p.is_dir() and not p.name.startswith(".")
    ]

    ingested_packages: list[dict[str, object]] = []
    ingested_datasets: list[dict[str, object]] = []
    empty_dirs: list[str] = []
    unmatched: list[str] = []

    work_units: list[tuple[str, Path, list[Path]]] = [(f.name, f, [f]) for f in file_candidates]
    for dpath in dir_candidates:
        sub_files = [
            f
            for f in sorted(dpath.rglob("*"))
            if f.is_file()
            and f.name.lower() not in {".ds_store", "thumbs.db"}
            and not f.name.lower().endswith((".crdownload", ".part", ".tmp"))
        ]
        if not sub_files:
            empty_dirs.append(dpath.name)
            continue
        work_units.append((dpath.name, dpath, sub_files))

    for label, match_target, src_files in work_units:
        matched = match_inbox_file_to_queue(match_target, queue)
        if matched is None:
            for sf in src_files:
                matched = match_inbox_file_to_queue(sf, queue)
                if matched is not None:
                    break
        if matched is None:
            unmatched.append(label)
            continue

        if matched.kind == "dataset" and matched.dataset_id:
            ds_dir = rdir / matched.dataset_id
            ds_dir.mkdir(parents=True, exist_ok=True)
            for fpath in src_files:
                dest = ds_dir / fpath.name
                if fpath.resolve() != dest.resolve():
                    shutil.copy2(fpath, dest)
                if dest.name.lower().endswith(".zip") and zipfile.is_zipfile(dest):
                    _safe_extract_zip(dest, ds_dir)
                elif dest.name.lower().endswith(".7z"):
                    _safe_extract_7z(dest, ds_dir)
            ds_files = [
                p.name
                for p in sorted(ds_dir.rglob("*"))
                if p.is_file() and p.name != "manifest.json"
            ]
            man_payload = {
                "dataset_id": matched.dataset_id,
                "title": matched.title,
                "source_portal": matched.source_portal,
                "url": matched.url,
                "retrieved_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "files": ds_files,
                "total_bytes": sum(
                    p.stat().st_size
                    for p in ds_dir.rglob("*")
                    if p.is_file() and p.name != "manifest.json"
                ),
            }
            (ds_dir / "manifest.json").write_text(
                json.dumps(man_payload, indent=2), encoding="utf-8"
            )
            ingested_datasets.append(
                {
                    "dataset_id": matched.dataset_id,
                    "inbox_item": label,
                    "files_staged": len(ds_files),
                }
            )
            if clean_inbox:
                if match_target.is_dir():
                    shutil.rmtree(match_target, ignore_errors=True)
                else:
                    match_target.unlink(missing_ok=True)
        elif matched.study_id:
            man = ingest_files_into_study(
                study_id=matched.study_id,
                source_files=src_files,
                title=matched.title,
                archive_source=matched.source_portal,
                archive_url=matched.url,
                doi=matched.doi,
                overwrite=overwrite,
            )
            ingested_packages.append(
                {
                    "study_id": man.study_id,
                    "inbox_item": label,
                    "replication_tier": man.replication_tier,
                    "total_files": man.total_files,
                    "total_bytes": man.total_bytes,
                    "languages": man.languages,
                }
            )
            if clean_inbox:
                if match_target.is_dir():
                    shutil.rmtree(match_target, ignore_errors=True)
                else:
                    match_target.unlink(missing_ok=True)
        else:
            unmatched.append(label)

    return {
        "scanned": len(work_units),
        "ingested_packages": ingested_packages,
        "ingested_datasets": ingested_datasets,
        "empty_directories": empty_dirs,
        "unmatched_files": unmatched,
    }
