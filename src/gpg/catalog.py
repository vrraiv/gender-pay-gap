"""Catalog shard merging, canonical deduplication, validation, and CSV/Markdown export."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from gpg.paths import CATALOG_DIR, DATA_DIR, REPLICATIONS_DIR, REPO_ROOT, SHARDS_DIR, ensure_dirs
from gpg.schema import (
    DatasetRecord,
    EstimateRecord,
    ManualRetrievalItem,
    PackageManifest,
    ReplicationPackageRecord,
    StudyRecord,
)

STRAND_ALIASES: dict[str, str] = {
    "firms_sorting_monopsony": "firms_akm_monopsony",
    "firms_monopsony_sorting": "firms_akm_monopsony",
    "child_penalty_parenthood": "child_penalty_hours_family",
    "hours_flexibility_occupational_structure": "child_penalty_hours_family",
    "pay_transparency_policies": "policy_transparency_institutions",
    "pay_transparency_policy": "policy_transparency_institutions",
    "us_trends_decomposition": "surveys_meta_us_trends",
    "education_majors_skills": "surveys_meta_us_trends",
    "bargaining_search_discrimination": "discrimination_experiments_traits",
}

DATASET_ALIASES: dict[str, str] = {
    "cps_morg_epi_nber": "cps_morg",
    "cps_asec_march": "ipums_cps_asec",
    "ipums_cps": "ipums_cps_asec",
    "ipums_usa_acs": "ipums_usa_acs_census",
    "ipums_usa_census_acs": "ipums_usa_acs_census",
    "nls_yw": "nls_young_women_men",
    "us_lehd": "us_census_lehd",
    "canada_ceedd": "statscan_ceedd_lad",
    "statcan_lad": "statscan_ceedd_lad",
    "statscan_lad_ceedd": "statscan_ceedd_lad",
    "danish_ida_registers": "danish_ida",
    "norway_ssb_registers": "norwegian_fd_trygd",
    "norwegian_ssb_registers": "norwegian_fd_trygd",
    "german_iab_liab": "german_iab_siab_liab",
    "german_iab_siab": "german_iab_siab_liab",
    "uk_gpg_employer_reports": "uk_gpg_reporting_service",
    "uk_gpg_reporting": "uk_gpg_reporting_service",
    "lis_microdata": "lis_luxembourg_income_study",
    "hired_com_recruitment_platform": "hired_com_platform",
    "brazil_rais_censo": "brazil_rais",
}


def _norm_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def _canonical_archive_key(url: str | None, doi: str | None) -> str | None:
    blob = f"{url or ''} {doi or ''}".lower()
    m_icpsr = re.search(r"(?:openicpsr/project/|10\.3886/e)(\d{5,7})", blob)
    if m_icpsr:
        return f"openicpsr:{m_icpsr.group(1)}"
    m_dv = re.search(r"(10\.7910/dvn/[a-z0-9]+|10\.5683/sp[0-9]/[a-z0-9]+)", blob)
    if m_dv:
        return f"dataverse:{m_dv.group(1)}"
    m_zen = re.search(r"zenodo(?:\.org/records/|/)(\d+)", blob)
    if m_zen:
        return f"zenodo:{m_zen.group(1)}"
    if url:
        clean = re.sub(r"^https?://", "", url.strip().lower()).rstrip("/")
        if clean:
            return f"url:{clean}"
    return None


def _normalize_archive_source(source: str) -> str:
    low = source.strip().lower()
    if "openicpsr" in low or "icpsr" in low:
        return "openICPSR"
    if "borealis" in low:
        return "Borealis Dataverse"
    if "harvard" in low and "dataverse" in low:
        return "Harvard Dataverse"
    if "zenodo" in low:
        return "Zenodo"
    if low == "osf" or "open science framework" in low:
        return "OSF"
    if "github" in low:
        return "GitHub"
    return source.strip()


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
    # Prefer published journal DOI/year over NBER working-paper DOI when merging title matches
    if (
        (existing.doi or "").startswith("10.3386/")
        and incoming.doi
        and not incoming.doi.startswith("10.3386/")
    ):
        existing, incoming = incoming, existing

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
            data[field] = list(dict.fromkeys([*cur, *val]))
        elif field == "notes" and val and val not in (cur or ""):
            data[field] = f"{cur}; {val}".strip("; ")
    if incoming.replication_status in ("downloaded", "code_downloaded_restricted_data"):
        data["replication_status"] = incoming.replication_status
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
    """Merge all catalog/shards/*.jsonl, deduplicate aliases, and sync replications/*/manifest.json."""
    ensure_dirs()
    manifests = load_local_manifests()
    downloaded_arc_keys = {
        k
        for man in manifests.values()
        if (k := _canonical_archive_key(man.archive_url, man.archive_doi)) is not None
    }

    # 1. Studies (deduplicate by study_id, DOI, and normalized title)
    studies_by_id: dict[str, StudyRecord] = {}
    doi_to_sid: dict[str, str] = {}
    title_to_sid: dict[str, str] = {}
    sid_aliases: dict[str, str] = {}

    existing_master_studies = CATALOG_DIR / "studies.jsonl"
    shard_study_files = sorted(SHARDS_DIR.glob("*_studies.jsonl"))
    sources = (
        shard_study_files
        if shard_study_files
        else ([existing_master_studies] if existing_master_studies.exists() else [])
    )

    for spath in sources:
        for rec in read_jsonl(spath, StudyRecord):
            rec.strand = STRAND_ALIASES.get(rec.strand, rec.strand)
            rec.primary_datasets = list(
                dict.fromkeys(DATASET_ALIASES.get(d, d) for d in rec.primary_datasets)
            )
            orig_id = rec.study_id
            tkey = _norm_title_key(rec.title)

            target_id = orig_id
            if rec.doi and rec.doi.lower() in doi_to_sid:
                target_id = doi_to_sid[rec.doi.lower()]
            elif len(tkey) >= 24 and tkey in title_to_sid:
                target_id = title_to_sid[tkey]

            sid_aliases[orig_id] = target_id
            if target_id in studies_by_id:
                merged = _merge_study(studies_by_id[target_id], rec)
                merged.study_id = target_id
                studies_by_id[target_id] = merged
            else:
                rec.study_id = target_id
                studies_by_id[target_id] = rec

            cur = studies_by_id[target_id]
            if cur.doi:
                doi_to_sid[cur.doi.lower()] = target_id
            if rec.doi:
                doi_to_sid[rec.doi.lower()] = target_id
            if len(tkey) >= 24:
                title_to_sid[tkey] = target_id

    # Sync local manifests into studies
    for sid, man in manifests.items():
        canon_sid = sid_aliases.get(sid, sid)
        if man.doi and man.doi.lower() in doi_to_sid:
            canon_sid = doi_to_sid[man.doi.lower()]
            sid_aliases[sid] = canon_sid
        status_val = (
            "code_downloaded_restricted_data"
            if man.replication_tier == "tier3_code_audit_restricted_data"
            else "downloaded"
        )
        if canon_sid in studies_by_id:
            st = studies_by_id[canon_sid]
            st.replication_status = status_val
            st.replication_tier = man.replication_tier
            st.package_url = st.package_url or man.archive_url
        else:
            studies_by_id[canon_sid] = StudyRecord(
                study_id=canon_sid,
                title=man.title,
                authors=man.authors,
                year=man.year or 0,
                venue=man.venue,
                doi=man.doi,
                replication_status=status_val,
                replication_tier=man.replication_tier,
                package_url=man.archive_url,
                notes=man.notes,
            )

    # 2. Replication packages (deduplicate by package_id and canonical archive key)
    packages_by_id: dict[str, ReplicationPackageRecord] = {}
    arc_key_to_pid: dict[str, str] = {}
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
            pkg.study_id = sid_aliases.get(pkg.study_id, pkg.study_id)
            pkg.archive_source = _normalize_archive_source(pkg.archive_source)
            akey = _canonical_archive_key(pkg.archive_url, pkg.archive_doi)
            target_pid = arc_key_to_pid.get(akey, pkg.package_id) if akey else pkg.package_id
            pkg.package_id = target_pid
            if target_pid in packages_by_id:
                existing_pkg = packages_by_id[target_pid]
                if (
                    existing_pkg.retrieval_status != "downloaded"
                    and pkg.retrieval_status == "downloaded"
                ):
                    packages_by_id[target_pid] = pkg
            else:
                packages_by_id[target_pid] = pkg
            if akey:
                arc_key_to_pid[akey] = target_pid

    for sid, man in manifests.items():
        canon_sid = sid_aliases.get(sid, sid)
        akey = _canonical_archive_key(man.archive_url, man.archive_doi)
        target_pid = arc_key_to_pid.get(akey, sid) if akey else sid
        has_data = man.replication_tier == "tier1_pushbutton"
        prev = packages_by_id.get(target_pid)
        packages_by_id[target_pid] = ReplicationPackageRecord(
            package_id=target_pid,
            study_id=canon_sid,
            title=man.title,
            archive_source=_normalize_archive_source(man.archive_source),
            archive_url=man.archive_url,
            archive_doi=man.archive_doi or (prev.archive_doi if prev else None),
            license=man.license or (prev.license if prev else None),
            languages=man.languages,
            data_included="yes_full"
            if has_data
            else (
                prev.data_included
                if prev and prev.data_included != "unknown"
                else "no_external_or_restricted"
            ),
            retrieval_status="downloaded",
            local_dir=f"replications/{sid}",
            total_files=man.total_files,
            total_bytes=man.total_bytes,
            notes=man.notes or (prev.notes if prev else ""),
        )
        if akey:
            arc_key_to_pid[akey] = target_pid

    # 3. Datasets (canonicalize aliases and merge example_studies)
    datasets_by_id: dict[str, DatasetRecord] = {}
    shard_ds_files = sorted(SHARDS_DIR.glob("*_datasets.jsonl"))
    ds_sources = (
        shard_ds_files
        if shard_ds_files
        else ([CATALOG_DIR / "datasets.jsonl"] if (CATALOG_DIR / "datasets.jsonl").exists() else [])
    )
    for dpath in ds_sources:
        for drec in read_jsonl(dpath, DatasetRecord):
            cid = DATASET_ALIASES.get(drec.dataset_id, drec.dataset_id)
            drec.dataset_id = cid
            drec.example_studies = [sid_aliases.get(s, s) for s in drec.example_studies]
            if cid in datasets_by_id:
                cur = datasets_by_id[cid]
                cur.example_studies = list(
                    dict.fromkeys([*cur.example_studies, *drec.example_studies])
                )
                cur.pay_measures = list(dict.fromkeys([*cur.pay_measures, *drec.pay_measures]))
                if len(drec.notes) > len(cur.notes):
                    cur.notes = drec.notes
                if not cur.url and drec.url:
                    cur.url = drec.url
                if drec.automated_download:
                    cur.automated_download = True
            else:
                datasets_by_id[cid] = drec

    # 4. Manual retrieval queue (deduplicate by archive key / dataset_id, drop downloaded & RDC-only items)
    rdc_dataset_ids = {
        cid for cid, drec in datasets_by_id.items() if drec.access_tier == "restricted_rdc"
    }
    downloaded_raw_datasets = {
        m.parent.name
        for m in (DATA_DIR / "raw").glob("*/manifest.json")
        if (DATA_DIR / "raw").exists()
    }
    manual_by_key: dict[str, ManualRetrievalItem] = {}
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
            if item.study_id:
                item.study_id = sid_aliases.get(item.study_id, item.study_id)
            if item.dataset_id:
                item.dataset_id = DATASET_ALIASES.get(item.dataset_id, item.dataset_id)
            item.source_portal = _normalize_archive_source(item.source_portal)

            # Owner policy: public data only (no RDC applications); skip RDC datasets and already-fetched raw series
            if item.kind == "dataset":
                if item.dataset_id and item.dataset_id in rdc_dataset_ids:
                    continue
                if item.dataset_id and item.dataset_id in downloaded_raw_datasets:
                    continue
                low_block = item.blocker_reason.lower()
                if any(
                    tok in low_block
                    for tok in (
                        "research data cent",
                        "rdc ",
                        "secure enclave",
                        "swedish mona",
                        "casd",
                        "visitinps",
                        "on-site",
                    )
                ):
                    continue

            akey = _canonical_archive_key(item.url, item.doi)
            is_deferred_large = any(
                tok in item.blocker_reason.lower()
                for tok in ("150 mb", "exceed", "4.85 gb", "large", "cap")
            )
            if item.kind in ("replication_package", "journal_supplement"):
                man_existing = manifests.get(item.study_id) if item.study_id else None
                already_full = not is_deferred_large or (
                    man_existing is not None and man_existing.total_bytes > 150 * 1024 * 1024
                )
                if already_full and (
                    (item.study_id and item.study_id in manifests)
                    or (akey and akey in downloaded_arc_keys)
                ):
                    continue

            if item.kind == "dataset" and item.dataset_id:
                dedup_key = f"dataset:{item.dataset_id}"
            elif akey:
                dedup_key = f"{item.kind}:{akey}"
            else:
                dedup_key = f"{item.kind}:{item.item_id}"

            if dedup_key in manual_by_key:
                cur_m = manual_by_key[dedup_key]
                if cur_m.priority != "high" and item.priority == "high":
                    cur_m.priority = "high"
                if len(item.instructions) > len(cur_m.instructions):
                    cur_m.instructions = item.instructions
            else:
                manual_by_key[dedup_key] = item

    studies_sorted = sorted(studies_by_id.values(), key=lambda s: (-s.year, s.study_id))
    packages_sorted = sorted(packages_by_id.values(), key=lambda p: p.package_id)
    datasets_sorted = sorted(datasets_by_id.values(), key=lambda d: d.dataset_id)
    prio_rank = {"high": 0, "medium": 1, "low": 2}
    manual_sorted = sorted(
        manual_by_key.values(), key=lambda m: (prio_rank.get(m.priority, 9), m.kind, m.item_id)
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

    dv_rate_limited = [
        i
        for i in items
        if i.kind in ("replication_package", "journal_supplement")
        and "harvard dataverse" in i.source_portal.lower()
        and ("429" in i.blocker_reason.lower() or "rate" in i.blocker_reason.lower())
    ]
    dv_ids = {i.item_id for i in dv_rate_limited}

    pkg_items = [
        i
        for i in items
        if i.kind in ("replication_package", "journal_supplement") and i.item_id not in dv_ids
    ]
    ds_items = [i for i in items if i.kind == "dataset"]
    pdf_items = [i for i in items if i.kind == "paper_pdf"]

    lines: list[str] = [
        "# Manual Retrieval Queue",
        "",
        "Several major archives in economics require an interactive researcher login, an anti-bot verification step, or a public-use data extract agreement before files can be downloaded. Rather than attempting to bypass access controls or verification gates, the pipeline records every gated package and dataset in `catalog/manual_retrieval.jsonl` and summarizes them below for owner retrieval.",
        "",
        "Once an archive from this list has been downloaded, place it in `inbox/` using the suggested file name and run `uv run gpg ingest --study <study_id> --archive inbox/<filename>` so that its scripts and checksums are added to `replications/<study_id>/`.",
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
        "The table below lists replication deposits on openICPSR (primarily American Economic Association journals and Journal of Labor Economics) and publisher portals that require a signed-in browser session, along with open archives whose raw data bundles exceed the 150 MB Wave 1 automated cap.",
        pkg_items,
    )
    _emit_table(
        "Open Harvard Dataverse packages deferred by rate limiting",
        "These replication packages on Harvard Dataverse are publicly accessible without login, but encountered temporary HTTP 429 rate limiting during concurrent collection. Setting `DATAVERSE_API_TOKEN` in `.env` or running `uv run gpg fetch-queued-dataverse` after the cooldown window pulls them automatically.",
        dv_rate_limited,
    )
    _emit_table(
        "Public-use and scientific-use microdata extracts",
        "The datasets below require accepting statistical agency terms of use or submitting an extract selection through a researcher account before microdata files can be staged in `data/raw/`.",
        ds_items,
    )
    if pdf_items:
        _emit_table(
            "Paywalled manuscripts",
            "The papers below did not have an open-access preprint version located during automated search.",
            pdf_items,
        )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def build_master_estimates() -> dict[str, int]:
    """Merge catalog/estimate_shards/*.jsonl into catalog/estimates.{jsonl,csv} and data/processed/meta_estimates.json."""
    ensure_dirs()
    est_shards_dir = CATALOG_DIR / "estimate_shards"
    est_shards_dir.mkdir(parents=True, exist_ok=True)
    by_id: dict[str, EstimateRecord] = {}

    shard_files = sorted(est_shards_dir.glob("*.jsonl"))
    sources = (
        shard_files
        if shard_files
        else (
            [CATALOG_DIR / "estimates.jsonl"] if (CATALOG_DIR / "estimates.jsonl").exists() else []
        )
    )
    for spath in sources:
        for rec in read_jsonl(spath, EstimateRecord):
            by_id[rec.estimate_id] = rec

    from gpg.reclass import apply_reclassifications, check_rule_counts

    reclassified, reclass_log = apply_reclassifications(list(by_id.values()))
    if shard_files:
        check_rule_counts(reclass_log)
    by_id = {r.estimate_id: r for r in reclassified}
    (CATALOG_DIR / "estimate_reclassification_rules.json").write_text(
        json.dumps(sorted(reclass_log, key=lambda x: (x["rule"], x["estimate_id"])), indent=2),
        encoding="utf-8",
    )

    ordered = sorted(
        by_id.values(),
        key=lambda e: (e.estimand_family, e.study_id, e.estimate_id),
    )

    # Write JSONL (full records including provenance)
    jsonl_path = CATALOG_DIR / "estimates.jsonl"
    lines = [json.dumps(r.model_dump(), ensure_ascii=False) for r in ordered]
    jsonl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    # Write CSV (omitting nested provenance dict for clean tabular CSV)
    csv_rows = []
    for r in ordered:
        d = r.model_dump()
        d.pop("provenance", None)
        csv_rows.append(d)
    pd.DataFrame(csv_rows).to_csv(CATALOG_DIR / "estimates.csv", index=False, encoding="utf-8")

    # Write Curated Dataset Viewer JSON array to data/processed/meta_estimates.json
    # Resolve any R2-evicted replications/<study_id>/upstream/... paths to persistent local
    # harness/results.json or manifest.json so every viewer row opens a live file on disk.
    viewer_rows = []
    for r in ordered:
        d = r.model_dump()
        prov = d.get("provenance")
        if isinstance(prov, dict) and prov.get("file_path"):
            fp = Path(str(prov["file_path"]))
            if not fp.exists():
                orig_fp_norm = str(prov["file_path"]).replace("\\", "/")
                m_pkg = re.search(r"replications/([a-z0-9_]+)/", orig_fp_norm)
                pkg_sid = m_pkg.group(1) if m_pkg else r.study_id
                s_dir = REPLICATIONS_DIR / pkg_sid
                fallback = (
                    s_dir / "harness" / "results.json"
                    if (s_dir / "harness" / "results.json").exists()
                    else s_dir / "manifest.json"
                )
                if fallback.exists():
                    prov = dict(prov)
                    orig_fp = str(prov["file_path"])
                    prov["file_path"] = fallback.as_posix()
                    existing_comment = str(prov.get("comment") or "").strip()
                    note = f"Upstream file mirrored in R2 ({orig_fp})"
                    prov["comment"] = f"{existing_comment}; {note}".strip("; ")
                    d["provenance"] = prov
        viewer_rows.append(d)

    proc_path = DATA_DIR / "processed" / "meta_estimates.json"
    proc_path.parent.mkdir(parents=True, exist_ok=True)
    proc_path.write_text(
        json.dumps(viewer_rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "estimates_total": len(ordered),
        "unique_studies_with_estimates": len({r.study_id for r in ordered}),
        "unique_literature_studies_with_estimates": len(
            {r.study_id for r in ordered if not r.study_id.startswith("phase_b_benchmark_")}
        ),
        "shards_merged": len(shard_files),
    }
