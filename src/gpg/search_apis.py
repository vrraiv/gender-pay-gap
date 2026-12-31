"""Open scholarly and data-archive search helpers (OpenAlex, Dataverse, Zenodo, Crossref)."""

from __future__ import annotations

from typing import Any

import httpx

DEFAULT_HEADERS = {
    "User-Agent": "gender-pay-gap-meta-analysis/0.1 (https://github.com/vrraiv/gender-pay-gap)"
}


def search_openalex(query: str, per_page: int = 25, page: int = 1) -> list[dict[str, Any]]:
    """Query OpenAlex works endpoint and return compact bibliographic summaries."""
    url = "https://api.openalex.org/works"
    params = {
        "search": query,
        "per-page": min(per_page, 50),
        "page": page,
        "select": "id,doi,title,publication_year,primary_location,authorships,cited_by_count,open_access",
    }
    with httpx.Client(headers=DEFAULT_HEADERS, timeout=30.0) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        results = resp.json().get("results", [])

    out: list[dict[str, Any]] = []
    for w in results:
        loc = w.get("primary_location") or {}
        src = loc.get("source") or {}
        oa = w.get("open_access") or {}
        authors = [
            (a.get("author") or {}).get("display_name", "")
            for a in w.get("authorships", [])
            if (a.get("author") or {}).get("display_name")
        ]
        out.append(
            {
                "title": w.get("title"),
                "year": w.get("publication_year"),
                "doi": (w.get("doi") or "").removeprefix("https://doi.org/") or None,
                "venue": src.get("display_name") or "",
                "authors": authors,
                "cited_by_count": w.get("cited_by_count", 0),
                "oa_url": oa.get("oa_url"),
            }
        )
    return out


def search_dataverse(
    query: str,
    server_url: str = "https://dataverse.harvard.edu",
    per_page: int = 25,
    start: int = 0,
) -> list[dict[str, Any]]:
    """Search a Dataverse instance (Harvard Dataverse, Borealis, etc.) for datasets."""
    url = f"{server_url.rstrip('/')}/api/search"
    params: dict[str, Any] = {
        "q": query,
        "type": "dataset",
        "per_page": min(per_page, 50),
        "start": start,
    }
    with httpx.Client(headers=DEFAULT_HEADERS, timeout=30.0) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        items = resp.json().get("data", {}).get("items", [])

    return [
        {
            "name": it.get("name"),
            "global_id": it.get("global_id"),
            "url": it.get("url"),
            "published_at": it.get("published_at"),
            "authors": it.get("authors", []),
            "description": (it.get("description") or "")[:400],
            "file_count": it.get("fileCount"),
        }
        for it in items
    ]


def search_zenodo(query: str, size: int = 25, page: int = 1) -> list[dict[str, Any]]:
    """Search Zenodo records for replication packages and datasets."""
    url = "https://zenodo.org/api/records"
    params: dict[str, Any] = {"q": query, "size": min(size, 50), "page": page}
    with httpx.Client(headers=DEFAULT_HEADERS, timeout=30.0) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        hits = resp.json().get("hits", {}).get("hits", [])

    out: list[dict[str, Any]] = []
    for h in hits:
        meta = h.get("metadata", {})
        files = h.get("files", [])
        out.append(
            {
                "record_id": str(h.get("id")),
                "doi": h.get("doi"),
                "title": meta.get("title"),
                "publication_date": meta.get("publication_date"),
                "resource_type": (meta.get("resource_type") or {}).get("type"),
                "access_right": meta.get("access_right"),
                "creators": [c.get("name", "") for c in meta.get("creators", [])],
                "file_count": len(files),
                "total_bytes": sum(int(f.get("size") or 0) for f in files),
                "url": h.get("links", {}).get("self_html")
                or f"https://zenodo.org/records/{h.get('id')}",
            }
        )
    return out
