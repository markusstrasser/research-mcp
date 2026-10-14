"""bioRxiv / medRxiv preprint search with date filtering and keyword matching."""

import logging
from datetime import datetime, timedelta

import httpx

log = logging.getLogger(__name__)

BIORXIV_API = "https://api.biorxiv.org/details"
# Valid servers: "biorxiv", "medrxiv"
# Endpoint: GET /details/{server}/{start_date}/{end_date}/{cursor}
# Optional query param: ?category=genomics


def search_preprints(
    query: str,
    *,
    server: str = "biorxiv",
    days: int = 7,
    category: str | None = None,
    max_results: int = 20,
    client: httpx.Client | None = None,
) -> dict:
    """Search bioRxiv/medRxiv for recent preprints matching keywords.

    The API only supports date range + category filtering, so keyword matching
    is done client-side against title and abstract.

    Args:
        query: Keywords to match in title/abstract. Space-separated terms are
               ANDed together. Empty string returns all papers in the date range.
        server: "biorxiv" or "medrxiv".
        days: Number of days to look back (default 7).
        category: bioRxiv category filter (e.g. "genomics", "bioinformatics",
                  "genetics"). See https://api.biorxiv.org for valid categories.
        max_results: Maximum papers to return after keyword filtering.
        client: Optional httpx.Client to reuse.

    Returns {"results", "matched", "scanned", "total_in_window", "complete"};
    raises RuntimeError when the API request fails.
    """
    if server not in ("biorxiv", "medrxiv"):
        raise ValueError(f"server must be 'biorxiv' or 'medrxiv', got '{server}'")

    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

    # Build keyword patterns (case-insensitive, all terms must match)
    terms = query.lower().split() if query.strip() else []

    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=30)

    try:
        return _fetch_and_filter(
            client, server, start_date, end_date, category, terms, max_results
        )
    finally:
        if own_client:
            client.close()


MAX_SCAN = 3000  # papers per call; a 7-day bioRxiv window holds ~1,500
_PAGE_WORKERS = 4


def _get_page(client: httpx.Client, url: str, params: dict) -> dict:
    try:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, ValueError) as e:
        raise RuntimeError(f"preprint API request failed for {url}: {e}") from e
    msg = (data.get("messages") or [{}])[0]
    if msg.get("status") != "ok" and "collection" not in data:
        # The API reports an empty window as status "no posts found", not an error.
        if "no posts found" in str(msg.get("status", "")).lower():
            return {"collection": [], "total": 0}
        raise RuntimeError(f"preprint API returned {msg or str(data)[:200]}")
    return {"collection": data.get("collection", []), "total": int(msg.get("total") or 0)}


def _fetch_and_filter(
    client: httpx.Client,
    server: str,
    start_date: str,
    end_date: str,
    category: str | None,
    terms: list[str],
    max_results: int,
) -> dict:
    """Scan the date window and keyword-filter it.

    Pages are sized by the API (30 records as of 2026-10; the old code assumed
    100 and stopped after one page, scanning ~2% of a 7-day window). Coverage
    is returned so a capped scan is never mistaken for a complete one.
    """
    from concurrent.futures import ThreadPoolExecutor

    base = f"{BIORXIV_API}/{server}/{start_date}/{end_date}"
    params = {"category": category.lower().replace(" ", "_")} if category else {}

    first = _get_page(client, f"{base}/0", params)
    total, page_size = first["total"], len(first["collection"])
    pages = [first["collection"]]
    if page_size and total > page_size:
        cursors = list(range(page_size, min(total, MAX_SCAN), page_size))
        with ThreadPoolExecutor(_PAGE_WORKERS) as pool:
            pages += [pg["collection"] for pg in
                      pool.map(lambda c: _get_page(client, f"{base}/{c}", params), cursors)]

    scanned, matched = 0, []
    for collection in pages:
        for item in collection:
            scanned += 1
            searchable = f"{item.get('title', '')} {item.get('abstract', '')}".lower()
            if terms and not all(t in searchable for t in terms):
                continue
            matched.append(_normalize(item, server))

    return {
        "results": matched[:max_results],
        "matched": len(matched),
        "scanned": scanned,
        "total_in_window": total,
        "complete": scanned >= total,
    }


def _normalize(item: dict, server: str) -> dict:
    """Convert bioRxiv/medRxiv API response to our standard format."""
    doi = item.get("doi", "")
    version = item.get("version", "1")
    base_url = f"https://www.{server}.org/content"

    return {
        "doi": doi,
        "title": item.get("title", ""),
        "authors": [a.strip() for a in item.get("authors", "").split(";") if a.strip()],
        "abstract": item.get("abstract", ""),
        "date": item.get("date", ""),
        "category": item.get("category", ""),
        "url": f"{base_url}/{doi}v{version}",
        "pdf_url": f"{base_url}/{doi}v{version}.full.pdf",
        "source": server,
        "version": version,
    }
