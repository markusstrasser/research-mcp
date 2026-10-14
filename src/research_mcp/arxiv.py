"""arXiv export-API metadata lookup — the save_paper fallback for arXiv ids.

Semantic Scholar indexes new arXiv submissions with a lag of several days
(2026-10-14: papers 4 days old returned 404, 9 days old resolved). alphaXiv
search surfaces those papers immediately, so ``save_paper("arXiv:<id>")``
falls back here when S2 has no record or is unavailable.
"""

import re
import xml.etree.ElementTree as ET

import httpx

ARXIV_API = "https://export.arxiv.org/api/query"
_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
# New-style (2007+) ids like 2610.14789, and old-style like hep-th/9901001 or math.GT/0309136.
ARXIV_ID_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?$")


def is_arxiv_id(value: str) -> bool:
    return bool(ARXIV_ID_RE.match(value))


def get_arxiv_paper(arxiv_id: str, client: httpx.Client | None = None) -> dict | None:
    """Return the canonical paper dict for an arXiv id, or None if arXiv has no such entry."""
    if not is_arxiv_id(arxiv_id):
        raise ValueError(f"not an arXiv id: {arxiv_id!r}")
    own = client is None
    client = client or httpx.Client(timeout=30)
    try:
        resp = client.get(ARXIV_API, params={"id_list": arxiv_id})
        resp.raise_for_status()
    finally:
        if own:
            client.close()

    feed = ET.fromstring(resp.text)
    entry = feed.find("a:entry", _NS)
    if entry is None:
        total = feed.findtext("{http://a9.com/-/spec/opensearch/1.1/}totalResults")
        if total == "0":
            return None  # arXiv has no such id
        raise RuntimeError(f"arXiv API: feed without entry or totalResults=0 ({resp.text[:200]})")
    title = " ".join((entry.findtext("a:title", "", _NS)).split())
    if not title:  # arXiv returns an error entry with an empty title for unknown ids
        return None
    published = entry.findtext("a:published", "", _NS)
    doi = entry.findtext("arxiv:doi", None, _NS)
    return {
        "paper_id": f"arXiv:{arxiv_id}",
        "doi": doi or f"10.48550/arXiv.{arxiv_id}",
        "title": title,
        "abstract": " ".join(entry.findtext("a:summary", "", _NS).split()) or None,
        "authors": [a.findtext("a:name", "", _NS) for a in entry.findall("a:author", _NS)],
        "year": int(published[:4]) if published[:4].isdigit() else None,
        "venue": entry.findtext("arxiv:journal_ref", None, _NS) or "arXiv",
        "citation_count": None,
        "external_ids": {"ArXiv": arxiv_id},
        "open_access_url": f"https://arxiv.org/pdf/{arxiv_id}",
    }
