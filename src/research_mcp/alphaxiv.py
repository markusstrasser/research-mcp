"""alphaXiv backend — arXiv search with full-text match snippets.

alphaXiv exposes two public, unauthenticated retrieval primitives over arXiv:

- ``keyword``: title + abstract + full-text search; each hit carries the
  page-numbered snippets that explain why it matched.
- ``embedding``: semantic search over titles/abstracts, reranked by similarity.

Both accept inclusive ``publishedAfter``/``publishedBefore`` bounds and a
``prioritize`` ranking hint. Server-side candidate pools are fixed (keyword
≈25, embedding ≈15); ``limit`` only trims.

This fills the AI/ML gap where Semantic Scholar keyword search returns empty.
Results carry ``paper_id="arXiv:<id>"``, which S2's ``get_paper`` resolves,
so ``save_paper`` works on them unchanged.

Endpoint shape taken from alphaXiv/OpenResearch ``src/client.rs``
(``paper_discovery_url``), verified live 2026-10-14.
"""

import logging
import re
import time

import httpx

log = logging.getLogger(__name__)

ALPHAXIV_BASE = "https://api.alphaxiv.org"
STRATEGIES = ("keyword", "embedding")
PRIORITIES = ("default", "recency", "historical", "popular")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MAX_SNIPPETS = 3
SNIPPET_CHARS = 300


class AlphaXiv:
    """alphaXiv discovery client (no auth) with a sync min-interval rate gate."""

    def __init__(self, qps: float = 2.0, client: httpx.Client | None = None):
        self._min_interval = 1.0 / qps
        self._last_request = 0.0
        self._own_client = client is None
        self.client = client or httpx.Client(base_url=ALPHAXIV_BASE, timeout=30)

    def _wait(self) -> None:
        # Sync sleep is safe: FastMCP runs sync tools in a worker thread.
        elapsed = time.monotonic() - self._last_request
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)

    def search(
        self,
        query: str,
        limit: int = 10,
        strategy: str = "keyword",
        published_after: str | None = None,
        published_before: str | None = None,
        prioritize: str = "default",
    ) -> list[dict]:
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
        if prioritize not in PRIORITIES:
            raise ValueError(f"prioritize must be one of {PRIORITIES}, got {prioritize!r}")
        params: dict[str, str] = {"q": query}
        for name, value in (("publishedAfter", published_after), ("publishedBefore", published_before)):
            if value is None:
                continue
            if not _DATE_RE.match(value):
                raise ValueError(f"{name} must be YYYY-MM-DD, got {value!r}")
            params[name] = value
        if prioritize != "default":
            params["prioritize"] = prioritize

        self._wait()
        try:
            resp = self.client.get(f"/search/v2/paper/discover/{strategy}", params=params)
            self._last_request = time.monotonic()
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise RuntimeError(f"alphaXiv {strategy} search failed: {e}") from e

        data = resp.json()
        if not isinstance(data, list):
            raise RuntimeError(f"alphaXiv {strategy} search: unexpected payload {str(data)[:200]}")
        return [self._normalize(r) for r in data[:limit]]

    @staticmethod
    def _normalize(raw: dict) -> dict:
        arxiv_id = raw.get("paperId", "")
        date = raw.get("publicationDate") or ""
        year = int(date[:4]) if date[:4].isdigit() else None
        snippets: list[dict] = []
        seen: set[str] = set()
        for s in raw.get("snippets") or []:
            text = " ".join((s.get("snippet") or "").split())
            if not text or text in seen:
                continue
            seen.add(text)
            if len(text) > SNIPPET_CHARS:
                text = text[:SNIPPET_CHARS] + "..."
            snippets.append({"page": s.get("pageNumber"), "text": text})
            if len(snippets) == MAX_SNIPPETS:
                break
        paper = {
            "paper_id": f"arXiv:{arxiv_id}" if arxiv_id else "",
            "doi": None,
            "title": raw.get("title", ""),
            "abstract": raw.get("abstract"),
            "authors": [],
            "year": year,
            "publication_date": date[:10] or None,
            "venue": "arXiv",
            "citation_count": None,
            "votes": raw.get("votes"),
            "external_ids": {"ArXiv": arxiv_id} if arxiv_id else {},
            "open_access_url": f"https://arxiv.org/pdf/{arxiv_id}" if arxiv_id else None,
            "source_backend": "alphaxiv",
        }
        if snippets:
            paper["snippets"] = snippets
        return paper

    def close(self) -> None:
        if self._own_client:
            self.client.close()
