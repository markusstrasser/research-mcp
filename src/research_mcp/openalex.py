"""OpenAlex API client — fallback for Semantic Scholar."""

import hashlib
import time
import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
)

from research_mcp.db import PaperDB

OA_BASE = "https://api.openalex.org"


class OpenAlexBudgetExhausted(httpx.HTTPStatusError):
    """The daily usage budget is spent; retrying before the reset only burns time.

    OpenAlex meters usage in USD since 2026: keyless $0.10/day (~100 searches),
    free key $1/day. A budget 429 carries x-ratelimit-reset (seconds to reset).
    """


def _is_retryable(exc: BaseException) -> bool:
    """Retry on per-second 429s and 5xx; never on an exhausted daily budget."""
    if isinstance(exc, OpenAlexBudgetExhausted):
        return False
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or status >= 500
    return False


def _reconstruct_abstract(inv_index: dict | None) -> str | None:
    """Reconstruct plaintext abstract from OpenAlex inverted index format.

    OpenAlex stores abstracts as {"word": [pos1, pos2], ...}.
    """
    if not inv_index:
        return None
    words: dict[int, str] = {}
    for word, positions in inv_index.items():
        for pos in positions:
            words[pos] = word
    return " ".join(words[k] for k in sorted(words))


class OpenAlex:
    def __init__(self, db: PaperDB, api_key: str | None = None, email: str | None = None):
        self.db = db
        params = {}
        if api_key:
            params["api_key"] = api_key
        elif email:
            params["mailto"] = email
        self.client = httpx.Client(base_url=OA_BASE, params=params, timeout=30)

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(min=2, max=30),
        retry=retry_if_exception(_is_retryable),
    )
    def search(
        self, query: str, limit: int = 10,
        published_after: str | None = None, published_before: str | None = None,
    ) -> list[dict]:
        filters = ",".join(
            f for f in (
                f"from_publication_date:{published_after}" if published_after else "",
                f"to_publication_date:{published_before}" if published_before else "",
            ) if f
        )
        cache_key = f"openalex:search:{hashlib.md5(f'{query}:{limit}:{filters}'.encode()).hexdigest()}"
        cached = self.db.get_cache(cache_key)
        if cached is not None:
            return cached
        resp = self.client.get(
            "/works",
            params={"search": query, "per_page": limit, **({"filter": filters} if filters else {})},
        )
        if not resp.is_success:
            self._raise_with_backoff(resp)
        payload = resp.json()
        if "results" not in payload:
            raise RuntimeError(f"OpenAlex search: response has no 'results' ({str(payload)[:200]})")
        results = [self._normalize(w) for w in payload["results"]]
        self.db.set_cache(cache_key, results)
        return results

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(min=2, max=30),
        retry=retry_if_exception(_is_retryable),
    )
    def get_paper(self, paper_id: str) -> dict | None:
        """Get a paper by OpenAlex ID (W...) or DOI."""
        # DOIs need the URL prefix for OpenAlex lookup
        if paper_id.startswith("10."):
            lookup = f"https://doi.org/{paper_id}"
        else:
            lookup = paper_id

        cache_key = f"openalex:paper:{lookup}"
        cached = self.db.get_cache(cache_key)
        if cached is not None:
            return cached
        resp = self.client.get(f"/works/{lookup}")
        if resp.status_code == 404:
            return None
        if not resp.is_success:
            self._raise_with_backoff(resp)
        result = self._normalize(resp.json())
        self.db.set_cache(cache_key, result)
        return result

    def _raise_with_backoff(self, resp: httpx.Response) -> None:
        if resp.status_code == 429:
            reset = resp.headers.get("x-ratelimit-reset", "")
            remaining_usd = resp.headers.get("x-ratelimit-remaining-usd", "")
            if (reset.isdigit() and int(reset) > 60) or remaining_usd in ("0", "0.0", "0.00"):
                hours = int(reset) / 3600 if reset.isdigit() else float("nan")
                keyed = "api_key" in self.client.params
                raise OpenAlexBudgetExhausted(
                    f"OpenAlex daily budget exhausted ({'keyed' if keyed else 'keyless, $0.10/day'}); "
                    f"resets in {hours:.1f} h. "
                    + ("" if keyed else "Set OPENALEX_API_KEY (free key: $1/day)."),
                    request=resp.request, response=resp,
                )
            retry_after = resp.headers.get("Retry-After")
            wait_secs = int(retry_after) if retry_after and retry_after.isdigit() else 5
            time.sleep(min(wait_secs, 30))
        resp.raise_for_status()

    def _normalize(self, raw: dict) -> dict:
        # Extract OpenAlex ID (strip URL prefix)
        oa_id = raw.get("id", "")
        if oa_id.startswith("https://openalex.org/"):
            oa_id = oa_id[len("https://openalex.org/"):]

        # DOI — strip prefix
        doi = raw.get("doi") or ""
        if doi.startswith("https://doi.org/"):
            doi = doi[len("https://doi.org/"):]
        doi = doi or None

        # Authors
        authors = [
            a.get("author", {}).get("display_name", "")
            for a in raw.get("authorships", [])
        ]

        # Venue
        primary_loc = raw.get("primary_location") or {}
        source = primary_loc.get("source") or {}
        venue = source.get("display_name")

        # External IDs
        ids_raw = raw.get("ids") or {}
        external_ids = {}
        if doi:
            external_ids["DOI"] = doi
        if ids_raw.get("pmid"):
            pmid = ids_raw["pmid"]
            if pmid.startswith("https://pubmed.ncbi.nlm.nih.gov/"):
                pmid = pmid[len("https://pubmed.ncbi.nlm.nih.gov/"):]
            external_ids["PubMed"] = pmid
        if ids_raw.get("openalex"):
            external_ids["OpenAlex"] = oa_id

        # OA URL
        oa = raw.get("open_access") or {}
        open_access_url = oa.get("oa_url")

        return {
            "paper_id": oa_id,
            "doi": doi,
            "title": raw.get("title") or raw.get("display_name", ""),
            "abstract": _reconstruct_abstract(raw.get("abstract_inverted_index")),
            "authors": authors,
            "year": raw.get("publication_year"),
            "venue": venue,
            "citation_count": raw.get("cited_by_count", 0),
            "external_ids": external_ids,
            "open_access_url": open_access_url,
        }
