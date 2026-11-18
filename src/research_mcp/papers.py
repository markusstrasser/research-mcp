"""Paper PDF download (Sci-Hub + OA) and full-text extraction.

The canonical corpus store at ~/Projects/corpus/ owns PDFs and parsed text.
This module is a thin shim: it fetches bytes from the network, hands them to
the research-mcp corpus store for ingestion, and returns a `paper_id`.
Downstream code resolves `paper_id` to an on-disk path through that store.

Extraction pipeline (in order):
  1. Marker output: parsed/paper.md if ingested with parse
  2. GPT vision (llmx, codex subscription): page images → markdown
  3. PyMuPDF raw text (last-resort offline fallback)
"""

import http.client
import logging
import os
import re
import shutil
import ssl
import tempfile
import urllib.error
import urllib.request
import urllib.parse
import json
from pathlib import Path
from typing import Optional

from research_mcp.corpus import store as ps
from research_mcp.corpus.ingest import ingest_pdf
from research_mcp.corpus.store import CorpusStore

logger = logging.getLogger(__name__)

# Errors that mean "this source could not serve the PDF". Anything else (disk
# full, permission denied, a bug) propagates: it is not a property of the source.
_NET_ERRORS = (
    urllib.error.URLError,
    http.client.HTTPException,
    TimeoutError,
    ConnectionError,
    ssl.SSLError,
)


class DownloadError(RuntimeError):
    """No source served a PDF. The message lists every source tried and why it failed."""

    def __init__(self, what: str, attempts: list[tuple[str, str]]):
        tried = "; ".join(f"{src}: {why}" for src, why in attempts) or "no sources tried"
        super().__init__(f"no PDF for {what} ({tried})")
        self.attempts = attempts


def corpus_store() -> CorpusStore:
    """Process-boundary corpus handle.

    The corpus package uses explicit store injection (no module-level root);
    research-mcp resolves the root at its boundary. Root = CORPUS_ROOT env var,
    else the canonical ~/Projects/corpus. NOT cached — CORPUS_ROOT can change
    in-process (tests redirect it per-case); a cached handle would go stale and
    leak one root into another context. Construction is trivial.
    """
    root = os.environ.get("CORPUS_ROOT")
    return CorpusStore(
        Path(root).expanduser() if root else Path("~/Projects/corpus").expanduser()
    )


SCIHUB_MIRRORS = [
    "https://sci-hub.ru",
    "https://sci-hub.ee",
    "https://sci-hub.st",
]

_UA = {"User-Agent": "Mozilla/5.0"}


def _auto_parse_enabled() -> bool:
    """RESEARCH_MCP_AUTO_PARSE=0 disables marker invocation (smoke/test path)."""
    return os.environ.get("RESEARCH_MCP_AUTO_PARSE", "1") not in (
        "0",
        "false",
        "False",
        "",
    )


_UNPAYWALL_EMAIL = os.environ.get("UNPAYWALL_EMAIL", "markus@synthoria.bio")


def _unpaywall_pdf_urls(doi: Optional[str], attempts: list[tuple[str, str]]) -> list[str]:
    """Open-access PDF URLs for a DOI via the Unpaywall API ($0, no key — just an email).

    Returns every distinct candidate, best_oa_location first. Scanning all of
    ``oa_locations`` matters: Unpaywall routinely picks a repository *landing
    page* as ``best_oa_location`` (``url_for_pdf`` null) while a sibling entry
    carries a direct PDF. Reading only the best location silently reports
    "no OA copy" for papers that have one.
    """
    if not doi:
        return []
    try:
        url = f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}?email={_UNPAYWALL_EMAIL}"
        req = urllib.request.Request(url, headers={"User-Agent": "research-mcp/0.2"})
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        # 404 = Unpaywall has no record for this DOI, an ordinary "no OA copy".
        attempts.append(("unpaywall", f"HTTP {e.code}"))
        return []
    except (*_NET_ERRORS, json.JSONDecodeError) as e:
        attempts.append(("unpaywall", f"lookup failed: {e}"))
        return []
    if not data.get("is_oa") and not data.get("oa_locations"):
        attempts.append(("unpaywall", "no open-access copy"))

    locations = [data.get("best_oa_location") or {}, *(data.get("oa_locations") or [])]
    out: list[str] = []
    for loc in locations:
        for key in ("url_for_pdf", "url"):
            candidate = (loc or {}).get(key)
            # A landing-page `url` is worth trying only when it looks like a PDF;
            # `_download_url` rejects HTML anyway, but skipping saves a fetch.
            if key == "url" and candidate and not candidate.lower().endswith(".pdf"):
                continue
            if candidate and candidate not in out:
                out.append(candidate)
    return out


def _cached_with_text(paper_id: str) -> bool:
    """True if the store holds this paper with a PDF or a parse to read.

    Citation or metadata imports create records with only metadata.json; those
    must not count as a download cache hit (10.1002/humu.23626, 2026-10-14).
    """
    store = corpus_store()
    if not store.exists(paper_id):
        return False
    rec = store.get(paper_id)
    return rec.pdf_path.exists() or any((d / "page.md").exists() for d in rec.parsed_dirs())


def download_paper(doi: str) -> str:
    """Download a paper by DOI and ingest into the canonical store.

    Returns the `paper_id` (e.g. ``doi_10_1234_test``). Raises DownloadError,
    listing every source tried, when no source serves a PDF, and IngestError
    when the PDF downloaded but could not be ingested. Cache-hit returns
    instantly without touching the network.
    """
    paper_id = ps.derive_paper_id(doi=doi)

    # Cache check: a stored record with text needs no download.
    if _cached_with_text(paper_id):
        return paper_id

    with tempfile.TemporaryDirectory(prefix="research-mcp-dl-") as td:
        td_path = Path(td)
        safe_name = re.sub(r"[^\w\-.]", "_", doi) + ".pdf"
        dest = td_path / safe_name

        attempts: list[tuple[str, str]] = []
        arxiv_pdf = _arxiv_pdf_url(doi)
        # arXiv ids map to exactly one PDF URL, so identity needs no check there.
        expected = None if arxiv_pdf else _crossref_title(doi, attempts)

        def accept(path: Optional[Path], source: str) -> Optional[Path]:
            """Keep a downloaded PDF only if it is the requested paper."""
            if path is None or arxiv_pdf:
                return path
            mismatch = _identity_mismatch(path, doi, expected)
            if mismatch:
                attempts.append((source, f"wrong paper, rejected ({mismatch})"))
                path.unlink(missing_ok=True)
                return None
            return path

        def sources():
            if arxiv_pdf:  # arXiv: go straight to the real PDF (Sci-Hub/doi.org can't serve it)
                yield arxiv_pdf, lambda: _download_url(arxiv_pdf, dest, attempts)
            for base_url in SCIHUB_MIRRORS:
                yield base_url, lambda b=base_url: _try_scihub(doi, b, dest, attempts)
            # Unpaywall: OA PDFs (eLife/Frontiers/bioRxiv/PMC/institutional repos) Sci-Hub lacks
            for ua_url in _unpaywall_pdf_urls(doi, attempts):
                yield ua_url, lambda u=ua_url: _download_url(u, dest, attempts)
            # OpenAlex content: cached OA PDFs for ~55M works, $0.01 each (needs a key)
            yield "openalex-content", lambda: _openalex_content_pdf(doi, dest, attempts)
            yield "doi.org", lambda: _download_url(f"https://doi.org/{doi}", dest, attempts)

        pdf_path: Optional[Path] = None
        for source, fetch in sources():
            pdf_path = accept(fetch(), source)
            if pdf_path:
                break
        if not pdf_path:
            raise DownloadError(f"doi={doi}", attempts)

        return _ingest(pdf_path, doi=doi)


# Patterns to derive DOI/PMID from common preprint URLs.
_DOI_URL_PATTERNS = [
    # bioRxiv / medRxiv: https://www.medrxiv.org/content/10.1101/2026.04.10.26350624v1.full.pdf
    re.compile(r"(?:biorxiv|medrxiv)\.org/content/(10\.1101/[^/?#v]+)", re.I),
    # Generic doi.org redirects
    re.compile(r"doi\.org/(10\.[^/?#\s]+/[^?#\s]+)", re.I),
]
_ARXIV_PATTERN = re.compile(
    r"arxiv\.org/(?:pdf|abs)/([\w.\-]+?)(?:v\d+)?(?:\.pdf)?(?:[?#]|$)", re.I
)
_PMID_PATTERN = re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", re.I)
_ARXIV_DOI_PATTERN = re.compile(r"10\.48550/arxiv\.([\w.\-]+)", re.I)


def _arxiv_pdf_url(doi: Optional[str]) -> Optional[str]:
    """arXiv papers aren't on Sci-Hub and doi.org redirects to the abs PAGE (HTML, not a PDF),
    so the generic chain fails on every arXiv ID (recurring gotcha — researchers fell back to
    ar5iv HTML by hand). The real PDF is one URL away; construct it directly."""
    m = _ARXIV_DOI_PATTERN.search(doi or "")
    return f"https://arxiv.org/pdf/{m.group(1)}" if m else None


def _derive_id_from_url(url: str) -> dict:
    """Best-effort DOI/PMID extraction from a URL. Returns kwargs for derive_paper_id."""
    for pat in _DOI_URL_PATTERNS:
        m = pat.search(url)
        if m:
            return {"doi": m.group(1).rstrip(".")}
    m = _ARXIV_PATTERN.search(url)
    if m:
        return {"doi": f"10.48550/arXiv.{m.group(1)}"}
    m = _PMID_PATTERN.search(url)
    if m:
        return {"pmid": m.group(1)}
    return {}


def download_url(url: str, name: Optional[str] = None) -> str:
    """Download a paper PDF from a direct URL and ingest into the store.

    Auto-derives DOI/PMID from common preprint URLs. Falls back to a
    sha-prefix paper_id when the URL is opaque.

    Returns the `paper_id`. Raises DownloadError when the URL does not serve a
    PDF and IngestError when the PDF downloaded but could not be ingested.
    """
    derived = _derive_id_from_url(url)
    # Fast path: if we can derive a paper_id from the URL alone and it's
    # already in the store, skip the network.
    if derived:
        try:
            cached_id = ps.derive_paper_id(**derived)
            if _cached_with_text(cached_id):
                return cached_id
        except ps.PaperStoreError:
            pass

    with tempfile.TemporaryDirectory(prefix="research-mcp-dl-") as td:
        td_path = Path(td)
        safe_name = name or re.sub(r"[^\w\-.]", "_", url.split("/")[-1] or "paper")
        if not safe_name.endswith(".pdf"):
            safe_name += ".pdf"
        dest = td_path / safe_name

        # An arXiv abs/pdf URL -> canonical /pdf/ (an /abs/ URL returns HTML, not a PDF).
        fetch_url = _arxiv_pdf_url(derived.get("doi")) or url
        attempts: list[tuple[str, str]] = []
        pdf_path = _download_url(fetch_url, dest, attempts)
        if not pdf_path:
            raise DownloadError(f"url={url}", attempts)

        # If we couldn't derive identity from the URL, fall back to pdf_sha.
        if not derived:
            pdf_sha = ps.sha256_file(pdf_path)
            derived = {"pdf_sha": pdf_sha}

        return _ingest(pdf_path, **derived)


class IngestError(RuntimeError):
    """The PDF downloaded but could not be ingested (parser, dependency, store)."""


def _ingest(pdf_path: Path, **id_fields) -> str:
    """Hand a freshly-downloaded PDF to the canonical store. Returns paper_id.

    Raises IngestError instead of returning None: callers treat None as a failed
    download, which mislabelled every ingest failure (2026-10-14: a missing
    `modal` dependency surfaced as "Could not download PDF" for three weeks).
    """
    # ingest_pdf computes pdf_sha256 itself and derives the id from it when no
    # doi/pmid is supplied, so a stale pdf_sha kwarg is both unaccepted and
    # redundant — drop it.
    id_fields.pop("pdf_sha", None)
    try:
        meta = ingest_pdf(
            corpus_store(), pdf_path, skip_parse=not _auto_parse_enabled(), **id_fields
        )
        return meta["paper_id"]
    except Exception as e:
        raise IngestError(f"downloaded {pdf_path.name} but ingest failed: {e}") from e


def extract_text(paper_id: str) -> tuple[str, str]:
    """Return ``(text, source)`` for ``paper_id``.

    ``source`` names where the text came from: ``parsed:<dir>``, ``pdf_llm``,
    or ``pymupdf_raw:<why the LLM step failed>``, so callers can see when they
    got the degraded last-resort text instead of parsed markdown.

    Resolution order (Phase 1.5 of substrate-migration plan):
      1. Any ``parsed.<parser_id>/page.md`` from a local extractor (mineru,
         pymupdf4llm, trafilatura) — first found wins.
      2. research_mcp.corpus.extract.pdf_llm fallback (GPT-6.2 Sol vision via llmx).
      3. PyMuPDF raw text — last-resort offline.
    """
    rec = corpus_store().get(paper_id)  # raises PaperNotFoundError on miss

    # 1. Any local parsed.<parser_id>/page.md
    for child in sorted(rec.path.iterdir()):
        if child.is_dir() and child.name.startswith("parsed."):
            md = child / "page.md"
            if md.exists():
                text = md.read_text(encoding="utf-8", errors="replace")
                if text.strip():
                    return text, child.name

    pdf_path = rec.pdf_path
    if not pdf_path.exists():
        raise FileNotFoundError(f"No paper.pdf for {paper_id} at {pdf_path}")

    # 2. GPT vision fallback via the research-mcp corpus package.
    try:
        from research_mcp.corpus.extract import pdf_llm

        result = pdf_llm.extract(pdf_path)
        if len(result.parsed_markdown) >= 100:
            return result.parsed_markdown, "pdf_llm"
        llm_failure = f"LLM extraction returned {len(result.parsed_markdown)} chars"
    except Exception as e:  # any LLM-path failure degrades to raw text, reported in source
        llm_failure = f"LLM extraction failed: {type(e).__name__}: {e}"
    logger.warning("%s for %s; using raw PyMuPDF text", llm_failure, paper_id)

    # 3. PyMuPDF raw text
    return _extract_with_pymupdf(pdf_path), f"pymupdf_raw ({llm_failure})"


def _extract_with_pymupdf(pdf_path: Path) -> str:
    """Last-resort: raw text extraction via pymupdf."""
    import fitz

    doc = fitz.open(pdf_path)
    pages = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            pages.append(text)
    doc.close()
    return "\n\n".join(pages)


def _crossref_title(doi: str, attempts: list[tuple[str, str]]) -> Optional[str]:
    """The DOI's registered title, used to reject a PDF of the wrong paper."""
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": f"research-mcp/0.2 (mailto:{_UNPAYWALL_EMAIL})"})
        with urllib.request.urlopen(req, timeout=20) as r:
            titles = json.loads(r.read().decode("utf-8", "replace")).get("message", {}).get("title") or []
    except (*_NET_ERRORS, json.JSONDecodeError) as e:
        attempts.append(("crossref", f"title lookup failed ({e}); identity checked by DOI text only"))
        return None
    return titles[0] if titles else None


def _identity_mismatch(pdf_path: Path, doi: str, expected_title: Optional[str]) -> Optional[str]:
    """None if the PDF is the requested paper, else a short reason.

    Accepts when the DOI appears in the first pages' text, or when most of the
    expected title's words do. 2026-10-14: a mirror served "Polymetry and
    Metaphysics in F. T. Prince" for 10.1093/oep/gpz057 and it was ingested
    under that DOI.
    """
    import pymupdf

    try:
        with pymupdf.open(pdf_path) as pdf:
            head = " ".join(pdf[i].get_text() for i in range(min(2, len(pdf))))
    except Exception as e:  # unreadable PDF is not the paper either
        return f"unreadable PDF: {type(e).__name__}"
    flat = re.sub(r"\s+", " ", head).lower()
    if doi.lower() in flat:
        return None
    words = re.findall(r"[a-z]{4,}", (expected_title or "").lower())
    # No registered title (Crossref down or unknown) or no text layer (scan): cannot
    # judge. Accept rather than reject everything while Crossref is unreachable.
    if not words or not flat.strip():
        return None
    hit = sum(w in flat for w in words) / len(words)
    if hit >= 0.6:
        return None
    return f"{hit:.0%} of title words found; first page starts {head.strip()[:60]!r}"


def _openalex_content_pdf(
    doi: str, dest: Path, attempts: list[tuple[str, str]]
) -> Optional[Path]:
    """Download OpenAlex's cached copy of the PDF (content.openalex.org).

    Covers about half of OA articles published since mid-2026, the slice where the
    other sources most often fail. Requires OPENALEX_API_KEY; each PDF costs $0.01
    of the key's $1/day budget, so it runs after the free sources.
    """
    key = os.environ.get("OPENALEX_API_KEY")
    if not key:
        attempts.append(("openalex-content", "skipped: no OPENALEX_API_KEY"))
        return None
    lookup = (f"https://api.openalex.org/works/doi:{urllib.parse.quote(doi)}"
              f"?select=id,has_content,content_urls&api_key={key}")
    try:
        req = urllib.request.Request(lookup, headers={"User-Agent": "research-mcp/0.2"})
        with urllib.request.urlopen(req, timeout=20) as r:
            work = json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        attempts.append(("openalex-content", f"work lookup HTTP {e.code}"))
        return None
    except (*_NET_ERRORS, json.JSONDecodeError) as e:
        attempts.append(("openalex-content", f"work lookup failed: {e}"))
        return None
    pdf_url = ((work.get("content_urls") or {}).get("pdf")
               if (work.get("has_content") or {}).get("pdf") else None)
    if not pdf_url:
        attempts.append(("openalex-content", "no cached PDF"))
        return None
    sub: list[tuple[str, str]] = []
    path = _download_url(f"{pdf_url}?api_key={key}", dest, sub)
    attempts.extend(("openalex-content", why) for _, why in sub)
    return path


def _try_scihub(
    doi: str, base_url: str, dest: Path, attempts: list[tuple[str, str]]
) -> Optional[Path]:
    """Try downloading from a single Sci-Hub mirror; record why it failed in ``attempts``."""
    source = base_url.split("//")[-1]
    try:
        url = f"{base_url}/{doi}"
        req = urllib.request.Request(url, headers=_UA)
        with urllib.request.urlopen(req, timeout=30) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        match = re.search(r'citation_pdf_url"\s+content="([^"]+)"', html)
        if not match:
            match = re.search(
                r'(?:src|href|data)\s*=\s*["\']?(/(?:download|storage)/[^"\'>\s]+\.pdf[^"\'>\s]*)',
                html,
            )
        if not match:
            match = re.search(
                r'(?:src|href)\s*=\s*["\']?((?:https?:)?//[^"\'>\s]+\.pdf[^"\'>\s]*)',
                html,
            )
        if not match:
            attempts.append((source, "no PDF link on page"))
            return None

        pdf_url = match.group(1)
        if pdf_url.startswith("/"):
            pdf_url = base_url + pdf_url
        elif pdf_url.startswith("//"):
            pdf_url = "https:" + pdf_url

        req = urllib.request.Request(pdf_url, headers=_UA)
        with urllib.request.urlopen(req, timeout=60) as resp:
            with open(dest, "wb") as f:
                shutil.copyfileobj(resp, f)

        if dest.stat().st_size > 1000:
            return dest
        dest.unlink(missing_ok=True)
        attempts.append((source, "PDF under 1 KB"))
    except _NET_ERRORS as e:
        attempts.append((source, str(e)))

    return None


def _download_url(url: str, dest: Path, attempts: list[tuple[str, str]]) -> Optional[Path]:
    """Download a URL to dest. Returns dest if it served a PDF; else records why in ``attempts``.

    Only network errors count as "this source failed". Local write errors
    (disk full, permissions) propagate instead of reading as "no PDF here".
    """
    try:
        req = urllib.request.Request(url, headers=_UA)
        with urllib.request.urlopen(req, timeout=60) as resp:
            content_type = resp.headers.get("Content-Type", "")
            if "pdf" not in content_type and "octet" not in content_type:
                attempts.append((url, f"not a PDF ({content_type or 'no content-type'})"))
                return None
            with open(dest, "wb") as f:
                shutil.copyfileobj(resp, f)
        if dest.stat().st_size > 1000:
            return dest
        dest.unlink(missing_ok=True)
        attempts.append((url, "PDF under 1 KB"))
    except _NET_ERRORS as e:
        attempts.append((url, str(e)))
    return None
