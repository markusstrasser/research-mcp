"""Research MCP server — paper discovery, full-text RAG, and corpus management."""

import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import httpx
from fastmcp import FastMCP, Context
from mcp.types import ToolAnnotations
from research_mcp.middleware import TelemetryMiddleware
from tenacity import RetryError

from research_mcp.db import PaperDB
from research_mcp.discovery import SemanticScholar
from research_mcp.openalex import OpenAlex
from research_mcp.europepmc import EuropePMC
from research_mcp.alphaxiv import AlphaXiv
from research_mcp.arxiv import get_arxiv_paper
from research_mcp.pubmed import PubMed
from research_mcp.papers import DownloadError, IngestError, corpus_store, download_paper, download_url, extract_text
from research_mcp.corpus.identity import parse_source_identifier
from research_mcp.corpus.ingest import ingest_pdf, ingest_url
from research_mcp.corpus.parse_health import parse_health_report
from research_mcp.cag import ask_corpus, ask_corpus_rcs
from research_mcp.rcs import prepare_evidence_async
from research_mcp.extraction import extract_table_async, COLUMN_PRESETS
from research_mcp.exa_verify import get_exa_client, exa_verify_claim, exa_verify_with_quote
from research_mcp.quality import is_degraded, resolve_doi_metadata
from research_mcp.preprints import search_preprints as _search_preprints
from research_mcp.deep_research import (
    run_deep_research as _run_deep_research,
    get_deep_research as _get_deep_research,
)
from research_mcp.cc_ranks import lookup_domain as _cc_lookup

log = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path.home() / "Projects" / "corpus"
DEFAULT_SELVE_ROOT = Path.home() / "Projects" / "selve"

# -- Annotation presets --
_RO = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=True)
_RO_LOCAL = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)
_WRITE = ToolAnnotations(readOnlyHint=False, idempotentHint=True, openWorldHint=False)


def _biomedical_epmc_id(db: PaperDB, seed_id: str) -> tuple[str, str] | None:
    """Resolve a seed paper to a EuropePMC (source, ext_id) IF it's biomedical.

    Returns ("MED", pmid) or ("PMC", pmcid) for papers with a PubMed/PMC
    identifier, else None. EuropePMC only indexes biomedical literature, so a
    citation fallback for an arXiv/CS/physics seed would return wrong or empty
    results — callers must treat None as "no valid fallback for this paper".
    """
    # The seed_id may itself carry a biomedical identifier (not yet in the DB).
    sid = seed_id.strip()
    up = sid.upper()
    if up.startswith("PMID:"):
        return ("MED", sid.split(":", 1)[1].strip())
    if up.startswith("PMCID:"):
        return ("PMC", sid.split(":", 1)[1].strip())
    if up.startswith("PMC") and sid[3:].isdigit():
        return ("PMC", sid)
    paper = db.get_paper(seed_id)
    if not paper:
        return None
    ext = paper.get("external_ids") or {}
    if ext.get("PubMed"):
        return ("MED", str(ext["PubMed"]))
    if ext.get("PubMedCentral"):
        return ("PMC", str(ext["PubMedCentral"]))
    return None


def create_mcp(
    data_dir: Path | None = None,
    selve_root: Path | None = None,
) -> FastMCP:
    data_dir = data_dir or Path(os.environ.get("RESEARCH_MCP_DATA", DEFAULT_DATA_DIR))
    selve_root = selve_root or Path(os.environ.get("SELVE_ROOT", DEFAULT_SELVE_ROOT))

    @asynccontextmanager
    async def lifespan(server):
        data_dir.mkdir(parents=True, exist_ok=True)
        db = PaperDB(data_dir / "papers.db", check_same_thread=False)
        s2 = SemanticScholar(db, api_key=os.environ.get("S2_API_KEY"))
        oa = OpenAlex(
            db,
            api_key=os.environ.get("OPENALEX_API_KEY"),
            email=os.environ.get("OPENALEX_EMAIL"),
        )
        epmc = EuropePMC()
        alphaxiv = AlphaXiv()
        pubmed = PubMed(
            api_key=os.environ.get("NCBI_API_KEY"),
            email=os.environ.get("NCBI_EMAIL"),
        )
        exa = get_exa_client()
        if exa:
            log.info("Exa client initialized for claim verification")
        else:
            log.info("No EXA_API_KEY — verify_claim will return insufficient")
        try:
            yield {
                "db": db, "s2": s2, "oa": oa, "epmc": epmc, "pubmed": pubmed,
                "alphaxiv": alphaxiv, "exa": exa, "selve_root": selve_root,
            }
        finally:
            epmc.close()
            alphaxiv.close()
            pubmed.close()

    mcp = FastMCP(
        "research",
        middleware=[TelemetryMiddleware()],
        instructions=(
            "Research paper discovery and corpus management via Semantic Scholar.\n\n"
            "Workflow:\n"
            "1. search_papers — live S2 search for papers by topic (backends: openalex, europepmc, alphaxiv for arXiv/AI-ML)\n"
            "2. save_paper — save a discovered paper to local corpus\n"
            "3. fetch_paper — download PDF (arXiv, Sci-Hub, Unpaywall, OpenAlex) and extract full text; read text_source and quality_status, and treat a download error that names every source as a tool fault, not a paywall\n"
            "4. prepare_evidence — score paper chunks for relevance (RCS). Use before ask_papers for better synthesis.\n"
            "5. ask_papers — ask questions against full-text papers (Claude via the llmx subscription, ~160k-token corpus budget; papers_omitted counts what did not fit). Set use_rcs=True for scored evidence.\n"
            "6. traverse_citations — discover related papers via S2 citation graph (one hop). Falls back to EuropePMC for biomedical seeds when S2 is rate-limited.\n"
            "6b. pubmed_links — PMID → linked NCBI records (gene/compound/nucleotide/protein) via ELink. Batched.\n"
            "7. extract_table — Elicit-style structured extraction across papers\n"
            "8. list_corpus / get_paper — browse saved papers\n"
            "8b. corpus_lookup / corpus_ingest / corpus_status — inspect or add canonical local source bytes\n"
            "9. export_for_selve — export for ./selve update to embed into unified index\n\n"
            "Web source archiving:\n"
            "- save_source — archive a web page (blog post, docs, news) with its content\n"
            "- get_source — retrieve an archived web source by URL\n"
            "- list_sources — browse archived web sources, optionally filter by domain\n"
            "- grade_domain — look up a domain's authority (Common Crawl harmonic centrality)\n\n"
            "Preprint surveillance:\n"
            "- search_preprints — search bioRxiv/medRxiv by date range + keywords (free API, no S2 needed)\n\n"
            "Claim verification:\n"
            "- verify_claim — verify a factual claim against web sources (Exa /answer, cached 7 days)\n\n"
            "Interaction evidence:\n"
            "- interaction_evidence — search for published evidence of compound-compound interactions (S2)\n\n"
            "Deep research:\n"
            "- deep_research — autonomous multi-step web research (~$1-3/task, ~$3-7 with use_max; most finish within 20 min)\n"
            "- get_deep_research_status — check/retrieve results of a prior deep_research call\n\n"
            "--- Operational gotchas ---\n"
            "- prepare_evidence, ask_papers and extract_table call Claude through `llmx chat --subscription` (no API key; slower than an API: expect minutes for many papers). llmx exit 6 means the plan limit is exhausted; do not retry. deep_research calls Gemini with GEMINI_API_KEY_METERED.\n"
            "- S2 effective rate limit is ~1 req/5sec. Surveillance scripts need 4-5s delays.\n"
            "- S2 hits 403 intermittently. Switch to backend:\"openalex\" (general) or backend:\"europepmc\" (biomedical, returns full abstracts) for the rest of the session.\n"
            "- S2 misses landmark papers by keyword. Use backend:\"openalex\" for known-item retrieval.\n"
            "- S2 returns empty for AI/ML topics. Use backend:\"alphaxiv\" (arXiv full-text keyword search with page-numbered match snippets) or \"alphaxiv_embedding\" (semantic); results' arXiv:<id> paper_ids work with save_paper.\n"
            "- Date bounds: search_papers takes published_after/published_before on s2, openalex and alphaxiv backends; use search_preprints for bioRxiv/medRxiv windows.\n"
            "- OpenAlex is usage-metered: keyless $0.10/day (~100 searches). A budget 429 fails fast with the reset time; set OPENALEX_API_KEY (free, $1/day) to raise it.\n"
            "- PMC URLs blocked by CAPTCHA. Use fetch_paper via DOI instead.\n"
            "- CPIC PDF supplements not parseable. Use CPIC website HTML or Exa.\n"
            "- JCI DOIs (10.1515/jci-*) don't resolve. Use arXiv URLs directly."
        ),
        lifespan=lifespan,
    )

    # ── Discovery ────────────────────────────────────────────────

    @mcp.tool(annotations=_RO, tags={"discovery"})
    def search_papers(
        ctx: Context,
        query: str,
        limit: int = 10,
        backend: str | None = None,
        published_after: str | None = None,
        published_before: str | None = None,
        prioritize: str = "default",
    ) -> list[dict] | dict:
        """Search for papers. Returns titles, abstracts, citation counts.

        Tries Semantic Scholar first, falls back to OpenAlex if S2 is rate-limited,
        403-blocked, or unavailable.
        Use this to discover papers on a topic. Save interesting ones with save_paper.

        Args:
            query: Search query.
            limit: Max results (capped at 50).
            backend: Force a backend: "s2", "openalex", "europepmc", "alphaxiv",
                or "alphaxiv_embedding". If None, tries S2 then falls back to
                OpenAlex. Use "europepmc" for biomedical literature (returns full
                abstracts) or as a non-S2 path when S2 and OpenAlex are
                rate-limited. Use "alphaxiv" for AI/ML and other arXiv topics:
                full-text keyword search whose hits carry page-numbered match
                snippets (short exact terms work best: method names, acronyms,
                benchmarks). "alphaxiv_embedding" is semantic search over
                titles/abstracts (phrase the question in plain words). alphaXiv
                pools are fixed server-side (~25 keyword, ~15 embedding).
            published_after: Inclusive YYYY-MM-DD lower bound (all backends except europepmc).
            published_before: Inclusive YYYY-MM-DD upper bound (all backends except europepmc).
            prioritize: "default", "recency", "historical", or "popular" ranking
                (alphaXiv backends only).
        """
        s2 = ctx.lifespan_context["s2"]
        oa = ctx.lifespan_context["oa"]
        capped = min(limit, 50)
        results = None
        used_backend = None

        is_alphaxiv = backend in ("alphaxiv", "alphaxiv_embedding")
        if not is_alphaxiv and prioritize != "default":
            return {"error": "prioritize is only supported by backend='alphaxiv' or 'alphaxiv_embedding'."}
        if backend == "europepmc" and (published_after or published_before):
            return {"error": "published_after/published_before are not supported by backend='europepmc'."}
        dates = {"published_after": published_after, "published_before": published_before}

        if is_alphaxiv:
            strategy = "embedding" if backend == "alphaxiv_embedding" else "keyword"
            try:
                results = ctx.lifespan_context["alphaxiv"].search(
                    query, limit=capped, strategy=strategy,
                    published_after=published_after, published_before=published_before,
                    prioritize=prioritize,
                )
                used_backend = backend
            except ValueError as e:
                return {"error": str(e)}
            except RuntimeError as e:
                log.warning("alphaXiv search failed: %s", e)
                return {"error": f"alphaXiv unavailable. ({e})"}
        elif backend == "europepmc":
            try:
                results = ctx.lifespan_context["epmc"].search(query, limit=capped)
                used_backend = "europepmc"
            except (RuntimeError, httpx.HTTPError) as e:
                log.warning("EuropePMC search failed: %s", e)
                return {"error": f"EuropePMC unavailable. ({e})"}
        elif backend == "openalex":
            try:
                results = oa.search(query, limit=capped, **dates)
                used_backend = "openalex"
            except (RetryError, httpx.HTTPError) as e:
                cause = e.last_attempt.exception() if isinstance(e, RetryError) and e.last_attempt else e
                log.warning("OpenAlex search failed: %s", cause)
                return {"error": f"OpenAlex unavailable. ({cause})"}
        else:
            # Try S2 first. Catch both RetryError (429/5xx exhausted retries) AND
            # raw httpx.HTTPError — notably 403, which is NOT retryable so it
            # propagates un-wrapped and would otherwise bypass the fallback. S2
            # 403s are the single largest error class in the MCP logs (383).
            try:
                results = s2.search(query, limit=capped, **dates)
                used_backend = "s2"
            except (RetryError, httpx.HTTPError) as e:
                cause = e.last_attempt.exception() if isinstance(e, RetryError) and e.last_attempt else e
                if backend == "s2":
                    log.warning("S2 search failed (no fallback): %s", cause)
                    return {"error": f"Semantic Scholar rate-limited, 403-blocked, or unavailable. ({cause})"}
                # Fall back to OpenAlex (covers 403, 429, and 5xx)
                log.info("S2 search failed (%s), falling back to OpenAlex", cause)
                try:
                    results = oa.search(query, limit=capped, **dates)
                    used_backend = f"openalex (fallback: S2 unavailable, {type(cause).__name__})"
                except (RetryError, httpx.HTTPError) as e2:
                    cause2 = e2.last_attempt.exception() if isinstance(e2, RetryError) and e2.last_attempt else e2
                    log.warning("Both S2 and OpenAlex failed: %s", cause2)
                    return {"error": f"Both Semantic Scholar and OpenAlex unavailable. ({cause2})"}

        for r in results:
            if r.get("abstract") and len(r["abstract"]) > 300:
                r["abstract"] = r["abstract"][:300] + "..."
            # Visible per result, so a silent S2 -> OpenAlex substitution shows up.
            if used_backend.startswith("openalex ("):
                r["source_backend"] = used_backend
            else:
                r.setdefault("source_backend", used_backend)
        log.debug("search_papers used backend=%s, %d results", used_backend, len(results))
        return results

    @mcp.tool(annotations=_RO, tags={"discovery"})
    def search_preprints(
        ctx: Context,
        query: str,
        server: str = "biorxiv",
        days: int = 7,
        category: str | None = None,
        max_results: int = 20,
    ) -> dict:
        """Search bioRxiv/medRxiv for recent preprints matching keywords.

        The bioRxiv API supports date-range browsing. Keywords are matched
        client-side against title and abstract (all terms must appear).

        Use this for preprint surveillance — finding new papers in the last
        N days on a topic. For comprehensive literature search, use search_papers
        (Semantic Scholar) instead.

        Args:
            query: Keywords to match in title/abstract. Space-separated terms
                   are ANDed. Empty string returns all papers in the date range.
            server: "biorxiv" or "medrxiv".
            days: Days to look back (default 7).
            category: Optional bioRxiv/medRxiv category filter (e.g. "genomics",
                      "bioinformatics", "genetics", "genetic and genomic medicine").
            max_results: Max papers to return (default 20).

        Returns {"results", "matched", "scanned", "total_in_window", "complete"}.
        complete=false means the window held more papers than one call scans
        (3,000); narrow `days` or add `category` to cover it.
        """
        try:
            out = _search_preprints(
                query,
                server=server,
                days=days,
                category=category,
                max_results=max_results,
            )
        except RuntimeError as e:
            return {"error": str(e)}
        for r in out["results"]:
            if r.get("abstract") and len(r["abstract"]) > 300:
                r["abstract"] = r["abstract"][:300] + "..."
        return out

    @mcp.tool(annotations=_RO, tags={"discovery"})
    def traverse_citations(
        ctx: Context,
        paper_ids: list[str],
        direction: str = "both",
        auto_save: bool = True,
        limit: int = 20,
    ) -> dict:
        """Discover related papers via S2 citation graph (one hop).

        Finds papers that cite or are cited by the given seed papers.
        For multiple seeds, applies overlap filtering — papers appearing
        in multiple citation lists are ranked higher.

        Args:
            paper_ids: Seed paper IDs to traverse from.
            direction: "references" (cited by seeds), "citations" (citing seeds), or "both".
            auto_save: Auto-save discovered papers to corpus. Default True.
            limit: Max papers to return.
        """
        s2 = ctx.lifespan_context["s2"]
        db = ctx.lifespan_context["db"]
        epmc = ctx.lifespan_context["epmc"]

        all_papers = {}
        paper_seeds: dict[str, set] = {}
        warnings: list[str] = []

        for seed_id in paper_ids:
            refs = []
            failed_dirs: list[str] = []
            if direction in ("references", "both"):
                try:
                    found = s2.get_references(seed_id)
                    if found is None:
                        warnings.append(f"{seed_id} not found on Semantic Scholar; no references for it.")
                    else:
                        refs.extend(found)
                except (RetryError, httpx.HTTPError) as e:
                    # Raw HTTPError = 403, which is not retried and so arrives unwrapped.
                    failed_dirs.append("references")
                    log.warning("get_references failed for %s: %s", seed_id, e)
            if direction in ("citations", "both"):
                try:
                    found = s2.get_citations(seed_id)
                    if found is None:
                        warnings.append(f"{seed_id} not found on Semantic Scholar; no citations for it.")
                    else:
                        refs.extend(found)
                except (RetryError, httpx.HTTPError) as e:
                    # Raw HTTPError = 403, which is not retried and so arrives unwrapped.
                    failed_dirs.append("citations")
                    log.warning("get_citations failed for %s: %s", seed_id, e)

            # S2-403 fallback — EuropePMC, but ONLY for biomedical seeds AND
            # ONLY for the direction(s) that actually failed (so a succeeded
            # S2 direction isn't re-fetched from EuropePMC, which would
            # duplicate papers under a different ID namespace).
            if failed_dirs:
                bio = _biomedical_epmc_id(db, seed_id)
                if bio is None:
                    warnings.append(
                        f"S2 unavailable for {seed_id} and no biomedical "
                        f"(PMID/PMCID) identifier for EuropePMC fallback — "
                        f"its {'/'.join(failed_dirs)} are missing from these results."
                    )
                else:
                    source, ext_id = bio
                    try:
                        if "references" in failed_dirs:
                            refs.extend(epmc.references(source, ext_id, limit=100))
                        if "citations" in failed_dirs:
                            refs.extend(epmc.citations(source, ext_id, limit=100))
                        warnings.append(
                            f"S2 unavailable for {seed_id}; its {'/'.join(failed_dirs)} came from "
                            f"EuropePMC (biomedical index, up to 100 per direction)."
                        )
                    except (RuntimeError, httpx.HTTPError) as e:
                        warnings.append(f"EuropePMC fallback failed for {seed_id}: {e}")

            for paper in refs:
                pid = paper["paper_id"]
                if pid not in all_papers:
                    all_papers[pid] = paper
                    paper_seeds[pid] = set()
                paper_seeds[pid].add(seed_id)

        # Overlap filtering for multi-seed (PaperQA2: alpha=0.34)
        min_overlap = math.ceil(0.34 * len(paper_ids))

        filtered = [
            (pid, paper) for pid, paper in all_papers.items()
            if len(paper_seeds[pid]) >= min_overlap
            and pid not in paper_ids  # exclude seeds
        ]

        # Sort by citation count (descending) and limit
        filtered.sort(key=lambda x: x[1].get("citation_count", 0), reverse=True)
        filtered = filtered[:limit]

        # Auto-save
        saved = 0
        if auto_save:
            for pid, paper in filtered:
                db.upsert_paper(paper)
                saved += 1

        return {
            "discovered": len(filtered),
            "saved": saved,
            "direction": direction,
            "seeds": paper_ids,
            "overlap_threshold": min_overlap,
            "papers": [
                {
                    "paper_id": pid,
                    "title": paper.get("title", ""),
                    "year": paper.get("year"),
                    "citations": paper.get("citation_count", 0),
                    "found_via": list(paper_seeds[pid]),
                }
                for pid, paper in filtered
            ],
            **({"warnings": warnings} if warnings else {}),
        }

    @mcp.tool(annotations=_RO, tags={"discovery"})
    def pubmed_links(
        ctx: Context,
        pmids: list[str],
        target_db: str = "gene",
    ) -> dict:
        """Map PubMed IDs to linked records in another NCBI database (ELink).

        The one capability Semantic Scholar / OpenAlex / EuropePMC can't match:
        PubMed's curated cross-database links. Given PMIDs (e.g. from
        search_papers with backend="europepmc", whose results carry PubMed IDs
        in external_ids), returns the associated genes / compounds / sequences.

        Batched — pass many PMIDs in one call; one HTTP request resolves them
        all, so there's no need to loop per-paper.

        Args:
            pmids: PubMed IDs to link from.
            target_db: Entrez DB to link into — one of "gene", "pccompound",
                "nuccore", "protein", "pmc", or "pubmed" (related articles).
        """
        pubmed = ctx.lifespan_context["pubmed"]
        try:
            return pubmed.elink(pmids, target_db=target_db)
        except ValueError as e:
            return {"error": str(e)}
        except (RuntimeError, httpx.HTTPError) as e:
            log.warning("pubmed_links failed: %s", e)
            return {"error": f"NCBI ELink unavailable. ({e})"}

    # ── Corpus management ────────────────────────────────────────

    @mcp.tool(annotations=_RO_LOCAL, tags={"corpus"})
    def corpus_lookup(ctx: Context, identifier: str) -> dict:
        """Look up canonical source bytes and parsed markdown by DOI, PMID, PMCID, or source id.

        Use this before an upstream fetch. The result reports the exact local
        paths and parse state without querying the retired annotation graph.
        """
        value = identifier.strip()
        if value.startswith(("doi_", "pmid_", "pmcid_", "sha_")):
            source_id = value
        else:
            source_id = parse_source_identifier(value).get("source_id")
        if not source_id:
            return {
                "error": "unrecognized identifier",
                "identifier": identifier,
                "accepted": ["DOI", "PMID", "PMCID", "doi_*", "pmid_*", "pmcid_*", "sha_*"],
            }

        store = corpus_store()
        if not store.exists(source_id):
            return {"source_id": source_id, "present": False}
        record = store.get(source_id)
        parsed = record.parsed_markdown_path()
        return {
            "source_id": source_id,
            "present": True,
            "doi": record.metadata.get("doi"),
            "pmid": record.metadata.get("pmid"),
            "title": record.metadata.get("title"),
            "source_type": record.metadata.get("source_type"),
            "pdf_sha256": record.metadata.get("pdf_sha256"),
            "content_hash": record.metadata.get("content_hash"),
            "parsed_present": parsed is not None,
            "paths": {
                "directory": str(record.path),
                "pdf": str(record.pdf_path) if record.pdf_path.exists() else None,
                "parsed_markdown": str(parsed) if parsed else None,
                "metadata": str(record.path / "metadata.json"),
            },
        }

    @mcp.tool(annotations=_WRITE, tags={"corpus"})
    def corpus_ingest(
        ctx: Context,
        pdf_path: str | None = None,
        url: str | None = None,
        doi: str | None = None,
        pmid: str | None = None,
        title: str | None = None,
        source_type: str = "paper",
        skip_parse: bool = False,
    ) -> dict:
        """Ingest one local PDF or URL into the canonical local source store.

        Exactly one of ``pdf_path`` or ``url`` is required. Identity is stable
        by DOI/PMID when supplied and otherwise by content hash.
        """
        if bool(pdf_path) == bool(url):
            return {"error": "provide exactly one of pdf_path or url"}
        try:
            if pdf_path:
                metadata = ingest_pdf(
                    corpus_store(),
                    Path(pdf_path),
                    doi=doi,
                    pmid=pmid,
                    title=title,
                    source_type=source_type,
                    skip_parse=skip_parse,
                )
            else:
                metadata = ingest_url(
                    corpus_store(),
                    url or "",
                    doi=doi,
                    pmid=pmid,
                    title=title,
                    source_type=source_type,
                )
        except (FileNotFoundError, ValueError, RuntimeError, OSError, httpx.HTTPError) as exc:
            return {"error": str(exc), "error_type": type(exc).__name__}
        source_id = metadata["paper_id"]
        record = corpus_store().get(source_id)
        return {
            "source_id": source_id,
            "pdf_sha256": metadata.get("pdf_sha256"),
            "content_hash": metadata.get("content_hash"),
            "directory": str(record.path),
            "parsed_markdown": str(record.parsed_markdown_path()) if record.parsed_markdown_path() else None,
        }

    @mcp.tool(annotations=_RO_LOCAL, tags={"corpus"})
    def corpus_status(ctx: Context) -> dict:
        """Return reproducible source and parse-health counts for the local store."""
        return parse_health_report(corpus_store())

    @mcp.tool(annotations=_WRITE, tags={"corpus"})
    def save_paper(ctx: Context, paper_id: str) -> dict:
        """Save a paper to the local corpus by its Semantic Scholar paper ID.

        Use after search_papers to persist interesting results. Fetches full
        metadata from S2 and stores locally.

        Args:
            paper_id: S2 paper ID (40-char hex hash), OpenAlex W-prefixed ID, or
                      arXiv:<id>. W-prefixed IDs are resolved via OpenAlex
                      automatically; arXiv ids fall back to the arXiv API when S2
                      has not indexed the paper yet or is unavailable.
        """
        s2 = ctx.lifespan_context["s2"]
        oa = ctx.lifespan_context["oa"]
        db = ctx.lifespan_context["db"]

        # Detect OpenAlex W-prefixed IDs and resolve via OpenAlex backend
        if paper_id.startswith("W"):
            log.info("Detected OpenAlex W-prefixed ID %s, resolving via OpenAlex", paper_id)
            try:
                paper = oa.get_paper(paper_id)
            except (RetryError, httpx.HTTPError) as e:
                cause = e.last_attempt.exception() if isinstance(e, RetryError) and e.last_attempt else e
                log.warning("OpenAlex get_paper failed: %s", cause)
                return {"error": f"OpenAlex unavailable. ({cause})"}
            if paper is None:
                return {"error": f"Paper {paper_id} not found on OpenAlex"}
            db.upsert_paper(paper)
            return {"saved": paper["title"], "paper_id": paper["paper_id"]}

        if paper_id.lower().startswith("alphaxiv:"):
            return {"error": f"{paper_id} is an alphaXiv-hosted paper, not on arXiv or Semantic "
                             "Scholar; no metadata source to save it from."}

        arxiv_id = paper_id.split(":", 1)[1] if paper_id.lower().startswith("arxiv:") else None
        s2_failure = None
        try:
            paper = s2.get_paper(paper_id)
        except (RetryError, httpx.HTTPError) as e:
            cause = e.last_attempt.exception() if isinstance(e, RetryError) and e.last_attempt else e
            log.warning("S2 get_paper failed: %s", cause)
            paper, s2_failure = None, cause
        if paper is None and arxiv_id:
            # S2 lags new arXiv submissions by days; arXiv itself is authoritative.
            try:
                paper = get_arxiv_paper(arxiv_id)
            except (ValueError, RuntimeError, httpx.HTTPError, ET.ParseError) as e:
                return {"error": f"{paper_id}: S2 {'failed (' + str(s2_failure) + ')' if s2_failure else 'has no record'}, "
                                 f"arXiv lookup failed ({e})"}
            if paper is not None:
                log.info("Saved %s from the arXiv API (S2 %s)", paper_id,
                         "unavailable" if s2_failure else "not yet indexed")
        if paper is None:
            if s2_failure:
                return {"error": f"Semantic Scholar rate-limited or unavailable. ({s2_failure})"}
            return {"error": f"Paper {paper_id} not found on Semantic Scholar"
                             + (" or arXiv" if arxiv_id else "")}
        db.upsert_paper(paper)
        return {"saved": paper["title"], "paper_id": paper["paper_id"]}

    @mcp.tool(annotations=_WRITE, tags={"corpus"})
    def fetch_paper(
        ctx: Context,
        paper_id: str | None = None,
        doi: str | None = None,
        url: str | None = None,
    ) -> dict:
        """Download a paper's PDF and extract full text.

        arXiv papers (DOI 10.48550/arXiv.* or an arxiv.org URL) go straight to the
        real arxiv.org/pdf URL — this now WORKS, no ar5iv/curl workaround needed.
        Otherwise tries Sci-Hub first (most reliable for paywalled papers), then OA.
        The paper must be saved to the corpus first (via save_paper), OR
        provide a DOI/URL directly.

        Args:
            paper_id: Semantic Scholar paper ID (must be in corpus already).
            doi: DOI to download directly (will also save to corpus).
            url: Direct PDF URL to download.
        """
        db = ctx.lifespan_context["db"]
        s2 = ctx.lifespan_context["s2"]

        try:
            # Resolve DOI
            resolved_doi = doi
            target_paper_id = paper_id

            if paper_id and not doi:
                paper = db.get_paper(paper_id)
                if paper is None:
                    return {"error": f"Paper {paper_id} not in corpus. Use save_paper first."}
                resolved_doi = paper.get("doi")
                if not resolved_doi and not url:
                    oa_url = paper.get("open_access_url")
                    if oa_url:
                        url = oa_url
                    else:
                        return {"error": f"Paper {paper_id} has no DOI or OA URL."}

            metadata_note = None
            if doi and not paper_id:
                # Always key the corpus row by the REQUESTED DOI so callers can
                # find what they asked for. S2 enrichment is supplementary and
                # must not override the primary key.
                #
                # Why: s2.search(doi, limit=1) is a fuzzy text search that
                # routinely returns a similar-but-different paper than the
                # requested DOI. Worse, the row's `doi` column then gets S2's
                # canonical-DOI value (which may be a different paper entirely)
                # while the PDF on disk IS the requested DOI's content. That
                # mismatch broke 15+ papers in the 2026-05-10 drain prep —
                # consumers couldn't find what they fetched. Use the DOI-typed
                # `/paper/DOI:<X>` endpoint for exact lookup, and pin the
                # primary key + doi field to the requested DOI regardless of
                # what S2 says.
                target_paper_id = doi.replace("/", "_")
                try:
                    s2_paper = s2.get_paper(f"DOI:{doi}")
                except (RetryError, httpx.HTTPError) as e:
                    cause = e.last_attempt.exception() if isinstance(e, RetryError) and e.last_attempt else e
                    s2_paper = None
                    metadata_note = f"S2 metadata lookup failed ({cause}); saved with a placeholder title"
                if s2_paper:
                    # Enrich with S2 metadata but override identity fields to
                    # match the requested DOI. The PDF we'll fetch is keyed on
                    # `doi` not `s2_paper["doi"]`, so consistency wins.
                    s2_paper = dict(s2_paper)
                    s2_paper["paper_id"] = target_paper_id
                    s2_paper["doi"] = doi
                    db.upsert_paper(s2_paper)
                else:
                    db.upsert_paper({"paper_id": target_paper_id, "doi": doi, "title": f"DOI: {doi}"})

            if url and not target_paper_id:
                # URL-only fetch: auto-create corpus entry so read_paper works
                url_hash = hashlib.md5(url.encode()).hexdigest()[:16]
                target_paper_id = f"url_{url_hash}"
                # Extract a readable title from the URL filename
                url_filename = url.rstrip("/").rsplit("/", 1)[-1]
                title = url_filename if url_filename else f"URL: {url[:80]}"
                db.upsert_paper({"paper_id": target_paper_id, "title": title, "open_access_url": url})
                log.info("Auto-created corpus entry %s for URL %s", target_paper_id, url)

            # Download PDF → canonical store. download_paper/download_url
            # ingest into ~/Projects/corpus/ and return a store paper_id
            # (distinct from target_paper_id, which is the corpus row key).
            store_paper_id = None
            failures: list[str] = []
            try:
                if resolved_doi:
                    try:
                        store_paper_id = download_paper(resolved_doi)
                    except DownloadError as e:
                        failures.append(str(e))
                if not store_paper_id and url:
                    try:
                        store_paper_id = download_url(url)
                    except DownloadError as e:
                        failures.append(str(e))
            except IngestError as e:
                return {"error": str(e)}

            if not store_paper_id:
                return {"error": "Could not download PDF: " + (" | ".join(failures) or
                                                               "no DOI or URL to try")}

            pdf_path = corpus_store().paper_path(store_paper_id) / "paper.pdf"

            # Extract text — prefers parsed/paper.md, falls back to Gemini/PyMuPDF.
            full_text, text_source = extract_text(store_paper_id)
            if not full_text.strip():
                return {"error": f"PDF ingested but no text extractable: {store_paper_id}"}

            # Store in DB
            if target_paper_id:
                db.update_paper_pdf(target_paper_id, str(pdf_path), full_text)

            chars = len(full_text)
            est_tokens = chars // 4

            # Auto-assess quality on fetch
            quality_card = None
            if target_paper_id:
                try:
                    from research_mcp.quality import assess_paper
                    q = assess_paper(target_paper_id, db)
                    quality_card = json.loads(q.to_json())
                except Exception as e:
                    log.warning("Quality assessment failed for %s: %s", target_paper_id, e)
                    quality_card = {"error": str(e)}

            result = {
                "paper_id": target_paper_id,
                "store_paper_id": store_paper_id,
                "doi": resolved_doi,
                "pdf": pdf_path.name,
                "size_mb": round(pdf_path.stat().st_size / 1_048_576, 1),
                "text_chars": chars,
                "text_source": text_source,
                **({"metadata_warning": metadata_note} if metadata_note else {}),
                "est_tokens": est_tokens,
                "preview": full_text[:500] + "..." if chars > 500 else full_text,
            }
            if target_paper_id:
                paper_meta = db.get_paper(target_paper_id) or {}
                if paper_meta.get("title"):
                    result["title"] = paper_meta["title"]
            if quality_card:
                if "error" in quality_card:
                    result["quality_status"] = "failed"
                elif is_degraded(quality_card):
                    result["quality_status"] = "degraded"
                else:
                    result["quality_status"] = "assessed"
                result["quality"] = quality_card

            return result
        finally:
            pass

    @mcp.tool(annotations=_RO_LOCAL, tags={"corpus"})
    def read_paper(ctx: Context, paper_id: str) -> dict:
        """Get full extracted text of a paper. Must have been fetched first."""
        db = ctx.lifespan_context["db"]
        paper = db.get_paper(paper_id)
        if paper is None:
            return {"error": f"Paper {paper_id} not in corpus"}
        if not paper.get("full_text"):
            return {"error": f"Paper {paper_id} has no full text. Use fetch_paper first."}
        return {
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "text": paper["full_text"],
            "chars": len(paper["full_text"]),
        }

    @mcp.tool(annotations=_RO_LOCAL, tags={"corpus"})
    def get_paper(ctx: Context, paper_id: str) -> dict:
        """Get full details of a saved paper from the local corpus.

        Includes quality_status: 'assessed', 'degraded' (a lookup failed or the card
        predates retraction_check; retracted=None means unknown; re-run fetch_paper to
        re-assess) or 'unassessed'.
        """
        db = ctx.lifespan_context["db"]
        paper = db.get_paper(paper_id)
        if paper is None:
            return {"error": f"Paper {paper_id} not in local corpus"}
        # Quality-by-default: flag unassessed papers
        quality = db.get_paper_quality(paper_id)
        if quality:
            paper["quality_status"] = "degraded" if is_degraded(quality) else "assessed"
            paper["quality"] = quality
        else:
            paper["quality_status"] = "unassessed"
        return paper

    @mcp.tool(annotations=_RO_LOCAL, tags={"corpus"})
    def list_corpus(ctx: Context, limit: int = 50) -> list[dict]:
        """List papers saved in the local corpus, newest-saved first."""
        db = ctx.lifespan_context["db"]
        papers = db.list_papers(limit=limit)
        return [
            {
                "paper_id": p["paper_id"],
                "title": p["title"],
                "year": p.get("year"),
                "citations": p.get("citation_count"),
            }
            for p in papers
        ]

    @mcp.tool(annotations=_WRITE, tags={"corpus"})
    def export_for_selve(ctx: Context) -> dict:
        """Export corpus to selve-compatible JSON for embedding.

        After calling this, run ./selve update to embed papers into the unified index.
        Then search with: ./selve search "query" -s papers
        """
        db = ctx.lifespan_context["db"]
        sr = ctx.lifespan_context["selve_root"]
        entries = db.export_for_selve()
        out = sr / "interpreted" / "research_papers_export.json"
        out.write_text(json.dumps({"entries": entries}, indent=2))
        return {"exported": len(entries), "path": str(out)}

    # ── Synthesis ────────────────────────────────────────────────

    @mcp.tool(annotations=_RO_LOCAL, tags={"synthesis"})
    async def ask_papers(
        ctx: Context,
        question: str,
        paper_ids: list[str] | None = None,
        model: str | None = None,
        use_rcs: bool = False,
    ) -> dict:
        """Ask a question against full-text papers using Claude (llmx subscription).

        Two modes:
        - Default (use_rcs=False): stuffs full paper texts into context (CAG).
        - RCS (use_rcs=True): scores chunks for relevance first, then synthesizes
          only the relevant evidence. Higher quality for focused questions.

        Args:
            question: Research question. Be specific for best results.
            paper_ids: Optional list of paper IDs to query. If None, uses all papers with text.
            model: Override the Claude model (e.g. 'claude-fable-5-1').
            use_rcs: If True, score chunks for relevance before synthesis (slower but more focused).
        """
        db = ctx.lifespan_context["db"]
        papers = db.get_papers_with_text(paper_ids)
        if not papers:
            return {"error": "No papers with full text. Use fetch_paper to download PDFs first."}

        if use_rcs:
            prepared = await prepare_evidence_async(question, papers)
            if not prepared["evidence"]:
                if prepared["chunks_failed"]:
                    return {"error": (
                        f"RCS scoring failed on {prepared['chunks_failed']} of "
                        f"{prepared['chunks_failed'] + prepared['chunks_scored']} chunks "
                        "(empty or unparsable model output) and no scored chunk reached "
                        "the threshold. Treat this as a tool failure, not a negative: "
                        "retry without use_rcs.")}
                return {"error": "No relevant evidence found after RCS scoring."}
            result = ask_corpus_rcs(question, prepared["evidence"], model=model)
            if prepared["chunks_failed"]:
                # Partial scoring failure: the answer rests on the chunks that scored.
                result["rcs_chunks_failed"] = prepared["chunks_failed"]
                result["rcs_chunks_scored"] = prepared["chunks_scored"]
            return result

        return ask_corpus(question, papers, model=model)

    @mcp.tool(annotations=_RO_LOCAL, tags={"synthesis"})
    async def prepare_evidence(
        ctx: Context,
        query: str,
        paper_ids: list[str] | None = None,
        min_score: float = 3.0,
    ) -> dict:
        """Score paper text chunks for relevance to a research question (RCS).

        Chunks each paper's full text, scores the chunks with Claude, returns sorted
        summaries with relevance scores. PaperQA2 ablation showed removing this
        step drops accuracy (p<0.001). Use before ask_papers for better synthesis.

        Args:
            query: Research question to score relevance against.
            paper_ids: Papers to process. If None, uses all papers with text.
            min_score: Minimum relevance score (0-10) to include. Default 3.
        """
        db = ctx.lifespan_context["db"]
        papers = db.get_papers_with_text(paper_ids)
        if not papers:
            return {"error": "No papers with full text. Use fetch_paper first."}
        prepared = await prepare_evidence_async(query, papers, min_score=min_score)
        return {
            "query": query,
            "papers_processed": len(papers),
            "evidence_chunks": len(prepared["evidence"]),
            "chunks_failed": prepared["chunks_failed"],
            "evidence": prepared["evidence"],
        }

    @mcp.tool(annotations=_RO_LOCAL, tags={"synthesis"})
    async def extract_table(
        ctx: Context,
        paper_ids: list[str],
        columns: list[dict] | None = None,
        preset: str | None = None,
    ) -> dict:
        """Extract structured data from papers (Elicit-style comparison table).

        Extracts specified columns from each paper in parallel via Claude.
        Returns a table where each row is a paper and columns are the requested fields.

        Args:
            paper_ids: Papers to extract from.
            columns: Column definitions, e.g. [{"name": "sample_size", "prompt": "Total sample size (N)"}].
            preset: Use a preset column set instead: "clinical" (sample_size, study_design, population, main_finding, effect_size).
        """
        db = ctx.lifespan_context["db"]
        papers = db.get_papers_with_text(paper_ids)
        if not papers:
            return {"error": "No papers with full text. Use fetch_paper first."}

        if preset and preset in COLUMN_PRESETS:
            cols = COLUMN_PRESETS[preset]
        elif columns:
            cols = columns
        else:
            return {"error": "Provide columns or a preset ('clinical')."}

        rows = await extract_table_async(papers, cols)
        return {
            "papers_processed": len(papers),
            "columns": [c["name"] for c in cols],
            "rows": rows,
        }

    # ── Web sources ──────────────────────────────────────────────

    @mcp.tool(annotations=_WRITE, tags={"sources"})
    def save_source(ctx: Context, url: str, title: str, content: str) -> dict:
        """Archive a web source (blog post, docs, news article) with its content.

        Use after fetching a URL via WebFetch/Exa to persist it for later retrieval.
        Automatically extracts domain and computes content hash.

        Args:
            url: The source URL.
            title: Page title.
            content: The fetched content (markdown or plain text).
        """
        db = ctx.lifespan_context["db"]
        domain = urlparse(url).netloc
        content_hash = hashlib.md5(content.encode()).hexdigest()
        db.save_source(url, title, domain, content, content_hash)
        result = {"url": url, "title": title, "domain": domain, "chars": len(content)}
        rank = _cc_lookup(url)
        if rank is not None:
            result["authority"] = {"tier": rank["tier"], "harmonic_pos": rank["harmonic_pos"]}
        return result

    @mcp.tool(annotations=_RO_LOCAL, tags={"sources"})
    def get_source(ctx: Context, url: str) -> dict:
        """Retrieve an archived web source by URL."""
        db = ctx.lifespan_context["db"]
        source = db.get_source(url)
        if source is None:
            return {"error": f"Source not archived: {url}"}
        return source

    @mcp.tool(annotations=_RO_LOCAL, tags={"sources"})
    def list_sources(ctx: Context, limit: int = 50, domain: str | None = None) -> list[dict]:
        """List archived web sources, newest first.

        Args:
            limit: Max results (default 50).
            domain: Optional domain filter (e.g. "arxiv.org").
        """
        db = ctx.lifespan_context["db"]
        return db.list_sources(limit=limit, domain=domain)

    @mcp.tool(annotations=_RO_LOCAL, tags={"sources"})
    def grade_domain(ctx: Context, domain_or_url: str) -> dict:
        """Look up a domain's authority via Common Crawl's domain ranks.

        Returns harmonic centrality + pagerank position from the latest CC web
        graph release. Useful as a cheap prior before fetching a web source:
        a top10k domain is a mainstream site, a tail domain is obscure.

        Requires the ranks parquet cache (one-time ~2.4GB download). If missing,
        returns a hint to run `scripts/cc-domain-ranks.sh refresh` in this repo.

        Tiers: top10k, top100k, top1m, tail, unranked (not in dataset).

        Args:
            domain_or_url: A URL, hostname, or bare domain.
        """
        result = _cc_lookup(domain_or_url)
        if result is None:
            return {
                "error": "cc_ranks_cache_missing",
                "hint": "Run `~/Projects/research-mcp/scripts/cc-domain-ranks.sh refresh` to populate ~/.cache/cc-domain-ranks/latest.parquet",
            }
        return result

    # ── Verification ─────────────────────────────────────────────

    @mcp.tool(annotations=_RO, tags={"verification"})
    def verify_claim(ctx: Context, claim: str) -> dict:
        """Verify a factual claim against web sources via Exa /answer.

        Returns structured verdict with evidence and citations. Cached 7 days.
        Uses Exa's web-grounded LLM — not a cross-model adversarial check.

        Args:
            claim: A specific factual claim to verify (e.g. "SpaceX was valued at $350B in Dec 2024").
        """
        exa = ctx.lifespan_context.get("exa")
        db = ctx.lifespan_context["db"]

        if exa is None:
            return {
                "verdict": "insufficient",
                "evidence_summary": "Exa not configured — set EXA_API_KEY environment variable",
                "confidence": 0.0,
                "citations": [],
                "cost_dollars": None,
                "cached": False,
                "error": "no_api_key",
            }

        return exa_verify_claim(claim, exa, db=db)

    @mcp.tool(annotations=_RO, tags={"verification"})
    def verify_claim_with_quote(ctx: Context, claim: str, source_url: str) -> dict:
        """Verify a claim against a specific source URL, extracting the supporting quote.

        Quote-anchored verification: checks whether a specific source supports the
        claim and returns the exact quote. More auditable than general verify_claim.
        Use when the claim has an attributed source (e.g. tagged [SOURCE: url]).

        Args:
            claim: The factual claim to verify.
            source_url: The URL the claim is attributed to.
        """
        exa = ctx.lifespan_context.get("exa")
        db = ctx.lifespan_context["db"]

        if exa is None:
            return {
                "verdict": "insufficient",
                "supporting_quote": "",
                "evidence_summary": "Exa not configured — set EXA_API_KEY environment variable",
                "confidence": 0.0,
                "citations": [],
                "cost_dollars": None,
                "cached": False,
                "error": "no_api_key",
            }

        return exa_verify_with_quote(claim, source_url, exa, db=db)

    @mcp.tool(annotations=_RO, tags={"verification"})
    def resolve_doi(doi: str | None = None, dois: list[str] | None = None) -> dict | list[dict]:
        """Resolve DOI(s) to paper metadata via CrossRef (fallback: Semantic Scholar).

        Returns title, journal, year, and authors. Use to verify that a DOI
        in a document matches the paper described in surrounding text.

        Pass `doi` for a single lookup, or `dois` for batch resolution.

        Args:
            doi: A single DOI string (e.g. "10.1038/s41586-020-2012-7").
            dois: A list of DOI strings for batch resolution.
        """
        def _clean(d: str) -> str:
            return d.strip().removeprefix("https://doi.org/").removeprefix("http://doi.org/")

        if dois:
            return [resolve_doi_metadata(_clean(d)) for d in dois]
        if doi:
            return resolve_doi_metadata(_clean(doi))
        return {"error": "Provide either `doi` (single) or `dois` (batch)."}

    # ── Interaction Evidence ──────────────────────────────────────

    @mcp.tool(annotations=_RO, tags={"discovery", "supplements"})
    def interaction_evidence(
        ctx: Context,
        compound_a: str,
        compound_b: str,
        limit: int = 10,
    ) -> dict:
        """Search for published evidence of interaction between two compounds.

        Queries Semantic Scholar for papers mentioning both compounds together.
        Returns papers where both appear in title or abstract, with relevance scoring.
        Useful for supplement-supplement, drug-supplement, or drug-drug interaction checks.

        Args:
            compound_a: First compound name (e.g. "melatonin", "ashwagandha").
            compound_b: Second compound name (e.g. "magnesium", "creatine").
            limit: Max papers to search (default 10, capped at 50).
        """
        s2 = ctx.lifespan_context["s2"]
        capped = min(limit, 50)

        query = f"{compound_a} {compound_b} interaction"
        try:
            papers = s2.search(query, limit=capped)
        except Exception as exc:
            return {
                "compound_a": compound_a,
                "compound_b": compound_b,
                "error": f"S2 search failed: {type(exc).__name__}",
                "papers": [],
            }

        # Filter to papers mentioning both compounds
        a_lower = compound_a.lower()
        b_lower = compound_b.lower()
        hits = []
        for p in papers:
            text = f"{p.get('title', '')} {p.get('abstract', '')}".lower()
            if a_lower in text and b_lower in text:
                hits.append({
                    "paper_id": p.get("paperId"),
                    "title": p.get("title"),
                    "year": p.get("year"),
                    "citation_count": p.get("citationCount"),
                    "doi": (p.get("externalIds") or {}).get("DOI"),
                    "pmid": (p.get("externalIds") or {}).get("PubMed"),
                })

        return {
            "compound_a": compound_a,
            "compound_b": compound_b,
            "query": query,
            "searched": len(papers),
            "co_mention_hits": len(hits),
            "papers": hits,
        }

    # ── Deep Research ─────────────────────────────────────────────

    @mcp.tool(annotations=_RO, tags={"deep-research"})
    async def deep_research(
        ctx: Context,
        query: str,
        timeout: int = 1200,
        use_max: bool = False,
    ) -> dict:
        """Autonomous multi-step web research via Gemini Deep Research agent.

        Launches an async research job that conducts ~80-160 web searches,
        reads sources, and produces a synthesis report with citations.
        Most jobs complete within 20 minutes (limit 60). Cost: ~$1-3 per task,
        ~$3-7 with use_max. Needs GEMINI_API_KEY_METERED (or GEMINI_API_KEY).

        Use for: comprehensive literature surveys, multi-source investigations,
        questions requiring synthesis across many web sources.

        Do NOT use for: quick factual lookups (use verify_claim or Exa), single-paper
        questions (use ask_papers), or time-sensitive queries (<30s needed).

        Args:
            query: Research question or topic. Be specific for best results.
            timeout: Max seconds to wait (default 1200). On timeout the job keeps
                running; collect it with get_deep_research_status.
            use_max: Use the Deep Research Max agent for exhaustive surveys.
        """
        return await _run_deep_research(query, timeout=timeout, use_max=use_max)

    @mcp.tool(annotations=_RO, tags={"deep-research"})
    async def get_deep_research_status(
        ctx: Context,
        interaction_id: str,
    ) -> dict:
        """Check status or retrieve results of a previously started deep research.

        Use after deep_research returns status "running" to collect the report.

        Args:
            interaction_id: The interaction ID from a prior deep_research call.
        """
        return await _get_deep_research(interaction_id)

    return mcp


def _load_home_env() -> None:
    """Backfill os.environ from the keychain secret store, scoped as shells see it.

    MCP clients that spawn this server without the keys (codex's config.toml passes
    only its env_vars list) otherwise run keyless: every codex verify_claim call
    2026-07-03→17 failed with "Exa not configured". ~/.env was the source until the
    store moved to the keychain (2026-10-24); the store's own loader and policy run
    here so metered LLM keys keep their _METERED names. Explicit environment always
    wins — values are setdefault only.
    """
    scripts = Path.home() / "dotfiles" / "scripts"
    if not (scripts / "secret-env-load.sh").exists():
        log.warning("[DEGRADED] keychain secret store loader not found; running with the inherited environment only")
        return
    script = (
        f"source {scripts / 'secret-env-policy.sh'} && source {scripts / 'secret-env-load.sh'}"
        " && secret_env_load && scope_secret_env && env -0"
    )
    try:
        out = subprocess.run(["/bin/zsh", "-f", "-c", script], capture_output=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("[DEGRADED] keychain secret store unreadable (%s); running with the inherited environment only", type(exc).__name__)
        return
    for record in out.decode().split("\0"):
        key, sep, value = record.partition("=")
        if sep and key and value and any(t in key for t in ("KEY", "TOKEN", "SECRET")):
            os.environ.setdefault(key, value)


def _isolate_stdio_transport():
    """Reserve the real stdout for JSON-RPC; send every other write to stderr.

    stdout is the stdio transport channel, so a stray print() (the corpus code
    prints progress) corrupts the protocol. A per-call redirect_stdout would race
    with worker threads, so redirect at the descriptor level: the transport gets
    a private dup of fd 1, fd 1 and sys.stdout become stderr (this also covers
    child processes and C extensions).
    """
    import io
    from functools import partial

    import anyio
    from fastmcp.server.mixins import transport
    from mcp.server.stdio import stdio_server

    sys.stdout.flush()
    rpc_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    rpc_out = anyio.wrap_file(io.TextIOWrapper(os.fdopen(rpc_fd, "wb"), encoding="utf-8"))
    transport.stdio_server = partial(stdio_server, stdout=rpc_out)


def main():
    _load_home_env()
    mcp = create_mcp()
    _isolate_stdio_transport()
    mcp.run()
