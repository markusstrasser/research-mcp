"""Canonical paper-store identity, counts, ingest, and MCP boundary tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastmcp import Client

from research_mcp.corpus import parse_health
from research_mcp.corpus.identity import derive_source_id, parse_source_identifier
from research_mcp.corpus.ingest import ingest_pdf
from research_mcp.corpus.store import (
    CorpusStore,
    PaperStoreError,
    PathTraversalError,
    compute_parsed_sha,
)
from research_mcp.server import create_mcp


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CorpusStore:
    root = tmp_path / "corpus"
    root.mkdir()
    monkeypatch.setenv("CORPUS_ROOT", str(root))
    monkeypatch.setenv("RESEARCH_MCP_AUTO_PARSE", "0")
    return CorpusStore(root)


@pytest.fixture
def tiny_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.pdf"
    path.write_bytes(
        b"%PDF-1.4\n1 0 obj<< /Type /Catalog >>endobj\n"
        b"trailer<< /Root 1 0 R >>\n%%EOF\n"
    )
    return path


def test_source_identity_is_stable() -> None:
    assert derive_source_id(doi="10.1038/S41586-021-03491-6") == (
        "doi_10_1038_s41586_021_03491_6"
    )
    assert parse_source_identifier("PMID:12345678")["source_id"] == "pmid_12345678"
    assert parse_source_identifier("PMC123")["source_id"] == "pmcid_pmc123"


def test_ingest_is_idempotent_and_rejects_identity_collision(
    store: CorpusStore, tiny_pdf: Path, tmp_path: Path
) -> None:
    first = ingest_pdf(store, tiny_pdf, doi="10.1234/test", skip_parse=True)
    second = ingest_pdf(store, tiny_pdf, doi="10.1234/test", skip_parse=True)
    assert first["paper_id"] == second["paper_id"] == "doi_10_1234_test"
    assert first["pdf_sha256"] == second["pdf_sha256"]

    changed = tmp_path / "changed.pdf"
    changed.write_bytes(tiny_pdf.read_bytes() + b"different")
    with pytest.raises(PaperStoreError):
        ingest_pdf(store, changed, doi="10.1234/test", skip_parse=True)


def test_store_counts_and_parse_health(store: CorpusStore, tiny_pdf: Path) -> None:
    meta = ingest_pdf(store, tiny_pdf, doi="10.1234/test", skip_parse=True)
    parsed = store.paper_path(meta["paper_id"]) / "parsed.test@1"
    parsed.mkdir()
    (parsed / "page.md").write_text("# Title\n\n" + "body " * 150)
    sha = compute_parsed_sha(parsed)
    (parsed / "parsed.sha256").write_text(sha + "\n")
    store.update_metadata(meta["paper_id"], parsed_sha256=sha)

    report = parse_health.parse_health_report(store)
    assert report["sources_total"] == 1
    assert report["papers_total"] == 1
    assert report["papers_parsed"] == 1
    assert report["unhealthy_count"] == 0


def test_store_rejects_path_traversal(store: CorpusStore) -> None:
    with pytest.raises(PathTraversalError):
        store.paper_path("../../outside")


@pytest.mark.anyio
async def test_corpus_lookup_ingest_and_status_tools(
    store: CorpusStore, tiny_pdf: Path, tmp_path: Path
) -> None:
    mcp = create_mcp(data_dir=tmp_path / "discovery", selve_root=tmp_path / "selve")
    async with Client(mcp) as client:
        ingest_result = await client.call_tool(
            "corpus_ingest",
            {"pdf_path": str(tiny_pdf), "doi": "10.1234/test", "skip_parse": True},
        )
        ingested = json.loads(ingest_result.content[0].text)
        assert ingested["source_id"] == "doi_10_1234_test"

        lookup_result = await client.call_tool(
            "corpus_lookup", {"identifier": "doi:10.1234/test"}
        )
        lookup = json.loads(lookup_result.content[0].text)
        assert lookup["present"] is True
        assert lookup["paths"]["pdf"].endswith("paper.pdf")

        status_result = await client.call_tool("corpus_status", {})
        status = json.loads(status_result.content[0].text)
        assert status["sources_total"] == 1
        assert status["papers_unparsed"] == 1
