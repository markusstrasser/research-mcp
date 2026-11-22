"""Extractors must distinguish failed/corrupt output from clean results."""

from __future__ import annotations

from pathlib import Path

import pytest

from research_mcp.corpus.extract import html_trafilatura, pdf_mineru
from research_mcp.corpus.ingest import ingest_html
from research_mcp.corpus.parse_health import ContentValidityError, ingest_reject_reason
from research_mcp.corpus.store import CorpusStore


def test_trafilatura_none_raises(monkeypatch):
    import trafilatura

    monkeypatch.setattr(trafilatura, "extract", lambda *a, **k: None)
    with pytest.raises(ContentValidityError, match="no extractable content"):
        html_trafilatura.extract_from_bytes(b"<html></html>", url="https://x.org")


def test_pubmed_cookie_interstitial_is_rejected():
    capture = (
        "---\ntitle: Cookies must be enabled\n---\n"
        "Cookies must be enabled\nEnable cookies for\npubmed.ncbi.nlm.nih.gov\n"
        "and reload this page to continue."
    )
    assert ingest_reject_reason(capture) == "bot_challenge"
    assert ingest_reject_reason("Cookies must be enabled for this experiment.") is None


def test_rejected_html_refresh_preserves_original_source(tmp_path):
    store = CorpusStore(tmp_path)
    capture = tmp_path / "capture.html"
    original = b"<html><article><p>Observations from the first experiment.</p></article></html>"
    capture.write_bytes(original)
    options = {"doi": "10.1234/example", "source_url": "https://example.org/paper"}
    record = ingest_html(store, capture, **options)
    capture.write_text(
        "<html><body><h1>Cookies must be enabled</h1><p>Enable cookies for "
        "example.org and reload this page to continue.</p></body></html>"
    )
    with pytest.raises(ContentValidityError):
        ingest_html(store, capture, **options)
    assert (store.paper_path(record["paper_id"]) / "source.html").read_bytes() == original


def test_mineru_corrupt_content_list_is_recorded(monkeypatch, tmp_path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    def fake_run(cmd, **kw):
        out = Path(cmd[cmd.index("--output") + 1]) / "paper" / "pipeline"
        out.mkdir(parents=True)
        (out / "paper.md").write_text("# Paper\n\nbody")
        (out / "paper_content_list.json").write_text("[{broken")

    monkeypatch.setattr(pdf_mineru, "_find_mineru_bin", lambda: "mineru")
    monkeypatch.setattr(pdf_mineru, "_mineru_version", lambda b: "1.0")
    monkeypatch.setattr(pdf_mineru.subprocess, "run", fake_run)
    res = pdf_mineru.extract(pdf)
    assert res.parsed_markdown.startswith("# Paper")
    assert "corrupt JSON" in res.extras["content_list_error"]
    assert "content_list_block_count" not in res.extras
