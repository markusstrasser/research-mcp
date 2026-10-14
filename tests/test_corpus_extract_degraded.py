"""Extractors must distinguish failed/corrupt output from clean results."""

from __future__ import annotations

from pathlib import Path

import pytest

from research_mcp.corpus.extract import html_trafilatura, pdf_mineru
from research_mcp.corpus.parse_health import ContentValidityError


def test_trafilatura_none_raises(monkeypatch):
    import trafilatura

    monkeypatch.setattr(trafilatura, "extract", lambda *a, **k: None)
    with pytest.raises(ContentValidityError, match="no extractable content"):
        html_trafilatura.extract_from_bytes(b"<html></html>", url="https://x.org")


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
