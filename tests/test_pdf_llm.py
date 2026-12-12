"""pdf_llm: GPT vision fallback via llmx — chunking, plan-limit fallback, fail-loud."""

from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from research_mcp.corpus.extract import pdf_llm


def _pdf(tmp_path: Path, pages: int) -> Path:
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"page {i + 1}")
    path = tmp_path / "doc.pdf"
    doc.save(path)
    return path


def _fake_llmx(monkeypatch, behavior):
    """behavior(model, images) -> (rc, text). Records calls."""
    calls = []
    monkeypatch.setattr(pdf_llm.shutil, "which", lambda name: "/bin/llmx")

    def run(cmd, capture_output, text, timeout):
        images = [a for a in cmd if a.endswith(".png")]
        model = cmd[cmd.index("-m") + 1]
        out = Path(cmd[cmd.index("-o") + 1])
        calls.append((model, len(images)))
        rc, body = behavior(model, images)
        if rc == 0:
            out.write_text(body)
        return SimpleNamespace(returncode=rc, stderr="limit reached" if rc else "")

    monkeypatch.setattr(pdf_llm.subprocess, "run", run)
    return calls


def test_chunks_pages_and_joins_in_order(tmp_path, monkeypatch):
    calls = _fake_llmx(monkeypatch, lambda m, imgs: (0, " ".join(Path(i).stem for i in imgs)))
    result = pdf_llm.extract(_pdf(tmp_path, 9))
    assert sorted(n for _, n in calls) == [1, 4, 4]
    assert result.parsed_markdown.split() == [f"page-{i:04d}" for i in range(1, 10)]
    assert result.page_count == 9 and result.extras == {"models_used": ["gpt-6.2-sol"]}
    assert result.parser_id.startswith("gpt-6.2-sol-vision+cfg-")


def test_plan_limit_falls_back_to_sol(tmp_path, monkeypatch):
    calls = _fake_llmx(monkeypatch, lambda m, imgs: (6, "") if m == "gpt-6.2-sol" else (0, "text"))
    result = pdf_llm.extract(_pdf(tmp_path, 2))
    assert [m for m, _ in calls] == ["gpt-6.2-sol", "gpt-6.3-astra"]
    assert result.extras == {"models_used": ["gpt-6.3-astra"]}


def test_failed_chunk_fails_extraction(tmp_path, monkeypatch):
    _fake_llmx(monkeypatch, lambda m, imgs: (1, "") if "page-0005" in imgs[0] else (0, "ok"))
    with pytest.raises(pdf_llm.LLMExtractionError, match="pages 0005-0008"):
        pdf_llm.extract(_pdf(tmp_path, 8))


def test_empty_transcription_fails(tmp_path, monkeypatch):
    _fake_llmx(monkeypatch, lambda m, imgs: (0, "   "))
    with pytest.raises(pdf_llm.LLMExtractionError, match="empty text"):
        pdf_llm.extract(_pdf(tmp_path, 1))


def test_missing_llmx_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_llm.shutil, "which", lambda name: None)
    with pytest.raises(pdf_llm.LLMExtractionError, match="llmx"):
        pdf_llm.extract(_pdf(tmp_path, 1))
