"""pdf_lightweight turns pymupdf4llm OCR off by default and hashes the config it used."""
import sys
import types

from research_mcp.corpus.extract import pdf_lightweight
from research_mcp.corpus.extract._common import config_md5


def _fake_pymupdf4llm(monkeypatch):
    calls = []

    def to_markdown(path, **kwargs):
        calls.append(kwargs)
        return "# md"

    fake = types.SimpleNamespace(__version__="9.9", to_markdown=to_markdown)
    monkeypatch.setitem(sys.modules, "pymupdf4llm", fake)
    return calls


def test_ocr_off_by_default(monkeypatch, tmp_path):
    calls = _fake_pymupdf4llm(monkeypatch)
    result = pdf_lightweight.extract(tmp_path / "a.pdf")
    assert calls == [{"use_ocr": False}]
    assert result.parser_config_md5 == config_md5({"use_ocr": False})
    assert result.parser_id.endswith(config_md5({"use_ocr": False})[:8])


def test_caller_config_overrides_default(monkeypatch, tmp_path):
    calls = _fake_pymupdf4llm(monkeypatch)
    pdf_lightweight.extract(tmp_path / "a.pdf", parser_config={"use_ocr": True, "pages": [0]})
    assert calls == [{"use_ocr": True, "pages": [0]}]
