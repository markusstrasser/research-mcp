"""pdf_llm must not pin temperature and must fold its generation config into parser_id."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from research_mcp.corpus.extract import pdf_llm


def _response(text="# Title\n\nBody", finish="STOP", block=None, candidates=True):
    return SimpleNamespace(
        text=text,
        prompt_feedback=SimpleNamespace(block_reason=block) if block else None,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=finish))]
        if candidates else [],
    )


def _install_fake_genai(monkeypatch, configs, response=None):
    class Client:
        def __init__(self, api_key):
            self.files = SimpleNamespace(upload=lambda file, config: "upload")
            self.models = SimpleNamespace(generate_content=self.generate)

        def generate(self, model, contents, config):
            configs.append(config)
            return response if response is not None else _response()

    types = SimpleNamespace(
        GenerateContentConfig=lambda **kw: kw,
        ThinkingConfig=lambda **kw: kw,
    )
    genai = ModuleType("google.genai")
    genai.Client, genai.types = Client, types
    google = ModuleType("google")
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", types)
    monkeypatch.setenv("GEMINI_API_KEY", "test")


def test_generation_config_is_in_parser_id(monkeypatch, tmp_path):
    configs = []
    _install_fake_genai(monkeypatch, configs)
    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    low = pdf_llm.extract(pdf)
    high = pdf_llm.extract(pdf, parser_config={"thinking_level": "high"})

    assert "temperature" not in configs[0]
    assert configs[0]["thinking_config"] == {"thinking_level": "low"}
    assert low.parser_id != high.parser_id


@pytest.mark.parametrize(
    "response, needle",
    [
        (_response(text="# Title\n\nhalf a pap", finish="MAX_TOKENS"), "MAX_TOKENS"),
        (_response(text=None, finish="SAFETY"), "SAFETY"),
        (_response(text=None, block=SimpleNamespace(name="PROHIBITED_CONTENT"),
                   candidates=False), "PROHIBITED_CONTENT"),
        (_response(text=None, candidates=False), "no candidates"),
        (_response(text="  "), "empty text"),
    ],
)
def test_incomplete_generation_raises(monkeypatch, tmp_path, response, needle):
    """A truncated, blocked or empty generation must never be stored as a full extraction."""
    _install_fake_genai(monkeypatch, [], response)
    pdf = tmp_path / "p.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    with pytest.raises(pdf_llm.LLMExtractionError, match=needle):
        pdf_llm.extract(pdf)
