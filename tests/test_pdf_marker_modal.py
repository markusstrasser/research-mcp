from types import SimpleNamespace

import pytest

from research_mcp.corpus.extract import pdf_marker_modal


def test_single_and_batch_pin_the_remote_default(monkeypatch, tmp_path):
    calls = []

    def remote(pdf_bytes, config):
        calls.append((pdf_bytes, config))
        return {"ok": False, "stage": "fixture"}

    def starmap(args, **_options):
        calls.extend(args)
        return [{"input_index": 0}]

    fn = SimpleNamespace(remote=remote, starmap=starmap)
    monkeypatch.setattr(pdf_marker_modal, "_lookup_fn", lambda: fn)
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"fixture")

    with pytest.raises(RuntimeError, match="failed at fixture"):
        pdf_marker_modal.extract(pdf_path)
    assert list(pdf_marker_modal.extract_batch_remote([b"fixture"])) == [(0, {"input_index": 0})]
    expected = {
        "llm_service": "marker.services.openai.OpenAIService",
        "openai_base_url": "https://openrouter.ai/api/v1",
        "openai_model": "openai/gpt-6.2-sol",
    }
    assert calls == [(b"fixture", expected), (b"fixture", {**expected, "_batch_index": 0})]


@pytest.mark.parametrize("config", [
    {
        "llm_service": "marker.services.openai.OpenAIService",
        "openai_base_url": "https://openrouter.ai/api/v1",
        "openai_model": "openai/gpt-6.2-astra",
    },
    {"llm_service": "marker.services.gemini.GoogleGeminiService"},
    {"openai_base_url": "https://api.openai.com/v1"},
    {"use_llm": False},
])
def test_remote_config_preserves_explicit_parser_choices(config):
    assert pdf_marker_modal._remote_config(config) == config
