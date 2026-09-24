"""RCS scoring must report failed scores instead of scoring them 0.

Regression for use_rcs returning "No relevant evidence found" on answerable
questions (2026-08-24, 2026-09-16): an empty Gemini reply, e.g. when thinking
used up the output cap, was parsed as "{}" and counted as relevance 0.
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from research_mcp import extraction, rcs

PAPER = {"paper_id": "p1", "title": "A paper", "full_text": "Relevant finding. " * 400}


class FakeClient:
    """Stands in for genai.Client; replies with the given text to every call."""

    def __init__(self, reply: str | None):
        self.configs = []

        async def generate_content(model, contents, config):
            self.configs.append(config)
            return SimpleNamespace(text=reply)

        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))


@pytest.fixture
def fake_client(monkeypatch):
    def install(reply):
        client = FakeClient(reply)
        monkeypatch.setattr(rcs.genai, "Client", lambda: client)
        return client
    return install


@pytest.mark.anyio
async def test_empty_scores_are_counted_as_failures(fake_client):
    client = fake_client(None)
    prepared = await rcs.prepare_evidence_async("question", [PAPER])
    n_chunks = len(rcs.chunk_text(PAPER["full_text"]))
    assert n_chunks > 1
    assert prepared == {"evidence": [], "chunks_scored": 0, "chunks_failed": n_chunks}
    # The cap that thinking exhausted must stay well above the old 256 tokens.
    config = client.configs[0]
    assert config.max_output_tokens > 256
    assert config.thinking_config.thinking_level is not None


@pytest.mark.anyio
async def test_parsed_scores_pass_the_threshold(fake_client):
    fake_client(json.dumps({"summary": "It answers.", "relevance": 8}))
    prepared = await rcs.prepare_evidence_async("question", [PAPER])
    assert prepared["chunks_failed"] == 0
    assert prepared["chunks_scored"] == len(prepared["evidence"]) > 0
    assert prepared["evidence"][0]["relevance"] == 8.0


@pytest.mark.anyio
async def test_empty_extraction_is_an_error_row():
    client = FakeClient(None)
    row = await extraction._extract_one(
        client, PAPER, [{"name": "sample_size", "prompt": "N"}], asyncio.Semaphore(1),
    )
    assert row["error"] == "empty or unparsable extraction output"
