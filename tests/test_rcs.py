"""RCS scoring must report failed scores instead of scoring them 0.

Regression for use_rcs returning "No relevant evidence found" on answerable
questions (2026-08-24, 2026-09-16): an empty model reply was parsed as "{}" and
counted as relevance 0. Since 2026-09-25 scoring batches chunks through Claude
(llmx subscription); a chunk the batch reply omits is a failure too.
"""

import asyncio
import json
import re
import subprocess

import pytest

from research_mcp import extraction, llm, rcs

PAPER = {"paper_id": "p1", "title": "A paper", "full_text": "Relevant finding. " * 2000}


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace the llmx call; `reply(prompt)` returns the text or raises."""
    def install(reply):
        calls = []

        def complete(prompt, **kwargs):
            calls.append((prompt, kwargs))
            return reply(prompt)

        monkeypatch.setattr(llm, "complete", complete)
        return calls
    return install


def _indices(prompt):
    return [int(i) for i in re.findall(r"<excerpt i=(\d+)>", prompt)]


@pytest.mark.anyio
async def test_unparsable_scores_are_counted_as_failures(fake_llm):
    fake_llm(lambda prompt: "no json here")
    prepared = await rcs.prepare_evidence_async("question", [PAPER])
    n_chunks = len(rcs.chunk_text(PAPER["full_text"]))
    assert n_chunks > rcs.CHUNKS_PER_CALL
    assert prepared == {"evidence": [], "chunks_scored": 0, "chunks_failed": n_chunks}


@pytest.mark.anyio
async def test_batch_scores_parse_and_missing_indices_fail(fake_llm):
    def reply(prompt):
        idx = _indices(prompt)
        # Drop the last excerpt of every batch; fence the JSON as models sometimes do.
        items = [{"i": i, "summary": f"s{i}", "relevance": 8} for i in idx[:-1]]
        return "```json\n" + json.dumps(items) + "\n```"

    calls = fake_llm(reply)
    prepared = await rcs.prepare_evidence_async("question", [PAPER])
    n_chunks = len(rcs.chunk_text(PAPER["full_text"]))
    assert len(calls) == -(-n_chunks // rcs.CHUNKS_PER_CALL)
    assert prepared["chunks_failed"] == len(calls)
    assert prepared["chunks_scored"] == n_chunks - len(calls) == len(prepared["evidence"])
    assert prepared["evidence"][0]["relevance"] == 8.0
    assert calls[0][1]["effort"] == llm.EFFORT_CLASSIFY


@pytest.mark.anyio
async def test_empty_extraction_is_an_error_row(fake_llm):
    fake_llm(lambda prompt: "sorry")
    row = await extraction._extract_one(
        PAPER, [{"name": "sample_size", "prompt": "N"}], asyncio.Semaphore(1),
    )
    assert row["error"] == "empty or unparsable extraction output"


@pytest.mark.anyio
async def test_failed_extraction_call_keeps_the_row(fake_llm):
    def reply(prompt):
        raise llm.LLMError("llmx exited 6: plan limit", 6)

    fake_llm(reply)
    rows = await extraction.extract_table_async([PAPER], [{"name": "n", "prompt": "N"}])
    assert rows == [{"paper_id": "p1", "title": "A paper", "error": "llmx exited 6: plan limit"}]


def test_complete_strips_timestamp_and_fails_loud(monkeypatch, tmp_path):
    """complete() shells llmx; a fake llmx writes the -o file like the real one."""
    fake = tmp_path / "llmx"
    fake.write_text(
        "#!/bin/sh\n"
        'while [ $# -gt 0 ]; do [ "$1" = "-o" ] && out="$2"; shift; done\n'
        'printf "[09:34] {\\"a\\": 1}\\n" > "$out"\n'
    )
    fake.chmod(0o755)
    monkeypatch.setattr(llm, "_llmx", lambda: str(fake))
    assert llm.parse_json(llm.complete("q")) == {"a": 1}

    fake.write_text("#!/bin/sh\necho 'plan limit' >&2\nexit 6\n")
    with pytest.raises(llm.LLMError) as e:
        llm.complete("q")
    assert e.value.exit_code == 6 and not e.value.retryable


def test_complete_kills_a_hung_llmx(monkeypatch, tmp_path):
    fake = tmp_path / "llmx"
    fake.write_text("#!/bin/sh\nsleep 30 &\nwait\n")
    fake.chmod(0o755)
    monkeypatch.setattr(llm, "_llmx", lambda: str(fake))
    real_popen = subprocess.Popen

    class ShortWait(real_popen):
        def communicate(self, input=None, timeout=None):
            return super().communicate(input, timeout=None if timeout is None else 1)

    monkeypatch.setattr(llm.subprocess, "Popen", ShortWait)
    with pytest.raises(llm.LLMError, match="timed out"):
        llm.complete("q", timeout=1)


@pytest.mark.anyio
async def test_missing_or_empty_summary_is_a_failure(fake_llm):
    """Synthesis reads only the summary: a score without one is not a scored chunk."""
    def reply(prompt):
        idx = _indices(prompt)
        items = [{"i": idx[0], "relevance": 9},            # summary missing
                 {"i": idx[1], "summary": "  ", "relevance": 9}]  # summary blank
        items += [{"i": i, "summary": f"s{i}", "relevance": 9} for i in idx[2:]]
        return json.dumps(items)

    calls = fake_llm(reply)
    prepared = await rcs.prepare_evidence_async("question", [PAPER])
    n_chunks = len(rcs.chunk_text(PAPER["full_text"]))
    assert prepared["chunks_failed"] == 2 * len(calls)
    assert prepared["chunks_scored"] == n_chunks - 2 * len(calls)
    assert all(e["summary"].strip() for e in prepared["evidence"])
