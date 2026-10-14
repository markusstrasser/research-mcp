"""A deep_research timeout must leave the paid job running and return its id."""

from types import SimpleNamespace

import pytest

from research_mcp import deep_research


class FakeInteractions:
    def __init__(self):
        self.created = None
        self.cancelled = False

    async def create(self, **kwargs):
        self.created = kwargs
        return SimpleNamespace(id="int-1", status="in_progress")

    async def get(self, interaction_id):
        return SimpleNamespace(id=interaction_id, status="in_progress")

    async def cancel(self, interaction_id):
        self.cancelled = True


@pytest.mark.anyio
async def test_timeout_returns_running_without_cancel(monkeypatch):
    interactions = FakeInteractions()
    client = SimpleNamespace(aio=SimpleNamespace(interactions=interactions))
    monkeypatch.setattr(deep_research.gemini, "client", lambda: client)
    monkeypatch.setattr(deep_research, "POLL_INTERVAL", 0)

    result = await deep_research.run_deep_research("q", timeout=0, use_max=True)

    assert result["status"] == "running"
    assert result["interaction_id"] == "int-1"
    assert not interactions.cancelled
    assert interactions.created["agent"] == deep_research.AGENT_MAX


def _completed_client(monkeypatch, steps):
    class Done(FakeInteractions):
        async def create(self, **kwargs):
            return SimpleNamespace(id="int-2", status="completed", steps=steps, usage=None)

        async def get(self, interaction_id):
            return SimpleNamespace(id=interaction_id, status="completed", steps=steps, usage=None)

    client = SimpleNamespace(aio=SimpleNamespace(interactions=Done()))
    monkeypatch.setattr(deep_research.gemini, "client", lambda: client)


@pytest.mark.anyio
@pytest.mark.parametrize("steps", [
    None,
    [SimpleNamespace(type="google_search_call")],
    # Shape drift: text under an unexpected content type.
    [SimpleNamespace(type="model_output", content=[SimpleNamespace(type="markdown", text="r")])],
    [SimpleNamespace(type="model_output", content=None,
                     error=SimpleNamespace(message="quota"))],
])
async def test_completed_without_report_text_is_not_completed(monkeypatch, steps):
    """An unmatched response shape must not read as finished research with no findings."""
    _completed_client(monkeypatch, steps)

    for result in (await deep_research.run_deep_research("q", timeout=5),
                   await deep_research.get_deep_research("int-2")):
        assert result["status"] == "empty_report"
        assert result["interaction_status"] == "completed"
        assert "tool failure" in result["error"]
        assert "report" not in result


@pytest.mark.anyio
async def test_completed_report_extracts_text_citations_and_thinking(monkeypatch):
    text = SimpleNamespace(type="text", text="Finding.", annotations=[
        SimpleNamespace(url="https://a.example", start_index=0, end_index=8),
        SimpleNamespace(url="https://a.example", start_index=0, end_index=8),
    ])
    steps = [
        SimpleNamespace(type="thought", summary=[SimpleNamespace(type="text", text="plan")]),
        SimpleNamespace(type="model_output", content=[text],
                        error=SimpleNamespace(message="truncated")),
    ]
    _completed_client(monkeypatch, steps)

    result = await deep_research.run_deep_research("q", timeout=5)

    assert result["status"] == "completed"
    assert result["report"] == "Finding."
    assert result["citation_count"] == 1
    assert result["thinking_summary"] == "plan"
    assert result["step_errors"] == ["truncated"]
