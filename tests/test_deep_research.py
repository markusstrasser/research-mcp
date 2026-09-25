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
    monkeypatch.setattr(deep_research.genai, "Client", lambda: client)
    monkeypatch.setattr(deep_research, "POLL_INTERVAL", 0)

    result = await deep_research.run_deep_research("q", timeout=0, use_max=True)

    assert result["status"] == "running"
    assert result["interaction_id"] == "int-1"
    assert not interactions.cancelled
    assert interactions.created["agent"] == deep_research.AGENT_MAX
