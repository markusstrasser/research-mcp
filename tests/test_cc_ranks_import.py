"""A broken duckdb install must not be reported as a missing rank cache."""

import sys

import pytest

from research_mcp import cc_ranks


def test_missing_duckdb_raises_instead_of_none(tmp_path, monkeypatch):
    parquet = tmp_path / "latest.parquet"
    parquet.write_bytes(b"")
    monkeypatch.setattr(cc_ranks, "PARQUET_PATH", parquet)
    monkeypatch.setitem(sys.modules, "duckdb", None)
    cc_ranks.lookup_domain.cache_clear()
    with pytest.raises(ImportError):
        cc_ranks.lookup_domain("example.org")
    cc_ranks.lookup_domain.cache_clear()


@pytest.mark.anyio
async def test_missing_cache_hint_points_to_research_mcp_script(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from fastmcp import Client
    from research_mcp import server

    monkeypatch.setattr(cc_ranks, "PARQUET_PATH", tmp_path / "absent.parquet")
    cc_ranks.lookup_domain.cache_clear()
    try:
        mcp = server.create_mcp(data_dir=tmp_path / "data", selve_root=tmp_path / "selve")
        async with Client(mcp) as client:
            res = await client.call_tool("grade_domain", {"domain_or_url": "example.org"})
        result = json.loads(res.content[0].text)
    finally:
        cc_ranks.lookup_domain.cache_clear()
    assert result["error"] == "cc_ranks_cache_missing"
    assert "research-mcp/scripts/cc-domain-ranks.sh" in result["hint"]
    assert "agent-infra" not in result["hint"]
    assert (Path(__file__).resolve().parents[1] / "scripts" / "cc-domain-ranks.sh").is_file()
