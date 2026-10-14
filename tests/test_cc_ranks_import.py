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
