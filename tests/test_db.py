import pytest
from pathlib import Path
from research_mcp.db import PaperDB


@pytest.fixture
def db(tmp_path):
    return PaperDB(tmp_path / "test.db")


def test_init_creates_tables(db):
    tables = db.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    table_names = {t[0] for t in tables}
    assert "papers" in table_names
    assert "cache" in table_names


def test_upsert_and_get(db):
    db.upsert_paper({
        "paper_id": "abc123",
        "title": "Test Paper",
        "abstract": "This is a test.",
        "authors": ["Alice", "Bob"],
        "year": 2024,
        "citation_count": 42,
    })
    paper = db.get_paper("abc123")
    assert paper is not None
    assert paper["title"] == "Test Paper"
    assert paper["authors"] == ["Alice", "Bob"]
    assert paper["citation_count"] == 42


def test_upsert_updates_existing(db):
    db.upsert_paper({"paper_id": "abc", "title": "V1", "abstract": "Old"})
    db.upsert_paper({"paper_id": "abc", "title": "V2", "abstract": "New"})
    paper = db.get_paper("abc")
    assert paper["title"] == "V2"
    assert paper["abstract"] == "New"


def test_list_papers(db):
    for i in range(3):
        db.upsert_paper({
            "paper_id": f"paper_{i}",
            "title": f"Paper {i}",
            "abstract": f"Abstract {i}",
        })
    papers = db.list_papers()
    assert len(papers) == 3


def test_export_for_selve(db):
    db.upsert_paper({
        "paper_id": "abc123",
        "doi": "10.1234/test",
        "title": "Test Paper",
        "abstract": "This is a test abstract.",
        "authors": ["Alice"],
        "year": 2024,
        "venue": "Nature",
    })
    entries = db.export_for_selve()
    assert len(entries) == 1
    e = entries[0]
    assert e["id"] == "s2_abc123"
    assert e["source"] == "papers"
    assert e["title"] == "Test Paper"
    assert "This is a test abstract" in e["text"]
    assert "Alice" in e["text"]
    assert "Nature" in e["text"]
    assert e["date"] == "2024-01-01"


def test_cache_hit(db):
    db.set_cache("key1", {"data": "value"})
    assert db.get_cache("key1") == {"data": "value"}


def test_cache_miss(db):
    assert db.get_cache("nonexistent") is None


# --- Sources ---


def test_save_and_get_source(db):
    db.save_source(
        url="https://example.com/post",
        title="Example Post",
        domain="example.com",
        content="Hello world content",
        content_hash="abc123",
    )
    source = db.get_source("https://example.com/post")
    assert source is not None
    assert source["title"] == "Example Post"
    assert source["domain"] == "example.com"
    assert source["content"] == "Hello world content"
    assert source["content_hash"] == "abc123"


def test_save_source_updates_existing(db):
    db.save_source("https://example.com/x", "V1", "example.com", "old content")
    db.save_source("https://example.com/x", "V2", "example.com", "new content")
    source = db.get_source("https://example.com/x")
    assert source["title"] == "V2"
    assert source["content"] == "new content"


def test_list_sources(db):
    db.save_source("https://a.com/1", "A1", "a.com", "content a")
    db.save_source("https://b.com/1", "B1", "b.com", "content b")
    db.save_source("https://a.com/2", "A2", "a.com", "content a2")

    all_sources = db.list_sources()
    assert len(all_sources) == 3

    a_sources = db.list_sources(domain="a.com")
    assert len(a_sources) == 2
    assert all(s["domain"] == "a.com" for s in a_sources)


def test_search_sources(db):
    db.save_source("https://example.com/rust", "Rust Guide", "example.com", "Learn Rust programming")
    db.save_source("https://example.com/python", "Python Tips", "example.com", "Python best practices")

    results = db.search_sources("Rust")
    assert len(results) == 1
    assert results[0]["title"] == "Rust Guide"

    results = db.search_sources("programming")
    assert len(results) == 1

    results = db.search_sources("example")
    assert len(results) == 0  # search is on title+content, not domain/url


def test_migrations_rerun_on_existing_db(tmp_path):
    PaperDB(tmp_path / "re.db")
    PaperDB(tmp_path / "re.db")  # duplicate-column ALTERs are benign


def test_migration_failure_other_than_duplicate_column_raises(tmp_path, monkeypatch):
    import sqlite3

    from research_mcp import db as db_mod

    monkeypatch.setattr(
        db_mod, "MIGRATIONS", db_mod.MIGRATIONS + ["ALTER TABLE no_such_table ADD COLUMN x TEXT"]
    )
    with pytest.raises(sqlite3.OperationalError, match="no_such_table"):
        PaperDB(tmp_path / "bad.db")


def test_updates_on_unknown_paper_raise(db):
    from research_mcp.db import PaperNotInDBError

    with pytest.raises(PaperNotInDBError):
        db.update_paper_pdf("missing", "/x.pdf", "text")
    with pytest.raises(PaperNotInDBError):
        db.update_paper_quality("missing", "{}")
    db.upsert_paper({"paper_id": "p", "title": "T"})
    db.update_paper_pdf("p", "/x.pdf", "text")
    db.update_paper_quality("p", '{"a": 1}')
    assert db.get_paper("p")["full_text"] == "text"
