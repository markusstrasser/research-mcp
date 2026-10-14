"""Active-parse selection must never serve an archived/unpinned parse as current."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from research_mcp.corpus import ingest, parse_health
from research_mcp.corpus.store import (
    CorpusStore,
    ParseIntegrityError,
    compute_parsed_sha,
)

BODY = "# Title\n\n" + "body " * 150


@pytest.fixture
def store(tmp_path: Path) -> CorpusStore:
    root = tmp_path / "corpus"
    root.mkdir()
    return CorpusStore(root)


def _pdf(tmp_path: Path, name: str, extra: bytes = b"") -> Path:
    path = tmp_path / name
    path.write_bytes(b"%PDF-1.4\n1 0 obj<< /Type /Catalog >>endobj\n%%EOF\n" + extra)
    return path


def _add_parse(store: CorpusStore, pid: str, name: str, *, pin: bool, md: bool = True) -> Path:
    d = store.paper_path(pid) / f"parsed.{name}"
    d.mkdir()
    if md:
        (d / "page.md").write_text(BODY)
    (d / "parser.json").write_text('{"parser_id": "%s"}' % name)
    sha = compute_parsed_sha(d)
    (d / "parsed.sha256").write_text(sha + "\n")
    if pin:
        store.update_metadata(pid, parsed_sha256=sha, parser={"parser_id": name})
    return d


def _ingested(store: CorpusStore, tmp_path: Path) -> str:
    meta = ingest.ingest_pdf(store, _pdf(tmp_path, "a.pdf"), doi="10.1/x", skip_parse=True)
    return meta["paper_id"]


def test_pinned_parse_wins_over_lexicographic_last(store, tmp_path):
    pid = _ingested(store, tmp_path)
    pinned = _add_parse(store, pid, "a@1", pin=True)
    _add_parse(store, pid, "z@9", pin=False)
    assert store.get(pid).parsed_dir_active() == pinned


def test_unpinned_parse_is_not_served_and_is_flagged(store, tmp_path):
    pid = _ingested(store, tmp_path)
    _add_parse(store, pid, "legacy@1", pin=False)
    rec = store.get(pid)
    assert rec.parsed_dir_active() is None
    assert rec.parsed_markdown_path() is None
    state = parse_health.parse_state(rec)
    assert state["parsed"] is False
    assert state["flags"] == ["unpinned_parse"]


def test_revision_does_not_serve_archived_parse(store, tmp_path):
    pid = _ingested(store, tmp_path)
    _add_parse(store, pid, "p@1", pin=True)
    res = store.register_revision(pid, _pdf(tmp_path, "b.pdf", b"v2"))
    rec = store.get(pid)
    assert res.archived_parsed is not None and res.archived_parsed.exists()
    # Archived dir still matches parsed.* but is not the current parse.
    assert res.archived_parsed in rec.parsed_dirs()
    assert rec.parsed_markdown_path() is None
    assert not ingest._has_active_parse(rec)


def test_pin_without_matching_dir_raises_and_is_flagged(store, tmp_path):
    pid = _ingested(store, tmp_path)
    d = _add_parse(store, pid, "p@1", pin=True)
    shutil.rmtree(d)
    _add_parse(store, pid, "other@2", pin=False)
    rec = store.get(pid)
    with pytest.raises(ParseIntegrityError):
        rec.parsed_dir_active()
    assert parse_health.parse_state(rec)["flags"] == ["parse_integrity"]
    assert not ingest._has_active_parse(rec)


def test_revision_aborts_before_mutation_on_damaged_pin(store, tmp_path):
    pid = _ingested(store, tmp_path)
    d = _add_parse(store, pid, "p@1", pin=True)
    shutil.rmtree(d)
    rec = store.get(pid)
    before = rec.pdf_path.read_bytes()
    with pytest.raises(ParseIntegrityError):
        store.register_revision(pid, _pdf(tmp_path, "b.pdf", b"v2"))
    assert rec.pdf_path.read_bytes() == before


def test_pinned_parse_without_page_md_raises(store, tmp_path):
    pid = _ingested(store, tmp_path)
    _add_parse(store, pid, "p@1", pin=True, md=False)
    rec = store.get(pid)
    with pytest.raises(ParseIntegrityError, match="page.md"):
        rec.parsed_markdown_path()
    assert parse_health.parse_state(rec)["flags"] == ["parse_integrity"]


def test_iter_papers_raises_when_root_vanishes(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    store = CorpusStore(root)
    root.rmdir()
    with pytest.raises(FileNotFoundError):
        list(store.iter_papers())
