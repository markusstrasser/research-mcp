"""Compatibility tests for the rehomed ``corpus`` command contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from research_mcp.corpus import batch, cli, ingest
from research_mcp.corpus.store import CorpusStore


@pytest.fixture
def corpus_root(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    root.mkdir()
    return root


@pytest.fixture
def store(corpus_root: Path) -> CorpusStore:
    return CorpusStore(corpus_root)


@pytest.fixture
def tiny_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.pdf"
    path.write_bytes(
        b"%PDF-1.4\n1 0 obj<< /Type /Catalog >>endobj\n"
        b"trailer<< /Root 1 0 R >>\n%%EOF\n"
    )
    return path


def test_help_preserves_active_commands(corpus_root: Path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--corpus-root", str(corpus_root), "--help"])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    for command in ("lookup", "show", "ingest", "ingest-batch", "stats", "status"):
        assert command in output


def test_stats_and_status_empty(corpus_root: Path, capsys) -> None:
    assert cli.main(["--corpus-root", str(corpus_root), "stats"]) == 0
    assert "papers=0" in capsys.readouterr().out
    assert cli.main(["--corpus-root", str(corpus_root), "status"]) == 0
    assert "papers=0" in capsys.readouterr().out


def test_ingest_lookup_and_show_contract(
    corpus_root: Path, tiny_pdf: Path, capsys
) -> None:
    assert cli.main(
        [
            "--corpus-root",
            str(corpus_root),
            "ingest",
            "--pdf",
            str(tiny_pdf),
            "--doi",
            "10.1234/test",
            "--pmid",
            "12345678",
            "--title",
            "CLI Test",
            "--skip-parse",
        ]
    ) == 0
    capsys.readouterr()

    assert cli.main(
        [
            "--corpus-root",
            str(corpus_root),
            "lookup",
            "--pmid",
            "12345678",
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["present"] is True
    assert payload["source_id"] == "doi_10_1234_test"
    assert payload["parsed"] is False

    assert cli.main(
        ["--corpus-root", str(corpus_root), "show", "doi:10.1234/test", "--depth", "full"]
    ) == 0
    output = capsys.readouterr().out
    assert "paper_id:        doi_10_1234_test" in output
    assert "title:           CLI Test" in output


def test_lookup_missing_returns_candidate(corpus_root: Path, capsys) -> None:
    assert cli.main(
        [
            "--corpus-root",
            str(corpus_root),
            "lookup",
            "--doi",
            "10.1234/missing",
            "--json",
        ]
    ) == 1
    assert json.loads(capsys.readouterr().out) == {
        "present": False,
        "source_id": "doi_10_1234_missing",
    }


def test_ingest_batch_command_contract(
    corpus_root: Path,
    tiny_pdf: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
) -> None:
    seen: dict = {}

    def fake_batch(store, inputs, **kwargs):
        seen.update({"store": store, "inputs": inputs, **kwargs})
        return {
            "ok": True,
            "processed": [],
            "skipped_already_done": [],
            "errors": [],
            "counts": {"input": 1, "skipped": 0, "processed": 1, "errors": 0},
        }

    monkeypatch.setattr(batch, "batch_ingest", fake_batch)
    assert cli.main(
        [
            "--corpus-root",
            str(corpus_root),
            "ingest-batch",
            "--dir",
            str(tiny_pdf.parent),
            "--parser",
            "marker-modal",
            "--max-parallel",
            "7",
            "--json",
        ]
    ) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert seen["inputs"] == [tiny_pdf]
    assert seen["parser"] == "marker-modal"
    assert seen["max_parallel"] == 7


def test_ingest_revision_parser_contract(corpus_root: Path) -> None:
    args = cli.build_parser().parse_args(
        [
            "--corpus-root",
            str(corpus_root),
            "ingest",
            "--revise",
            "--pdf",
            "/tmp/new.pdf",
            "--paper-id",
            "doi_10_1234_test",
        ]
    )
    assert args.revise is True
    assert args.paper_id == "doi_10_1234_test"
