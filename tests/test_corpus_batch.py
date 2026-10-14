"""Batch ingest must account for every requested input."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_mcp.corpus import batch
from research_mcp.corpus.store import CorpusStore


def _pdf(path: Path, extra: bytes = b"") -> Path:
    path.write_bytes(b"%PDF-1.4\n%%EOF\n" + extra)
    return path


def test_list_reports_missing_and_non_pdf_inputs(tmp_path):
    good = _pdf(tmp_path / "a.pdf")
    txt = tmp_path / "notes.txt"
    txt.write_text("x")
    listing = tmp_path / "list.txt"
    listing.write_text(f"{good}\n{tmp_path / 'gone.pdf'}\n{txt}\n# comment\n")
    inputs, rejected = batch._enumerate_inputs(list_file=listing)
    assert inputs == [good.resolve()]
    assert {r["error"] for r in rejected} == {"input not found", "input is not a .pdf"}


def test_cli_fails_when_listed_input_missing(tmp_path, monkeypatch, capsys):
    root = tmp_path / "corpus"
    root.mkdir()
    good = _pdf(tmp_path / "a.pdf")
    listing = tmp_path / "list.txt"
    listing.write_text(f"{good}\n{tmp_path / 'gone.pdf'}\n")

    def fake_batch(store, inputs, **kw):
        return {"ok": True, "processed": [{"pdf": str(inputs[0])}],
                "skipped_already_done": [], "errors": [],
                "counts": {"input": 1, "skipped": 0, "processed": 1, "errors": 0}}

    monkeypatch.setattr(batch, "batch_ingest", fake_batch)
    args = argparse.Namespace(
        dir=None, list_file=str(listing), glob="*.pdf", gemini_model=None,
        corpus_store=CorpusStore(root), parser="pymupdf4llm", source_type="paper",
        max_parallel=1, json=True,
    )
    rc = batch._cmd_batch(args)
    report = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert report["ok"] is False
    assert report["counts"]["input"] == 2
    assert report["counts"]["errors"] == 1


def test_modal_batch_names_inputs_without_results(tmp_path, monkeypatch):
    root = tmp_path / "corpus"
    root.mkdir()
    store = CorpusStore(root)
    pdfs = [_pdf(tmp_path / f"{i}.pdf", str(i).encode()) for i in range(3)]

    def fake_remote(pdf_bytes_iter, **kw):
        list(pdf_bytes_iter)
        # One remote call raised (no index), one returned a failure, one is lost.
        yield -1, RuntimeError("container died")
        yield 1, {"ok": False, "stage": "parse", "error": "boom"}

    from research_mcp.corpus.extract import pdf_marker_modal
    monkeypatch.setattr(pdf_marker_modal, "extract_batch_remote", fake_remote)
    report = batch.batch_ingest(store, pdfs, parser="marker-modal")

    assert report["ok"] is False
    named = {e["pdf"] for e in report["errors"]}
    # The unindexed exception is NOT pinned on the last candidate...
    assert None in named
    # ...and every input without a result is named explicitly.
    assert {str(pdfs[0]), str(pdfs[1]), str(pdfs[2])} <= named
    assert report["processed"] == []
