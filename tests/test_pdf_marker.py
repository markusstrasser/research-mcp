"""Local Marker extraction must fail loudly on incomplete chunk output."""

import json

import pytest

from research_mcp.corpus.extract import pdf_marker


def _chunk(root, name, stem, *, md=True, meta="{}"):
    inner = root / name / stem
    inner.mkdir(parents=True)
    if md:
        (inner / f"{stem}.md").write_text(f"text of {name}")
    if meta is not None:
        (inner / f"{stem}_meta.json").write_text(meta)
    return root / name


def test_stitch_joins_complete_chunks(tmp_path):
    meta = json.dumps({"pages": [{"page": 0}]})
    chunks = [_chunk(tmp_path, f"chunk_{i}", "paper", meta=meta) for i in range(2)]
    md, merged, _ = pdf_marker._stitch(chunks, "paper")
    assert md == "text of chunk_0\n\ntext of chunk_1"
    assert len(merged["pages"]) == 2


def test_stitch_raises_on_chunk_without_markdown(tmp_path):
    chunks = [
        _chunk(tmp_path, "chunk_0", "paper"),
        _chunk(tmp_path, "chunk_1", "paper", md=False),
    ]
    with pytest.raises(pdf_marker.MarkerOutputError, match="chunk_1"):
        pdf_marker._stitch(chunks, "paper")


def test_stitch_raises_on_corrupt_metadata(tmp_path):
    chunks = [_chunk(tmp_path, "chunk_0", "paper", meta="{not json")]
    with pytest.raises(pdf_marker.MarkerOutputError, match="corrupt JSON"):
        pdf_marker._stitch(chunks, "paper")


def test_page_count_raises_instead_of_guessing(tmp_path):
    bogus = tmp_path / "bogus.pdf"
    bogus.write_bytes(b"not a pdf /Type /Page /Type /Page ")
    with pytest.raises(pdf_marker.MarkerOutputError, match="cannot count pages"):
        pdf_marker._pdf_page_count(bogus)


def test_page_count_reads_real_pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page()
    path = tmp_path / "three.pdf"
    doc.save(str(path))
    assert pdf_marker._pdf_page_count(path) == 3
