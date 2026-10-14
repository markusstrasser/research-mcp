"""arXiv fetch path: download_paper must go straight to the real arxiv.org/pdf URL.

Regression guard for the recurring gotcha where fetch_paper failed on EVERY arXiv ID —
Sci-Hub doesn't carry arXiv and doi.org redirects to the abs PAGE (HTML, not a PDF), so the
generic chain always failed and researchers fell back to ar5iv HTML by hand.
"""
import research_mcp.papers as papers


def test_arxiv_pdf_url():
    assert papers._arxiv_pdf_url("10.48550/arXiv.2406.02373") == "https://arxiv.org/pdf/2406.02373"
    assert papers._arxiv_pdf_url("10.48550/arxiv.2510.04051") == "https://arxiv.org/pdf/2510.04051"
    # non-arXiv DOIs are untouched (no regression)
    assert papers._arxiv_pdf_url("10.1101/2026.04.10.26350624") is None
    assert papers._arxiv_pdf_url("10.1234/foo.bar") is None
    assert papers._arxiv_pdf_url(None) is None


def test_download_paper_tries_arxiv_pdf_first(monkeypatch):
    calls = []

    def fake_dl(url, dest, attempts):
        calls.append(url)
        return dest if "arxiv.org/pdf" in url else None

    monkeypatch.setattr(papers, "_download_url", fake_dl)
    monkeypatch.setattr(papers, "_try_scihub", lambda *a, **k: None)  # Sci-Hub never has arXiv
    monkeypatch.setattr(papers, "_ingest", lambda path, **k: "arxiv_paper_id")
    monkeypatch.setattr(papers, "corpus_store",
                        lambda: type("S", (), {"exists": lambda self, x: False})())

    pid = papers.download_paper("10.48550/arXiv.2406.02373")
    assert pid == "arxiv_paper_id"
    # the FIRST network attempt is the real arXiv PDF, before any Sci-Hub/doi.org fallback
    assert calls and calls[0] == "https://arxiv.org/pdf/2406.02373", calls


def test_ingest_failure_is_not_reported_as_download_failure(monkeypatch, tmp_path):
    """A downloaded PDF that fails ingest must raise with the real cause, not return None."""
    import pytest

    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4 " + b"x" * 2000)

    def boom(*a, **k):
        raise RuntimeError("parser 'marker-modal' needs `modal`")

    monkeypatch.setattr(papers, "ingest_pdf", boom)
    monkeypatch.setattr(papers, "corpus_store", lambda: None)
    with pytest.raises(papers.IngestError, match="needs `modal`"):
        papers._ingest(pdf, doi="10.48550/arXiv.2406.02373")


def _no_cache(monkeypatch):
    monkeypatch.setattr(papers, "corpus_store",
                        lambda: type("S", (), {"exists": lambda self, x: False})())


def test_download_failure_lists_every_source(monkeypatch):
    import pytest
    import urllib.error

    def fail(url, *a, **k):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(papers.urllib.request, "urlopen", fail)
    _no_cache(monkeypatch)
    with pytest.raises(papers.DownloadError) as exc:
        papers.download_paper("10.1234/x.y")
    sources = [s for s, _ in exc.value.attempts]
    assert "unpaywall" in sources and "https://doi.org/10.1234/x.y" in sources
    assert len(sources) >= len(papers.SCIHUB_MIRRORS) + 2
    assert "connection refused" in str(exc.value)


def test_local_write_error_is_not_a_source_failure(monkeypatch, tmp_path):
    """Disk/permission errors must propagate, not read as 'this source had no PDF'."""
    import pytest

    class Resp:
        headers = {"Content-Type": "application/pdf"}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, *a): return b""

    monkeypatch.setattr(papers.urllib.request, "urlopen", lambda *a, **k: Resp())
    readonly = tmp_path / "ro"
    readonly.mkdir()
    readonly.chmod(0o500)
    with pytest.raises(PermissionError):
        papers._download_url("https://x/p.pdf", readonly / "p.pdf", [])


def test_openalex_content_skipped_without_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    attempts = []
    assert papers._openalex_content_pdf("10.1/x", tmp_path / "p.pdf", attempts) is None
    assert attempts == [("openalex-content", "skipped: no OPENALEX_API_KEY")]


def test_openalex_content_downloads_cached_pdf(monkeypatch, tmp_path):
    import io
    import json as _json

    monkeypatch.setenv("OPENALEX_API_KEY", "k")
    seen = []

    class Resp(io.BytesIO):
        def __init__(self, body, ctype):
            super().__init__(body)
            self.headers = {"Content-Type": ctype}
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def urlopen(req, timeout):
        seen.append(req.full_url)
        if "api.openalex.org" in req.full_url:
            return Resp(_json.dumps({"has_content": {"pdf": True},
                                     "content_urls": {"pdf": "https://content.openalex.org/works/W1.pdf"}}).encode(),
                        "application/json")
        return Resp(b"%PDF" + b"x" * 2000, "application/pdf")

    monkeypatch.setattr(papers.urllib.request, "urlopen", urlopen)
    attempts = []
    out = papers._openalex_content_pdf("10.1/x", tmp_path / "p.pdf", attempts)
    assert out == tmp_path / "p.pdf" and attempts == []
    assert seen[1] == "https://content.openalex.org/works/W1.pdf?api_key=k"


def _pdf_with_text(path, text):
    import pymupdf
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), text)
    doc.save(path)
    return path


def test_identity_check(tmp_path):
    title = "Immigration and Crime: An International Perspective"
    good = _pdf_with_text(tmp_path / "a.pdf", "Immigration and crime: an international perspective. Gunadi")
    by_doi = _pdf_with_text(tmp_path / "b.pdf", "Some header doi:10.1093/oep/gpz057 text")
    wrong = _pdf_with_text(tmp_path / "c.pdf", "Polymetry and Metaphysics in F. T. Prince")
    assert papers._identity_mismatch(good, "10.1093/oep/gpz057", title) is None
    assert papers._identity_mismatch(by_doi, "10.1093/oep/gpz057", title) is None
    assert "title words" in papers._identity_mismatch(wrong, "10.1093/oep/gpz057", title)
    assert papers._identity_mismatch(wrong, "10.1093/oep/gpz057", None) is None  # cannot judge


def test_wrong_paper_rejected_and_next_source_used(monkeypatch, tmp_path):
    import pytest

    _no_cache(monkeypatch)
    monkeypatch.setattr(papers, "SCIHUB_MIRRORS", ["https://m1"])
    monkeypatch.setattr(papers, "_crossref_title", lambda doi, a: "Immigration and Crime International Perspective")

    def scihub(doi, base, dest, attempts):
        return _pdf_with_text(dest, "Polymetry and Metaphysics in F. T. Prince")

    def unpaywall(doi, attempts):
        return ["https://oa/right.pdf"]

    def download(url, dest, attempts):
        return _pdf_with_text(dest, "Immigration and Crime: an international perspective")

    monkeypatch.setattr(papers, "_try_scihub", scihub)
    monkeypatch.setattr(papers, "_unpaywall_pdf_urls", unpaywall)
    monkeypatch.setattr(papers, "_download_url", download)
    ingested = {}
    monkeypatch.setattr(papers, "_ingest", lambda path, **k: ingested.setdefault("text", path.read_bytes()) and "pid")
    assert papers.download_paper("10.1093/oep/gpz057") == "pid"
    import pymupdf
    assert "Immigration" in pymupdf.open(stream=ingested["text"], filetype="pdf")[0].get_text()


def test_metadata_only_record_is_not_a_cache_hit(monkeypatch, tmp_path):
    from types import SimpleNamespace

    rec = SimpleNamespace(pdf_path=tmp_path / "paper.pdf", parsed_dirs=lambda: [])
    store = SimpleNamespace(exists=lambda pid: True, get=lambda pid: rec)
    monkeypatch.setattr(papers, "corpus_store", lambda: store)
    assert not papers._cached_with_text("doi_x")
    rec.pdf_path.write_bytes(b"%PDF")
    assert papers._cached_with_text("doi_x")
