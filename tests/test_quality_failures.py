"""Failed lookups must never read as clean negatives in the quality card."""

import json

import httpx
import pytest
import respx

from research_mcp.db import PaperDB
from research_mcp.quality import (
    QualityLookupError,
    assess_paper,
    check_funding,
    check_retraction,
    extract_quality_features,
    is_degraded,
    resolve_doi_metadata,
)

DOI = "10.1234/test"
CROSSREF = f"https://api.crossref.org/works/{DOI}"
OPENALEX = f"https://api.openalex.org/works/doi:{DOI}"
PUBMED = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
S2 = f"https://api.semanticscholar.org/graph/v1/paper/DOI:{DOI}"

CLEAN_CROSSREF = {"message": {"title": ["Normal paper"], "update-to": [], "relation": {}}}
PUBMED_CLEAN_XML = "<PubmedArticleSet><PubmedArticle><MedlineCitation/></PubmedArticle></PubmedArticleSet>"


@pytest.fixture
def db(tmp_path):
    return PaperDB(tmp_path / "papers.db")


@pytest.fixture(autouse=True)
def _no_gemini(monkeypatch):
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)


# -- check_retraction ---------------------------------------------------------

@respx.mock
def test_retraction_complete_negative_when_all_sources_answer():
    respx.get(CROSSREF).mock(return_value=httpx.Response(200, json=CLEAN_CROSSREF))
    respx.get(OPENALEX).mock(return_value=httpx.Response(200, json={"ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/123"}}))
    respx.get(PUBMED).mock(return_value=httpx.Response(200, text=PUBMED_CLEAN_XML))

    rr = check_retraction(DOI)
    assert rr.retracted is False
    assert rr.status == "complete"


@pytest.mark.parametrize(
    "crossref_response",
    [
        httpx.Response(500),
        httpx.Response(429),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"status": "ok"}),  # no message
    ],
    ids=["http500", "http429", "invalid-json", "missing-message"],
)
@respx.mock
def test_crossref_failure_is_not_a_negative(crossref_response):
    respx.get(CROSSREF).mock(return_value=crossref_response)
    respx.get(OPENALEX).mock(return_value=httpx.Response(404))

    rr = check_retraction(DOI)
    assert rr.retracted is None
    assert rr.status.startswith("failed: ")
    assert "Crossref" in rr.status


@respx.mock
def test_crossref_transport_error_is_not_reported_as_doi_missing():
    respx.get(CROSSREF).mock(side_effect=httpx.ConnectTimeout("boom"))
    respx.get(OPENALEX).mock(return_value=httpx.Response(404))

    rr = check_retraction(DOI)
    assert rr.retracted is None
    assert rr.status.startswith("failed: ")
    assert "not in Crossref" not in rr.detail


@respx.mock
def test_crossref_failure_still_catches_pubmed_retraction():
    respx.get(CROSSREF).mock(return_value=httpx.Response(503))
    respx.get(OPENALEX).mock(return_value=httpx.Response(200, json={"ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/42"}}))
    respx.get(PUBMED).mock(return_value=httpx.Response(
        200, text="<PubmedArticle><PublicationType>Retracted Publication</PublicationType></PubmedArticle>"))

    rr = check_retraction(DOI)
    assert rr.retracted is True
    assert "PMID:42" in rr.detail


@pytest.mark.parametrize(
    "openalex_kwargs",
    [
        {"return_value": httpx.Response(502)},
        {"return_value": httpx.Response(200, text="<html>")},
        {"side_effect": httpx.ReadTimeout("slow")},
    ],
    ids=["http502", "invalid-json", "timeout"],
)
@respx.mock
def test_openalex_pmid_failure_is_not_a_negative(openalex_kwargs):
    respx.get(CROSSREF).mock(return_value=httpx.Response(200, json=CLEAN_CROSSREF))
    respx.get(OPENALEX).mock(**openalex_kwargs)

    rr = check_retraction(DOI)
    assert rr.retracted is None
    assert "OpenAlex" in rr.status
    assert "Crossref showed no retraction" in rr.status


@pytest.mark.parametrize(
    "pubmed_kwargs",
    [
        {"return_value": httpx.Response(500)},
        {"return_value": httpx.Response(200, text="<eFetchResult><ERROR>bad id</ERROR></eFetchResult>")},
        {"side_effect": httpx.ConnectError("down")},
    ],
    ids=["http500", "no-article", "connect-error"],
)
@respx.mock
def test_pubmed_failure_is_not_a_negative(pubmed_kwargs):
    respx.get(CROSSREF).mock(return_value=httpx.Response(200, json=CLEAN_CROSSREF))
    respx.get(PUBMED).mock(**pubmed_kwargs)

    rr = check_retraction(DOI, pmid="999")
    assert rr.retracted is None
    assert rr.status.startswith("failed: ")
    assert "PubMed" in rr.status


@respx.mock
def test_doi_unknown_to_crossref_without_pmid_is_unavailable():
    respx.get(CROSSREF).mock(return_value=httpx.Response(404))

    rr = check_retraction(DOI)
    assert rr.retracted is None
    assert rr.status.startswith("unavailable: ")


@respx.mock
def test_doi_unknown_to_crossref_with_clean_pubmed_is_complete():
    respx.get(CROSSREF).mock(return_value=httpx.Response(404))
    respx.get(PUBMED).mock(return_value=httpx.Response(200, text=PUBMED_CLEAN_XML))

    rr = check_retraction(DOI, pmid="7")
    assert rr.retracted is False
    assert rr.status == "complete"


# -- check_funding -------------------------------------------------------------

@pytest.mark.parametrize(
    "kwargs",
    [
        {"return_value": httpx.Response(500)},
        {"return_value": httpx.Response(200, text="nope")},
        {"side_effect": httpx.ConnectError("down")},
    ],
    ids=["http500", "invalid-json", "connect-error"],
)
@respx.mock
def test_funding_lookup_failure_raises(kwargs):
    respx.get(OPENALEX).mock(**kwargs)
    with pytest.raises(QualityLookupError):
        check_funding(DOI)


@respx.mock
def test_funding_absent_metadata_is_unknown():
    respx.get(OPENALEX).mock(return_value=httpx.Response(200, json={"funders": [], "grants": None}))
    assert check_funding(DOI) == ("unknown", [])


# -- resolve_doi_metadata --------------------------------------------------------

@respx.mock
def test_resolve_doi_reports_error_not_not_found_on_failures():
    respx.get(CROSSREF).mock(return_value=httpx.Response(503))
    respx.get(S2).mock(return_value=httpx.Response(429))

    result = resolve_doi_metadata(DOI)
    assert result["status"] == "error"
    assert "CrossRef HTTP 503" in result["error"]
    assert "S2 HTTP 429" in result["error"]


@respx.mock
def test_resolve_doi_missing_message_falls_back_to_s2():
    respx.get(CROSSREF).mock(return_value=httpx.Response(200, json={"status": "ok"}))
    respx.get(S2).mock(return_value=httpx.Response(200, json={"title": "From S2", "year": 2020}))

    result = resolve_doi_metadata(DOI)
    assert result["status"] == "resolved"
    assert result["title"] == "From S2"


@respx.mock
def test_resolve_doi_not_found_only_when_both_404():
    respx.get(CROSSREF).mock(return_value=httpx.Response(404))
    respx.get(S2).mock(return_value=httpx.Response(404))

    result = resolve_doi_metadata(DOI)
    assert result["status"] == "not_found"
    assert "error" not in result


# -- feature extraction -----------------------------------------------------------

def test_feature_extraction_marks_heuristic_only_when_gemini_fails(monkeypatch):
    from google import genai

    def boom(*a, **k):
        raise RuntimeError("no key")

    monkeypatch.setattr(genai, "Client", boom)
    features = extract_quality_features("Randomized double-blind trial in 100 patients.")
    assert features["feature_source"] == "heuristic"
    assert "no key" in features["feature_enrichment_error"]
    assert features["study_design"] == "RCT"


def test_feature_extraction_empty_model_output_is_not_enrichment(monkeypatch):
    from google import genai

    class _Resp:
        text = ""

    class _Models:
        def generate_content(self, **k):
            return _Resp()

    class _Client:
        models = _Models()

    monkeypatch.setattr(genai, "Client", lambda *a, **k: _Client())
    features = extract_quality_features("Cohort study of 500 participants.")
    assert features["feature_source"] == "heuristic"
    assert "empty" in features["feature_enrichment_error"]


def test_feature_extraction_marks_gemini_enrichment(monkeypatch):
    from google import genai

    class _Resp:
        text = json.dumps({"study_design": "cohort", "sample_size": 500})

    class _Models:
        def generate_content(self, **k):
            return _Resp()

    class _Client:
        models = _Models()

    monkeypatch.setattr(genai, "Client", lambda *a, **k: _Client())
    features = extract_quality_features("Some study text.")
    assert features["feature_source"] == "heuristic+gemini"
    assert "feature_enrichment_error" not in features
    assert features["sample_size"] == 500


# -- assess_paper -------------------------------------------------------------------

def _seed(db, **extra):
    db.upsert_paper({
        "paper_id": "paper-1",
        "doi": DOI,
        "title": "A cohort study",
        "abstract": "Cohort study in 250 patients.",
        "authors": [{"name": "Alice"}],
        "venue": "Journal",
        **extra,
    })


@respx.mock
def test_assess_paper_exposes_failed_retraction_and_funding(db):
    _seed(db)
    respx.get(CROSSREF).mock(return_value=httpx.Response(500))
    respx.get(OPENALEX).mock(return_value=httpx.Response(503))

    q = assess_paper("paper-1", db)
    assert q.retracted is None
    assert q.retraction_check.startswith("failed: ")
    assert "retraction" not in q.checks_run
    assert "funding" not in q.checks_run
    assert any(f.startswith("retraction: ") for f in q.check_failures)
    assert any(f.startswith("funding: ") for f in q.check_failures)
    assert q.funding_source == "unknown"

    # Degraded card is persisted (visible to get_paper) but not trusted as cache.
    cached = db.get_paper_quality("paper-1")
    assert cached["retracted"] is None
    assert is_degraded(cached)


@respx.mock
def test_assess_paper_reruns_degraded_cache(db):
    _seed(db)
    crossref = respx.get(CROSSREF).mock(return_value=httpx.Response(500))
    respx.get(OPENALEX).mock(return_value=httpx.Response(404))
    first = assess_paper("paper-1", db)
    assert first.retracted is None

    crossref.mock(return_value=httpx.Response(200, json=CLEAN_CROSSREF))
    second = assess_paper("paper-1", db)
    assert second.retracted is False
    assert second.retraction_check == "complete"
    assert second.check_failures == []
    assert not is_degraded(db.get_paper_quality("paper-1"))


@respx.mock
def test_assess_paper_reruns_legacy_card_without_retraction_check(db):
    _seed(db)
    legacy = {"paper_id": "paper-1", "retracted": False, "checks_run": ["retraction"]}
    db.update_paper_quality("paper-1", json.dumps(legacy))
    assert is_degraded(legacy)

    respx.get(CROSSREF).mock(return_value=httpx.Response(200, json=CLEAN_CROSSREF))
    respx.get(OPENALEX).mock(return_value=httpx.Response(404))
    q = assess_paper("paper-1", db)
    assert q.retraction_check == "complete"


@respx.mock
def test_assess_paper_passes_stored_pmid_to_pubmed(db):
    _seed(db, external_ids={"PubMed": "555"})
    respx.get(CROSSREF).mock(return_value=httpx.Response(200, json=CLEAN_CROSSREF))
    respx.get(OPENALEX).mock(return_value=httpx.Response(200, json={"funders": []}))
    pubmed = respx.get(PUBMED).mock(return_value=httpx.Response(200, text=PUBMED_CLEAN_XML))

    q = assess_paper("paper-1", db)
    assert q.retracted is False
    assert pubmed.called
    assert pubmed.calls.last.request.url.params["id"] == "555"


def test_assess_paper_no_doi_leaves_retraction_unknown(db):
    db.upsert_paper({"paper_id": "p2", "title": "No DOI", "abstract": "Case report."})
    q = assess_paper("p2", db)
    assert q.retracted is None
    assert q.retraction_check == "not_run: no DOI"
