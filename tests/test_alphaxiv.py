import httpx
import pytest
import respx

from research_mcp.alphaxiv import ALPHAXIV_BASE, AlphaXiv

KEYWORD_URL = f"{ALPHAXIV_BASE}/search/v2/paper/discover/keyword"
EMBEDDING_URL = f"{ALPHAXIV_BASE}/search/v2/paper/discover/embedding"

FAKE_HIT = {
    "paperId": "2609.16229",
    "title": "Test-Time Unlearning via Sparse Autoencoder",
    "abstract": "Machine unlearning aims to remove specific knowledge.",
    "publicationDate": "2026-09-14T18:58:09.000Z",
    "votes": 6,
    "snippets": [
        {"pageNumber": 1, "snippet": "Test-Time Unlearning\nvia  Sparse Autoencoder"},
        {"pageNumber": 1, "snippet": "Test-Time Unlearning via Sparse Autoencoder"},
        {"pageNumber": 4, "snippet": "x" * 400},
        {"pageNumber": 5, "snippet": "SAE latents gate access"},
        {"pageNumber": 6, "snippet": "dropped: over the cap"},
    ],
}


def _ax():
    return AlphaXiv(qps=1000, client=httpx.Client(base_url=ALPHAXIV_BASE, timeout=5))


@respx.mock
def test_keyword_search_shape():
    route = respx.get(KEYWORD_URL).mock(return_value=httpx.Response(200, json=[FAKE_HIT]))
    results = _ax().search("sparse autoencoder unlearning")
    assert route.calls.last.request.url.params["q"] == "sparse autoencoder unlearning"
    r = results[0]
    assert r["paper_id"] == "arXiv:2609.16229"
    assert r["external_ids"] == {"ArXiv": "2609.16229"}
    assert r["year"] == 2026
    assert r["publication_date"] == "2026-09-14"
    assert r["votes"] == 6
    assert r["source_backend"] == "alphaxiv"
    assert r["open_access_url"] == "https://arxiv.org/pdf/2609.16229"
    # whitespace-normalized dedupe, truncation, cap at 3
    assert [s["page"] for s in r["snippets"]] == [1, 4, 5]
    assert r["snippets"][0]["text"] == "Test-Time Unlearning via Sparse Autoencoder"
    assert r["snippets"][1]["text"].endswith("...") and len(r["snippets"][1]["text"]) == 303


@respx.mock
def test_embedding_with_controls():
    hit = {k: v for k, v in FAKE_HIT.items() if k != "snippets"}
    route = respx.get(EMBEDDING_URL).mock(return_value=httpx.Response(200, json=[hit, hit, hit]))
    results = _ax().search(
        "q", limit=2, strategy="embedding",
        published_after="2024-01-01", published_before="2025-12-31", prioritize="recency",
    )
    params = route.calls.last.request.url.params
    assert params["publishedAfter"] == "2024-01-01"
    assert params["publishedBefore"] == "2025-12-31"
    assert params["prioritize"] == "recency"
    assert len(results) == 2
    assert "snippets" not in results[0]


@respx.mock
def test_default_priority_not_sent():
    route = respx.get(KEYWORD_URL).mock(return_value=httpx.Response(200, json=[]))
    assert _ax().search("q") == []
    assert "prioritize" not in route.calls.last.request.url.params


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "fulltext"},
        {"prioritize": "newest"},
        {"published_after": "2024/01/01"},
    ],
)
def test_invalid_args_raise(kwargs):
    with pytest.raises(ValueError):
        _ax().search("q", **kwargs)


@respx.mock
def test_http_error_raises_runtime():
    respx.get(KEYWORD_URL).mock(return_value=httpx.Response(503))
    with pytest.raises(RuntimeError):
        _ax().search("q")


@respx.mock
def test_unexpected_payload_raises():
    respx.get(KEYWORD_URL).mock(return_value=httpx.Response(200, json={"error": {"message": "bad"}}))
    with pytest.raises(RuntimeError):
        _ax().search("q")


@respx.mock
def test_non_arxiv_slug_is_not_labelled_arxiv():
    slug = "2610.textgrain-entropy-calibrated-watermarking"
    respx.get(KEYWORD_URL).mock(return_value=httpx.Response(200, json=[{**FAKE_HIT, "paperId": slug}]))
    r = _ax().search("watermarking")[0]
    assert r["paper_id"] == f"alphaxiv:{slug}"
    assert r["external_ids"] == {"alphaXiv": slug}
    assert r["open_access_url"] is None
    assert r["url"] == f"https://www.alphaxiv.org/abs/{slug}"
