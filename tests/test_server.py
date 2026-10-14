import json
import pytest
import respx
import httpx
from fastmcp import Client
from research_mcp.server import create_mcp
from research_mcp.discovery import S2_BASE
from research_mcp.openalex import OA_BASE

FAKE_SEARCH = {
    "total": 1,
    "data": [{
        "paperId": "abc123",
        "title": "Test Paper",
        "abstract": "An abstract.",
        "year": 2024,
        "authors": [{"name": "Alice"}],
        "citationCount": 10,
        "journal": {"name": "Science"},
        "externalIds": {"DOI": "10.1234/test"},
        "openAccessPdf": None,
    }],
}

FAKE_PAPER = FAKE_SEARCH["data"][0]

FAKE_OA_SEARCH = {
    "meta": {"count": 1},
    "results": [{
        "id": "https://openalex.org/W999",
        "doi": "https://doi.org/10.5678/oa-test",
        "title": "OpenAlex Paper",
        "publication_year": 2024,
        "cited_by_count": 5,
        "authorships": [{"author": {"display_name": "Carol"}}],
        "primary_location": {"source": {"display_name": "PLOS ONE"}},
        "abstract_inverted_index": {"A": [0], "test": [1], "abstract": [2]},
        "ids": {"openalex": "https://openalex.org/W999"},
        "open_access": {"oa_url": None},
    }],
}


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def selve_root(tmp_path):
    interpreted = tmp_path / "selve" / "interpreted"
    interpreted.mkdir(parents=True)
    return tmp_path / "selve"


@pytest.fixture
def mcp(data_dir, selve_root):
    return create_mcp(data_dir=data_dir, selve_root=selve_root)


@pytest.mark.anyio
@respx.mock
async def test_search_papers(mcp):
    respx.get(f"{S2_BASE}/paper/search").mock(
        return_value=httpx.Response(200, json=FAKE_SEARCH)
    )
    async with Client(mcp) as client:
        result = await client.call_tool("search_papers", {"query": "test"})
        data = json.loads(result.content[0].text)
        assert len(data) == 1
        assert data[0]["title"] == "Test Paper"


@pytest.mark.anyio
@respx.mock
async def test_save_and_get_paper(mcp):
    respx.get(f"{S2_BASE}/paper/abc123").mock(
        return_value=httpx.Response(200, json=FAKE_PAPER)
    )
    async with Client(mcp) as client:
        save_result = await client.call_tool("save_paper", {"paper_id": "abc123"})
        save_data = json.loads(save_result.content[0].text)
        assert save_data["saved"] == "Test Paper"

        get_result = await client.call_tool("get_paper", {"paper_id": "abc123"})
        get_data = json.loads(get_result.content[0].text)
        assert get_data["title"] == "Test Paper"


@pytest.mark.anyio
@respx.mock
async def test_list_corpus(mcp):
    respx.get(f"{S2_BASE}/paper/abc123").mock(
        return_value=httpx.Response(200, json=FAKE_PAPER)
    )
    async with Client(mcp) as client:
        await client.call_tool("save_paper", {"paper_id": "abc123"})
        result = await client.call_tool("list_corpus", {})
        data = json.loads(result.content[0].text)
        assert len(data) == 1
        assert data[0]["title"] == "Test Paper"


@pytest.mark.anyio
@respx.mock
async def test_export_for_selve(mcp, selve_root):
    respx.get(f"{S2_BASE}/paper/abc123").mock(
        return_value=httpx.Response(200, json=FAKE_PAPER)
    )
    async with Client(mcp) as client:
        await client.call_tool("save_paper", {"paper_id": "abc123"})
        result = await client.call_tool("export_for_selve", {})
        data = json.loads(result.content[0].text)
        assert data["exported"] == 1

    export_path = selve_root / "interpreted" / "research_papers_export.json"
    assert export_path.exists()
    exported = json.loads(export_path.read_text())
    assert len(exported["entries"]) == 1
    assert exported["entries"][0]["source"] == "papers"


@pytest.mark.anyio
@respx.mock
async def test_search_falls_back_to_openalex_on_s2_429(mcp):
    """When S2 returns 429 after retries, OpenAlex is used as fallback."""
    respx.get(f"{S2_BASE}/paper/search").mock(
        return_value=httpx.Response(429, headers={"Retry-After": "0"})
    )
    respx.get(f"{OA_BASE}/works").mock(
        return_value=httpx.Response(200, json=FAKE_OA_SEARCH)
    )
    async with Client(mcp) as client:
        result = await client.call_tool("search_papers", {"query": "test"})
        data = json.loads(result.content[0].text)
        assert len(data) == 1
        assert data[0]["title"] == "OpenAlex Paper"
        assert data[0]["paper_id"] == "W999"


@pytest.mark.anyio
@respx.mock
async def test_search_falls_back_to_openalex_on_s2_403(mcp):
    """S2 403 is NOT retryable, so it propagates un-wrapped (httpx.HTTPStatusError,
    not RetryError). Regression: it must still trigger the OpenAlex fallback rather
    than failing the call. 403 was the largest error class in the MCP logs."""
    respx.get(f"{S2_BASE}/paper/search").mock(
        return_value=httpx.Response(403)
    )
    respx.get(f"{OA_BASE}/works").mock(
        return_value=httpx.Response(200, json=FAKE_OA_SEARCH)
    )
    async with Client(mcp) as client:
        result = await client.call_tool("search_papers", {"query": "test"})
        data = json.loads(result.content[0].text)
        assert len(data) == 1
        assert data[0]["title"] == "OpenAlex Paper"
        assert data[0]["paper_id"] == "W999"


@pytest.mark.anyio
@respx.mock
async def test_search_explicit_openalex_backend(mcp):
    """Explicit backend='openalex' skips S2 entirely."""
    s2_route = respx.get(f"{S2_BASE}/paper/search").mock(
        return_value=httpx.Response(200, json=FAKE_SEARCH)
    )
    respx.get(f"{OA_BASE}/works").mock(
        return_value=httpx.Response(200, json=FAKE_OA_SEARCH)
    )
    async with Client(mcp) as client:
        result = await client.call_tool(
            "search_papers", {"query": "test", "backend": "openalex"}
        )
        data = json.loads(result.content[0].text)
        assert data[0]["title"] == "OpenAlex Paper"
    assert s2_route.call_count == 0


@pytest.mark.anyio
@respx.mock
async def test_search_explicit_s2_no_fallback(mcp):
    """Explicit backend='s2' surfaces an error dict and does not fall back."""
    respx.get(f"{S2_BASE}/paper/search").mock(
        return_value=httpx.Response(429, headers={"Retry-After": "0"})
    )
    oa_route = respx.get(f"{OA_BASE}/works").mock(
        return_value=httpx.Response(200, json=FAKE_OA_SEARCH)
    )
    async with Client(mcp) as client:
        result = await client.call_tool(
            "search_papers", {"query": "test", "backend": "s2"}
        )
        data = json.loads(result.content[0].text)
        assert "rate-limited" in data["error"]
    assert oa_route.call_count == 0


@pytest.mark.anyio
async def test_save_and_get_source(mcp):
    async with Client(mcp) as client:
        save_result = await client.call_tool("save_source", {
            "url": "https://example.com/post",
            "title": "Test Post",
            "content": "Some web content here",
        })
        save_data = json.loads(save_result.content[0].text)
        assert save_data["url"] == "https://example.com/post"
        assert save_data["domain"] == "example.com"
        assert save_data["chars"] == len("Some web content here")

        get_result = await client.call_tool("get_source", {
            "url": "https://example.com/post",
        })
        get_data = json.loads(get_result.content[0].text)
        assert get_data["title"] == "Test Post"
        assert get_data["content"] == "Some web content here"


@pytest.mark.anyio
async def test_list_sources(mcp):
    async with Client(mcp) as client:
        await client.call_tool("save_source", {
            "url": "https://a.com/1",
            "title": "Source A",
            "content": "content a",
        })
        await client.call_tool("save_source", {
            "url": "https://b.com/1",
            "title": "Source B",
            "content": "content b",
        })
        result = await client.call_tool("list_sources", {})
        data = json.loads(result.content[0].text)
        assert len(data) == 2


# ── EuropePMC citation-fallback gating (_biomedical_epmc_id) ──────────
# The fallback decision is pure and lives in this helper. The review's
# concern — biomedical seeds resolve via EuropePMC, non-biomedical (arXiv/
# CS) seeds must NOT — is fully captured here without driving the slow
# S2-retry → fallback integration path.

from research_mcp.server import _biomedical_epmc_id
from research_mcp.db import PaperDB


def test_biomedical_gate_resolves_pmid(tmp_path):
    db = PaperDB(tmp_path / "g1.db")
    db.upsert_paper({
        "paper_id": "s2bio", "title": "Bio paper",
        "external_ids": {"PubMed": "20301428", "DOI": "10.1/x"},
    })
    assert _biomedical_epmc_id(db, "s2bio") == ("MED", "20301428")


def test_biomedical_gate_resolves_pmcid(tmp_path):
    db = PaperDB(tmp_path / "g2.db")
    db.upsert_paper({
        "paper_id": "s2pmc", "title": "PMC paper",
        "external_ids": {"PubMedCentral": "PMC1234567"},
    })
    assert _biomedical_epmc_id(db, "s2pmc") == ("PMC", "PMC1234567")


def test_biomedical_gate_rejects_arxiv(tmp_path):
    db = PaperDB(tmp_path / "g3.db")
    db.upsert_paper({
        "paper_id": "s2arxiv", "title": "CS paper",
        "external_ids": {"ArXiv": "2401.00001", "DOI": "10.48550/arXiv.2401.00001"},
    })
    # No PubMed/PMC id → no valid biomedical fallback.
    assert _biomedical_epmc_id(db, "s2arxiv") is None


def test_biomedical_gate_missing_seed(tmp_path):
    db = PaperDB(tmp_path / "g4.db")
    assert _biomedical_epmc_id(db, "never_seen") is None


def test_biomedical_gate_parses_pmid_prefix(tmp_path):
    # seed_id is itself a PMID, not yet in the DB → resolve directly.
    db = PaperDB(tmp_path / "g5.db")
    assert _biomedical_epmc_id(db, "PMID:20301428") == ("MED", "20301428")
    assert _biomedical_epmc_id(db, "PMCID:1234567") == ("PMC", "1234567")
    assert _biomedical_epmc_id(db, "PMC7654321") == ("PMC", "PMC7654321")


@pytest.mark.anyio
@respx.mock
async def test_search_papers_alphaxiv_routes_with_controls(mcp):
    from research_mcp.alphaxiv import ALPHAXIV_BASE

    route = respx.get(f"{ALPHAXIV_BASE}/search/v2/paper/discover/embedding").mock(
        return_value=httpx.Response(200, json=[{
            "paperId": "2609.35521", "title": "Chunk-Level SAEs", "abstract": "a" * 400,
            "publicationDate": "2026-09-28T16:11:30.000Z", "votes": 6,
        }])
    )
    async with Client(mcp) as client:
        result = await client.call_tool("search_papers", {
            "query": "sae features", "backend": "alphaxiv_embedding",
            "published_after": "2026-01-01", "prioritize": "recency",
        })
        data = json.loads(result.content[0].text)
    assert route.calls.last.request.url.params["publishedAfter"] == "2026-01-01"
    assert data[0]["paper_id"] == "arXiv:2609.35521"
    assert data[0]["source_backend"] == "alphaxiv"
    assert data[0]["abstract"].endswith("...")


@pytest.mark.anyio
async def test_search_papers_prioritize_rejected_off_alphaxiv(mcp):
    async with Client(mcp) as client:
        result = await client.call_tool("search_papers", {
            "query": "x", "backend": "openalex", "prioritize": "recency",
        })
        data = json.loads(result.content[0].text)
    assert "only supported" in data["error"]


@pytest.mark.anyio
@respx.mock
async def test_search_papers_dates_reach_s2_and_openalex(mcp):
    s2_route = respx.get(f"{S2_BASE}/paper/search").mock(return_value=httpx.Response(200, json=FAKE_SEARCH))
    oa_route = respx.get(f"{OA_BASE}/works").mock(return_value=httpx.Response(200, json=FAKE_OA_SEARCH))
    async with Client(mcp) as client:
        await client.call_tool("search_papers", {"query": "q", "published_after": "2026-08-01"})
        await client.call_tool("search_papers", {"query": "q", "backend": "openalex",
                                                 "published_after": "2026-08-01", "published_before": "2026-09-30"})
    assert s2_route.calls.last.request.url.params["publicationDateOrYear"] == "2026-08-01:"
    assert oa_route.calls.last.request.url.params["filter"] == (
        "from_publication_date:2026-08-01,to_publication_date:2026-09-30")


@pytest.mark.anyio
@respx.mock
async def test_save_paper_arxiv_falls_back_when_s2_lags(mcp):
    from research_mcp.arxiv import ARXIV_API
    from tests.test_arxiv_meta import FEED

    respx.get(f"{S2_BASE}/paper/arXiv:2610.14789").mock(return_value=httpx.Response(404))
    respx.get(ARXIV_API).mock(return_value=httpx.Response(200, text=FEED))
    async with Client(mcp) as client:
        result = await client.call_tool("save_paper", {"paper_id": "arXiv:2610.14789"})
        data = json.loads(result.content[0].text)
        assert data == {"saved": "Training-Free BioNEL-RAG: Entity Linking", "paper_id": "arXiv:2610.14789"}
        got = json.loads((await client.call_tool("get_paper", {"paper_id": "arXiv:2610.14789"})).content[0].text)
        assert got["authors"] == ["Ziyi Chen", "A. Other"]


@pytest.mark.anyio
async def test_save_paper_rejects_alphaxiv_slug(mcp):
    async with Client(mcp) as client:
        result = await client.call_tool("save_paper", {"paper_id": "alphaxiv:2610.some-slug"})
        assert "alphaXiv-hosted" in json.loads(result.content[0].text)["error"]
