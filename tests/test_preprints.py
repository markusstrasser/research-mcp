import httpx
import respx

from research_mcp.preprints import BIORXIV_API, search_preprints


def _page(cursor, total, n, title="x"):
    return {
        "messages": [{"status": "ok", "cursor": cursor, "count": n, "total": str(total)}],
        "collection": [
            {"doi": f"10.1101/{cursor + i}", "title": f"{title} {cursor + i}", "abstract": "",
             "authors": "A; B", "date": "2026-10-01", "category": "genomics", "version": "1"}
            for i in range(n)
        ],
    }


@respx.mock
def test_scans_every_page_by_api_page_size():
    # 65 papers at the API's 30-per-page size: cursors 0, 30, 60.
    route = respx.get(url__regex=rf"{BIORXIV_API}/biorxiv/.*/(\d+)$").mock(
        side_effect=lambda req: httpx.Response(
            200, json=_page(int(req.url.path.rsplit("/", 1)[1]), 65,
                            min(30, 65 - int(req.url.path.rsplit("/", 1)[1])))
        )
    )
    out = search_preprints("", days=7, max_results=100, client=httpx.Client())
    assert route.call_count == 3
    assert out["scanned"] == 65 and out["total_in_window"] == 65 and out["complete"]
    assert len(out["results"]) == 65


@respx.mock
def test_empty_window():
    respx.get(url__regex=rf"{BIORXIV_API}/biorxiv/.*").mock(
        return_value=httpx.Response(200, json={"messages": [{"status": "no posts found"}], "collection": []})
    )
    out = search_preprints("crispr", client=httpx.Client())
    assert out == {"results": [], "matched": 0, "scanned": 0, "total_in_window": 0, "complete": True}


@respx.mock
def test_http_error_raises():
    import pytest

    respx.get(url__regex=rf"{BIORXIV_API}/biorxiv/.*").mock(return_value=httpx.Response(503))
    with pytest.raises(RuntimeError):
        search_preprints("crispr", client=httpx.Client())


@respx.mock
def test_scan_cap_reported_incomplete(monkeypatch):
    from research_mcp import preprints

    monkeypatch.setattr(preprints, "MAX_SCAN", 60)
    respx.get(url__regex=rf"{BIORXIV_API}/biorxiv/.*/(\d+)$").mock(
        side_effect=lambda req: httpx.Response(
            200, json=_page(int(req.url.path.rsplit("/", 1)[1]), 500, 30))
    )
    out = search_preprints("", max_results=5, client=httpx.Client())
    assert out["scanned"] == 60 and out["total_in_window"] == 500 and not out["complete"]
