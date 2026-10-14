import httpx
import pytest
import respx

from research_mcp.arxiv import ARXIV_API, get_arxiv_paper, is_arxiv_id

FEED = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2610.14789v1</id>
    <title>Training-Free BioNEL-RAG:
      Entity Linking</title>
    <summary>  Biomedical NEL
      abstract. </summary>
    <published>2026-10-10T10:22:00Z</published>
    <author><name>Ziyi Chen</name></author>
    <author><name>A. Other</name></author>
  </entry>
</feed>"""

EMPTY = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns="http://www.w3.org/2005/Atom">
  <title>arXiv Query</title><opensearch:totalResults>0</opensearch:totalResults></feed>"""

MALFORMED = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>maintenance</title></feed>"""


@pytest.mark.parametrize("value,ok", [
    ("2610.14789", True), ("2401.12345v2", True), ("hep-th/9901001", True),
    ("math.GT/0309136", True), ("2610.textgrain-entropy-calibrated-watermarking", False), ("", False),
])
def test_is_arxiv_id(value, ok):
    assert is_arxiv_id(value) is ok


@respx.mock
def test_get_arxiv_paper_parses_entry():
    respx.get(ARXIV_API).mock(return_value=httpx.Response(200, text=FEED))
    p = get_arxiv_paper("2610.14789")
    assert p["paper_id"] == "arXiv:2610.14789"
    assert p["title"] == "Training-Free BioNEL-RAG: Entity Linking"
    assert p["abstract"] == "Biomedical NEL abstract."
    assert p["authors"] == ["Ziyi Chen", "A. Other"]
    assert p["year"] == 2026
    assert p["doi"] == "10.48550/arXiv.2610.14789"
    assert p["external_ids"] == {"ArXiv": "2610.14789"}


@respx.mock
def test_get_arxiv_paper_unknown_id():
    respx.get(ARXIV_API).mock(return_value=httpx.Response(200, text=EMPTY))
    assert get_arxiv_paper("2610.99999") is None


def test_get_arxiv_paper_rejects_slug():
    with pytest.raises(ValueError):
        get_arxiv_paper("2610.some-slug")


@respx.mock
def test_get_arxiv_paper_malformed_feed_raises():
    respx.get(ARXIV_API).mock(return_value=httpx.Response(200, text=MALFORMED))
    with pytest.raises(RuntimeError):
        get_arxiv_paper("2610.99999")
