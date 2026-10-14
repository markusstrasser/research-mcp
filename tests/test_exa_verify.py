"""verify_claim(_with_quote) must not present a malformed Exa answer as a verdict.

Regression: missing required fields were defaulted (confidence 0.5, empty quote)
while schema_valid stayed True, and the result was cached for 7 days.
"""

from types import SimpleNamespace

import pytest

from research_mcp import exa_verify


class FakeExa:
    def __init__(self, answer):
        self.answer_value = answer

    def answer(self, query, **kwargs):
        return SimpleNamespace(
            answer=self.answer_value,
            citations=[SimpleNamespace(url="https://s.example", title="S", published_date=None)],
            cost_dollars=SimpleNamespace(total=0.005),
        )


class FakeDB:
    def __init__(self):
        self.store = {}

    def get_cache(self, key, max_age_days):
        return self.store.get(key)

    def set_cache(self, key, value):
        self.store[key] = dict(value)


VALID = {"verdict": "supported", "evidence_summary": "Two sources agree.", "confidence": 0.9}


def test_valid_answer_passes_and_caches():
    db = FakeDB()
    result = exa_verify.exa_verify_claim("c", FakeExa(VALID), db=db)
    assert result["schema_valid"] is True
    assert result["verdict"] == "supported" and result["confidence"] == 0.9
    assert "error" not in result and "schema_errors" not in result
    assert exa_verify.exa_verify_claim("c", FakeExa({}), db=db)["cached"] is True


@pytest.mark.parametrize("answer, expected", [
    ({"verdict": "supported"}, "missing evidence_summary"),
    ({"evidence_summary": "x", "confidence": 0.9}, "missing verdict"),
    ({**VALID, "verdict": "likely"}, "invalid verdict 'likely'"),
    ({**VALID, "confidence": "high"}, "confidence is not a number"),
    ({**VALID, "confidence": 85}, "confidence 85 outside 0-1"),
    ("The claim appears true.", "answer is str, not a JSON object"),
])
def test_malformed_answer_is_flagged_and_not_cached(answer, expected):
    db = FakeDB()
    result = exa_verify.exa_verify_claim("c", FakeExa(answer), db=db)
    assert result["schema_valid"] is False
    assert result["verdict"] == "insufficient" and result["confidence"] == 0.0
    assert any(expected in e for e in result["schema_errors"])
    assert result["error"].startswith("schema_invalid:")
    assert db.store == {}


def test_quote_supported_without_quote_is_invalid():
    answer = {"verdict": "supported", "supporting_quote": "", "evidence_summary": "s",
              "confidence": 0.8}
    db = FakeDB()
    result = exa_verify.exa_verify_with_quote("c", "https://s.example", FakeExa(answer), db=db)
    assert result["schema_valid"] is False
    assert result["verdict"] == "insufficient"
    assert result["raw_answer"] == answer
    assert db.store == {}

    missing = {k: v for k, v in answer.items() if k != "supporting_quote"}
    result = exa_verify.exa_verify_with_quote("c", "https://s.example", FakeExa(missing))
    assert "missing supporting_quote" in result["schema_errors"]


def test_quote_valid_and_insufficient_without_quote_pass():
    for answer in (
        {"verdict": "supported", "supporting_quote": "X is Y.", "evidence_summary": "s",
         "confidence": 0.8},
        {"verdict": "insufficient", "supporting_quote": "", "evidence_summary": "s",
         "confidence": 0.2},
    ):
        result = exa_verify.exa_verify_with_quote("c", "https://s.example", FakeExa(answer))
        assert result["schema_valid"] is True
        assert result["verdict"] == answer["verdict"]
        assert result["supporting_quote"] == answer["supporting_quote"]


def test_stale_invalid_cache_entry_is_not_served():
    db = FakeDB()
    db.store[exa_verify._cache_key("c")] = {"verdict": "insufficient", "schema_valid": False}
    result = exa_verify.exa_verify_claim("c", FakeExa(VALID), db=db)
    assert result["cached"] is False and result["verdict"] == "supported"
