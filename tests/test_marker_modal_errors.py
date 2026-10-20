"""marker-modal must count failed LLM calls, including the OpenAI service's log form."""

import importlib.util
import re
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "corpus_marker_modal", Path(__file__).parents[1] / "scripts" / "corpus_marker_modal.py"
)
mm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mm)


def test_openrouter_402_counts_as_llm_error():
    line = ("2026-10-20 10:57:47,403 [ERROR] marker: OpenAI inference failed: Error code: 402 - "
            "{'error': {'message': 'This request requires more credits'}}")
    assert re.search(mm.LLM_ERROR_PATTERN, line)
    assert re.search(mm.LLM_ERROR_PATTERN, "[WARNING] marker: LLM did not return a valid response")


def test_ordinary_progress_line_is_not_an_error():
    line = "[INFO] marker: Table processing stats: {'tables_ocr': 1, 'tables_total': 1}"
    assert not re.search(mm.LLM_ERROR_PATTERN, line)


def test_request_count_sums_pages():
    meta = {"page_stats": [{"block_metadata": {"llm_request_count": 2}},
                           {"block_metadata": {"llm_request_count": 0}}, {}]}
    assert mm._llm_requests(meta) == 2
