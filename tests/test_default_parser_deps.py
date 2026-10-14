"""Every default parser's dependency must import in this environment.

2026-09-23 made marker-modal the default paper parser while `modal` was
missing from the MCP server's venv, and fetch_paper failed on every ingest
for three weeks. This test runs in that same venv.
"""
import importlib

import pytest

from research_mcp.corpus.extract import DEFAULT_PARSER

# parser name -> module it cannot run without. A new default parser must be
# added here, or test_every_default_parser_is_mapped fails.
PARSER_DEPENDENCY = {
    "marker-modal": "modal",
    "pymupdf4llm": "pymupdf4llm",
    "trafilatura": "trafilatura",
}


def test_every_default_parser_is_mapped():
    unmapped = set(DEFAULT_PARSER.values()) - set(PARSER_DEPENDENCY)
    assert not unmapped, f"add these default parsers to PARSER_DEPENDENCY: {unmapped}"


@pytest.mark.parametrize("parser", sorted(set(DEFAULT_PARSER.values())))
def test_default_parser_dependency_imports(parser):
    module = PARSER_DEPENDENCY.get(parser)
    if module:
        importlib.import_module(module)
