"""Extractor dispatch for the corpus.

Each extractor returns an ExtractResult with `parser_id`, `parsed_markdown`,
and config-determined metadata. Outputs land in immutable
`parsed.<parser_id>/` directories per the SCHEMA.md immutability rule —
re-parses with different parser/config never mutate an existing dir.

Tool picks (Marker 2.0 upgrade 2026-07-21; prior-art May-2026 GPL/MPS notes superseded):

| source_type        | default parser    | license       |
|--------------------|-------------------|---------------|
| paper, preprint    | marker-modal      | Apache-2.0 †  |
| database_release   | pymupdf4llm       | AGPL-3.0 *    |
| regulatory_filing  | pymupdf4llm       | AGPL-3.0 *    |
| tool_output        | pymupdf4llm       | AGPL-3.0 *    |
| webpage / blog /   | trafilatura       | Apache-2.0    |
|   news             |                   |               |
| other              | pymupdf4llm       | AGPL-3.0 *    |

* AGPL is OK for local-only personal use (per SCHEMA.md license invariant).
  Must NOT be deployed behind a public network endpoint.
† Marker 2 code is Apache-2.0 (weights OpenRAIL-M). Default papers/preprints
  path is Modal L4 with balanced mode and GPT-6.2 Sol cleanup via OpenRouter. Needs network
  — pass `--parser mineru` or `--parser marker` (local text-layer) offline.

Opt-in parsers (NOT in DEFAULT_PARSER; pass via `--parser <name>`):
  - `marker`             Local Marker 2; default fast+disable_ocr (no VLM/LLM).
                         Install: `uv tool install 'marker-pdf>=2.0.0'`.
  - `gpt-vision`         LLM fallback (GPT-6.2 Sol via llmx) for PDFs the local parsers fail.
  - `liteparse`          Apache-2.0; Rust, model-free. Flat text only (no
                         structure) — fast text-layer extraction + office docs,
                         and a cheap scan-vs-digital preflight (extras
                         .has_text_layer). NOT a markdown parser for papers.
                         Install: `pip install liteparse`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class ExtractResult:
    parser_id: str
    parsed_markdown: str
    parser_config_md5: str
    page_count: Optional[int] = None
    char_count: Optional[int] = None
    extras: Optional[dict[str, Any]] = None


DEFAULT_PARSER: dict[str, str] = {
    "paper":             "marker-modal",
    "preprint":          "marker-modal",
    "database_release":  "pymupdf4llm",
    "regulatory_filing": "pymupdf4llm",
    "tool_output":       "pymupdf4llm",
    "webpage":           "trafilatura",
    "blog_post":         "trafilatura",
    "news":              "trafilatura",
    "other":             "pymupdf4llm",
}


def _registry() -> dict[str, Callable[..., ExtractResult]]:
    """Lazy import — keeps optional deps optional."""
    from . import (
        html_trafilatura,
        pdf_lightweight,
        pdf_liteparse,
        pdf_llm,
        pdf_marker,
        pdf_marker_modal,
        pdf_mineru,
    )
    return {
        "mineru":            pdf_mineru.extract,
        "pymupdf4llm":       pdf_lightweight.extract,
        "trafilatura":       html_trafilatura.extract_from_bytes,
        "marker":            pdf_marker.extract,         # opt-in; local fast+no-OCR (no VLM)
        "marker-modal":      pdf_marker_modal.extract,   # DEFAULT (paper/preprint); Marker 2 balanced on Modal L4
        "liteparse":         pdf_liteparse.extract,      # opt-in; Apache-2.0, Rust, flat text
        "gpt-vision": pdf_llm.extract,
    }


def extract(
    *,
    content: Any,
    source_type: str,
    parser: Optional[str] = None,
    parser_config: Optional[dict] = None,
) -> ExtractResult:
    """Dispatch to the appropriate extractor.

    Args:
        content: bytes (HTML), Path (PDF), or str URL — type depends on parser.
        source_type: see DEFAULT_PARSER keys.
        parser: optional override. Must be a key of EXTRACTORS.
        parser_config: tool-specific config dict (frozen + md5'd into parser_id).
    """
    chosen = parser or DEFAULT_PARSER.get(source_type, "pymupdf4llm")
    extractors = _registry()
    if chosen not in extractors:
        raise ValueError(
            f"unknown parser {chosen!r}; available: {sorted(extractors)}"
        )
    return extractors[chosen](content, parser_config=parser_config)


__all__ = ["DEFAULT_PARSER", "ExtractResult", "extract"]
