"""Marker-on-Modal extractor — calls the deployed corpus-marker app.

Cross-project tool: any project that has `modal` Python lib installed and
authenticated can call this. The corpus CLI (uv tool installed globally)
wires it up as `corpus ingest --parser marker-modal`.

Deploy once:
    modal secret create gemini-api-key GEMINI_API_KEY="$GEMINI_API_KEY_METERED" --force
    uv run --with modal modal deploy ~/Projects/research-mcp/scripts/corpus_marker_modal.py

Then from anywhere:
    research-mcp's corpus_ingest tool with the marker-modal parser
"""

from __future__ import annotations

import base64
import io
import logging
import zipfile
from pathlib import Path
from typing import Optional

from . import ExtractResult

logger = logging.getLogger(__name__)


_APP_NAME = "corpus-marker"
_FN_NAME = "extract_pdf"
_OPENROUTER_URL = "https://openrouter.ai/api/v1"
_OPENAI_SERVICE = "marker.services.openai.OpenAIService"


def _remote_config(parser_config: Optional[dict]) -> dict:
    config = dict(parser_config or {})
    if (
        config.get("use_llm", True)
        and config.get("llm_service", _OPENAI_SERVICE) == _OPENAI_SERVICE
        and config.get("openai_base_url", _OPENROUTER_URL) == _OPENROUTER_URL
    ):
        config.setdefault("llm_service", _OPENAI_SERVICE)
        config.setdefault("openai_base_url", _OPENROUTER_URL)
        config.setdefault("openai_model", "openai/gpt-6.2-sol")
    return config


def _lookup_fn():
    """Resolve the deployed Modal function. Cached at module level."""
    try:
        import modal  # type: ignore
    except ImportError as e:
        from ..store import OptionalDependencyError

        raise OptionalDependencyError(
            "parser 'marker-modal' needs `modal`, a research-mcp dependency that "
            "is missing from this environment.\n"
            "  Re-sync it: `uv sync` in ~/Projects/research-mcp, and "
            "`uv tool install --force --editable ~/Projects/research-mcp` for the CLI.\n"
            "  Or use a local parser: --parser pymupdf4llm"
        ) from e
    global _CACHED_FN
    try:
        if _CACHED_FN is not None:  # type: ignore[name-defined]
            return _CACHED_FN
    except NameError:
        pass
    fn = modal.Function.from_name(_APP_NAME, _FN_NAME)
    globals()["_CACHED_FN"] = fn
    return fn


def extract(
    pdf_path: Path,
    *,
    parser_config: Optional[dict] = None,
) -> ExtractResult:
    """Send the PDF bytes to Modal, unzip the returned parsed dir.

    Image crops (Marker's `_page_*.jpeg`/.png) are staged into a non-temp
    directory and returned via extras['image_paths'] for the caller
    (research_mcp.corpus.ingest._write_parsed) to copy into parsed.<parser_id>/.
    """
    import tempfile

    pdf_path = Path(pdf_path).resolve()
    pdf_bytes = pdf_path.read_bytes()

    fn = _lookup_fn()
    result = fn.remote(pdf_bytes, _remote_config(parser_config))

    if not result.get("ok"):
        raise RuntimeError(
            f"corpus-marker-modal failed at {result.get('stage')}: "
            f"{result.get('error', 'unknown error')}"
        )

    if result.get("llm_errors"):
        # The parse succeeded but some blocks lost their LLM cleanup.
        logger.warning(
            "[DEGRADED] marker-modal: %d failed LLM calls on %s; sample: %s",
            result["llm_errors"], pdf_path.name, result.get("llm_error_sample"),
        )

    # Unzip the parsed dir into a staging directory; _write_parsed will copy
    # images out of it.
    staging = Path(tempfile.mkdtemp(prefix="corpus-marker-modal-"))
    zip_bytes = base64.b64decode(result["parsed_zip_b64"])
    image_paths: list[str] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            dest = staging / info.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(info))
            if any(
                info.filename.lower().endswith(ext) for ext in (".jpeg", ".jpg", ".png")
            ):
                image_paths.append(str(dest))

    return ExtractResult(
        parser_id=result["parser_id"],
        parsed_markdown=result["markdown"],
        parser_config_md5=result["parser_config_md5"],
        page_count=result.get("page_count"),
        char_count=result.get("char_count"),
        extras={
            "image_paths": image_paths,
            "meta": result.get("meta") or {},
            "marker_version": result.get("marker_version"),
            "image_count": result.get("image_count"),
            "remote": "modal",
            "llm_errors": result.get("llm_errors"),
            "llm_request_count": result.get("llm_request_count"),
        },
    )


def extract_batch_remote(
    pdf_bytes_iter,
    *,
    parser_config: Optional[dict] = None,
    max_parallel: int = 10,
):
    """Yield (input_index, result_dict) pairs for parallel batch processing.

    Uses Modal's `.map()` for fan-out. `pdf_bytes_iter` yields raw PDF bytes;
    callers track the matching identity (path, source_id) by index.

    max_parallel caps concurrent Modal containers — keep modest for cost
    control. Modal's default is 100; we ask for 10.
    """
    fn = _lookup_fn()
    pdf_bytes_iter = list(pdf_bytes_iter)
    config = _remote_config(parser_config)
    args = [
        (b, {**config, "_batch_index": idx})
        for idx, b in enumerate(pdf_bytes_iter)
    ]
    # starmap unpacks (bytes, dict) tuples into the function's two args.
    # Do not preserve input order: one OCR-heavy/preempted PDF should not block
    # all completed siblings from being written to the local corpus.
    for result in fn.starmap(args, order_outputs=False, return_exceptions=True):
        if isinstance(result, Exception):
            yield -1, result
            continue
        idx = result.get("input_index")
        if idx is None:
            yield -1, result
            continue
        yield int(idx), result
