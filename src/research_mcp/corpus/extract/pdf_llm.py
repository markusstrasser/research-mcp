"""LLM-fallback PDF extraction: page images → GPT vision via llmx (codex subscription, $0).

Use only when the default parser (marker-modal) produced no text. Pages are
rendered with PyMuPDF and transcribed in chunks by `llmx vision`; the codex
subscription route takes page images. GPT-6.2 Sol at low effort is the default.
GPT-6.2 Astra takes over a chunk on a Sol plan limit (llmx exit 6).

Prior model comparison, measured 2026-10-14 on 3 pages of Priori 2003 (NEJM) against the
PDF text layer: Luna number recall 0.872 / precision 0.996, word recall 0.881,
76 s, 32.7k in / 3.2k out tokens; Sol 0.888 / 1.000, 0.882, 128 s, 55.6k in /
5.2k out. Equal quality, so the cheaper and faster model leads.

Replaced the Gemini Flash path, which failed on every call while Gemini was
critique-only (2026-07-14..10-14); the operator chose GPT for this fallback.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from . import ExtractResult
from ._common import config_md5

_DEFAULT_MODEL = "gpt-6.2-sol"
_FALLBACK_MODEL = "gpt-6.2-astra"
_DEFAULT_EFFORT = "low"
_PAGES_PER_CALL = 4
_DPI = 150
_WORKERS = 3
_CALL_TIMEOUT_S = 900
_PLAN_LIMIT_RC = 6  # llmx: billing or plan usage limit exhausted, never retry same model
_DEFAULT_PROMPT = (
    "Transcribe these PDF pages to markdown, in reading order. Preserve section "
    "headings, lists, tables (as GFM), and math (LaTeX in $ delimiters). Drop "
    "running headers, footers and page numbers. Output only the transcription; "
    "do not summarize or comment."
)


class LLMExtractionError(RuntimeError):
    """The vision model returned no usable transcription for some pages."""


class _PlanLimit(LLMExtractionError):
    pass


def _render_pages(pdf_path: Path, out_dir: Path, dpi: int) -> list[Path]:
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        paths = []
        for i, page in enumerate(doc):
            path = out_dir / f"page-{i + 1:04d}.png"
            page.get_pixmap(dpi=dpi).save(path)
            paths.append(path)
    return paths


def _transcribe(llmx: str, images: list[Path], model: str, effort: str, prompt: str) -> str:
    out = images[0].with_suffix(f".{model}.md")
    label = f"pages {images[0].stem[5:]}-{images[-1].stem[5:]}"
    proc = subprocess.run(
        [llmx, "vision", *map(str, images), "-m", model, "-e", effort, "-p", prompt, "-o", str(out)],
        capture_output=True, text=True, timeout=_CALL_TIMEOUT_S,
    )
    if proc.returncode == _PLAN_LIMIT_RC:
        raise _PlanLimit(f"{model} plan limit for {label}: {proc.stderr.strip()[-300:]}")
    if proc.returncode != 0:
        raise LLMExtractionError(f"{model} failed on {label} (rc={proc.returncode}): {proc.stderr.strip()[-300:]}")
    text = out.read_text() if out.exists() else ""
    if not text.strip():
        raise LLMExtractionError(f"{model} returned empty text for {label}")
    return text


def extract(
    pdf_path: Path,
    *,
    parser_config: Optional[dict] = None,
) -> ExtractResult:
    """Render the PDF's pages and transcribe them with a GPT vision model.

    parser_config supports: model, fallback_model, effort, prompt,
    pages_per_call, dpi. Any chunk that fails on both models fails the whole
    extraction: a document with missing pages must not pass as complete.
    """
    pdf_path = Path(pdf_path).resolve()
    cfg = parser_config or {}
    model = cfg.get("model", _DEFAULT_MODEL)
    fallback = cfg.get("fallback_model", _FALLBACK_MODEL)
    effort = cfg.get("effort", _DEFAULT_EFFORT)
    prompt = cfg.get("prompt", _DEFAULT_PROMPT)
    per_call = int(cfg.get("pages_per_call", _PAGES_PER_CALL))
    dpi = int(cfg.get("dpi", _DPI))

    llmx = shutil.which("llmx")
    if not llmx:
        raise LLMExtractionError("pdf_llm needs the `llmx` CLI on PATH")

    with tempfile.TemporaryDirectory(prefix="pdf-llm-") as td:
        pages = _render_pages(pdf_path, Path(td), dpi)
        if not pages:
            raise LLMExtractionError(f"{pdf_path.name} has no pages")
        chunks = [pages[i:i + per_call] for i in range(0, len(pages), per_call)]

        def run(chunk: list[Path]) -> tuple[str, str]:
            try:
                return _transcribe(llmx, chunk, model, effort, prompt), model
            except _PlanLimit:
                return _transcribe(llmx, chunk, fallback, effort, prompt), fallback

        with ThreadPoolExecutor(_WORKERS) as pool:
            results = list(pool.map(run, chunks))

    md = "\n\n".join(text.strip() for text, _ in results)
    used = sorted({m for _, m in results})
    full_cfg = {"model": model, "fallback_model": fallback, "effort": effort,
                "pages_per_call": per_call, "dpi": dpi, **cfg}
    cfg_md5 = config_md5(full_cfg)
    return ExtractResult(
        parser_id=f"{model}-vision+cfg-{cfg_md5[:8]}",
        parsed_markdown=md,
        parser_config_md5=cfg_md5,
        page_count=len(pages),
        char_count=len(md),
        extras={"models_used": used},
    )
