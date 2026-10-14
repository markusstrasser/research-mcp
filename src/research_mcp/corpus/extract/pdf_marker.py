"""Marker — local PDF extraction (opt-in; no local VLM/LLM).

Marker 2 code is Apache-2.0 (model weights: OpenRAIL-M). The high-fidelity
paper default remains ``marker-modal`` (GPU + Gemini cleanup). This local
path is for offline / no-network probes only.

Defaults intentionally avoid spawning a local inference server (no llama.cpp,
no vLLM, no Gemini):
  - ``mode=fast`` + ``disable_ocr=True`` → pure pdftext text-layer path
  - ``use_llm=False`` → no cloud LLM cleanup

For figures / equations / OCR, use ``--parser marker-modal``.

Install separately (not a corpus-core runtime dep):
    uv tool install 'marker-pdf>=2.0.0'
    corpus ingest --pdf … --parser marker

parser_config keys:
    mode: str               ``fast`` (default) or ``balanced`` (needs VLM server).
    disable_ocr: bool       Skip all VLM calls (default: True).
    use_llm: bool           Gemini cleanup (default: False locally).
    extract_images: bool    Write figure crops (default: True).
    chunk_pages: int        Optional page chunking (default: 0 = whole PDF).
    llm_service / gemini_model_name: only used when use_llm=True.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from . import ExtractResult
from ._common import config_md5

_DEFAULT_CONFIG = {
    "mode": "fast",
    "disable_ocr": True,
    "use_llm": False,
    "extract_images": True,
    "chunk_pages": 0,
    "llm_service": "marker.services.gemini.GoogleGeminiService",
    "gemini_model_name": "gemini-3.8-flash",
}


def _find_marker_bin() -> str:
    candidates = [
        os.environ.get("CORPUS_MARKER_BIN", ""),
        str(Path.home() / ".local/share/uv/tools/marker-pdf/bin/marker_single"),
        str(Path.home() / ".local/bin/marker_single"),
        shutil.which("marker_single") or "",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise RuntimeError(
        "marker_single not found. Install with: uv tool install 'marker-pdf>=2.0.0'"
    )


def _marker_version(bin_path: str) -> str:
    try:
        from importlib.metadata import version
        # Prefer package metadata from the tool venv when resolvable.
        venv_python = Path(bin_path).parent.parent / "bin" / "python"
        if venv_python.exists():
            out = subprocess.check_output(
                [str(venv_python), "-c",
                 "from importlib.metadata import version; print(version('marker-pdf'))"],
                text=True, timeout=10,
            ).strip()
            if out:
                return out
        return version("marker-pdf")
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            [bin_path, "--help"], stderr=subprocess.STDOUT, text=True, timeout=30
        )
        m = re.search(r"marker[- ]?(\d+\.\d+\.\d+)", out, re.I)
        if m:
            return m.group(1)
    except Exception:
        pass
    return "unknown"


class MarkerOutputError(RuntimeError):
    """Marker produced missing or corrupt output for part of the document."""


def _pdf_page_count(pdf_path: Path) -> int:
    """Exact page count for chunking; raises rather than guess.

    A guessed count (e.g. regex over raw bytes) undercounts PDFs whose page
    objects sit in compressed object streams, and chunked extraction would then
    silently omit the trailing pages.
    """
    errors: list[str] = []
    try:
        from pypdf import PdfReader  # type: ignore
        return len(PdfReader(str(pdf_path)).pages)
    except Exception as exc:  # noqa: BLE001 — try the second exact counter
        errors.append(f"pypdf: {type(exc).__name__}: {exc}")
    try:
        import pymupdf  # type: ignore
        with pymupdf.open(str(pdf_path)) as doc:
            return doc.page_count
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pymupdf: {type(exc).__name__}: {exc}")
    raise MarkerOutputError(
        f"cannot count pages of {pdf_path.name} for chunked Marker extraction "
        f"({'; '.join(errors)}); rerun with chunk_pages=0"
    )


def _run_chunk(
    bin_path: str,
    pdf_path: Path,
    output_dir: Path,
    cfg_json: Path,
    *,
    mode: str,
    disable_ocr: bool,
    use_llm: bool,
    page_range: Optional[str] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        bin_path,
        str(pdf_path),
        "--output_dir", str(output_dir),
        "--output_format", "markdown",
        "--mode", mode,
        "--config_json", str(cfg_json),
        "--disable_multiprocessing",
    ]
    if disable_ocr:
        cmd.append("--disable_ocr")
    if use_llm:
        cmd.append("--use_llm")
    if page_range:
        cmd += ["--page_range", page_range]
    env = os.environ.copy()
    subprocess.run(cmd, check=True, env=env)


def _stitch(chunk_outputs: list[Path], pdf_stem: str) -> tuple[str, dict, list[Path]]:
    """Stitch per-chunk Marker outputs into (markdown, meta, image_paths)."""
    md_chunks: list[str] = []
    meta_chunks: list[dict] = []
    image_paths: list[Path] = []
    for chunk in chunk_outputs:
        inner = chunk / pdf_stem
        if not inner.is_dir():
            inner = chunk
        md_path = inner / f"{pdf_stem}.md"
        if not md_path.exists():
            cands = list(inner.glob("*.md"))
            if cands:
                md_path = cands[0]
        meta_path = inner / f"{pdf_stem}_meta.json"
        if not meta_path.exists():
            cands = list(inner.glob("*_meta.json"))
            if cands:
                meta_path = cands[0]
        if not md_path.exists():
            # Dropping the chunk would store the remaining pages as the full document.
            raise MarkerOutputError(
                f"Marker wrote no markdown for chunk {chunk.name} of {pdf_stem}"
            )
        md_chunks.append(md_path.read_text(encoding="utf-8", errors="replace"))
        if meta_path.exists():
            try:
                meta_chunks.append(json.loads(meta_path.read_text()))
            except json.JSONDecodeError as exc:
                raise MarkerOutputError(
                    f"Marker metadata for chunk {chunk.name} of {pdf_stem} is "
                    f"corrupt JSON: {exc}"
                ) from exc
        for fig in inner.glob("_page_*.jpeg"):
            image_paths.append(fig)
        for fig in inner.glob("_page_*.png"):
            image_paths.append(fig)

    merged_meta: dict = {"pages": []}
    for m in meta_chunks:
        if isinstance(m.get("pages"), list):
            merged_meta["pages"].extend(m["pages"])
        for k, v in m.items():
            if k == "pages":
                continue
            merged_meta.setdefault(k, v)

    return "\n\n".join(md_chunks), merged_meta, image_paths


def extract(
    pdf_path: Path,
    *,
    parser_config: Optional[dict] = None,
) -> ExtractResult:
    """Run local Marker against `pdf_path` (text-layer default, no VLM)."""
    pdf_path = Path(pdf_path).resolve()
    bin_path = _find_marker_bin()

    cfg = {**_DEFAULT_CONFIG, **(parser_config or {})}
    chunk_pages = int(cfg.pop("chunk_pages", 0))
    mode = str(cfg.pop("mode", "fast") or "fast")
    disable_ocr = bool(cfg.pop("disable_ocr", True))
    use_llm = bool(cfg.get("use_llm", False))

    marker_cfg = {k: v for k, v in cfg.items() if k in {
        "use_llm", "extract_images", "llm_service",
        "gemini_model_name",
        "force_ocr", "redo_inline_math",
    }}

    full_cfg_md5 = config_md5({
        **marker_cfg,
        "mode": mode,
        "disable_ocr": disable_ocr,
        "chunk_pages": chunk_pages,
    })

    with tempfile.TemporaryDirectory(prefix="corpus-marker-") as td:
        td_path = Path(td)
        cfg_path = td_path / "marker_config.json"
        cfg_path.write_text(json.dumps(marker_cfg), encoding="utf-8")

        chunk_outputs: list[Path] = []
        if chunk_pages > 0:
            npages = _pdf_page_count(pdf_path)
            for start in range(0, npages, chunk_pages):
                end = min(start + chunk_pages - 1, npages - 1)
                chunk_dir = td_path / f"chunk_{start:04d}_{end:04d}"
                _run_chunk(
                    bin_path, pdf_path, chunk_dir, cfg_path,
                    mode=mode, disable_ocr=disable_ocr, use_llm=use_llm,
                    page_range=f"{start}-{end}",
                )
                chunk_outputs.append(chunk_dir)
        else:
            single = td_path / "single"
            _run_chunk(
                bin_path, pdf_path, single, cfg_path,
                mode=mode, disable_ocr=disable_ocr, use_llm=use_llm,
                page_range=None,
            )
            chunk_outputs.append(single)

        md, meta, image_paths = _stitch(chunk_outputs, pdf_path.stem)

        staging = Path(tempfile.mkdtemp(prefix="corpus-marker-images-"))
        staged_images: list[str] = []
        for img in image_paths:
            dest = staging / img.name
            shutil.copy2(str(img), str(dest))
            staged_images.append(str(dest))

    ocr_tag = "noocr" if disable_ocr else "ocr"
    parser_id = (
        f"marker@{_marker_version(bin_path)}"
        f"+{mode}+{ocr_tag}"
        f"+{'llm' if use_llm else 'nollm'}"
        f"+cfg-{full_cfg_md5[:8]}"
    )
    return ExtractResult(
        parser_id=parser_id,
        parsed_markdown=md,
        parser_config_md5=full_cfg_md5,
        page_count=len(meta.get("pages") or []) or None,
        char_count=len(md),
        extras={
            "image_paths": staged_images,
            "meta": meta,
            "chunk_pages": chunk_pages,
            "mode": mode,
            "disable_ocr": disable_ocr,
        },
    )
