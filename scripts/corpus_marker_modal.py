"""Marker 2 on Modal — GPU PDF → markdown with LLM cleanup (GPT-6 Luna via OpenRouter).

Marker 2 (surya-ocr≥0.22) serves its VLM through vLLM. The stock backend
spawns `docker run vllm/vllm-openai…`, which Modal containers cannot do.
Instead we start the OpenAI-compatible vLLM server as a sibling process in
the same container and point Marker at it with SURYA_INFERENCE_URL.

Defaults (operator 2026-07-21):
  - marker-pdf ≥2.0, --mode balanced
  - --use_llm with GPT-6 Luna via OpenRouter (since 2026-10-20; key from the
    openrouter-api-key secret). Gemini 3.8 Flash stays available with
    parser_config llm_service=marker.services.gemini.GoogleGeminiService; its
    key was dead until 2026-10-14 and hit the monthly spend cap 2026-10-20.
    llm_errors in the result is the check.
  - L4 GPU (24 GB — T4 16 GB is tight for surya-ocr-2)

Cost model (measured 2026-09-23, corpus-marker v4, 41-page PDF):
  - L4 ≈ $0.80/hr. Cold (post-deploy or after scaledown, vLLM boot dominates):
    419s wall ≈ $0.093/PDF. Warm (same container, vLLM already up): 84.5s
    wall ≈ $0.019/PDF.
  - scaledown_window=180 keeps the vLLM server warm across batch ingests
  - min_containers=0 → idle cost = $0

Deploy:
  modal secret create gemini-api-key GEMINI_API_KEY="$GEMINI_API_KEY_METERED" --force
  uv run --with modal modal deploy scripts/corpus_marker_modal.py

Use through research-mcp / corpus-core ingest with parser marker-modal.
"""
from __future__ import annotations

import modal


_VLLM_PORT = 8000
_SURYA_MODEL = "datalab-to/surya-ocr-2"

# vllm+marker joint pip resolve blows past pip's depth limit on Modal's
# builder. Use uv with pinned versions (same pins surya 0.22 documents).
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "libgl1",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender1",
        "fonts-liberation",
        "ghostscript",
        # weasyprint runtime — HTML-served OA papers (eLife/PMC/Frontiers)
        "libpango-1.0-0",
        "libpangocairo-1.0-0",
        "libgdk-pixbuf-2.0-0",
        "libcairo2",
        "libffi-dev",
        "shared-mime-info",
    )
    .pip_install("uv")
    # surya-ocr==0.22.1 pins opencv-python-headless==4.11.0.86; vllm==0.20.1
    # wants >=4.13. Override to 4.13 — headless API is stable enough for both.
    .run_commands(
        "printf 'opencv-python-headless==4.13.0.90\\n' > /tmp/uv-overrides.txt && "
        "uv pip install --system --compile-bytecode "
        "--override /tmp/uv-overrides.txt "
        "'marker-pdf==2.0.0' 'vllm==0.20.1' "
        "'pypdf>=4.0' 'google-genai>=1.0' weasyprint huggingface_hub",
    )
    .env({
        "TORCH_DEVICE": "cuda",
        "HF_HOME": "/root/.cache/huggingface",
        # Marker 2 attaches to our sibling vLLM; never try docker spawn.
        "SURYA_INFERENCE_BACKEND": "vllm",
        "SURYA_INFERENCE_URL": f"http://127.0.0.1:{_VLLM_PORT}/v1",
        "SURYA_INFERENCE_KEEP_ALIVE": "1",
        "VLLM_GPU_TYPE": "l4",
        "VLLM_DTYPE": "bfloat16",
        "VLLM_GPUS": "0",
    })
    # Pre-bake HF weights so cold containers skip the multi-GB download.
    .run_commands(
        f"python -c \"from huggingface_hub import snapshot_download; "
        f"snapshot_download('{_SURYA_MODEL}'); "
        f"snapshot_download('datalab-to/surya_layout2')\"",
    )
)

app = modal.App(
    "corpus-marker",
    image=image,
    secrets=[modal.Secret.from_name("gemini-api-key"), modal.Secret.from_name("openrouter-api-key")],
)


def _ensure_vllm_server() -> None:
    """Start OpenAI-compatible vLLM for surya-ocr-2 once per container."""
    import os
    import socket
    import subprocess
    import time
    import urllib.error
    import urllib.request

    # Already up (warm container reuse).
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{_VLLM_PORT}/health", timeout=2
        ) as resp:
            if resp.status == 200:
                return
    except (urllib.error.URLError, TimeoutError, OSError):
        pass

    # Port taken by a half-dead prior spawn — fail loud.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", _VLLM_PORT)) == 0:
            raise RuntimeError(
                f"port {_VLLM_PORT} is open but /health failed — "
                "refusing to start a second vLLM"
            )

    # Match surya's docker spawn knobs for L4 (24 GB baseline).
    cmd = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", _SURYA_MODEL,
        "--host", "127.0.0.1",
        "--port", str(_VLLM_PORT),
        "--dtype", "bfloat16",
        "--max-model-len", "18000",
        "--max-num-seqs", "32",
        "--max-num-batched-tokens", "8192",
        "--gpu-memory-utilization", "0.85",
        "--enable-prefix-caching",
        "--served-model-name", _SURYA_MODEL,
        "--mm-processor-kwargs",
        '{"min_pixels": 3136, "max_pixels": 6291456}',
    ]
    log_path = "/tmp/vllm-server.log"
    log_f = open(log_path, "w")  # noqa: SIM115 — lives for container lifetime
    proc = subprocess.Popen(
        cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True
    )

    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.flush()
            tail = open(log_path).read()[-2000:]
            raise RuntimeError(f"vLLM exited early (code={proc.returncode}): {tail}")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{_VLLM_PORT}/health", timeout=2
            ) as resp:
                if resp.status == 200:
                    os.environ["SURYA_INFERENCE_URL"] = (
                        f"http://127.0.0.1:{_VLLM_PORT}/v1"
                    )
                    os.environ["SURYA_INFERENCE_BACKEND"] = "vllm"
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(2)

    proc.kill()
    raise RuntimeError(f"vLLM failed to become healthy within 600s; see {log_path}")


@app.function(
    gpu="L4",
    timeout=1200,
    scaledown_window=180,
    memory=16384,
    cpu=4,
)
def extract_pdf(pdf_bytes: bytes, parser_config: dict | None = None) -> dict:
    """Run Marker 2 (balanced + Gemini cleanup) on `pdf_bytes`.

    Returns:
        {
          "ok": True,
          "markdown": str,
          "parsed_zip_b64": str,
          "parser_id": str,          # marker-modal@<v>+balanced+gemini-…+cfg-<md5>
          "parser_config_md5": str,
          "page_count": int,
          "char_count": int,
          "image_count": int,
          "marker_version": str,
        }
    On failure:
        {"ok": False, "error": str, "stage": "vllm"|"convert"|"stitch"}
    """
    import base64
    import hashlib
    import io
    import json
    import os
    import re
    import subprocess
    import tempfile
    import zipfile
    from pathlib import Path

    parser_config = dict(parser_config or {})
    input_index = parser_config.pop("_batch_index", None)
    page_range = parser_config.pop("page_range", None)

    try:
        _ensure_vllm_server()
    except Exception as exc:
        return {"ok": False, "stage": "vllm", "error": str(exc)[-2000:],
                "input_index": input_index}

    cfg = {
        "use_llm": True,
        "extract_images": True,
        "mode": "balanced",
        # GPT-6 Luna via OpenRouter (operator 2026-10-20, after the Gemini key hit its
        # monthly spend cap): $0.10/$0.50 per M tokens against Gemini 3.8 Flash's
        # $0.825/$4.125. Marker swallows API errors and falls back to the non-LLM
        # parse, so llm_errors below is the only signal.
        "llm_service": "marker.services.openai.OpenAIService",
        "openai_model": "openai/gpt-6-luna",
        "openai_base_url": "https://openrouter.ai/api/v1",
        "force_ocr": False,
        "redo_inline_math": False,
        **parser_config,
    }
    if "gemini" in str(cfg.get("llm_service", "")).lower():
        # Gemini on request: Flash 3, never 2.5 (operator policy). Zero thinking
        # tokens — measured no table-cell fidelity loss on marker 1.10; Marker
        # 2.0.0's GoogleGeminiService exposes only thinking_budget (read
        # ai.google.dev/gemini-api/docs/gemini-3, 2026-09-25).
        cfg.setdefault("gemini_model_name", "gemini-3.8-flash")
        cfg.setdefault("thinking_budget", 0)
        for k in ("openai_model", "openai_base_url"):
            if k not in parser_config:
                cfg.pop(k, None)

    if not os.environ.get("GOOGLE_API_KEY") and os.environ.get("GEMINI_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

    mode = cfg.pop("mode", "balanced") or "balanced"
    cfg_keys = {
        k: v for k, v in cfg.items()
        if k in {
            "use_llm", "extract_images", "llm_service", "gemini_model_name",
            "force_ocr", "redo_inline_math", "thinking_budget",
            "openai_model", "openai_base_url", "openai_image_format",
        }
    }
    # Fold mode into the addressed config hash so balanced≠fast parses diverge.
    cfg_md5 = hashlib.md5(
        json.dumps({**cfg_keys, "mode": mode}, sort_keys=True).encode()
    ).hexdigest()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        pdf_path = td_path / "input.pdf"
        pdf_path.write_bytes(pdf_bytes)

        cfg_path = td_path / "marker_config.json"
        run_cfg = dict(cfg_keys)
        # OpenAI-compatible service (e.g. GPT-6 Luna via OpenRouter): the key comes from
        # the Modal secret and stays out of cfg_md5 and the parser id.
        if "openai" in str(run_cfg.get("llm_service", "")).lower():
            key_var = "OPENROUTER_API_KEY" if "openrouter" in str(run_cfg.get("openai_base_url", "")) else "OPENAI_API_KEY"
            run_cfg["openai_api_key"] = os.environ.get(key_var)
        cfg_path.write_text(json.dumps(run_cfg))

        out_dir = td_path / "out"
        out_dir.mkdir()

        cmd = [
            "marker_single",
            str(pdf_path),
            "--output_dir", str(out_dir),
            "--output_format", "markdown",
            "--mode", mode,
            "--config_json", str(cfg_path),
            "--disable_multiprocessing",
            "--disable_tqdm",
        ]
        if cfg_keys.get("use_llm"):
            cmd.append("--use_llm")
            # Marker 2.0.0 reads llm_service only from the CLI flag (ConfigParser.get_llm_service),
            # never from --config_json; without the flag it silently falls back to Gemini.
            if cfg_keys.get("llm_service"):
                cmd += ["--llm_service", str(cfg_keys["llm_service"])]
        if page_range:
            cmd += ["--page_range", str(page_range)]

        try:
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=1100)
        except subprocess.CalledProcessError as exc:
            return {
                "ok": False, "stage": "convert",
                "error": (exc.stderr or exc.stdout or str(exc))[-2000:],
                "input_index": input_index,
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False, "stage": "convert",
                "error": "marker timeout (1100s)",
                "input_index": input_index,
            }

        inner = out_dir / pdf_path.stem
        if not inner.is_dir():
            inner = out_dir
        md_candidates = list(inner.glob("*.md"))
        if not md_candidates:
            return {
                "ok": False, "stage": "stitch",
                "error": "marker produced no markdown",
                "input_index": input_index,
            }
        md = md_candidates[0].read_text(encoding="utf-8", errors="replace")

        # Marker logs failed LLM calls (APIError, final JSONDecodeError, other
        # exceptions) and returns {} for that block, keeping the non-LLM text.
        llm_error_lines = [
            line for line in (proc.stderr or "").splitlines()
            if re.search(LLM_ERROR_PATTERN, line)
        ]

        meta: dict = {}
        meta_cands = list(inner.glob("*_meta.json"))
        if meta_cands:
            try:
                meta = json.loads(meta_cands[0].read_text())
            except json.JSONDecodeError:
                meta = {}

        zip_buf = io.BytesIO()
        image_count = 0
        with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in inner.rglob("*"):
                if f.is_file():
                    arcname = f.relative_to(inner).as_posix()
                    zf.write(f, arcname=arcname)
                    if re.search(r"_page_.*\.(jpe?g|png)$", f.name, re.IGNORECASE):
                        image_count += 1

    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            marker_version = version("marker-pdf")
        except PackageNotFoundError:
            marker_version = "unknown"
    except ImportError:
        marker_version = "unknown"

    if not cfg.get("use_llm"):
        gemini = "nollm"
    elif "openai" in str(cfg.get("llm_service", "")).lower():
        gemini = str(cfg.get("openai_model", "unknown")).split("/")[-1].replace(".", "_")
    else:
        gemini = cfg.get("gemini_model_name", "unknown").replace(".", "_")
    parser_id = (
        f"marker-modal@{marker_version}"
        f"+{mode}+{gemini}+cfg-{cfg_md5[:8]}"
    )

    return {
        "ok": True,
        "input_index": input_index,
        "pdf_sha256": hashlib.sha256(pdf_bytes).hexdigest(),
        "markdown": md,
        "parsed_zip_b64": base64.b64encode(zip_buf.getvalue()).decode("ascii"),
        "parser_id": parser_id,
        "parser_config_md5": cfg_md5,
        "page_count": len(meta.get("pages") or []) or None,
        "char_count": len(md),
        "image_count": image_count,
        "marker_version": marker_version,
        "meta": meta,
        "llm_errors": len(llm_error_lines),
        "llm_error_sample": llm_error_lines[:3],
        # A use_llm parse that made no LLM request is a silent non-LLM parse.
        "llm_request_count": _llm_requests(meta),
        "stderr_tail": (proc.stderr or "")[-3000:],
    }


# Marker's failed-LLM-call log lines. "inference failed" is the OpenAI service's form
# (OpenRouter 402, key out of credits, 2026-10-20); before it was matched, every call
# failed while llm_errors read 0.
LLM_ERROR_PATTERN = (
    r"APIError|JSONDecodeError: .*Giving up|\bException: |inference failed|"
    r"LLM did not return a valid response"
)


def _llm_requests(meta: dict) -> int:
    return sum(
        int((page.get("block_metadata") or {}).get("llm_request_count") or 0)
        for page in meta.get("page_stats") or []
    )


@app.local_entrypoint()
def smoke(pdf: str | None = None):
    """Smoke-test the deployed function on a single PDF.

    Usage:
        modal run scripts/corpus_marker_modal.py --pdf ~/Projects/corpus/<id>/paper.pdf
    """
    from pathlib import Path
    if pdf is None:
        pdf = str(Path.home() / "Projects/corpus/doi_10_1101_2026_04_10_26350624/paper.pdf")
    pdf_path = Path(pdf)
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    print(f"smoke test: {pdf_path}")
    result = extract_pdf.remote(pdf_path.read_bytes())
    if not result["ok"]:
        raise SystemExit(f"FAILED at {result['stage']}: {result['error']}")
    print(f"  parser_id:    {result['parser_id']}")
    print(f"  page_count:   {result['page_count']}")
    print(f"  char_count:   {result['char_count']}")
    print(f"  image_count:  {result['image_count']}")
    print(f"  llm_errors:   {result['llm_errors']} {result['llm_error_sample']}")
    print(f"  markdown[:200]: {result['markdown'][:200]!r}")
