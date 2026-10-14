"""Claude calls through the llmx subscription transport.

The synthesis tools (ask_papers, prepare_evidence, extract_table) used Gemini, which
needs GEMINI_API_KEY; under the 2026-07-14..10-14 critique-only key policy that key was
absent here, so every call failed with "No API key was provided". Claude through
`llmx chat --subscription` bills the plan, not an API key.

llmx is not importable from this venv, so we shell out. subprocess.run(timeout=) can
hang forever: on expiry it kills llmx and then blocks draining a pipe the claude-CLI
grandchild still holds (llmx-guide footgun 8). Run in a new session and kill the
whole process group instead.
"""

import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

MODEL = os.environ.get("RESEARCH_LLM_MODEL", "claude-opus-5-5")
# Opus 5.5 research quality collapses at low effort (model-guide, 2026-09-22):
# classification and extraction run at medium, synthesis at high.
EFFORT_CLASSIFY = "medium"
EFFORT_SYNTHESIS = "high"
DEFAULT_TIMEOUT = 600

# llmx prefixes the -o file with a "[HH:MM] " timestamp.
_TIMESTAMP = re.compile(r"^\[\d{2}:\d{2}\] ")
_FENCE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```\s*$", re.S)


class LLMError(RuntimeError):
    """llmx exited nonzero, timed out, or wrote nothing."""

    def __init__(self, message: str, exit_code: int | None = None):
        super().__init__(message)
        self.exit_code = exit_code

    @property
    def retryable(self) -> bool:
        # Exit 6 is an exhausted plan or billing limit; retrying cannot help.
        return self.exit_code not in (6,)


def _llmx() -> str:
    path = shutil.which("llmx") or str(Path.home() / ".local/bin/llmx")
    if not Path(path).exists():
        raise LLMError("llmx not found on PATH or at ~/.local/bin/llmx")
    return path


def complete(
    prompt: str,
    *,
    system: str | None = None,
    context: str | None = None,
    model: str | None = None,
    effort: str = EFFORT_CLASSIFY,
    timeout: int = DEFAULT_TIMEOUT,
) -> str:
    """Return Claude's reply to `prompt`, with `context` passed as a file."""
    with tempfile.TemporaryDirectory(prefix="research-llm-") as tmp:
        out = Path(tmp) / "out.md"
        cmd = [
            _llmx(), "chat", "--subscription",
            "-m", model or MODEL, "-e", effort,
            "--timeout", str(timeout), "-o", str(out),
        ]
        if system:
            cmd += ["-s", system]
        if context:
            ctx = Path(tmp) / "context.md"
            ctx.write_text(context)
            cmd += ["-f", str(ctx)]
        cmd.append(prompt)

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL, text=True, start_new_session=True,
        )
        try:
            _, stderr = proc.communicate(timeout=timeout + 60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            raise LLMError(f"llmx timed out after {timeout + 60}s")

        if proc.returncode != 0:
            tail = (stderr or "").strip()[-500:]
            raise LLMError(f"llmx exited {proc.returncode}: {tail}", proc.returncode)
        text = out.read_text() if out.exists() else ""
        text = _TIMESTAMP.sub("", text, count=1).strip()
        if not text:
            raise LLMError("llmx exited 0 but wrote no output")
        return text


async def complete_async(prompt: str, **kwargs) -> str:
    return await asyncio.to_thread(complete, prompt, **kwargs)


def parse_json(text: str):
    """Parse a JSON reply, tolerating a code fence or prose around one value."""
    text = text.strip()
    m = _FENCE.match(text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        raise ValueError("no JSON value in reply")
    start = min(starts)
    closer = "}" if text[start] == "{" else "]"
    end = text.rfind(closer)
    if end <= start:
        raise ValueError("unterminated JSON value in reply")
    return json.loads(text[start:end + 1])
