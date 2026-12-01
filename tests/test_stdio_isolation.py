"""stdout is the JSON-RPC channel: tool-code print() must never reach it."""
import json
import subprocess
import sys
import time

import pymupdf as fitz
import pytest

LAUNCH = """
import sys
from research_mcp import server
if {isolate}:
    server.main()
else:  # positive control: the server without the stdout guard
    server._load_home_env = lambda: None
    server.create_mcp().run()
    sys.stdout.flush()
"""


def _drive(tmp_path, isolate):
    pdf = tmp_path / "doc.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "hello")
    doc.save(pdf)
    (tmp_path / "corpus").mkdir()
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONUNBUFFERED": "1",  # deterministic interleave; buffered prints corrupt later
        "HOME": str(tmp_path),
        "CORPUS_ROOT": str(tmp_path / "corpus"),
        "RESEARCH_MCP_DATA": str(tmp_path / "data"),
        "SELVE_ROOT": str(tmp_path / "selve"),
    }
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2024-11-05", "capabilities": {},
            "clientInfo": {"name": "t", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        # corpus_ingest -> ingest_pdf prints "✓ ... ingested" on stdout
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "corpus_ingest",
            "arguments": {"pdf_path": str(pdf), "skip_parse": True, "doi": "10.1/x"}}},
    ]
    proc = subprocess.Popen(
        [sys.executable, "-c", LAUNCH.format(isolate=isolate)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env,
    )
    try:
        proc.stdin.write("".join(json.dumps(m) + "\n" for m in msgs))
        proc.stdin.flush()
        time.sleep(8)  # keep stdin open until the tool call has answered
    finally:
        proc.stdin.close(); proc.stdin = None
        try:
            out, err = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def _bad_lines(stdout):
    bad = []
    for line in stdout.splitlines():
        try:
            assert json.loads(line)["jsonrpc"] == "2.0"
        except Exception:
            bad.append(line)
    return bad


def test_tool_prints_do_not_corrupt_stdout(tmp_path):
    proc = _drive(tmp_path, isolate=True)
    assert _bad_lines(proc.stdout) == []
    ids = [json.loads(line).get("id") for line in proc.stdout.splitlines()]
    assert 2 in ids  # the tool call actually answered
    assert "ingested" in proc.stderr  # the print went to stderr


def test_control_unguarded_server_corrupts_stdout(tmp_path):
    proc = _drive(tmp_path, isolate=False)
    assert any("ingested" in line for line in _bad_lines(proc.stdout))


