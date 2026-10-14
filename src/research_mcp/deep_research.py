"""Gemini Deep Research — autonomous multi-step web research via Interactions API."""

import asyncio
import logging
import time

from google import genai

from . import gemini

logger = logging.getLogger(__name__)

# Current agents per ai.google.dev/gemini-api/docs/deep-research (read 2026-09-25):
# standard ~$1-3 a task, Max ~$3-7; the 12-2025 pro preview is the old generation.
AGENT = "deep-research-preview-04-2026"
AGENT_MAX = "deep-research-max-preview-04-2026"
POLL_INTERVAL = 10  # seconds between status checks
# Research runs up to 60 minutes and "most tasks should complete within 20".
DEFAULT_TIMEOUT = 1200


def _extract_from_steps(steps) -> dict:
    """Pull report text, citations, thinking summaries and step errors from an Interaction.

    google-genai 2.x restructured the response: the flat 1.x `interaction.outputs`
    (items with .type/.text/.annotations) became `interaction.steps` — a union
    discriminated by `.type`. Report text + citations now live inside
    ModelOutputStep.content[] → TextContent(.text, .annotations); thinking is
    ThoughtStep.summary (a list of content items); a ModelOutputStep may carry
    an `.error` Status. getattr keeps a schema tweak from crashing, and the
    caller turns an empty report into a visible failure via _report_failure.
    """
    report_parts: list[str] = []
    citations: list[dict] = []
    thinking_parts: list[str] = []
    step_errors: list[str] = []
    step_types: list[str] = []
    for step in steps or []:
        stype = getattr(step, "type", None)
        step_types.append(str(stype))
        if stype == "model_output":
            err = getattr(step, "error", None)
            if err:
                step_errors.append(getattr(err, "message", None) or str(err))
            for part in getattr(step, "content", None) or []:
                if getattr(part, "type", None) != "text":
                    continue
                report_parts.append(getattr(part, "text", "") or "")
                for ann in getattr(part, "annotations", None) or []:
                    url = (getattr(ann, "url", None) or getattr(ann, "uri", None)
                           or getattr(ann, "source", None))
                    if url:
                        citations.append({
                            "url": url,
                            "start": getattr(ann, "start_index", None),
                            "end": getattr(ann, "end_index", None),
                        })
        elif stype == "thought":
            summary = getattr(step, "summary", None)
            if isinstance(summary, str):
                thinking_parts.append(summary)
            elif summary:
                text = "\n".join(t for t in (getattr(s, "text", None) for s in summary) if t)
                if text:
                    thinking_parts.append(text)
    return {
        "report": "\n".join(report_parts),
        "citations": _dedupe_citations(citations),
        "thinking": thinking_parts,
        "step_errors": step_errors,
        "step_types": step_types,
    }


def _report_failure(interaction_id: str, extracted: dict) -> dict | None:
    """A completed interaction whose report came out empty is a failure, not a result.

    Returns the error payload (status "empty_report") or None when there is text.
    Empty means the response shape did not match _extract_from_steps or the agent
    produced no text; either way the caller must not read it as finished research.
    """
    if extracted["report"].strip():
        return None
    detail = f"step types seen: {sorted(set(extracted['step_types'])) or 'none'}"
    if extracted["step_errors"]:
        detail += f"; step errors: {extracted['step_errors']}"
    return {
        "status": "empty_report",
        "interaction_status": "completed",
        "interaction_id": interaction_id,
        "error": ("Interaction completed but no report text was extracted "
                  f"({detail}). The response schema may have changed; this is a "
                  "tool failure, not an empty finding."),
    }


def _dedupe_citations(citations: list[dict]) -> list[dict]:
    seen, unique = set(), []
    for c in citations:
        if c["url"] not in seen:
            seen.add(c["url"])
            unique.append(c)
    return unique


async def run_deep_research(
    query: str,
    *,
    timeout: int = DEFAULT_TIMEOUT,
    thinking_summaries: bool = True,
    use_max: bool = False,
) -> dict:
    """Run autonomous deep research and poll until completion.

    Args:
        query: Research question or topic.
        timeout: Max seconds to wait (default 1200). Deep Research can take up to 60min;
            on timeout the job keeps running and its interaction_id is returned.
        thinking_summaries: Include thinking summaries in output.
        use_max: Use the Max agent (more searches, ~$3-7 instead of ~$1-3).

    Returns:
        dict with report text, citations, status, and timing.
    """
    client = gemini.client()
    t0 = time.monotonic()

    # Build config
    kwargs: dict = {
        "agent": AGENT_MAX if use_max else AGENT,
        "input": query,
        "background": True,
        "store": True,
    }
    if thinking_summaries:
        kwargs["agent_config"] = {"type": "deep-research", "thinking_summaries": "auto"}

    logger.info("Deep Research: starting interaction for %r", query[:100])
    interaction = await client.aio.interactions.create(**kwargs)
    interaction_id = interaction.id
    logger.info("Deep Research: interaction %s created (status=%s)", interaction_id, interaction.status)

    # Poll until terminal state
    terminal = {"completed", "failed", "cancelled", "incomplete"}
    while interaction.status not in terminal:
        elapsed = time.monotonic() - t0
        if elapsed > timeout:
            # Leave the job running: it is already paid for, and cancelling made
            # get_deep_research_status useless on exactly the long jobs it exists for.
            return {
                "status": "running",
                "interaction_id": interaction_id,
                "elapsed_seconds": round(elapsed),
                "note": (f"Still running after {timeout}s. Call get_deep_research_status "
                         "with this interaction_id to collect the report."),
            }
        await asyncio.sleep(POLL_INTERVAL)
        interaction = await client.aio.interactions.get(interaction_id)
        logger.debug("Deep Research: %s status=%s (%.0fs)", interaction_id, interaction.status, elapsed)

    elapsed = round(time.monotonic() - t0)

    if interaction.status != "completed":
        return {
            "status": interaction.status,
            "interaction_id": interaction_id,
            "elapsed_seconds": elapsed,
            "error": f"Research ended with status: {interaction.status}",
        }

    # Extract text and citations from steps (google-genai 2.x response shape)
    extracted = _extract_from_steps(getattr(interaction, "steps", None))
    failure = _report_failure(interaction_id, extracted)
    if failure:
        return {**failure, "elapsed_seconds": elapsed}
    report = extracted["report"]
    unique_citations = extracted["citations"]
    thinking_parts = extracted["thinking"]

    # Usage stats
    usage = {}
    if interaction.usage:
        u = interaction.usage
        for field in ("input_tokens", "output_tokens", "total_tokens", "cached_tokens"):
            if hasattr(u, field):
                val = getattr(u, field)
                if val is not None:
                    usage[field] = val

    result = {
        "status": "completed",
        "interaction_id": interaction_id,
        "elapsed_seconds": elapsed,
        "report": report,
        "report_chars": len(report),
        "citations": unique_citations,
        "citation_count": len(unique_citations),
        "usage": usage,
    }

    if thinking_parts:
        result["thinking_summary"] = "\n".join(thinking_parts)
    if extracted["step_errors"]:
        # Text came back, but a model_output step also reported an error: the
        # report may be partial.
        result["step_errors"] = extracted["step_errors"]

    return result


async def get_deep_research(interaction_id: str) -> dict:
    """Check status / retrieve results of a previously started deep research."""
    client = gemini.client()
    interaction = await client.aio.interactions.get(interaction_id)

    result = {
        "status": interaction.status,
        "interaction_id": interaction_id,
    }

    if interaction.status == "completed":
        extracted = _extract_from_steps(getattr(interaction, "steps", None))
        failure = _report_failure(interaction_id, extracted)
        if failure:
            return failure
        result["report"] = extracted["report"]
        result["report_chars"] = len(extracted["report"])
        result["citations"] = extracted["citations"]
        if extracted["step_errors"]:
            result["step_errors"] = extracted["step_errors"]

    return result
