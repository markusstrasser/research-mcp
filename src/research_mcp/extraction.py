"""Structured extraction tables — Elicit-style column-based extraction across papers."""

import asyncio
import logging

from research_mcp import llm

logger = logging.getLogger(__name__)

MAX_CONCURRENT = 4
EXTRACT_TIMEOUT = 900
# Fields such as effect sizes sit in results tables past the first 30k characters;
# 150k characters (~37k tokens) covers a typical paper's full text.
MAX_TEXT_CHARS = 150_000

COLUMN_PRESETS = {
    "clinical": [
        {"name": "sample_size", "prompt": "Total sample size (N)"},
        {"name": "study_design", "prompt": "Study design (RCT, cohort, case-control, etc.)"},
        {"name": "population", "prompt": "Study population description"},
        {"name": "main_finding", "prompt": "Primary finding or conclusion"},
        {"name": "effect_size", "prompt": "Effect size with confidence interval if reported"},
    ],
}


async def _extract_one(
    paper: dict,
    columns: list[dict],
    semaphore: asyncio.Semaphore,
) -> dict:
    """Extract columns from a single paper."""
    paper_id = paper.get("paper_id", "unknown")
    title = paper.get("title", "Untitled")

    full = paper.get("full_text") or ""
    text = full[:MAX_TEXT_CHARS]
    if not text.strip():
        return {"paper_id": paper_id, "title": title, "error": "no text available"}

    col_spec = "\n".join(f'- "{c["name"]}": {c["prompt"]}' for c in columns)
    prompt = (
        f"Extract the following fields from the paper in the attached file.\n\n"
        f"Paper: {title}\n\n"
        f"Fields to extract:\n{col_spec}\n\n"
        f'Return one JSON object with these fields. Use "N/A" if not found. '
        f"Be precise — quote numbers exactly."
    )

    async with semaphore:
        reply = await llm.complete_async(
            prompt, system="Reply with JSON only.", context=text,
            effort=llm.EFFORT_CLASSIFY, timeout=EXTRACT_TIMEOUT,
        )

    # An empty or unparsable reply is an extraction failure, not a row of missing fields.
    try:
        extracted = llm.parse_json(reply)
    except ValueError:
        extracted = None
    if not isinstance(extracted, dict):
        extracted = {"error": "empty or unparsable extraction output"}

    row = {"paper_id": paper_id, "title": title, **extracted}
    if len(full) > MAX_TEXT_CHARS:
        row["text_truncated_at"] = MAX_TEXT_CHARS
    return row


async def extract_table_async(
    papers: list[dict],
    columns: list[dict],
) -> list[dict]:
    """Extract structured columns from multiple papers concurrently."""
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    results = await asyncio.gather(
        *(_extract_one(paper, columns, semaphore) for paper in papers),
        return_exceptions=True,
    )

    rows = []
    for paper, r in zip(papers, results):
        if isinstance(r, Exception):
            # A failed call is a row with an error, never a silently missing paper.
            logger.warning("Extraction failed: %s", r)
            r = {"paper_id": paper.get("paper_id", "unknown"),
                 "title": paper.get("title", "Untitled"), "error": str(r)}
        rows.append(r)
    return rows
