"""RCS (Relevance-scoring, Chunking, Summarization) for evidence preparation.

PaperQA2 ablation: removing score+summarize step drops accuracy (p<0.001).
Chunks paper text, scores each chunk against a query via Gemini Flash,
returns sorted summaries with relevance scores.
"""

import asyncio
import json
import logging

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

SCORE_MODEL = "gemini-3.8-flash"
# Gemini 3.x counts thought tokens against max_output_tokens and returns empty or
# truncated text when thinking reaches the cap (ai.google.dev/gemini-api/docs/thinking,
# read 2026-09-25). 3.8-flash thinks at "medium" by default. The old 256-token cap
# is the likely reason use_rcs returned "No relevant evidence" on answerable
# questions (2026-08-24, 2026-09-16). Scoring is classification: think "low".
SCORE_THINKING_LEVEL = "low"
SCORE_MAX_OUTPUT_TOKENS = 2048
MAX_CONCURRENT = 5  # Gemini free tier safe


class ScoringError(RuntimeError):
    """A chunk score came back empty or unparsable."""


def chunk_text(text: str, max_chars: int = 3000, overlap: int = 300) -> list[str]:
    """Split text on paragraph boundaries, fallback to sentence boundaries."""
    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + max_chars, len(text))

        if end >= len(text):
            chunks.append(text[start:])
            break

        # Try paragraph boundary (double newline)
        boundary = text.rfind("\n\n", start + max_chars // 2, end)
        if boundary == -1:
            # Try sentence boundary
            for sep in (". ", ".\n", "? ", "! "):
                boundary = text.rfind(sep, start + max_chars // 2, end)
                if boundary != -1:
                    boundary += len(sep) - 1  # Include the punctuation
                    break
        if boundary == -1 or boundary <= start:
            boundary = end  # Hard cut

        chunks.append(text[start:boundary])
        start = max(boundary - overlap, start + 1)

    return chunks


async def _score_one(
    client: genai.Client,
    query: str,
    chunk: str,
    paper_title: str,
    semaphore: asyncio.Semaphore,
) -> dict:
    """Score a single chunk for relevance to the query."""
    prompt = (
        f"Rate how relevant this text excerpt is to the research question.\n\n"
        f"Question: {query}\n\n"
        f"Paper: {paper_title}\n\n"
        f"Excerpt:\n{chunk}\n\n"
        f'Respond with JSON only: {{"summary": "2-3 sentence summary of key content", "relevance": N}}\n'
        f"where relevance is 0 (irrelevant) to 10 (directly answers the question)."
    )

    async with semaphore:
        response = await client.aio.models.generate_content(
            model=SCORE_MODEL,
            contents=prompt,
            # No temperature: Google advises leaving sampling parameters at their
            # defaults on all Gemini 3.x models.
            config=types.GenerateContentConfig(
                max_output_tokens=SCORE_MAX_OUTPUT_TOKENS,
                response_mime_type="application/json",
                thinking_config=types.ThinkingConfig(thinking_level=SCORE_THINKING_LEVEL),
            ),
        )

    # An empty or unparsable reply is a failed score, not relevance 0.
    try:
        result = json.loads(response.text or "")
        return {
            "summary": result.get("summary", ""),
            "relevance": float(result.get("relevance", 0)),
        }
    except (json.JSONDecodeError, AttributeError, TypeError, ValueError) as e:
        raise ScoringError(f"empty or unparsable score for {paper_title!r}") from e


async def score_chunks(
    client: genai.Client,
    query: str,
    chunks: list[str],
    paper_id: str,
    paper_title: str,
    semaphore: asyncio.Semaphore,
) -> list[dict]:
    """Score all chunks for a single paper concurrently."""
    tasks = [
        _score_one(client, query, chunk, paper_title, semaphore)
        for chunk in chunks
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    scored = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.warning("Chunk scoring failed for %s chunk %d: %s", paper_id, i, result)
            continue
        scored.append({
            "summary": result["summary"],
            "relevance": result["relevance"],
            "paper_id": paper_id,
            "paper_title": paper_title,
            "chunk_index": i,
        })

    return scored


async def prepare_evidence_async(
    query: str,
    papers: list[dict],
    min_score: float = 3.0,
) -> dict:
    """Chunk, score, and sort evidence from multiple papers.

    Returns {"evidence": chunks with summaries and relevance scores, sorted by
    relevance, "chunks_scored": int, "chunks_failed": int}. Failed chunks are
    ones whose score call raised or came back empty or unparsable.
    """
    client = genai.Client()
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    all_scored: list[dict] = []
    chunks_failed = 0

    for paper in papers:
        text = paper.get("full_text", "")
        if not text:
            continue

        paper_id = paper.get("paper_id", "unknown")
        paper_title = paper.get("title", "Untitled")

        chunks = chunk_text(text)
        scored = await score_chunks(
            client, query, chunks, paper_id, paper_title, semaphore,
        )
        all_scored.extend(scored)
        chunks_failed += len(chunks) - len(scored)

    # Filter by min_score and sort by relevance (descending)
    filtered = [s for s in all_scored if s["relevance"] >= min_score]
    filtered.sort(key=lambda s: s["relevance"], reverse=True)

    return {
        "evidence": filtered,
        "chunks_scored": len(all_scored),
        "chunks_failed": chunks_failed,
    }
