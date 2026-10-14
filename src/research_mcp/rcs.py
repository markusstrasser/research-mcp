"""RCS (Relevance-scoring, Chunking, Summarization) for evidence preparation.

PaperQA2 ablation: removing score+summarize step drops accuracy (p<0.001).
Chunks paper text, scores the chunks against a query with Claude (llmx
subscription, several chunks per call), returns sorted summaries with relevance
scores.
"""

import asyncio
import logging

from research_mcp import llm

logger = logging.getLogger(__name__)

# One subscription call scores a batch of chunks; each call costs seconds of
# CLI start-up, so per-chunk calls would dominate the wall time.
CHUNKS_PER_CALL = 8
MAX_CONCURRENT = 4
SCORE_TIMEOUT = 600


class ScoringError(RuntimeError):
    """A chunk score came back missing or unparsable."""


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


async def _score_batch(
    query: str,
    batch: list[tuple[int, str]],
    paper_title: str,
    semaphore: asyncio.Semaphore,
) -> dict[int, dict]:
    """Score a batch of (index, chunk) pairs; returns {index: {summary, relevance}}.

    Indices the reply omits or garbles are absent from the result: a missing
    score is a failure, never relevance 0. So is a missing or empty summary —
    synthesis (cag.ask_corpus_rcs) reads only the summary, so a scored chunk
    without one would enter the evidence with no content.
    """
    excerpts = "\n\n".join(f"<excerpt i={i}>\n{chunk}\n</excerpt>" for i, chunk in batch)
    prompt = (
        "Rate how relevant each excerpt is to the research question.\n\n"
        f"Question: {query}\n\n"
        f"Paper: {paper_title}\n\n"
        f"{excerpts}\n\n"
        "Respond with a JSON array only, one object per excerpt: "
        '[{"i": <excerpt i>, "summary": "2-3 sentence summary of key content", '
        '"relevance": N}] where relevance is 0 (irrelevant) to 10 (directly answers '
        "the question). Keep numbers exactly as the excerpt gives them."
    )
    async with semaphore:
        reply = await llm.complete_async(
            prompt, system="Reply with JSON only.",
            effort=llm.EFFORT_CLASSIFY, timeout=SCORE_TIMEOUT,
        )
    try:
        items = llm.parse_json(reply)
    except ValueError as e:
        raise ScoringError(f"unparsable scores for {paper_title!r}") from e
    if not isinstance(items, list):
        raise ScoringError(f"scores for {paper_title!r} are not a JSON array")

    wanted = {i for i, _ in batch}
    scores: dict[int, dict] = {}
    for item in items:
        try:
            i = int(item["i"])
            relevance = float(item["relevance"])
            summary = item["summary"]
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(summary, str) or not summary.strip():
            continue
        if i in wanted:
            scores[i] = {"summary": summary, "relevance": relevance}
    return scores


async def score_chunks(
    query: str,
    chunks: list[str],
    paper_id: str,
    paper_title: str,
    semaphore: asyncio.Semaphore,
) -> list[dict]:
    """Score all chunks of one paper, CHUNKS_PER_CALL per call."""
    indexed = list(enumerate(chunks))
    batches = [indexed[k:k + CHUNKS_PER_CALL] for k in range(0, len(indexed), CHUNKS_PER_CALL)]
    results = await asyncio.gather(
        *(_score_batch(query, b, paper_title, semaphore) for b in batches),
        return_exceptions=True,
    )

    scored = []
    for batch, result in zip(batches, results):
        if isinstance(result, Exception):
            logger.warning("Chunk scoring failed for %s chunks %d-%d: %s",
                           paper_id, batch[0][0], batch[-1][0], result)
            continue
        for i, _ in batch:
            if i not in result:
                logger.warning("No score for %s chunk %d", paper_id, i)
                continue
            scored.append({
                **result[i],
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
    ones whose batch call raised or whose score or summary was missing or
    unparsable.
    """
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    jobs = []
    for paper in papers:
        text = paper.get("full_text", "")
        if not text:
            continue
        chunks = chunk_text(text)
        jobs.append((chunks, score_chunks(
            query, chunks, paper.get("paper_id", "unknown"),
            paper.get("title", "Untitled"), semaphore,
        )))

    results = await asyncio.gather(*(job for _, job in jobs))
    all_scored = [s for scored in results for s in scored]
    chunks_failed = sum(len(chunks) for chunks, _ in jobs) - len(all_scored)

    filtered = [s for s in all_scored if s["relevance"] >= min_score]
    filtered.sort(key=lambda s: s["relevance"], reverse=True)

    return {
        "evidence": filtered,
        "chunks_scored": len(all_scored),
        "chunks_failed": chunks_failed,
    }
