"""Cache-Augmented Generation — full papers in Claude's context (llmx subscription)."""

import logging
import os

from research_mcp import llm

logger = logging.getLogger(__name__)

# ~4 chars per token on average for English text
CHARS_PER_TOKEN = 4
# The subscription CLI serves the standard 200k-token window. Papers that do not
# fit are omitted and counted in papers_omitted, never dropped silently.
MAX_INPUT_TOKENS = int(os.environ.get("CAG_MAX_INPUT_TOKENS", "200000"))
# Reserve tokens for the question, system prompt and the answer
RESERVED_TOKENS = 40_000
MAX_CORPUS_TOKENS = MAX_INPUT_TOKENS - RESERVED_TOKENS
MAX_CORPUS_CHARS = MAX_CORPUS_TOKENS * CHARS_PER_TOKEN
ANSWER_TIMEOUT = 1800

SYSTEM_PROMPT = """\
You are a research assistant with access to the full text of scientific papers.
Answer the question using ONLY the provided papers. For every claim, cite the
source paper by [Author Year] or [Title]. If the papers don't contain enough
information, say so explicitly — do not hallucinate.

Be precise with numbers, methods, and conclusions. Distinguish between what
the paper claims, what its data shows, and what remains uncertain."""


def _answer(question: str, corpus: str, model: str | None) -> tuple[str, str, int]:
    model = model or llm.MODEL
    est_tokens = (len(corpus) + len(question)) // CHARS_PER_TOKEN
    answer = llm.complete(
        f"Answer this question from the papers in the attached file.\n\nQuestion: {question}",
        system=SYSTEM_PROMPT, context=corpus, model=model,
        effort=llm.EFFORT_SYNTHESIS, timeout=ANSWER_TIMEOUT,
    )
    return answer, model, est_tokens


def ask_corpus(
    question: str,
    papers: list[dict],
    model: str | None = None,
) -> dict:
    """Answer a question using full paper texts in Claude's context.

    Args:
        question: Research question.
        papers: List of dicts with 'title', 'authors', 'year', 'full_text'.
        model: Override the Claude model (default llm.MODEL).

    Returns:
        dict with 'answer', 'model', 'tokens_estimated', 'papers_included',
        'papers_omitted' (papers with text that did not fit the context).
    """
    if not papers:
        return {"answer": "No papers with full text in corpus. Use fetch_paper to download PDFs first.", "model": None, "tokens_estimated": 0, "papers_included": 0, "papers_omitted": 0}

    corpus_parts = []
    total_chars = 0
    omitted = 0

    for p in papers:
        text = p.get("full_text", "")
        if not text:
            continue
        header = f"=== {p.get('title', 'Untitled')} ({', '.join((p.get('authors') or [])[:3])}, {p.get('year', '?')}) ===\n"
        entry = header + text + "\n\n"
        if total_chars + len(entry) > MAX_CORPUS_CHARS:
            omitted += 1
            continue
        corpus_parts.append(entry)
        total_chars += len(entry)

    if not corpus_parts:
        msg = "Papers have no extractable text."
        if omitted:
            msg = f"Every paper exceeds the {MAX_CORPUS_TOKENS:,}-token context budget; use use_rcs=True."
        return {"answer": msg, "model": None, "tokens_estimated": 0, "papers_included": 0, "papers_omitted": omitted}

    included = len(corpus_parts)
    logger.info("CAG: %d papers (%d omitted), ~%d chars", included, omitted, total_chars)
    answer, model, est_tokens = _answer(question, "Papers:\n\n" + "".join(corpus_parts), model)
    return {
        "answer": answer,
        "model": model,
        "tokens_estimated": est_tokens,
        "papers_included": included,
        "papers_omitted": omitted,
    }


def ask_corpus_rcs(
    question: str,
    evidence: list[dict],
    model: str | None = None,
) -> dict:
    """Answer a question using pre-scored evidence summaries (RCS path).

    Unlike ask_corpus which passes full papers, this uses only the scored
    and summarized chunks from prepare_evidence. More focused, less noise.

    Returns:
        dict with 'answer', 'model', 'tokens_estimated', 'evidence_used'.
    """
    if not evidence:
        return {"answer": "No relevant evidence found.", "model": None, "tokens_estimated": 0, "evidence_used": 0}

    parts = []
    total_chars = 0
    for e in evidence:
        entry = f"=== {e['paper_title']} (relevance: {e['relevance']}/10) ===\n{e['summary']}\n\n"
        if total_chars + len(entry) > MAX_CORPUS_CHARS:
            break
        parts.append(entry)
        total_chars += len(entry)

    logger.info("CAG-RCS: %d evidence chunks, ~%d chars", len(parts), total_chars)
    answer, model, est_tokens = _answer(
        question, "Evidence (sorted by relevance):\n\n" + "".join(parts), model,
    )
    return {
        "answer": answer,
        "model": model,
        "tokens_estimated": est_tokens,
        "evidence_used": len(parts),
    }
